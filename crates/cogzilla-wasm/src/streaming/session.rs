use super::*;
use crate::cancel_registry::CancelGuard;
use cogzilla_tiler::{ColorFormula, RenderStyle};

enum KernelStyle {
    Persistent(ScanlineMode<'static>),
    Dem(cogzilla_tiler::DemAlgorithm, SingleBandStyle),
    Rgb(RgbStyle, Option<ColorFormula>, bool),
    #[cfg(feature = "expr-vm")]
    Expr(cogzilla_tiler::ExprProgram, SingleBandStyle),
}

pub(super) struct Style {
    bands: Vec<u16>,
    kernel: KernelStyle,
}

impl Style {
    pub(super) fn resolve(opts: &RenderOptions, count: u16, alpha: bool) -> Result<Self> {
        if opts.custom_colormap.is_some() {
            return Err("custom colormap requires fallback".into());
        }
        let plan = crate::options::build_render_plan(opts, count, 1)?;
        if plan.color_formula.is_some() && !matches!(plan.style, RenderStyle::Rgb { .. }) {
            return Err("color formula requires RGB".into());
        }
        let scalar = |(min, max), colormap| SingleBandStyle {
            rescale_min: min,
            rescale_max: max,
            colormap,
            ..Default::default()
        };
        let (mut bands, kernel) = match plan.style {
            RenderStyle::SingleBand {
                band_1based,
                rescale,
                colormap,
            } => (
                vec![band_1based],
                KernelStyle::Persistent(ScanlineMode::SingleBand(scalar(rescale, colormap))),
            ),
            RenderStyle::Rgb {
                bands_1based,
                rescale_min,
                rescale_max,
            } => (
                bands_1based.to_vec(),
                KernelStyle::Rgb(
                    RgbStyle {
                        rescale_min,
                        rescale_max,
                        ..Default::default()
                    },
                    plan.color_formula,
                    alpha,
                ),
            ),
            #[cfg(feature = "expr-vm")]
            RenderStyle::ExprVm {
                prog,
                rescale,
                colormap,
            } if prog.stages.is_empty() && prog.halo_pixels() == 0 => (
                prog.used_bands.clone(),
                KernelStyle::Expr(prog, scalar(rescale, colormap)),
            ),
            #[cfg(feature = "expr-vm")]
            RenderStyle::Spectral {
                expr,
                bands_1based,
                rescale,
                colormap,
            } => {
                let bands = bands_1based[..expr.required_bands()].to_vec();
                let prog = cogzilla_tiler::ExprProgram::from_pointwise_ops(
                    expr.to_ops()
                        .ok_or("unsupported spectral expression")?
                        .to_vec(),
                    bands.clone(),
                    16,
                );
                (bands, KernelStyle::Expr(prog, scalar(rescale, colormap)))
            }
            RenderStyle::Dem {
                algorithm,
                band_1based,
                math: None,
                rescale,
                colormap,
            } => (
                vec![band_1based],
                KernelStyle::Dem(algorithm, scalar(rescale, colormap)),
            ),
            RenderStyle::Terrain {
                algorithm,
                band_1based,
                math: None,
            } => (
                vec![band_1based],
                KernelStyle::Dem(algorithm, Default::default()),
            ),
            RenderStyle::Speckle {
                algorithm,
                bands_1based,
                post: None,
                rescale_min,
                rescale_max,
                colormap,
            } if bands_1based.len() == 1 => (
                bands_1based,
                KernelStyle::Persistent(ScanlineMode::FocalRingBuffer {
                    algorithm,
                    style: scalar((rescale_min[0], rescale_max[0]), colormap),
                }),
            ),
            _ => return Err("style requires a whole-tile renderer".into()),
        };
        if bands.iter().any(|&b| b == 0 || b > count) {
            return Err("style band outside source layout".into());
        }
        if alpha {
            if !matches!(kernel, KernelStyle::Rgb(..)) {
                return Err("straight alpha requires RGB rendering".into());
            }
            bands.push(4);
        }
        if let KernelStyle::Persistent(mode) = kernel {
            ScanlineKernel::new(1, 1, mode).map_err(|e| {
                format!("unsupported scanline algorithm (horizon or neighborhood): {e}")
            })?;
        }
        Ok(Self { bands, kernel })
    }

    pub(super) fn validate_pyramid(&self, cog: &OpenedCog) -> Result<()> {
        let KernelStyle::Dem(algorithm, style) = self.kernel else {
            return Ok(());
        };
        let crs = CrsModel::from_geo_keys(&cog.index.geo_keys).map_err(err)?;
        let metric_radius = matches!(
            algorithm,
            cogzilla_tiler::DemAlgorithm::Tpi {
                radius_m: Some(_),
                ..
            }
        );
        for i in cog.index.ifds.iter() {
            // A metre-based radius can cross the supported halo threshold as
            // latitude changes, even between tiles of the same overview.
            for ty in 0..if metric_radius { i.tiles_down } else { 1 } {
                for tx in 0..if metric_radius { i.tiles_across } else { 1 } {
                    let mode = dem_mode(algorithm, style, &crs, i, tile_extent(i, tx, ty)?);
                    ScanlineKernel::new(1, 1, mode).map_err(err)?;
                }
            }
        }
        Ok(())
    }

    pub(super) fn tier(&self) -> &'static str {
        match self.kernel {
            KernelStyle::Dem(..)
            | KernelStyle::Persistent(ScanlineMode::FocalRingBuffer { .. }) => "tier2",
            _ => "tier1",
        }
    }
}

fn dem_mode(
    algorithm: cogzilla_tiler::DemAlgorithm,
    style: SingleBandStyle,
    crs: &CrsModel,
    i: &IfdMeta,
    (x, y, w, h): (u32, u32, u32, u32),
) -> ScanlineMode<'static> {
    let cx = f64::from(x) + f64::from(w) / 2.;
    let cy = f64::from(y) + f64::from(h) / 2.;
    let (lon, lat) = lonlat(crs, i, cx, cy);
    let spacing = |x, y| {
        let (lon2, lat2) = lonlat(crs, i, x, y);
        geodesic_inverse(lon, lat, lon2, lat2).distance_m as f32
    };
    ScanlineMode::DemRingBuffer {
        algorithm,
        style,
        dx_m: spacing(cx + 1., cy),
        dy_m: spacing(cx, cy + 1.),
    }
}

// Borrowed expression programs and color formulas are owned by the session.
// Pointwise kernels need no state between pushes. Only neighborhood kernels
// retain a ScanlineKernel and flush its pending output at finish.
enum Renderer {
    Stateful(ScanlineKernel<'static>),
    Pointwise(KernelStyle, [f32; 3]),
}

#[derive(Clone, Copy)]
struct Transform {
    nodata: Option<f64>,
    scale: f64,
    offset: f64,
}
impl Transform {
    fn apply(self, s: SampleValue) -> f32 {
        let v = match s {
            SampleValue::U8(v) => f64::from(v),
            SampleValue::I8(v) => f64::from(v),
            SampleValue::U16(v) => f64::from(v),
            SampleValue::I16(v) => f64::from(v),
            SampleValue::U32(v) => f64::from(v),
            SampleValue::I32(v) => f64::from(v),
            SampleValue::F32(v) => f64::from(v),
            SampleValue::F64(v) => v,
            _ => return f32::NAN,
        };
        if !v.is_finite() || self.nodata == Some(v) {
            f32::NAN
        } else {
            (v * self.scale + self.offset) as f32
        }
    }
}

struct Input {
    stream_idx: usize,
    decoder: StreamingBlockDecoder,
    first_plane: usize,
    transforms: Vec<Transform>,
    stored_width: usize,
    valid_rows: usize,
}

pub(super) struct Tile {
    inputs: Vec<Input>,
    stream_count: usize,
    zipper: RowZipper,
    renderer: Renderer,
    channels: Vec<usize>,
    masks: Vec<usize>,
    width: usize,
    emitted: usize,
}

impl Tile {
    pub(super) fn new(src: &Sources, level: usize, tx: u32, ty: u32) -> Result<Self> {
        let style = src.style()?;
        let base = src.cogs[0]
            .index
            .ifds
            .get(level)
            .ok_or("invalid IFD index")?;
        let extent = tile_extent(base, tx, ty)?;
        let (_, _, width, height) = extent;
        let mut inputs = Vec::new();
        let mut stream_count = 0;
        let mut samplings = Vec::new();
        let mut data = Vec::new();
        let mut masks = Vec::new();
        let mut fills = Vec::new();
        for (n, cog) in src.cogs.iter().enumerate() {
            let index = &cog.index;
            let i = &index.ifds[level];
            let (_, _, _, rows) = tile_extent(i, tx, ty)?;
            let sampling = if n == 0 {
                VerticalSampling::Native
            } else {
                sampling(base, i)?
            };
            let planar = i.planar_config == PlanarConfig::Planar;
            let planes = if planar { i.samples_per_pixel } else { 1 };
            let idx = i.tile_index(tx, ty, 0);
            let (spec, mask_spec) = block_specs(cog, i, idx)?;
            for plane in 0..planes {
                let stream_idx = stream_count;
                stream_count += 1;
                let band = if src.cogs.len() == 1 {
                    plane + 1
                } else {
                    (n + 1) as u16
                };
                // A constant expression still needs one input to drive row emission.
                let drives_constant = style.bands.is_empty() && n == 0 && plane == 0;
                if planar && !drives_constant && !style.bands.contains(&band) {
                    data.push(None);
                    continue;
                }
                if i.tile_byte_range_checked(tx, ty, plane).is_none() {
                    return Err("sparse data block requires fallback".into());
                }
                let first_plane = samplings.len();
                let mut transforms = Vec::new();
                for channel in 0..spec.samples_per_pixel {
                    let band = usize::from(if planar { plane } else { channel });
                    let alpha = i.extra_samples == [2] && band == 3;
                    let unscale = src.options.unscale && !alpha;
                    let t = Transform {
                        nodata: if alpha {
                            None
                        } else {
                            src.nodata(cog).map(|v| match i.sample_type {
                                SampleType::Float16 => f64::from(quantize_f16_nodata(v as f32)),
                                SampleType::Float32 => f64::from(v as f32),
                                _ => v,
                            })
                        },
                        scale: if unscale {
                            index.band_scale_f64(band)
                        } else {
                            1.
                        },
                        offset: if unscale {
                            index.band_offset_f64(band)
                        } else {
                            0.
                        },
                    };
                    data.push(Some(samplings.len()));
                    samplings.push(sampling);
                    fills.push(t.nodata.map_or(0., |nd| (nd * t.scale + t.offset) as f32));
                    transforms.push(t);
                }
                inputs.push(Input {
                    stream_idx,
                    decoder: StreamingBlockDecoder::new(spec).map_err(err)?,
                    first_plane,
                    transforms,
                    stored_width: i.tile_width as usize,
                    valid_rows: rows as usize,
                });
            }
            if let (Some(m), Some(spec)) = (&i.mask_ifd, mask_spec) {
                if m.tile_byte_range_checked(idx).is_none() {
                    return Err("sparse mask block requires fallback".into());
                }
                let first_plane = samplings.len();
                masks.push(first_plane);
                fills.push(0.);
                samplings.push(if sampling == VerticalSampling::Native {
                    sampling
                } else {
                    VerticalSampling::Nearest2x
                });
                inputs.push(Input {
                    stream_idx: stream_count,
                    decoder: StreamingBlockDecoder::new(spec).map_err(err)?,
                    first_plane,
                    transforms: vec![Transform {
                        nodata: None,
                        scale: 1.,
                        offset: 0.,
                    }],
                    stored_width: i.tile_width as usize,
                    valid_rows: rows as usize,
                });
                stream_count += 1;
            }
        }
        let channels: Vec<_> = style
            .bands
            .iter()
            .map(|b| data[usize::from(*b - 1)].ok_or("missing selected plane"))
            .collect::<std::result::Result<_, _>>()?;
        let width = width as usize;
        let height = height as usize;
        const QUEUE_BYTES: usize = 32 * 1024 * 1024;
        let zipper =
            RowZipper::with_byte_budget(width, height, &samplings, QUEUE_BYTES).map_err(err)?;
        let renderer = match style.kernel {
            KernelStyle::Dem(algorithm, style) => {
                let crs = CrsModel::from_geo_keys(&src.cogs[0].index.geo_keys).map_err(err)?;
                let mode = dem_mode(algorithm, style, &crs, base, extent);
                Renderer::Stateful(ScanlineKernel::new(width, height, mode).map_err(err)?)
            }
            KernelStyle::Persistent(mode) => {
                Renderer::Stateful(ScanlineKernel::new(width, height, mode).map_err(err)?)
            }
            kernel => {
                let fill = std::array::from_fn(|i| channels.get(i).map_or(0., |&b| fills[b]));
                Renderer::Pointwise(kernel, fill)
            }
        };
        Ok(Self {
            inputs,
            stream_count,
            zipper,
            renderer,
            channels,
            masks,
            width,
            emitted: 0,
        })
    }

    fn empty(&self) -> RgbaRowBatch {
        RgbaRowBatch {
            start_row: self.emitted,
            rows: 0,
            rgba: Vec::new(),
        }
    }

    fn push(&mut self, idx: usize, chunk: &[u8], raw: bool) -> Result<RgbaRowBatch> {
        let mut out = self.empty();
        if idx >= self.stream_count {
            return Err("invalid stream index".into());
        }
        let Ok(pos) = self
            .inputs
            .binary_search_by_key(&idx, |input| input.stream_idx)
        else {
            // Keep the physical range numbering stable for existing callers.
            return Ok(out);
        };
        let input = &mut self.inputs[pos];
        let batch = if raw {
            input.decoder.push_raw_decompressed(chunk)
        } else {
            input.decoder.push_compressed(chunk)
        }
        .map_err(err)?;
        let Some(batch) = batch else { return Ok(out) };
        let rows = input
            .valid_rows
            .saturating_sub(batch.first_row as usize)
            .min(batch.row_count as usize);
        for (b, t) in input.transforms.iter().enumerate() {
            self.zipper
                .ready_after_push(input.first_plane + b, rows)
                .map_err(err)?;
            let band = batch
                .block
                .band(BandIndex::from_zero_based(b as u16).unwrap())
                .ok_or("missing decoded band")?;
            let mut samples = Vec::with_capacity(self.width * rows);
            for row in 0..rows {
                for x in 0..self.width {
                    let sample = band
                        .sample(row * input.stored_width + x)
                        .ok_or("short decoded row")?;
                    samples.push(if sample.valid {
                        t.apply(sample.value)
                    } else {
                        f32::NAN
                    });
                }
            }
            let zipped = self
                .zipper
                .push(input.first_plane + b, &samples)
                .map_err(err)?;
            if zipped.rows == 0 {
                continue;
            }
            let bands: Vec<_> = self
                .channels
                .iter()
                .map(|&b| zipped.bands[b].as_slice())
                .collect();
            let mut masks = self.masks.iter();
            let mut mask = masks.next().map(|&m| zipped.bands[m].clone());
            if let Some(mask) = &mut mask {
                for &m in masks {
                    for (a, b) in mask.iter_mut().zip(&zipped.bands[m]) {
                        if !b.is_finite() || *b <= 0. {
                            *a = 0.;
                        }
                    }
                }
            }
            let batch = match &mut self.renderer {
                Renderer::Stateful(k) => k.push(zipped.rows, &bands, mask.as_deref()),
                Renderer::Pointwise(style, fill) => {
                    let mode = match style {
                        KernelStyle::Rgb(style, formula, alpha) => ScanlineMode::Rgb {
                            style: *style,
                            nodata_fill: *fill,
                            alpha: *alpha,
                            color_formula: formula.as_ref(),
                        },
                        #[cfg(feature = "expr-vm")]
                        KernelStyle::Expr(program, style) => ScanlineMode::Expression {
                            program,
                            style: *style,
                        },
                        _ => unreachable!(),
                    };
                    ScanlineKernel::new(self.width, zipped.rows, mode)
                        .map_err(err)?
                        .push(zipped.rows, &bands, mask.as_deref())
                }
            }
            .map_err(err)?;
            out.rows += batch.rows;
            if out.rgba.is_empty() {
                out.rgba = batch.rgba;
            } else {
                out.rgba.extend(batch.rgba);
            }
        }
        self.emitted += out.rows;
        Ok(out)
    }

    fn finish(mut self) -> Result<RgbaRowBatch> {
        for i in self.inputs.drain(..) {
            i.decoder.finish().map_err(err)?;
        }
        self.zipper.finish().map_err(err)?;
        match &mut self.renderer {
            Renderer::Stateful(k) => k.finish().map_err(err),
            _ => Ok(self.empty()),
        }
    }
}

pub(super) struct Session {
    pub(super) width: usize,
    pub(super) tile: Option<Tile>,
    pub(super) guard: Option<CancelGuard>,
}
impl Session {
    pub(super) fn new(tile: Tile, guard: Option<CancelGuard>) -> Self {
        Self {
            width: tile.width,
            tile: Some(tile),
            guard,
        }
    }
    pub(super) fn cancelled(&self) -> bool {
        self.guard.as_ref().is_some_and(CancelGuard::cancelled)
    }
    pub(super) fn advance(&mut self, input: Option<(usize, &[u8], bool)>) -> Result<RgbaRowBatch> {
        let mut tile = self.tile.take().ok_or("streaming session closed")?;
        if self.cancelled() {
            self.guard.take();
            return Err("render aborted".into());
        }
        if let Some((idx, chunk, raw)) = input {
            match tile.push(idx, chunk, raw) {
                Ok(batch) => {
                    self.tile = Some(tile);
                    Ok(batch)
                }
                Err(e) => {
                    self.guard.take();
                    Err(e)
                }
            }
        } else {
            self.guard.take();
            tile.finish()
        }
    }
}
