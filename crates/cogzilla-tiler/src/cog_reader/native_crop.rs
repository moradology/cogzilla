//! Crops of one COG that keep the source's samples, validity, alpha and band scaling (#3340).

use cogzilla_codec::AlphaKind;
use cogzilla_kernel::ResampleMode;

use super::*;
use crate::buffer::BandSlice;

/// Resampled source bands, ready to be written in the source's sample type.
#[derive(Debug)]
pub struct NativeCrop {
    buffer: RasterBuffer,
    /// Set when the last band of `buffer` is the source's alpha band.
    alpha: Option<AlphaKind>,
    /// Per data sample, whether it is a valid `NaN`: one that the source mask shows, one stored
    /// beside another nodata value, or `Inf - Inf` of resampling. Every other `NaN` is a missing sample.
    valid_nan: Option<Vec<bool>>,
}

impl NativeCrop {
    /// Wrap bands that carry no alpha, such as a mosaic or a derived product.
    pub fn from_buffer(buffer: RasterBuffer) -> Self {
        Self {
            buffer,
            alpha: None,
            valid_nan: None,
        }
    }

    pub fn buffer_mut(&mut self) -> &mut RasterBuffer {
        &mut self.buffer
    }
}

impl<S: CogBlockStore> CogReader<S> {
    /// Read `bands` (all data bands when `None`) without narrowing 32-bit integers or `Float64`.
    ///
    /// The source alpha band follows the data bands unless `include_mask` is `Some(false)`. An
    /// explicit selection without it gets it only when `include_mask` is `Some(true)` or some
    /// pixel is not opaque, and one that ends with it always keeps it. `opts.bands` and
    /// `opts.return_mask` are not read.
    pub async fn read_native_crop(
        &self,
        geobox: &GeoBox,
        bands: Option<&[u16]>,
        include_mask: Option<bool>,
        opts: &ReadOpts,
    ) -> Result<NativeCrop, TilerError> {
        // These kernels return the samples at pixel centers. Rounding of the grid would still give
        // the neighbors a weight near 1e-13, which changes `Float64` and lets `Inf` spread.
        let on_grid;
        let opts = if matches!(
            opts.resample,
            ResampleMode::Bilinear
                | ResampleMode::Cubic
                | ResampleMode::Lanczos
                | ResampleMode::Average
        ) && self.is_on_source_grid(geobox, opts)?
        {
            on_grid = ReadOpts {
                resample: ResampleMode::Nearest,
                ..opts.clone()
            };
            &on_grid
        } else {
            opts
        };
        let full = self.cog.index.full_res();
        let source_alpha =
            cogzilla_codec::alpha_channel(usize::from(full.samples_per_pixel), &full.extra_samples)
                .map(|(index, kind)| (index as u16 + 1, kind));
        let selected = select_default_bands(full, bands);
        let (data_bands, alpha, required) = match source_alpha {
            None => (selected.as_slice(), None, false),
            Some(alpha) => match selected.split_last() {
                Some((last, rest))
                    if *last == alpha.0 && !rest.is_empty() && !rest.contains(last) =>
                {
                    (rest, Some(alpha), true)
                }
                _ if include_mask == Some(false) || selected.contains(&alpha.0) => {
                    (selected.as_slice(), None, false)
                }
                _ => {
                    let required = bands.is_none() || include_mask == Some(true);
                    (selected.as_slice(), Some(alpha), required)
                }
            },
        };

        let alpha = match alpha {
            None => None,
            Some((band, kind)) => {
                // Alpha is neither masked by itself nor subject to nodata or scaling.
                let alpha_opts = ReadOpts {
                    resample: opts.resample,
                    unscale: false,
                    nodata_override: Some(f64::NAN),
                    return_mask: false,
                    ortho: opts.ortho.clone(),
                    ..ReadOpts::default()
                };
                let buf = self.read_exact(geobox, &[band], &alpha_opts).await?;
                (required || !is_opaque(&buf, full.sample_type)).then_some((buf, kind))
            }
        };
        // The mask of the level the reads below come from, which may be an overview.
        let level = self.read_level(geobox, opts)?;
        // Masking would erase the colors stored under zero alpha, and would leave the zeros of
        // premultiplied colors out of an average that alpha counts them in.
        let unmasked = alpha.as_ref().is_some_and(|(_, kind)| {
            level.mask_ifd.is_none()
                && (opts.resample == ResampleMode::Nearest || *kind == AlphaKind::Associated)
        });
        let data_opts = ReadOpts {
            return_mask: !unmasked,
            ..opts.clone()
        };
        let mut data = self.read_exact(geobox, data_bands, &data_opts).await?;
        let masked = level.mask_ifd.is_some();
        let valid_nan = self
            .valid_nan(geobox, data_bands, opts, &data, masked)
            .await?;
        if data_opts.return_mask {
            data.mask = sample_mask(&data, data.bands(), valid_nan.as_deref());
        }
        let (buffer, alpha) = match alpha {
            None => (data, None),
            Some((alpha, kind)) => (append_alpha_band(data, &alpha)?, Some(kind)),
        };
        Ok(NativeCrop {
            buffer,
            alpha,
            valid_nan,
        })
    }

    /// The level a read of `geobox` takes its samples from.
    fn read_level(
        &self,
        geobox: &GeoBox,
        opts: &ReadOpts,
    ) -> Result<&cogzilla_tiff::IfdMeta, TilerError> {
        let grid = crate::plan::grid::ValidatedGrid::try_new(geobox)?;
        let rpc = crate::ortho::resolve_cog_rpc(&self.cog, &opts.ortho)?;
        let (_, ifd_idx, ..) = crate::bbox::select_ifd_for_bbox_with_affine(
            &self.ctx,
            &self.cog,
            grid.envelope(),
            grid.general_affine(),
            &geobox.crs,
            opts.resample,
            false,
            geobox.width as usize,
            geobox.height as usize,
            rpc.as_ref(),
        )?;
        Ok(&self.cog.index.ifds[ifd_idx])
    }

    /// Whether the pixels of `geobox` are pixels of the full-resolution source.
    fn is_on_source_grid(&self, geobox: &GeoBox, opts: &ReadOpts) -> Result<bool, TilerError> {
        let full = self.cog.index.full_res();
        if full.gcp_poly.is_some()
            || crate::ortho::resolve_cog_rpc(&self.cog, &opts.ortho)?.is_some()
            || self.ctx.get_or_build_crs(&self.cog)? != geobox.crs
        {
            return Ok(false);
        }
        let source_pixel = |col: f64, row: f64| {
            let (x, y) = geobox.affine.forward(col, row);
            full.crs_to_pixel.forward(x, y)
        };
        let (w, h) = (f64::from(geobox.width), f64::from(geobox.height));
        let (u, v) = source_pixel(0.0, 0.0);
        let (u, v) = (u.round(), v.round());
        let near = |(x, y): (f64, f64), col: f64, row: f64| {
            let tolerance = cogzilla_raster::DEFAULT_SUBPIXEL_TOLERANCE;
            (x - u - col).abs() <= tolerance && (y - v - row).abs() <= tolerance
        };
        Ok([(0.0, 0.0), (w, 0.0), (0.0, h)]
            .into_iter()
            .all(|(col, row)| near(source_pixel(col, row), col, row)))
    }

    /// Find the `NaN` samples of `data` where the source holds a value besides its nodata, and
    /// its mask, if any, is set. GDAL reads those as valid, but reads here turn missing samples
    /// into `NaN` too.
    async fn valid_nan(
        &self,
        geobox: &GeoBox,
        bands: &[u16],
        opts: &ReadOpts,
        data: &RasterBuffer,
        masked: bool,
    ) -> Result<Option<Vec<bool>>, TilerError> {
        let full = self.cog.index.full_res();
        // GDAL ignores the nodata of a file beside its mask. Without either, `NaN` is missing.
        let nodata = match opts.nodata_override {
            Some(nodata) => nodata,
            None => cog_nodata(&self.cog).unwrap_or(f64::NAN),
        };
        let mask_decides = masked && opts.nodata_override.is_none();
        if nodata.is_nan() && !mask_decides {
            return Ok(None);
        }
        let grid = crate::plan::grid::ValidatedGrid::try_new(geobox)?;
        if full.sample_type.storable_range().is_some()
            || full.sample_type.is_complex()
            || grid.general_affine().is_some()
            || !has_nan(data)
        {
            return Ok(None);
        }
        let cog = self.ctx.with_nodata(&self.cog, Some(f64::NAN));
        let request = crate::exact_f64::ExactF64RenderRequest {
            bbox: grid.envelope(),
            dst_crs: &geobox.crs,
            native_preview: false,
            width: grid.width(),
            height: grid.height(),
            poly_mask: None,
            bands_1based: bands,
            resample: opts.resample,
            nodata_override: None,
            unscale: false,
            out_kind: SampleType::Float64,
            return_mask: false,
            as_raw_f64: true,
            allow_empty: true,
            ortho: &opts.ortho,
        };
        let mut valid =
            crate::exact_f64::present_samples(&self.ctx, &cog, &request, nodata).await?;
        let shown = match masked.then(|| self.ctx.mask_view(&self.cog)).flatten() {
            None => None,
            Some(mask) => {
                let request = crate::exact_f64::ExactF64RenderRequest {
                    bands_1based: &[1],
                    ..request
                };
                Some(crate::exact_f64::present_samples(&self.ctx, &mask, &request, 0.0).await?)
            }
        };
        let pixels = grid.pixel_count();
        for (band, valid) in valid.chunks_exact_mut(pixels).enumerate() {
            let values = data.band_as_f64(band);
            let values = values.iter().flat_map(|s| s.iter());
            for (i, (valid, v)) in valid.iter_mut().zip(values).enumerate() {
                *valid &= v.is_nan() && shown.as_ref().is_none_or(|shown| shown[i]);
            }
        }
        Ok(valid.contains(&true).then_some(valid))
    }

    /// [`DatasetReader::read`] of plain bands, in `f64` where the source needs it.
    async fn read_exact(
        &self,
        geobox: &GeoBox,
        bands: &[u16],
        opts: &ReadOpts,
    ) -> Result<RasterBuffer, TilerError> {
        let opts = ReadOpts {
            bands: BandSelection::Indices(bands.to_vec()),
            ..opts.clone()
        };
        let full = self.cog.index.full_res();
        let grid = crate::plan::grid::ValidatedGrid::try_new(geobox)?;
        let wide = matches!(
            full.sample_type,
            SampleType::Uint32 | SampleType::Int32 | SampleType::Float64
        );
        if !wide || opts.unscale || grid.general_affine().is_some() {
            return self.read(geobox, &opts).await;
        }

        let cog = self.ctx.with_nodata(&self.cog, opts.nodata_override);
        let (style, _, band_meta) = crate::reader::resolve_band_selection(
            &opts.bands,
            full.samples_per_pixel.max(1),
            |indices| indices.iter().map(|&b| cog_band_meta(&cog, b)).collect(),
        )?;
        let request = crate::bbox::BboxRenderRequest {
            dst_crs: &geobox.crs,
            resample: opts.resample,
            nodata_override: normalize_nodata_override(&cog, opts.nodata_override),
            return_mask: opts.return_mask,
            ortho: &opts.ortho,
            ..crate::bbox::BboxRenderRequest::new(
                grid.envelope(),
                grid.width(),
                grid.height(),
                &style,
                OutputFormat::RawF64,
            )
        };
        let (raw, _) = crate::bbox::render_bbox_style_with_ortho_and_affine(
            &self.ctx,
            std::slice::from_ref(&cog),
            &request,
            None,
        )
        .await?;
        let values: Vec<f64> = raw
            .as_chunks::<8>()
            .0
            .iter()
            .map(|&c| f64::from_le_bytes(c))
            .collect();
        drop(raw);
        let storage = RasterStorage::ContiguousChw {
            bands: bands.len(),
            data: RasterPlanes::F64(values),
        };
        // The caller derives validity from the samples.
        RasterBuffer::try_new(geobox.clone(), storage, RasterMask::AllValid, band_meta)
    }
}

fn has_nan(buf: &RasterBuffer) -> bool {
    (0..buf.bands()).any(|band| match buf.band_slice(band) {
        Some(BandSlice::F32(s)) => s.iter().any(|v| v.is_nan()),
        Some(BandSlice::F64(s)) => s.iter().any(|v| v.is_nan()),
        _ => false,
    })
}

/// Pixels with a sample in any of the first `bands` bands. Infinities are samples.
fn sample_mask(buf: &RasterBuffer, bands: usize, valid_nan: Option<&[bool]>) -> RasterMask {
    if !has_nan(buf) {
        return RasterMask::AllValid;
    }
    let pixels = buf.pixels();
    let mut mask = vec![0u8; pixels];
    for band in 0..bands {
        let values = buf.band_as_f64(band);
        for (i, v) in values.iter().flat_map(|s| s.iter()).enumerate() {
            if !v.is_nan() || valid_nan.is_some_and(|s| s[band * pixels + i]) {
                mask[i] = 255;
            }
        }
    }
    RasterMask::AlphaU8(mask)
}

/// Whether leaving out this alpha band changes nothing.
fn is_opaque(alpha: &RasterBuffer, kind: SampleType) -> bool {
    let Some(values) = alpha.band_as_f64(0) else {
        return false;
    };
    let opaque = match kind {
        SampleType::Uint8 => 255.0,
        SampleType::Uint16 => 65_535.0,
        // Other types have no agreed full opacity, so accept any constant.
        _ => values.first().copied().unwrap_or(0.0),
    };
    opaque > 0.0 && values.iter().all(|&v| v == opaque)
}

fn append_alpha_band(data: RasterBuffer, alpha: &RasterBuffer) -> Result<RasterBuffer, TilerError> {
    let pixels = data.pixels();
    let alpha_values = alpha
        .band_as_f64(0)
        .ok_or_else(|| TilerError::BadRequest("missing alpha band".into()))?;
    let (geobox, storage, _, mut band_meta) = data.into_parts();
    let bands = storage.bands() + 1;
    let RasterStorage::ContiguousChw { data: storage, .. } = storage else {
        unreachable!("COG reads return contiguous storage");
    };
    let opacity = |v: f64| if v > 0.0 { v } else { 0.0 };
    let data = match storage {
        RasterPlanes::F32(data) => {
            let mut out = AlignedF32Slab::new_uninit(data.len() + pixels);
            let (colors, last) = out.as_mut_slice().split_at_mut(data.len());
            colors.copy_from_slice(data.as_slice());
            for (dst, &a) in last.iter_mut().zip(alpha_values.iter()) {
                *dst = opacity(a) as f32;
            }
            RasterPlanes::F32(out)
        }
        RasterPlanes::F64(mut data) => {
            data.extend(alpha_values.iter().map(|&a| opacity(a)));
            RasterPlanes::F64(data)
        }
        _ => unreachable!("COG reads return floating-point samples"),
    };
    band_meta.extend(alpha.band_meta().iter().map(|meta| BandMeta {
        nodata: None,
        ..meta.clone()
    }));
    // Alpha carries the validity.
    let storage = RasterStorage::ContiguousChw { bands, data };
    RasterBuffer::try_new(geobox, storage, RasterMask::AllValid, band_meta)
}

pub use encode::geotiff_mask_placement;

mod encode {
    use super::*;
    use crate::reader::{GeoTiffBandLayout, GeoTiffBufferMask, encode_geotiff_bands};
    use crate::shims::GeoTiffWriteOptions;

    impl NativeCrop {
        /// Encode as GeoTIFF in `target`, or in the type of the samples read when `None`.
        ///
        /// GDAL reads validity from a dataset mask, else from nodata, else from `UInt8` or
        /// `UInt16` alpha beside one or three data bands. So:
        /// - Such an alpha band is written without a nodata tag. Where nodata also hides pixels
        ///   that are not transparent, a 1-bit dataset mask joins it.
        /// - Otherwise `include_mask` adds a dataset mask always (`Some(true)`), never
        ///   (`Some(false)`), or when a pixel is invalid or transparent (`None`).
        /// - Bands that miss different pixels do not fit in one mask, so nodata marks them. An
        ///   unused value replaces a nodata that `target` cannot hold or a valid sample equals.
        pub fn encode_geotiff(
            self,
            target: Option<SampleType>,
            include_mask: Option<bool>,
            options: GeoTiffWriteOptions,
        ) -> Result<EncodedOutput, TilerError> {
            let Self {
                mut buffer,
                alpha,
                valid_nan,
            } = self;
            let valid_nan = valid_nan.as_deref();
            let pixels = buffer.pixels();
            let data_bands = buffer.bands() - usize::from(alpha.is_some());
            let stored_type = buffer.band_slice(0).map(|s| s.sample_type());
            let target = target.or(stored_type).unwrap_or(SampleType::Float32);
            let declared = buffer
                .band_meta
                .get(..data_bands)
                .and_then(RasterBuffer::shared_nodata_for_meta)
                .filter(|&nd| is_storable(nd, target));

            let mut alpha_is_validity = false;
            if alpha.is_some() {
                let mut shown = sample_mask(&buffer, data_bands, valid_nan).to_alpha_vec(pixels);
                let opacity = buffer.band_to_f64(data_bands).unwrap_or_default();
                let hides_visible = shown.iter().zip(&opacity).any(|(&s, &a)| s == 0 && a > 0.0);
                let readable = GeoTiffBufferMask::gdal_reads_alpha(target, data_bands);
                alpha_is_validity = readable
                    && (!hides_visible || declared.is_none() || include_mask == Some(false));
                if alpha_is_validity {
                    map_samples(&mut buffer, data_bands..data_bands + 1, |_, i, _| {
                        (shown[i] == 0).then_some(0.0)
                    });
                } else if include_mask != Some(false) {
                    for (s, &a) in shown.iter_mut().zip(&opacity) {
                        *s = if a > 0.0 { *s } else { 0 };
                    }
                }
                buffer.mask = RasterMask::AlphaU8(shown);
            }

            let (mut mask, mut tag) = (None, None);
            if !alpha_is_validity {
                let gaps = Gaps::scan(&buffer, data_bands, target, declared, valid_nan);
                tag = declared.filter(|_| !gaps.collision);
                let wanted = include_mask.unwrap_or(gaps.pixels || gaps.collision);
                let fits_mask = !gaps.in_valid_pixels
                    || GeoTiffBufferMask::gdal_reads_alpha(target, data_bands) && alpha.is_some();
                let every_gap = !(wanted && fits_mask);
                if !every_gap {
                    mask = Some(buffer.mask.to_alpha_vec(pixels));
                } else if gaps.pixels || gaps.in_valid_pixels {
                    let is_f64 = stored_type == Some(SampleType::Float64);
                    if !is_f64 && (target.needs_f64() || stored_type != Some(SampleType::Float32)) {
                        // `f32` samples cannot hold every nodata value of `target`.
                        buffer = buffer.retype_to_sample_type(SampleType::Float64)?;
                    }
                    tag = Some(match tag {
                        Some(nodata) => nodata,
                        None => free_nodata(&buffer, data_bands, target, valid_nan)?,
                    });
                }
                if let Some(fill) = tag {
                    fill_missing(&mut buffer, data_bands, target, valid_nan, every_gap, fill);
                }
            }
            if alpha.is_some() || mask.is_none() {
                // Retyping would also fill alpha and the colors of transparent pixels.
                buffer.mask = RasterMask::AllValid;
            }
            if buffer.band_slice(0).map(|s| s.sample_type()) != Some(target) {
                buffer = buffer.retype_to_sample_type(target)?;
            }
            let metadata = band_scaling_xml(&buffer.band_meta);
            let layout = GeoTiffBandLayout {
                append_alpha: false,
                last_band_alpha: alpha,
                mask,
                nodata: tag,
                gdal_metadata: metadata.as_deref(),
            };
            encode_geotiff_bands(&buffer, options, layout)
        }
    }

    /// Placement of the mask of `buf` that keeps its nodata tag unless a valid sample equals it.
    pub fn geotiff_mask_placement(buf: &RasterBuffer) -> GeoTiffBufferMask {
        let target = buf.band_slice(0).map(|s| s.sample_type());
        match (buf.shared_nodata(), target) {
            (Some(nd), Some(target))
                if is_storable(nd, target)
                    && !Gaps::scan(buf, buf.bands(), target, Some(nd), None).collision =>
            {
                GeoTiffBufferMask::InternalWithNodata
            }
            _ => GeoTiffBufferMask::Internal,
        }
    }

    /// A sample of the first `bands` bands.
    struct Sample {
        value: f64,
        /// Invalid in the mask of the buffer.
        masked: bool,
        /// Not a value of `target`: a missing `NaN`, or anything not finite for integers.
        absent: bool,
    }

    fn for_each_sample(
        buf: &RasterBuffer,
        bands: usize,
        target: SampleType,
        valid_nan: Option<&[bool]>,
        mut visit: impl FnMut(Sample),
    ) {
        let mask = buf.mask.as_alpha_slice();
        let is_float = target.storable_range().is_none();
        let pixels = buf.pixels();
        for band in 0..bands {
            let mut visit = |pixel: usize, value: f64| {
                visit(Sample {
                    value,
                    masked: mask.is_some_and(|m| m[pixel] == 0),
                    absent: if is_float {
                        value.is_nan() && !valid_nan.is_some_and(|s| s[band * pixels + pixel])
                    } else {
                        !value.is_finite()
                    },
                });
            };
            if let Some(BandSlice::F32(s)) = buf.band_slice(band) {
                s.iter()
                    .enumerate()
                    .for_each(|(i, &v)| visit(i, f64::from(v)));
            } else {
                let values = buf.band_as_f64(band);
                let values = values.iter().flat_map(|s| s.iter().enumerate());
                values.for_each(|(i, &v)| visit(i, v));
            }
        }
    }

    /// Replace the samples of floating-point `bands` for which `f(band, pixel, value)` is `Some`.
    fn map_samples(
        buf: &mut RasterBuffer,
        bands: std::ops::Range<usize>,
        mut f: impl FnMut(usize, usize, f64) -> Option<f64>,
    ) {
        let pixels = buf.pixels();
        let RasterStorage::ContiguousChw { data, .. } = &mut buf.storage else {
            return;
        };
        for band in bands {
            let range = band * pixels..(band + 1) * pixels;
            match data {
                RasterPlanes::F32(slab) => {
                    for (i, v) in slab.as_mut_slice()[range].iter_mut().enumerate() {
                        if let Some(new) = f(band, i, f64::from(*v)) {
                            *v = new as f32;
                        }
                    }
                }
                RasterPlanes::F64(values) => {
                    for (i, v) in values[range].iter_mut().enumerate() {
                        if let Some(new) = f(band, i, *v) {
                            *v = new;
                        }
                    }
                }
                _ => {}
            }
        }
    }

    /// Store `fill` in the absent samples, and with `masked` in those that the mask excludes.
    fn fill_missing(
        buf: &mut RasterBuffer,
        bands: usize,
        target: SampleType,
        valid_nan: Option<&[bool]>,
        masked: bool,
        fill: f64,
    ) {
        let mask = std::mem::replace(&mut buf.mask, RasterMask::AllValid);
        let excluded = mask.as_alpha_slice().filter(|_| masked);
        let is_float = target.storable_range().is_none();
        let pixels = buf.pixels();
        map_samples(buf, 0..bands, |band, i, v| {
            let absent = if is_float {
                v.is_nan() && !valid_nan.is_some_and(|s| s[band * pixels + i])
            } else {
                !v.is_finite()
            };
            (absent || excluded.is_some_and(|m| m[i] == 0)).then_some(fill)
        });
        buf.mask = mask;
    }

    /// A nodata value that no valid sample equals.
    ///
    /// `NaN` for floats, unless it is a valid sample. An error if the samples use every value of
    /// an integer type: storing one of them as nodata would hide or change valid data.
    fn free_nodata(
        buf: &RasterBuffer,
        bands: usize,
        target: SampleType,
        valid_nan: Option<&[bool]>,
    ) -> Result<f64, TilerError> {
        const WINDOW: usize = 1 << 16;
        let Some((lo, hi)) = target.storable_range() else {
            if valid_nan.is_none() {
                return Ok(f64::NAN);
            }
            let is_free = |nd: f64| !Gaps::scan(buf, bands, target, Some(nd), valid_nan).collision;
            let mut candidates = (0..WINDOW).map(|k| -9999.0 - k as f64);
            return candidates.find(|&nd| is_free(nd)).ok_or_else(|| {
                TilerError::BadRequest("no unused nodata value for the masked samples".into())
            });
        };
        // The samples can fill a window of a 32-bit type, but not all of its windows.
        let mut start = lo;
        while start <= hi {
            let len = (hi - start + 1.0).min(WINDOW as f64) as usize;
            let mut used = vec![false; len];
            for_each_sample(buf, bands, target, valid_nan, |s| {
                if !s.masked && !s.absent {
                    let slot = s.value.round().clamp(lo, hi) - start;
                    if (0.0..len as f64).contains(&slot) {
                        used[slot as usize] = true;
                    }
                }
            });
            if let Some(free) = used.iter().position(|used| !used) {
                return Ok(start + free as f64);
            }
            start += len as f64;
        }
        Err(TilerError::BadRequest(format!(
            "every {target:?} value is a valid sample, so no nodata value is left to mark the \
             missing ones; export with a dataset mask, or bands that miss different pixels one at \
             a time"
        )))
    }

    /// Where the data bands of a crop have no value.
    #[derive(Debug, Default)]
    struct Gaps {
        /// Some pixel is invalid in the dataset mask.
        pixels: bool,
        /// Some band misses a pixel that the dataset mask calls valid.
        in_valid_pixels: bool,
        /// Some valid sample is stored as the nodata value.
        collision: bool,
    }

    impl Gaps {
        fn scan(
            buf: &RasterBuffer,
            data_bands: usize,
            target: SampleType,
            nodata: Option<f64>,
            valid_nan: Option<&[bool]>,
        ) -> Self {
            let mut gaps = Self::default();
            for_each_sample(buf, data_bands, target, valid_nan, |s| {
                if s.masked {
                    gaps.pixels = true;
                } else if s.absent {
                    gaps.in_valid_pixels = true;
                } else if nodata.is_some_and(|nd| reads_as_nodata(s.value, nd, target)) {
                    gaps.collision = true;
                }
            });
            gaps
        }
    }

    /// Whether `nodata` is a value of `target`, so that samples can hold it.
    fn is_storable(nodata: f64, target: SampleType) -> bool {
        match target.storable_range() {
            Some((lo, hi)) => nodata.fract() == 0.0 && (lo..=hi).contains(&nodata),
            None if target == SampleType::Float32 => !(nodata as f32).is_infinite(),
            None => !nodata.is_infinite(),
        }
    }

    /// Whether GDAL masks `value` once it is stored in `target`. Floats match within two ulps.
    fn reads_as_nodata(value: f64, nodata: f64, target: SampleType) -> bool {
        let (stored, nodata, epsilon) = match target.storable_range() {
            Some((lo, hi)) => return value.round().clamp(lo, hi) == nodata,
            None if target == SampleType::Float32 => (
                f64::from(value as f32),
                f64::from(nodata as f32),
                f64::from(f32::EPSILON),
            ),
            None => (value, nodata, f64::EPSILON),
        };
        // Halves keep the sum finite.
        let (a, b) = (stored / 2.0, nodata / 2.0);
        stored == nodata
            || (stored.is_nan() && nodata.is_nan())
            || (a - b).abs() < 2.0 * epsilon * (a + b).abs()
    }

    /// `GDAL_METADATA` items for bands whose scale or offset is not the identity.
    fn band_scaling_xml(meta: &[BandMeta]) -> Option<String> {
        use std::fmt::Write as _;
        let mut items = String::new();
        for (band, meta) in meta.iter().enumerate() {
            if meta.scale == 1.0 && meta.offset == 0.0 {
                continue;
            }
            for (name, role, value) in [
                ("OFFSET", "offset", meta.offset),
                ("SCALE", "scale", meta.scale),
            ] {
                // `{:?}` is the shortest text that parses back to the same `f64`.
                let _ = writeln!(
                    items,
                    r#"  <Item name="{name}" sample="{band}" role="{role}">{value:?}</Item>"#
                );
            }
        }
        (!items.is_empty()).then(|| format!("<GDALMetadata>\n{items}</GDALMetadata>\n"))
    }
}
