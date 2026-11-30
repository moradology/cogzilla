use super::*;


/// The most values, bands times pixels, one item's assets may be read into for an image.
pub(super) const MAX_PLANE_VALUES: usize = 64 * 1024 * 1024;

/// The most bands the assets of one item may stack up to on a tile.
pub(super) const MAX_BANDS_PER_ITEM: usize = 32;

/// A tile made from planes: what to read of each item and what to make of it.
pub(super) struct PlanesTile {
    pub(super) assets: Vec<AssetSpec>,
    pub(super) as_band: bool,
    pub(super) expression: Option<String>,
    pub(super) selection: Selection,
    pub(super) quality_expr: Option<String>,
    pub(super) resampling: ResampleMode,
    pub(super) reproject: ResampleMode,
    pub(super) window: Window,
    /// The value that stands for no data, when the request names one: it is then that
    /// value and not the raster's own, as GDAL has it.
    pub(super) nodata: Option<f32>,
    /// Whether a NumPy array is asked for, which holds any number of bands where a
    /// picture holds three.
    pub(super) array: bool,
    /// Whether the per-pixel work goes to the pool for heavy work: when there is more
    /// than one raster to work out, or a picture larger than a tile.
    pub(super) pool: bool,
    /// Whether the band math is `normalizedIndex`'s, whose array TiTiler writes as float32.
    pub(super) index: bool,
}

/// A polygon an image is cut to, and which of the picture's pixels are inside it once
/// that has been worked out.
pub(super) type PartMask = (Arc<PolygonMask>, tokio::sync::OnceCell<Vec<bool>>);

/// What a mosaic of planes is read over.
pub(super) enum Window {
    /// A map tile: the tile, its size and `unscale`; the rest is set for each read.
    Tile(crate::engine::TileRequest),
    /// A box at a size in pixels, optionally cut to a polygon: in degrees, or with
    /// `mercator` in Web Mercator metres. `size` is what was asked for, from which each
    /// raster's own size follows.
    Part { bbox: [f64; 4], mercator: bool, width: u32, height: u32, size: PartSize, mask: Option<PartMask>, unscale: bool },
}

impl Window {
    pub(super) fn dims(&self) -> (u32, u32) {
        match self {
            Window::Tile(request) => (request.tile_size, request.tile_size),
            Window::Part { width, height, .. } => (*width, *height),
        }
    }

    pub(super) fn pixels(&self) -> usize {
        match self {
            Window::Tile(request) => (request.tile_size as usize).pow(2),
            Window::Part { width, height, .. } => *width as usize * *height as usize,
        }
    }

    pub(super) fn unscale(&self) -> bool {
        match self {
            Window::Tile(request) => request.unscale,
            Window::Part { unscale, .. } => *unscale,
        }
    }

    /// Bands of one raster over the window, each a plane of `f32` on the window's grid
    /// whatever the raster's own, NaN where it has no data; none asked for is all of them.
    #[allow(clippy::too_many_arguments)]
    pub(super) async fn read(
        &self,
        engine: &TileEngine,
        href: &str,
        bands_1based: &[u16],
        resampling: ResampleMode,
        reproject: ResampleMode,
        max_values: usize,
        pool: bool,
        nodata: Option<f32>,
    ) -> Result<(Vec<Vec<f32>>, SampleType), EngineError> {
        let (bbox, mercator, width, height, size, mask, unscale) = match self {
            Window::Tile(request) => {
                let cog = engine.store.open_uri(href).await.map(|c| engine.store.with_nodata(&c, nodata))?;
                let crs = engine.get_or_build_crs(&cog)?;
                let resample = if matches!(crs, CrsModel::Epsg3857) { resampling } else { reproject };
                let Some(res) = warped_resolution(&crs, &cog, true).filter(|_| resample == ResampleMode::Nearest) else {
                    // The tile engine reads the raster's own `nodata` and tiles of 256 and
                    // 512; a `nodata` of the request's, or another size, is read as a box
                    // over the tile's bounds is.
                    if nodata.is_some()
                        || !matches!(request.tile_size, 256 | 512)
                        || engine_gathers_too_little(&crs, &cog, resample, request.tile.z)
                    {
                        let full = cog.index.full_res();
                        let wanted = cogzilla_tiler::mosaic::wanted_bands(full.samples_per_pixel, full.extra_samples.len(), bands_1based)?;
                        let (w, s, e, n) = tile_bounds_3857(request.tile);
                        let side = request.tile_size as usize;
                        if wanted.len() * side * side > max_values {
                            return Err(EngineError::BadRequest(format!(
                                "{} bands of an asset are too many to hold for a tile; choose fewer with `bidx`",
                                wanted.len()
                            )));
                        }
                        let planes = match resampled_planes(engine, &cog, [w, s, e, n], true, (side, side), &wanted, None, resample, request.unscale, nodata).await {
                            Ok(planes) => planes,
                            // The item's footprint meets the tile but this raster does not.
                            Err(EngineError::NotFound(_)) => vec![vec![f32::NAN; side * side]; wanted.len()],
                            Err(e) => return Err(e),
                        };
                        return Ok((in_raster_type(planes, full.sample_type, request.unscale), full.sample_type));
                    }
                    let (planes, sample_type) = raster_planes(engine, href, bands_1based, request, resampling, reproject, nodata).await?;
                    return Ok((in_raster_type(planes, sample_type, request.unscale), sample_type));
                };
                // The way GDAL's warp reads a tile: from the overview it would pick for
                // the tile's span at the raster's own resolution.
                let full = cog.index.full_res();
                let wanted = cogzilla_tiler::mosaic::wanted_bands(full.samples_per_pixel, full.extra_samples.len(), bands_1based)?;
                let (w, s, e, n) = tile_bounds_3857(request.tile);
                let side = request.tile_size as usize;
                if wanted.len() * side * side > max_values {
                    return Err(EngineError::BadRequest(format!(
                        "{} bands of an asset are too many to hold for a tile; choose fewer with `bidx`",
                        wanted.len()
                    )));
                }
                let own = |span: f64| ((span / res).round() as u64).max(1);
                // One road whatever bands are asked for. GDAL takes another when only some
                // are, and a band then comes from other pixels than it does in the whole
                // raster; a band is the same band here either way.
                let read =
                    warp_nearest(engine, &cog, &crs, [w, s, e, n], true, (side, side), (own(e - w), own(n - s)), WarpPath::Direct, request.unscale, pool, &wanted, true, nodata)
                        .await?;
                let mut planes = Vec::with_capacity(wanted.len());
                for band in &wanted {
                    planes.push(read.get(usize::from(*band) - 1).cloned().ok_or_else(|| {
                        EngineError::BadRequest("unexpected number of planes from the reader".into())
                    })?);
                }
                return Ok((planes, full.sample_type));
            }
            Window::Part { bbox, mercator, width, height, size, mask, unscale } => (*bbox, *mercator, *width, *height, *size, mask, *unscale),
        };
        let cog = engine.store.open_uri(href).await.map(|c| engine.store.with_nodata(&c, nodata))?;
        let full = cog.index.full_res();
        let sample_type = full.sample_type;
        let wanted = cogzilla_tiler::mosaic::wanted_bands(full.samples_per_pixel, full.extra_samples.len(), bands_1based)?;
        let pixels = self.pixels();
        // Known from the header alone, so nothing is read of an image too large to hold.
        if wanted.len() * pixels > max_values {
            return Err(EngineError::BadRequest(format!(
                "{} bands of an asset at {width}x{height} pixels are too many to hold; pass max_size, or width and height",
                wanted.len()
            )));
        }
        // As on tiles: `resampling` for a source already in the output's projection,
        // `reproject` for one that has to be warped into it.
        let resample = match engine.get_or_build_crs(&cog)? {
            CrsModel::Geographic if !mercator => resampling,
            CrsModel::Epsg3857 if mercator => resampling,
            _ => reproject,
        };
        // The renderer burns a line one pixel to a column and leaves points out; GDAL burns
        // every pixel a line crosses and the one a point is in, as the shape is burned below.
        let lines_or_points = mask.as_ref().is_some_and(|(m, _)| !m.lines.is_empty() || !m.points.is_empty());
        if resample == ResampleMode::Nearest || mercator || lines_or_points {
            // As rio-tiler does: the raster is read at the size its own resolution gives
            // for what was asked, the way GDAL's warp reads it, and brought to the
            // picture's size afterwards.
            let out = (width as usize, height as usize);
            let mut planes: Vec<Vec<f32>> = if resample != ResampleMode::Nearest {
                // Smoothed on a grid in metres, or under lines or points: the box renderer,
                // and the shape burned below.
                match resampled_planes(engine, &cog, bbox, mercator, out, &wanted, None, resample, unscale, nodata).await {
                    Ok(planes) => in_raster_type(planes, sample_type, unscale),
                    // The item's footprint meets the box but this raster does not.
                    Err(EngineError::NotFound(_)) => vec![vec![f32::NAN; out.0 * out.1]; wanted.len()],
                    Err(e) => return Err(e),
                }
            } else {
            let crs = engine.get_or_build_crs(&cog)?;
            let res = warped_resolution(&crs, &cog, mercator)
                .ok_or_else(|| EngineError::BadRequest("cannot place an asset in WGS84".into()))?;
            let native = part_dims(PartSize::Query { max_size: None, width: None, height: None }, bbox, res);
            let (w, h) = part_dims(size, bbox, res);
            let all = usize::from(full.samples_per_pixel);
            // A raster finer than the first item's, which set the picture's size, would be
            // read larger than an image may be: it is read at the picture's size instead.
            let own = if w > u64::from(MAX_PART_SIDE) || h > u64::from(MAX_PART_SIDE) || all as u64 * w * h > max_values as u64 {
                (width as usize, height as usize)
            } else {
                (w as usize, h as usize)
            };
            if all * own.0 * own.1 > max_values {
                return Err(EngineError::BadRequest(format!(
                    "{all} bands of an asset at {}x{} pixels are too many to hold; pass max_size, or width and height",
                    own.0, own.1
                )));
            }
            // One road whatever bands are asked for: see the tile's reading above.
            let read = match warp_nearest(engine, &cog, &crs, bbox, mercator, own, native, WarpPath::Direct, unscale, true, &[], true, nodata).await {
                Ok(read) => read,
                // The item's footprint meets the box but this raster does not.
                Err(EngineError::NotFound(_)) => vec![vec![f32::NAN; own.0 * own.1]; all],
                Err(e) => return Err(e),
            };
            let mut planes: Vec<Vec<f32>> = Vec::with_capacity(wanted.len());
            for band in &wanted {
                let plane = read.get(usize::from(*band) - 1).cloned().ok_or_else(|| {
                    EngineError::BadRequest("unexpected number of planes from the reader".into())
                })?;
                planes.push(resize_nearest(plane, own, out));
            }
            planes
            };
            if let Some((mask, inside)) = mask {
                // Worked out once for the picture, and not on the workers that serve requests.
                let inside = inside
                    .get_or_try_init(|| async {
                        let mask = mask.clone();
                        engine
                            .store
                            .run_heavy_cpu(move || {
                                // GDAL's all-touched rule, which is how rio-tiler burns a
                                // shape: a pixel is inside when its centre is, or when an
                                // edge passes through it. Each polygon is burned on its own,
                                // so two that overlap are their union.
                                let shape = rings_on_grid(&mask, bbox, out, mercator);
                                let burned = zonal::shape_cover_counts(&shape, out.0, out.1, 1).map_err(EngineError::BadRequest)?;
                                let inside: Vec<bool> = burned.into_iter().map(|n| n > 0).collect();
                                Ok::<_, EngineError>(inside)
                            })
                            .await?
                    })
                    .await?;
                for plane in &mut planes {
                    for (v, inside) in plane.iter_mut().zip(inside) {
                        if !inside {
                            *v = f32::NAN;
                        }
                    }
                }
            }
            return Ok((planes, sample_type));
        }
        // The renderer takes the request's own `nodata` in place of the raster's, and burns the shape.
        let shape = mask.as_ref().map(|(mask, _)| mask.as_ref());
        let planes =
            resampled_planes(engine, &cog, bbox, false, (width as usize, height as usize), &wanted, shape, resample, unscale, nodata).await?;
        Ok((in_raster_type(planes, sample_type, unscale), sample_type))
    }
}

/// The bands one item brings to a tile.
pub(super) struct ItemBands {
    pub(super) bands: Vec<Vec<f32>>,
    /// How many bands were read to make them.
    pub(super) stacked: usize,
    /// Whether they are the rasters' own whole numbers.
    pub(super) integer: bool,
    pub(super) sample_type: SampleType,
    /// The type that holds the numbers of every asset read; `sample_type` is the first's.
    pub(super) widest: SampleType,
}

/// What one asset brings: its planes, its sample type, and whether they are its own numbers.
pub(super) type AssetRead = (Vec<Vec<f32>>, SampleType, bool);

/// A read under way.
pub(super) type Reading<'a, T> = std::pin::Pin<Box<dyn Future<Output = Result<T, EngineError>> + Send + 'a>>;

/// Band math over whole planes, in double precision; a result that is not a number is no data.
pub(super) fn band_math(expression: &str, bands: &[Vec<f32>]) -> Result<Vec<Vec<f32>>, EngineError> {
    let program = Program::parse(expression, bands.len()).map_err(EngineError::BadRequest)?;
    if !program.plain() {
        return Err(EngineError::BadRequest(format!(
            "expression '{expression}' is read on points and statistics; pictures and arrays take arithmetic and the functions of one argument"
        )));
    }
    let len = bands.first().map_or(0, Vec::len);
    let mut out = vec![vec![f32::NAN; len]; program.len()];
    let mut pixel = vec![0f64; bands.len()];
    for i in 0..len {
        // A pixel with no band at all, which is most of an empty tile, has no result
        // either: nothing is worked out for it.
        let mut any = false;
        for (value, band) in pixel.iter_mut().zip(bands) {
            *value = f64::from(band[i]);
            any |= !band[i].is_nan();
        }
        if !any {
            continue;
        }
        for (part, plane) in out.iter_mut().enumerate() {
            let v = program.eval(part, &pixel);
            if v.is_finite() {
                plane[i] = cogzilla_kernel::band_math_nan_to_num(v as f32);
            }
        }
    }
    Ok(out)
}

impl PlanesTile {
    /// One asset's bands over the tile, read on its own grid, with its own options applied.
    pub(super) async fn asset(
        &self,
        engine: &TileEngine,
        href: &str,
        spec: &AssetSpec,
    ) -> Result<AssetRead, EngineError> {
        let wanted: &[u16] = match (&spec.expression, &spec.indexes) {
            (None, Some(indexes)) => indexes,
            _ => &[],
        };
        // Each asset may take its share of what an item may hold.
        let (planes, sample_type) =
            self.window
                .read(engine, href, wanted, self.resampling, self.reproject, MAX_PLANE_VALUES / self.assets.len().max(1), self.pool, self.nodata)
                .await?;
        let planes = match &spec.expression {
            Some(expression) => band_math(expression, &planes)?,
            None => planes,
        };
        if self.as_band && planes.len() != 1 {
            return Err(EngineError::BadRequest("Can't use `asset_as_band` for multibands asset".into()));
        }
        Ok((planes, sample_type, spec.expression.is_none()))
    }

    /// One item's bands over the tile: its assets read together, stacked in the order asked
    /// for, then the request's band math.
    pub(super) async fn item(&self, engine: &TileEngine, hrefs: &[String]) -> Result<ItemBands, EngineError> {
        let mut reads: Vec<Reading<'_, AssetRead>> = Vec::with_capacity(hrefs.len());
        for (href, spec) in hrefs.iter().zip(&self.assets) {
            reads.push(Box::pin(self.asset(engine, href, spec)));
        }
        let parts = futures_util::future::try_join_all(reads).await?;
        let sample_type = parts.first().map_or(SampleType::Uint8, |(_, st, _)| *st);
        // The one type that holds every asset's numbers, as numpy stacks them.
        let widest = parts.iter().map(|(_, st, _)| *st).reduce(wider_type).unwrap_or(sample_type);
        let integer = self.expression.is_none()
            && !self.window.unscale()
            && parts.iter().all(|(_, st, own)| *own && !matches!(st, SampleType::Float32 | SampleType::Float64));
        let stacked: usize = parts.iter().map(|(planes, _, _)| planes.len()).sum();
        if stacked > MAX_BANDS_PER_ITEM {
            return Err(EngineError::BadRequest(format!(
                "{stacked} bands per item are too many for a tile (at most {MAX_BANDS_PER_ITEM}); choose bands with `bidx`"
            )));
        }
        let mut bands: Vec<Vec<f32>> = parts.into_iter().flat_map(|(planes, _, _)| planes).collect();
        if let Some(expression) = &self.expression {
            bands = band_math(expression, &bands)?;
        }
        Ok(ItemBands { bands, stacked, integer, sample_type, widest })
    }

    /// The mosaic of the items' bands, and the first raster's sample type. Items are read
    /// up to eight at once and taken in order; only `first` stops before the last of them.
    pub(super) async fn mosaic(
        &self,
        engine: &TileEngine,
        scenes: &[Vec<String>],
    ) -> Result<Option<(Selected, SampleType, SampleType)>, EngineError> {
        use futures_util::StreamExt;
        let pixels = self.window.pixels();
        let mut reading: futures_util::stream::FuturesOrdered<Reading<'_, ItemBands>> =
            futures_util::stream::FuturesOrdered::new();
        let mut next = 0;
        let mut fold: Option<(Fold, SampleType, SampleType)> = None;
        // A tile's planes are small, and its items are read eight at once from the start.
        // An image's can be large: its first item is read alone, and how many follow at
        // once is set by what that one took.
        // So can a tile's above 512 pixels a side, which is read as an image is.
        let small = matches!(self.window, Window::Tile(_)) && pixels <= 512 * 512;
        let mut ahead = if small { MOSAIC_SCENES_AHEAD } else { 1 };
        loop {
            while reading.len() < ahead && next < scenes.len() {
                reading.push_back(Box::pin(self.item(engine, &scenes[next])));
                next += 1;
            }
            let Some(item) = reading.next().await else {
                break;
            };
            let item = item?;
            if !small {
                ahead = (2 * MAX_PLANE_VALUES / (item.stacked.max(item.bands.len()).max(1) * pixels).max(1))
                    .clamp(1, MOSAIC_SCENES_AHEAD);
            }
            let (fold, _, _) = match &mut fold {
                Some(fold) => fold,
                None => {
                    let bands = item.bands.len();
                    if bands == 0 || (self.selection.by_last_band() && bands < 2) {
                        return Err(EngineError::BadRequest(
                            "pixel_selection by the last band needs at least two bands".into(),
                        ));
                    }
                    let new = fold_within_limits::<f32>(
                        self.selection,
                        self.quality_expr.as_deref(),
                        scenes.len(),
                        bands,
                        pixels,
                        item.integer,
                        true,
                    )?;
                    fold.insert((new.absent_as(self.nodata.unwrap_or(0.0)), item.sample_type, item.widest))
                }
            };
            if item.bands.len() != fold.bands() {
                return Err(EngineError::BadRequest(
                    "the items under the tile do not have the same number of bands".into(),
                ));
            }
            fold.add(item.bands.iter().flatten().copied());
            // More bands than a picture has are refused whatever the other items hold, so
            // none of them is read; the first is kept to say how the refusal is worded.
            let left = match self.selection {
                Selection::Count => 1,
                method if method.by_last_band() => fold.bands() - 1,
                _ => fold.bands(),
            };
            if fold.is_done() || (left > 3 && !self.array) {
                break;
            }
        }
        let (w, h) = self.window.dims();
        Ok(fold.and_then(|(fold, sample_type, widest)| {
            fold.try_gpu_composite(&engine.tiler, w, h)
                .or_else(|| fold.finish())
                .map(|selected| (selected, sample_type, widest))
        }))
    }
}

/// How the bands a mosaic of planes leaves are to be shown.
pub(super) struct Look<'a> {
    pub(super) rescale: &'a [(f32, f32)],
    pub(super) colormap: ColormapName,
    /// The request's own colour map, given as JSON: classes or intervals of values.
    pub(super) custom: Option<&'a MosaicColormap>,
    pub(super) formula: Option<&'a cogzilla_kernel::ColorFormula>,
    /// The format asked for and its media type; `None` leaves it to the mask.
    pub(super) asked: Option<(OutputFormat, &'static str)>,
    pub(super) jpeg_quality: u8,
    pub(super) return_mask: bool,
    /// Whether a colour map was named: one band is then a picture in colour, not a grey one.
    pub(super) mapped: bool,
}

impl PlanesTile {
    /// The mosaic as a picture of `width` by `height`, which is the window's size.
    pub(super) async fn picture(
        &self,
        engine: &TileEngine,
        scenes: &[Vec<String>],
        width: usize,
        height: usize,
        look: &Look<'_>,
    ) -> Result<(Bytes, &'static str), EngineError> {
        // An asset's band math, as the request's own (see `band_math`), is plain arithmetic
        // on a picture or an array.
        for expression in self.assets.iter().filter_map(|a| a.expression.as_deref()) {
            if Program::parse(expression, usize::from(u16::MAX)).is_ok_and(|p| !p.plain()) {
                return Err(EngineError::BadRequest(format!(
                    "expression '{expression}' is read on points and statistics; pictures and arrays take arithmetic and the functions of one argument"
                )));
            }
        }
        let pixels = width * height;
        let mut formula = look.formula;
        let (rgba, bands, full) = match self.mosaic(engine, scenes).await? {
            None => (vec![0u8; pixels * 4], 1, false),
            Some((selected, sample_type, widest)) => {
                // Without `rescale`: the type's own range for a raster's numbers, and band math
                // as the renderer draws it: three results (`b3;b2;b1`) in the range of the
                // raster they were read from, one (an index such as `(b2-b1)/(b2+b1)`) from -1
                // to 1. (TiTiler, without `rescale`, stretches the result type's whole range:
                // every pixel 127, or 0.)
                let math = self.expression.is_some() || self.assets.iter().any(|a| a.expression.is_some());
                let default = match (math, selected.bands) {
                    (false, bands) => crate::http::default_rescale_for_dtype(sample_type, bands == 1),
                    (true, 3) => crate::http::default_rescale_for_dtype(widest, false),
                    (true, _) => (-1.0, 1.0),
                };
                // A pixel is there when any band of it is.
                let per_band = selected.values.len() / selected.bands.max(1);
                let full =
                    (0..per_band).all(|i| selected.values.iter().skip(i).step_by(per_band).any(|v| !v.is_nan()));
                // The driver TiTiler would have tried: the one asked for, or JPEG when
                // every pixel is there and PNG when not.
                let driver = match look.asked {
                    Some((OutputFormat::Jpeg { .. }, _)) => "JPEG",
                    Some((OutputFormat::Webp { .. }, _)) => "WEBP",
                    Some(_) => "PNG",
                    None if full => "JPEG",
                    None => "PNG",
                };
                if look.custom.is_some() && selected.bands != 1 {
                    return Err(EngineError::BadRequest("Source data must be 1 band".into()));
                }
                // An array of the values as they are, when nothing was asked that turns
                // them into a picture's bytes.
                let shown = !look.rescale.is_empty() || look.mapped || look.custom.is_some() || look.formula.is_some();
                // The type those values are in, resolved through the shared ArrayRule (#538).
                let kind = || {
                    let math_of = || {
                        self.expression
                            .iter()
                            .chain(self.assets.iter().filter_map(|a| a.expression.as_ref()))
                    };
                    ArrayRule::Selection {
                        unscale: self.window.unscale(),
                        selection: self.selection,
                        index: self.index,
                    }
                    .kind_with_exprs(&[widest], math.then(math_of))
                    .unwrap_or(widest)
                };
                // A PNG holds 16 bits as well as 8: bands of 16-bit whole numbers, asked for
                // as a PNG and as they are, are written so, as GDAL writes them for TiTiler.
                // It has room for four samples a pixel, the mask among them.
                if let (Some((OutputFormat::Png, content_type)), false, 1..=4) =
                    (look.asked, shown, selected.bands + usize::from(look.return_mask))
                    && matches!(kind(), SampleType::Uint12 | SampleType::Uint16)
                {
                    return Ok((crate::http::png_of_16_bits(&selected.values, selected.bands, width, height, look.return_mask), content_type));
                }
                if let (Some((OutputFormat::Npy, content_type)), false) = (look.asked, shown) {
                    let kind = kind();
                    return Ok((npy_array(&selected.values, selected.bands, width, height, kind, look.return_mask, self.nodata), content_type));
                }
                // An array of rescaled values and nothing else: each band's bytes, however
                // many bands there are.
                if matches!(look.asked, Some((OutputFormat::Npy, _))) && !look.mapped && look.custom.is_none() && look.formula.is_none() {
                    // One range for each band when there are as many; the first for all otherwise.
                    let range = |band: usize| match look.rescale {
                        [] => default,
                        several if several.len() == selected.bands => several[band],
                        several => several[0],
                    };
                    let values: Vec<f32> = selected
                        .values
                        .chunks(per_band.max(1))
                        .enumerate()
                        .flat_map(|(band, plane)| {
                            let (min, max) = range(band);
                            plane.iter().map(move |v| if v.is_nan() { f32::NAN } else { f32::from(rescale_byte(*v, min, max)) })
                        })
                        .collect();
                    let content_type = look.asked.map_or("application/x-binary", |(_, ct)| ct);
                    return Ok((npy_array(&values, selected.bands, width, height, SampleType::Uint8, look.return_mask, None), content_type));
                }
                // One band under a colour map takes the formula before the map; the
                // formula is then done with.
                let before_map = formula.filter(|_| {
                    selected.bands == 1 && (look.mapped || look.custom.is_some())
                });
                if before_map.is_some() {
                    formula = None;
                }
                let rgba = paint_bands(&selected, pixels, look.rescale, default, look.colormap, look.custom, before_map).map_err(|bands| {
                    EngineError::BadRequest(format!(
                        "Could not encode array of shape ({bands},{height},{width}) and of datatype `uint8` using {driver} driver"
                    ))
                })?;
                // Under a colour map of the request's own, a pixel is there when its colour
                // is not wholly transparent: that is the mask TiTiler picks a format by.
                let full = if look.custom.is_some() { rgba.chunks_exact(4).all(|p| p[3] != 0) } else { full };
                (rgba, selected.bands, full)
            }
        };
        // With no format asked for, the mask decides it. Two bands carry theirs as a third,
        // so their picture is never transparent and cannot say.
        let asked = match look.asked {
            Some(asked) => asked,
            None => parse_ext_format(if full { "jpg" } else { "png" }, None, look.jpeg_quality)?,
        };
        // Two bands and a mask are three bands to GDAL, and JPEG has no such picture.
        if bands == 2 && matches!(asked.0, OutputFormat::Jpeg { .. }) {
            return Err(EngineError::BadRequest(format!(
                "Could not encode array of shape (2,{height},{width}) and of datatype `uint8` using JPEG driver"
            )));
        }
        let grey = bands == 1 && !look.mapped && look.custom.is_none();
        // An array of a picture: its bytes, band by band, and the mask as a band of its own.
        if let (OutputFormat::Npy, content_type) = asked {
            let mut rgba = rgba;
            if let Some(formula) = formula {
                formula.apply_buffer_in_place(&mut rgba, 4);
            }
            let shown = if grey { 1 } else { 3 };
            let mut values = Vec::with_capacity(shown * pixels);
            for band in 0..shown {
                values.extend(rgba.chunks_exact(4).map(|p| if p[3] == 0 { f32::NAN } else { f32::from(p[band]) }));
            }
            return Ok((npy_array(&values, shown, width, height, SampleType::Uint8, look.return_mask, None), content_type));
        }
        encode_picture(rgba, width, height, formula, Some(asked), look.jpeg_quality, look.return_mask, grey)
    }
}

#[allow(clippy::too_many_arguments)]
async fn raster_planes(
    engine: &TileEngine,
    uri: &str,
    bands_1based: &[u16],
    req: &crate::engine::TileRequest,
    resampling: ResampleMode,
    reproject: ResampleMode,
    nodata: Option<f32>,
) -> Result<(Vec<Vec<f32>>, cogzilla_raster::SampleType), EngineError> {
    let cog = engine.store.with_nodata(&engine.store.open_uri(uri).await?, nodata);
    let full = cog.index.full_res();
    let sample_type = full.sample_type;
    let wanted =
        cogzilla_tiler::mosaic::wanted_bands(full.samples_per_pixel, full.extra_samples.len(), bands_1based)?;
    let mut one = req.clone();
    one.format = OutputFormat::RawF32;
    one.resample = match engine.get_or_build_crs(&cog)? {
        cogzilla_proj::CrsModel::Epsg3857 => resampling,
        _ => reproject,
    };
    let pixels = (req.tile_size as usize).pow(2);
    let mut planes = Vec::with_capacity(wanted.len());
    for band in &wanted {
        one.bands = BandRequest::Single {
            band_1based: *band,
            rescale: (0.0, 255.0),
            colormap: cogzilla_kernel::ColormapName::Grayscale,
        };
        let values = engine.render_tile(&cog, &one).await?;
        if values.len() != pixels * 4 {
            return Err(EngineError::BadRequest(
                "unexpected plane size from the renderer".into(),
            ));
        }
        planes.push(
            values
                .chunks_exact(4)
                .map(|v| f32::from_le_bytes([v[0], v[1], v[2], v[3]]))
                .collect(),
        );
    }
    Ok((planes, sample_type))
}


