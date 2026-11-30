//! [`MosaicReader<S, C>`] and 2..=4-window [`MosaicDiffReader<S, C>`] implementing [`DatasetReader`].

use std::sync::Arc;

use cogzilla_kernel::pixel_selection::{Fold, Selected, Selection};
use cogzilla_catalog::{CatalogQuery, SceneCatalog, wgs84_bbox_to_3857};
use cogzilla_kernel::ExprProgram;
use cogzilla_proj::CrsModel;
use cogzilla_raster::SampleType;
use cogzilla_tms::GeoBox;
use futures_util::future::try_join_all;

use crate::block_store::CogBlockStore;
use crate::buffer::{BandMeta, RasterBuffer, RasterMask, RasterPlanes, RasterStorage};
use crate::cog::{TileDispatch, TilerContext, block_in_place_if_multithread};
use crate::cog_reader::CogReader;
use crate::error::TilerError;
use crate::mosaic::engine::{
    MOSAIC_SCENES_AHEAD, catalog_err_to_tiler, is_skippable_scene_error,
};
use crate::mosaic::gpu::FoldGpuExt;
use crate::plan::{
    BandSelection, DatasetInfo, DatasetStatistics, DatasetStatsOpts, EncodedOutput, PointOpts,
    PointResult, ReadOpts, RenderPath, RenderPlan, RenderStyle, TilerOutputFormat,
};
use crate::reader::{DatasetReader, encode_raster_buffer, render_via_read};
use crate::stac::item::{
    EpochFootprintMode, MAX_STAC_EPOCHS, inspect_temporal_window_expr, rewrite_temporal_window_expr,
};
use crate::stac::multi_asset::eval_expr_on_planes;

/// Query & compositing configuration for [`MosaicReader`].
#[derive(Debug, Clone)]
pub struct MosaicQuery {
    /// Optional CQL2 filter expression forwarded to the scene catalog (default: `None`).
    pub cql2_filter: Option<String>,
    /// Optional CQL2 filter encoding language, e.g. `"cql2-text"` or `"cql2-json"`
    /// (default: `None`).
    pub cql2_filter_lang: Option<String>,
    /// Optional RFC 3339 timestamp or `"start/end"` interval filter (default: `None`).
    pub datetime: Option<String>,
    /// STAC collection IDs to restrict scene queries to; empty queries all collections
    /// (default: empty).
    pub collections: Vec<String>,
    /// Ordered STAC asset keys to stack per scene; empty uses each scene's primary asset
    /// (default: empty).
    pub assets: Vec<String>,
    /// Per-pixel compositing reducer across overlapping scenes (default: [`Selection::First`]).
    pub pixel_selection: Selection,
    /// Optional band-math quality scoring expression used by `Selection::QualityHigh` and
    /// `Selection::QualityLow` (default: `None`).
    pub quality_expr: Option<String>,
    /// Optional upper bound on catalog items scanned per spatial query (default: `None`).
    pub scan_limit: Option<usize>,
    /// Optional override for catalog datetime ordering: `Some(true)` sorts newest-first,
    /// `Some(false)` disables datetime sorting, and `None` uses the catalog default
    /// (default: `None`).
    pub sort_by_datetime: Option<bool>,
    /// Maximum number of resolved scenes evaluated per tile or bounding-box request
    /// (default: `64`).
    pub max_scenes: usize,
    /// When `true`, skip non-fatal per-asset I/O or decode errors and continue compositing
    /// remaining scenes (default: `true`).
    pub tolerate_asset_failure: bool,
    /// Memory ceiling in bytes for pixel-selection fold buffers
    /// (default: `256 * 1024 * 1024`, i.e. 256 MiB).
    pub max_fold_bytes: usize,
}

impl Default for MosaicQuery {
    fn default() -> Self {
        Self {
            cql2_filter: None,
            cql2_filter_lang: None,
            datetime: None,
            collections: Vec::new(),
            assets: Vec::new(),
            pixel_selection: Selection::First,
            quality_expr: None,
            scan_limit: None,
            sort_by_datetime: None,
            max_scenes: 64,
            tolerate_asset_failure: true,
            max_fold_bytes: 256 * 1024 * 1024,
        }
    }
}

/// Result of a fast-path [`MosaicReader::try_render_fast_scenes`] call, including any failed
/// asset URLs for HTTP `X-Failed-Assets` reporting.
#[derive(Debug, Clone)]
pub struct MosaicRenderReport {
    /// Encoded tile payload, MIME content type, and execution path.
    pub output: EncodedOutput,
    /// Asset URLs that encountered non-fatal errors and were skipped during compositing.
    pub failed_assets: Vec<String>,
}

/// Per-scene point sample returned by [`MosaicReader::point_assets`] (for TiTiler
/// `/mosaicjson/point/{lon},{lat}` parity).
#[derive(Debug, Clone)]
pub struct MosaicAssetPoint {
    /// Scene identifier (STAC item ID, or joined asset href when ID is absent).
    pub name: String,
    /// Sampled value per band in 1-based band order; `None` indicates nodata or masked pixels.
    pub values: Vec<Option<f64>>,
    /// Band names aligned 1-to-1 with `values` (e.g. `"b1"`, `"b2"`).
    pub band_names: Vec<String>,
    /// Band or asset descriptions aligned 1-to-1 with `values`.
    pub band_descriptions: Vec<String>,
}

/// Spatial mosaic reader combining a [`TilerContext<S>`], a pluggable [`SceneCatalog`], and a
/// [`MosaicQuery`], supporting `MOSAIC_SCENES_AHEAD` short-circuiting, full `Fold` stack reducers
/// (`First`, `Highest`, `Lowest`, `Mean`, `Median`, `Stdev`, `Percentile`, `Medoid`, `Iqr`,
/// `Count`, `LastBand*`, `QualityHigh`/`QualityLow`), and GPU compositing via [`FoldGpuExt`].
pub struct MosaicReader<S: CogBlockStore, C: SceneCatalog + ?Sized = dyn SceneCatalog> {
    /// Shared tiler context providing block store, caches, and optional GPU backend.
    pub ctx: Arc<TilerContext<S>>,
    /// Spatial scene catalog queried for intersecting assets.
    pub catalog: Arc<C>,
    /// Filtering, asset selection, and pixel-compositing parameters.
    pub query: MosaicQuery,
    /// Optional explicit WGS84 `[min_lon, min_lat, max_lon, max_lat]` bounds overriding
    /// catalog-derived bounds.
    pub bounds_wgs84: Option<[f64; 4]>,
    /// Minimum WebMercator XYZ tile zoom level reported by [`DatasetReader::info`].
    pub minzoom: u8,
    /// Maximum WebMercator XYZ tile zoom level reported by [`DatasetReader::info`].
    pub maxzoom: u8,
}

impl<S: CogBlockStore, C: SceneCatalog + ?Sized> std::fmt::Debug for MosaicReader<S, C> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MosaicReader")
            .field("query", &self.query)
            .field("bounds_wgs84", &self.bounds_wgs84)
            .field("minzoom", &self.minzoom)
            .field("maxzoom", &self.maxzoom)
            .finish_non_exhaustive()
    }
}

impl<S: CogBlockStore, C: SceneCatalog + ?Sized> MosaicReader<S, C> {
    /// Create a [`MosaicReader`] deriving its initial zoom range from `catalog`.
    pub fn new(ctx: Arc<TilerContext<S>>, catalog: Arc<C>, query: MosaicQuery) -> Self {
        let minzoom = catalog.minzoom();
        let maxzoom = catalog.maxzoom();
        Self {
            ctx,
            catalog,
            query,
            bounds_wgs84: None,
            minzoom,
            maxzoom,
        }
    }

    /// Override the WGS84 `[min_lon, min_lat, max_lon, max_lat]` bounds reported by
    /// [`DatasetReader::info`].
    pub fn with_bounds_wgs84(mut self, bounds: [f64; 4]) -> Self {
        self.bounds_wgs84 = Some(bounds);
        self
    }

    /// Override the `[minzoom, maxzoom]` WebMercator XYZ zoom range reported by
    /// [`DatasetReader::info`].
    pub fn with_zoom_range(mut self, minzoom: u8, maxzoom: u8) -> Self {
        self.minzoom = minzoom;
        self.maxzoom = maxzoom;
        self
    }

    async fn read_scene_planes(
        ctx: &Arc<TilerContext<S>>,
        hrefs: &[String],
        geobox: &GeoBox,
        base_opts: &ReadOpts,
    ) -> Result<(Vec<f32>, usize, SampleType), TilerError> {
        let w = geobox.width as usize;
        let h = geobox.height as usize;
        let n = w * h;

        if hrefs.len() == 1 {
            let reader = CogReader::open(Arc::clone(ctx), &hrefs[0]).await?;
            let st = reader.info().sample_type;
            let buf = reader.read(geobox, base_opts).await?;
            let nb = buf.bands().max(1);
            let alpha = buf.mask.to_alpha_vec(n);
            let mut flat = Vec::with_capacity(nb * n);
            for b in 0..nb {
                let mut p = buf.band_to_f32(b).unwrap_or_else(|| vec![f32::NAN; n]);
                for (v, &a) in p.iter_mut().zip(alpha.iter()) {
                    if a == 0 {
                        *v = f32::NAN;
                    }
                }
                flat.extend_from_slice(&p);
            }
            return Ok((flat, nb, st));
        }

        // Multi-asset scene: open each asset concurrently and stack band 1 of each.
        let single_opts = ReadOpts {
            bands: BandSelection::Indices(vec![1]),
            ..base_opts.clone()
        };
        let futs = hrefs.iter().map(|uri| {
            let ctx = Arc::clone(ctx);
            let opts = single_opts.clone();
            async move {
                let reader = CogReader::open(ctx, uri).await?;
                let st = reader.info().sample_type;
                let buf = reader.read(geobox, &opts).await?;
                Ok::<_, TilerError>((buf, st))
            }
        });
        let bufs = try_join_all(futs).await?;
        let nb = bufs.len();
        let st = bufs
            .first()
            .map(|(_, s)| *s)
            .unwrap_or(SampleType::Float32);
        let mut flat = Vec::with_capacity(nb * n);
        for (buf, _) in bufs {
            let alpha = buf.mask.to_alpha_vec(n);
            let mut p = buf.band_to_f32(0).unwrap_or_else(|| vec![f32::NAN; n]);
            for (v, &a) in p.iter_mut().zip(alpha.iter()) {
                if a == 0 {
                    *v = f32::NAN;
                }
            }
            flat.extend_from_slice(&p);
        }
        Ok((flat, nb, st))
    }

    async fn catalog_scene_hrefs(&self, geobox: &GeoBox) -> Result<Vec<Vec<String>>, TilerError> {
        let wgs = geobox.bounds_wgs84();
        let bbox_3857 = wgs84_bbox_to_3857(wgs);
        let grid = if self.query.pixel_selection == Selection::First {
            cogzilla_raster::coverage::SampleGrid::for_image(geobox.width, geobox.height, true)
        } else {
            None
        };
        let cq = CatalogQuery {
            bbox_3857,
            grid,
            assets: self.query.assets.clone(),
            datetime: self.query.datetime.clone(),
            collections: self.query.collections.clone(),
            filter: self.query.cql2_filter.clone(),
            filter_lang: self.query.cql2_filter_lang.clone(),
            scan_limit: self.query.scan_limit,
            sort_by_datetime: self.query.sort_by_datetime,
        };
        let scenes = self
            .catalog
            .query_scenes_3857_async(&cq)
            .await
            .map_err(catalog_err_to_tiler)?;

        Ok(scenes
            .iter()
            .filter_map(|s| s.resolve_hrefs(&self.query.assets, true))
            .take(self.query.max_scenes.max(1))
            .collect())
    }

    async fn composite_geobox(
        &self,
        geobox: &GeoBox,
        opts: &ReadOpts,
    ) -> Result<(RasterBuffer, usize, bool), TilerError> {
        let w = geobox.width as usize;
        let h = geobox.height as usize;
        let n_px = w * h;
        let scene_hrefs = self.catalog_scene_hrefs(geobox).await?;

        // Separate expression post-processing from per-scene band reading.
        let (scene_read_opts, post_exprs): (ReadOpts, Option<Vec<ExprProgram>>) = match &opts.bands
        {
            BandSelection::Expr(prog) => (
                ReadOpts {
                    bands: BandSelection::All,
                    ..opts.clone()
                },
                Some(vec![prog.clone()]),
            ),
            BandSelection::ExprMulti(progs) => (
                ReadOpts {
                    bands: BandSelection::All,
                    ..opts.clone()
                },
                Some(progs.clone()),
            ),
            _ => (opts.clone(), None),
        };

        let mut fold: Option<Fold<f32>> = None;
        let mut taken = 0usize;
        let mut scenes_evaluated = 0usize;
        let mut sample_type = SampleType::Float32;
        let method = self.query.pixel_selection;
        let max_bytes = self.query.max_fold_bytes;

        // Stream scenes in batches of `MOSAIC_SCENES_AHEAD` (starting with 1 for `First` so a
        // single covering scene opens zero extra scenes!).
        let mut idx = 0usize;
        let mut batch_size = if method == Selection::First {
            1usize
        } else {
            MOSAIC_SCENES_AHEAD
        };
        while idx < scene_hrefs.len() {
            let end = (idx + batch_size).min(scene_hrefs.len());
            let slice = &scene_hrefs[idx..end];
            idx = end;
            batch_size = (batch_size * 2).min(MOSAIC_SCENES_AHEAD);

            let futs = slice.iter().map(|hrefs| {
                let ctx = Arc::clone(&self.ctx);
                let opts = scene_read_opts.clone();
                async move {
                    let res = Self::read_scene_planes(&ctx, hrefs, geobox, &opts).await;
                    match res {
                        Ok(v) => Ok(Some(v)),
                        Err(e) if self.query.tolerate_asset_failure && is_skippable_scene_error(&e) => Ok(None),
                        Err(e) => Err(e),
                    }
                }
            });
            let batch_results = try_join_all(futs).await?;

            let mut done = false;
            for item in batch_results.into_iter().flatten() {
                let (flat, nb, st) = item;
                scenes_evaluated += 1;
                let f = match fold.as_mut() {
                    Some(f) => f,
                    None => {
                        sample_type = st;
                        let integer = !opts.unscale
                            && matches!(
                                st,
                                SampleType::Uint1
                                    | SampleType::Uint4
                                    | SampleType::Uint8
                                    | SampleType::Uint12
                                    | SampleType::Uint16
                                    | SampleType::Uint32
                                    | SampleType::Uint64
                                    | SampleType::Int8
                                    | SampleType::Int16
                                    | SampleType::Int32
                                    | SampleType::Int64
                            );
                        Fold::<f32>::check_working_limit(
                            method,
                            nb,
                            n_px,
                            max_bytes,
                            "mosaic width/height or band count",
                        )
                        .map_err(catalog_err_to_tiler)?;
                        let f = Fold::<f32>::new(method, nb, n_px, integer)
                            .with_quality_expr(self.query.quality_expr.as_deref())
                            .map_err(catalog_err_to_tiler)?;
                        fold.insert(f)
                    }
                };
                if flat.len() != f.bands() * n_px {
                    continue;
                }
                taken += 1;
                Fold::<f32>::check_held_limit(
                    method,
                    taken,
                    f.bands(),
                    n_px,
                    max_bytes,
                    "mosaic max_scenes or tile size",
                )
                .map_err(catalog_err_to_tiler)?;
                f.add(flat.into_iter());
                if f.is_done() {
                    done = true;
                    break;
                }
            }
            if done {
                break;
            }
        }

        let (selected, gpu_used): (Option<Selected<f32>>, bool) = match fold {
            Some(f) => {
                if let Some(gpu_sel) = f.try_gpu_composite(&self.ctx, geobox.width, geobox.height) {
                    (Some(gpu_sel), true)
                } else {
                    (
                        block_in_place_if_multithread(n_px >= 65_536, move || f.finish()),
                        false,
                    )
                }
            }
            None => (None, false),
        };

        let (mut planes, mut metas): (Vec<Vec<f32>>, Vec<BandMeta>) = match selected {
            Some(Selected { bands, values }) => {
                let mut ps = Vec::with_capacity(bands);
                let mut ms = Vec::with_capacity(bands);
                for b in 0..bands {
                    ps.push(values[b * n_px..(b + 1) * n_px].to_vec());
                    ms.push(BandMeta {
                        name: if method == Selection::Count {
                            "count".to_string()
                        } else {
                            format!("b{}", b + 1)
                        },
                        source_sample_type: sample_type,
                        ..Default::default()
                    });
                }
                (ps, ms)
            }
            None => (
                vec![vec![f32::NAN; n_px]],
                vec![BandMeta {
                    name: "b1".to_string(),
                    source_sample_type: SampleType::Float32,
                    ..Default::default()
                }],
            ),
        };

        if let Some(progs) = post_exprs {
            let mut expr_planes = Vec::with_capacity(progs.len());
            let mut expr_metas = Vec::with_capacity(progs.len());
            for (ei, prog) in progs.iter().enumerate() {
                let p = eval_expr_on_planes(prog, &planes, n_px)?;
                expr_planes.push(p);
                expr_metas.push(BandMeta {
                    name: format!("expr{}", ei + 1),
                    source_sample_type: SampleType::Float32,
                    ..Default::default()
                });
            }
            planes = expr_planes;
            metas = expr_metas;
        }

        let mut alpha = vec![255u8; n_px];
        let mut all_valid = true;
        for (i, a) in alpha.iter_mut().enumerate() {
            if planes.iter().any(|p| !p[i].is_finite()) {
                *a = 0;
                all_valid = false;
            }
        }
        let refs: Vec<&[f32]> = planes.iter().map(Vec::as_slice).collect();
        let data = RasterPlanes::from_f32_planes(&refs);
        Ok((
            RasterBuffer {
                geobox: geobox.clone(),
                storage: RasterStorage::ContiguousChw {
                    bands: planes.len(),
                    data,
                },
                mask: if all_valid {
                    RasterMask::AllValid
                } else {
                    RasterMask::AlphaU8(alpha)
                },
                band_meta: metas,
            },
            scenes_evaluated,
            gpu_used,
        ))
    }

    /// Read a [`RasterBuffer`] aligned to `geobox` and also return how many scenes were evaluated
    /// (useful for verifying `Selection::First` short-circuiting).
    pub async fn read_with_scene_count(
        &self,
        geobox: &GeoBox,
        opts: &ReadOpts,
    ) -> Result<(RasterBuffer, usize), TilerError> {
        let (buf, count, _) = self.composite_geobox(geobox, opts).await?;
        Ok((buf, count))
    }

    /// Fast-path front-to-back WebMercator XYZ tile render over pre-resolved `scenes`, preserving
    /// zero-decode JPEG/WebP passthrough, GPU/SIMD per-scene rendering, `color_formula`,
    /// `!return_mask`, and `X-Failed-Assets` reporting. Returns `Ok(None)` when the request
    /// requires the general pixel-selection / bbox fold renderer.
    pub async fn try_render_fast_scenes(
        &self,
        scenes: &[Vec<String>],
        geobox: &GeoBox,
        plan: &RenderPlan,
    ) -> Result<Option<MosaicRenderReport>, TilerError> {
        use cogzilla_kernel::OutputFormat;

        if self.query.pixel_selection != Selection::First
            || self.query.quality_expr.is_none().then_some(()).is_none()
            || plan.buffer_px != 0
            || plan.nodata_override.is_some()
            || plan.custom_colormap.is_some()
            || plan.ortho.is_explicitly_requested()
            || (geobox.width != 256 && geobox.width != 512)
        {
            return Ok(None);
        }
        let fmt = match plan.format {
            TilerOutputFormat::Raster(f) if !matches!(f, OutputFormat::Npy) => f,
            TilerOutputFormat::Auto => OutputFormat::Png,
            _ => return Ok(None),
        };
        let Some(tile) = crate::cog_reader::match_webmercator_xyz_tile(geobox) else {
            return Ok(None);
        };
        if matches!(plan.style, RenderStyle::Vector { .. } | RenderStyle::Speckle { .. })
            || (matches!(
                plan.style,
                RenderStyle::ExprRgb { .. }
                    | RenderStyle::ExprMulti { .. }
                    | RenderStyle::MultiBand { .. }
                    | RenderStyle::Pansharpen { .. }
            ) && !matches!(fmt, OutputFormat::RawF64 | OutputFormat::NpyF64))
            || (plan.color_formula.is_some()
                && !matches!(
                    plan.style,
                    RenderStyle::Rgb { .. }
                        | RenderStyle::SarRgb { .. }
                        | RenderStyle::LuptonRgb { .. }
                        | RenderStyle::ExprRgb { .. }
                        | RenderStyle::Terrain { .. }
                        | RenderStyle::Pansharpen { .. }
                ))
        {
            return Ok(None);
        }

        if scenes.is_empty() {
            return Ok(Some(MosaicRenderReport {
                output: EncodedOutput {
                    bytes: cogzilla_kernel::empty_tile_bytes(
                        geobox.width,
                        fmt,
                        plan.style.output_bands(),
                    ),
                    content_type: crate::encode::raster_content_type(fmt),
                    path: RenderPath::FusedCpu,
                },
                failed_assets: Vec::new(),
            }));
        }

        let needs_rgba_post = (plan.color_formula.is_some() || !plan.return_mask)
            && !matches!(
                fmt,
                OutputFormat::RawF32
                    | OutputFormat::RawF64
                    | OutputFormat::Npy
                    | OutputFormat::NpyF64
            );
        let dispatch = TileDispatch {
            tile,
            tile_size: geobox.width,
            style: &plan.style,
            resample: plan.resample,
            format: if needs_rgba_post { OutputFormat::RawRgba } else { fmt },
            unscale: plan.unscale,
        };
        let (raw, failed_assets) = self
            .ctx
            .render_mosaic_scenes_style_with_report(scenes, dispatch)
            .await?;
        let bytes = if needs_rgba_post {
            let dim = geobox.width as usize;
            if let Some(cf) = plan.color_formula.as_ref() {
                let mut buf = raw.to_vec();
                cf.apply_buffer_in_place(&mut buf, 4);
                crate::encode::encode_rgba_output(dim, dim, &buf, fmt, plan.return_mask)
            } else {
                crate::encode::encode_rgba_output(dim, dim, &raw, fmt, plan.return_mask)
            }
        } else {
            raw
        };
        Ok(Some(MosaicRenderReport {
            output: EncodedOutput {
                bytes,
                content_type: crate::encode::raster_content_type(fmt),
                path: RenderPath::FusedCpu,
            },
            failed_assets,
        }))
    }

    /// Sample each intersecting scene at `(lon, lat)` (with pre-computed WebMercator `(mx, my)`),
    /// returning per-scene point values via [`CogReader::point`] (for TiTiler `/mosaicjson/point`
    /// parity).
    pub async fn point_assets(
        &self,
        lon: f64,
        lat: f64,
        mx: f64,
        my: f64,
        opts: &PointOpts,
    ) -> Result<Vec<MosaicAssetPoint>, TilerError> {
        let cq = CatalogQuery {
            bbox_3857: [mx, my, mx, my],
            grid: None,
            assets: self.query.assets.clone(),
            datetime: self.query.datetime.clone(),
            collections: self.query.collections.clone(),
            filter: self.query.cql2_filter.clone(),
            filter_lang: self.query.cql2_filter_lang.clone(),
            scan_limit: self.query.scan_limit,
            sort_by_datetime: self.query.sort_by_datetime,
        };
        let scenes = self
            .catalog
            .query_scenes_3857_async(&cq)
            .await
            .map_err(catalog_err_to_tiler)?;

        let mut out = Vec::new();
        let mut opened_any = false;
        let mut last_open_err: Option<TilerError> = None;

        for scene_meta in scenes.into_iter().take(self.query.max_scenes.clamp(1, 16)) {
            let Some(hrefs) = scene_meta.resolve_hrefs(&self.query.assets, true) else {
                continue;
            };
            if hrefs.is_empty() {
                continue;
            }
            if hrefs.len() == 1 {
                let reader = match CogReader::open(Arc::clone(&self.ctx), &hrefs[0]).await {
                    Ok(r) => {
                        opened_any = true;
                        r
                    }
                    Err(e) if e.is_fatal() => return Err(e),
                    Err(TilerError::Io(io)) => {
                        last_open_err = Some(crate::error::asset_fetch_error(&hrefs[0], io));
                        continue;
                    }
                    Err(e) => {
                        last_open_err = Some(e);
                        continue;
                    }
                };
                match reader.point(lon, lat, opts).await {
                    Ok(pt) => {
                        let band_descriptions = pt.band_names.clone();
                        out.push(MosaicAssetPoint {
                            name: scene_meta.id.unwrap_or_else(|| hrefs[0].clone()),
                            values: pt.values,
                            band_names: pt.band_names,
                            band_descriptions,
                        });
                    }
                    Err(TilerError::NotFound(_)) => continue,
                    Err(e) => return Err(e),
                }
            } else {
                let mut combined_vals = Vec::with_capacity(hrefs.len());
                let mut combined_names = Vec::with_capacity(hrefs.len());
                let mut combined_descs = Vec::with_capacity(hrefs.len());
                let mut skip_scene = false;
                for (bi, href) in hrefs.iter().enumerate() {
                    let reader = match CogReader::open(Arc::clone(&self.ctx), href).await {
                        Ok(r) => {
                            opened_any = true;
                            r
                        }
                        Err(e) if e.is_fatal() => return Err(e),
                        Err(TilerError::Io(io)) => {
                            last_open_err = Some(crate::error::asset_fetch_error(href, io));
                            skip_scene = true;
                            break;
                        }
                        Err(e) => {
                            last_open_err = Some(e);
                            skip_scene = true;
                            break;
                        }
                    };
                    match reader.point(lon, lat, opts).await {
                        Ok(pt) => {
                            combined_vals.push(pt.values.first().copied().flatten());
                            combined_names.push(format!("b{}", bi + 1));
                            let desc = self
                                .query
                                .assets
                                .get(bi)
                                .cloned()
                                .unwrap_or_else(|| format!("b{}", bi + 1));
                            combined_descs.push(desc);
                        }
                        Err(TilerError::NotFound(_)) => {
                            skip_scene = true;
                            break;
                        }
                        Err(e) => return Err(e),
                    }
                }
                if skip_scene {
                    continue;
                }
                out.push(MosaicAssetPoint {
                    name: scene_meta.id.unwrap_or_else(|| hrefs.join(",")),
                    values: combined_vals,
                    band_names: combined_names,
                    band_descriptions: combined_descs,
                });
            }
        }
        if out.is_empty() {
            if !opened_any
                && let Some(err) = last_open_err
            {
                return Err(err);
            }
            return Err(TilerError::NoContent);
        }
        Ok(out)
    }
}

impl<S: CogBlockStore, C: SceneCatalog + ?Sized> DatasetReader for MosaicReader<S, C> {
    fn info(&self) -> DatasetInfo {
        DatasetInfo {
            bounds_wgs84: self
                .bounds_wgs84
                .or_else(|| self.catalog.bounds_wgs84())
                .unwrap_or([
                    -180.0,
                    -cogzilla_proj::WEB_MERCATOR_MAX_LAT,
                    180.0,
                    cogzilla_proj::WEB_MERCATOR_MAX_LAT,
                ]),
            minzoom: self.minzoom,
            maxzoom: self.maxzoom,
            width: 0,
            height: 0,
            band_count: 1,
            sample_type: SampleType::Float32,
            nodata: None,
            band_descriptions: Vec::new(),
            crs: None,
        }
    }

    fn read(
        &self,
        geobox: &GeoBox,
        opts: &ReadOpts,
    ) -> impl std::future::Future<Output = Result<RasterBuffer, TilerError>> + cogzilla_io::MaybeSend
    {
        let geobox = geobox.clone();
        let opts = opts.clone();
        async move { Ok(self.composite_geobox(&geobox, &opts).await?.0) }
    }

    fn render(
        &self,
        geobox: &GeoBox,
        plan: &RenderPlan,
    ) -> impl std::future::Future<Output = Result<EncodedOutput, TilerError>> + cogzilla_io::MaybeSend
    {
        let geobox = geobox.clone();
        let plan = plan.clone();
        async move {
            let target_geobox = if plan.buffer_px > 0 {
                geobox
                    .pad_pixels(plan.buffer_px)
                    .unwrap_or_else(|_| geobox.clone())
            } else {
                geobox.clone()
            };
            if let RenderStyle::Vector {
                band_1based,
                ref math,
                mode,
                spec,
                mvt_buffer,
                ..
            } = plan.style
            {
                let bands = match math {
                    Some(prog) => BandSelection::Expr(prog.clone()),
                    None => BandSelection::Indices(vec![band_1based]),
                };
                let read_opts = ReadOpts {
                    bands,
                    resample: plan.resample,
                    unscale: plan.unscale,
                    nodata_override: plan.nodata_override.map(f64::from),
                    return_mask: true,
                    ortho: plan.ortho.clone(),
                };
                let (buf, _, _) = self.composite_geobox(&target_geobox, &read_opts).await?;
                let plane = buf
                    .band_to_f32(0)
                    .ok_or_else(|| TilerError::BadRequest("missing vector source band".into()))?;
                let w = target_geobox.width as usize;
                let h = target_geobox.height as usize;
                let bounds = target_geobox.bounds();
                let step_x = (bounds[2] - bounds[0]) / (w.max(1) as f64);
                let step_y = -(bounds[3] - bounds[1]) / (h.max(1) as f64);
                let grid = cogzilla_raster::ContourGrid {
                    width: w,
                    height: h,
                    origin_x: bounds[0] + 0.5 * step_x,
                    origin_y: bounds[3] + 0.5 * step_y,
                    step_x,
                    step_y,
                    values: plane.into_iter().map(f64::from).collect(),
                };
                let vmode = match mode {
                    crate::plan::VectorExtractMode::Contours => {
                        crate::vector::VectorExtractMode::Contours
                    }
                    crate::plan::VectorExtractMode::Isobands => {
                        crate::vector::VectorExtractMode::Isobands
                    }
                    crate::plan::VectorExtractMode::Polygonize => {
                        crate::vector::VectorExtractMode::Polygonize
                    }
                };
                let cspec = crate::vector::ContourExtractSpec {
                    increment: f64::from(spec.increment),
                    minz: spec.minz.map(f64::from),
                    maxz: spec.maxz.map(f64::from),
                };
                return match plan.format {
                    TilerOutputFormat::Mvt => {
                        let bytes = crate::vector::extract_vector_mvt(
                            &grid,
                            geobox.bounds(),
                            vmode,
                            &cspec,
                            mvt_buffer,
                        )?;
                        Ok(EncodedOutput {
                            bytes: bytes::Bytes::from(bytes),
                            content_type: TilerOutputFormat::Mvt.content_type(),
                            path: RenderPath::FusedCpu,
                        })
                    }
                    _ => {
                        let bytes = crate::vector::extract_vector_geojson(
                            &grid,
                            &target_geobox.crs,
                            &CrsModel::Geographic,
                            vmode,
                            &cspec,
                        )?;
                        Ok(EncodedOutput {
                            bytes: bytes::Bytes::from(bytes),
                            content_type: TilerOutputFormat::GeoJson.content_type(),
                            path: RenderPath::FusedCpu,
                        })
                    }
                };
            }

            // Fast front-to-back mosaic tile path (`Selection::First` on WebMercator XYZ tiles):
            // composites scenes directly in styled RGBA/f32/f64 and preserves 1-scene zero-decode
            // JPEG/WebP passthrough and GPU/SIMD per-scene tile rendering.
            let raster_fmt = match plan.format {
                TilerOutputFormat::Raster(f) => Some(f),
                TilerOutputFormat::Auto => Some(cogzilla_kernel::OutputFormat::Png),
                _ => None,
            };
            if self.query.pixel_selection == Selection::First
                && self.query.quality_expr.is_none()
                && plan.buffer_px == 0
                && plan.nodata_override.is_none()
                && plan.custom_colormap.is_none()
                && plan.color_formula.is_none()
                && plan.return_mask
                && !plan.ortho.is_explicitly_requested()
                && let Some(fmt) = raster_fmt
                && let Some(tile) = crate::cog_reader::match_webmercator_xyz_tile(&target_geobox)
                && !matches!(
                    plan.style,
                    RenderStyle::ExprRgb { .. }
                        | RenderStyle::ExprMulti { .. }
                        | RenderStyle::Pansharpen { .. }
                        | RenderStyle::MultiBand { .. }
                        | RenderStyle::Vector { .. }
                )
            {
                let scene_hrefs = self.catalog_scene_hrefs(&target_geobox).await?;
                if scene_hrefs.is_empty() {
                    return Ok(EncodedOutput {
                        bytes: cogzilla_kernel::empty_tile_bytes(
                            target_geobox.width,
                            fmt,
                            plan.style.output_bands(),
                        ),
                        content_type: crate::encode::raster_content_type(fmt),
                        path: RenderPath::FusedCpu,
                    });
                }
                let dispatch = TileDispatch {
                    tile,
                    tile_size: target_geobox.width,
                    style: &plan.style,
                    resample: plan.resample,
                    format: fmt,
                    unscale: plan.unscale,
                };
                let (bytes, path) = self
                    .ctx
                    .render_mosaic_scenes_style_with_path(
                        &scene_hrefs,
                        dispatch,
                        self.query.tolerate_asset_failure,
                    )
                    .await?;
                return Ok(EncodedOutput {
                    bytes,
                    content_type: crate::encode::raster_content_type(fmt),
                    path,
                });
            }

            // General pixel-selection / arbitrary-CRS mosaic fallback (uses GPU fold when active).
            let bands = match &plan.style {
                RenderStyle::SingleBand { band_1based, .. } => {
                    BandSelection::Indices(vec![*band_1based])
                }
                RenderStyle::Rgb { bands_1based, .. } => {
                    BandSelection::Indices(bands_1based.to_vec())
                }
                RenderStyle::MultiBand { bands_1based } => {
                    BandSelection::Indices(bands_1based.clone())
                }
                RenderStyle::ExprVm { prog, .. } => BandSelection::Expr(prog.clone()),
                RenderStyle::ExprRgb { progs, .. } => BandSelection::ExprMulti(progs.to_vec()),
                RenderStyle::ExprMulti { progs } => BandSelection::ExprMulti(progs.clone()),
                other => {
                    return Err(TilerError::NotImplemented(format!(
                        "MosaicReader fallback render does not support style {}",
                        other.variant_name()
                    )));
                }
            };
            let read_opts = ReadOpts {
                bands,
                resample: plan.resample,
                unscale: plan.unscale,
                nodata_override: plan.nodata_override.map(f64::from),
                return_mask: plan.return_mask,
                ortho: plan.ortho.clone(),
            };
            let (buf, _, gpu_used) = self.composite_geobox(&target_geobox, &read_opts).await?;
            let mut out = encode_raster_buffer(&buf, &plan)?;
            if gpu_used {
                out.path = RenderPath::Gpu;
            }
            Ok(out)
        }
    }

    fn point(
        &self,
        lon: f64,
        lat: f64,
        opts: &PointOpts,
    ) -> impl std::future::Future<Output = Result<PointResult, TilerError>> + cogzilla_io::MaybeSend
    {
        let opts = opts.clone();
        async move {
            let eps = 1e-4;
            let geobox = GeoBox::from_bbox(
                [lon - eps, lat - eps, lon + eps, lat + eps],
                CrsModel::Geographic,
                1,
                1,
            )?;
            let read_opts = ReadOpts {
                bands: BandSelection::All,
                resample: cogzilla_kernel::ResampleMode::Nearest,
                unscale: opts.unscale,
                nodata_override: opts.nodata_override.map(f64::from),
                return_mask: true,
                ortho: opts.ortho.clone(),
            };
            let (buf, _, _) = self.composite_geobox(&geobox, &read_opts).await?;
            let alpha = buf.mask.to_alpha_vec(1);
            let mut values = Vec::with_capacity(buf.bands());
            let mut band_names = Vec::with_capacity(buf.bands());
            for b in 0..buf.bands() {
                let v = if alpha[0] != 0 {
                    buf.band_to_f32(b)
                        .and_then(|p| p.first().copied())
                        .filter(|x| x.is_finite())
                        .map(f64::from)
                } else {
                    None
                };
                values.push(v);
                band_names.push(
                    buf.band_meta
                        .get(b)
                        .map(|m| m.name.clone())
                        .unwrap_or_else(|| format!("b{}", b + 1)),
                );
            }
            Ok(PointResult {
                coordinates: [lon, lat],
                values,
                band_names,
            })
        }
    }

    fn statistics(
        &self,
        opts: &DatasetStatsOpts,
    ) -> impl std::future::Future<Output = Result<DatasetStatistics, TilerError>> + cogzilla_io::MaybeSend
    {
        let bounds = self.info().bounds_wgs84;
        let opts = opts.clone();
        async move {
            let dim = opts.max_size.clamp(16, 1024);
            let geobox = GeoBox::from_bbox(bounds, CrsModel::Geographic, dim, dim)?;
            let read_opts = ReadOpts {
                bands: BandSelection::All,
                unscale: opts.unscale,
                nodata_override: opts.nodata_override.map(f64::from),
                ortho: opts.ortho.clone(),
                ..Default::default()
            };
            let (buf, _, _) = self.composite_geobox(&geobox, &read_opts).await?;
            let n = buf.pixels();
            let alpha = buf.mask.to_alpha_vec(n);
            let mut stats = DatasetStatistics::new();
            for b in 0..buf.bands() {
                let vals = buf.band_to_f32(b).unwrap_or_default();
                let valid: Vec<f32> = vals
                    .into_iter()
                    .zip(alpha.iter())
                    .filter_map(|(v, &a)| (a != 0 && v.is_finite()).then_some(v))
                    .collect();
                let name = buf
                    .band_meta
                    .get(b)
                    .map(|m| m.name.clone())
                    .unwrap_or_else(|| format!("b{}", b + 1));
                let jv = cogzilla_zonal::compute_f32_band_stats(&valid, &name, &opts.stats);
                stats
                    .bands
                    .insert(format!("b{}", b + 1), json_to_band_stats(&jv));
            }
            Ok(stats)
        }
    }
}

/// One temporal window specification (`datetime_a..d`) for [`MosaicDiffReader`].
#[derive(Debug, Clone)]
pub struct MosaicWindowSpec {
    /// RFC 3339 timestamp or `"start/end"` interval for this temporal window.
    pub datetime: String,
    /// Per-pixel compositing reducer applied to scenes within this temporal window.
    pub pixel_selection: Selection,
    /// Optional band-math quality scoring expression for quality-based pixel selection.
    pub quality_expr: Option<String>,
}

impl MosaicWindowSpec {
    /// Construct a [`MosaicWindowSpec`] for `datetime` and `pixel_selection` with no quality expression.
    pub fn new(datetime: impl Into<String>, pixel_selection: Selection) -> Self {
        Self {
            datetime: datetime.into(),
            pixel_selection,
            quality_expr: None,
        }
    }
}

/// Multi-window (`2..=4` ordered windows `datetime_a..d`) mosaic change-detection reader
/// supporting `t1_`..`t4_` `ExprVM` change expressions (`dNBR`, `dNDVI`, `where(...)` `Union` mode)
/// over any [`SceneCatalog`] (including `cogzilla_catalog::GeoparquetCatalog`).
pub struct MosaicDiffReader<S: CogBlockStore, C: SceneCatalog + ?Sized = dyn SceneCatalog> {
    /// Shared tiler context providing block store, caches, and optional GPU backend.
    pub ctx: Arc<TilerContext<S>>,
    /// Spatial scene catalog queried for each temporal window.
    pub catalog: Arc<C>,
    /// Shared base query template cloned per window (each window overrides `datetime`,
    /// `pixel_selection`, and `quality_expr`).
    pub base_query: MosaicQuery,
    /// Ordered list of `2..=4` temporal window specifications (`t1` through `t4`).
    pub windows: Vec<MosaicWindowSpec>,
    /// Semicolon-separated multi-epoch `ExprVM` expression(s) referencing `t1_*`..`t4_*` bands.
    pub expression: String,
    /// Footprint combination mode (`Intersection` or `Union`) inferred from `expression`.
    pub footprint_mode: EpochFootprintMode,
    /// 0-based indices into `windows` for every temporal epoch referenced by `expression`.
    pub referenced_epochs: Vec<usize>,
    /// Optional explicit WGS84 `[min_lon, min_lat, max_lon, max_lat]` bounds overriding
    /// catalog-derived bounds.
    pub bounds_wgs84: Option<[f64; 4]>,
}

impl<S: CogBlockStore, C: SceneCatalog + ?Sized> std::fmt::Debug for MosaicDiffReader<S, C> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MosaicDiffReader")
            .field("base_query", &self.base_query)
            .field("windows", &self.windows)
            .field("expression", &self.expression)
            .field("footprint_mode", &self.footprint_mode)
            .field("referenced_epochs", &self.referenced_epochs)
            .field("bounds_wgs84", &self.bounds_wgs84)
            .finish_non_exhaustive()
    }
}

impl<S: CogBlockStore, C: SceneCatalog + ?Sized> MosaicDiffReader<S, C> {
    /// Validate `2..=4` temporal windows and `expression` (`t1_b1`, `t2_b1`, ...), classifying
    /// `EpochFootprintMode::Intersection` vs `Union` (`Op::Where`).
    pub fn new(
        ctx: Arc<TilerContext<S>>,
        catalog: Arc<C>,
        base_query: MosaicQuery,
        windows: Vec<MosaicWindowSpec>,
        expression: impl Into<String>,
    ) -> Result<Self, TilerError> {
        if windows.len() < 2 || windows.len() > MAX_STAC_EPOCHS {
            return Err(TilerError::BadRequest(format!(
                "MosaicDiffReader requires 2..={MAX_STAC_EPOCHS} temporal windows (got {})",
                windows.len()
            )));
        }
        let expr = expression.into();
        let (footprint_mode, referenced_epochs) = inspect_temporal_window_expr(&expr, windows.len())?;
        Ok(Self {
            ctx,
            catalog,
            base_query,
            windows,
            expression: expr,
            footprint_mode,
            referenced_epochs,
            bounds_wgs84: None,
        })
    }

    /// Override the WGS84 `[min_lon, min_lat, max_lon, max_lat]` bounds reported by
    /// [`DatasetReader::info`].
    pub fn with_bounds_wgs84(mut self, bounds: [f64; 4]) -> Self {
        self.bounds_wgs84 = Some(bounds);
        self
    }

    /// Return the [`EpochFootprintMode`] inferred from the change-detection expression.
    pub fn footprint_mode(&self) -> EpochFootprintMode {
        self.footprint_mode
    }
}

impl<S: CogBlockStore, C: SceneCatalog + ?Sized> DatasetReader for MosaicDiffReader<S, C> {
    fn info(&self) -> DatasetInfo {
        DatasetInfo {
            bounds_wgs84: self
                .bounds_wgs84
                .or_else(|| self.catalog.bounds_wgs84())
                .unwrap_or([
                    -180.0,
                    -cogzilla_proj::WEB_MERCATOR_MAX_LAT,
                    180.0,
                    cogzilla_proj::WEB_MERCATOR_MAX_LAT,
                ]),
            minzoom: self.catalog.minzoom(),
            maxzoom: self.catalog.maxzoom(),
            width: 0,
            height: 0,
            band_count: self
                .expression
                .split(';')
                .filter(|s| !s.trim().is_empty())
                .count()
                .max(1) as u16,
            sample_type: SampleType::Float32,
            nodata: None,
            band_descriptions: Vec::new(),
            crs: None,
        }
    }

    fn read(
        &self,
        geobox: &GeoBox,
        opts: &ReadOpts,
    ) -> impl std::future::Future<Output = Result<RasterBuffer, TilerError>> + cogzilla_io::MaybeSend
    {
        let geobox = geobox.clone();
        let opts = opts.clone();
        async move {
            let n_px = (geobox.width as usize) * (geobox.height as usize);
            let window_read_opts = ReadOpts {
                bands: BandSelection::All,
                ..opts.clone()
            };

            // Evaluate all windows concurrently over `geobox`.
            let futs = self.windows.iter().map(|win| {
                let mut q = self.base_query.clone();
                q.datetime = Some(win.datetime.clone());
                q.pixel_selection = win.pixel_selection;
                q.quality_expr = win.quality_expr.clone();
                let reader =
                    MosaicReader::new(Arc::clone(&self.ctx), Arc::clone(&self.catalog), q);
                let gb = geobox.clone();
                let ro = window_read_opts.clone();
                async move { reader.read(&gb, &ro).await }
            });
            let window_bufs = try_join_all(futs).await?;

            let mut window_bands: Vec<usize> = Vec::with_capacity(window_bufs.len());
            let mut all_planes: Vec<Vec<f32>> = Vec::new();
            for buf in &window_bufs {
                let nb = buf.bands().max(1);
                window_bands.push(nb);
                let alpha = buf.mask.to_alpha_vec(n_px);
                for b in 0..nb {
                    let mut p = buf.band_to_f32(b).unwrap_or_else(|| vec![f32::NAN; n_px]);
                    for (v, &a) in p.iter_mut().zip(alpha.iter()) {
                        if a == 0 {
                            *v = f32::NAN;
                        }
                    }
                    all_planes.push(p);
                }
            }

            let asset_names =
                (!self.base_query.assets.is_empty()).then_some(self.base_query.assets.as_slice());
            let (rewritten, _mode, _refs) =
                rewrite_temporal_window_expr(&self.expression, &window_bands, asset_names)?;

            let mut out_planes = Vec::new();
            let mut metas = Vec::new();
            for (ei, part) in rewritten
                .split(';')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .enumerate()
            {
                let prog = ExprProgram::compile(part).map_err(TilerError::BadRequest)?;
                let p = eval_expr_on_planes(&prog, &all_planes, n_px)?;
                out_planes.push(p);
                metas.push(BandMeta {
                    name: format!("diff{}", ei + 1),
                    source_sample_type: SampleType::Float32,
                    ..Default::default()
                });
            }

            let mut alpha = vec![255u8; n_px];
            let mut all_valid = true;
            for (i, a) in alpha.iter_mut().enumerate() {
                if out_planes.iter().any(|p| !p[i].is_finite()) {
                    *a = 0;
                    all_valid = false;
                }
            }
            let refs: Vec<&[f32]> = out_planes.iter().map(Vec::as_slice).collect();
            Ok(RasterBuffer {
                geobox,
                storage: RasterStorage::ContiguousChw {
                    bands: out_planes.len(),
                    data: RasterPlanes::from_f32_planes(&refs),
                },
                mask: if all_valid {
                    RasterMask::AllValid
                } else {
                    RasterMask::AlphaU8(alpha)
                },
                band_meta: metas,
            })
        }
    }

    fn render(
        &self,
        geobox: &GeoBox,
        plan: &RenderPlan,
    ) -> impl std::future::Future<Output = Result<EncodedOutput, TilerError>> + cogzilla_io::MaybeSend
    {
        // Multi-window (`2..=4` temporal windows) mosaic change detection evaluates `t1_`..`t4_`
        // ExprVM expressions over per-window composited `f32` planes before encoding, so
        // rendering delegates through `read` -> `encode_raster_buffer` (`RenderPath::Generic`).
        let geobox = geobox.clone();
        let plan = plan.clone();
        async move { render_via_read(self, &geobox, &plan).await }
    }

    fn point(
        &self,
        lon: f64,
        lat: f64,
        opts: &PointOpts,
    ) -> impl std::future::Future<Output = Result<PointResult, TilerError>> + cogzilla_io::MaybeSend
    {
        let opts = opts.clone();
        async move {
            let eps = 1e-4;
            let geobox = GeoBox::from_bbox(
                [lon - eps, lat - eps, lon + eps, lat + eps],
                CrsModel::Geographic,
                1,
                1,
            )?;
            let read_opts = ReadOpts {
                bands: BandSelection::All,
                resample: cogzilla_kernel::ResampleMode::Nearest,
                unscale: opts.unscale,
                nodata_override: opts.nodata_override.map(f64::from),
                return_mask: true,
                ortho: opts.ortho.clone(),
            };
            let buf = self.read(&geobox, &read_opts).await?;
            let alpha = buf.mask.to_alpha_vec(1);
            let mut values = Vec::with_capacity(buf.bands());
            let mut band_names = Vec::with_capacity(buf.bands());
            for b in 0..buf.bands() {
                let v = if alpha[0] != 0 {
                    buf.band_to_f32(b)
                        .and_then(|p| p.first().copied())
                        .filter(|x| x.is_finite())
                        .map(f64::from)
                } else {
                    None
                };
                values.push(v);
                band_names.push(format!("b{}", b + 1));
            }
            Ok(PointResult {
                coordinates: [lon, lat],
                values,
                band_names,
            })
        }
    }

    fn statistics(
        &self,
        opts: &DatasetStatsOpts,
    ) -> impl std::future::Future<Output = Result<DatasetStatistics, TilerError>> + cogzilla_io::MaybeSend
    {
        let bounds = self.info().bounds_wgs84;
        let opts = opts.clone();
        async move {
            let dim = opts.max_size.clamp(16, 1024);
            let geobox = GeoBox::from_bbox(bounds, CrsModel::Geographic, dim, dim)?;
            let read_opts = ReadOpts {
                bands: BandSelection::All,
                unscale: opts.unscale,
                nodata_override: opts.nodata_override.map(f64::from),
                ortho: opts.ortho.clone(),
                ..Default::default()
            };
            let buf = self.read(&geobox, &read_opts).await?;
            let n = buf.pixels();
            let alpha = buf.mask.to_alpha_vec(n);
            let mut stats = DatasetStatistics::new();
            for b in 0..buf.bands() {
                let vals = buf.band_to_f32(b).unwrap_or_default();
                let valid: Vec<f32> = vals
                    .into_iter()
                    .zip(alpha.iter())
                    .filter_map(|(v, &a)| (a != 0 && v.is_finite()).then_some(v))
                    .collect();
                let name = buf
                    .band_meta
                    .get(b)
                    .map(|m| m.name.clone())
                    .unwrap_or_else(|| format!("b{}", b + 1));
                let jv = cogzilla_zonal::compute_f32_band_stats(&valid, &name, &opts.stats);
                stats
                    .bands
                    .insert(format!("b{}", b + 1), json_to_band_stats(&jv));
            }
            Ok(stats)
        }
    }
}

fn json_to_band_stats(v: &serde_json::Value) -> cogzilla_zonal::BandStats {
    use cogzilla_zonal::{BandHistogram, BandStats, StatCount, StatScalar};
    let f = |k: &str| v.get(k).and_then(|x| x.as_f64());
    let u = |k: &str| v.get(k).and_then(|x| x.as_u64()).unwrap_or(0) as usize;
    let hist = v
        .get("histogram")
        .and_then(|h| h.as_array())
        .and_then(|arr| {
            let counts: Vec<u64> = arr
                .first()?
                .as_array()?
                .iter()
                .filter_map(|x| x.as_u64())
                .collect();
            let edges: Vec<f64> = arr
                .get(1)?
                .as_array()?
                .iter()
                .filter_map(|x| x.as_f64())
                .collect();
            Some(BandHistogram::NumericInt(counts, edges))
        })
        .unwrap_or_else(|| BandHistogram::NumericInt(Vec::new(), Vec::new()));
    BandStats {
        min: f("min").map(StatScalar::F64),
        max: f("max").map(StatScalar::F64),
        mean: f("mean"),
        count: StatCount::Int(u("count")),
        sum: f("sum").unwrap_or(0.0),
        std: f("std"),
        median: f("median").map(StatScalar::F64),
        majority: f("majority").map(StatScalar::F64),
        minority: f("minority").map(StatScalar::F64),
        unique: StatCount::Int(u("unique")),
        valid_percent: f("valid_percent").unwrap_or(0.0),
        masked_pixels: StatCount::Int(u("masked_pixels")),
        valid_pixels: StatCount::Int(u("valid_pixels")),
        percentiles: Vec::new(),
        histogram: hist,
        categories: None,
        category_areas: None,
        area: None,
        length: None,
        description: v
            .get("description")
            .and_then(|x| x.as_str())
            .map(str::to_string),
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;
    use cogzilla_catalog::{InMemoryCatalog, MosaicJsonCatalog, SceneEntry};
    use cogzilla_io::MemoryByteStore;

    #[test]
    fn mosaic_reader_info_derives_bounds_and_zoom_from_catalog() {
        let store = MemoryByteStore::new();
        let ctx = Arc::new(TilerContext::new(store, 8 * 1024 * 1024));

        // 1. InMemoryCatalog exposes union WGS84 bounds — MosaicReader::info() must use them.
        let cat = Arc::new(InMemoryCatalog::new(vec![SceneEntry {
            uri: "mem://a.tif".into(),
            bbox_3857: wgs84_bbox_to_3857([-122.5, 37.5, -122.0, 38.0]),
            priority: 1,
        }]));
        let reader = MosaicReader::new(Arc::clone(&ctx), Arc::clone(&cat), MosaicQuery::default());
        let info = reader.info();
        assert!((info.bounds_wgs84[0] - (-122.5)).abs() < 1e-5);
        assert!((info.bounds_wgs84[1] - 37.5).abs() < 1e-5);
        assert!((info.bounds_wgs84[2] - (-122.0)).abs() < 1e-5);
        assert!((info.bounds_wgs84[3] - 38.0).abs() < 1e-5);

        // 2. Explicit with_bounds_wgs84 still overrides catalog bounds.
        let overridden = reader.with_bounds_wgs84([-10.0, 10.0, 10.0, 20.0]);
        assert_eq!(overridden.info().bounds_wgs84, [-10.0, 10.0, 10.0, 20.0]);

        // 3. MosaicJsonCatalog propagates bounds and zoom range.
        let mj = Arc::new(
            MosaicJsonCatalog::from_json_str(
                r#"{"mosaicjson":"0.0.3","minzoom":8,"maxzoom":14,"bounds":[-123.0,37.0,-122.0,38.0],"tiles":{"02301020":["mem://a.tif"]}}"#,
            )
            .unwrap(),
        );
        let mj_reader = MosaicReader::new(Arc::clone(&ctx), mj, MosaicQuery::default());
        let mj_info = mj_reader.info();
        assert_eq!(mj_info.bounds_wgs84, [-123.0, 37.0, -122.0, 38.0]);
        assert_eq!(mj_info.minzoom, 8);
        assert_eq!(mj_info.maxzoom, 14);

        // 4. Empty catalog with no bounds falls back to WebMercator world bounds.
        let empty = Arc::new(InMemoryCatalog::new(vec![]));
        let empty_reader = MosaicReader::new(ctx, empty, MosaicQuery::default());
        let empty_info = empty_reader.info();
        assert_eq!(empty_info.bounds_wgs84[0], -180.0);
        assert_eq!(empty_info.bounds_wgs84[2], 180.0);
    }
}
