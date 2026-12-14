use super::*;

pub(super) fn build_composite_band_metas(
    method: Selection,
    has_post_exprs: bool,
    bands: usize,
    sample_type: SampleType,
) -> Vec<BandMeta> {
    (0..bands)
        .map(|i| {
            let (name, source_sample_type) = if method == Selection::Count {
                ("count".to_string(), sample_type)
            } else if has_post_exprs {
                (format!("expr{}", i + 1), SampleType::Float32)
            } else {
                (format!("b{}", i + 1), sample_type)
            };
            BandMeta {
                name,
                source_sample_type,
                ..Default::default()
            }
        })
        .collect()
}

pub(super) fn build_finite_alpha_mask(
    n_px: usize,
    bands: usize,
    sample_at: impl Fn(usize, usize) -> f32,
) -> RasterMask {
    if bands == 0 {
        return RasterMask::AllValid;
    }
    for i in 0..n_px {
        if (0..bands).all(|b| !sample_at(b, i).is_finite()) {
            let mut alpha = vec![255u8; n_px];
            alpha[i] = 0;
            for (rem, a) in alpha[(i + 1)..].iter_mut().enumerate() {
                let px = i + 1 + rem;
                if (0..bands).all(|b| !sample_at(b, px).is_finite()) {
                    *a = 0;
                }
            }
            return RasterMask::AlphaU8(alpha);
        }
    }
    RasterMask::AllValid
}

pub(super) fn mosaic_dataset_info(
    bounds_wgs84: Option<[f64; 4]>,
    minzoom: u8,
    maxzoom: u8,
    band_count: u16,
) -> DatasetInfo {
    DatasetInfo {
        bounds_wgs84: bounds_wgs84.unwrap_or([
            -180.0,
            -cogzilla_proj::WEB_MERCATOR_MAX_LAT,
            180.0,
            cogzilla_proj::WEB_MERCATOR_MAX_LAT,
        ]),
        minzoom,
        maxzoom,
        width: 0,
        height: 0,
        band_count,
        sample_type: SampleType::Float32,
        nodata: None,
        band_descriptions: Vec::new(),
        crs: None,
        native_affine: None,
    }
}

pub(super) fn mosaic_try_info(
    bounds_wgs84: Option<[f64; 4]>,
    info: DatasetInfo,
) -> Result<DatasetInfo, TilerError> {
    let Some(bounds_wgs84) = bounds_wgs84 else {
        return Err(TilerError::BadRequest(
            "mosaic catalog has no declared bounds; WGS84 bounds are unavailable".into(),
        ));
    };
    if !bounds_wgs84.iter().all(|v| v.is_finite()) || bounds_wgs84[1] >= bounds_wgs84[3] {
        return Err(TilerError::BadRequest(
            "mosaic catalog has non-finite or empty WGS84 bounds".into(),
        ));
    }
    Ok(DatasetInfo {
        bounds_wgs84,
        ..info
    })
}

pub(super) fn point_query_geobox_and_opts(
    lon: f64,
    lat: f64,
    opts: &PointOpts,
) -> Result<(GeoBox, ReadOpts), TilerError> {
    let eps = 1e-4;
    let geobox = GeoBox::from_bbox(
        [lon - eps, lat - eps, lon + eps, lat + eps],
        CrsModel::WGS84,
        1,
        1,
    )?;
    let read_opts = ReadOpts {
        bands: BandSelection::All,
        resample: cogzilla_kernel::ResampleMode::Nearest,
        unscale: opts.unscale,
        nodata_override: opts.nodata_override,
        return_mask: true,
        ortho: opts.ortho.clone(),
    };
    Ok((geobox, read_opts))
}

pub(super) fn raster_buffer_to_point_result(
    buf: &RasterBuffer,
    lon: f64,
    lat: f64,
    use_meta_names: bool,
) -> PointResult {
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
        band_names.push(if use_meta_names {
            buf.band_meta
                .get(b)
                .map(|m| m.name.clone())
                .unwrap_or_else(|| format!("b{}", b + 1))
        } else {
            format!("b{}", b + 1)
        });
    }
    PointResult {
        coordinates: [lon, lat],
        values,
        band_names,
    }
}

#[cfg(feature = "zonal")]
pub(super) async fn stats_query_geobox_and_opts<S: CogBlockStore, C: SceneCatalog + ?Sized>(
    reader: &MosaicReader<S, C>,
    bounds: [f64; 4],
    opts: &DatasetStatsOpts,
) -> Result<(GeoBox, ReadOpts), TilerError> {
    let (w, h) = if opts.max_size == 0 {
        let probe = GeoBox::from_bbox(bounds, CrsModel::WGS84, 1, 1)?;
        let (scenes, _) = reader.catalog_scene_hrefs(&probe, false).await?;
        let cog = crate::mosaic::engine::stats_reference_cog(
            &reader.ctx,
            scenes
                .iter()
                .filter_map(|scene| scene.first().map(|uri| uri.as_ref())),
            reader.query.tolerate_asset_failure,
        )
        .await?;
        crate::plan::dims::resolve_bbox_query_dims_with_ortho(
            &reader.ctx,
            &cog,
            &CrsModel::WGS84,
            bounds,
            bounds,
            0,
            opts.stats.width,
            opts.stats.height,
            &opts.ortho,
        )
    } else {
        let dim = opts.max_size.clamp(16, 1024);
        (dim, dim)
    };
    let geobox = GeoBox::from_bbox(bounds, CrsModel::WGS84, w, h)?;
    let read_opts = ReadOpts {
        bands: BandSelection::All,
        unscale: opts.unscale,
        nodata_override: opts.nodata_override,
        ortho: opts.ortho.clone(),
        ..Default::default()
    };
    Ok((geobox, read_opts))
}

/// Encode a composited [`RasterBuffer`] (from non-`First` pixel-selection folds) honoring
/// `SingleBand`, `ExprVm`, `Rgb`, `ExprRgb`, `Spectral`, `SarRgb`, `LuptonRgb`, `Terrain`,
/// `MultiBand`/`ExprMulti` (raw/npy/GeoTIFF only), `custom_colormap`, `color_formula`, and
/// JPEG quality.
/// Report a failed asset open as the asset's fetch error, as the other mosaic paths do.
pub(super) fn open_error(href: &str, err: TilerError) -> TilerError {
    match err {
        TilerError::Io(io) => crate::error::asset_fetch_error(href, io),
        other => other,
    }
}
