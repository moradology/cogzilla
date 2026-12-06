//! Resampled preview statistics and polygon window sizing.

use std::sync::Arc;

use cogzilla_io::OpenedCog;
use cogzilla_kernel::OutputFormat;
use cogzilla_raster::{WorkingMemorySite, checked_working_bytes};
use cogzilla_zonal::{HistDtype, StatsOptions};

use crate::band_stats::{BandStatsAcc, BandStatsFinalize};
use crate::bbox::render_native_preview;
use crate::block_store::CogBlockStore;
use crate::cog::{BandRequest, TilerContext};
use crate::error::TilerError;
use crate::work::{Admitted, acquire_lease_checked};

pub(super) struct ResampledStatsParams<'a> {
    pub(super) cog: &'a Arc<OpenedCog>,
    pub(super) crs: &'a cogzilla_proj::CrsModel,
    pub(super) out_w: usize,
    pub(super) out_h: usize,
    pub(super) unscale: bool,
    pub(super) nodata_override: Option<f64>,
    pub(super) opts: &'a StatsOptions,
}

/// A whole raster's statistics read at `out_w`×`out_h` with a resampling other than nearest,
/// as rio-tiler takes them: from its preview, which GDAL reads with that resampling. The read
/// is the one `/preview` draws (GDAL's kernels, widened when shrinking); a resampled value
/// is put into an integer band's type as GDAL puts it, rounded to the nearest and held to
/// the type's range, and one that lands on the nodata value is masked, as rio-tiler masks
/// it (a cubic kernel's undershoot beside nodata 0); then scales and offsets (`unscale`) and
/// band math are applied to those values, as rio-tiler applies them after the read.
pub(super) async fn compute_resampled_statistics<S: CogBlockStore>(
    engine: &TilerContext<S>,
    p: &ResampledStatsParams<'_>,
) -> Result<serde_json::Value, TilerError> {
    let ResampledStatsParams {
        cog,
        crs,
        out_w,
        out_h,
        unscale,
        nodata_override,
        opts,
    } = *p;
    let full = cog.index.full_res();
    let read_bands: Vec<u16> = if let Some(exprs) = &opts.expressions {
        let mut used: Vec<u16> = exprs.iter().flat_map(|(_, prog)| prog.used_bands.iter().copied()).collect();
        used.sort_unstable();
        used.dedup();
        used
    } else {
        crate::zonal_native::select_default_bands(full, opts.bidx.as_deref())
    };
    if read_bands.is_empty() {
        return Ok(serde_json::Value::Object(serde_json::Map::new()));
    }
    let bbox = crs.wgs84_bounds(&full.pixel_to_crs, full.gcp_poly.as_deref(), full.width, full.height);
    let request = BandRequest::MultiBand { bands_1based: read_bands.clone() };
    let wide_source = full.sample_type.needs_f64();
    let sample_bytes = if wide_source { 8 } else { 4 };
    let raw = render_native_preview(
        engine,
        std::slice::from_ref(cog),
        bbox,
        out_w as u32,
        out_h as u32,
        &request,
        opts.resample,
        if wide_source { OutputFormat::RawF64 } else { OutputFormat::RawF32 },
        nodata_override,
        None,
        None,
        false,
        false,
    )
    .await?;
    let n_px = out_w * out_h;
    if raw.len() < n_px * sample_bytes * read_bands.len() {
        return Err(TilerError::BadRequest("statistics read returned fewer bands than asked".into()));
    }
    // An integer band's range, as GDAL holds a resampled value to it.
    let whole = crate::array_type::array_type_range(full.sample_type);
    let nodata = nodata_override.or(cog.index.nodata_f64).or(cog.index.nodata.map(f64::from));
    let opts = opts.clone();
    let sample_type = full.sample_type;
    let scales: Vec<(f64, f64)> = read_bands
        .iter()
        .map(|&b| {
            let i = (b - 1) as usize;
            (
                cog.index.band_scale_f64(i),
                cog.index.band_offset_f64(i),
            )
        })
        .collect();
    let wide_unscale = unscale && scales.iter().any(|&(sc, off)| super::scale_offset_needs_f64(sc, off));
    let wide = opts.expressions.is_none() && (wide_source || wide_unscale);
    let worker_est = if wide {
        checked_working_bytes(&[n_px, 16])
    } else {
        let extra = if opts.categorical { 4 } else { 2 };
        checked_working_bytes(&[n_px, read_bands.len().saturating_add(extra), 4])
    }
    .and_then(|b| (raw.len() as u64).checked_add(b));
    let work_lease = acquire_lease_checked(
        &engine.working_mem,
        WorkingMemorySite::StatisticsPolygonPlanes,
        worker_est,
    )?;
    let admitted_raw = Admitted::with_lease(raw, work_lease);
    let compute = move || -> serde_json::Value {
        let (raw, _work_lease) = admitted_raw.into_parts();
        // Each band as read: GDAL rounds a resampled value into an integer type; NaN is masked.
        let value = |c: &[u8], (scale, offset): (f64, f64)| -> f64 {
            let v = if wide_source {
                f64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]])
            } else {
                f64::from(f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            };
            let v = match whole {
                Some((lo, hi)) if v.is_finite() => {
                    let r = v.round().clamp(lo, hi);
                    if nodata == Some(r) { f64::NAN } else { r }
                }
                _ => v,
            };
            if unscale && v.is_finite() { v * scale + offset } else { v }
        };
        let planes: Vec<Vec<f32>> = if wide {
            Vec::new()
        } else {
            raw.chunks_exact(n_px * sample_bytes)
                .take(read_bands.len())
                .zip(&scales)
                .map(|(plane, &so)| plane.chunks_exact(sample_bytes).map(|c| value(c, so) as f32).collect())
                .collect()
        };
        let band_dtype = super::band_hist_dtype(sample_type, unscale, wide_unscale);
        let finish = |acc: BandStatsAcc, desc: &str, dtype: HistDtype| {
            acc.finalize(&BandStatsFinalize {
                denom_pixels: n_px,
                unscale: false,
                scale: 1.0,
                offset: 0.0,
                nodata_override: None,
                description: desc,
                opts: &opts,
                dtype: Some(opts.hist_dtype.unwrap_or(dtype)),
            })
        };
        let floats = |values: Vec<f32>| {
            BandStatsAcc::Floats(values.into_iter().filter(|v| v.is_finite()).collect())
        };
        let mut out = serde_json::Map::new();
        if let Some(exprs) = &opts.expressions {
            let slot = |b: u16| read_bands.iter().position(|&r| r == b);
            for (i, (expr_str, prog)) in exprs.iter().enumerate() {
                let width = prog.used_bands.iter().copied().max().unwrap_or(1) as usize;
                let mut px = vec![f32::NAN; width];
                let allow_nan = prog.contains_where();
                let values: Vec<f32> = (0..n_px)
                    .map(|p| {
                        for &b in &prog.used_bands {
                            px[(b - 1) as usize] = slot(b).map_or(f32::NAN, |s| planes[s][p]);
                        }
                        if !allow_nan && prog.used_bands.iter().any(|&b| px[(b - 1) as usize].is_nan()) {
                            f32::NAN
                        } else {
                            prog.eval_by_band(&px)
                        }
                    })
                    .collect();
                let dtype = HistDtype::for_expression(expr_str, band_dtype);
                out.insert(format!("b{}", i + 1), finish(floats(values), expr_str, dtype));
            }
        } else if wide {
            for ((plane, &so), &b) in raw.chunks_exact(n_px * sample_bytes).zip(&scales).zip(&read_bands) {
                let name = format!("b{b}");
                let vals = plane.chunks_exact(sample_bytes).map(|c| value(c, so)).filter(|v| v.is_finite());
                let val = finish(BandStatsAcc::Floats64(vals.collect()), &name, band_dtype);
                out.insert(name, val);
            }
        } else {
            for (plane, &b) in planes.into_iter().zip(&read_bands) {
                let name = format!("b{b}");
                let val = finish(floats(plane), &name, band_dtype);
                out.insert(name, val);
            }
        }
        serde_json::Value::Object(out)
    };
    if n_px > 256 * 256 {
        Ok(engine.run_heavy_cpu(compute).await)
    } else {
        Ok(compute())
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use cogzilla_io::{MemoryByteStore, OpenedCog};
    use cogzilla_kernel::{ExprProgram, ResampleMode};
    use cogzilla_tiff::fixture::GeoTiffBuilder;
    use cogzilla_tiff::geotiff::{GeoTiffLayout, GeoTiffPhotometric, GeoTiffSample};
    use cogzilla_zonal::{HistDtype, StatsOptions};

    use crate::cog::TilerContext;
    use crate::statistics::compute_statistics_with_options;

    use super::{ResampledStatsParams, compute_resampled_statistics};

    async fn open_cog_bytes(
        uri: &str,
        bytes: Vec<u8>,
    ) -> (TilerContext<MemoryByteStore>, Arc<OpenedCog>) {
        let store = MemoryByteStore::new();
        store.insert(uri, bytes);
        let ctx = TilerContext::new(store, 4 * 1024 * 1024);
        let cog = ctx.open_cog(uri).await.unwrap();
        (ctx, cog)
    }

    async fn open_f32_cog(
        uri: &str,
        w: u32,
        h: u32,
        bands: u16,
        vals: &[f32],
        nodata: Option<&str>,
        extra_samples: &[u16],
    ) -> (TilerContext<MemoryByteStore>, Arc<OpenedCog>) {
        let raw: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut b = GeoTiffBuilder::new(w, h)
            .photometric(GeoTiffPhotometric::MinIsBlack)
            .extra_samples(extra_samples);
        if let Some(nd) = nodata {
            b = b.nodata_str(nd);
        }
        let bytes = b.build_raw(bands, GeoTiffSample::F32, GeoTiffLayout::Chunky, |buf| {
            buf.extend_from_slice(&raw);
        });
        open_cog_bytes(uri, bytes).await
    }

    #[allow(clippy::too_many_arguments)]
    async fn open_u8_cog(
        uri: &str,
        w: u32,
        h: u32,
        bands: u16,
        vals: &[u8],
        nodata: Option<&str>,
        extra_samples: &[u16],
        photometric: GeoTiffPhotometric,
    ) -> (TilerContext<MemoryByteStore>, Arc<OpenedCog>) {
        let mut b = GeoTiffBuilder::new(w, h)
            .photometric(photometric)
            .extra_samples(extra_samples);
        if let Some(nd) = nodata {
            b = b.nodata_str(nd);
        }
        let bytes = b.build_raw(bands, GeoTiffSample::U8, GeoTiffLayout::Chunky, |buf| {
            buf.extend_from_slice(vals);
        });
        open_cog_bytes(uri, bytes).await
    }

    async fn open_i16_cog(
        uri: &str,
        w: u32,
        h: u32,
        vals: &[i16],
        nodata: Option<&str>,
    ) -> (TilerContext<MemoryByteStore>, Arc<OpenedCog>) {
        let raw: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut b = GeoTiffBuilder::new(w, h);
        if let Some(nd) = nodata {
            b = b.nodata_str(nd);
        }
        let bytes = b.build_raw(1, GeoTiffSample::I16, GeoTiffLayout::Chunky, |buf| {
            buf.extend_from_slice(&raw);
        });
        open_cog_bytes(uri, bytes).await
    }

    /// Build a minimal uncompressed chunky U16 GeoTIFF (EPSG:4326) with per-band
    /// GDALMetadata SCALE/OFFSET items and optional GDAL_NODATA.
    fn build_scaled_u16_geotiff(
        w: u32,
        h: u32,
        bands: u16,
        vals: &[u16],
        scales_offsets: &[(f64, f64)],
        nodata: Option<&str>,
    ) -> Vec<u8> {
        let mut xml = String::from("<GDALMetadata>");
        for (i, &(scale, offset)) in scales_offsets.iter().enumerate() {
            xml.push_str(&format!(
                "<Item name=\"SCALE\" sample=\"{i}\">{scale}</Item>\
                 <Item name=\"OFFSET\" sample=\"{i}\">{offset}</Item>"
            ));
        }
        xml.push_str("</GDALMetadata>");
        let raw_bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let extra_samples = vec![0u16; usize::from(bands.saturating_sub(1))];
        let mut b = GeoTiffBuilder::new(w, h)
            .extra_samples(&extra_samples)
            .gdal_metadata(xml);
        if let Some(nd) = nodata {
            b = b.nodata_str(nd);
        }
        b.build_raw_ifd(bands, 16, 1, &raw_bytes)
    }

    #[tokio::test]
    async fn wide_preview_and_native_expression_preserve_low_bit() {
        let raw = 16_777_217.0;
        let bytes = GeoTiffBuilder::new(2, 2).build_typed_f64(cogzilla_raster::SampleType::Uint32, 1, &[raw; 4]);
        let (ctx, cog) = open_cog_bytes("mem://wide-preview", bytes).await;
        let stats = compute_statistics_with_options(&ctx, &cog, 1, None, false, None,
            &StatsOptions { resample: ResampleMode::Average, ..Default::default() }).await.unwrap();
        for key in ["min", "max", "mean"] {
            assert_eq!(stats["b1"][key].as_f64(), Some(raw));
        }
        assert_eq!(stats["b1"]["count"], 1);

        let bytes = GeoTiffBuilder::new(1, 1)
            .gdal_metadata(r#"<GDALMetadata><Item name="OFFSET" sample="0">-16777216</Item></GDALMetadata>"#)
            .build_raw_ifd(1, 64, 3, &raw.to_le_bytes());
        let (ctx, cog) = open_cog_bytes("mem://wide-expr", bytes).await;
        let opts = StatsOptions { expressions: Some(vec![("b1".into(), ExprProgram::compile("b1").unwrap())]),
            ..Default::default() };
        let stats = compute_statistics_with_options(&ctx, &cog, 0, None, true, Some(raw - 1.0), &opts).await.unwrap();
        assert_eq!(stats["b1"]["mean"].as_f64(), Some(1.0));
    }

    #[tokio::test]
    async fn resampled_where_keeps_selected_valid_branch() {
        let (ctx, cog) = open_f32_cog("mem://where", 2, 2, 2, &[7.0, -9999.0].repeat(4), Some("-9999"), &[0]).await;
        let expr = "where(b1>0,b1,b2)";
        let opts = StatsOptions { expressions: Some(vec![(expr.into(), ExprProgram::compile(expr).unwrap())]),
            resample: ResampleMode::Average, ..Default::default() };
        let stats = compute_statistics_with_options(&ctx, &cog, 1, None, false, None, &opts).await.unwrap();
        assert_eq!(stats["b1"]["mean"].as_f64(), Some(7.0));
        assert_eq!(stats["b1"]["count"], 1);
    }

    #[tokio::test]
    async fn resampled_statistics_average_and_bilinear_preserve_f32_fractions() {
        // 8x8 F32 raster: every 2x2 block contains [1.0, 2.0, 1.0, 2.0] => average = 1.5
        let mut vals = Vec::with_capacity(64);
        for _y in 0..8 {
            for x in 0..8 {
                vals.push(if x % 2 == 0 { 1.0f32 } else { 2.0f32 });
            }
        }
        let (ctx, cog) =
            open_f32_cog("mem://resampled_f32_frac.tif", 8, 8, 1, &vals, None, &[]).await;
        let crs = ctx.get_or_build_crs(&cog).unwrap();

        for mode in [ResampleMode::Average, ResampleMode::Bilinear] {
            let opts = StatsOptions {
                resample: mode,
                ..StatsOptions::default()
            };
            let json = compute_resampled_statistics(
                &ctx,
                &ResampledStatsParams {
                    cog: &cog,
                    crs: &crs,
                    out_w: 4,
                    out_h: 4,
                    unscale: false,
                    nodata_override: None,
                    opts: &opts,
                },
            )
            .await
            .unwrap();
            let b1 = &json["b1"];
            assert_eq!(b1["valid_pixels"].as_u64(), Some(16), "mode={mode:?}");
            assert_eq!(b1["masked_pixels"].as_u64(), Some(0), "mode={mode:?}");
            assert!((b1["valid_percent"].as_f64().unwrap() - 100.0).abs() < 1e-5);
            // F32 is not rounded to integers, so fractional resampled values are preserved.
            let mean = b1["mean"].as_f64().unwrap();
            let min = b1["min"].as_f64().unwrap();
            let max = b1["max"].as_f64().unwrap();
            assert!((mean - 1.5).abs() < 1e-4, "mode={mode:?} mean={mean}");
            assert!((b1["sum"].as_f64().unwrap() - 24.0).abs() < 1e-3, "mode={mode:?}");
            if mode == ResampleMode::Average {
                assert!((min - 1.5).abs() < 1e-4, "mode={mode:?} min={min}");
                assert!((max - 1.5).abs() < 1e-4, "mode={mode:?} max={max}");
            } else {
                // Widened bilinear kernel has slight edge clamping variance around 1.5,
                // but stays strictly fractional inside (1.0, 2.0).
                assert!(min > 1.0 && min < 2.0, "mode={mode:?} min={min}");
                assert!(max > 1.0 && max < 2.0, "mode={mode:?} max={max}");
            }
        }
    }

    #[tokio::test]
    async fn resampled_statistics_all_resampling_modes() {
        // 8x8 F32 raster where every 2x2 block has [1.0, 3.0, 5.0, 11.0]:
        //   min = 1, max = 11, average = 5, sum = 20, rms = sqrt((1+9+25+121)/4) = sqrt(39)
        let mut vals = vec![0.0f32; 64];
        for y in 0..8 {
            for x in 0..8 {
                let v = match (y % 2, x % 2) {
                    (0, 0) => 1.0,
                    (0, 1) => 3.0,
                    (1, 0) => 5.0,
                    _ => 11.0,
                };
                vals[y * 8 + x] = v;
            }
        }
        let (ctx, cog) =
            open_f32_cog("mem://resampled_modes.tif", 8, 8, 1, &vals, None, &[]).await;
        let crs = ctx.get_or_build_crs(&cog).unwrap();

        let all_modes = [
            ResampleMode::Nearest,
            ResampleMode::Bilinear,
            ResampleMode::Cubic,
            ResampleMode::CubicSpline,
            ResampleMode::Lanczos,
            ResampleMode::Average,
            ResampleMode::Mode,
            ResampleMode::Gauss,
            ResampleMode::Rms,
            ResampleMode::Min,
            ResampleMode::Max,
            ResampleMode::Med,
            ResampleMode::Q1,
            ResampleMode::Q3,
            ResampleMode::Sum,
        ];

        for mode in all_modes {
            let opts = StatsOptions {
                resample: mode,
                ..StatsOptions::default()
            };
            let json = compute_resampled_statistics(
                &ctx,
                &ResampledStatsParams {
                    cog: &cog,
                    crs: &crs,
                    out_w: 4,
                    out_h: 4,
                    unscale: false,
                    nodata_override: None,
                    opts: &opts,
                },
            )
            .await
            .unwrap();
            let b1 = &json["b1"];
            assert_eq!(b1["valid_pixels"].as_u64(), Some(16), "mode={mode:?}");
            let mean = b1["mean"].as_f64().expect("finite mean");
            match mode {
                ResampleMode::Min => assert!((mean - 1.0).abs() < 1e-4, "min={mean}"),
                ResampleMode::Max => assert!((mean - 11.0).abs() < 1e-4, "max={mean}"),
                ResampleMode::Average => assert!((mean - 5.0).abs() < 1e-4, "avg={mean}"),
                ResampleMode::Sum => assert!((mean - 20.0).abs() < 1e-4, "sum={mean}"),
                ResampleMode::Rms => {
                    let expected = 39.0_f64.sqrt();
                    assert!((mean - expected).abs() < 1e-3, "rms={mean} expected={expected}");
                }
                _ => assert!(mean.is_finite(), "mode={mode:?} mean={mean}"),
            }
        }
    }

    #[tokio::test]
    async fn resampled_statistics_integer_rounding_clamping_and_nodata_masking() {
        // 8x8 U8 raster with nodata=0: left half = 0 (nodata), right half = 255.
        // Cubic resampling near a sharp 0->255 step can overshoot/undershoot; integer
        // rounding clamps into [0, 255] and masks any pixel that rounds to nodata (0).
        let mut vals = vec![0u8; 64];
        for y in 0..8 {
            for x in 4..8 {
                vals[y * 8 + x] = 255;
            }
        }
        let (ctx, cog) = open_u8_cog(
            "mem://resampled_u8_step.tif",
            8,
            8,
            1,
            &vals,
            Some("0"),
            &[],
            GeoTiffPhotometric::MinIsBlack,
        )
        .await;
        let crs = ctx.get_or_build_crs(&cog).unwrap();

        let opts = StatsOptions {
            resample: ResampleMode::Cubic,
            categorical: true,
            ..StatsOptions::default()
        };
        let json = compute_resampled_statistics(
            &ctx,
            &ResampledStatsParams {
                cog: &cog,
                crs: &crs,
                out_w: 4,
                out_h: 4,
                unscale: false,
                nodata_override: None,
                opts: &opts,
            },
        )
        .await
        .unwrap();
        let b1 = &json["b1"];
        assert!(b1["masked_pixels"].as_u64().unwrap() >= 8);
        assert!(b1["valid_pixels"].as_u64().unwrap() > 0);
        assert!(b1["min"].as_f64().unwrap() >= 1.0);
        assert!(b1["max"].as_f64().unwrap() <= 255.0);
        // Every category key must be a whole integer (not fractional) and never nodata "0".
        let cats = b1["categories"].as_object().unwrap();
        assert!(!cats.contains_key("0"));
        for key in cats.keys() {
            let parsed: f64 = key.parse().expect("numeric category key");
            assert_eq!(parsed.fract(), 0.0, "expected integer category, got {key}");
        }

        // Also verify signed integer (I16) rounds fractional resampled values to nearest integer.
        let mut i16_vals = Vec::with_capacity(64);
        for _y in 0..8 {
            for x in 0..8 {
                i16_vals.push(if x % 2 == 0 { -10i16 } else { -11i16 });
            }
        }
        let (ctx_i16, cog_i16) =
            open_i16_cog("mem://resampled_i16.tif", 8, 8, &i16_vals, None).await;
        let crs_i16 = ctx_i16.get_or_build_crs(&cog_i16).unwrap();
        let opts_avg = StatsOptions {
            resample: ResampleMode::Average,
            ..StatsOptions::default()
        };
        let json_i16 = compute_resampled_statistics(
            &ctx_i16,
            &ResampledStatsParams {
                cog: &cog_i16,
                crs: &crs_i16,
                out_w: 4,
                out_h: 4,
                unscale: false,
                nodata_override: None,
                opts: &opts_avg,
            },
        )
        .await
        .unwrap();
        // Average of -10 and -11 is -10.5 -> Rust f64::round() rounds half away from zero to -11.0.
        assert_eq!(json_i16["b1"]["min"].as_f64(), Some(-11.0));
        assert_eq!(json_i16["b1"]["max"].as_f64(), Some(-11.0));
    }

    #[tokio::test]
    async fn resampled_statistics_nodata_override_and_all_nodata() {
        // 8x8 F32 raster: top 4 rows = 5.0, bottom 4 rows = 20.0.
        let mut vals = vec![5.0f32; 64];
        for v in vals.iter_mut().skip(32) {
            *v = 20.0;
        }
        let (ctx, cog) =
            open_f32_cog("mem://resampled_nd_override.tif", 8, 8, 1, &vals, None, &[]).await;
        let crs = ctx.get_or_build_crs(&cog).unwrap();

        let opts = StatsOptions {
            resample: ResampleMode::Average,
            ..StatsOptions::default()
        };
        let json = compute_resampled_statistics(
            &ctx,
            &ResampledStatsParams {
                cog: &cog,
                crs: &crs,
                out_w: 4,
                out_h: 4,
                unscale: false,
                nodata_override: Some(5.0),
                opts: &opts,
            },
        )
        .await
        .unwrap();
        let b1 = &json["b1"];
        assert_eq!(b1["valid_pixels"].as_u64(), Some(8));
        assert_eq!(b1["masked_pixels"].as_u64(), Some(8));
        assert!((b1["valid_percent"].as_f64().unwrap() - 50.0).abs() < 1e-5);
        assert_eq!(b1["min"].as_f64(), Some(20.0));
        assert_eq!(b1["max"].as_f64(), Some(20.0));
        assert_eq!(b1["mean"].as_f64(), Some(20.0));

        // All-nodata raster produces 0 valid pixels and null summary stats.
        let all_nd = vec![-9999.0f32; 64];
        let (ctx_nd, cog_nd) = open_f32_cog(
            "mem://resampled_all_nd.tif",
            8,
            8,
            1,
            &all_nd,
            Some("-9999"),
            &[],
        )
        .await;
        let crs_nd = ctx_nd.get_or_build_crs(&cog_nd).unwrap();
        let json_nd = compute_resampled_statistics(
            &ctx_nd,
            &ResampledStatsParams {
                cog: &cog_nd,
                crs: &crs_nd,
                out_w: 4,
                out_h: 4,
                unscale: false,
                nodata_override: None,
                opts: &opts,
            },
        )
        .await
        .unwrap();
        let b1_nd = &json_nd["b1"];
        assert_eq!(b1_nd["valid_pixels"].as_u64(), Some(0));
        assert_eq!(b1_nd["masked_pixels"].as_u64(), Some(16));
        assert_eq!(b1_nd["valid_percent"].as_f64(), Some(0.0));
        assert!(b1_nd["min"].is_null());
        assert!(b1_nd["max"].is_null());
        assert!(b1_nd["mean"].is_null());
    }

    #[tokio::test]
    async fn resampled_statistics_multiband_bidx_and_alpha_exclusion() {
        // 8x8 RGBA U8 raster: R=10, G=20, B=30, A=255 (extra_samples=[2] unassociated alpha)
        let mut vals = Vec::with_capacity(64 * 4);
        for _ in 0..64 {
            vals.extend_from_slice(&[10u8, 20, 30, 255]);
        }
        let (ctx, cog) = open_u8_cog(
            "mem://resampled_rgba.tif",
            8,
            8,
            4,
            &vals,
            None,
            &[2],
            GeoTiffPhotometric::Rgb,
        )
        .await;
        let crs = ctx.get_or_build_crs(&cog).unwrap();

        // Default (bidx=None): excludes alpha band (b4), returns b1, b2, b3.
        let opts_default = StatsOptions {
            resample: ResampleMode::Bilinear,
            ..StatsOptions::default()
        };
        let json = compute_resampled_statistics(
            &ctx,
            &ResampledStatsParams {
                cog: &cog,
                crs: &crs,
                out_w: 4,
                out_h: 4,
                unscale: false,
                nodata_override: None,
                opts: &opts_default,
            },
        )
        .await
        .unwrap();
        let obj = json.as_object().unwrap();
        assert_eq!(obj.len(), 3);
        assert_eq!(obj["b1"]["mean"].as_f64(), Some(10.0));
        assert_eq!(obj["b2"]["mean"].as_f64(), Some(20.0));
        assert_eq!(obj["b3"]["mean"].as_f64(), Some(30.0));
        assert!(!obj.contains_key("b4"));

        // Empty bidx=Some(vec![]) falls back to default non-alpha bands.
        let opts_empty_bidx = StatsOptions {
            resample: ResampleMode::Bilinear,
            bidx: Some(vec![]),
            ..StatsOptions::default()
        };
        let json_empty = compute_resampled_statistics(
            &ctx,
            &ResampledStatsParams {
                cog: &cog,
                crs: &crs,
                out_w: 4,
                out_h: 4,
                unscale: false,
                nodata_override: None,
                opts: &opts_empty_bidx,
            },
        )
        .await
        .unwrap();
        assert_eq!(json_empty.as_object().unwrap().len(), 3);

        // Explicit bidx selects only requested bands in order.
        let opts_bidx = StatsOptions {
            resample: ResampleMode::Bilinear,
            bidx: Some(vec![3, 1]),
            ..StatsOptions::default()
        };
        let json_bidx = compute_resampled_statistics(
            &ctx,
            &ResampledStatsParams {
                cog: &cog,
                crs: &crs,
                out_w: 4,
                out_h: 4,
                unscale: false,
                nodata_override: None,
                opts: &opts_bidx,
            },
        )
        .await
        .unwrap();
        let obj_bidx = json_bidx.as_object().unwrap();
        assert_eq!(obj_bidx.len(), 2);
        assert_eq!(obj_bidx["b1"]["mean"].as_f64(), Some(10.0));
        assert_eq!(obj_bidx["b3"]["mean"].as_f64(), Some(30.0));
        assert!(!obj_bidx.contains_key("b2"));
    }

    #[tokio::test]
    async fn resampled_statistics_expressions_and_nan_propagation() {
        // 8x8 3-band F32 raster: b1=10, b2=20 (top half nodata -9999), b3=50.
        let mut vals = Vec::with_capacity(64 * 3);
        for y in 0..8 {
            for _x in 0..8 {
                let b2 = if y < 4 { -9999.0 } else { 20.0 };
                vals.extend_from_slice(&[10.0f32, b2, 50.0]);
            }
        }
        let (ctx, cog) = open_f32_cog(
            "mem://resampled_expr.tif",
            8,
            8,
            3,
            &vals,
            Some("-9999"),
            &[0, 0],
        )
        .await;
        let crs = ctx.get_or_build_crs(&cog).unwrap();

        let p1 = ExprProgram::compile("b3 - b1").unwrap();
        let p2 = ExprProgram::compile("b2 + b3 + b2").unwrap();
        let opts = StatsOptions {
            resample: ResampleMode::Average,
            expressions: Some(vec![
                ("b3 - b1".to_string(), p1),
                ("b2 + b3 + b2".to_string(), p2),
            ]),
            ..StatsOptions::default()
        };
        let json = compute_resampled_statistics(
            &ctx,
            &ResampledStatsParams {
                cog: &cog,
                crs: &crs,
                out_w: 4,
                out_h: 4,
                unscale: false,
                nodata_override: None,
                opts: &opts,
            },
        )
        .await
        .unwrap();

        // First expression ("b3 - b1") only depends on b1 and b3 -> all 16 pixels valid, value = 40.
        let e1 = &json["b1"];
        assert_eq!(e1["valid_pixels"].as_u64(), Some(16));
        assert_eq!(e1["masked_pixels"].as_u64(), Some(0));
        assert!((e1["mean"].as_f64().unwrap() - 40.0).abs() < 1e-4);

        // Second expression ("b2 + b3 + b2") depends on b2 -> top 8 pixels masked by NaN propagation,
        // bottom 8 pixels evaluate to 20 + 50 + 20 = 90.
        let e2 = &json["b2"];
        assert_eq!(e2["valid_pixels"].as_u64(), Some(8));
        assert_eq!(e2["masked_pixels"].as_u64(), Some(8));
        assert!((e2["valid_percent"].as_f64().unwrap() - 50.0).abs() < 1e-5);
        assert!((e2["mean"].as_f64().unwrap() - 90.0).abs() < 1e-4);

        // Constant expression with no referenced bands -> read_bands is empty -> {}.
        let p_const = ExprProgram::compile("42").unwrap();
        let opts_const = StatsOptions {
            resample: ResampleMode::Average,
            expressions: Some(vec![("42".to_string(), p_const)]),
            ..StatsOptions::default()
        };
        let json_const = compute_resampled_statistics(
            &ctx,
            &ResampledStatsParams {
                cog: &cog,
                crs: &crs,
                out_w: 4,
                out_h: 4,
                unscale: false,
                nodata_override: None,
                opts: &opts_const,
            },
        )
        .await
        .unwrap();
        assert!(json_const.as_object().unwrap().is_empty());
    }

    #[tokio::test]
    async fn resampled_statistics_unscale_raw_vs_scaled_and_expressions() {
        // 8x8 2-band U16 raster with nodata=0:
        //   b1: top 4 rows = 0 (nodata), bottom 4 rows = 100; scale=0.1, offset=10.0 => unscaled 20.0
        //   b2: all 64 pixels = 40;                           scale=0.5, offset=-5.0 => unscaled 15.0
        let mut vals = Vec::with_capacity(64 * 2);
        for y in 0..8 {
            for _x in 0..8 {
                let b1 = if y < 4 { 0u16 } else { 100u16 };
                vals.extend_from_slice(&[b1, 40u16]);
            }
        }
        let bytes = build_scaled_u16_geotiff(
            8,
            8,
            2,
            &vals,
            &[(0.1, 10.0), (0.5, -5.0)],
            Some("0"),
        );
        let (ctx, cog) = open_cog_bytes("mem://resampled_unscale.tif", bytes).await;
        let crs = ctx.get_or_build_crs(&cog).unwrap();

        let opts = StatsOptions {
            resample: ResampleMode::Average,
            ..StatsOptions::default()
        };

        // unscale = false: raw integer values
        let raw_json = compute_resampled_statistics(
            &ctx,
            &ResampledStatsParams {
                cog: &cog,
                crs: &crs,
                out_w: 4,
                out_h: 4,
                unscale: false,
                nodata_override: None,
                opts: &opts,
            },
        )
        .await
        .unwrap();
        assert_eq!(raw_json["b1"]["valid_pixels"].as_u64(), Some(8));
        assert_eq!(raw_json["b1"]["mean"].as_f64(), Some(100.0));
        assert_eq!(raw_json["b2"]["valid_pixels"].as_u64(), Some(16));
        assert_eq!(raw_json["b2"]["mean"].as_f64(), Some(40.0));

        // unscale = true: nodata stays masked, valid values get scale * v + offset
        let scaled_json = compute_resampled_statistics(
            &ctx,
            &ResampledStatsParams {
                cog: &cog,
                crs: &crs,
                out_w: 4,
                out_h: 4,
                unscale: true,
                nodata_override: None,
                opts: &opts,
            },
        )
        .await
        .unwrap();
        assert_eq!(scaled_json["b1"]["valid_pixels"].as_u64(), Some(8));
        assert_eq!(scaled_json["b1"]["masked_pixels"].as_u64(), Some(8));
        assert!((scaled_json["b1"]["mean"].as_f64().unwrap() - 20.0).abs() < 1e-4);
        assert_eq!(scaled_json["b2"]["valid_pixels"].as_u64(), Some(16));
        assert!((scaled_json["b2"]["mean"].as_f64().unwrap() - 15.0).abs() < 1e-4);

        // unscale = true with expression: band math runs on unscaled values (20.0 + 15.0 = 35.0)
        let prog = ExprProgram::compile("b1 + b2").unwrap();
        let opts_expr = StatsOptions {
            resample: ResampleMode::Average,
            expressions: Some(vec![("b1 + b2".to_string(), prog)]),
            ..StatsOptions::default()
        };
        let expr_json = compute_resampled_statistics(
            &ctx,
            &ResampledStatsParams {
                cog: &cog,
                crs: &crs,
                out_w: 4,
                out_h: 4,
                unscale: true,
                nodata_override: None,
                opts: &opts_expr,
            },
        )
        .await
        .unwrap();
        assert_eq!(expr_json["b1"]["valid_pixels"].as_u64(), Some(8));
        assert!((expr_json["b1"]["mean"].as_f64().unwrap() - 35.0).abs() < 1e-4);
    }

    #[tokio::test]
    async fn resampled_statistics_keep_f64_for_scale_offset_f32_cannot_hold() {
        let (scale, offset) = (1.000_000_1, 100_000_000.25);
        let bytes = build_scaled_u16_geotiff(8, 8, 1, &[1000; 64], &[(scale, offset)], None);
        let (ctx, cog) = open_cog_bytes("mem://resampled_unscale_f64.tif", bytes).await;
        let crs = ctx.get_or_build_crs(&cog).unwrap();
        let opts = StatsOptions { resample: ResampleMode::Bilinear, ..StatsOptions::default() };
        let json = compute_resampled_statistics(
            &ctx,
            &ResampledStatsParams {
                cog: &cog,
                crs: &crs,
                out_w: 4,
                out_h: 4,
                unscale: true,
                nodata_override: None,
                opts: &opts,
            },
        )
        .await
        .unwrap();
        let expected = 1000.0 * scale + offset;
        assert_eq!(json["b1"]["min"].as_f64(), Some(expected));
        assert_eq!(json["b1"]["max"].as_f64(), Some(expected));
        // Float32 edges would round below the f64 value and leave every bin empty.
        let hist_total = |b: &serde_json::Value| -> f64 {
            b["histogram"][0].as_array().unwrap().iter().filter_map(|c| c.as_f64()).sum()
        };
        assert_eq!(hist_total(&json["b1"]), 16.0);

        // Exact zonal (polygon) and whole-raster statistics keep the f64 values and edges too.
        let (pm, _) = cogzilla_zonal::PolygonMask::from_geojson(&serde_json::json!({
            "type": "Polygon",
            "coordinates": [[[1.0, 1.0], [7.0, 1.0], [7.0, 7.0], [1.0, 7.0], [1.0, 1.0]]],
        }))
        .unwrap();
        for pm in [Some(&pm), None] {
            let json =
                compute_statistics_with_options(&ctx, &cog, 64, pm, true, None, &StatsOptions::default())
                    .await
                    .unwrap();
            let b1 = &json["b1"];
            assert_eq!(b1["max"].as_f64(), Some(expected), "polygon: {}", pm.is_some());
            assert_eq!(Some(hist_total(b1)), b1["count"].as_f64(), "polygon: {}", pm.is_some());
        }
    }

    #[tokio::test]
    async fn resampled_statistics_percentiles_histograms_and_categorical() {
        // 8x8 F32 raster with 4 horizontal stripes (2 rows each) of 10, 20, 30, 40.
        // Downsampled to 4x4 with Average -> 4 pixels each of 10, 20, 30, 40.
        let mut vals = Vec::with_capacity(64);
        for y in 0..8 {
            let v = match y / 2 {
                0 => 10.0f32,
                1 => 20.0,
                2 => 30.0,
                _ => 40.0,
            };
            for _x in 0..8 {
                vals.push(v);
            }
        }
        let (ctx, cog) =
            open_f32_cog("mem://resampled_hist.tif", 8, 8, 1, &vals, None, &[]).await;
        let crs = ctx.get_or_build_crs(&cog).unwrap();

        let opts = StatsOptions {
            resample: ResampleMode::Average,
            percentiles: vec![0.0, 25.0, 50.0, 75.0, 100.0],
            histogram_bins: 4,
            histogram_range: Some((0.0, 40.0)),
            hist_dtype: Some(HistDtype::Float64),
            ..StatsOptions::default()
        };
        let json = compute_resampled_statistics(
            &ctx,
            &ResampledStatsParams {
                cog: &cog,
                crs: &crs,
                out_w: 4,
                out_h: 4,
                unscale: false,
                nodata_override: None,
                opts: &opts,
            },
        )
        .await
        .unwrap();
        let b1 = &json["b1"];
        assert_eq!(b1["percentile_0"].as_f64(), Some(10.0));
        assert_eq!(b1["percentile_25"].as_f64(), Some(10.0));
        assert_eq!(b1["percentile_50"].as_f64(), Some(20.0));
        assert_eq!(b1["percentile_75"].as_f64(), Some(30.0));
        assert_eq!(b1["percentile_100"].as_f64(), Some(40.0));

        let hist = b1["histogram"].as_array().unwrap();
        let counts: Vec<u64> = hist[0]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap())
            .collect();
        // Range [0, 40] with 4 bins: [0,10), [10,20), [20,30), [30,40] => 0, 4, 4, 8
        assert_eq!(counts, vec![0, 4, 4, 8]);

        // Custom histogram_edges: [0, 15, 35, 50] => [4, 8, 4]
        let opts_edges = StatsOptions {
            resample: ResampleMode::Average,
            histogram_edges: Some(vec![0.0, 15.0, 35.0, 50.0]),
            ..StatsOptions::default()
        };
        let json_e = compute_resampled_statistics(
            &ctx,
            &ResampledStatsParams {
                cog: &cog,
                crs: &crs,
                out_w: 4,
                out_h: 4,
                unscale: false,
                nodata_override: None,
                opts: &opts_edges,
            },
        )
        .await
        .unwrap();
        let counts_e: Vec<u64> = json_e["b1"]["histogram"][0]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap())
            .collect();
        assert_eq!(counts_e, vec![4, 8, 4]);

        // Categorical mode with category filter
        let opts_cat = StatsOptions {
            resample: ResampleMode::Average,
            categorical: true,
            categories: Some(vec![10.0, 40.0]),
            ..StatsOptions::default()
        };
        let json_cat = compute_resampled_statistics(
            &ctx,
            &ResampledStatsParams {
                cog: &cog,
                crs: &crs,
                out_w: 4,
                out_h: 4,
                unscale: false,
                nodata_override: None,
                opts: &opts_cat,
            },
        )
        .await
        .unwrap();
        let cats = json_cat["b1"]["categories"].as_object().unwrap();
        assert_eq!(cats.len(), 2);
        assert_eq!(cats["10"].as_u64(), Some(4));
        assert_eq!(cats["40"].as_u64(), Some(4));
    }

    #[tokio::test]
    async fn resampled_statistics_heavy_cpu_offload_and_public_dispatch() {
        // 4x4 constant F32 raster upsampled to 257x257 (66049 > 256*256) exercises
        // the `engine.run_heavy_cpu(compute).await` branch.
        let vals = vec![7.5f32; 16];
        let (ctx, cog) =
            open_f32_cog("mem://resampled_heavy.tif", 4, 4, 1, &vals, None, &[]).await;
        let crs = ctx.get_or_build_crs(&cog).unwrap();

        let opts = StatsOptions {
            resample: ResampleMode::Bilinear,
            ..StatsOptions::default()
        };
        let json = compute_resampled_statistics(
            &ctx,
            &ResampledStatsParams {
                cog: &cog,
                crs: &crs,
                out_w: 257,
                out_h: 257,
                unscale: false,
                nodata_override: None,
                opts: &opts,
            },
        )
        .await
        .unwrap();
        let b1 = &json["b1"];
        assert_eq!(b1["valid_pixels"].as_u64(), Some(257 * 257));
        assert!((b1["mean"].as_f64().unwrap() - 7.5).abs() < 1e-4);

        // Also verify dispatch through public `compute_statistics_with_options` when
        // max_size < raster dims and resample != Nearest.
        let vals8 = vec![12.25f32; 64];
        let (ctx8, cog8) =
            open_f32_cog("mem://resampled_dispatch.tif", 8, 8, 1, &vals8, None, &[]).await;
        let opts_avg = StatsOptions {
            resample: ResampleMode::Average,
            ..StatsOptions::default()
        };
        let dispatched =
            compute_statistics_with_options(&ctx8, &cog8, 4, None, false, None, &opts_avg)
                .await
                .unwrap();
        assert_eq!(dispatched["b1"]["valid_pixels"].as_u64(), Some(16));
        assert!((dispatched["b1"]["mean"].as_f64().unwrap() - 12.25).abs() < 1e-4);
    }

    #[tokio::test]
    async fn resampled_statistics_out_of_range_band_errors() {
        let vals = vec![1.0f32; 16];
        let (ctx, cog) =
            open_f32_cog("mem://resampled_oob.tif", 4, 4, 1, &vals, None, &[]).await;
        let crs = ctx.get_or_build_crs(&cog).unwrap();
        let opts = StatsOptions {
            resample: ResampleMode::Bilinear,
            bidx: Some(vec![5]),
            ..StatsOptions::default()
        };
        let res = compute_resampled_statistics(
            &ctx,
            &ResampledStatsParams {
                cog: &cog,
                crs: &crs,
                out_w: 2,
                out_h: 2,
                unscale: false,
                nodata_override: None,
                opts: &opts,
            },
        )
        .await;
        assert!(res.is_err(), "expected error for out-of-range band index");
    }
}
