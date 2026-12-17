//! Regression tests for GitHub issue #1281:
//! Mosaic (`/mosaicjson`, `/mosaic/{name}`) and pgSTAC (`bbox`, `feature`, `statistics`)
//! must composite wide sources (`uint32`, `int32`, `float64`) in `f64` instead of pushing
//! them through `f32` while keeping the source dtype header.

use crate::common;
use std::fs;
use std::path::Path;

use cogzilla_kernel::pixel_selection::Selection;
use cogzilla_kernel::{ColormapName, OutputFormat, ResampleMode};
use cogzilla_proj::CrsModel;
use cogzilla_raster::SampleType;
use cogzilla_tiff::fixture::GeoTiffBuilder;
use cogzilla_tiff::geotiff::{GeoTiffLayout, GeoTiffSample, GeoTiffWriteOptions};
use cogzilla_tiler::pgstac_ops::{
    AssetSpec, CrsMosaicParams, Look, PartSize, PlanesTile, StatsPlanesParams, Window,
    burn_polygon_counts, burn_polygon_mask, compute_band_statistics_from_planes,
    compute_feature_stats_planes, render_crs_bbox_mosaic, rings_on_grid,
};
use cogzilla_tiler::style::resolve::StyleInputs;
use cogzilla_zonal::PolygonMask;
use common::{TempDir, get, parse_npy, post_json, post_json_raw, test_engine};
use hyper::StatusCode;
use serde_json::{Value, json};

const W: u32 = 96;
const H: u32 = 64;
const BBOX: [f64; 4] = [0.0, 0.0, 9.6, 6.4];

/// One wide dtype under test. Pixel values are carried as raw bit patterns (`u64`) so every
/// comparison is exact (bit-for-bit for `float64`).
struct Dt {
    tag: &'static str,
    st: SampleType,
    sample: GeoTiffSample,
    descr: &'static str,
    size: usize,
    vals: Vec<u64>,
    /// Sentinel values expected in the leading pixels of any faithful readback.
    head: Vec<u64>,
}

impl Dt {
    fn write_cog(&self, path: &Path) {
        assert_eq!(self.vals.len(), (W * H) as usize);
        let bytes = GeoTiffBuilder::new(W, H).bounds(BBOX).build_raw(
            1,
            self.sample,
            GeoTiffLayout::Planar,
            |buf| {
                for v in &self.vals {
                    buf.extend_from_slice(&v.to_le_bytes()[..self.size]);
                }
            },
        );
        fs::write(path, bytes).expect("write wgs84 cog");
    }

    /// Band 0 of an `.npy` (asserting dtype and `(*, H, W)` shape) as raw bit patterns.
    fn npy_band0(&self, bytes: &[u8]) -> Vec<u64> {
        let npy = parse_npy(bytes);
        assert_eq!(
            npy.descr, self.descr,
            "expected {} npy, got {}",
            self.descr, npy.descr
        );
        assert_eq!(npy.shape[1..], [H as usize, W as usize]);
        npy.body[..(W * H) as usize * self.size]
            .chunks_exact(self.size)
            .map(|c| {
                let mut b = [0u8; 8];
                b[..self.size].copy_from_slice(c);
                u64::from_le_bytes(b)
            })
            .collect()
    }

    /// Bit pattern of a decoded sample (as read back through `f64`).
    fn bits_of(&self, v: f64) -> u64 {
        match self.st {
            SampleType::Uint32 => u64::from(v as u32),
            SampleType::Int32 => u64::from(v as i32 as u32),
            _ => v.to_bits(),
        }
    }

    /// Decode a returned GeoTIFF: dtype must be preserved and values exact.
    async fn tif_band0(
        &self,
        engine: &cogzilla_api::TileEngine,
        dir: &Path,
        name: &str,
        bytes: &[u8],
    ) -> Vec<u64> {
        let (st, vals) = read_tif_band0_f64(engine, dir, name, bytes).await;
        assert_eq!(st, self.st, "{name} dtype");
        vals.into_iter().map(|v| self.bits_of(v)).collect()
    }
}

fn dtypes() -> [Dt; 3] {
    let n_px = (W * H) as usize;
    let mut u32_vals: Vec<u32> = (0..n_px as u32).map(|i| 16_777_216 + i).collect();
    // Put the exact sentinel values from issue #1281 in the first five pixels.
    u32_vals[..5].copy_from_slice(&[0, 4_294_967_295, 16_777_217, 4_294_967_294, 2_147_483_647]);
    let mut i32_vals: Vec<i32> = (0..n_px as i32).map(|i| 16_777_216 + i).collect();
    i32_vals[..4].copy_from_slice(&[16_777_217, 2_147_483_646, -16_777_217, -2_147_483_647]);
    let mut f64_vals: Vec<f64> = (0..n_px).map(|i| 0.6 + (i as f64) * 1e-12).collect();
    f64_vals[..4].copy_from_slice(&[-1e300, 1e300, 0.6, 1.000_000_000_000_000_2]);
    let dt = |tag, st, sample, descr, size, vals: Vec<u64>| {
        let k = if tag == "f64" { 3 } else { 5 }.min(if tag == "i32" { 4 } else { 5 });
        Dt {
            tag,
            st,
            sample,
            descr,
            size,
            head: vals[..k].to_vec(),
            vals,
        }
    };
    [
        dt(
            "u32",
            SampleType::Uint32,
            GeoTiffSample::U32,
            "<u4",
            4,
            u32_vals.iter().map(|&v| u64::from(v)).collect(),
        ),
        dt(
            "i32",
            SampleType::Int32,
            GeoTiffSample::I32,
            "<i4",
            4,
            i32_vals.iter().map(|&v| u64::from(v as u32)).collect(),
        ),
        dt(
            "f64",
            SampleType::Float64,
            GeoTiffSample::F64,
            "<f8",
            8,
            f64_vals.iter().map(|v| v.to_bits()).collect(),
        ),
    ]
}

fn mosaicjson(scenes: &[&Path]) -> Value {
    let scenes: Vec<_> = scenes.iter().map(|p| p.to_string_lossy()).collect();
    json!({
        "mosaicjson": "0.0.3",
        "minzoom": 0,
        "maxzoom": 10,
        "quadkey_zoom": 0,
        "bounds": BBOX,
        "tiles": { "": scenes }
    })
}

async fn read_tif_band0_f64(
    engine: &cogzilla_api::TileEngine,
    dir: &Path,
    name: &str,
    bytes: &[u8],
) -> (SampleType, Vec<f64>) {
    let p = dir.join(name);
    fs::write(&p, bytes).expect("write temp tif");
    let cog = engine
        .tiler
        .open_cog(&p.to_string_lossy())
        .await
        .expect("open output tif");
    let ifd = cog.index.full_res();
    let st = ifd.sample_type;
    assert_eq!((ifd.width, ifd.height), (W, H));
    let n_tiles = (ifd.tiles_across * ifd.tiles_down) as usize;
    let idxs: Vec<Option<u32>> = (0..n_tiles).map(|i| Some(i as u32)).collect();
    let blocks = engine
        .tiler
        .get_blocks(&cog, 0, &idxs)
        .await
        .expect("decode output tif blocks");
    let band_refs: Vec<Option<&cogzilla_codec::DecodedBand>> = blocks
        .iter()
        .map(|t| t.as_ref().and_then(|t| t.bands.first()))
        .collect();
    let src = cogzilla_kernel::BandSource::new(
        ifd.width,
        ifd.height,
        ifd.tile_width,
        ifd.tile_height,
        0,
        0,
        ifd.tiles_across,
        ifd.tiles_down,
        &band_refs,
    );
    let mut vals = Vec::with_capacity((W * H) as usize);
    for r in 0..H as i32 {
        for c in 0..W as i32 {
            vals.push(src.sample_f64_checked(c, r));
        }
    }
    (st, vals)
}

fn bbox_feature_geojson() -> Value {
    json!({
        "type": "Feature",
        "properties": {},
        "geometry": {
            "type": "Polygon",
            "coordinates": [[
                [BBOX[0], BBOX[1]],
                [BBOX[2], BBOX[1]],
                [BBOX[2], BBOX[3]],
                [BBOX[0], BBOX[3]],
                [BBOX[0], BBOX[1]]
            ]]
        }
    })
}

#[tokio::test]
async fn mosaicjson_and_named_mosaic_bbox_feature_and_stats_preserve_exact_uint32_int32_float64() {
    let dir = TempDir::new("mosaic_bbox_f64_1281");
    let dts = dtypes();
    let engine = test_engine();
    let bbox_seg = format!("{},{},{},{}", BBOX[0], BBOX[1], BBOX[2], BBOX[3]);
    let dims = format!("{W}x{H}");
    let feat = bbox_feature_geojson();

    // Per dtype: (cog, 1-scene mosaicjson, 2-scene mosaicjson).
    let mut files = Vec::new();
    for dt in &dts {
        let cog = dir.path().join(format!("{}.tif", dt.tag));
        dt.write_cog(&cog);
        let mj_1 = dir.path().join(format!("{}_1.json", dt.tag));
        let mj_2 = dir.path().join(format!("{}_2.json", dt.tag));
        let doc_2 = mosaicjson(&[&cog, &cog]);
        fs::write(&mj_1, serde_json::to_vec(&mosaicjson(&[&cog])).unwrap()).unwrap();
        fs::write(&mj_2, serde_json::to_vec(&doc_2).unwrap()).unwrap();
        let (st, _) = post_json(
            &engine,
            "/mosaic/register",
            &json!({ "name": format!("{}_1281", dt.tag), "catalog": doc_2 }),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        files.push((cog, mj_1, mj_2));
    }

    // 1-3. Parity with /cog across /mosaicjson/bbox (1-scene, 2-scene, highest), /mosaic/{name}/bbox,
    // /mosaicjson/feature (.npy) and .tif outputs, for uint32, int32 and float64.
    for (dt, (cog, mj_1, mj_2)) in dts.iter().zip(&files) {
        let tag = dt.tag;
        let cog_resp = get(
            &engine,
            &format!("/cog/bbox/{bbox_seg}/{dims}.npy?url={}", cog.display()),
        )
        .await;
        assert_eq!(cog_resp.status, StatusCode::OK);
        let cog_vals = dt.npy_band0(&cog_resp.body);
        assert_eq!(
            cog_vals[..dt.head.len()],
            dt.head[..],
            "{tag} /cog sentinels"
        );

        for (label, uri) in [
            (
                format!("mosaicjson {tag} 1-scene npy"),
                format!(
                    "/mosaicjson/bbox/{bbox_seg}/{dims}.npy?url={}",
                    mj_1.display()
                ),
            ),
            (
                format!("mosaicjson {tag} 2-scene npy"),
                format!(
                    "/mosaicjson/bbox/{bbox_seg}/{dims}.npy?url={}",
                    mj_2.display()
                ),
            ),
            (
                format!("mosaicjson {tag} 2-scene highest npy"),
                format!(
                    "/mosaicjson/bbox/{bbox_seg}/{dims}.npy?url={}&pixel_selection=highest",
                    mj_2.display()
                ),
            ),
            (
                format!("named mosaic {tag} npy"),
                format!("/mosaic/{tag}_1281/bbox/{bbox_seg}/{dims}.npy"),
            ),
        ] {
            let resp = get(&engine, &uri).await;
            assert_eq!(resp.status, StatusCode::OK, "{label}");
            assert_eq!(
                dt.npy_band0(&resp.body),
                cog_vals,
                "{label} must match /cog bit-for-bit"
            );
        }

        let feat_resp = post_json_raw(
            &engine,
            &format!("/mosaicjson/feature/{dims}.npy?url={}", mj_2.display()),
            &feat,
        )
        .await;
        assert_eq!(feat_resp.status, StatusCode::OK);
        assert_eq!(
            dt.npy_band0(&feat_resp.body),
            cog_vals,
            "mosaicjson {tag} feature npy must match /cog"
        );

        for (label, uri, fname) in [
            (
                format!("mosaicjson {tag} tif"),
                format!(
                    "/mosaicjson/bbox/{bbox_seg}/{dims}.tif?url={}",
                    mj_2.display()
                ),
                format!("out_{tag}_mj.tif"),
            ),
            (
                format!("named mosaic {tag} tif"),
                format!("/mosaic/{tag}_1281/bbox/{bbox_seg}/{dims}.tif"),
                format!("out_{tag}_named.tif"),
            ),
        ] {
            let resp = get(&engine, &uri).await;
            assert_eq!(resp.status, StatusCode::OK, "{label}");
            let got = dt.tif_band0(&engine, dir.path(), &fname, &resp.body).await;
            assert_eq!(got, cog_vals, "{label} must preserve exact {tag} values");
        }
    }

    // 4. GET /mosaicjson/statistics and POST /mosaicjson/statistics on uint32 must preserve exact unique count!
    let (u32_path, u32_mj_1, u32_mj_2) = &files[0];
    let cog_stats_resp = get(
        &engine,
        &format!(
            "/cog/statistics?url={}&categorical=true",
            u32_path.display()
        ),
    )
    .await;
    assert_eq!(cog_stats_resp.status, StatusCode::OK);
    let cog_stats = cog_stats_resp.json();
    let cog_unique = cog_stats["b1"]["unique"]
        .as_u64()
        .expect("cog unique count");

    for (label, uri) in [
        (
            "GET /mosaicjson/statistics 1-scene",
            format!(
                "/mosaicjson/statistics?url={}&categorical=true",
                u32_mj_1.display()
            ),
        ),
        (
            "GET /mosaicjson/statistics 2-scene",
            format!(
                "/mosaicjson/statistics?url={}&categorical=true",
                u32_mj_2.display()
            ),
        ),
        (
            "GET /mosaic/u32_1281/statistics",
            "/mosaic/u32_1281/statistics?categorical=true".to_string(),
        ),
    ] {
        let resp = get(&engine, &uri).await;
        assert_eq!(resp.status, StatusCode::OK, "{label}");
        let v = resp.json();
        assert_eq!(
            v["b1"]["unique"].as_u64(),
            Some(cog_unique),
            "{label} lost unique uint32 values through f32 quantization"
        );
        assert_eq!(
            v["b1"]["max"].as_f64(),
            Some(4_294_967_295.0),
            "{label} max"
        );
    }

    let (st, post_stats) = post_json(
        &engine,
        &format!(
            "/mosaicjson/statistics?url={}&categorical=true",
            u32_mj_2.display()
        ),
        &feat,
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let post_unique = post_stats["properties"]["statistics"]["b1"]["unique"]
        .as_u64()
        .or_else(|| {
            post_stats["properties"]["statistics"]["b1"]["unique"]
                .as_f64()
                .map(|v| v as u64)
        });
    assert_eq!(
        post_unique,
        Some(cog_unique),
        "POST /mosaicjson/statistics 2-scene must preserve exact uint32 unique count (got: {})",
        post_stats["properties"]["statistics"]["b1"]["unique"]
    );
}

#[tokio::test]
async fn pgstac_planes_crs_mosaic_and_stats_ops_preserve_exact_uint32_int32_float64() {
    let dir = TempDir::new("pgstac_bbox_f64_1281");
    let dts = dtypes();
    let paths: Vec<_> = dts
        .iter()
        .map(|dt| {
            let p = dir.path().join(format!("pg_{}.tif", dt.tag));
            dt.write_cog(&p);
            p
        })
        .collect();
    let scenes_of: Vec<Vec<Vec<String>>> = paths
        .iter()
        .map(|p| vec![vec![p.to_string_lossy().into_owned()]])
        .collect();
    let (u32_path, f64_path) = (&paths[0], &paths[2]);
    let u32_vals: Vec<u32> = dts[0].vals.iter().map(|&b| b as u32).collect();
    let engine = test_engine();
    let feat = bbox_feature_geojson();
    let (mask, _bbox) = PolygonMask::from_geojson(&feat).expect("polygon mask");
    let look = Look {
        rescale: &[],
        colormap: ColormapName::Grayscale,
        custom: None,
        formula: None,
        asked: Some((OutputFormat::Npy, "application/x-binary")),
        jpeg_quality: 75,
        return_mask: true,
        mapped: false,
    };

    // 1. PlanesTile::picture (.npy) + as_geotiff (.tif) on uint32, int32, float64
    let make_job = |selection: Selection, with_mask: bool| PlanesTile {
        assets: vec![AssetSpec {
            name: "data".into(),
            indexes: None,
            expression: None,
        }],
        as_band: false,
        expression: None,
        selection,
        quality_expr: None,
        resampling: ResampleMode::Nearest,
        reproject: ResampleMode::Nearest,
        nodata: None,
        array: true,
        window: Window::Part {
            bbox: BBOX,
            mercator: false,
            width: W,
            height: H,
            size: PartSize::Exact(W, H),
            mask: with_mask.then(|| {
                (
                    std::sync::Arc::new(mask.clone()),
                    tokio::sync::OnceCell::new(),
                )
            }),
            burn_mask: burn_polygon_mask,
            unscale: false,
        },
        pool: true,
        index: false,
    };

    for (dt, scenes) in dts.iter().zip(&scenes_of) {
        let tag = dt.tag;
        for (sel, with_mask) in [(Selection::First, false), (Selection::Highest, true)] {
            let (npy, ct) = make_job(sel, with_mask)
                .picture(
                    &engine.tiler,
                    scenes,
                    W as usize,
                    H as usize,
                    &look,
                    |st, _| st,
                )
                .await
                .unwrap_or_else(|e| panic!("pgstac planes {tag}: {e:?}"));
            assert_eq!(ct, "application/x-binary");
            assert_eq!(
                dt.npy_band0(&npy),
                dt.vals,
                "pgstac PlanesTile {tag} npy (sel={sel:?}, mask={with_mask})"
            );

            let (tif, tif_ct) = cogzilla_tiler::output::finalize::finalize_staged(
                cogzilla_tiler::output::finalize::StagedInput::Npy {
                    bytes: npy,
                    width: W,
                    height: H,
                },
                cogzilla_tiler::output::finalize::FinalDestination::GeoTiff {
                    grid: cogzilla_tiler::output::finalize::FinalGrid {
                        width: W,
                        height: H,
                        bbox: BBOX,
                        epsg: 4326,
                        return_mask: true,
                        tiff_options: GeoTiffWriteOptions::default(),
                    },
                    nodata: None,
                },
            )
            .unwrap();
            assert_eq!(tif_ct, "image/tiff; application=geotiff");
            let name = format!("pg_out_{tag}_{sel:?}.tif");
            let got = dt.tif_band0(&engine, dir.path(), &name, &tif).await;
            assert_eq!(got, dt.vals, "pgstac {tag} tif (sel={sel:?})");
        }
    }

    // 2. render_crs_bbox_mosaic (arbitrary CRS path) on uint32, int32 & float64
    for (dt, scenes) in dts.iter().zip(&scenes_of) {
        let expected_st = dt.st;
        let params = CrsMosaicParams {
            scenes,
            bbox: BBOX,
            dst_crs: &CrsModel::WGS84,
            dst_epsg: 4326,
            fixed_dims: Some((W as usize, H as usize)),
            size: PartSize::Exact(W, H),
            mask: None,
            asset_as_band: false,
            resampling: ResampleMode::Nearest,
            reproject: ResampleMode::Nearest,
            selection: Some(Selection::First),
            quality_expr: None,
            nodata: None,
            unscale: false,
            colormap_explicit: false,
            custom_lut: None,
            color_formula: None,
            has_rescale: false,
            want_array: true,
            tiff: false,
            has_expr: false,
            has_algorithm: false,
            format: Some((OutputFormat::Npy, "application/x-binary")),
            explicit_jpg: false,
            jpeg_quality: 75,
            return_mask: true,
            geotiff_opts: GeoTiffWriteOptions::default(),
            tiff_raw_values: false,
            style: StyleInputs {
                bidx: &[1],
                ..Default::default()
            },
            output_dtype: Some(expected_st),
            array_rule: None,
            array_expr: None,
        };
        let (npy, _) = render_crs_bbox_mosaic(&engine.tiler, &params)
            .await
            .expect("render_crs_bbox_mosaic");
        assert_eq!(
            dt.npy_band0(&npy),
            dt.vals,
            "render_crs_bbox_mosaic {}",
            dt.tag
        );
    }

    // 3. compute_feature_stats_planes + compute_band_statistics_from_planes on uint32 & float64
    let assets = [AssetSpec {
        name: "data".into(),
        indexes: None,
        expression: None,
    }];
    let stats_params = StatsPlanesParams {
        assets: &assets,
        asset_as_band: false,
        resampling: ResampleMode::Nearest,
        reproject: ResampleMode::Nearest,
        selection: Some(Selection::First),
        quality_expr: None,
        size: PartSize::Exact(W, H),
        bbox: BBOX,
        mercator: false,
        expression: None,
        single: false,
        algorithm: None,
        unscale: false,
        nodata: None,
        cover_scale: 1,
    };
    let planes = compute_feature_stats_planes(
        &engine.tiler,
        vec![(
            "item-u32".into(),
            vec![u32_path.to_string_lossy().into_owned()],
        )],
        &mask,
        &stats_params,
        burn_polygon_counts,
    )
    .await
    .expect("pgstac stats planes u32")
    .expect("non-empty planes");
    let rings = rings_on_grid(&mask, planes.bounds, (planes.width, planes.height), false);
    let opts = cogzilla_tiler::zonal_grid::StatsOptions {
        categorical: true,
        ..cogzilla_tiler::zonal_grid::StatsOptions::default()
    };
    let stats_json = compute_band_statistics_from_planes(
        planes.canvas,
        &planes.descriptions,
        &rings,
        planes.width,
        planes.height,
        &opts,
        1,
        false,
    )
    .expect("pgstac band stats u32");
    let expected_unique: std::collections::HashSet<u32> = u32_vals.iter().copied().collect();
    let band_obj = stats_json.get("b1").expect("b1 stats object");
    assert_eq!(
        band_obj["unique"].as_f64(),
        Some(expected_unique.len() as f64),
        "pgSTAC statistics lost unique uint32 values through f32 quantization"
    );
    let hist_vals: std::collections::HashSet<u64> = band_obj["histogram"][1]
        .as_array()
        .expect("categorical histogram values")
        .iter()
        .filter_map(Value::as_u64)
        .collect();
    assert_eq!(hist_vals.len(), expected_unique.len());
    assert!(hist_vals.contains(&16_777_217));
    assert!(hist_vals.contains(&4_294_967_294));
    assert!(hist_vals.contains(&2_147_483_647));

    let f64_planes = compute_feature_stats_planes(
        &engine.tiler,
        vec![(
            "item-f64".into(),
            vec![f64_path.to_string_lossy().into_owned()],
        )],
        &mask,
        &stats_params,
        burn_polygon_counts,
    )
    .await
    .expect("pgstac stats planes f64")
    .expect("non-empty f64 planes");
    assert_eq!(f64_planes.canvas[0][0].to_bits(), (-1e300_f64).to_bits());
    assert_eq!(f64_planes.canvas[0][1].to_bits(), 1e300_f64.to_bits());
    assert_eq!(f64_planes.canvas[0][2].to_bits(), 0.6_f64.to_bits());
}
