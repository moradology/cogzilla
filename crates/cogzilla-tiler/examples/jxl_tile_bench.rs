//! Reproducible 256x256 tile benchmark comparing Cogzilla's pure-Rust Modular JPEG-XL encoder
//! against DEFLATE/ZSTD GeoTIFF (both raw and Predictor 2/3) on lossless `uint16` and `float32`
//! scientific tiles, and against PNG, WebP, and AVIF on 8-bit RGBA visual tiles (#791).
//!
//! Run with:
//! `cargo run --release -p cogzilla-tiler --example jxl_tile_bench --features avif-encode,jxl-encode`

use std::hint::black_box;
use std::time::Instant;

use cogzilla_codec::jxl::decode_jxl_tile;
use cogzilla_codec::jxl_encode::{JxlBitDepth, JxlEncodeOptions, JxlPlanes, encode_jxl_planes};
use cogzilla_codec::slab::BandData;
use cogzilla_codec::{BlockLayout, ByteOrder, Compression, PlanarConfig, Predictor};
use cogzilla_kernel::OutputFormat;
use cogzilla_raster::SampleType;
use cogzilla_tiff::geotiff::{
    GeoTiffGridSpec, GeoTiffWriteOptions, encode_geotiff_f32_with_options,
    write_geotiff_typed_f64_with_options,
};
use cogzilla_tiler::encode::encode_rgba_output;

const W: u32 = 256;
const H: u32 = 256;
const NPIX: usize = (W as usize) * (H as usize);
const BBOX: [f64; 4] = [-122.5, 37.5, -122.0, 38.0];

fn measure_ms<F: FnMut() -> usize>(warmup: usize, iters: usize, mut f: F) -> (usize, f64, f64) {
    let mut size = 0usize;
    for _ in 0..warmup {
        size = black_box(f());
    }
    let mut samples_ms = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        size = black_box(f());
        samples_ms.push(t0.elapsed().as_secs_f64() * 1_000.0);
    }
    samples_ms.sort_by(|a, b| a.total_cmp(b));
    let median = samples_ms[iters / 2];
    let mean = samples_ms.iter().sum::<f64>() / (iters as f64);
    (size, median, mean)
}

fn jxl_layout(bands: u16, sample_type: SampleType) -> BlockLayout {
    BlockLayout {
        tile_width: W,
        tile_height: H,
        sample_type,
        samples_per_pixel: bands,
        planar_config: PlanarConfig::Chunky,
        compression: Compression::Jxl,
        predictor: Predictor::None,
        byte_order: ByteOrder::Little,
        photometric: if bands >= 3 { 2 } else { 1 },
        extra_samples: Vec::new(),
        jpeg_tables: None,
        is_stripped: false,
        ycbcr: None,
    }
}

fn synth_u16_dem_1band() -> Vec<u16> {
    let mut out = Vec::with_capacity(NPIX);
    for y in 0..H {
        for x in 0..W {
            let fx = f64::from(x) / 256.0;
            let fy = f64::from(y) / 256.0;
            let ridge = 1850.0
                + 920.0 * (fx * 5.2 + fy * 2.7).sin()
                + 410.0 * (fx * 11.0 - fy * 8.5).cos()
                + 95.0 * (fx * 29.0 + fy * 23.0).sin();
            let micro = (((x.wrapping_mul(73) ^ y.wrapping_mul(137)) & 15) as f64) - 7.5;
            out.push((ridge + micro).round().clamp(0.0, 65_535.0) as u16);
        }
    }
    out
}

fn synth_u16_multispectral_4band() -> Vec<Vec<u16>> {
    let mut bands = (0..4).map(|_| Vec::with_capacity(NPIX)).collect::<Vec<_>>();
    for y in 0..H {
        for x in 0..W {
            let fx = f64::from(x) / 256.0;
            let fy = f64::from(y) / 256.0;
            let canopy = 1400.0
                + 650.0 * (fx * 6.5 + fy * 4.1).sin()
                + 280.0 * (fx * 17.0 - fy * 13.0).cos();
            let tex = (((x.wrapping_mul(19) ^ y.wrapping_mul(43)) & 31) as f64) * 4.0;
            // Realistic correlated 10m surface reflectance (scaled x10000, quantized step 4).
            let b = ((canopy * 0.55 + tex).round().clamp(0.0, 10_000.0) as u16) & !3;
            let g = ((canopy * 0.80 + tex).round().clamp(0.0, 10_000.0) as u16) & !3;
            let r = ((canopy * 0.65 + tex).round().clamp(0.0, 10_000.0) as u16) & !3;
            let nir = ((2600.0 + canopy * 1.35 + tex).round().clamp(0.0, 12_000.0) as u16) & !3;
            bands[0].push(r);
            bands[1].push(g);
            bands[2].push(b);
            bands[3].push(nir);
        }
    }
    bands
}

fn synth_f32_dem_with_nan() -> Vec<f32> {
    let mut out = Vec::with_capacity(NPIX);
    for y in 0..H {
        for x in 0..W {
            let dx = f64::from(x) - 48.0;
            let dy = f64::from(y) - 52.0;
            if dx * dx + dy * dy < 38.0 * 38.0 {
                out.push(f32::NAN);
                continue;
            }
            let fx = f64::from(x) / 256.0;
            let fy = f64::from(y) / 256.0;
            // Realistic 1m airborne LiDAR 256m x 256m tile (~150m vertical relief, 0.01m cm step).
            let elev_cm = (1425.0
                + 58.0 * (fx * 3.4 + fy * 2.3).sin()
                + 24.0 * (fx * 8.5 - fy * 6.2).cos()
                + 6.5 * (fx * 21.0 + fy * 17.0).sin())
                * 100.0;
            out.push((elev_cm.round() as f32) * 0.01);
        }
    }
    out
}

fn synth_f32_continuous_terrain() -> Vec<f32> {
    let mut out = Vec::with_capacity(NPIX);
    for y in 0..H {
        for x in 0..W {
            if x + y < 40 {
                out.push(f32::NAN);
                continue;
            }
            let fx = x as f32 / 255.0;
            let fy = y as f32 / 255.0;
            // Unquantized continuous 32-bit float elevation (~65k unique IEEE-754 bit patterns).
            let elev = 320.0
                + 420.0 * (fx * 2.7 + fy * 1.9).sin()
                + 95.0 * (fx * 8.1 - fy * 6.4).cos()
                + 0.001_37 * ((x * 257 + y) as f32);
            out.push(elev);
        }
    }
    out
}

fn synth_f32_coastal_bathy_topo() -> Vec<f32> {
    let mut out = Vec::with_capacity(NPIX);
    for y in 0..H {
        for x in 0..W {
            let fx = f64::from(x) / 256.0;
            let fy = f64::from(y) / 256.0;
            // Crosses 0.0 m (signed bathy -850 m to +1650 m coastal range, 1/16 m vertical step).
            let z = -850.0
                + 2500.0 * (0.55 * fx + 0.45 * fy)
                + 210.0 * (fx * 7.5 - fy * 5.3).sin()
                + 55.0 * (fx * 21.0 + fy * 18.0).cos();
            out.push(((z * 16.0).round() / 16.0) as f32);
        }
    }
    out
}

fn synth_rgba_satellite_opaque() -> Vec<u8> {
    let mut rgba = Vec::with_capacity(NPIX * 4);
    for y in 0..H {
        for x in 0..W {
            let fx = f64::from(x) / 256.0;
            let fy = f64::from(y) / 256.0;
            let base = 118.0
                + 54.0 * (fx * 6.0 + fy * 4.0).sin()
                + 28.0 * (fx * 15.0 - fy * 11.0).cos();
            let grain = (((x.wrapping_mul(37) ^ y.wrapping_mul(91)) & 7) as f64) - 3.5;
            let r = (base * 0.92 + grain).round().clamp(0.0, 255.0) as u8;
            let g = (base * 1.04 + grain).round().clamp(0.0, 255.0) as u8;
            let b = (base * 0.81 + grain).round().clamp(0.0, 255.0) as u8;
            rgba.extend_from_slice(&[r, g, b, 255]);
        }
    }
    rgba
}

fn synth_rgba_coastline_masked() -> Vec<u8> {
    let mut rgba = synth_rgba_satellite_opaque();
    for y in 0..H {
        for x in 0..W {
            let idx = ((y * W + x) as usize) * 4;
            let coast = 95.0 + 35.0 * (f64::from(y) / 38.0).sin();
            if f64::from(x) < coast {
                rgba[idx..idx + 4].copy_from_slice(&[0, 0, 0, 0]);
            } else if f64::from(x) < coast + 6.0 {
                let a = (((f64::from(x) - coast) / 6.0) * 255.0).round().clamp(1.0, 254.0) as u8;
                rgba[idx + 3] = a;
            }
        }
    }
    rgba
}

fn main() {
    println!("=== Cogzilla #791 Reproducible 256x256 Tile Benchmark ===");
    println!();

    // -------------------------------------------------------------------------
    // Part A: Scientific Lossless 256x256 Tiles (JXL vs DEFLATE & ZSTD GeoTIFF)
    // -------------------------------------------------------------------------
    println!("### A. Scientific Lossless 256x256 Tiles (Bit-Exact Round-Trip Verified)");
    println!(
        "| Dataset (256x256) | Raw Bytes | JXL Bytes | JXL Med ms | DEFLATE (Pred 1 / Pred 2-3) | ZSTD (Pred 1 / Pred 2-3) | JXL vs Best DEFLATE | JXL vs Best ZSTD |"
    );
    println!(
        "|---|---:|---:|---:|---:|---:|---:|---:|"
    );

    // 1. Uint16 1-band DEM
    {
        let u16_dem = synth_u16_dem_1band();
        let f64_dem: Vec<f64> = u16_dem.iter().map(|&v| f64::from(v)).collect();
        let mut jxl_bytes = Vec::new();
        let (jxl_sz, jxl_med, _) = measure_ms(5, 35, || {
            jxl_bytes =
                encode_jxl_planes(
                    JxlPlanes::U16(&[&u16_dem]),
                    W,
                    H,
                    JxlBitDepth::Uint16,
                    JxlEncodeOptions::lossless(),
                ).unwrap();
            jxl_bytes.len()
        });
        let dec = decode_jxl_tile(&jxl_bytes, &jxl_layout(1, SampleType::Uint16), H, 1, None)
            .expect("decode u16 1-band JXL");
        assert_eq!(dec[0].data.as_u16_slice().unwrap(), u16_dem.as_slice());

        let mk_tif = |compression: Compression, predictor: Predictor| {
            write_geotiff_typed_f64_with_options(
                &f64_dem,
                1,
                SampleType::Uint16,
                GeoTiffGridSpec {
                    width: W,
                    height: H,
                    bbox: BBOX,
                    epsg: 4326,
                    return_mask: false,
                    options: GeoTiffWriteOptions {
                        compression,
                        predictor: Some(predictor),
                        tile_size: Some(256),
                        ..GeoTiffWriteOptions::default()
                    },
                },
            )
            .len()
        };
        let def_raw = mk_tif(Compression::Deflate, Predictor::None);
        let def_p2 = mk_tif(Compression::Deflate, Predictor::HorizontalInt);
        let zst_raw = mk_tif(Compression::Zstd, Predictor::None);
        let zst_p2 = mk_tif(Compression::Zstd, Predictor::HorizontalInt);
        let best_def = def_raw.min(def_p2);
        let best_zst = zst_raw.min(zst_p2);
        println!(
            "| `uint16` 1-band DEM | {} | **{}** | {:.2} | {} / {} | {} / {} | **{:.1}% smaller** | **{:.1}% smaller** |",
            NPIX * 2,
            jxl_sz,
            jxl_med,
            def_raw,
            def_p2,
            zst_raw,
            zst_p2,
            (1.0 - jxl_sz as f64 / best_def as f64) * 100.0,
            (1.0 - jxl_sz as f64 / best_zst as f64) * 100.0,
        );
    }

    // 2. Uint16 4-band Multispectral (RGB+NIR)
    {
        let bands = synth_u16_multispectral_4band();
        let refs: Vec<&[u16]> = bands.iter().map(Vec::as_slice).collect();
        let f64_all: Vec<f64> = bands.iter().flatten().map(|&v| f64::from(v)).collect();
        let mut jxl_bytes = Vec::new();
        let (jxl_sz, jxl_med, _) = measure_ms(3, 25, || {
            jxl_bytes = encode_jxl_planes(
                JxlPlanes::U16(&refs),
                W,
                H,
                JxlBitDepth::Uint16,
                JxlEncodeOptions::lossless(),
            ).unwrap();
            jxl_bytes.len()
        });
        let dec = decode_jxl_tile(&jxl_bytes, &jxl_layout(4, SampleType::Uint16), H, 4, None)
            .expect("decode u16 4-band JXL");
        for b in 0..4 {
            assert_eq!(dec[b].data.as_u16_slice().unwrap(), bands[b].as_slice());
        }

        let mk_tif = |compression: Compression, predictor: Predictor| {
            write_geotiff_typed_f64_with_options(
                &f64_all,
                4,
                SampleType::Uint16,
                GeoTiffGridSpec {
                    width: W,
                    height: H,
                    bbox: BBOX,
                    epsg: 4326,
                    return_mask: false,
                    options: GeoTiffWriteOptions {
                        compression,
                        predictor: Some(predictor),
                        tile_size: Some(256),
                        ..GeoTiffWriteOptions::default()
                    },
                },
            )
            .len()
        };
        let def_raw = mk_tif(Compression::Deflate, Predictor::None);
        let def_p2 = mk_tif(Compression::Deflate, Predictor::HorizontalInt);
        let zst_raw = mk_tif(Compression::Zstd, Predictor::None);
        let zst_p2 = mk_tif(Compression::Zstd, Predictor::HorizontalInt);
        let best_def = def_raw.min(def_p2);
        let best_zst = zst_raw.min(zst_p2);
        println!(
            "| `uint16` 4-band RGBN | {} | **{}** | {:.2} | {} / {} | {} / {} | **{:.1}% smaller** | **{:.1}% smaller** |",
            NPIX * 8,
            jxl_sz,
            jxl_med,
            def_raw,
            def_p2,
            zst_raw,
            zst_p2,
            (1.0 - jxl_sz as f64 / best_def as f64) * 100.0,
            (1.0 - jxl_sz as f64 / best_zst as f64) * 100.0,
        );
    }

    // 3. Float32 DEM (with NaN lake mask) & Float32 Coastal Bathy/Topo
    for (label, plane) in [
        ("`float32` 1m LiDAR DEM (+NaN)", synth_f32_dem_with_nan()),
        ("`float32` Coastal Bathy/Topo", synth_f32_coastal_bathy_topo()),
        ("`float32` Unquantized DEM (+NaN)", synth_f32_continuous_terrain()),
    ] {
        let raw_le: Vec<u8> = plane.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut jxl_bytes = Vec::new();
        let (jxl_sz, jxl_med, _) = measure_ms(3, 25, || {
            jxl_bytes =
                encode_jxl_planes(
                    JxlPlanes::F32(&[&plane]),
                    W,
                    H,
                    JxlBitDepth::Float32,
                    JxlEncodeOptions::lossless(),
                ).unwrap();
            jxl_bytes.len()
        });
        let dec = decode_jxl_tile(&jxl_bytes, &jxl_layout(1, SampleType::Float32), H, 1, None)
            .expect("decode f32 JXL");
        let got = dec[0].data.as_f32_slice().unwrap();
        for (&g, &e) in got.iter().zip(plane.iter()) {
            if e.is_nan() {
                assert!(g.is_nan());
            } else {
                assert_eq!(g.to_bits(), e.to_bits());
            }
        }

        let mk_tif = |compression: Compression, predictor: Predictor| {
            encode_geotiff_f32_with_options(
                W,
                H,
                &raw_le,
                BBOX,
                4326,
                false,
                GeoTiffWriteOptions {
                    compression,
                    predictor: Some(predictor),
                    tile_size: Some(256),
                    ..GeoTiffWriteOptions::default()
                },
            )
            .len()
        };
        let def_raw = mk_tif(Compression::Deflate, Predictor::None);
        let def_p3 = mk_tif(Compression::Deflate, Predictor::FloatingPoint);
        let zst_raw = mk_tif(Compression::Zstd, Predictor::None);
        let zst_p3 = mk_tif(Compression::Zstd, Predictor::FloatingPoint);
        let best_def = def_raw.min(def_p3);
        let best_zst = zst_raw.min(zst_p3);
        println!(
            "| {} | {} | **{}** | {:.2} | {} / {} | {} / {} | **{:.1}% smaller** | **{:.1}% smaller** |",
            label,
            NPIX * 4,
            jxl_sz,
            jxl_med,
            def_raw,
            def_p3,
            zst_raw,
            zst_p3,
            (1.0 - jxl_sz as f64 / best_def as f64) * 100.0,
            (1.0 - jxl_sz as f64 / best_zst as f64) * 100.0,
        );
    }

    println!();
    // -------------------------------------------------------------------------
    // Part B: 8-bit Visual RGBA 256x256 Tiles (JXL vs PNG, WebP, AVIF)
    // -------------------------------------------------------------------------
    println!("### B. 8-bit Visual RGBA 256x256 Tiles (Size in Bytes / Median Latency in ms)");
    println!(
        "| Tile (256x256) | PNG | WebP Lossless | JXL Lossless | WebP q=80 | AVIF q=65 s=8 | JXL Near-Lossless q=75 |"
    );
    println!("|---|---:|---:|---:|---:|---:|---:|");

    for (label, rgba, has_alpha) in [
        ("Satellite RGB (opaque)", synth_rgba_satellite_opaque(), false),
        ("Coastline RGBA (masked)", synth_rgba_coastline_masked(), true),
    ] {
        let mut jxl_ll_bytes = bytes::Bytes::new();
        let (png_sz, png_ms, _) = measure_ms(3, 25, || {
            encode_rgba_output(256, 256, &rgba, OutputFormat::Png, true).len()
        });
        let (webp_ll_sz, webp_ll_ms, _) = measure_ms(2, 15, || {
            encode_rgba_output(256, 256, &rgba, OutputFormat::Webp { quality: None }, true).len()
        });
        let (jxl_ll_sz, jxl_ll_ms, _) = measure_ms(3, 25, || {
            jxl_ll_bytes = encode_rgba_output(
                256,
                256,
                &rgba,
                OutputFormat::Jxl {
                    quality: None,
                    lossless: true,
                },
                true,
            );
            jxl_ll_bytes.len()
        });
        // Verify bit-exact visual lossless decode via decode_jxl_tile.
        let ch_count = if has_alpha { 4 } else { 3 };
        let dec = decode_jxl_tile(
            &jxl_ll_bytes,
            &jxl_layout(ch_count as u16, SampleType::Uint8),
            H,
            ch_count,
            None,
        )
        .expect("decode visual lossless JXL");
        for i in 0..NPIX {
            let a = rgba[i * 4 + 3];
            let exp_rgb = if a == 0 {
                [0, 0, 0]
            } else {
                [rgba[i * 4], rgba[i * 4 + 1], rgba[i * 4 + 2]]
            };
            for c in 0..3 {
                let BandData::U8 { ref data, .. } = dec[c].data else {
                    panic!("expected u8");
                };
                assert_eq!(data[i], exp_rgb[c]);
            }
            if has_alpha {
                let BandData::U8 { ref data, .. } = dec[3].data else {
                    panic!("expected u8 alpha");
                };
                assert_eq!(data[i], a);
            }
        }

        let (webp_q80_sz, webp_q80_ms, _) = measure_ms(3, 25, || {
            encode_rgba_output(
                256,
                256,
                &rgba,
                OutputFormat::Webp {
                    quality: Some(80.0),
                },
                true,
            )
            .len()
        });
        let (avif_sz, avif_ms, _) = measure_ms(2, 10, || {
            encode_rgba_output(
                256,
                256,
                &rgba,
                OutputFormat::Avif {
                    quality: 65,
                    speed: 8,
                },
                true,
            )
            .len()
        });
        let (jxl_q75_sz, jxl_q75_ms, _) = measure_ms(3, 25, || {
            encode_rgba_output(
                256,
                256,
                &rgba,
                OutputFormat::Jxl {
                    quality: Some(75.0),
                    lossless: false,
                },
                true,
            )
            .len()
        });

        println!(
            "| {} | {} B ({:.2} ms) | {} B ({:.2} ms) | **{} B ({:.2} ms)** | {} B ({:.2} ms) | {} B ({:.2} ms) | **{} B ({:.2} ms)** |",
            label,
            png_sz,
            png_ms,
            webp_ll_sz,
            webp_ll_ms,
            jxl_ll_sz,
            jxl_ll_ms,
            webp_q80_sz,
            webp_q80_ms,
            avif_sz,
            avif_ms,
            jxl_q75_sz,
            jxl_q75_ms,
        );
    }
}
