//! Exported files must read back in GDAL with the source's samples, validity, alpha and
//! band scaling (#3340).

use cogzilla_tiff::fixture::RawTiffBuilder;
use cogzilla_tiff::{CogIndex, parse_cog};
use serde_json::{Value, json};

use super::*;

const URL: &str = "local://source.tif";

/// `(dtype name, bits, TIFF SampleFormat)`.
const DTYPES: [(&str, u16, u16); 8] = [
    ("uint8", 8, 1),
    ("int8", 8, 2),
    ("uint16", 16, 1),
    ("int16", 16, 2),
    ("uint32", 32, 1),
    ("int32", 32, 2),
    ("float32", 32, 3),
    ("float64", 64, 3),
];

fn le(dtype: &str, values: &[f64]) -> Vec<u8> {
    let put = |&v: &f64| match dtype {
        "uint8" => vec![v as u8],
        "int8" => vec![v as i8 as u8],
        "uint16" => (v as u16).to_le_bytes().to_vec(),
        "int16" => (v as i16).to_le_bytes().to_vec(),
        "uint32" => (v as u32).to_le_bytes().to_vec(),
        "int32" => (v as i32).to_le_bytes().to_vec(),
        "float32" => (v as f32).to_le_bytes().to_vec(),
        "float64" => v.to_le_bytes().to_vec(),
        other => panic!("unknown dtype {other}"),
    };
    values.iter().flat_map(put).collect()
}

fn from_le(dtype: &str, raw: &[u8]) -> Vec<f64> {
    let width = DTYPES.iter().find(|d| d.0 == dtype).unwrap().1 as usize / 8;
    raw.chunks_exact(width)
        .map(|c| match dtype {
            "uint8" => f64::from(c[0]),
            "int8" => f64::from(c[0] as i8),
            "uint16" => f64::from(u16::from_le_bytes(c.try_into().unwrap())),
            "int16" => f64::from(i16::from_le_bytes(c.try_into().unwrap())),
            "uint32" => f64::from(u32::from_le_bytes(c.try_into().unwrap())),
            "int32" => f64::from(i32::from_le_bytes(c.try_into().unwrap())),
            "float32" => f64::from(f32::from_le_bytes(c.try_into().unwrap())),
            _ => f64::from_le_bytes(c.try_into().unwrap()),
        })
        .collect()
}

/// One-row chunky source on a `[0, 0, width, 1]` EPSG:4326 grid; `pixels` interleaves bands.
fn source(dtype: &str, bands: u16, pixels: &[f64]) -> RawTiffBuilder {
    let &(_, bits, format) = DTYPES.iter().find(|d| d.0 == dtype).unwrap();
    let width = pixels.len() as u32 / u32::from(bands);
    RawTiffBuilder::new(width, 1)
        .bands(bands)
        .bps(bits)
        .sample_format(format)
        .geo_4326_bbox([0., 0., f64::from(width), 1.])
        .pixels_bytes(le(dtype, pixels))
}

/// Exported file, uncompressed in strips so stored bytes can be read directly.
struct Exported {
    bytes: Bytes,
    index: CogIndex,
    dtype: String,
}

impl Exported {
    fn new(bytes: Bytes, dtype: &str) -> Self {
        let index = parse_cog(&bytes).unwrap();
        let dtype = dtype.to_string();
        Self {
            bytes,
            index,
            dtype,
        }
    }

    fn bands(&self) -> u16 {
        self.index.full_res().samples_per_pixel
    }

    fn band(&self, band: u16) -> Vec<f64> {
        let (off, len) = self.index.full_res().tile_byte_range(0, 0, band).unwrap();
        from_le(&self.dtype, &self.bytes[off as usize..][..len as usize])
    }

    fn internal_mask(&self) -> Option<Vec<u8>> {
        let ifd = self.index.full_res();
        let (off, _) = ifd.mask_ifd.as_ref()?.tile_byte_range(0).unwrap();
        let bit = |x: usize| self.bytes[off as usize + x / 8] >> (7 - x % 8) & 1;
        Some((0..ifd.width as usize).map(|x| bit(x) * 255).collect())
    }

    /// `GetMaskBand()` of GDAL: internal mask, then nodata, then a Byte or UInt16 alpha band of
    /// a 2- or 4-band file scaled to 8 bits by integer division, else all valid.
    fn gdal_mask(&self, band: u16) -> Vec<u8> {
        let ifd = self.index.full_res();
        if let Some(mask) = self.internal_mask() {
            return mask;
        }
        let values = self.band(band);
        if let Some(nd) = self.index.nodata_f64 {
            let hit = |v: f64| v == nd || (v.is_nan() && nd.is_nan());
            return values.iter().map(|&v| u8::from(!hit(v)) * 255).collect();
        }
        let scale = match self.dtype.as_str() {
            "uint8" => 1.,
            "uint16" => 257.,
            _ => return vec![255; values.len()],
        };
        if matches!(self.bands(), 2 | 4) && matches!(ifd.extra_samples.last(), Some(1 | 2)) {
            let alpha = self.band(self.bands() - 1);
            return alpha.iter().map(|a| (a / scale) as u8).collect();
        }
        vec![255; values.len()]
    }
}

fn raw_write() -> Value {
    json!({"compression": "none", "tile_size": 0, "overviews": false})
}

async fn export_bytes(source: Vec<u8>, request: Value) -> Result<Bytes, WasmError> {
    let engine = WasmEngine::default();
    engine.register_local_cog(URL.into(), source.into());
    let request: CogExportRequest = serde_json::from_value(request).unwrap();
    engine.export_cog(URL, &request).await
}

async fn export(source: RawTiffBuilder, dtype: &str, mut request: Value) -> Exported {
    request["write"] = raw_write();
    if request.get("reproject").is_none() {
        request["reproject"] = json!("nearest");
    }
    Exported::new(export_bytes(source.build(), request).await.unwrap(), dtype)
}

fn encode(dtype: &str, bands: u16, values: &[f64], mask: &[u8], nodata: Value) -> Exported {
    let spec: EncodeCogSpec = serde_json::from_value(json!({
        "width": mask.len(), "height": 1, "bands": bands, "epsg": 4326,
        "bounds": [1, 1, 2, 2], "dtype": dtype, "nodata": nodata, "write": raw_write(),
    }))
    .unwrap();
    let bytes = encode_cog_buffer(&le(dtype, values), Some(mask), &spec).unwrap();
    Exported::new(bytes, dtype)
}

#[test]
fn encode_cog_mask_reads_as_gdal_validity_for_every_dtype() {
    let mut failures = Vec::new();
    for (dtype, ..) in DTYPES {
        for bands in 1..=4u16 {
            let values: Vec<f64> = (0..bands).flat_map(|b| [11. + f64::from(b), 22.]).collect();
            let out = encode(dtype, bands, &values, &[0, 255], Value::Null);
            let masks: Vec<_> = (0..bands).map(|b| out.gdal_mask(b)).collect();
            if out.bands() != bands || masks.iter().any(|m| m != &[0, 255]) {
                failures.push(format!("{dtype}x{bands}: {} bands {masks:?}", out.bands()));
            }
            assert_eq!(out.band(0), [11., 22.]);
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

#[tokio::test]
async fn float_crops_store_the_finite_nodata_value() {
    let mut failures = Vec::new();
    for dtype in ["int16", "float32", "float64"] {
        for nodata in [-9999., 0., -3.4e38] {
            if dtype == "int16" && nodata < -32768. {
                continue;
            }
            for return_mask in [Value::Null, json!(true), json!(false)] {
                let src = source(dtype, 1, &[nodata, 7.]).nodata(nodata.to_string());
                let out = export(src, dtype, json!({"return_mask": return_mask})).await;
                let stored = if dtype == "float32" {
                    f64::from(nodata as f32)
                } else {
                    nodata
                };
                let (values, mask) = (out.band(0), out.gdal_mask(0));
                let ok = values == [stored, 7.]
                    && out.internal_mask().is_none_or(|m| m == [0, 255])
                    && out.index.nodata_f64 == Some(nodata)
                    && (dtype == "float32" || mask == [0, 255]);
                if !ok {
                    failures.push(format!(
                        "{dtype} nodata={nodata} mask={return_mask}: {values:?} {mask:?}"
                    ));
                }
            }
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

#[tokio::test]
async fn rgba_crops_keep_translucent_and_opaque_alpha() {
    let mut failures = Vec::new();
    for (dtype, scale) in [("uint8", 1.), ("uint16", 257.)] {
        for kind in [1u16, 2] {
            for alpha in [[0., 127., 255.], [127., 200., 255.], [255.; 3]] {
                for request in [
                    json!({}),
                    json!({"return_mask": true}),
                    json!({"bidx": [1, 2, 3, 4]}),
                    json!({"bidx": [1, 2, 3], "return_mask": true}),
                ] {
                    let alpha = alpha.map(|a| a * scale);
                    let pixels: Vec<f64> = alpha.iter().flat_map(|&a| [10., 20., 30., a]).collect();
                    let src = source(dtype, 4, &pixels).photometric(2).extra_samples(kind);
                    let out = export(src, dtype, request.clone()).await;
                    let ifd = out.index.full_res();
                    let ok = out.bands() == 4
                        && out.band(3) == alpha
                        && ifd.extra_samples == [kind]
                        && ifd.photometric == 2
                        && ifd.mask_ifd.is_none()
                        && (0..3).all(|b| out.band(b) == [10. * f64::from(b + 1); 3]);
                    if !ok {
                        let last = out.band(out.bands() - 1);
                        failures.push(format!(
                            "{dtype} ES={kind} {request}: {} bands, ES {:?}, {alpha:?} -> {last:?}",
                            out.bands(),
                            ifd.extra_samples
                        ));
                    }
                }
            }
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

#[tokio::test]
async fn wide_dtypes_export_bit_exact() {
    let step = 2f64.powi(-40);
    let mut failures = Vec::new();
    for (dtype, values) in [
        ("int32", [16_777_216., 16_777_217.]),
        ("int32", [f64::from(i32::MIN), f64::from(i32::MAX)]),
        ("uint32", [4_294_967_294., 4_294_967_295.]),
        ("float64", [1., 1. + step]),
    ] {
        for resampling in ["nearest", "bilinear", "cubic"] {
            for return_mask in [Value::Null, json!(true), json!(false)] {
                let request = json!({"reproject": resampling, "return_mask": return_mask});
                let out = export(source(dtype, 1, &values), dtype, request).await;
                if out.band(0) != values {
                    failures.push(format!(
                        "{dtype} {resampling}: {values:?} -> {:?}",
                        out.band(0)
                    ));
                }
            }
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

#[tokio::test]
async fn unscaled_float64_crops_stay_float64_3088() {
    // Beyond the range and the precision of `Float32`; the last pixel is missing.
    let values = [1e39, 16_777_217., -9999.];
    for (scaling, expected) in [
        (None, [1e39, 16_777_217.]),
        (Some((0, 2., 1.)), [2e39 + 1., 33_554_435.]),
    ] {
        for return_mask in [Value::Null, json!(true), json!(false)] {
            let mut src = source("float64", 1, &values).nodata("-9999");
            if let Some(scaling) = scaling {
                src = src.gdal_metadata(scaling_xml(&[scaling]));
            }
            let request = json!({"unscale": true, "return_mask": return_mask});
            let out = export(src, "float64", request).await;
            let ifd = out.index.full_res();
            assert_eq!(ifd.sample_type, SampleType::Float64);
            assert_eq!(out.band(0)[..2], expected);
            assert_eq!(out.gdal_mask(0), [255, 255, 0]);
            assert_eq!(out.index.scales_f64[0], 1.);
        }
    }
}

fn scaling_xml(items: &[(u16, f64, f64)]) -> String {
    let item = |&(b, scale, offset): &(u16, f64, f64)| {
        format!(
            r#"<Item name="OFFSET" sample="{b}" role="offset">{offset}</Item><Item name="SCALE" sample="{b}" role="scale">{scale}</Item>"#
        )
    };
    let items: String = items.iter().map(item).collect();
    format!("<GDALMetadata>{items}</GDALMetadata>")
}

#[tokio::test]
async fn raw_crops_keep_band_scaling_and_unscaled_crops_drop_it() {
    let xml = scaling_xml(&[(0, 0.5, 7.), (1, 1e-300, -0.1)]);
    let mut failures = Vec::new();
    for (dtype, ..) in DTYPES {
        for (request, scales, offsets) in [
            (json!({}), vec![0.5, 1e-300, 1.], vec![7., -0.1, 0.]),
            (json!({"bidx": [2]}), vec![1e-300], vec![-0.1]),
            (json!({"bidx": [3, 1]}), vec![1., 0.5], vec![0., 7.]),
            (json!({"bidx": [3]}), vec![1.], vec![0.]),
        ] {
            let src = source(dtype, 3, &[10., 1., 5., 20., 2., 6.])
                .gdal_metadata(xml.clone())
                .extra_samples(0)
                .extra_samples(0);
            let out = export(src, dtype, request.clone()).await;
            if out.index.scales_f64 != scales || out.index.offsets_f64 != offsets {
                failures.push(format!(
                    "{dtype} {request}: {:?} {:?}",
                    out.index.scales_f64, out.index.offsets_f64
                ));
            }
        }
        // Applied scaling must not be recorded again.
        let src = source(dtype, 1, &[10., 20.]).gdal_metadata(scaling_xml(&[(0, 0.5, 7.)]));
        let out_dtype = if dtype == "float64" { dtype } else { "float32" };
        let out = export(src, out_dtype, json!({"unscale": true})).await;
        assert_eq!(out.band(0), [12., 17.]);
        assert_eq!(
            (out.index.scales_f64[0], out.index.offsets_f64[0]),
            (1., 0.)
        );
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

#[tokio::test]
async fn bands_that_miss_different_pixels_keep_their_own_validity() {
    for dtype in ["int16", "int32", "float32", "float64"] {
        for return_mask in [Value::Null, json!(true), json!(false)] {
            let src = source(dtype, 2, &[-9999., 5., 7., -9999., 8., 9.])
                .extra_samples(0)
                .nodata("-9999");
            let out = export(src, dtype, json!({"return_mask": return_mask})).await;
            assert_eq!(out.band(0), [-9999., 7., 8.]);
            assert_eq!(out.band(1), [5., -9999., 9.]);
            assert_eq!(out.gdal_mask(0), [0, 255, 255], "{dtype} {return_mask}");
            assert_eq!(out.gdal_mask(1), [255, 0, 255], "{dtype} {return_mask}");
        }
    }
}

#[tokio::test]
async fn nan_and_absent_nodata_keep_missing_pixels_invalid() {
    for dtype in ["float32", "float64"] {
        for return_mask in [Value::Null, json!(true), json!(false)] {
            for nodata in [Some("nan"), None] {
                let mut src = source(dtype, 1, &[f64::NAN, 7.]);
                if let Some(nodata) = nodata {
                    src = src.nodata(nodata);
                }
                let out = export(src, dtype, json!({"return_mask": return_mask})).await;
                let values = out.band(0);
                assert!(values[0].is_nan() && values[1] == 7.);
                assert_eq!(
                    out.gdal_mask(0),
                    [0, 255],
                    "{dtype} {return_mask} {nodata:?}"
                );
                assert_eq!(out.internal_mask().is_some(), return_mask != json!(false));
            }
        }
        // Nothing is missing: no mask and no invented nodata.
        let out = export(source(dtype, 1, &[1., 7.]), dtype, json!({})).await;
        assert!(out.internal_mask().is_none() && out.index.nodata_f64.is_none());
    }
}

#[tokio::test]
async fn pixels_outside_the_source_are_invalid_in_every_dtype() {
    for (dtype, ..) in DTYPES {
        for nodata in [None, Some("99")] {
            let mut src = source(dtype, 1, &[5., 7.]);
            if let Some(nodata) = nodata {
                src = src.nodata(nodata);
            }
            let out = export(src, dtype, json!({"bounds": [-1, 0, 2, 1]})).await;
            assert_eq!(out.band(0)[1..], [5., 7.], "{dtype}");
            assert_eq!(out.gdal_mask(0), [0, 255, 255], "{dtype} {nodata:?}");
        }
        let src = source(dtype, 2, &[5., 100., 7., 50.]).extra_samples(2);
        let out = export(src, dtype, json!({"bounds": [-1, 0, 2, 1]})).await;
        assert_eq!(out.band(1), [0., 100., 50.], "{dtype}");
        assert_eq!(out.gdal_mask(0)[0], 0, "{dtype}");
    }
}

#[tokio::test]
async fn nodata_override_replaces_the_source_value() {
    for dtype in ["int32", "float32", "float64"] {
        let src = source(dtype, 1, &[-9999., 7.]).nodata("-9999");
        let out = export(src, dtype, json!({"nodata": 7})).await;
        assert_eq!(out.band(0), [-9999., 7.], "{dtype}");
        assert_eq!(out.gdal_mask(0), [255, 0], "{dtype}");
        assert_eq!(out.index.nodata_f64, Some(7.));
    }
}

#[tokio::test]
async fn band_selection_decides_whether_alpha_is_written() {
    let rgba = |alpha: [f64; 2]| {
        let pixels: Vec<f64> = alpha.iter().flat_map(|&a| [10., 20., 30., a]).collect();
        source("uint8", 4, &pixels).photometric(2).extra_samples(2)
    };
    let translucent = [0., 127.];
    for (alpha, request, bands, extra) in [
        // An explicit selection without alpha still needs it where it is not opaque.
        (
            translucent,
            json!({"bidx": [3, 2, 1]}),
            vec![30., 20., 10., 0.],
            vec![2],
        ),
        (translucent, json!({"bidx": [1]}), vec![10., 0.], vec![2]),
        (
            [255.; 2],
            json!({"bidx": [3, 2, 1]}),
            vec![30., 20., 10.],
            vec![],
        ),
        // `return_mask=false` drops alpha unless its band is selected by number.
        (
            translucent,
            json!({"return_mask": false}),
            vec![0.; 3],
            vec![],
        ),
        (
            [255.; 2],
            json!({"return_mask": false}),
            vec![10., 20., 30.],
            vec![],
        ),
        (
            translucent,
            json!({"bidx": [1, 4], "return_mask": false}),
            vec![10., 0.],
            vec![2],
        ),
        // Alpha that does not come last is plain data.
        ([127.; 2], json!({"bidx": [4, 1]}), vec![127., 10.], vec![0]),
        ([127.; 2], json!({"bidx": [4]}), vec![127.], vec![]),
    ] {
        let out = export(rgba(alpha), "uint8", request.clone()).await;
        let first: Vec<f64> = (0..out.bands()).map(|b| out.band(b)[0]).collect();
        assert_eq!(first, bands, "{alpha:?} {request}");
        assert_eq!(out.index.full_res().extra_samples, extra, "{request}");
        if extra == [2] {
            assert_eq!(out.band(out.bands() - 1), alpha, "{request}");
        }
    }
}

#[tokio::test]
async fn alpha_ignores_nodata_and_unscale() {
    // Opaque alpha equals the nodata value, declared or requested.
    for (nodata, request) in [(Some("255"), json!({})), (None, json!({"nodata": 255}))] {
        let mut src = source("uint8", 2, &[10., 255., 20., 127.]).extra_samples(2);
        if let Some(nodata) = nodata {
            src = src.nodata(nodata);
        }
        let out = export(src, "uint8", request).await;
        assert_eq!(out.band(1), [255., 127.]);
    }
    let xml = scaling_xml(&[(0, 0.5, 7.), (1, 0.5, 7.)]);
    let src = source("uint8", 2, &[10., 0., 20., 127.])
        .extra_samples(2)
        .gdal_metadata(xml);
    let out = export(src, "float32", json!({"unscale": true})).await;
    assert_eq!((out.band(0)[1], out.band(1)), (17., vec![0., 127.]));
    // GDAL does not read `Float32` alpha as validity.
    assert_eq!(out.gdal_mask(0), [0, 255]);
    assert_eq!(out.index.scales_f64, [1., 1.]);
}

#[tokio::test]
async fn resampled_alpha_is_interpolated_with_its_transparent_pixels() {
    for kind in [1u16, 2] {
        // Premultiplied white fades with alpha. Straight white does not.
        let pixels = [if kind == 1 { 0. } else { 200. }, 0., 200., 200.];
        let src = source("uint8", 2, &pixels).extra_samples(kind);
        let request = json!({"width": 8, "height": 1, "reproject": "bilinear"});
        let out = export(src, "uint8", request).await;
        let (color, alpha) = (out.band(0), out.band(1));
        assert!(alpha.iter().any(|&a| a > 0. && a < 200.), "{alpha:?}");
        for (c, a) in color.iter().zip(&alpha).filter(|(_, a)| **a > 0.) {
            assert_eq!(*c, if kind == 1 { *a } else { 200. }, "{color:?} {alpha:?}");
        }
    }
}

/// `width x height` single-band samples and mask of every overview level.
fn levels(bytes: &Bytes, dtype: &str) -> Vec<(Vec<f64>, Option<Vec<bool>>)> {
    let index = parse_cog(bytes).unwrap();
    let read = |ifd: &cogzilla_tiff::IfdMeta| {
        let (w, h) = (ifd.width as usize, ifd.height as usize);
        assert!(w <= 16 && h <= 16, "one tile per level");
        let (off, len) = ifd.tile_byte_range(0, 0, 0).unwrap();
        let tile = from_le(dtype, &bytes[off as usize..][..len as usize]);
        let at = |x: usize, y: usize| y * 16 + x;
        let cells = || (0..h).flat_map(|y| (0..w).map(move |x| (x, y)));
        let mask = ifd.mask_ifd.as_ref().map(|mask| {
            let (off, _) = mask.tile_byte_range(0).unwrap();
            let bit = |i: usize| bytes[off as usize + i / 8] >> (7 - i % 8) & 1 == 1;
            cells().map(|(x, y)| bit(at(x, y))).collect()
        });
        (cells().map(|(x, y)| tile[at(x, y)]).collect(), mask)
    };
    index.ifds[1..].iter().map(read).collect()
}

#[tokio::test]
async fn overviews_carry_masks_nodata_and_scaling_once() {
    let write = json!({"compression": "none", "tile_size": 16, "overviews": true});
    let row: Vec<f64> = (0..32).map(|x| if x < 16 { -9999. } else { 7. }).collect();
    for dtype in ["int16", "int32", "float32", "float64"] {
        let xml = scaling_xml(&[(0, 0.5, 7.)]);
        let src = source(dtype, 1, &row).nodata("-9999").gdal_metadata(xml);
        let request = json!({"write": write, "width": 32, "height": 32, "reproject": "nearest"});
        let bytes = export_bytes(src.build(), request).await.unwrap();
        let index = parse_cog(&bytes).unwrap();
        assert_eq!((index.scales_f64[0], index.offsets_f64[0]), (0.5, 7.));
        let levels = levels(&bytes, dtype);
        assert_eq!(levels.len(), 1);
        for (values, mask) in levels {
            for (i, (v, valid)) in values.iter().zip(mask.unwrap()).enumerate() {
                assert_eq!(
                    (*v, valid),
                    if i % 16 < 8 {
                        (-9999., false)
                    } else {
                        (7., true)
                    }
                );
            }
        }
    }
}

#[cfg(feature = "mosaic")]
#[tokio::test]
async fn mosaic_crops_keep_metadata_that_all_scenes_share() {
    let engine = WasmEngine::default();
    let scene = |values: [f64; 2], scale: f64| {
        source("int16", 1, &values)
            .nodata("-9999")
            .gdal_metadata(scaling_xml(&[(0, scale, 7.)]))
            .build()
    };
    engine.register_local_cog(URL.into(), scene([-9999., 7.], 0.5).into());
    engine.register_local_cog("local://same.tif".into(), scene([-9999., 8.], 0.5).into());
    engine.register_local_cog("local://other.tif".into(), scene([-9999., 8.], 2.).into());
    for (extra, scaling) in [("same", (0.5, 7.)), ("other", (1., 0.))] {
        let request: CogExportRequest = serde_json::from_value(json!({
            "extra_urls": [format!("local://{extra}.tif")], "pixel_selection": "first",
            "reproject": "nearest", "write": raw_write(),
        }))
        .unwrap();
        let out = Exported::new(engine.export_cog(URL, &request).await.unwrap(), "int16");
        assert_eq!(out.band(0), [-9999., 7.]);
        assert_eq!(out.gdal_mask(0), [0, 255]);
        assert_eq!((out.index.scales_f64[0], out.index.offsets_f64[0]), scaling);
    }
}

#[tokio::test]
async fn transparency_reads_as_gdal_validity_for_every_band_count() {
    let mut failures = Vec::new();
    for (dtype, full) in [("uint8", 255.), ("uint16", 65_535.), ("int16", 255.)] {
        let pixels: Vec<f64> = [0., full]
            .iter()
            .flat_map(|&a| [10., 20., 30., 40., 50., a])
            .collect();
        for count in 1..=5usize {
            for return_mask in [Value::Null, json!(true)] {
                // Neither a nodata tag nor colors equal to nodata may hide the transparency.
                for nodata in [None, Some("99")] {
                    let mut src = source(dtype, 6, &pixels);
                    for kind in [0, 0, 0, 0, 2] {
                        src = src.extra_samples(kind);
                    }
                    if let Some(nodata) = nodata {
                        src = src.nodata(nodata);
                    }
                    let bidx: Vec<_> = (1..=count).collect();
                    let request = json!({"bidx": bidx, "return_mask": return_mask});
                    let out = export(src, dtype, request).await;
                    let masks: Vec<_> = (0..count as u16).map(|b| out.gdal_mask(b)).collect();
                    let readable = dtype != "int16" && matches!(count, 1 | 3);
                    if masks.iter().any(|m| m != &[0, 255])
                        || out.band(count as u16) != [0., full]
                        || out.band(0) != [10., 10.]
                        || out.internal_mask().is_some() == readable
                    {
                        failures.push(format!(
                            "{dtype} {bidx:?} {return_mask} {nodata:?} {masks:?}"
                        ));
                    }
                }
            }
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

#[tokio::test]
async fn nodata_and_alpha_both_hide_pixels() {
    // Transparent, hidden by nodata, dark in one band, plain.
    let pixels = [
        10., 20., 30., 0., 9., 9., 9., 200., 9., 20., 30., 255., 10., 20., 30., 127.,
    ];
    let src = || {
        let src = source("uint8", 4, &pixels).photometric(2).extra_samples(2);
        src.nodata("9")
    };
    for return_mask in [Value::Null, json!(true)] {
        let out = export(src(), "uint8", json!({"return_mask": return_mask})).await;
        for band in 0..3 {
            assert_eq!(out.gdal_mask(band), [0, 0, 255, 255], "{return_mask}");
        }
        assert_eq!(out.band(0), [10., 9., 9., 10.]);
        assert_eq!(out.band(3), [0., 200., 255., 127.]);
    }
    // Without a mask, alpha has to hide what nodata did.
    let request = json!({"bidx": [1, 2, 3, 4], "return_mask": false});
    let out = export(src(), "uint8", request).await;
    assert!(out.internal_mask().is_none() && out.index.nodata_f64.is_none());
    assert_eq!(out.gdal_mask(0), [0, 0, 255, 127]);
    // Two bands: GDAL ignores alpha there, and the third pixel is missing in band 1 only.
    let out = export(src(), "uint8", json!({"bidx": [1, 2]})).await;
    assert_eq!(out.gdal_mask(0), [0, 0, 0, 255]);
    assert_eq!(out.gdal_mask(1), [0, 0, 255, 255]);
    assert_eq!(out.band(2), [0., 200., 255., 127.]);
}

#[tokio::test]
async fn infinite_and_nan_samples_stay_valid_beside_finite_nodata() {
    const INF: f64 = f64::INFINITY;
    let bits = |v: &[f64]| v.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    for dtype in ["float32", "float64"] {
        for return_mask in [Value::Null, json!(true), json!(false)] {
            for resampling in ["nearest", "bilinear", "cubic"] {
                let request = json!({"return_mask": return_mask, "reproject": resampling});
                let values = [INF, -INF, -9999., 1., f64::NAN, 2.];
                let src = source(dtype, 1, &values).nodata("-9999");
                let out = export(src, dtype, request.clone()).await;
                let context = format!("{dtype} {return_mask} {resampling}");
                assert_eq!(bits(&out.band(0)), bits(&values), "{context}");
                assert_eq!(out.gdal_mask(0), [255, 255, 0, 255, 255, 255], "{context}");
                assert_eq!(out.index.nodata_f64, Some(-9999.));
                // Infinity is valid without nodata too, also next to a missing sample.
                let src = source(dtype, 2, &[INF, 5., f64::NAN, f64::NAN]).extra_samples(0);
                let out = export(src, dtype, request).await;
                assert_eq!(out.band(0)[0], INF);
                assert_eq!(out.gdal_mask(0), [255, 0], "{context}");
            }
        }
        // `Inf - Inf` of an interpolation is undefined, but not missing.
        let src = source(dtype, 1, &[INF, -INF, -9999.]).nodata("-9999");
        let request = json!({"width": 12, "height": 1, "reproject": "bilinear"});
        let out = export(src, dtype, request).await;
        assert!(out.band(0).iter().any(|v| v.is_nan()), "{dtype}");
        assert_eq!(out.gdal_mask(0)[..8], [255; 8], "{dtype}");
        // Outside the source is missing, unlike a stored NaN.
        let src = source(dtype, 1, &[f64::NAN, 1.]).nodata("-9999");
        let out = export(src, dtype, json!({"bounds": [-1, 0, 2, 1]})).await;
        assert_eq!(bits(&out.band(0)), bits(&[-9999., f64::NAN, 1.]), "{dtype}");
        assert_eq!(out.gdal_mask(0), [0, 255, 255], "{dtype}");
    }
}

#[tokio::test]
async fn crops_on_the_source_grid_do_not_interpolate() {
    // No binary fraction, so pixel centers of the crop are off by rounding.
    let values: Vec<f64> = (0..64)
        .map(|x| {
            if x % 5 == 0 {
                f64::INFINITY
            } else {
                f64::from(x) / 7.
            }
        })
        .collect();
    for resampling in ["bilinear", "cubic", "lanczos", "average"] {
        let src = source("float64", 1, &values).geo_4326_bbox([10., 20., 10.64, 20.01]);
        let request = json!({"bounds": [10.03, 20., 10.6, 20.01], "reproject": resampling});
        let out = export(src, "float64", request).await;
        assert_eq!(out.band(0), values[3..60], "{resampling}");
    }
}

#[tokio::test]
async fn nodata_outside_the_dtype_does_not_leave_missing_pixels_unmarked() {
    let mut failures = Vec::new();
    for (dtype, nodata) in [
        ("uint8", "-9999"),
        ("uint16", "-1"),
        ("int16", "1e6"),
        ("uint32", "-9999"),
        ("int32", "1.5"),
    ] {
        for bands in [1u16, 2] {
            for return_mask in [Value::Null, json!(true), json!(false)] {
                let low = if dtype == "int16" || dtype == "int32" {
                    -5.
                } else {
                    0.
                };
                let values: Vec<f64> = [low, 7.]
                    .iter()
                    .flat_map(|&v| vec![v; usize::from(bands)])
                    .collect();
                let mut src = source(dtype, bands, &values).nodata(nodata);
                if bands == 2 {
                    src = src.extra_samples(0);
                }
                let request = json!({"bounds": [-1, 0, 2, 1], "return_mask": return_mask});
                let out = export(src, dtype, request).await;
                for band in 0..bands {
                    if out.gdal_mask(band) != [0, 255, 255] || out.band(band)[1..] != [low, 7.] {
                        let (mask, band) = (out.gdal_mask(band), out.band(band));
                        failures.push(format!("{dtype} {return_mask}: {mask:?} {band:?}"));
                    }
                }
            }
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

/// A `Float32` crop for `target`, one row of `bands`, with `NaN` for missing samples.
fn native_crop(bands: &[&[f32]], nodata: f64) -> NativeCrop {
    let width = bands[0].len();
    let bounds = [0., 0., width as f64, 1.];
    let geobox = GeoBox::from_bbox(bounds, CrsModel::WGS84, width as u32, 1).unwrap();
    let mut slab = AlignedF32Slab::filled(width * bands.len(), 0.);
    for (dst, src) in slab.as_mut_slice().chunks_exact_mut(width).zip(bands) {
        dst.copy_from_slice(src);
    }
    let valid = |x: usize| bands.iter().any(|b| !b[x].is_nan());
    let mask = (0..width).map(|x| u8::from(valid(x)) * 255).collect();
    let meta = BandMeta {
        nodata: Some(nodata),
        ..BandMeta::default()
    };
    let storage = RasterStorage::ContiguousChw {
        bands: bands.len(),
        data: RasterPlanes::F32(slab),
    };
    let mask = RasterMask::AlphaU8(mask);
    let buf = RasterBuffer::try_new(geobox, storage, mask, vec![meta; bands.len()]).unwrap();
    NativeCrop::from_buffer(buf)
}

#[test]
fn samples_equal_to_nodata_stay_apart_from_missing_ones() {
    const N: f32 = f32::NAN;
    // Resampling made a valid 7 beside nodata 7. The bands miss different pixels.
    let options = || serde_json::from_value::<CogWriteOptions>(raw_write()).unwrap();
    for (dtype, target) in [
        ("uint8", SampleType::Uint8),
        ("int16", SampleType::Int16),
        ("int32", SampleType::Int32),
        ("float32", SampleType::Float32),
    ] {
        for (bands, return_mask) in [
            (vec![&[N, 7., 0.][..], &[7., N, 3.]], None),
            (vec![&[N, 7., 0.][..], &[7., N, 3.]], Some(true)),
            (vec![&[N, 7., 0.][..], &[7., N, 3.]], Some(false)),
            (vec![&[N, 7., 0.][..]], None),
            (vec![&[N, 7., 0.][..]], Some(true)),
            (vec![&[N, 7., 0.][..]], Some(false)),
        ] {
            let options = options().to_geotiff_options().unwrap();
            let crop = native_crop(&bands, 7.);
            let out = crop
                .encode_geotiff(Some(target), return_mask, options)
                .unwrap();
            let out = Exported::new(out.bytes, dtype);
            for (b, values) in bands.iter().enumerate() {
                let want: Vec<u8> = values.iter().map(|v| u8::from(!v.is_nan()) * 255).collect();
                let context = format!("{dtype} {return_mask:?} band {b}");
                assert_eq!(out.gdal_mask(b as u16), want, "{context}");
                for (got, v) in out.band(b as u16).iter().zip(*values) {
                    assert!(v.is_nan() || *got == f64::from(*v), "{context}: {got} {v}");
                }
            }
        }
    }
    // Every value of the type is valid data. It must not change to make room for a nodata.
    let mut full: Vec<f32> = (0..=256).map(|v| v as f32).collect();
    full[256] = N;
    let encode = |bands: &[&[f32]], return_mask| {
        let options = options().to_geotiff_options().unwrap();
        native_crop(bands, 7.).encode_geotiff(Some(SampleType::Uint8), return_mask, options)
    };
    for return_mask in [None, Some(true), Some(false)] {
        let error = encode(&[&full, &[5.; 257]], return_mask).unwrap_err();
        assert!(
            matches!(&error, cogzilla_tiler::TilerError::BadRequest(m) if m.contains("no nodata value")),
            "{error}"
        );
    }
    assert!(encode(&[&full], Some(false)).is_err());
    // A mask holds the gaps of a single band without touching its samples.
    let out = Exported::new(encode(&[&full], None).unwrap().bytes, "uint8");
    assert_eq!(out.index.nodata_f64, None);
    let samples: Vec<f64> = (0..256).map(f64::from).collect();
    assert_eq!(out.band(0)[..256], samples);
    assert_eq!(out.gdal_mask(0)[..256], [255; 256]);
    assert_eq!(out.gdal_mask(0)[256], 0);
}

#[tokio::test]
async fn resized_and_reprojected_wide_crops_stay_exact() {
    for (dtype, base, step) in [
        ("int32", 1_000_000_001., 2.),
        ("uint32", 4_294_967_001., 2.),
        ("float64", 1., 2f64.powi(-40)),
    ] {
        let values: Vec<f64> = (0..8).map(|x| base + step * f64::from(x)).collect();
        let row = |request: Value| {
            let src = source(dtype, 1, &values);
            async move { export(src, dtype, request).await }
        };
        // Doubling repeats samples; halving with an average falls midway between two of them.
        let request = json!({"width": 16, "height": 1, "reproject": "nearest"});
        let twice: Vec<f64> = values.iter().flat_map(|&v| [v, v]).collect();
        assert_eq!(row(request).await.band(0), twice, "{dtype}");
        let request = json!({"width": 4, "height": 1, "reproject": "average"});
        let halved: Vec<f64> = values.chunks(2).map(|v| (v[0] + v[1]) / 2.).collect();
        assert_eq!(row(request).await.band(0), halved, "{dtype}");
        for resampling in ["nearest", "bilinear"] {
            // Longitude is linear in Web Mercator, so columns keep their samples.
            let request =
                json!({"crs": "EPSG:3857", "width": 8, "height": 1, "reproject": resampling});
            let out = row(request).await;
            assert_eq!(out.index.epsg(), Some(3857));
            for (got, want) in out.band(0).iter().zip(&values) {
                // Bilinear weights carry the rounding of the projection.
                let slack = if resampling == "nearest" {
                    0.
                } else {
                    step / 100.
                };
                assert!(
                    (got - want).abs() <= slack,
                    "{dtype} {resampling}: {got} {want}"
                );
            }
        }
    }
}

/// One-row planar source with an internal mask and an optional nodata tag.
fn masked_source(dtype: &str, bands: &[&[f64]], mask: &[u8], nodata: Option<&str>) -> Vec<u8> {
    use cogzilla_tiff::geotiff::{
        GeoTiffLayout, GeoTiffPhotometric, GeoTiffSample, GeoTiffSpec,
        try_write_geotiff_affine_with_metadata,
    };
    let spec = GeoTiffSpec {
        width: mask.len() as u32,
        height: 1,
        bands: bands.len() as u16,
        sample: if dtype == "float32" {
            GeoTiffSample::F32
        } else {
            GeoTiffSample::F64
        },
        sample_format_tag: true,
        layout: GeoTiffLayout::Planar,
        photometric: GeoTiffPhotometric::MinIsBlack,
        extra_samples: &vec![0; bands.len() - 1],
        nodata,
        bbox: [0., 0., mask.len() as f64, 1.],
        epsg: 4326,
    };
    let write: CogWriteOptions = serde_json::from_value(raw_write()).unwrap();
    let options = write.to_geotiff_options().unwrap();
    let affine = [1., 0., 0., 0., -1., 1.];
    let samples = le(dtype, &bands.concat());
    let mask = Some(mask.to_vec());
    try_write_geotiff_affine_with_metadata(&spec, affine, options, mask, None, |out| {
        out.extend_from_slice(&samples);
    })
    .unwrap()
    .to_vec()
}

#[tokio::test]
async fn nan_samples_that_the_source_mask_shows_stay_valid() {
    const N: f64 = f64::NAN;
    for dtype in ["float32", "float64"] {
        for nodata in [Some("-9999"), Some("nan"), None] {
            for return_mask in [Value::Null, json!(true), json!(false)] {
                let context = format!("{dtype} {nodata:?} {return_mask}");
                let export = |src: Vec<u8>, bounds: Value| {
                    let request = json!({
                        "return_mask": return_mask, "bounds": bounds, "write": raw_write(),
                    });
                    async move { Exported::new(export_bytes(src, request).await.unwrap(), dtype) }
                };
                let src = masked_source(dtype, &[&[N, 42.]], &[255, 0], nodata);
                let out = export(src, Value::Null).await;
                assert!(out.band(0)[0].is_nan(), "{context}");
                assert_eq!(out.gdal_mask(0), [255, 0], "{context}");
                let masked = return_mask != json!(false);
                assert_eq!(out.internal_mask().is_some(), masked, "{context}");
                // Hidden NaN, two bands, and a pixel outside the source.
                let bands: [&[f64]; 2] = [&[N, N, 1.], &[2., N, N]];
                let src = masked_source(dtype, &bands, &[255, 0, 255], nodata);
                let out = export(src, json!([-1, 0, 3, 1])).await;
                for band in 0..2 {
                    assert_eq!(out.gdal_mask(band), [0, 255, 0, 255], "{context}");
                }
                assert!(out.band(0)[1].is_nan() && out.band(1)[3].is_nan());
                assert_eq!((out.band(0)[3], out.band(1)[1]), (1., 2.), "{context}");
            }
        }
    }
}
