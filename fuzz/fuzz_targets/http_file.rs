#![no_main]
//! Whole-file path: the input is written to disk as a `.tif` and requested through the real
//! router (`/cog/info`, a preview, a tile, statistics and one more route chosen by the input).
use libfuzzer_sys::fuzz_target;
use std::sync::atomic::{AtomicU64, Ordering};

static N: AtomicU64 = AtomicU64::new(0);
const EXTRA: [&str; 20] = [
    "/cog/preview.jpg?", "/cog/preview.webp?", "/cog/preview.tif?", "/cog/preview.npy?",
    "/cog/point/0,0?", "/cog/preview.png?return_mask=false&resampling=bilinear&",
    "/cog/preview.png?resampling=cubic&bidx=1&", "/cog/bbox/-180,-85,180,85/64x64.png?",
    "/cog/statistics?histogram_bins=8&p=2&p=98&max_size=64&", "/cog/preview.png?algorithm=hillshade&",
    "/cog/preview.png?expression=b1*2&", "/cog/preview.png?rescale=0,255&colormap_name=viridis&",
    "/cog/WebMercatorQuad/tilejson.json?", "/cog/bounds?", "/cog/preview.png?unscale=true&",
    "/cog/preview.png?nodata=0&resampling=average&", "/cog/validate?", "/cog/info.geojson?",
    "/cog/preview/32x32.png?resampling=lanczos&", "/cog/tiles/WebMercatorQuad/1/0/0@2x.png?",
];

fuzz_target!(|data: &[u8]| {
    if data.len() < 9 { return; }
    let dir = std::env::temp_dir().join(format!("cogzilla-fuzz-{}", std::process::id()));
    let n = N.fetch_add(1, Ordering::Relaxed);
    if n == 0 { let _ = std::fs::create_dir_all(&dir); }
    let path = dir.join(format!("{n}.tif"));
    let path = path.display();
    if std::fs::write(path.to_string(), data).is_err() { return; }
    let sel = data[data.len() - 1] as usize;
    if cogzilla_fuzz::get(&format!("/cog/info?url={path}")) == 200 {
        cogzilla_fuzz::get(&format!("/cog/preview.png?url={path}"));
        cogzilla_fuzz::get(&format!("/cog/tiles/WebMercatorQuad/0/0/0.png?url={path}"));
        cogzilla_fuzz::get(&format!("/cog/statistics?url={path}"));
        cogzilla_fuzz::get(&format!("{}url={path}", EXTRA[sel % EXTRA.len()]));
    }
    let _ = std::fs::remove_file(path.to_string());
    if n % 256 == 255 { cogzilla_fuzz::http().engine.clear_caches(); }
});
