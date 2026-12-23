//! In-memory datetime-aware catalog shared by the bitemporal raster and point tests.

use std::future::Future;
use std::pin::Pin;
use std::sync::Mutex;

use cogzilla_catalog::catalog::DatetimeRange;
use cogzilla_catalog::coverage::SampleGrid;
use cogzilla_catalog::{CatalogError, SceneCatalog};
use cogzilla_kernel::pixel_selection::Selection;

use super::bitemporal::TemporalWindow;

#[derive(Clone)]
pub(crate) struct TimedScene {
    uri: String,
    bbox_3857: [f64; 4],
    ts_ns: i128,
}

impl TimedScene {
    fn overlaps(&self, [min_x, min_y, max_x, max_y]: [f64; 4]) -> bool {
        let b = self.bbox_3857;
        b[0] <= max_x && b[2] >= min_x && b[1] <= max_y && b[3] >= min_y
    }
}

pub(crate) fn timed_scene(uri: impl Into<String>, bbox_3857: [f64; 4], iso: &str) -> TimedScene {
    TimedScene {
        uri: uri.into(),
        bbox_3857,
        ts_ns: ts_ns(iso),
    }
}

pub(crate) struct TemporalTestCatalog {
    scenes: Vec<TimedScene>,
    recorded_grids: Mutex<Vec<Option<SampleGrid>>>,
}

impl TemporalTestCatalog {
    pub(crate) fn new(scenes: Vec<TimedScene>) -> Self {
        Self {
            scenes,
            recorded_grids: Mutex::new(Vec::new()),
        }
    }

    pub(crate) fn recorded_grids(&self) -> Vec<Option<SampleGrid>> {
        self.recorded_grids.lock().unwrap().clone()
    }
}

impl SceneCatalog for TemporalTestCatalog {
    fn len(&self) -> usize {
        self.scenes.len()
    }

    fn query_bbox_3857(&self, min_x: f64, min_y: f64, max_x: f64, max_y: f64) -> Vec<String> {
        self.scenes
            .iter()
            .filter(|s| s.overlaps([min_x, min_y, max_x, max_y]))
            .map(|s| s.uri.clone())
            .collect()
    }

    fn query_bbox_3857_in_datetime_async<'a>(
        &'a self,
        min_x: f64,
        min_y: f64,
        max_x: f64,
        max_y: f64,
        range: &'a DatetimeRange,
        grid: Option<SampleGrid>,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<String>, CatalogError>> + Send + 'a>> {
        self.recorded_grids.lock().unwrap().push(grid);
        let matched: Vec<String> = self
            .scenes
            .iter()
            .filter(|s| {
                s.overlaps([min_x, min_y, max_x, max_y]) && range.intersects((s.ts_ns, s.ts_ns))
            })
            .map(|s| s.uri.clone())
            .collect();
        Box::pin(async move { Ok(matched) })
    }
}

pub(crate) fn make_window(raw_dt: &str, selection: Selection) -> TemporalWindow {
    TemporalWindow {
        datetime: raw_dt.to_string(),
        range: DatetimeRange::parse(raw_dt).expect("valid datetime range"),
        selection,
    }
}

fn ts_ns(iso: &str) -> i128 {
    DatetimeRange::parse(iso)
        .expect("valid iso timestamp")
        .start_ns
        .expect("start_ns")
}

pub(crate) fn make_const_wgs84_cog(
    width: u32,
    height: u32,
    bbox: [f64; 4],
    band_vals: &[f32],
    nodata: Option<f32>,
) -> Vec<u8> {
    cogzilla_tiff::fixture::GeoTiffBuilder::new(width, height)
        .bounds(bbox)
        .nodata(nodata.map(f64::from))
        .build_f32_const(band_vals)
}
