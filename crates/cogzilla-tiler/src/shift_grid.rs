//! PROJ GeoTIFF (GTG) horizontal datum shift grids (#789): loading local grid files and
//! attaching them to dataset CRS models by source EPSG code.
//!
//! Only single-grid horizontal offset files are supported; network fetching from
//! `cdn.proj.org` and vertical grids are out of scope.

use crate::TilerError;
use cogzilla_proj::{CrsModel, GeoKeys, ShiftGrid};
use cogzilla_tiff::{ByteOrder, CogIndex, Georef, IfdMeta, PlanarConfig, SampleType};
use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

fn bad(msg: impl std::fmt::Display) -> TilerError {
    TilerError::BadRequest(format!("GTG shift grid: {msg}"))
}

/// Parse a single-grid horizontal PROJ GeoTIFF (GTG) into a [`ShiftGrid`].
///
/// Bands are identified by their `GDAL_METADATA` `DESCRIPTION` (`latitude_offset` /
/// `longitude_offset`), never by position. Offsets in arc-seconds (the default), degrees, or
/// radians are normalised to east/north-positive degrees.
pub fn load_gtg_horizontal_grid(bytes: &[u8]) -> Result<ShiftGrid, TilerError> {
    let index = cogzilla_tiff::parse_cog(bytes).map_err(bad)?;
    let main_ifd = read_main_ifd(bytes, &index).ok_or_else(|| bad("unreadable IFD"))?;
    if index.ifds.len() != 1 || main_ifd.has_subgrids {
        return Err(bad("files with several subgrids are not supported"));
    }
    check_target_crs(main_ifd.gdal_metadata.as_deref())?;
    let ifd = &index.ifds[0];
    let t = ifd.pixel_to_crs;
    if index.georef != Georef::Affine || t.b != 0.0 || t.d != 0.0 || t.a <= 0.0 || t.e >= 0.0 {
        return Err(bad("needs a north-up ModelPixelScale/ModelTiepoint georeference"));
    }
    if index.geo_keys.model_type == Some(1) {
        return Err(bad("grid must be in a geographic CRS"));
    }
    if !matches!(ifd.sample_type, SampleType::Float32 | SampleType::Float64) {
        return Err(bad("offset bands must be Float32 or Float64"));
    }
    let band = |name: &str| {
        index.band_descriptions.iter().position(|d| d.trim().eq_ignore_ascii_case(name))
    };
    let (Some(lat_b), Some(lon_b)) = (band("latitude_offset"), band("longitude_offset")) else {
        return Err(bad(
            "no latitude_offset/longitude_offset bands (only horizontal offset grids are supported)",
        ));
    };
    let meta = |b: usize, key: &str| {
        index.band_metadata.get(b)?.iter().find(|(k, _)| k.eq_ignore_ascii_case(key)).map(|(_, v)| v.trim())
    };
    let to_deg = |b: usize| -> Result<f64, TilerError> {
        let unit = meta(b, "UNITTYPE").or_else(|| meta(b, "UNIT"));
        match unit.map(str::to_ascii_lowercase).as_deref() {
            None | Some("arc-second" | "arc-seconds" | "arcsec") => Ok(1.0 / 3600.0),
            Some("degree" | "degrees") => Ok(1.0),
            Some("radian" | "radians") => Ok(1f64.to_degrees()),
            Some(other) => Err(bad(format!("unsupported offset unit '{other}'"))),
        }
    };
    let west_sign = if meta(lon_b, "positive_value").is_some_and(|v| v.eq_ignore_ascii_case("west")) {
        -1.0
    } else {
        1.0
    };
    let (lat_k, lon_k) = (to_deg(lat_b)?, west_sign * to_deg(lon_b)?);

    let mut planes = decode_planes(bytes, ifd)?;
    // A finite GDAL_NODATA sentinel marks holes; mask it before scaling so it never becomes a
    // shift. Float32 samples compare at f32 precision, as GDAL does.
    let nodata = index.nodata_f64.or(index.nodata.map(f64::from)).filter(|v| v.is_finite());
    let f32_samples = ifd.sample_type == SampleType::Float32;
    let is_nodata = |v: f64| {
        nodata.is_some_and(|nd| v == nd || (f32_samples && (v as f32) == (nd as f32)))
    };
    let scaled = |b: usize, k: f64, plane: Vec<f64>| -> Vec<f64> {
        let s = index.scales_f64.get(b).copied().unwrap_or(1.0);
        let o = index.offsets_f64.get(b).copied().unwrap_or(0.0);
        plane.into_iter().map(|v| if is_nodata(v) { f64::NAN } else { (v * s + o) * k }).collect()
    };
    let dlat = scaled(lat_b, lat_k, std::mem::take(&mut planes[lat_b]));
    let dlon = scaled(lon_b, lon_k, std::mem::take(&mut planes[lon_b]));

    // The parsed affine always addresses pixel corners; PixelIsPoint tiepoints are centres.
    let pixel_is_point = index.geo_keys.raster_type == Some(2);
    let half = if pixel_is_point { 0.5 } else { 0.0 };
    ShiftGrid::new(
        t.c + half * t.a,
        t.f + half * t.e,
        t.a,
        -t.e,
        ifd.width as usize,
        ifd.height as usize,
        pixel_is_point,
        dlon,
        dlat,
    )
    .ok_or_else(|| bad("grid must be at least 2×2 with finite geometry"))
}

/// Target CRS EPSG codes accepted as WGS84 for this WGS84-target shift model.
const WGS84_TARGETS: [u32; 5] = [4326, 4979, 4269, 4258, 7844];

/// Reject grids whose dataset-level `target_crs_epsg_code` / `target_crs_wkt` is not WGS84 (or
/// a WGS84-equivalent realisation); an absent target is accepted.
fn check_target_crs(xml: Option<&str>) -> Result<(), TilerError> {
    let Some(xml) = xml else { return Ok(()) };
    if let Some(code) = dataset_item(xml, "target_crs_epsg_code") {
        return match code.trim().parse::<u32>() {
            Ok(c) if WGS84_TARGETS.contains(&c) => Ok(()),
            _ => Err(bad(format!("unsupported target_crs_epsg_code '{}' (only WGS84 targets)", code.trim()))),
        };
    }
    if let Some(wkt) = dataset_item(xml, "target_crs_wkt") {
        let upper = wkt.to_ascii_uppercase();
        let wgs84 = ["WGS 84", "WGS84", "WORLD GEODETIC SYSTEM 1984"].iter().any(|n| upper.contains(n))
            || ["\"EPSG\",4326]", "\"EPSG\",4979]", "ID[\"EPSG\",4326", "ID[\"EPSG\",4979"]
                .iter()
                .any(|n| upper.replace(' ', "").contains(n));
        if !wgs84 {
            return Err(bad("unsupported target_crs_wkt (only WGS84 targets)"));
        }
    }
    Ok(())
}

/// Value of the default-domain, dataset-level (no `sample`) `GDAL_METADATA` item `name`.
fn dataset_item(xml: &str, name: &str) -> Option<String> {
    let mut rest = xml;
    while let Some(start) = rest.find("<Item") {
        rest = &rest[start + 5..];
        let open_end = rest.find('>')?;
        let attrs = &rest[..open_end];
        let body = &rest[open_end + 1..];
        let attr = |key: &str| -> Option<&str> {
            let at = attrs.find(&format!("{key}=\""))? + key.len() + 2;
            attrs[at..].split('"').next()
        };
        if attr("name").is_some_and(|n| n.eq_ignore_ascii_case(name))
            && attr("sample").is_none()
            && attr("domain").is_none_or(str::is_empty)
            && !attrs.ends_with('/')
        {
            let text = &body[..body.find("</Item>")?];
            return Some(
                text.replace("&lt;", "<").replace("&gt;", ">").replace("&quot;", "\"").replace("&apos;", "'").replace("&amp;", "&"),
            );
        }
        rest = body;
    }
    None
}

/// Facts about the main IFD that `parse_cog` does not keep.
struct MainIfd {
    /// It chains to another IFD or carries `SubIFDs` (tag 330), the layouts PROJ uses for
    /// multi-grid files.
    has_subgrids: bool,
    /// Raw `GDAL_METADATA` (tag 42112) XML.
    gdal_metadata: Option<String>,
}

/// Walk the main IFD's entries; `None` when it cannot be read.
fn read_main_ifd(bytes: &[u8], index: &CogIndex) -> Option<MainIfd> {
    let rd = |at: usize, n: usize| -> Option<u64> {
        let b = bytes.get(at..at.checked_add(n)?)?;
        let fold = |acc: u64, &x: &u8| (acc << 8) | u64::from(x);
        Some(match index.byte_order {
            ByteOrder::Big => b.iter().fold(0, fold),
            ByteOrder::Little => b.iter().rev().fold(0, fold),
        })
    };
    let (count_len, entry_len, ptr_len) = if index.is_bigtiff { (8, 20, 8) } else { (2, 12, 4) };
    let ifd = usize::try_from(index.main_ifd_offset).ok()?;
    let n = usize::try_from(rd(ifd, count_len)?).ok()?;
    let entries = ifd + count_len;
    let mut out = MainIfd { has_subgrids: false, gdal_metadata: None };
    for i in 0..n {
        let e = entries.checked_add(i.checked_mul(entry_len)?)?;
        match rd(e, 2)? {
            330 => out.has_subgrids = true,
            42112 => {
                let count = usize::try_from(rd(e + 4, ptr_len)?).ok()?;
                let value_at = e + 4 + ptr_len;
                let at = if count <= ptr_len { value_at } else { usize::try_from(rd(value_at, ptr_len)?).ok()? };
                let raw = bytes.get(at..at.checked_add(count)?)?;
                let raw = raw.split(|&b| b == 0).next().unwrap_or(raw);
                out.gdal_metadata = Some(String::from_utf8_lossy(raw).into_owned());
            }
            _ => {}
        }
    }
    out.has_subgrids |= rd(entries.checked_add(n.checked_mul(entry_len)?)?, ptr_len)? != 0;
    Some(out)
}

/// Decode every band of `ifd` into full-raster row-major `f64` planes.
fn decode_planes(bytes: &[u8], ifd: &IfdMeta) -> Result<Vec<Vec<f64>>, TilerError> {
    let (w, h) = (ifd.width as usize, ifd.height as usize);
    let n_bands = usize::from(ifd.samples_per_pixel);
    let (tw, th) = (ifd.tile_width as usize, ifd.tile_height as usize);
    let across = (ifd.tiles_across as usize).max(1);
    let per_plane = across * ifd.tiles_down as usize;
    let planar = ifd.planar_config == PlanarConfig::Planar;
    let mut planes = vec![vec![f64::NAN; w * h]; n_bands];
    for (k, (&off, &len)) in ifd.tile_offsets.iter().zip(ifd.tile_byte_counts.iter()).enumerate() {
        let (band0, t) = if planar { (k / per_plane, k % per_plane) } else { (0, k % per_plane) };
        let (x0, y0) = ((t % across) * tw, (t / across) * th);
        if y0 >= h || x0 >= w {
            continue;
        }
        let rows = if ifd.is_stripped { (h - y0).min(th) } else { th };
        let start = usize::try_from(off).map_err(bad)?;
        let chunk = bytes
            .get(start..start.saturating_add(len as usize))
            .ok_or_else(|| bad("truncated file"))?;
        let tile = cogzilla_codec::decode_tile_rows_exact(chunk, &ifd.layout, None, rows as u32)
            .map_err(bad)?;
        for (bi, band) in tile.bands.iter().enumerate() {
            let Some(plane) = planes.get_mut(band0 + bi) else { break };
            let bw = band.width as usize;
            let get: Box<dyn Fn(usize) -> f64> = match (band.data.as_f32_slice(), band.data.as_f64_slice()) {
                (Some(s), _) => Box::new(move |i| f64::from(s[i])),
                (_, Some(s)) => Box::new(move |i| s[i]),
                _ => return Err(bad("unexpected decoded sample type")),
            };
            for r in 0..rows.min(h - y0).min(band.height as usize) {
                for c in 0..bw.min(w - x0) {
                    plane[(y0 + r) * w + x0 + c] = get(r * bw + c);
                }
            }
        }
    }
    Ok(planes)
}

/// Horizontal shift grids keyed by the source CRS EPSG code they bridge to WGS84.
#[derive(Debug, Clone, Default)]
pub struct ShiftGridRegistry {
    grids: HashMap<u16, Arc<ShiftGrid>>,
}

impl ShiftGridRegistry {
    pub fn insert(&mut self, epsg: u16, grid: Arc<ShiftGrid>) {
        self.grids.insert(epsg, grid);
    }

    pub fn get(&self, epsg: u16) -> Option<&Arc<ShiftGrid>> {
        self.grids.get(&epsg)
    }

    pub fn is_empty(&self) -> bool {
        self.grids.is_empty()
    }

    /// Load each `(epsg, file)` entry, resolving relative files against `proj_data`. Entries
    /// that fail to read or parse are skipped and reported as messages.
    pub fn load(proj_data: Option<&Path>, entries: &[(u16, String)]) -> (Self, Vec<String>) {
        let mut reg = Self::default();
        let mut errors = Vec::new();
        for (epsg, file) in entries {
            let path = match proj_data {
                Some(dir) if Path::new(file).is_relative() => dir.join(file),
                _ => Path::new(file).to_path_buf(),
            };
            let loaded = std::fs::read(&path)
                .map_err(|e| e.to_string())
                .and_then(|b| load_gtg_horizontal_grid(&b).map_err(|e| e.to_string()));
            match loaded {
                Ok(grid) => reg.insert(*epsg, Arc::new(grid)),
                Err(e) => errors.push(format!("EPSG:{epsg} grid '{}': {e}", path.display())),
            }
        }
        (reg, errors)
    }

    /// Attach the grid registered for the dataset's geographic, projected, or model EPSG code.
    pub fn attach(&self, model: CrsModel, gk: &GeoKeys) -> CrsModel {
        if self.grids.is_empty() {
            return model;
        }
        let grid = [gk.geographic_type, gk.projected_cs_type, model.epsg()]
            .into_iter()
            .flatten()
            .find_map(|code| self.get(code));
        match grid {
            Some(g) => model.with_shift_grid(Arc::clone(g)),
            None => model,
        }
    }
}

#[cfg(test)]
mod tests;
