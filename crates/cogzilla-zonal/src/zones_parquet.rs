#![forbid(unsafe_code)]
//! Pure-Rust, zero-`unsafe`, ranged GeoParquet (`.parquet` / `.geoparquet`) zone reader (#784).
//!
//! Opens GeoParquet v1.0 & v1.1 files via 1-RTT speculative suffix reads, prunes at file and
//! RowGroup granularity via `"geo"` `bbox` and `covering.bbox` / `bbox.{xmin,ymin,xmax,ymax}`
//! statistics, performs two-phase RowGroup column reads (`bbox` first, then `geometry` +
//! projected attribute columns), decodes full ISO/EWKB into [`ZoneGeometry`], and streams in
//! bounded 64-feature batches while enforcing `COGZILLA_MAX_ZONES_BYTES` and
//! `COGZILLA_MAX_STATISTICS_FEATURES`.

use std::collections::{BTreeMap, HashMap, VecDeque};

use bytes::Bytes;
use cogzilla_parquet::{
    BboxCols, DecodedColumn, FileMetaData, GeoCrs, GeoCrsState, GeoParquetMeta, LeafColumn,
    LogicalType, PARQUET_MAGIC, PhysicalType, SPECULATIVE_FOOTER_BYTES, SpatialBoundEvidence,
    aggregate_spatial_bounds, decode_row_group_leaves, extract_rg_bbox_evidence_with_meta,
    find_bbox_cols, footer_tail_range, parse_footer_with_fetch, parse_geo_metadata,
    plan_row_group_leaves,
};

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
use cogzilla_io::CogSource;
use cogzilla_io::{ByteStore, IoError, RemoteValidator, TileByteReq};
use crate::zone_types::{DefaultZoneStore, ZoneFeature, ZoneGeometry, ZoneReadMetrics, ZoneValue};

const LEAF_BATCH_TARGET_FEATURES: usize = 64;
const MAX_WKB_DEPTH: u8 = 8;

use cogzilla_raster::bboxes_intersect;

// ============================================================================
// Pure-Rust, bounds-checked ISO WKB / EWKB -> ZoneGeometry decoder
// ============================================================================

struct WkbReader<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl<'a> WkbReader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, at: 0 }
    }

    #[inline]
    fn remaining(&self) -> usize {
        self.bytes.len().saturating_sub(self.at)
    }

    #[inline]
    fn take(&mut self, n: usize) -> Result<&'a [u8], IoError> {
        let end = self
            .at
            .checked_add(n)
            .ok_or_else(|| IoError::InvalidZone("WKB offset overflow".into()))?;
        let slice = self
            .bytes
            .get(self.at..end)
            .ok_or_else(|| IoError::InvalidZone("truncated WKB geometry payload".into()))?;
        self.at = end;
        Ok(slice)
    }

    #[inline]
    fn take_array<const N: usize>(&mut self) -> Result<[u8; N], IoError> {
        self.take(N)?
            .try_into()
            .map_err(|_| IoError::InvalidZone("truncated WKB geometry payload".into()))
    }

    #[inline]
    fn u32(&mut self, little: bool) -> Result<u32, IoError> {
        let b = self.take_array::<4>()?;
        Ok(if little {
            u32::from_le_bytes(b)
        } else {
            u32::from_be_bytes(b)
        })
    }

    #[inline]
    fn f64(&mut self, little: bool) -> Result<f64, IoError> {
        let b = self.take_array::<8>()?;
        Ok(if little {
            f64::from_le_bytes(b)
        } else {
            f64::from_be_bytes(b)
        })
    }

    fn read_point_xy(&mut self, little: bool, dims: usize) -> Result<[f64; 2], IoError> {
        let x = self.f64(little)?;
        let y = self.f64(little)?;
        if dims > 2 {
            self.take((dims - 2) * 8)?;
        }
        Ok([x, y])
    }

    fn decode_geometry(
        &mut self,
        depth: u8,
        top_srid: &mut Option<u32>,
    ) -> Result<ZoneGeometry, IoError> {
        if depth > MAX_WKB_DEPTH {
            return Err(IoError::InvalidZone(
                "WKB geometry nesting depth exceeds limit".into(),
            ));
        }
        let order = self.take(1)?[0];
        let little = match order {
            0 => false,
            1 => true,
            _ => {
                return Err(IoError::InvalidZone(format!(
                    "invalid WKB byte order tag {order}"
                )));
            }
        };
        let code = self.u32(little)?;
        let has_z = (code & 0x8000_0000) != 0;
        let has_m = (code & 0x4000_0000) != 0;
        let has_srid = (code & 0x2000_0000) != 0;
        let plain = code & 0x0FFF_FFFF;
        let (kind, iso_dims) = match plain / 1000 {
            0 => (plain, 0),
            1 | 2 => (plain % 1000, 1),
            3 => (plain % 1000, 2),
            _ => {
                return Err(IoError::InvalidZone(format!(
                    "unsupported WKB geometry type code {code}"
                )));
            }
        };
        let dims = 2 + iso_dims + usize::from(has_z) + usize::from(has_m);
        if has_srid {
            let srid = self.u32(little)?;
            if srid != 0 {
                if let Some(prev) = *top_srid {
                    if prev != srid {
                        return Err(IoError::InvalidZone(format!(
                            "mixed EWKB SRIDs within geometry ({prev} vs {srid})"
                        )));
                    }
                } else {
                    *top_srid = Some(srid);
                }
            }
        }

        match kind {
            1 => {
                let [x, y] = self.read_point_xy(little, dims)?;
                if x.is_nan() && y.is_nan() {
                    Ok(ZoneGeometry::Null)
                } else {
                    Ok(ZoneGeometry::Point([x, y]))
                }
            }
            2 => {
                let n = self.u32(little)? as usize;
                let need = n
                    .checked_mul(dims * 8)
                    .ok_or_else(|| IoError::InvalidZone("WKB LineString length overflow".into()))?;
                if need > self.remaining() {
                    return Err(IoError::InvalidZone(
                        "WKB LineString vertex count exceeds payload".into(),
                    ));
                }
                if n == 0 {
                    return Ok(ZoneGeometry::Null);
                }
                let mut pts = Vec::with_capacity(n);
                for _ in 0..n {
                    pts.push(self.read_point_xy(little, dims)?);
                }
                Ok(ZoneGeometry::LineString(pts))
            }
            3 => {
                let rings = self.u32(little)? as usize;
                let min_ring_hdr = rings
                    .checked_mul(4)
                    .ok_or_else(|| IoError::InvalidZone("WKB Polygon ring count overflow".into()))?;
                if min_ring_hdr > self.remaining() {
                    return Err(IoError::InvalidZone(
                        "WKB Polygon ring count exceeds payload".into(),
                    ));
                }
                if rings == 0 {
                    return Ok(ZoneGeometry::Null);
                }
                let mut poly = Vec::with_capacity(rings);
                for _ in 0..rings {
                    let n = self.u32(little)? as usize;
                    let need = n
                        .checked_mul(dims * 8)
                        .ok_or_else(|| IoError::InvalidZone("WKB Polygon ring length overflow".into()))?;
                    if need > self.remaining() {
                        return Err(IoError::InvalidZone(
                            "WKB Polygon ring vertex count exceeds payload".into(),
                        ));
                    }
                    let mut ring = Vec::with_capacity(n);
                    for _ in 0..n {
                        ring.push(self.read_point_xy(little, dims)?);
                    }
                    if !ring.is_empty() {
                        poly.push(ring);
                    }
                }
                if poly.is_empty() {
                    Ok(ZoneGeometry::Null)
                } else {
                    Ok(ZoneGeometry::Polygon(poly))
                }
            }
            4 => {
                let n = self.u32(little)? as usize;
                if n > self.remaining() / 5 {
                    return Err(IoError::InvalidZone(
                        "WKB MultiPoint child count exceeds payload".into(),
                    ));
                }
                let mut pts = Vec::with_capacity(n);
                for _ in 0..n {
                    match self.decode_geometry(depth + 1, top_srid)? {
                        ZoneGeometry::Point(p) => pts.push(p),
                        ZoneGeometry::Null => {}
                        _ => {
                            return Err(IoError::InvalidZone(
                                "unexpected child geometry inside WKB MultiPoint".into(),
                            ));
                        }
                    }
                }
                if pts.is_empty() {
                    Ok(ZoneGeometry::Null)
                } else {
                    Ok(ZoneGeometry::MultiPoint(pts))
                }
            }
            5 => {
                let n = self.u32(little)? as usize;
                if n > self.remaining() / 5 {
                    return Err(IoError::InvalidZone(
                        "WKB MultiLineString child count exceeds payload".into(),
                    ));
                }
                let mut lines = Vec::with_capacity(n);
                for _ in 0..n {
                    match self.decode_geometry(depth + 1, top_srid)? {
                        ZoneGeometry::LineString(l) => lines.push(l),
                        ZoneGeometry::Null => {}
                        _ => {
                            return Err(IoError::InvalidZone(
                                "unexpected child geometry inside WKB MultiLineString".into(),
                            ));
                        }
                    }
                }
                if lines.is_empty() {
                    Ok(ZoneGeometry::Null)
                } else {
                    Ok(ZoneGeometry::MultiLineString(lines))
                }
            }
            6 => {
                let n = self.u32(little)? as usize;
                if n > self.remaining() / 5 {
                    return Err(IoError::InvalidZone(
                        "WKB MultiPolygon child count exceeds payload".into(),
                    ));
                }
                let mut polys = Vec::with_capacity(n);
                for _ in 0..n {
                    match self.decode_geometry(depth + 1, top_srid)? {
                        ZoneGeometry::Polygon(p) => polys.push(p),
                        ZoneGeometry::Null => {}
                        _ => {
                            return Err(IoError::InvalidZone(
                                "unexpected child geometry inside WKB MultiPolygon".into(),
                            ));
                        }
                    }
                }
                if polys.is_empty() {
                    Ok(ZoneGeometry::Null)
                } else {
                    Ok(ZoneGeometry::MultiPolygon(polys))
                }
            }
            7 => {
                let n = self.u32(little)? as usize;
                if n > self.remaining() / 5 {
                    return Err(IoError::InvalidZone(
                        "WKB GeometryCollection child count exceeds payload".into(),
                    ));
                }
                let mut geoms = Vec::with_capacity(n);
                for _ in 0..n {
                    match self.decode_geometry(depth + 1, top_srid)? {
                        ZoneGeometry::Null => {}
                        other => geoms.push(other),
                    }
                }
                if geoms.is_empty() {
                    Ok(ZoneGeometry::Null)
                } else {
                    Ok(ZoneGeometry::GeometryCollection(geoms))
                }
            }
            other => Err(IoError::InvalidZone(format!(
                "unsupported WKB geometry type {other}"
            ))),
        }
    }
}

/// Decode an ISO WKB / EWKB byte slice into a 2D [`ZoneGeometry`] and optional EWKB SRID.
pub fn wkb_to_zone_geometry(wkb: &[u8]) -> Result<(ZoneGeometry, Option<u32>), IoError> {
    if wkb.is_empty() {
        return Err(IoError::InvalidZone("empty WKB geometry buffer".into()));
    }
    let mut reader = WkbReader::new(wkb);
    let mut top_srid = None;
    let geom = reader.decode_geometry(0, &mut top_srid)?;
    Ok((geom, top_srid))
}

// ============================================================================
// GeoParquet zone source & streaming reader
// ============================================================================

#[derive(Debug, Clone)]
struct ProjectedPropCol {
    name: String,
    leaf_index: usize,
    strict_utf8: bool,
    include_in_props: bool,
}

/// Ranged GeoParquet (`.parquet` / `.geoparquet`) zone source backed by any [`ByteStore`].
pub struct GeoparquetZoneSource<S: ByteStore = DefaultZoneStore> {
    store: S,
    uri: String,
    file_size: u64,
    tail: Bytes,
    tail_start: u64,
    validator: Option<RemoteValidator>,
    meta: FileMetaData,
    geo_meta: Option<GeoParquetMeta>,
    primary_col: String,
    geometry_leaf: usize,
    bbox_cols: Option<BboxCols>,
    rg_bounds: Vec<SpatialBoundEvidence>,
    file_bounds: SpatialBoundEvidence,
    geo_crs_state: Option<GeoCrsState>,
    max_zones_bytes: u64,
    metrics: ZoneReadMetrics,
}

impl<S: ByteStore> std::fmt::Debug for GeoparquetZoneSource<S> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GeoparquetZoneSource")
            .field("uri", &self.uri)
            .field("file_size", &self.file_size)
            .field("primary_col", &self.primary_col)
            .field("metrics", &self.metrics)
            .finish_non_exhaustive()
    }
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
impl GeoparquetZoneSource<CogSource> {
    /// Open and validate a GeoParquet zone source via a 1-RTT speculative suffix read
    /// (falling back to `fetch_size` + `fetch_range_with_meta` when suffix ranges are unavailable).
    pub async fn open(
        source: CogSource,
        uri: &str,
        max_zones_bytes: u64,
    ) -> Result<Self, IoError> {
        Self::open_with_store(source, uri, max_zones_bytes).await
    }
}

struct FooterTail {
    file_size: u64,
    tail: Bytes,
    tail_start: u64,
}

#[derive(Clone, Copy)]
struct OpenReadBudget {
    max_zones_bytes: u64,
    bytes_read: u64,
    range_requests: usize,
}

impl<S: ByteStore> GeoparquetZoneSource<S> {
    /// Open and validate a GeoParquet zone source from any [`ByteStore`] via a 1-RTT speculative
    /// suffix read (falling back to `get_size` + `get_range_validated` when suffix ranges are unavailable).
    pub async fn open_with_store(
        store: S,
        uri: &str,
        max_zones_bytes: u64,
    ) -> Result<Self, IoError> {
        Self::open_with_budget(store, uri, max_zones_bytes, 0, 0, None).await
    }

    pub(crate) async fn open_with_budget(
        store: S,
        uri: &str,
        max_zones_bytes: u64,
        prior_bytes: u64,
        prior_reqs: usize,
        prior_validator: Option<RemoteValidator>,
    ) -> Result<Self, IoError> {
        let cap = if max_zones_bytes > 0 {
            max_zones_bytes
        } else {
            u64::MAX
        };
        let remaining_cap = cap.saturating_sub(prior_bytes);
        if max_zones_bytes > 0 && remaining_cap < 12 {
            return Err(IoError::InvalidZone(format!(
                "max_zones_bytes ({max_zones_bytes}) too small to read GeoParquet footer"
            )));
        }
        let suffix_len = SPECULATIVE_FOOTER_BYTES.min(remaining_cap);
        let mut bytes_read = prior_bytes;
        let mut range_requests = prior_reqs;
        let mut validator = prior_validator;

        let (tail, file_size, tail_start) =
            if let Some(rr) = store.get_suffix(uri, suffix_len).await?
                && let Some(fsize) = rr.total_size
            {
                if let Some(ref v) = validator {
                    v.check_response(uri, &rr)?;
                } else {
                    validator = RemoteValidator::from_response(&rr);
                }
                bytes_read = bytes_read.saturating_add(rr.bytes.len() as u64);
                range_requests += 1;
                if max_zones_bytes > 0 && bytes_read > max_zones_bytes {
                    return Err(IoError::InvalidZone(format!(
                        "zone file read ({bytes_read} B) exceeds max_zones_bytes ({max_zones_bytes} B)"
                    )));
                }
                let tstart = fsize.saturating_sub(rr.bytes.len() as u64);
                (rr.bytes, fsize, tstart)
            } else {
                const MAX_FALLBACK_DISCOVERY_ATTEMPTS: usize = 3;
                let mut attempt = 0usize;
                loop {
                    let rem = cap.saturating_sub(bytes_read);
                    if max_zones_bytes > 0 && rem < 12 {
                        return Err(IoError::InvalidZone(format!(
                            "max_zones_bytes ({max_zones_bytes}) too small to read GeoParquet footer"
                        )));
                    }
                    let Some(fsize) = store.get_size(uri).await? else {
                        return Err(IoError::InvalidZone(format!(
                            "GeoParquet zone source not found at {uri:?}"
                        )));
                    };
                    if fsize < 12 {
                        return Err(IoError::InvalidZone(format!(
                            "GeoParquet file too small ({fsize} bytes)"
                        )));
                    }
                    let (tstart, tlen) =
                        footer_tail_range(fsize, SPECULATIVE_FOOTER_BYTES.min(rem));
                    let rr = store
                        .get_range_validated(uri, tstart, tlen, validator.as_ref())
                        .await?;
                    bytes_read = bytes_read.saturating_add(rr.bytes.len() as u64);
                    range_requests += 1;
                    if max_zones_bytes > 0 && bytes_read > max_zones_bytes {
                        return Err(IoError::InvalidZone(format!(
                            "zone file read ({bytes_read} B) exceeds max_zones_bytes ({max_zones_bytes} B)"
                        )));
                    }
                    let total_matches = rr.total_size.is_none_or(|t| t == fsize);
                    let len_matches = rr.bytes.len() as u64 == tlen;
                    if total_matches && len_matches {
                        if validator.is_none() {
                            validator = RemoteValidator::from_response(&rr);
                        }
                        break (rr.bytes, fsize, tstart);
                    }
                    attempt += 1;
                    if attempt >= MAX_FALLBACK_DISCOVERY_ATTEMPTS {
                        return Err(IoError::SourceChanged {
                            url: cogzilla_io::redact_http_url(uri),
                        });
                    }
                }
            };

        Self::finish_open(
            store,
            uri.to_string(),
            FooterTail {
                file_size,
                tail,
                tail_start,
            },
            validator,
            OpenReadBudget {
                max_zones_bytes,
                bytes_read,
                range_requests,
            },
        )
        .await
    }

    pub(crate) async fn open_from_full_prefix(
        store: S,
        uri: String,
        file_bytes: Bytes,
        validator: Option<RemoteValidator>,
        max_zones_bytes: u64,
        bytes_read: u64,
        range_requests: usize,
    ) -> Result<Self, IoError> {
        let file_size = file_bytes.len() as u64;
        Self::finish_open(
            store,
            uri,
            FooterTail {
                file_size,
                tail: file_bytes,
                tail_start: 0,
            },
            validator,
            OpenReadBudget {
                max_zones_bytes,
                bytes_read,
                range_requests,
            },
        )
        .await
    }

    async fn finish_open(
        store: S,
        uri: String,
        footer: FooterTail,
        mut validator: Option<RemoteValidator>,
        budget: OpenReadBudget,
    ) -> Result<Self, IoError> {
        let FooterTail {
            file_size,
            tail,
            tail_start,
        } = footer;
        let OpenReadBudget {
            max_zones_bytes,
            mut bytes_read,
            mut range_requests,
        } = budget;
        if tail.len() >= 4 && &tail[tail.len() - 4..] != PARQUET_MAGIC {
            return Err(IoError::InvalidZone(
                "GeoParquet zone file missing trailing PAR1 magic bytes".into(),
            ));
        }
        let meta = parse_footer_with_fetch(
            &tail,
            file_size,
            |offset, length| {
                let store = &store;
                let uri = &uri;
                let validator_slot = &mut validator;
                let bytes_read = &mut bytes_read;
                let range_requests = &mut range_requests;
                async move {
                    if max_zones_bytes > 0 && bytes_read.saturating_add(length) > max_zones_bytes {
                        return Err(IoError::InvalidZone(format!(
                            "GeoParquet footer ({} B) exceeds max_zones_bytes ({max_zones_bytes} B)",
                            bytes_read.saturating_add(length)
                        )));
                    }
                    let rr = store
                        .get_range_validated(uri, offset, length, validator_slot.as_ref())
                        .await?;
                    if validator_slot.is_none() {
                        *validator_slot = RemoteValidator::from_response(&rr);
                    }
                    *bytes_read = bytes_read.saturating_add(rr.bytes.len() as u64);
                    *range_requests += 1;
                    if max_zones_bytes > 0 && *bytes_read > max_zones_bytes {
                        return Err(IoError::InvalidZone(format!(
                            "zone file read ({} B) exceeds max_zones_bytes ({max_zones_bytes} B)",
                            *bytes_read
                        )));
                    }
                    Ok(rr.bytes)
                }
            },
            |e| IoError::InvalidZone(format!("invalid GeoParquet footer: {e}")),
        )
        .await?;

        let geo_meta = parse_geo_metadata(&meta)
            .map_err(|e| IoError::InvalidZone(e.to_string()))?;
        let primary_col = geo_meta
            .as_ref()
            .map(|g| g.primary_column.clone())
            .unwrap_or_else(|| "geometry".to_string());

        let primary_meta = geo_meta.as_ref().and_then(|g| g.columns.get(&primary_col));
        if let Some(pm) = primary_meta
            && !pm.encoding.eq_ignore_ascii_case("WKB")
        {
            return Err(IoError::Unsupported(format!(
                "GeoParquet native geometry encoding '{}' on column '{primary_col}' is not implemented (only WKB is supported)",
                pm.encoding
            )));
        }

        let geom_leaf = match meta.leaf_by_path(&[primary_col.as_str()]) {
            Some(leaf) => {
                if leaf.physical_type != PhysicalType::ByteArray {
                    return Err(IoError::Unsupported(format!(
                        "GeoParquet geometry column '{primary_col}' has non-WKB physical type {:?}",
                        leaf.physical_type
                    )));
                }
                if leaf.max_rep_level > 0 {
                    return Err(IoError::Unsupported(format!(
                        "GeoParquet geometry column '{primary_col}' uses repeated/GeoArrow nested encoding"
                    )));
                }
                leaf.leaf_index
            }
            None => {
                let has_nested_geom = meta
                    .leaves
                    .iter()
                    .any(|l| l.path.first().map(String::as_str) == Some(primary_col.as_str()));
                if has_nested_geom {
                    return Err(IoError::Unsupported(format!(
                        "GeoParquet native GeoArrow nested geometry column '{primary_col}' is not implemented (only WKB is supported)"
                    )));
                }
                return Err(IoError::InvalidZone(format!(
                    "GeoParquet geometry column '{primary_col}' not found in Parquet schema"
                )));
            }
        };

        let covering = primary_meta.and_then(|pm| pm.covering_bbox.as_ref());
        let bbox_cols = find_bbox_cols(&meta, covering);
        let rg_bounds: Vec<SpatialBoundEvidence> = meta
            .row_groups
            .iter()
            .map(|rg| extract_rg_bbox_evidence_with_meta(rg, bbox_cols, &meta))
            .collect();
        let file_bounds = match primary_meta.and_then(|pm| pm.bbox) {
            Some(b) => SpatialBoundEvidence::KnownOuterBound(b),
            None => aggregate_spatial_bounds(&rg_bounds),
        };
        let geo_crs_state = primary_meta.map(|pm| pm.crs_state().clone());

        Ok(Self {
            store,
            uri,
            file_size,
            tail,
            tail_start,
            validator,
            meta,
            geo_meta,
            primary_col,
            geometry_leaf: geom_leaf,
            bbox_cols,
            rg_bounds,
            file_bounds,
            geo_crs_state,
            max_zones_bytes,
            metrics: ZoneReadMetrics {
                bytes_read,
                range_requests,
            },
        })
    }

    pub fn geo_metadata(&self) -> Option<&GeoParquetMeta> {
        self.geo_meta.as_ref()
    }

    /// Return the GeoParquet 1.1 CRS state (`DefaultCrs84`, `Unknown`, or `Declared`), if `"geo"`
    /// metadata was present for the primary geometry column.
    pub fn geo_crs_state(&self) -> Option<&GeoCrsState> {
        self.geo_crs_state.as_ref()
    }

    /// Return the declared [`GeoCrs`], if explicitly present and non-null.
    ///
    /// Prefer [`Self::geo_crs_state`] to distinguish omitted `"crs"` ([`GeoCrsState::DefaultCrs84`])
    /// from explicit `"crs": null` ([`GeoCrsState::Unknown`]).
    pub fn geo_crs(&self) -> Option<&GeoCrs> {
        self.geo_crs_state.as_ref().and_then(GeoCrsState::declared)
    }

    pub fn file_bbox(&self) -> Option<[f64; 4]> {
        self.file_bounds.known_outer_bound()
    }

    /// Return the explicit file-level [`SpatialBoundEvidence`] used for spatial pruning.
    #[cfg(test)]
    pub(crate) fn file_bounds_evidence(&self) -> SpatialBoundEvidence {
        self.file_bounds
    }

    pub fn metadata(&self) -> &FileMetaData {
        &self.meta
    }

    pub fn metrics(&self) -> ZoneReadMetrics {
        self.metrics
    }

    /// Flat scalar property column names available in this Parquet file (excluding the primary
    /// geometry column and nested `LIST`/`MAP`/`STRUCT` containers).
    pub fn flat_property_columns(&self) -> Vec<&str> {
        self.meta
            .leaves
            .iter()
            .filter(|l| {
                l.path.len() == 1
                    && l.max_rep_level == 0
                    && l.path[0] != self.primary_col
            })
            .map(|l| l.path[0].as_str())
            .collect()
    }

    fn resolve_leaf_by_name(&self, name: &str) -> Option<&LeafColumn> {
        self.meta.leaf_by_path(&[name]).or_else(|| {
            self.meta
                .leaves
                .iter()
                .find(|l| l.path.join(".") == name)
        })
    }

    async fn read_ranges(&mut self, ranges: &[(u64, u64)]) -> Result<Vec<Bytes>, IoError> {
        let mut results: Vec<Bytes> = vec![Bytes::new(); ranges.len()];
        let mut uncached_slots: Vec<usize> = Vec::new();
        let mut uncached_reqs: Vec<TileByteReq> = Vec::new();
        let mut need_bytes = 0u64;

        for (slot, &(start, len)) in ranges.iter().enumerate() {
            if len == 0 {
                continue;
            }
            let end = start.saturating_add(len);
            if start >= self.tail_start && end <= self.file_size {
                let s = (start - self.tail_start) as usize;
                let e = (end - self.tail_start) as usize;
                if e <= self.tail.len() {
                    results[slot] = self.tail.slice(s..e);
                    continue;
                }
            }
            let len_u32 = u32::try_from(len).map_err(|_| {
                IoError::InvalidZone("Parquet column chunk exceeds 4 GiB span".into())
            })?;
            need_bytes = need_bytes.saturating_add(len);
            uncached_slots.push(slot);
            uncached_reqs.push(TileByteReq {
                slot,
                offset: start,
                len: len_u32,
            });
        }

        if uncached_reqs.is_empty() {
            return Ok(results);
        }
        if self.max_zones_bytes > 0
            && self.metrics.bytes_read.saturating_add(need_bytes) > self.max_zones_bytes
        {
            return Err(IoError::InvalidZone(format!(
                "zone source read exceeds max_zones_bytes ({} B)",
                self.max_zones_bytes
            )));
        }

        let fetched = self
            .store
            .get_ranges_validated(&self.uri, &uncached_reqs, 4, self.validator.as_ref())
            .await?;
        let mut got_bytes = 0u64;
        for ((slot, req), bytes) in uncached_slots
            .into_iter()
            .zip(uncached_reqs.iter())
            .zip(fetched)
        {
            if bytes.len() < req.len as usize {
                return Err(IoError::InvalidZone(
                    "truncated GeoParquet column chunk bytes".into(),
                ));
            }
            got_bytes = got_bytes.saturating_add(bytes.len() as u64);
            results[slot] = bytes;
        }
        self.metrics.bytes_read = self.metrics.bytes_read.saturating_add(got_bytes);
        self.metrics.range_requests += 1;
        if self.max_zones_bytes > 0 && self.metrics.bytes_read > self.max_zones_bytes {
            return Err(IoError::InvalidZone(format!(
                "zone source read ({} B) exceeds max_zones_bytes ({} B)",
                self.metrics.bytes_read, self.max_zones_bytes
            )));
        }
        Ok(results)
    }

    /// Prepare a spatially pruned, column-projected streaming query over this GeoParquet source.
    pub async fn prepare_query(
        self,
        query_bbox: Option<[f64; 4]>,
        id_field: Option<&str>,
        columns: Option<&[String]>,
        max_features: usize,
    ) -> Result<GeoparquetFeatureStream<S>, IoError> {
        let avail = self.flat_property_columns();

        let id_col_leaf = if let Some(field) = id_field {
            let Some(leaf) = self
                .resolve_leaf_by_name(field)
                .filter(|l| l.max_rep_level == 0 && l.path[0] != self.primary_col)
            else {
                return Err(IoError::InvalidZone(format!(
                    "id_field '{field}' does not exist in GeoParquet columns {avail:?}"
                )));
            };
            Some((field.to_string(), leaf.leaf_index))
        } else {
            None
        };

        let mut projected_props: Vec<ProjectedPropCol> = Vec::new();
        let mut seen_leaves: Vec<usize> = Vec::new();
        match columns {
            None => {
                for leaf in &self.meta.leaves {
                    if leaf.path.len() == 1
                        && leaf.max_rep_level == 0
                        && leaf.path[0] != self.primary_col
                    {
                        projected_props.push(ProjectedPropCol {
                            name: leaf.path[0].clone(),
                            leaf_index: leaf.leaf_index,
                            strict_utf8: false,
                            include_in_props: true,
                        });
                        seen_leaves.push(leaf.leaf_index);
                    }
                }
                if let Some((ref fname, li)) = id_col_leaf
                    && !seen_leaves.contains(&li)
                {
                    projected_props.push(ProjectedPropCol {
                        name: fname.clone(),
                        leaf_index: li,
                        strict_utf8: true,
                        include_in_props: true,
                    });
                    seen_leaves.push(li);
                }
            }
            Some(wanted) => {
                for req in wanted {
                    if req == &self.primary_col {
                        continue;
                    }
                    let Some(leaf) = self.resolve_leaf_by_name(req) else {
                        return Err(IoError::InvalidZone(format!(
                            "column '{req}' does not exist in GeoParquet columns {avail:?}"
                        )));
                    };
                    if !seen_leaves.contains(&leaf.leaf_index) {
                        projected_props.push(ProjectedPropCol {
                            name: req.clone(),
                            leaf_index: leaf.leaf_index,
                            strict_utf8: true,
                            include_in_props: true,
                        });
                        seen_leaves.push(leaf.leaf_index);
                    }
                }
                if let Some((ref fname, li)) = id_col_leaf
                    && !seen_leaves.contains(&li)
                {
                    projected_props.push(ProjectedPropCol {
                        name: fname.clone(),
                        leaf_index: li,
                        strict_utf8: true,
                        include_in_props: false,
                    });
                    seen_leaves.push(li);
                }
            }
        }

        if let Some(qb) = query_bbox
            && self.file_bounds.can_prune_for_query(qb)
        {
            return Ok(GeoparquetFeatureStream {
                reader: self,
                query_bbox,
                id_field: id_field.map(str::to_string),
                id_leaf_index: id_col_leaf.map(|(_, li)| li),
                projected_props,
                surviving_rgs: Vec::new(),
                rg_cursor: 0,
                buffered: VecDeque::new(),
                max_features,
                yielded: 0,
            });
        }

        let mut surviving_rgs = Vec::new();
        for (rg_idx, rg) in self.meta.row_groups.iter().enumerate() {
            if rg.num_rows <= 0 {
                continue;
            }
            if let (Some(qb), Some(&ev)) = (query_bbox, self.rg_bounds.get(rg_idx))
                && ev.can_prune_for_query(qb)
            {
                continue;
            }
            surviving_rgs.push(rg_idx);
        }

        Ok(GeoparquetFeatureStream {
            reader: self,
            query_bbox,
            id_field: id_field.map(str::to_string),
            id_leaf_index: id_col_leaf.map(|(_, li)| li),
            projected_props,
            surviving_rgs,
            rg_cursor: 0,
            buffered: VecDeque::new(),
            max_features,
            yielded: 0,
        })
    }
}

/// Async batch stream of matched GeoParquet features.
pub struct GeoparquetFeatureStream<S: ByteStore = DefaultZoneStore> {
    reader: GeoparquetZoneSource<S>,
    query_bbox: Option<[f64; 4]>,
    id_field: Option<String>,
    id_leaf_index: Option<usize>,
    projected_props: Vec<ProjectedPropCol>,
    surviving_rgs: Vec<usize>,
    rg_cursor: usize,
    buffered: VecDeque<ZoneFeature>,
    max_features: usize,
    yielded: usize,
}

impl<S: ByteStore> std::fmt::Debug for GeoparquetFeatureStream<S> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GeoparquetFeatureStream")
            .field("reader", &self.reader)
            .field("query_bbox", &self.query_bbox)
            .field("yielded", &self.yielded)
            .field("max_features", &self.max_features)
            .finish_non_exhaustive()
    }
}

impl<S: ByteStore> GeoparquetFeatureStream<S> {
    pub fn metrics(&self) -> ZoneReadMetrics {
        self.reader.metrics()
    }

    pub fn geo_crs_state(&self) -> Option<&GeoCrsState> {
        self.reader.geo_crs_state()
    }

    pub fn geo_crs(&self) -> Option<&GeoCrs> {
        self.reader.geo_crs()
    }

    pub fn matched_count_hint(&self) -> Option<usize> {
        if self.surviving_rgs.is_empty() && self.buffered.is_empty() {
            Some(0)
        } else {
            None
        }
    }

    /// Fetch and decode the next batch (`<= 64` features) of matching GeoParquet features.
    pub async fn next_batch(&mut self) -> Result<Option<Vec<ZoneFeature>>, IoError> {
        while self.buffered.is_empty() && self.rg_cursor < self.surviving_rgs.len() {
            let rg_idx = self.surviving_rgs[self.rg_cursor];
            self.rg_cursor += 1;
            self.load_row_group(rg_idx).await?;
        }
        if self.buffered.is_empty() {
            return Ok(None);
        }
        let take_n = self.buffered.len().min(LEAF_BATCH_TARGET_FEATURES);
        let mut out = Vec::with_capacity(take_n);
        for _ in 0..take_n {
            if let Some(feat) = self.buffered.pop_front() {
                out.push(feat);
            }
        }
        Ok(Some(out))
    }

    async fn read_and_decode_leaves(
        &mut self,
        rg_idx: usize,
        leaf_indices: &[usize],
    ) -> Result<HashMap<usize, DecodedColumn>, IoError> {
        if leaf_indices.is_empty() {
            return Ok(HashMap::new());
        }
        let planned = plan_row_group_leaves(
            &self.reader.meta,
            rg_idx,
            self.reader.file_size,
            leaf_indices,
        )
        .map_err(|e| IoError::InvalidZone(e.to_string()))?;
        if planned.is_empty() {
            return Ok(HashMap::new());
        }
        let ranges: Vec<(u64, u64)> = planned.iter().map(|p| (p.offset, p.length)).collect();
        let raw_chunks = self.reader.read_ranges(&ranges).await?;
        decode_row_group_leaves(&self.reader.meta, rg_idx, &planned, &raw_chunks)
            .map_err(|e| IoError::InvalidZone(format!("GeoParquet decode error: {e}")))
    }

    async fn load_row_group(&mut self, rg_idx: usize) -> Result<(), IoError> {
        let n_rows = self.reader.meta.row_groups[rg_idx].num_rows.max(0) as usize;
        if n_rows == 0 {
            return Ok(());
        }

        // Phase 1: when query_bbox and bbox columns exist, read only the 4 scalar bbox columns
        // first so RowGroups with 0 intersecting rows skip geometry + attributes completely.
        let mut bbox_checked_rows: Option<Vec<Option<[f64; 4]>>> = None;
        let surviving_rows: Option<Vec<usize>> = if let (Some(qb), Some(bb)) =
            (self.query_bbox, self.reader.bbox_cols)
        {
            let mut cols = self
                .read_and_decode_leaves(rg_idx, &[bb.xmin, bb.ymin, bb.xmax, bb.ymax])
                .await?;
            let decode_f64 = |li: usize, map: &mut HashMap<usize, DecodedColumn>| -> Result<Option<Vec<Option<f64>>>, IoError> {
                match map.remove(&li) {
                    Some(dc) => dc
                        .into_flat_f64()
                        .map(Some)
                        .map_err(|e| IoError::InvalidZone(format!("GeoParquet bbox decode error: {e}"))),
                    None => Ok(None),
                }
            };
            let xmins = decode_f64(bb.xmin, &mut cols)?;
            let ymins = decode_f64(bb.ymin, &mut cols)?;
            let xmaxs = decode_f64(bb.xmax, &mut cols)?;
            let ymaxs = decode_f64(bb.ymax, &mut cols)?;

            if let (Some(xmins), Some(ymins), Some(xmaxs), Some(ymaxs)) =
                (xmins, ymins, xmaxs, ymaxs)
            {
                let mut keep = Vec::new();
                let mut row_bboxes = Vec::with_capacity(n_rows);
                for r in 0..n_rows {
                    let rb = match (
                        xmins.get(r).copied().flatten(),
                        ymins.get(r).copied().flatten(),
                        xmaxs.get(r).copied().flatten(),
                        ymaxs.get(r).copied().flatten(),
                    ) {
                        (Some(x0), Some(y0), Some(x1), Some(y1))
                            if x0.is_finite() && y0.is_finite() && x1.is_finite() && y1.is_finite() =>
                        {
                            Some([x0, y0, x1, y1])
                        }
                        _ => None,
                    };
                    if let Some(b) = rb {
                        if bboxes_intersect(qb, b) {
                            keep.push(r);
                        }
                    } else {
                        // Missing/null row bbox: fall back to checking decoded geometry in Phase 2.
                        keep.push(r);
                    }
                    row_bboxes.push(rb);
                }
                if keep.is_empty() {
                    return Ok(());
                }
                bbox_checked_rows = Some(row_bboxes);
                Some(keep)
            } else {
                // One or more bbox columns absent in this row group: skip pre-filter without
                // allocating `n_rows` null placeholders (#1688).
                None
            }
        } else {
            None
        };

        // Phase 2: fetch geometry + projected property leaves (only for surviving RowGroups).
        let mut phase2_leaves = Vec::with_capacity(1 + self.projected_props.len());
        phase2_leaves.push(self.reader.geometry_leaf);
        for pc in &self.projected_props {
            phase2_leaves.push(pc.leaf_index);
        }
        let mut col_map = self.read_and_decode_leaves(rg_idx, &phase2_leaves).await?;

        let wkbs = match col_map.remove(&self.reader.geometry_leaf) {
            Some(dc) => dc
                .take_flat_bytes()
                .map_err(|e| IoError::InvalidZone(format!("GeoParquet WKB column error: {e}")))?,
            None => vec![None; n_rows],
        };

        let mut decoded_props: Vec<(&ProjectedPropCol, Vec<ZoneValue>)> =
            Vec::with_capacity(self.projected_props.len());
        for pc in &self.projected_props {
            let leaf = &self.reader.meta.leaves[pc.leaf_index];
            let vals = match col_map.remove(&pc.leaf_index) {
                Some(dc) => decode_prop_values(leaf, dc, n_rows, pc.strict_utf8)?,
                None => vec![ZoneValue::Null; n_rows],
            };
            decoded_props.push((pc, vals));
        }

        let row_iter: Box<dyn Iterator<Item = usize>> = match surviving_rows {
            Some(rows) => Box::new(rows.into_iter()),
            None => Box::new(0..n_rows),
        };

        for r in row_iter {
            let (geometry, srid) = match wkbs.get(r).and_then(|o| o.as_deref()) {
                Some(raw_wkb) => wkb_to_zone_geometry(raw_wkb)?,
                None => (ZoneGeometry::Null, None),
            };

            if let Some(qb) = self.query_bbox {
                let row_had_bbox = bbox_checked_rows
                    .as_ref()
                    .and_then(|v| v.get(r).copied().flatten())
                    .is_some();
                if !row_had_bbox {
                    // For plain Parquet files without GeoParquet CRS metadata, a row with a
                    // non-WGS84 embedded EWKB SRID may use projected units (e.g. EPSG:3857/900913
                    // metres) rather than an assumed-WGS84 degree `query_bbox`; defer spatial
                    // filtering until the caller resolves CRS/units.
                    let defer_for_unknown_srid = self.reader.geo_crs_state.is_none()
                        && srid.is_some_and(|s| s > 0 && s != 4326);
                    if !defer_for_unknown_srid {
                        let keep = match geometry.bbox() {
                            Some(gb) => bboxes_intersect(qb, gb),
                            None => false,
                        };
                        if !keep {
                            continue;
                        }
                    }
                }
            }

            self.yielded += 1;
            if self.max_features > 0 && self.yielded > self.max_features {
                return Err(IoError::InvalidZone(format!(
                    "matching zones exceed max_features limit ({})",
                    self.max_features
                )));
            }

            let mut properties = BTreeMap::new();
            let mut id_val: Option<ZoneValue> = None;
            for (pc, vals) in &decoded_props {
                let v = vals.get(r).cloned().unwrap_or(ZoneValue::Null);
                if self.id_leaf_index == Some(pc.leaf_index)
                    || (self.id_field.as_deref() == Some(pc.name.as_str()) && id_val.is_none())
                {
                    id_val = Some(v.clone());
                }
                if pc.include_in_props {
                    properties.insert(pc.name.clone(), v);
                }
            }

            self.buffered.push_back(ZoneFeature {
                id: id_val,
                properties,
                geometry,
                srid,
            });
        }

        Ok(())
    }
}

fn encode_json_str_array(items: &[Option<String>]) -> String {
    let mut out = String::from("[");
    for (idx, item) in items.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        match item {
            None => out.push_str("null"),
            Some(s) => {
                out.push('"');
                for ch in s.chars() {
                    match ch {
                        '"' => out.push_str("\\\""),
                        '\\' => out.push_str("\\\\"),
                        '\n' => out.push_str("\\n"),
                        '\r' => out.push_str("\\r"),
                        '\t' => out.push_str("\\t"),
                        c if (c as u32) < 0x20 => {
                            out.push_str(&format!("\\u{:04x}", c as u32));
                        }
                        c => out.push(c),
                    }
                }
                out.push('"');
            }
        }
    }
    out.push(']');
    out
}

fn format_uuid_bytes(b: &[u8]) -> String {
    format!(
        "{:02x}{:02x}{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}",
        b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7], b[8], b[9], b[10], b[11], b[12], b[13],
        b[14], b[15]
    )
}

fn is_unsigned_int_leaf(leaf: &LeafColumn) -> bool {
    if matches!(
        leaf.logical_type,
        Some(LogicalType::Integer {
            is_signed: false,
            ..
        })
    ) {
        return true;
    }
    matches!(leaf.converted_type, Some(11..=14))
}

fn decode_prop_values(
    leaf: &LeafColumn,
    dc: DecodedColumn,
    n_rows: usize,
    strict_utf8: bool,
) -> Result<Vec<ZoneValue>, IoError> {
    let map_err = |e: cogzilla_parquet::ParquetError| {
        IoError::InvalidZone(format!(
            "GeoParquet column '{}' decode error: {e}",
            leaf.path.join(".")
        ))
    };
    if leaf.max_rep_level > 0 {
        return match leaf.physical_type {
            PhysicalType::ByteArray => {
                let rows = dc.into_row_grouped_strings(n_rows).map_err(map_err)?;
                Ok(rows
                    .into_iter()
                    .map(|row| ZoneValue::Json(encode_json_str_array(&row)))
                    .collect())
            }
            _ => Ok(vec![ZoneValue::Null; n_rows]),
        };
    }

    match leaf.physical_type {
        PhysicalType::Boolean => {
            let vals = dc.into_flat_bool().map_err(map_err)?;
            Ok(vals
                .into_iter()
                .map(|o| o.map_or(ZoneValue::Null, ZoneValue::Bool))
                .collect())
        }
        PhysicalType::Int32 => {
            let unsigned = is_unsigned_int_leaf(leaf);
            let vals = dc.into_flat_i64().map_err(map_err)?;
            Ok(vals
                .into_iter()
                .map(|o| match o {
                    Some(v) if unsigned => ZoneValue::UInt(u64::from((v as i32) as u32)),
                    Some(v) => ZoneValue::Int(v),
                    None => ZoneValue::Null,
                })
                .collect())
        }
        PhysicalType::Int64 => {
            let unsigned = is_unsigned_int_leaf(leaf);
            let vals = dc.into_flat_i64().map_err(map_err)?;
            Ok(vals
                .into_iter()
                .map(|o| match o {
                    Some(v) if unsigned => ZoneValue::UInt(v as u64),
                    Some(v) => ZoneValue::Int(v),
                    None => ZoneValue::Null,
                })
                .collect())
        }
        PhysicalType::Float | PhysicalType::Double => {
            let vals = dc.into_flat_f64().map_err(map_err)?;
            Ok(vals
                .into_iter()
                .map(|o| o.map_or(ZoneValue::Null, ZoneValue::Float))
                .collect())
        }
        PhysicalType::ByteArray => {
            let is_json =
                leaf.converted_type == Some(19) || matches!(leaf.logical_type, Some(LogicalType::Json));
            let is_str_typed = leaf.converted_type == Some(0)
                || matches!(
                    leaf.logical_type,
                    Some(LogicalType::String | LogicalType::Enum)
                );
            let raw = dc.take_flat_bytes().map_err(map_err)?;
            let mut out = Vec::with_capacity(raw.len());
            for item in raw {
                match item {
                    None => out.push(ZoneValue::Null),
                    Some(b) => {
                        if is_json {
                            let s = String::from_utf8(b).map_err(|e| {
                                IoError::InvalidZone(format!("invalid UTF-8 JSON property: {e}"))
                            })?;
                            out.push(ZoneValue::Json(s));
                        } else if is_str_typed || strict_utf8 {
                            let s = String::from_utf8(b).map_err(|e| {
                                IoError::InvalidZone(format!("invalid UTF-8 string property: {e}"))
                            })?;
                            out.push(ZoneValue::String(s));
                        } else {
                            match String::from_utf8(b) {
                                Ok(s) => out.push(ZoneValue::String(s)),
                                Err(_) => out.push(ZoneValue::Null),
                            }
                        }
                    }
                }
            }
            Ok(out)
        }
        PhysicalType::FixedLenByteArray => {
            let is_uuid = leaf.type_length == Some(16)
                && (matches!(leaf.logical_type, Some(LogicalType::Uuid)) || strict_utf8);
            let raw = dc.take_flat_bytes().map_err(map_err)?;
            let mut out = Vec::with_capacity(raw.len());
            for item in raw {
                match item {
                    None => out.push(ZoneValue::Null),
                    Some(b) => {
                        if is_uuid && b.len() == 16 {
                            out.push(ZoneValue::String(format_uuid_bytes(&b)));
                        } else {
                            match String::from_utf8(b) {
                                Ok(s) => out.push(ZoneValue::String(s)),
                                Err(_) => out.push(ZoneValue::Null),
                            }
                        }
                    }
                }
            }
            Ok(out)
        }
        PhysicalType::Int96 => Err(IoError::Unsupported(format!(
            "Parquet INT96 column '{}' is not supported",
            leaf.path.join(".")
        ))),
    }
}

/// Minimal in-memory GeoParquet builder helper shared between unit and integration tests
/// (available to downstream integration tests when the `test-util` feature is enabled).
#[cfg(any(test, feature = "test-util"))]
pub mod test_parquet_builder {
    use std::collections::BTreeMap;

    use cogzilla_parquet::compact::{CompactType, CompactWriter};
    use cogzilla_parquet::{
        CompressionCodec, Encoding, PARQUET_MAGIC, PhysicalType, Repetition,
    };

    use crate::zone_types::{ZoneGeometry, ZoneValue};

    /// Column definition for [`build_geoparquet`].
    #[derive(Debug, Clone)]
    pub enum TestColKind {
        Int32 { signed: bool },
        Int64 { signed: bool },
        Double,
        Bool,
        String,
        Json,
        Uuid16,
    }

    pub fn encode_wkb(geom: &ZoneGeometry, little: bool, srid: Option<u32>) -> Vec<u8> {
        encode_wkb_opts(geom, little, false, false, srid, false)
    }

    pub fn encode_wkb_opts(
        geom: &ZoneGeometry,
        little: bool,
        has_z: bool,
        has_m: bool,
        srid: Option<u32>,
        iso_z_m: bool,
    ) -> Vec<u8> {
        let mut out = Vec::new();
        let push_u32 = |buf: &mut Vec<u8>, v: u32| {
            if little {
                buf.extend_from_slice(&v.to_le_bytes());
            } else {
                buf.extend_from_slice(&v.to_be_bytes());
            }
        };
        let push_f64 = |buf: &mut Vec<u8>, v: f64| {
            if little {
                buf.extend_from_slice(&v.to_le_bytes());
            } else {
                buf.extend_from_slice(&v.to_be_bytes());
            }
        };
        let write_hdr = |buf: &mut Vec<u8>, base_kind: u32, with_srid: Option<u32>| {
            buf.push(u8::from(little));
            let mut code = base_kind;
            if iso_z_m {
                if has_z && has_m {
                    code += 3000;
                } else if has_z {
                    code += 1000;
                } else if has_m {
                    code += 2000;
                }
            } else {
                if has_z {
                    code |= 0x8000_0000;
                }
                if has_m {
                    code |= 0x4000_0000;
                }
            }
            if with_srid.is_some() {
                code |= 0x2000_0000;
            }
            push_u32(buf, code);
            if let Some(s) = with_srid {
                push_u32(buf, s);
            }
        };
        let push_pt = |buf: &mut Vec<u8>, [x, y]: [f64; 2]| {
            push_f64(buf, x);
            push_f64(buf, y);
            if has_z {
                push_f64(buf, 12.5);
            }
            if has_m {
                push_f64(buf, 99.0);
            }
        };

        match geom {
            ZoneGeometry::Null => {
                write_hdr(&mut out, 1, srid);
                push_pt(&mut out, [f64::NAN, f64::NAN]);
            }
            ZoneGeometry::Point(p) => {
                write_hdr(&mut out, 1, srid);
                push_pt(&mut out, *p);
            }
            ZoneGeometry::LineString(pts) => {
                write_hdr(&mut out, 2, srid);
                push_u32(&mut out, pts.len() as u32);
                for &p in pts {
                    push_pt(&mut out, p);
                }
            }
            ZoneGeometry::Polygon(rings) => {
                write_hdr(&mut out, 3, srid);
                push_u32(&mut out, rings.len() as u32);
                for ring in rings {
                    push_u32(&mut out, ring.len() as u32);
                    for &p in ring {
                        push_pt(&mut out, p);
                    }
                }
            }
            ZoneGeometry::MultiPoint(pts) => {
                write_hdr(&mut out, 4, srid);
                push_u32(&mut out, pts.len() as u32);
                for &p in pts {
                    out.extend_from_slice(&encode_wkb_opts(
                        &ZoneGeometry::Point(p),
                        little,
                        has_z,
                        has_m,
                        None,
                        iso_z_m,
                    ));
                }
            }
            ZoneGeometry::MultiLineString(lines) => {
                write_hdr(&mut out, 5, srid);
                push_u32(&mut out, lines.len() as u32);
                for l in lines {
                    out.extend_from_slice(&encode_wkb_opts(
                        &ZoneGeometry::LineString(l.clone()),
                        little,
                        has_z,
                        has_m,
                        None,
                        iso_z_m,
                    ));
                }
            }
            ZoneGeometry::MultiPolygon(polys) => {
                write_hdr(&mut out, 6, srid);
                push_u32(&mut out, polys.len() as u32);
                for p in polys {
                    out.extend_from_slice(&encode_wkb_opts(
                        &ZoneGeometry::Polygon(p.clone()),
                        little,
                        has_z,
                        has_m,
                        None,
                        iso_z_m,
                    ));
                }
            }
            ZoneGeometry::GeometryCollection(parts) => {
                write_hdr(&mut out, 7, srid);
                push_u32(&mut out, parts.len() as u32);
                for part in parts {
                    out.extend_from_slice(&encode_wkb_opts(
                        part,
                        little,
                        has_z,
                        has_m,
                        None,
                        iso_z_m,
                    ));
                }
            }
        }
        out
    }

    fn compress_payload(raw: &[u8], codec: CompressionCodec) -> Vec<u8> {
        cogzilla_parquet::writer::compress_page(raw, codec, 3)
            .unwrap_or_else(|e| panic!("test fixture compress_page failed: {e}"))
    }

    fn write_data_page_v1(
        raw_values: &[u8],
        num_values: usize,
        encoding: Encoding,
        codec: CompressionCodec,
    ) -> (Vec<u8>, usize, usize) {
        cogzilla_parquet::writer::encode_data_page_v1(raw_values, num_values, encoding, codec)
            .unwrap_or_else(|e| panic!("test fixture encode_data_page_v1 failed: {e}"))
    }

    fn write_data_page_v2_uncompressed_rle_dict_bytes(
        strings: &[&[u8]],
        codec: CompressionCodec,
    ) -> (Vec<u8>, usize, usize, usize, usize) {
        // Build dictionary page (PLAIN) + DataPageV2 (RLE_DICTIONARY) for nullable/required BYTE_ARRAY
        let mut dict_raw = Vec::new();
        for s in strings {
            dict_raw.extend_from_slice(&(s.len() as u32).to_le_bytes());
            dict_raw.extend_from_slice(s);
        }
        let dict_comp = compress_payload(&dict_raw, codec);
        let mut dhdr = CompactWriter::new();
        let mut l = 0i16;
        dhdr.write_i32_field(&mut l, 1, 2); // DICTIONARY_PAGE
        dhdr.write_i32_field(&mut l, 2, dict_raw.len() as i32);
        dhdr.write_i32_field(&mut l, 3, dict_comp.len() as i32);
        dhdr.write_field_hdr(&mut l, 7, CompactType::Struct);
        let mut dl = 0i16;
        dhdr.write_i32_field(&mut dl, 1, strings.len() as i32);
        dhdr.write_i32_field(&mut dl, 2, Encoding::Plain as i32);
        dhdr.write_stop();
        dhdr.write_stop();
        let mut out = dhdr.buf;
        out.extend_from_slice(&dict_comp);
        let dict_total_len = out.len();

        // DataPageV2 values: RLE_DICTIONARY bit_width=8, bit-packed indices 0..n
        let mut val_raw = Vec::new();
        val_raw.push(8u8); // bit_width = 8
        let mut i = 0usize;
        while i < strings.len() {
            let chunk = (strings.len() - i).min(8);
            // bit-packed 1 group of 8 bytes
            val_raw.push(0x03); // (1 << 1) | 1
            for k in 0..8 {
                let idx = if k < chunk { (i + k) as u8 } else { 0 };
                val_raw.push(idx);
            }
            i += chunk;
        }
        let val_comp = compress_payload(&val_raw, codec);

        let mut ph = CompactWriter::new();
        let mut pl = 0i16;
        ph.write_i32_field(&mut pl, 1, 3); // DATA_PAGE_V2
        ph.write_i32_field(&mut pl, 2, val_raw.len() as i32);
        ph.write_i32_field(&mut pl, 3, val_comp.len() as i32);
        ph.write_field_hdr(&mut pl, 8, CompactType::Struct);
        let mut v2 = 0i16;
        ph.write_i32_field(&mut v2, 1, strings.len() as i32); // num_values
        ph.write_i32_field(&mut v2, 2, 0); // num_nulls
        ph.write_i32_field(&mut v2, 3, strings.len() as i32); // num_rows
        ph.write_i32_field(&mut v2, 4, Encoding::RleDictionary as i32);
        ph.write_i32_field(&mut v2, 5, 0); // def_levels_byte_len
        ph.write_i32_field(&mut v2, 6, 0); // rep_levels_byte_len
        ph.write_bool_field(&mut v2, 7, true); // is_compressed
        ph.write_stop();
        ph.write_stop();
        out.extend_from_slice(&ph.buf);
        out.extend_from_slice(&val_comp);
        let total_uncomp = dict_raw.len() + val_raw.len();
        let total_comp = out.len();
        (out, dict_total_len, total_uncomp, total_comp, strings.len())
    }

    #[derive(Debug)]
    pub struct RowSpec {
        pub wkb: Vec<u8>,
        pub bbox: Option<[f64; 4]>,
        pub props: BTreeMap<String, ZoneValue>,
    }

    #[derive(Debug)]
    pub struct GeoParquetBuildConfig<'a> {
        pub geom_col: &'a str,
        pub geo_json: Option<String>,
        pub include_bbox_cols: bool,
        pub codec: CompressionCodec,
        pub use_dict_v2_for_geom: bool,
        pub pad_between_row_groups: usize,
    }

    /// Build a valid GeoParquet file with multiple RowGroups and optional `bbox` struct columns,
    /// returning `(file_bytes, row_group_byte_ranges)`.
    pub fn build_geoparquet(
        row_groups: &[Vec<RowSpec>],
        prop_cols: &[(&str, TestColKind)],
        cfg: &GeoParquetBuildConfig<'_>,
    ) -> (Vec<u8>, Vec<(u64, u64)>) {
        let mut file = Vec::from(*PARQUET_MAGIC);
        type ColChunkMeta = (i64, i64, Option<i64>, i64, i64, Option<(Vec<u8>, Vec<u8>)>);
        let mut rg_metas: Vec<(Vec<ColChunkMeta>, i64)> = Vec::new();
        let mut rg_spans: Vec<(u64, u64)> = Vec::new();

        for (rg_i, rows) in row_groups.iter().enumerate() {
            if rg_i > 0 && cfg.pad_between_row_groups > 0 {
                file.resize(file.len() + cfg.pad_between_row_groups, 0u8);
            }
            let rg_start = file.len() as u64;
            let n = rows.len();
            let mut col_chunks = Vec::new();

            // 1) geometry column
            if cfg.use_dict_v2_for_geom {
                let refs: Vec<&[u8]> = rows.iter().map(|r| r.wkb.as_slice()).collect();
                let dict_off = file.len() as i64;
                let (bytes, dict_len, uncomp, comp, _) =
                    write_data_page_v2_uncompressed_rle_dict_bytes(&refs, cfg.codec);
                file.extend_from_slice(&bytes);
                let data_off = dict_off + dict_len as i64;
                col_chunks.push((data_off, comp as i64, Some(dict_off), uncomp as i64, n as i64, None));
            } else {
                let mut raw = Vec::new();
                for r in rows {
                    raw.extend_from_slice(&(r.wkb.len() as u32).to_le_bytes());
                    raw.extend_from_slice(&r.wkb);
                }
                let off = file.len() as i64;
                let (bytes, uncomp, comp) =
                    write_data_page_v1(&raw, n, Encoding::Plain, cfg.codec);
                file.extend_from_slice(&bytes);
                col_chunks.push((off, comp as i64, None, uncomp as i64, n as i64, None));
            }

            // 2) optional bbox.{xmin, ymin, xmax, ymax}
            if cfg.include_bbox_cols {
                for axis in 0..4 {
                    let mut raw = Vec::with_capacity(n * 8);
                    let mut min_v = f64::INFINITY;
                    let mut max_v = f64::NEG_INFINITY;
                    for r in rows {
                        let v = r.bbox.map_or(0.0, |b| b[axis]);
                        min_v = min_v.min(v);
                        max_v = max_v.max(v);
                        raw.extend_from_slice(&v.to_le_bytes());
                    }
                    let off = file.len() as i64;
                    let (bytes, uncomp, comp) =
                        write_data_page_v1(&raw, n, Encoding::Plain, cfg.codec);
                    file.extend_from_slice(&bytes);
                    let stats = if n > 0 {
                        Some((min_v.to_le_bytes().to_vec(), max_v.to_le_bytes().to_vec()))
                    } else {
                        None
                    };
                    col_chunks.push((off, comp as i64, None, uncomp as i64, n as i64, stats));
                }
            }

            // 3) property columns
            for (cname, kind) in prop_cols {
                let mut raw = Vec::new();
                match kind {
                    TestColKind::Int32 { .. } => {
                        for r in rows {
                            let v = match r.props.get(*cname) {
                                Some(ZoneValue::Int(i)) => *i as i32,
                                Some(ZoneValue::UInt(u)) => *u as i32,
                                _ => 0,
                            };
                            raw.extend_from_slice(&v.to_le_bytes());
                        }
                    }
                    TestColKind::Int64 { .. } => {
                        for r in rows {
                            let v = match r.props.get(*cname) {
                                Some(ZoneValue::Int(i)) => *i,
                                Some(ZoneValue::UInt(u)) => *u as i64,
                                _ => 0,
                            };
                            raw.extend_from_slice(&v.to_le_bytes());
                        }
                    }
                    TestColKind::Double => {
                        for r in rows {
                            let v = match r.props.get(*cname) {
                                Some(ZoneValue::Float(f)) => *f,
                                _ => 0.0,
                            };
                            raw.extend_from_slice(&v.to_le_bytes());
                        }
                    }
                    TestColKind::Bool => {
                        let need = n.div_ceil(8);
                        raw.resize(need, 0u8);
                        for (idx, r) in rows.iter().enumerate() {
                            if matches!(r.props.get(*cname), Some(ZoneValue::Bool(true))) {
                                raw[idx / 8] |= 1 << (idx % 8);
                            }
                        }
                    }
                    TestColKind::String | TestColKind::Json => {
                        for r in rows {
                            let s = match r.props.get(*cname) {
                                Some(ZoneValue::String(s)) | Some(ZoneValue::Json(s)) => s.as_bytes(),
                                _ => b"",
                            };
                            raw.extend_from_slice(&(s.len() as u32).to_le_bytes());
                            raw.extend_from_slice(s);
                        }
                    }
                    TestColKind::Uuid16 => {
                        for r in rows {
                            if let Some(ZoneValue::String(s)) = r.props.get(*cname) {
                                let hex_only: String = s.chars().filter(|c| *c != '-').collect();
                                let mut bytes = [0u8; 16];
                                for k in 0..16 {
                                    bytes[k] = u8::from_str_radix(&hex_only[k * 2..k * 2 + 2], 16)
                                        .unwrap_or(0);
                                }
                                raw.extend_from_slice(&bytes);
                            } else {
                                raw.extend_from_slice(&[0u8; 16]);
                            }
                        }
                    }
                }
                let off = file.len() as i64;
                let (bytes, uncomp, comp) =
                    write_data_page_v1(&raw, n, Encoding::Plain, cfg.codec);
                file.extend_from_slice(&bytes);
                col_chunks.push((off, comp as i64, None, uncomp as i64, n as i64, None));
            }

            let rg_end = file.len() as u64;
            rg_spans.push((rg_start, rg_end));
            rg_metas.push((col_chunks, n as i64));
        }

        // Build FileMetaData
        let mut fmd = CompactWriter::new();
        let mut fl = 0i16;
        fmd.write_i32_field(&mut fl, 1, 2); // version

        let root_children = 1 + usize::from(cfg.include_bbox_cols) + prop_cols.len();
        let total_schema_elems =
            1 + 1 + if cfg.include_bbox_cols { 5 } else { 0 } + prop_cols.len();
        fmd.write_field_hdr(&mut fl, 2, CompactType::List);
        fmd.write_list_header(CompactType::Struct, total_schema_elems);

        // root
        let mut sl = 0i16;
        fmd.write_str_field(&mut sl, 4, "schema");
        fmd.write_i32_field(&mut sl, 5, root_children as i32);
        fmd.write_stop();

        // geom leaf
        let mut sl = 0i16;
        fmd.write_i32_field(&mut sl, 1, PhysicalType::ByteArray as i32);
        fmd.write_i32_field(&mut sl, 3, Repetition::Required as i32);
        fmd.write_str_field(&mut sl, 4, cfg.geom_col);
        fmd.write_stop();

        // bbox struct + 4 leaves
        if cfg.include_bbox_cols {
            let mut sl = 0i16;
            fmd.write_i32_field(&mut sl, 3, Repetition::Required as i32);
            fmd.write_str_field(&mut sl, 4, "bbox");
            fmd.write_i32_field(&mut sl, 5, 4);
            fmd.write_stop();
            for axis_name in ["xmin", "ymin", "xmax", "ymax"] {
                let mut sl = 0i16;
                fmd.write_i32_field(&mut sl, 1, PhysicalType::Double as i32);
                fmd.write_i32_field(&mut sl, 3, Repetition::Required as i32);
                fmd.write_str_field(&mut sl, 4, axis_name);
                fmd.write_stop();
            }
        }

        // property leaves
        for (cname, kind) in prop_cols {
            let mut sl = 0i16;
            match kind {
                TestColKind::Int32 { signed } => {
                    fmd.write_i32_field(&mut sl, 1, PhysicalType::Int32 as i32);
                    fmd.write_i32_field(&mut sl, 3, Repetition::Required as i32);
                    fmd.write_str_field(&mut sl, 4, cname);
                    if !signed {
                        fmd.write_i32_field(&mut sl, 6, 13); // UINT_32
                    }
                    fmd.write_field_hdr(&mut sl, 10, CompactType::Struct);
                    let mut ltl = 0i16;
                    fmd.write_field_hdr(&mut ltl, 10, CompactType::Struct);
                    let mut itl = 0i16;
                    fmd.write_field_hdr(&mut itl, 1, CompactType::Byte);
                    fmd.buf.push(32);
                    fmd.write_bool_field(&mut itl, 2, *signed);
                    fmd.write_stop();
                    fmd.write_stop();
                }
                TestColKind::Int64 { signed } => {
                    fmd.write_i32_field(&mut sl, 1, PhysicalType::Int64 as i32);
                    fmd.write_i32_field(&mut sl, 3, Repetition::Required as i32);
                    fmd.write_str_field(&mut sl, 4, cname);
                    if !signed {
                        fmd.write_i32_field(&mut sl, 6, 14); // UINT_64
                    }
                    fmd.write_field_hdr(&mut sl, 10, CompactType::Struct);
                    let mut ltl = 0i16;
                    fmd.write_field_hdr(&mut ltl, 10, CompactType::Struct);
                    let mut itl = 0i16;
                    fmd.write_field_hdr(&mut itl, 1, CompactType::Byte);
                    fmd.buf.push(64);
                    fmd.write_bool_field(&mut itl, 2, *signed);
                    fmd.write_stop();
                    fmd.write_stop();
                }
                TestColKind::Double => {
                    fmd.write_i32_field(&mut sl, 1, PhysicalType::Double as i32);
                    fmd.write_i32_field(&mut sl, 3, Repetition::Required as i32);
                    fmd.write_str_field(&mut sl, 4, cname);
                }
                TestColKind::Bool => {
                    fmd.write_i32_field(&mut sl, 1, PhysicalType::Boolean as i32);
                    fmd.write_i32_field(&mut sl, 3, Repetition::Required as i32);
                    fmd.write_str_field(&mut sl, 4, cname);
                }
                TestColKind::String => {
                    fmd.write_i32_field(&mut sl, 1, PhysicalType::ByteArray as i32);
                    fmd.write_i32_field(&mut sl, 3, Repetition::Required as i32);
                    fmd.write_str_field(&mut sl, 4, cname);
                    fmd.write_i32_field(&mut sl, 6, 0); // UTF8
                }
                TestColKind::Json => {
                    fmd.write_i32_field(&mut sl, 1, PhysicalType::ByteArray as i32);
                    fmd.write_i32_field(&mut sl, 3, Repetition::Required as i32);
                    fmd.write_str_field(&mut sl, 4, cname);
                    fmd.write_field_hdr(&mut sl, 10, CompactType::Struct);
                    let mut ltl = 0i16;
                    fmd.write_field_hdr(&mut ltl, 12, CompactType::Struct);
                    fmd.write_stop();
                    fmd.write_stop();
                }
                TestColKind::Uuid16 => {
                    fmd.write_i32_field(&mut sl, 1, PhysicalType::FixedLenByteArray as i32);
                    fmd.write_i32_field(&mut sl, 2, 16);
                    fmd.write_i32_field(&mut sl, 3, Repetition::Required as i32);
                    fmd.write_str_field(&mut sl, 4, cname);
                    fmd.write_field_hdr(&mut sl, 10, CompactType::Struct);
                    let mut ltl = 0i16;
                    fmd.write_field_hdr(&mut ltl, 14, CompactType::Struct);
                    fmd.write_stop();
                    fmd.write_stop();
                }
            }
            fmd.write_stop();
        }

        let total_rows: i64 = rg_metas.iter().map(|(_, nr)| *nr).sum();
        fmd.write_i64_field(&mut fl, 3, total_rows);

        // Leaf metadata list for paths & types
        let geom_path = [cfg.geom_col];
        let mut leaf_paths: Vec<(&[&str], PhysicalType)> =
            vec![(&geom_path, PhysicalType::ByteArray)];
        if cfg.include_bbox_cols {
            leaf_paths.push((&["bbox", "xmin"], PhysicalType::Double));
            leaf_paths.push((&["bbox", "ymin"], PhysicalType::Double));
            leaf_paths.push((&["bbox", "xmax"], PhysicalType::Double));
            leaf_paths.push((&["bbox", "ymax"], PhysicalType::Double));
        }
        let owned_prop_paths: Vec<(String, PhysicalType)> = prop_cols
            .iter()
            .map(|(n, k)| {
                let pt = match k {
                    TestColKind::Int32 { .. } => PhysicalType::Int32,
                    TestColKind::Int64 { .. } => PhysicalType::Int64,
                    TestColKind::Double => PhysicalType::Double,
                    TestColKind::Bool => PhysicalType::Boolean,
                    TestColKind::String | TestColKind::Json => PhysicalType::ByteArray,
                    TestColKind::Uuid16 => PhysicalType::FixedLenByteArray,
                };
                ((*n).to_string(), pt)
            })
            .collect();

        fmd.write_field_hdr(&mut fl, 4, CompactType::List);
        fmd.write_list_header(CompactType::Struct, rg_metas.len());
        for (chunks, nrows) in &rg_metas {
            let mut rl = 0i16;
            fmd.write_field_hdr(&mut rl, 1, CompactType::List);
            fmd.write_list_header(CompactType::Struct, chunks.len());
            for (ci, (data_off, comp_sz, dict_off, uncomp_sz, nvals, stats)) in chunks.iter().enumerate() {
                let (path_slice, ptype): (Vec<&str>, PhysicalType) = if ci < leaf_paths.len() {
                    (leaf_paths[ci].0.to_vec(), leaf_paths[ci].1)
                } else {
                    let pi = ci - leaf_paths.len();
                    (vec![owned_prop_paths[pi].0.as_str()], owned_prop_paths[pi].1)
                };
                let mut cc = 0i16;
                fmd.write_i64_field(&mut cc, 2, dict_off.unwrap_or(*data_off));
                fmd.write_field_hdr(&mut cc, 3, CompactType::Struct);
                let mut cm = 0i16;
                fmd.write_i32_field(&mut cm, 1, ptype as i32);
                fmd.write_field_hdr(&mut cm, 2, CompactType::List);
                fmd.write_list_header(CompactType::I32, 1);
                let enc = if dict_off.is_some() {
                    Encoding::RleDictionary
                } else {
                    Encoding::Plain
                };
                fmd.write_i32(enc as i32);
                fmd.write_field_hdr(&mut cm, 3, CompactType::List);
                fmd.write_list_header(CompactType::Binary, path_slice.len());
                for seg in path_slice {
                    fmd.write_binary(seg.as_bytes());
                }
                fmd.write_i32_field(&mut cm, 4, cfg.codec as i32);
                fmd.write_i64_field(&mut cm, 5, *nvals);
                fmd.write_i64_field(&mut cm, 6, *uncomp_sz);
                fmd.write_i64_field(&mut cm, 7, *comp_sz);
                fmd.write_i64_field(&mut cm, 9, *data_off);
                if let Some(doff) = dict_off {
                    fmd.write_i64_field(&mut cm, 11, *doff);
                }
                if let Some((min_b, max_b)) = stats {
                    fmd.write_field_hdr(&mut cm, 12, CompactType::Struct);
                    let mut st = 0i16;
                    fmd.write_binary_field(&mut st, 5, max_b);
                    fmd.write_binary_field(&mut st, 6, min_b);
                    if matches!(ptype, PhysicalType::Float | PhysicalType::Double) {
                        fmd.write_i64_field(&mut st, 9, 0);
                    }
                    fmd.write_stop();
                }
                fmd.write_stop();
                fmd.write_stop();
            }
            fmd.write_i64_field(&mut rl, 2, 64);
            fmd.write_i64_field(&mut rl, 3, *nrows);
            fmd.write_stop();
        }

        if let Some(ref geo) = cfg.geo_json {
            fmd.write_field_hdr(&mut fl, 5, CompactType::List);
            fmd.write_list_header(CompactType::Struct, 1);
            let mut kl = 0i16;
            fmd.write_str_field(&mut kl, 1, "geo");
            fmd.write_str_field(&mut kl, 2, geo);
            fmd.write_stop();
        }
        fmd.write_stop();

        let meta_bytes = fmd.buf;
        file.extend_from_slice(&meta_bytes);
        file.extend_from_slice(&(meta_bytes.len() as u32).to_le_bytes());
        file.extend_from_slice(PARQUET_MAGIC);
        (file, rg_spans)
    }
}

#[cfg(test)]
mod crs_state_tests {
    #[tokio::test]
    async fn zone_source_preserves_default_unknown_and_declared_geoparquet_crs_states() {
        use cogzilla_io::{IoError, MemoryByteStore};
        use cogzilla_parquet::GeoCrsState;
        use cogzilla_parquet::writer::{
            GeoParquetV11Spec, ParquetWriterOptions, WriteColumn, WriteColumnData, encode_wkb_point,
            write_geoparquet,
        };
        use crate::zones::{ZoneCrsInfo, ZoneSource};

        let make_file = |crs: Option<serde_json::Value>| {
            let cols = [WriteColumn::required(
                "geometry",
                WriteColumnData::Binary(vec![Some(encode_wkb_point(1.0, 2.0))]),
            )];
            let geo = GeoParquetV11Spec {
                geometry_types: vec!["Point".into()],
                bbox_column: None,
                crs,
                ..GeoParquetV11Spec::default()
            };
            write_geoparquet(&cols, &geo, ParquetWriterOptions::default()).unwrap()
        };

        let store = MemoryByteStore::new();
        store.insert("mem://default.parquet", make_file(None));
        store.insert(
            "mem://unknown.parquet",
            make_file(Some(serde_json::Value::Null)),
        );
        store.insert(
            "mem://crs84.parquet",
            make_file(Some(serde_json::json!({
                "type": "GeographicCRS",
                "name": "WGS 84 (CRS84)",
                "id": { "authority": "OGC", "code": "CRS84" }
            }))),
        );
        store.insert(
            "mem://utm10n.parquet",
            make_file(Some(serde_json::json!({
                "type": "ProjectedCRS",
                "name": "WGS 84 / UTM zone 10N",
                "id": { "authority": "EPSG", "code": 32610 }
            }))),
        );
        store.insert(
            "mem://invalid.parquet",
            make_file(Some(serde_json::json!(4326))),
        );

        let src_default = ZoneSource::open_with_store(store.clone(), "mem://default.parquet", 0)
            .await
            .unwrap();
        assert!(matches!(
            src_default.crs_info(),
            Some(ZoneCrsInfo::GeoParquet(GeoCrsState::DefaultCrs84))
        ));

        let src_unknown = ZoneSource::open_with_store(store.clone(), "mem://unknown.parquet", 0)
            .await
            .unwrap();
        assert!(matches!(
            src_unknown.crs_info(),
            Some(ZoneCrsInfo::GeoParquet(GeoCrsState::Unknown))
        ));

        let src_crs84 = ZoneSource::open_with_store(store.clone(), "mem://crs84.parquet", 0)
            .await
            .unwrap();
        assert!(matches!(
            src_crs84.crs_info(),
            Some(ZoneCrsInfo::GeoParquet(GeoCrsState::Declared(ref crs))) if crs.is_wgs84()
        ));

        let src_utm = ZoneSource::open_with_store(store.clone(), "mem://utm10n.parquet", 0)
            .await
            .unwrap();
        assert!(matches!(
            src_utm.crs_info(),
            Some(ZoneCrsInfo::GeoParquet(GeoCrsState::Declared(ref crs)))
                if !crs.is_wgs84() && crs.code == Some(32610)
        ));

        let err_invalid = ZoneSource::open_with_store(store, "mem://invalid.parquet", 0)
            .await
            .expect_err("invalid numeric GeoParquet crs must fail on open");
        assert!(
            matches!(err_invalid, IoError::InvalidZone(_)),
            "expected InvalidZone, got {err_invalid:?}"
        );
    }
}

#[cfg(test)]
mod pruning_evidence_tests {
    use super::*;
    use cogzilla_io::MemoryByteStore;
    use cogzilla_parquet::compact::{CompactType, CompactWriter};
    use cogzilla_parquet::writer::{
        GeoParquetV11Spec, ParquetWriterOptions, WriteColumn, WriteColumnData, encode_wkb_point,
        write_geoparquet,
    };
    use cogzilla_parquet::{CompressionCodec, Encoding, Repetition};

    fn encode_wkb_rect(bb: [f64; 4]) -> Vec<u8> {
        let [x0, y0, x1, y1] = bb;
        let ring = [[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]];
        let mut b = Vec::with_capacity(13 + ring.len() * 16);
        b.push(1u8);
        b.extend_from_slice(&3u32.to_le_bytes());
        b.extend_from_slice(&1u32.to_le_bytes());
        b.extend_from_slice(&(ring.len() as u32).to_le_bytes());
        for [x, y] in ring {
            b.extend_from_slice(&x.to_le_bytes());
            b.extend_from_slice(&y.to_le_bytes());
        }
        b
    }

    /// Build a custom GeoParquet file with per-row-group control over whether bbox stats are
    /// emitted, and optional `column_orders` (all `Undefined` when `undefined_column_orders = true`).
    fn build_custom_zonal_geoparquet(
        rows_per_rg: &[([f64; 4], [f64; 4], &str, bool)], // (bbox_col_val, geom_bb, id, emit_bbox_stats)
        undefined_column_orders: bool,
    ) -> Vec<u8> {
        let mut file = Vec::from(*PARQUET_MAGIC);
        struct ChunkMeta {
            pt: PhysicalType,
            path: Vec<&'static str>,
            off: i64,
            uncomp: usize,
            comp: usize,
            min_max: Option<(Vec<u8>, Vec<u8>)>,
        }
        let mut all_rgs = Vec::new();
        for &(bbox_val, geom_bb, id, emit_stats) in rows_per_rg {
            let mut chunks = Vec::new();
            // 0: geometry
            let wkb = encode_wkb_rect(geom_bb);
            let mut graw = Vec::with_capacity(4 + wkb.len());
            graw.extend_from_slice(&(wkb.len() as u32).to_le_bytes());
            graw.extend_from_slice(&wkb);
            let goff = file.len() as i64;
            let (gpg, gu, gc) = cogzilla_parquet::writer::wrap_data_page_v1(
                graw.len(),
                &graw,
                1,
                Encoding::Plain,
            );
            file.extend_from_slice(&gpg);
            chunks.push(ChunkMeta {
                pt: PhysicalType::ByteArray,
                path: vec!["geometry"],
                off: goff,
                uncomp: gu,
                comp: gc,
                min_max: None,
            });
            // 1..=4: bbox.{xmin, ymin, xmax, ymax}
            for (name, v) in [
                ("xmin", bbox_val[0]),
                ("ymin", bbox_val[1]),
                ("xmax", bbox_val[2]),
                ("ymax", bbox_val[3]),
            ] {
                let raw = v.to_le_bytes();
                let off = file.len() as i64;
                let (pg, u, c) = cogzilla_parquet::writer::wrap_data_page_v1(
                    raw.len(),
                    &raw,
                    1,
                    Encoding::Plain,
                );
                file.extend_from_slice(&pg);
                chunks.push(ChunkMeta {
                    pt: PhysicalType::Double,
                    path: vec!["bbox", name],
                    off,
                    uncomp: u,
                    comp: c,
                    min_max: emit_stats.then(|| (raw.to_vec(), raw.to_vec())),
                });
            }
            // 5: id
            let mut iraw = Vec::with_capacity(4 + id.len());
            iraw.extend_from_slice(&(id.len() as u32).to_le_bytes());
            iraw.extend_from_slice(id.as_bytes());
            let ioff = file.len() as i64;
            let (ipg, iu, ic) = cogzilla_parquet::writer::wrap_data_page_v1(
                iraw.len(),
                &iraw,
                1,
                Encoding::Plain,
            );
            file.extend_from_slice(&ipg);
            chunks.push(ChunkMeta {
                pt: PhysicalType::ByteArray,
                path: vec!["id"],
                off: ioff,
                uncomp: iu,
                comp: ic,
                min_max: None,
            });
            all_rgs.push(chunks);
        }

        let mut fmd = CompactWriter::new();
        let mut fl = 0i16;
        fmd.write_i32_field(&mut fl, 1, 2);
        fmd.write_field_hdr(&mut fl, 2, CompactType::List);
        // root(3: geometry, bbox, id), geometry, bbox(4), xmin, ymin, xmax, ymax, id -> 8 elements
        fmd.write_list_header(CompactType::Struct, 8);
        let write_group = |w: &mut CompactWriter, name: &str, kids: i32| {
            let mut l = 0i16;
            w.write_i32_field(&mut l, 3, Repetition::Required as i32);
            w.write_str_field(&mut l, 4, name);
            w.write_i32_field(&mut l, 5, kids);
            w.write_stop();
        };
        let write_leaf = |w: &mut CompactWriter, name: &str, pt: PhysicalType| {
            let mut l = 0i16;
            w.write_i32_field(&mut l, 1, pt as i32);
            w.write_i32_field(&mut l, 3, Repetition::Required as i32);
            w.write_str_field(&mut l, 4, name);
            w.write_stop();
        };
        write_group(&mut fmd, "schema", 3);
        write_leaf(&mut fmd, "geometry", PhysicalType::ByteArray);
        write_group(&mut fmd, "bbox", 4);
        write_leaf(&mut fmd, "xmin", PhysicalType::Double);
        write_leaf(&mut fmd, "ymin", PhysicalType::Double);
        write_leaf(&mut fmd, "xmax", PhysicalType::Double);
        write_leaf(&mut fmd, "ymax", PhysicalType::Double);
        write_leaf(&mut fmd, "id", PhysicalType::ByteArray);

        fmd.write_i64_field(&mut fl, 3, rows_per_rg.len() as i64);
        fmd.write_field_hdr(&mut fl, 4, CompactType::List);
        fmd.write_list_header(CompactType::Struct, all_rgs.len());
        for rg_chunks in &all_rgs {
            let mut rl = 0i16;
            fmd.write_field_hdr(&mut rl, 1, CompactType::List);
            fmd.write_list_header(CompactType::Struct, rg_chunks.len());
            for ch in rg_chunks {
                let mut cc = 0i16;
                fmd.write_i64_field(&mut cc, 2, ch.off);
                fmd.write_field_hdr(&mut cc, 3, CompactType::Struct);
                let mut cm = 0i16;
                fmd.write_i32_field(&mut cm, 1, ch.pt as i32);
                fmd.write_field_hdr(&mut cm, 2, CompactType::List);
                fmd.write_list_header(CompactType::I32, 1);
                fmd.write_i32(Encoding::Plain as i32);
                fmd.write_field_hdr(&mut cm, 3, CompactType::List);
                fmd.write_list_header(CompactType::Binary, ch.path.len());
                for seg in &ch.path {
                    fmd.write_binary(seg.as_bytes());
                }
                fmd.write_i32_field(&mut cm, 4, CompressionCodec::Uncompressed as i32);
                fmd.write_i64_field(&mut cm, 5, 1);
                fmd.write_i64_field(&mut cm, 6, ch.uncomp as i64);
                fmd.write_i64_field(&mut cm, 7, ch.comp as i64);
                fmd.write_i64_field(&mut cm, 9, ch.off);
                if let Some((mn, mx)) = &ch.min_max {
                    fmd.write_field_hdr(&mut cm, 12, CompactType::Struct);
                    let mut st = 0i16;
                    fmd.write_i64_field(&mut st, 3, 0);
                    fmd.write_binary_field(&mut st, 5, mx);
                    fmd.write_binary_field(&mut st, 6, mn);
                    if matches!(ch.pt, PhysicalType::Float | PhysicalType::Double) {
                        fmd.write_i64_field(&mut st, 9, 0);
                    }
                    fmd.write_stop();
                }
                fmd.write_stop();
                fmd.write_stop();
            }
            fmd.write_i64_field(&mut rl, 2, 128);
            fmd.write_i64_field(&mut rl, 3, 1);
            fmd.write_stop();
        }

        // GeoParquet metadata intentionally omits file-level "bbox"
        let geo_json = serde_json::json!({
            "version": "1.1.0",
            "primary_column": "geometry",
            "columns": {
                "geometry": {
                    "encoding": "WKB",
                    "geometry_types": ["Polygon"]
                }
            }
        });
        fmd.write_field_hdr(&mut fl, 5, CompactType::List);
        fmd.write_list_header(CompactType::Struct, 1);
        let mut kl = 0i16;
        fmd.write_str_field(&mut kl, 1, "geo");
        fmd.write_str_field(&mut kl, 2, &geo_json.to_string());
        fmd.write_stop();

        if undefined_column_orders {
            // Field 7: column_orders (list<ColumnOrder>), 6 leaves -> empty union structs = Undefined
            fmd.write_field_hdr(&mut fl, 7, CompactType::List);
            fmd.write_list_header(CompactType::Struct, 6);
            for _ in 0..6 {
                fmd.write_stop();
            }
        }
        fmd.write_stop();

        file.extend_from_slice(&fmd.buf);
        file.extend_from_slice(&(fmd.buf.len() as u32).to_le_bytes());
        file.extend_from_slice(PARQUET_MAGIC);
        file
    }

    async fn drain_ids(mut stream: GeoparquetFeatureStream<MemoryByteStore>) -> Vec<String> {
        let mut ids = Vec::new();
        while let Some(batch) = stream.next_batch().await.unwrap() {
            for f in batch {
                if let Some(ZoneValue::String(s)) = f.id {
                    ids.push(s);
                }
            }
        }
        ids
    }

    #[tokio::test]
    async fn zonal_unknown_rg_stats_agrees_with_unpruned_scan_1697() {
        let bytes = build_custom_zonal_geoparquet(
            &[
                ([100.0, 10.0, 110.0, 20.0], [100.0, 10.0, 110.0, 20.0], "far", true),
                ([-1.0, -1.0, 1.0, 1.0], [-1.0, -1.0, 1.0, 1.0], "hit", false),
            ],
            false,
        );
        let store = MemoryByteStore::new();
        store.insert("mem://zonal_partial.parquet", bytes);

        let src = GeoparquetZoneSource::open_with_store(
            store.clone(),
            "mem://zonal_partial.parquet",
            0,
        )
        .await
        .unwrap();
        assert_eq!(src.file_bbox(), None);
        assert_eq!(src.file_bounds_evidence(), SpatialBoundEvidence::Unknown);

        let pruned_ids = drain_ids(
            src.prepare_query(Some([-5.0, -5.0, 5.0, 5.0]), Some("id"), None, 100)
                .await
                .unwrap(),
        )
        .await;
        assert_eq!(pruned_ids, vec!["hit".to_string()]);

        let src_all = GeoparquetZoneSource::open_with_store(
            store,
            "mem://zonal_partial.parquet",
            0,
        )
        .await
        .unwrap();
        let all_ids = drain_ids(
            src_all
                .prepare_query(None, Some("id"), None, 100)
                .await
                .unwrap(),
        )
        .await;
        assert_eq!(all_ids, vec!["far".to_string(), "hit".to_string()]);
    }

    #[tokio::test]
    async fn zonal_null_bbox_row_with_valid_wkb_is_not_pruned_1697() {
        let cols = [
            WriteColumn::required(
                "id",
                WriteColumnData::Utf8(vec![Some("outside".into()), Some("null_bbox_hit".into())]),
            ),
            WriteColumn::optional("xmin", WriteColumnData::Float64(vec![Some(100.0), None])),
            WriteColumn::optional("ymin", WriteColumnData::Float64(vec![Some(10.0), None])),
            WriteColumn::optional("xmax", WriteColumnData::Float64(vec![Some(110.0), None])),
            WriteColumn::optional("ymax", WriteColumnData::Float64(vec![Some(20.0), None])),
            WriteColumn::required(
                "geometry",
                WriteColumnData::Binary(vec![
                    Some(encode_wkb_point(105.0, 15.0)),
                    Some(encode_wkb_point(0.0, 0.0)),
                ]),
            ),
        ];
        let geo = GeoParquetV11Spec {
            geometry_types: vec!["Point".into()],
            bbox: None,
            bbox_column: None,
            ..GeoParquetV11Spec::default()
        };
        let bytes = write_geoparquet(&cols, &geo, ParquetWriterOptions::default()).unwrap();
        let store = MemoryByteStore::new();
        store.insert("mem://zonal_null_bbox.parquet", bytes);

        let src = GeoparquetZoneSource::open_with_store(store, "mem://zonal_null_bbox.parquet", 0)
            .await
            .unwrap();
        assert_eq!(src.file_bounds_evidence(), SpatialBoundEvidence::Unknown);
        let ids = drain_ids(
            src.prepare_query(Some([-5.0, -5.0, 5.0, 5.0]), Some("id"), None, 100)
                .await
                .unwrap(),
        )
        .await;
        assert_eq!(ids, vec!["null_bbox_hit".to_string()]);
    }

    #[tokio::test]
    async fn zonal_respects_undefined_column_order_for_bbox_stats_1697() {
        // Bbox stats claim [100, 10, 110, 20] (outside query), but FileMetaData.column_orders
        // marks every column as ColumnOrder::Undefined, so the stats MUST NOT be trusted to prune.
        let bytes = build_custom_zonal_geoparquet(
            &[([100.0, 10.0, 110.0, 20.0], [100.0, 10.0, 110.0, 20.0], "r0", true)],
            true,
        );
        let store = MemoryByteStore::new();
        store.insert("mem://zonal_undef_order.parquet", bytes);

        let src =
            GeoparquetZoneSource::open_with_store(store, "mem://zonal_undef_order.parquet", 0)
                .await
                .unwrap();
        assert_eq!(src.file_bbox(), None);
        assert_eq!(src.file_bounds_evidence(), SpatialBoundEvidence::Unknown);
        let stream = src
            .prepare_query(Some([-5.0, -5.0, 5.0, 5.0]), Some("id"), None, 100)
            .await
            .unwrap();
        // RG0 must NOT have been pruned by footer stats (matched_count_hint is None, not Some(0)).
        assert_eq!(stream.matched_count_hint(), None);
    }

    #[derive(Clone)]
    struct VersionedZoneStore {
        objects: std::sync::Arc<std::sync::RwLock<HashMap<String, (Bytes, String)>>>,
    }

    impl VersionedZoneStore {
        fn new() -> Self {
            Self {
                objects: std::sync::Arc::new(std::sync::RwLock::new(HashMap::new())),
            }
        }

        fn insert(&self, uri: impl Into<String>, bytes: impl Into<Bytes>, etag: &str) {
            self.objects
                .write()
                .unwrap()
                .insert(uri.into(), (bytes.into(), etag.to_string()));
        }
    }

    impl ByteStore for VersionedZoneStore {
        fn get_range(
            &self,
            uri: &str,
            offset: u64,
            len: u64,
        ) -> impl std::future::Future<Output = Result<cogzilla_io::RangeResponse, IoError>>
        + cogzilla_io::MaybeSend {
            let objects = std::sync::Arc::clone(&self.objects);
            let uri_owned = uri.to_string();
            async move {
                let guard = objects.read().unwrap();
                let Some((data, etag)) = guard.get(&uri_owned) else {
                    return Err(IoError::HttpStatus {
                        status: 404,
                        url: uri_owned,
                    });
                };
                let total = data.len() as u64;
                let s = usize::try_from(offset).unwrap_or(usize::MAX).min(data.len());
                let e = usize::try_from(offset.saturating_add(len))
                    .unwrap_or(usize::MAX)
                    .min(data.len());
                let slice = if s < e { data.slice(s..e) } else { Bytes::new() };
                Ok(cogzilla_io::RangeResponse {
                    bytes: slice,
                    etag: Some(etag.clone()),
                    last_modified: None,
                    total_size: Some(total),
                })
            }
        }

        fn get_suffix(
            &self,
            uri: &str,
            suffix_len: u64,
        ) -> impl std::future::Future<Output = Result<Option<cogzilla_io::RangeResponse>, IoError>>
        + cogzilla_io::MaybeSend {
            let objects = std::sync::Arc::clone(&self.objects);
            let uri_owned = uri.to_string();
            async move {
                let guard = objects.read().unwrap();
                let Some((data, etag)) = guard.get(&uri_owned) else {
                    return Err(IoError::HttpStatus {
                        status: 404,
                        url: uri_owned,
                    });
                };
                let total = data.len() as u64;
                let n = usize::try_from(suffix_len)
                    .unwrap_or(usize::MAX)
                    .min(data.len());
                let slice = data.slice(data.len() - n..);
                Ok(Some(cogzilla_io::RangeResponse {
                    bytes: slice,
                    etag: Some(etag.clone()),
                    last_modified: None,
                    total_size: Some(total),
                }))
            }
        }

        fn get_size(
            &self,
            uri: &str,
        ) -> impl std::future::Future<Output = Result<Option<u64>, IoError>> + cogzilla_io::MaybeSend
        {
            let objects = std::sync::Arc::clone(&self.objects);
            let uri_owned = uri.to_string();
            async move {
                Ok(objects
                    .read()
                    .unwrap()
                    .get(&uri_owned)
                    .map(|(b, _)| b.len() as u64))
            }
        }

        fn get_bytes_capped(
            &self,
            uri: &str,
            max_bytes: usize,
        ) -> impl std::future::Future<Output = Result<Bytes, IoError>> + cogzilla_io::MaybeSend {
            let objects = std::sync::Arc::clone(&self.objects);
            let uri_owned = uri.to_string();
            async move {
                let guard = objects.read().unwrap();
                let Some((data, _)) = guard.get(&uri_owned) else {
                    return Err(IoError::HttpStatus {
                        status: 404,
                        url: uri_owned,
                    });
                };
                if data.len() > max_bytes {
                    return Err(IoError::ResponseTooLarge {
                        limit: max_bytes,
                        actual: Some(data.len() as u64),
                    });
                }
                Ok(data.clone())
            }
        }
    }

    fn build_two_rg_large_zonal_geoparquet(
        bbox_rg0: [f64; 4],
        bbox_rg1: [f64; 4],
        id0: &str,
        id1: &str,
        pad_byte: u8,
    ) -> Vec<u8> {
        // Two row groups (1 row per RG), each with a 96 KiB uncompressed pad column so BOTH
        // row groups' geometry/id/bbox columns sit well before `file_size - 64 KiB`.
        let pad0 = vec![pad_byte; 96 * 1024];
        let pad1 = vec![pad_byte; 96 * 1024];
        let cols = [
            WriteColumn::required(
                "id",
                WriteColumnData::Utf8(vec![Some(id0.to_string()), Some(id1.to_string())]),
            ),
            WriteColumn::required(
                "bbox",
                WriteColumnData::BboxStruct(vec![bbox_rg0, bbox_rg1]),
            ),
            WriteColumn::required(
                "geometry",
                WriteColumnData::Binary(vec![
                    Some(encode_wkb_point(
                        0.5 * (bbox_rg0[0] + bbox_rg0[2]),
                        0.5 * (bbox_rg0[1] + bbox_rg0[3]),
                    )),
                    Some(encode_wkb_point(
                        0.5 * (bbox_rg1[0] + bbox_rg1[2]),
                        0.5 * (bbox_rg1[1] + bbox_rg1[3]),
                    )),
                ]),
            ),
            WriteColumn::required("pad", WriteColumnData::Binary(vec![Some(pad0), Some(pad1)])),
        ];
        let file_bbox = [
            bbox_rg0[0].min(bbox_rg1[0]),
            bbox_rg0[1].min(bbox_rg1[1]),
            bbox_rg0[2].max(bbox_rg1[2]),
            bbox_rg0[3].max(bbox_rg1[3]),
        ];
        let geo = GeoParquetV11Spec {
            geometry_types: vec!["Point".into()],
            bbox: Some(file_bbox),
            ..GeoParquetV11Spec::default()
        };
        let opts = ParquetWriterOptions {
            compression: cogzilla_parquet::CompressionCodec::Uncompressed,
            row_group_size: 1,
            ..ParquetWriterOptions::default()
        };
        write_geoparquet(&cols, &geo, opts).unwrap()
    }

    #[tokio::test]
    async fn zonal_revision_pinning_surfaces_source_changed_on_equal_size_and_moved_bounds_1701() {
        let uri = "https://zones.example/zones.parquet";
        let bytes_a = build_two_rg_large_zonal_geoparquet(
            [0.0, 0.0, 5.0, 5.0],
            [5.0, 5.0, 10.0, 10.0],
            "rev-a-0",
            "rev-a-1",
            b'A',
        );
        let bytes_b_equal = build_two_rg_large_zonal_geoparquet(
            [0.0, 0.0, 5.0, 5.0],
            [5.0, 5.0, 10.0, 10.0],
            "rev-b-0",
            "rev-b-1",
            b'B',
        );
        let bytes_b_moved = build_two_rg_large_zonal_geoparquet(
            [50.0, 50.0, 55.0, 55.0],
            [55.0, 55.0, 60.0, 60.0],
            "rev-c-0",
            "rev-c-1",
            b'C',
        );

        assert_eq!(bytes_a.len(), bytes_b_equal.len());
        assert!(bytes_a.len() > SPECULATIVE_FOOTER_BYTES as usize + 65536);

        let store = VersionedZoneStore::new();

        // Case 1: Mid-stream mutation after yielding RG 0 from revision A -> next_batch() on RG 1
        // must surface SourceChanged rather than splicing A's RG 0 with B's RG 1.
        store.insert(uri, bytes_a.clone(), "\"etag-a\"");
        let src = GeoparquetZoneSource::open_with_store(store.clone(), uri, 0)
            .await
            .unwrap();
        let mut stream = src
            .prepare_query(Some([0.0, 0.0, 10.0, 10.0]), Some("id"), None, 100)
            .await
            .unwrap();
        let batch0 = stream.next_batch().await.unwrap().expect("RG 0 yields batch");
        assert_eq!(batch0.len(), 1);
        assert_eq!(batch0[0].id, Some(ZoneValue::String("rev-a-0".into())));

        store.insert(uri, bytes_b_equal.clone(), "\"etag-b\"");
        let err = stream
            .next_batch()
            .await
            .expect_err("mid-stream equal-sized replacement must surface SourceChanged");
        assert!(
            matches!(err.root(), IoError::SourceChanged { .. }),
            "expected SourceChanged, got {err:?}"
        );

        // Case 2: Pause immediately after opening A, replace with equal-sized B -> first read
        // outside cached tail surfaces SourceChanged.
        store.insert(uri, bytes_a.clone(), "\"etag-a2\"");
        let src2 = GeoparquetZoneSource::open_with_store(store.clone(), uri, 0)
            .await
            .unwrap();
        let mut stream2 = src2
            .prepare_query(Some([0.0, 0.0, 10.0, 10.0]), Some("id"), None, 100)
            .await
            .unwrap();
        store.insert(uri, bytes_b_equal, "\"etag-b2\"");
        let err2 = stream2
            .next_batch()
            .await
            .expect_err("post-open equal-sized replacement must surface SourceChanged");
        assert!(
            matches!(err2.root(), IoError::SourceChanged { .. }),
            "expected SourceChanged, got {err2:?}"
        );

        // Case 3: Pause after opening A, replace with B whose bounds moved outside A's bounds ->
        // resuming read outside cached tail surfaces SourceChanged.
        store.insert(uri, bytes_a, "\"etag-a3\"");
        let src3 = GeoparquetZoneSource::open_with_store(store.clone(), uri, 0)
            .await
            .unwrap();
        let mut stream3 = src3
            .prepare_query(Some([0.0, 0.0, 10.0, 10.0]), Some("id"), None, 100)
            .await
            .unwrap();
        store.insert(uri, bytes_b_moved, "\"etag-c\"");
        let err3 = stream3
            .next_batch()
            .await
            .expect_err("post-open moved-bounds replacement must surface SourceChanged");
        assert!(
            matches!(err3.root(), IoError::SourceChanged { .. }),
            "expected SourceChanged, got {err3:?}"
        );
    }

    #[test]
    fn wkb_rejects_mixed_srid_in_geometry_collection_1706() {
        let pt = ZoneGeometry::Point([10.5, -45.25]);
        let child_3857 = super::test_parquet_builder::encode_wkb(&pt, true, Some(3857));
        let child_4326 = super::test_parquet_builder::encode_wkb(&pt, true, Some(4326));

        // Mixed SRIDs across children inside a GeometryCollection -> explicit error.
        let mut mixed_gc = Vec::new();
        mixed_gc.push(1u8); // NDR
        mixed_gc.extend_from_slice(&7u32.to_le_bytes()); // GeometryCollection (no outer SRID)
        mixed_gc.extend_from_slice(&2u32.to_le_bytes()); // 2 children
        mixed_gc.extend_from_slice(&child_3857);
        mixed_gc.extend_from_slice(&child_4326);
        let err = wkb_to_zone_geometry(&mixed_gc)
            .expect_err("mixed EWKB SRIDs in GeometryCollection must error");
        assert!(
            err.to_string().contains("mixed EWKB SRID"),
            "unexpected error: {err}"
        );

        // Outer SRID conflicting with a child SRID -> explicit error.
        let mut outer_conflict = Vec::new();
        outer_conflict.push(1u8);
        outer_conflict.extend_from_slice(&(7u32 | 0x2000_0000).to_le_bytes());
        outer_conflict.extend_from_slice(&3857u32.to_le_bytes());
        outer_conflict.extend_from_slice(&1u32.to_le_bytes());
        outer_conflict.extend_from_slice(&child_4326);
        let err2 = wkb_to_zone_geometry(&outer_conflict)
            .expect_err("outer/child EWKB SRID conflict must error");
        assert!(
            err2.to_string().contains("mixed EWKB SRID"),
            "unexpected error: {err2}"
        );

        // Matching EWKB SRIDs across outer container and children succeed.
        let mut consistent_gc = Vec::new();
        consistent_gc.push(1u8);
        consistent_gc.extend_from_slice(&(7u32 | 0x2000_0000).to_le_bytes());
        consistent_gc.extend_from_slice(&3857u32.to_le_bytes());
        consistent_gc.extend_from_slice(&1u32.to_le_bytes());
        consistent_gc.extend_from_slice(&child_3857);
        let (_, consistent_srid) = wkb_to_zone_geometry(&consistent_gc).unwrap();
        assert_eq!(consistent_srid, Some(3857));
    }

    #[tokio::test]
    async fn plain_parquet_defers_bbox_filter_for_embedded_ewkb_projected_srid_1706() {
        use super::test_parquet_builder::{
            GeoParquetBuildConfig, RowSpec, TestColKind, build_geoparquet, encode_wkb,
        };
        use cogzilla_io::MemoryByteStore;
        use std::sync::Arc;

        // EPSG:3857 and EPSG:900913 polygons in metre coordinates inside a plain Parquet file
        // with NO GeoParquet `"geo"` metadata and NO bbox columns.
        let poly = ZoneGeometry::Polygon(vec![vec![
            [1_002_000.0, 2_002_000.0],
            [1_014_000.0, 2_002_000.0],
            [1_014_000.0, 2_014_000.0],
            [1_002_000.0, 2_014_000.0],
            [1_002_000.0, 2_002_000.0],
        ]]);
        for srid in [3857u32, 900913u32] {
            let wkb = encode_wkb(&poly, true, Some(srid));
            let mut props = BTreeMap::new();
            props.insert("cls".to_string(), ZoneValue::Int(7));
            let row = RowSpec {
                wkb,
                bbox: None,
                props,
            };
            let cfg = GeoParquetBuildConfig {
                geom_col: "geometry",
                geo_json: None,
                include_bbox_cols: false,
                codec: CompressionCodec::Uncompressed,
                use_dict_v2_for_geom: false,
                pad_between_row_groups: 0,
            };
            let (bytes, _) = build_geoparquet(
                &[vec![row]],
                &[("cls", TestColKind::Int32 { signed: true })],
                &cfg,
            );
            let store = Arc::new(MemoryByteStore::new());
            store.insert("mem://plain_ewkb.parquet", bytes);

            let src = GeoparquetZoneSource::open_with_store(store, "mem://plain_ewkb.parquet", 0)
                .await
                .unwrap();
            assert!(src.geo_crs_state().is_none());

            // Passing a WGS84 degree query_bbox must NOT discard the projected EWKB row.
            let mut stream = src
                .prepare_query(Some([8.9, 17.6, 9.2, 17.9]), None, Some(&["cls".into()]), 100)
                .await
                .unwrap();
            let batch = stream
                .next_batch()
                .await
                .unwrap()
                .expect("projected EWKB row in plain Parquet must not be discarded");
            assert_eq!(batch.len(), 1);
            assert_eq!(batch[0].srid, Some(srid));
            assert_eq!(batch[0].properties.get("cls"), Some(&ZoneValue::Int(7)));
        }
    }
}

#[cfg(test)]
mod wkb_parsing_tests {
    use super::*;

    fn raw_point_le(x: f64, y: f64) -> Vec<u8> {
        let mut buf = Vec::with_capacity(21);
        buf.push(1u8); // NDR (little-endian)
        buf.extend_from_slice(&1u32.to_le_bytes()); // Point
        buf.extend_from_slice(&x.to_le_bytes());
        buf.extend_from_slice(&y.to_le_bytes());
        buf
    }

    fn raw_linestring_le(pts: &[[f64; 2]]) -> Vec<u8> {
        let mut buf = Vec::with_capacity(9 + pts.len() * 16);
        buf.push(1u8);
        buf.extend_from_slice(&2u32.to_le_bytes());
        buf.extend_from_slice(&(pts.len() as u32).to_le_bytes());
        for [x, y] in pts {
            buf.extend_from_slice(&x.to_le_bytes());
            buf.extend_from_slice(&y.to_le_bytes());
        }
        buf
    }

    fn raw_polygon_le(rings: &[&[[f64; 2]]]) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.push(1u8);
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&(rings.len() as u32).to_le_bytes());
        for ring in rings {
            buf.extend_from_slice(&(ring.len() as u32).to_le_bytes());
            for [x, y] in *ring {
                buf.extend_from_slice(&x.to_le_bytes());
                buf.extend_from_slice(&y.to_le_bytes());
            }
        }
        buf
    }

    #[test]
    fn wkb_decodes_little_endian_point() {
        let wkb = raw_point_le(-122.4194, 37.7749);
        let (geom, srid) = wkb_to_zone_geometry(&wkb).unwrap();
        assert_eq!(geom, ZoneGeometry::Point([-122.4194, 37.7749]));
        assert_eq!(srid, None);
    }

    #[test]
    fn wkb_decodes_big_endian_point() {
        let mut wkb = Vec::with_capacity(21);
        wkb.push(0u8); // XDR (big-endian)
        wkb.extend_from_slice(&1u32.to_be_bytes());
        wkb.extend_from_slice(&13.4050f64.to_be_bytes());
        wkb.extend_from_slice(&52.5200f64.to_be_bytes());

        let (geom, srid) = wkb_to_zone_geometry(&wkb).unwrap();
        assert_eq!(geom, ZoneGeometry::Point([13.4050, 52.5200]));
        assert_eq!(srid, None);
    }

    #[test]
    fn wkb_decodes_nan_point_as_null() {
        let wkb = raw_point_le(f64::NAN, f64::NAN);
        let (geom, srid) = wkb_to_zone_geometry(&wkb).unwrap();
        assert_eq!(geom, ZoneGeometry::Null);
        assert_eq!(srid, None);
    }

    #[test]
    fn wkb_decodes_linestring() {
        let coords = [[0.0, 0.0], [1.5, 2.5], [3.0, -1.0]];
        let wkb = raw_linestring_le(&coords);
        let (geom, srid) = wkb_to_zone_geometry(&wkb).unwrap();
        assert_eq!(geom, ZoneGeometry::LineString(coords.to_vec()));
        assert_eq!(srid, None);
    }

    #[test]
    fn wkb_decodes_empty_linestring_as_null() {
        let wkb = raw_linestring_le(&[]);
        let (geom, srid) = wkb_to_zone_geometry(&wkb).unwrap();
        assert_eq!(geom, ZoneGeometry::Null);
        assert_eq!(srid, None);
    }

    #[test]
    fn wkb_decodes_polygon_with_hole() {
        let outer = [[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0], [0.0, 0.0]];
        let hole = [[2.0, 2.0], [2.0, 4.0], [4.0, 4.0], [4.0, 2.0], [2.0, 2.0]];
        let wkb = raw_polygon_le(&[&outer, &hole]);

        let (geom, srid) = wkb_to_zone_geometry(&wkb).unwrap();
        assert_eq!(
            geom,
            ZoneGeometry::Polygon(vec![outer.to_vec(), hole.to_vec()])
        );
        assert_eq!(srid, None);
    }

    #[test]
    fn wkb_decodes_empty_polygon_as_null() {
        let wkb = raw_polygon_le(&[]);
        let (geom, srid) = wkb_to_zone_geometry(&wkb).unwrap();
        assert_eq!(geom, ZoneGeometry::Null);
        assert_eq!(srid, None);
    }

    #[test]
    fn wkb_decodes_multipoint() {
        let mut wkb = Vec::new();
        wkb.push(1u8);
        wkb.extend_from_slice(&4u32.to_le_bytes()); // MultiPoint
        wkb.extend_from_slice(&2u32.to_le_bytes());
        wkb.extend_from_slice(&raw_point_le(1.0, 2.0));
        wkb.extend_from_slice(&raw_point_le(3.0, 4.0));

        let (geom, srid) = wkb_to_zone_geometry(&wkb).unwrap();
        assert_eq!(geom, ZoneGeometry::MultiPoint(vec![[1.0, 2.0], [3.0, 4.0]]));
        assert_eq!(srid, None);
    }

    #[test]
    fn wkb_decodes_multilinestring() {
        let l1 = [[0.0, 0.0], [1.0, 1.0]];
        let l2 = [[2.0, 2.0], [3.0, 4.0]];
        let mut wkb = Vec::new();
        wkb.push(1u8);
        wkb.extend_from_slice(&5u32.to_le_bytes()); // MultiLineString
        wkb.extend_from_slice(&2u32.to_le_bytes());
        wkb.extend_from_slice(&raw_linestring_le(&l1));
        wkb.extend_from_slice(&raw_linestring_le(&l2));

        let (geom, srid) = wkb_to_zone_geometry(&wkb).unwrap();
        assert_eq!(
            geom,
            ZoneGeometry::MultiLineString(vec![l1.to_vec(), l2.to_vec()])
        );
        assert_eq!(srid, None);
    }

    #[test]
    fn wkb_decodes_multipolygon() {
        let p1 = [[0.0, 0.0], [2.0, 0.0], [2.0, 2.0], [0.0, 2.0], [0.0, 0.0]];
        let p2_outer = [[10.0, 10.0], [20.0, 10.0], [20.0, 20.0], [10.0, 20.0], [10.0, 10.0]];
        let p2_hole = [[12.0, 12.0], [12.0, 14.0], [14.0, 14.0], [14.0, 12.0], [12.0, 12.0]];
        let mut wkb = Vec::new();
        wkb.push(1u8);
        wkb.extend_from_slice(&6u32.to_le_bytes()); // MultiPolygon
        wkb.extend_from_slice(&2u32.to_le_bytes());
        wkb.extend_from_slice(&raw_polygon_le(&[&p1]));
        wkb.extend_from_slice(&raw_polygon_le(&[&p2_outer, &p2_hole]));

        let (geom, srid) = wkb_to_zone_geometry(&wkb).unwrap();
        assert_eq!(
            geom,
            ZoneGeometry::MultiPolygon(vec![
                vec![p1.to_vec()],
                vec![p2_outer.to_vec(), p2_hole.to_vec()],
            ])
        );
        assert_eq!(srid, None);
    }

    #[test]
    fn wkb_decodes_geometry_collection() {
        let line = [[1.0, 2.0], [3.0, 4.0]];
        let mut wkb = Vec::new();
        wkb.push(1u8);
        wkb.extend_from_slice(&7u32.to_le_bytes()); // GeometryCollection
        wkb.extend_from_slice(&2u32.to_le_bytes());
        wkb.extend_from_slice(&raw_point_le(5.0, 6.0));
        wkb.extend_from_slice(&raw_linestring_le(&line));

        let (geom, srid) = wkb_to_zone_geometry(&wkb).unwrap();
        assert_eq!(
            geom,
            ZoneGeometry::GeometryCollection(vec![
                ZoneGeometry::Point([5.0, 6.0]),
                ZoneGeometry::LineString(line.to_vec()),
            ])
        );
        assert_eq!(srid, None);
    }

    #[test]
    fn wkb_decodes_ewkb_srid() {
        let mut wkb = Vec::new();
        wkb.push(1u8);
        wkb.extend_from_slice(&(1u32 | 0x2000_0000).to_le_bytes()); // Point + SRID flag
        wkb.extend_from_slice(&4326u32.to_le_bytes());
        wkb.extend_from_slice(&10.25f64.to_le_bytes());
        wkb.extend_from_slice(&(-20.5f64).to_le_bytes());

        let (geom, srid) = wkb_to_zone_geometry(&wkb).unwrap();
        assert_eq!(geom, ZoneGeometry::Point([10.25, -20.5]));
        assert_eq!(srid, Some(4326));
    }

    #[test]
    fn wkb_treats_ewkb_zero_srid_as_none() {
        let mut wkb = Vec::new();
        wkb.push(1u8);
        wkb.extend_from_slice(&(1u32 | 0x2000_0000).to_le_bytes());
        wkb.extend_from_slice(&0u32.to_le_bytes());
        wkb.extend_from_slice(&1.0f64.to_le_bytes());
        wkb.extend_from_slice(&2.0f64.to_le_bytes());

        let (geom, srid) = wkb_to_zone_geometry(&wkb).unwrap();
        assert_eq!(geom, ZoneGeometry::Point([1.0, 2.0]));
        assert_eq!(srid, None);
    }

    #[test]
    fn wkb_decodes_ewkb_xyz_drops_z() {
        let mut wkb = Vec::new();
        wkb.push(1u8);
        wkb.extend_from_slice(&(1u32 | 0x8000_0000).to_le_bytes()); // PointZ (EWKB)
        wkb.extend_from_slice(&4.5f64.to_le_bytes());
        wkb.extend_from_slice(&8.25f64.to_le_bytes());
        wkb.extend_from_slice(&123.0f64.to_le_bytes()); // Z coordinate

        let (geom, srid) = wkb_to_zone_geometry(&wkb).unwrap();
        assert_eq!(geom, ZoneGeometry::Point([4.5, 8.25]));
        assert_eq!(srid, None);
    }

    #[test]
    fn wkb_decodes_iso_zm_point_drops_zm() {
        let mut wkb = Vec::new();
        wkb.push(0u8); // big-endian
        wkb.extend_from_slice(&3001u32.to_be_bytes()); // ISO PointZM
        wkb.extend_from_slice(&(-7.0f64).to_be_bytes());
        wkb.extend_from_slice(&14.0f64.to_be_bytes());
        wkb.extend_from_slice(&50.0f64.to_be_bytes()); // Z
        wkb.extend_from_slice(&99.0f64.to_be_bytes()); // M

        let (geom, srid) = wkb_to_zone_geometry(&wkb).unwrap();
        assert_eq!(geom, ZoneGeometry::Point([-7.0, 14.0]));
        assert_eq!(srid, None);
    }

    #[test]
    fn wkb_rejects_empty_buffer() {
        let err = wkb_to_zone_geometry(&[]).unwrap_err();
        assert!(matches!(err, IoError::InvalidZone(_)));
    }

    #[test]
    fn wkb_rejects_invalid_byte_order_tag() {
        let wkb = [2u8, 1, 0, 0, 0];
        let err = wkb_to_zone_geometry(&wkb).unwrap_err();
        assert!(
            matches!(err, IoError::InvalidZone(ref m) if m.contains("byte order")),
            "unexpected error: {err:?}"
        );
    }

    #[test]
    fn wkb_rejects_truncated_point_payload() {
        let mut wkb = Vec::new();
        wkb.push(1u8);
        wkb.extend_from_slice(&1u32.to_le_bytes());
        wkb.extend_from_slice(&1.0f64.to_le_bytes()); // missing Y coordinate

        let err = wkb_to_zone_geometry(&wkb).unwrap_err();
        assert!(matches!(err, IoError::InvalidZone(_)));
    }

    #[test]
    fn wkb_rejects_unknown_geometry_type() {
        let mut wkb = Vec::new();
        wkb.push(1u8);
        wkb.extend_from_slice(&99u32.to_le_bytes());

        let err = wkb_to_zone_geometry(&wkb).unwrap_err();
        assert!(
            matches!(err, IoError::InvalidZone(ref m) if m.contains("unsupported WKB geometry type")),
            "unexpected error: {err:?}"
        );
    }

    #[test]
    fn wkb_rejects_linestring_vertex_count_exceeding_payload() {
        let mut wkb = Vec::new();
        wkb.push(1u8);
        wkb.extend_from_slice(&2u32.to_le_bytes()); // LineString
        wkb.extend_from_slice(&50u32.to_le_bytes()); // claims 50 points, 0 bytes follow

        let err = wkb_to_zone_geometry(&wkb).unwrap_err();
        assert!(
            matches!(err, IoError::InvalidZone(ref m) if m.contains("exceeds payload")),
            "unexpected error: {err:?}"
        );
    }

    #[test]
    fn wkb_rejects_nesting_depth_exceeding_limit() {
        // MAX_WKB_DEPTH is 8; nest 10 GeometryCollections around a Point.
        let mut wkb = raw_point_le(0.0, 0.0);
        for _ in 0..10 {
            let mut outer = Vec::with_capacity(9 + wkb.len());
            outer.push(1u8);
            outer.extend_from_slice(&7u32.to_le_bytes());
            outer.extend_from_slice(&1u32.to_le_bytes());
            outer.extend_from_slice(&wkb);
            wkb = outer;
        }
        let err = wkb_to_zone_geometry(&wkb).unwrap_err();
        assert!(
            matches!(err, IoError::InvalidZone(ref m) if m.contains("nesting depth")),
            "unexpected error: {err:?}"
        );
    }

    #[test]
    fn wkb_rejects_wrong_child_type_in_multipolygon() {
        let mut wkb = Vec::new();
        wkb.push(1u8);
        wkb.extend_from_slice(&6u32.to_le_bytes()); // MultiPolygon
        wkb.extend_from_slice(&1u32.to_le_bytes());
        wkb.extend_from_slice(&raw_point_le(1.0, 2.0)); // Point instead of Polygon

        let err = wkb_to_zone_geometry(&wkb).unwrap_err();
        assert!(
            matches!(err, IoError::InvalidZone(ref m) if m.contains("MultiPolygon")),
            "unexpected error: {err:?}"
        );
    }
}

#[cfg(test)]
mod geoparquet_metadata_tests {
    use super::test_parquet_builder::{
        GeoParquetBuildConfig, RowSpec, TestColKind, build_geoparquet, encode_wkb,
    };
    use super::*;
    use cogzilla_io::MemoryByteStore;
    use cogzilla_parquet::CompressionCodec;
    use cogzilla_parquet::writer::{
        GeoParquetV11Spec, ParquetWriterOptions, WriteColumn, WriteColumnData, encode_wkb_point,
        write_geoparquet,
    };

    fn point_row(x: f64, y: f64) -> RowSpec {
        RowSpec {
            wkb: encode_wkb(&ZoneGeometry::Point([x, y]), true, None),
            bbox: Some([x, y, x, y]),
            props: BTreeMap::new(),
        }
    }

    #[tokio::test]
    async fn geoparquet_parses_custom_primary_column_name() {
        let geo = serde_json::json!({
            "version": "1.1.0",
            "primary_column": "geom",
            "columns": {
                "geom": {
                    "encoding": "WKB",
                    "geometry_types": ["Point"]
                }
            }
        });
        let cfg = GeoParquetBuildConfig {
            geom_col: "geom",
            geo_json: Some(geo.to_string()),
            include_bbox_cols: false,
            codec: CompressionCodec::Uncompressed,
            use_dict_v2_for_geom: false,
            pad_between_row_groups: 0,
        };
        let (bytes, _) = build_geoparquet(&[vec![point_row(3.0, 4.0)]], &[], &cfg);
        let store = MemoryByteStore::new();
        store.insert("mem://custom_primary.parquet", bytes);

        let src =
            GeoparquetZoneSource::open_with_store(store, "mem://custom_primary.parquet", 0)
                .await
                .unwrap();
        assert_eq!(src.geo_metadata().unwrap().primary_column, "geom");
        let mut stream = src.prepare_query(None, None, None, 10).await.unwrap();
        let batch = stream.next_batch().await.unwrap().unwrap();
        assert_eq!(batch.len(), 1);
        assert_eq!(batch[0].geometry, ZoneGeometry::Point([3.0, 4.0]));
    }

    #[tokio::test]
    async fn geoparquet_extracts_file_level_bbox_from_geo_metadata() {
        let geo = serde_json::json!({
            "version": "1.1.0",
            "primary_column": "geometry",
            "columns": {
                "geometry": {
                    "encoding": "WKB",
                    "geometry_types": ["Point"],
                    "bbox": [-10.0, -5.0, 20.0, 15.0]
                }
            }
        });
        let cfg = GeoParquetBuildConfig {
            geom_col: "geometry",
            geo_json: Some(geo.to_string()),
            include_bbox_cols: false,
            codec: CompressionCodec::Uncompressed,
            use_dict_v2_for_geom: false,
            pad_between_row_groups: 0,
        };
        let (bytes, _) = build_geoparquet(&[vec![point_row(1.0, 2.0)]], &[], &cfg);
        let store = MemoryByteStore::new();
        store.insert("mem://file_bbox.parquet", bytes);

        let src = GeoparquetZoneSource::open_with_store(store, "mem://file_bbox.parquet", 0)
            .await
            .unwrap();
        assert_eq!(src.file_bbox(), Some([-10.0, -5.0, 20.0, 15.0]));
        assert_eq!(
            src.file_bounds_evidence(),
            SpatialBoundEvidence::KnownOuterBound([-10.0, -5.0, 20.0, 15.0])
        );
    }

    #[tokio::test]
    async fn geoparquet_extracts_declared_epsg_crs() {
        let cols = [WriteColumn::required(
            "geometry",
            WriteColumnData::Binary(vec![Some(encode_wkb_point(500_000.0, 4_500_000.0))]),
        )];
        let geo = GeoParquetV11Spec {
            geometry_types: vec!["Point".into()],
            bbox_column: None,
            crs: Some(serde_json::json!({
                "type": "ProjectedCRS",
                "name": "WGS 84 / UTM zone 33N",
                "id": { "authority": "EPSG", "code": 32633 }
            })),
            ..GeoParquetV11Spec::default()
        };
        let bytes = write_geoparquet(&cols, &geo, ParquetWriterOptions::default()).unwrap();
        let store = MemoryByteStore::new();
        store.insert("mem://epsg32633.parquet", bytes);

        let src = GeoparquetZoneSource::open_with_store(store, "mem://epsg32633.parquet", 0)
            .await
            .unwrap();
        let crs = src.geo_crs().expect("declared CRS should be extracted");
        assert_eq!(crs.code, Some(32633));
        assert!(!crs.is_wgs84());
    }

    #[tokio::test]
    async fn geoparquet_extracts_covering_bbox_columns() {
        let geo = serde_json::json!({
            "version": "1.1.0",
            "primary_column": "geometry",
            "columns": {
                "geometry": {
                    "encoding": "WKB",
                    "geometry_types": ["Point"],
                    "covering": {
                        "bbox": {
                            "xmin": ["bbox", "xmin"],
                            "ymin": ["bbox", "ymin"],
                            "xmax": ["bbox", "xmax"],
                            "ymax": ["bbox", "ymax"]
                        }
                    }
                }
            }
        });
        let cfg = GeoParquetBuildConfig {
            geom_col: "geometry",
            geo_json: Some(geo.to_string()),
            include_bbox_cols: true,
            codec: CompressionCodec::Uncompressed,
            use_dict_v2_for_geom: false,
            pad_between_row_groups: 0,
        };
        let (bytes, _) = build_geoparquet(&[vec![point_row(2.0, 3.0)]], &[], &cfg);
        let store = MemoryByteStore::new();
        store.insert("mem://covering.parquet", bytes);

        let src = GeoparquetZoneSource::open_with_store(store, "mem://covering.parquet", 0)
            .await
            .unwrap();
        // No file-level bbox in geo JSON, so file_bbox is aggregated from RG covering bbox stats.
        assert_eq!(src.file_bbox(), Some([2.0, 3.0, 2.0, 3.0]));
    }

    #[tokio::test]
    async fn geoparquet_opens_plain_parquet_without_geo_metadata() {
        let cfg = GeoParquetBuildConfig {
            geom_col: "geometry",
            geo_json: None,
            include_bbox_cols: false,
            codec: CompressionCodec::Uncompressed,
            use_dict_v2_for_geom: false,
            pad_between_row_groups: 0,
        };
        let (bytes, _) = build_geoparquet(&[vec![point_row(7.0, 8.0)]], &[], &cfg);
        let store = MemoryByteStore::new();
        store.insert("mem://plain.parquet", bytes);

        let src = GeoparquetZoneSource::open_with_store(store, "mem://plain.parquet", 0)
            .await
            .unwrap();
        assert!(src.geo_metadata().is_none());
        assert!(src.geo_crs_state().is_none());
        assert!(src.geo_crs().is_none());
        assert_eq!(src.file_bbox(), None);
    }

    #[tokio::test]
    async fn geoparquet_rejects_malformed_geo_json() {
        let cfg = GeoParquetBuildConfig {
            geom_col: "geometry",
            geo_json: Some("{not-valid-json".to_string()),
            include_bbox_cols: false,
            codec: CompressionCodec::Uncompressed,
            use_dict_v2_for_geom: false,
            pad_between_row_groups: 0,
        };
        let (bytes, _) = build_geoparquet(&[vec![point_row(0.0, 0.0)]], &[], &cfg);
        let store = MemoryByteStore::new();
        store.insert("mem://bad_geo.parquet", bytes);

        let err = GeoparquetZoneSource::open_with_store(store, "mem://bad_geo.parquet", 0)
            .await
            .unwrap_err();
        assert!(matches!(err, IoError::InvalidZone(_)));
    }

    #[tokio::test]
    async fn geoparquet_rejects_non_wkb_geometry_encoding() {
        let geo = serde_json::json!({
            "version": "1.1.0",
            "primary_column": "geometry",
            "columns": {
                "geometry": {
                    "encoding": "point",
                    "geometry_types": ["Point"]
                }
            }
        });
        let cfg = GeoParquetBuildConfig {
            geom_col: "geometry",
            geo_json: Some(geo.to_string()),
            include_bbox_cols: false,
            codec: CompressionCodec::Uncompressed,
            use_dict_v2_for_geom: false,
            pad_between_row_groups: 0,
        };
        let (bytes, _) = build_geoparquet(&[vec![point_row(0.0, 0.0)]], &[], &cfg);
        let store = MemoryByteStore::new();
        store.insert("mem://native_enc.parquet", bytes);

        let err = GeoparquetZoneSource::open_with_store(store, "mem://native_enc.parquet", 0)
            .await
            .unwrap_err();
        assert!(matches!(err, IoError::Unsupported(_)));
    }

    #[tokio::test]
    async fn geoparquet_rejects_missing_geometry_column() {
        let geo = serde_json::json!({
            "version": "1.1.0",
            "primary_column": "missing_geom",
            "columns": {
                "missing_geom": {
                    "encoding": "WKB",
                    "geometry_types": ["Point"]
                }
            }
        });
        let cfg = GeoParquetBuildConfig {
            geom_col: "geometry",
            geo_json: Some(geo.to_string()),
            include_bbox_cols: false,
            codec: CompressionCodec::Uncompressed,
            use_dict_v2_for_geom: false,
            pad_between_row_groups: 0,
        };
        let (bytes, _) = build_geoparquet(
            &[vec![point_row(0.0, 0.0)]],
            &[("id", TestColKind::Int32 { signed: true })],
            &cfg,
        );
        let store = MemoryByteStore::new();
        store.insert("mem://missing_geom.parquet", bytes);

        let err = GeoparquetZoneSource::open_with_store(store, "mem://missing_geom.parquet", 0)
            .await
            .unwrap_err();
        assert!(matches!(err, IoError::InvalidZone(_)));
    }

    #[tokio::test]
    async fn geoparquet_rejects_missing_parquet_magic() {
        let store = MemoryByteStore::new();
        store.insert("mem://not_parquet.parquet", vec![0u8; 64]);

        let err = GeoparquetZoneSource::open_with_store(store, "mem://not_parquet.parquet", 0)
            .await
            .unwrap_err();
        assert!(
            matches!(err, IoError::InvalidZone(ref m) if m.contains("PAR1")),
            "unexpected error: {err:?}"
        );
    }
}

#[cfg(test)]
mod row_group_pruning_tests {
    use super::test_parquet_builder::{
        GeoParquetBuildConfig, RowSpec, TestColKind, build_geoparquet, encode_wkb,
    };
    use super::*;
    use cogzilla_io::MemoryByteStore;
    use cogzilla_parquet::CompressionCodec;

    fn rect_row(id: i64, bb: [f64; 4]) -> RowSpec {
        let [x0, y0, x1, y1] = bb;
        let poly = ZoneGeometry::Polygon(vec![vec![
            [x0, y0],
            [x1, y0],
            [x1, y1],
            [x0, y1],
            [x0, y0],
        ]]);
        let mut props = BTreeMap::new();
        props.insert("id".to_string(), ZoneValue::Int(id));
        RowSpec {
            wkb: encode_wkb(&poly, true, None),
            bbox: Some(bb),
            props,
        }
    }

    fn three_rg_geoparquet() -> Vec<u8> {
        let cfg = GeoParquetBuildConfig {
            geom_col: "geometry",
            geo_json: Some(
                serde_json::json!({
                    "version": "1.1.0",
                    "primary_column": "geometry",
                    "columns": {
                        "geometry": {
                            "encoding": "WKB",
                            "geometry_types": ["Polygon"]
                        }
                    }
                })
                .to_string(),
            ),
            include_bbox_cols: true,
            codec: CompressionCodec::Uncompressed,
            use_dict_v2_for_geom: false,
            pad_between_row_groups: 0,
        };
        let rgs = vec![
            vec![rect_row(1, [0.0, 0.0, 10.0, 10.0])],
            vec![rect_row(2, [20.0, 20.0, 30.0, 30.0])],
            vec![rect_row(3, [40.0, 40.0, 50.0, 50.0])],
        ];
        build_geoparquet(&rgs, &[("id", TestColKind::Int64 { signed: true })], &cfg).0
    }

    async fn collect_int_ids(mut stream: GeoparquetFeatureStream<MemoryByteStore>) -> Vec<i64> {
        let mut ids = Vec::new();
        while let Some(batch) = stream.next_batch().await.unwrap() {
            for f in batch {
                if let Some(ZoneValue::Int(id)) = f.id {
                    ids.push(id);
                }
            }
        }
        ids
    }

    #[tokio::test]
    async fn row_group_pruning_skips_disjoint_row_groups() {
        let store = MemoryByteStore::new();
        store.insert("mem://three_rg.parquet", three_rg_geoparquet());
        let src = GeoparquetZoneSource::open_with_store(store, "mem://three_rg.parquet", 0)
            .await
            .unwrap();

        let stream = src
            .prepare_query(Some([22.0, 22.0, 28.0, 28.0]), Some("id"), None, 100)
            .await
            .unwrap();
        assert_eq!(stream.surviving_rgs, vec![1]);
        assert_eq!(collect_int_ids(stream).await, vec![2]);
    }

    #[tokio::test]
    async fn row_group_pruning_all_disjoint_sets_zero_matched_count_hint() {
        let store = MemoryByteStore::new();
        store.insert("mem://three_rg.parquet", three_rg_geoparquet());
        let src = GeoparquetZoneSource::open_with_store(store, "mem://three_rg.parquet", 0)
            .await
            .unwrap();

        let mut stream = src
            .prepare_query(Some([100.0, 100.0, 110.0, 110.0]), Some("id"), None, 100)
            .await
            .unwrap();
        assert_eq!(stream.matched_count_hint(), Some(0));
        assert!(stream.next_batch().await.unwrap().is_none());
    }

    #[tokio::test]
    async fn row_group_pruning_keeps_all_intersecting_row_groups() {
        let store = MemoryByteStore::new();
        store.insert("mem://three_rg.parquet", three_rg_geoparquet());
        let src = GeoparquetZoneSource::open_with_store(store, "mem://three_rg.parquet", 0)
            .await
            .unwrap();

        let stream = src
            .prepare_query(Some([5.0, 5.0, 25.0, 25.0]), Some("id"), None, 100)
            .await
            .unwrap();
        assert_eq!(stream.surviving_rgs, vec![0, 1]);
        assert_eq!(collect_int_ids(stream).await, vec![1, 2]);
    }

    #[tokio::test]
    async fn row_group_pruning_keeps_boundary_touching_bbox() {
        let store = MemoryByteStore::new();
        store.insert("mem://three_rg.parquet", three_rg_geoparquet());
        let src = GeoparquetZoneSource::open_with_store(store, "mem://three_rg.parquet", 0)
            .await
            .unwrap();

        // Touches RG 0 at x=10, y=10 without interior overlap.
        let stream = src
            .prepare_query(Some([10.0, 10.0, 15.0, 15.0]), Some("id"), None, 100)
            .await
            .unwrap();
        assert_eq!(stream.surviving_rgs, vec![0]);
        assert_eq!(collect_int_ids(stream).await, vec![1]);
    }

    #[tokio::test]
    async fn row_group_pruning_conservatively_keeps_row_group_without_bbox_cols() {
        let cfg = GeoParquetBuildConfig {
            geom_col: "geometry",
            geo_json: None,
            include_bbox_cols: false,
            codec: CompressionCodec::Uncompressed,
            use_dict_v2_for_geom: false,
            pad_between_row_groups: 0,
        };
        let (bytes, _) = build_geoparquet(
            &[vec![rect_row(42, [0.0, 0.0, 10.0, 10.0])]],
            &[("id", TestColKind::Int64 { signed: true })],
            &cfg,
        );
        let store = MemoryByteStore::new();
        store.insert("mem://no_bbox_col.parquet", bytes);
        let src = GeoparquetZoneSource::open_with_store(store, "mem://no_bbox_col.parquet", 0)
            .await
            .unwrap();

        let stream = src
            .prepare_query(Some([50.0, 50.0, 60.0, 60.0]), Some("id"), None, 100)
            .await
            .unwrap();
        // Row group is conservatively kept for Phase 2 geometry check, then row is filtered out.
        assert_eq!(stream.surviving_rgs, vec![0]);
        assert_eq!(collect_int_ids(stream).await, Vec::<i64>::new());
    }
}

#[cfg(test)]
mod attribute_extraction_tests {
    use super::test_parquet_builder::{
        GeoParquetBuildConfig, RowSpec, TestColKind, build_geoparquet, encode_wkb,
    };
    use super::*;
    use cogzilla_io::MemoryByteStore;
    use cogzilla_parquet::CompressionCodec;
    use cogzilla_parquet::writer::{
        GeoParquetV11Spec, ParquetWriterOptions, WriteColumn, WriteColumnData, encode_wkb_point,
        write_geoparquet,
    };

    fn single_row_geoparquet(
        col_name: &str,
        col_kind: TestColKind,
        val: ZoneValue,
    ) -> MemoryByteStore {
        let mut props = BTreeMap::new();
        props.insert(col_name.to_string(), val);
        let row = RowSpec {
            wkb: encode_wkb(&ZoneGeometry::Point([1.0, 2.0]), true, None),
            bbox: None,
            props,
        };
        let cfg = GeoParquetBuildConfig {
            geom_col: "geometry",
            geo_json: None,
            include_bbox_cols: false,
            codec: CompressionCodec::Uncompressed,
            use_dict_v2_for_geom: false,
            pad_between_row_groups: 0,
        };
        let (bytes, _) = build_geoparquet(&[vec![row]], &[(col_name, col_kind)], &cfg);
        let store = MemoryByteStore::new();
        store.insert("mem://attr.parquet", bytes);
        store
    }

    #[tokio::test]
    async fn extracts_signed_int32_id() {
        let store = single_row_geoparquet("zid", TestColKind::Int32 { signed: true }, ZoneValue::Int(-42));
        let src = GeoparquetZoneSource::open_with_store(store, "mem://attr.parquet", 0)
            .await
            .unwrap();
        let mut stream = src.prepare_query(None, Some("zid"), None, 10).await.unwrap();
        let feat = stream.next_batch().await.unwrap().unwrap().remove(0);
        assert_eq!(feat.id, Some(ZoneValue::Int(-42)));
        assert_eq!(feat.properties.get("zid"), Some(&ZoneValue::Int(-42)));
    }

    #[tokio::test]
    async fn extracts_unsigned_int32_property() {
        let val = u64::from(u32::MAX);
        let store = single_row_geoparquet("u32_col", TestColKind::Int32 { signed: false }, ZoneValue::UInt(val));
        let src = GeoparquetZoneSource::open_with_store(store, "mem://attr.parquet", 0)
            .await
            .unwrap();
        let mut stream = src.prepare_query(None, None, None, 10).await.unwrap();
        let feat = stream.next_batch().await.unwrap().unwrap().remove(0);
        assert_eq!(feat.properties.get("u32_col"), Some(&ZoneValue::UInt(val)));
    }

    #[tokio::test]
    async fn extracts_signed_int64_id() {
        let val = -9_000_000_000i64;
        let store = single_row_geoparquet("zid64", TestColKind::Int64 { signed: true }, ZoneValue::Int(val));
        let src = GeoparquetZoneSource::open_with_store(store, "mem://attr.parquet", 0)
            .await
            .unwrap();
        let mut stream = src.prepare_query(None, Some("zid64"), None, 10).await.unwrap();
        let feat = stream.next_batch().await.unwrap().unwrap().remove(0);
        assert_eq!(feat.id, Some(ZoneValue::Int(val)));
    }

    #[tokio::test]
    async fn extracts_unsigned_int64_property() {
        let val = u64::MAX - 7;
        let store = single_row_geoparquet("u64_col", TestColKind::Int64 { signed: false }, ZoneValue::UInt(val));
        let src = GeoparquetZoneSource::open_with_store(store, "mem://attr.parquet", 0)
            .await
            .unwrap();
        let mut stream = src.prepare_query(None, None, None, 10).await.unwrap();
        let feat = stream.next_batch().await.unwrap().unwrap().remove(0);
        assert_eq!(feat.properties.get("u64_col"), Some(&ZoneValue::UInt(val)));
    }

    #[tokio::test]
    async fn extracts_utf8_id() {
        let store = single_row_geoparquet("name", TestColKind::String, ZoneValue::String("zone-alpha".into()));
        let src = GeoparquetZoneSource::open_with_store(store, "mem://attr.parquet", 0)
            .await
            .unwrap();
        let mut stream = src.prepare_query(None, Some("name"), None, 10).await.unwrap();
        let feat = stream.next_batch().await.unwrap().unwrap().remove(0);
        assert_eq!(feat.id, Some(ZoneValue::String("zone-alpha".into())));
    }

    #[tokio::test]
    async fn extracts_float64_property() {
        let store = single_row_geoparquet("weight", TestColKind::Double, ZoneValue::Float(3.25));
        let src = GeoparquetZoneSource::open_with_store(store, "mem://attr.parquet", 0)
            .await
            .unwrap();
        let mut stream = src.prepare_query(None, None, None, 10).await.unwrap();
        let feat = stream.next_batch().await.unwrap().unwrap().remove(0);
        assert_eq!(feat.properties.get("weight"), Some(&ZoneValue::Float(3.25)));
    }

    #[tokio::test]
    async fn extracts_bool_property() {
        let store = single_row_geoparquet("active", TestColKind::Bool, ZoneValue::Bool(true));
        let src = GeoparquetZoneSource::open_with_store(store, "mem://attr.parquet", 0)
            .await
            .unwrap();
        let mut stream = src.prepare_query(None, None, None, 10).await.unwrap();
        let feat = stream.next_batch().await.unwrap().unwrap().remove(0);
        assert_eq!(feat.properties.get("active"), Some(&ZoneValue::Bool(true)));
    }

    #[tokio::test]
    async fn extracts_json_property() {
        let raw_json = r#"{"k":1,"tags":["a","b"]}"#;
        let store = single_row_geoparquet("meta", TestColKind::Json, ZoneValue::Json(raw_json.into()));
        let src = GeoparquetZoneSource::open_with_store(store, "mem://attr.parquet", 0)
            .await
            .unwrap();
        let mut stream = src.prepare_query(None, None, None, 10).await.unwrap();
        let feat = stream.next_batch().await.unwrap().unwrap().remove(0);
        assert_eq!(
            feat.properties.get("meta"),
            Some(&ZoneValue::Json(raw_json.into()))
        );
    }

    #[tokio::test]
    async fn extracts_uuid16_property() {
        let uuid = "550e8400-e29b-41d4-a716-446655440000";
        let store = single_row_geoparquet("uid", TestColKind::Uuid16, ZoneValue::String(uuid.into()));
        let src = GeoparquetZoneSource::open_with_store(store, "mem://attr.parquet", 0)
            .await
            .unwrap();
        let mut stream = src.prepare_query(None, None, None, 10).await.unwrap();
        let feat = stream.next_batch().await.unwrap().unwrap().remove(0);
        assert_eq!(
            feat.properties.get("uid"),
            Some(&ZoneValue::String(uuid.into()))
        );
    }

    #[tokio::test]
    async fn extracts_null_values_in_optional_columns() {
        let cols = [
            WriteColumn::optional("id", WriteColumnData::Int32(vec![Some(10), None])),
            WriteColumn::optional("label", WriteColumnData::Utf8(vec![None, Some("b".into())])),
            WriteColumn::optional("score", WriteColumnData::Float64(vec![Some(1.5), None])),
            WriteColumn::required(
                "geometry",
                WriteColumnData::Binary(vec![
                    Some(encode_wkb_point(0.0, 0.0)),
                    Some(encode_wkb_point(1.0, 1.0)),
                ]),
            ),
        ];
        let geo = GeoParquetV11Spec {
            geometry_types: vec!["Point".into()],
            bbox_column: None,
            ..GeoParquetV11Spec::default()
        };
        let bytes = write_geoparquet(&cols, &geo, ParquetWriterOptions::default()).unwrap();
        let store = MemoryByteStore::new();
        store.insert("mem://nulls.parquet", bytes);

        let src = GeoparquetZoneSource::open_with_store(store, "mem://nulls.parquet", 0)
            .await
            .unwrap();
        let mut stream = src.prepare_query(None, Some("id"), None, 10).await.unwrap();
        let batch = stream.next_batch().await.unwrap().unwrap();
        assert_eq!(batch.len(), 2);
        assert_eq!(batch[0].id, Some(ZoneValue::Int(10)));
        assert_eq!(batch[0].properties.get("label"), Some(&ZoneValue::Null));
        assert_eq!(batch[0].properties.get("score"), Some(&ZoneValue::Float(1.5)));
        assert_eq!(batch[1].id, Some(ZoneValue::Null));
        assert_eq!(
            batch[1].properties.get("label"),
            Some(&ZoneValue::String("b".into()))
        );
        assert_eq!(batch[1].properties.get("score"), Some(&ZoneValue::Null));
    }

    #[tokio::test]
    async fn prepare_query_rejects_missing_id_field() {
        let store = single_row_geoparquet("id", TestColKind::Int32 { signed: true }, ZoneValue::Int(1));
        let src = GeoparquetZoneSource::open_with_store(store, "mem://attr.parquet", 0)
            .await
            .unwrap();
        let err = src
            .prepare_query(None, Some("does_not_exist"), None, 10)
            .await
            .unwrap_err();
        assert!(
            matches!(err, IoError::InvalidZone(ref m) if m.contains("does_not_exist")),
            "unexpected error: {err:?}"
        );
    }

    #[tokio::test]
    async fn prepare_query_rejects_missing_projected_column() {
        let store = single_row_geoparquet("id", TestColKind::Int32 { signed: true }, ZoneValue::Int(1));
        let src = GeoparquetZoneSource::open_with_store(store, "mem://attr.parquet", 0)
            .await
            .unwrap();
        let err = src
            .prepare_query(None, None, Some(&["no_such_col".to_string()]), 10)
            .await
            .unwrap_err();
        assert!(
            matches!(err, IoError::InvalidZone(ref m) if m.contains("no_such_col")),
            "unexpected error: {err:?}"
        );
    }

    #[tokio::test]
    async fn prepare_query_projection_keeps_id_out_of_properties_when_unrequested() {
        let mut props = BTreeMap::new();
        props.insert("id".to_string(), ZoneValue::Int(7));
        props.insert("name".to_string(), ZoneValue::String("alpha".into()));
        props.insert("extra".to_string(), ZoneValue::Float(9.5));
        let row = RowSpec {
            wkb: encode_wkb(&ZoneGeometry::Point([0.0, 0.0]), true, None),
            bbox: None,
            props,
        };
        let cfg = GeoParquetBuildConfig {
            geom_col: "geometry",
            geo_json: None,
            include_bbox_cols: false,
            codec: CompressionCodec::Uncompressed,
            use_dict_v2_for_geom: false,
            pad_between_row_groups: 0,
        };
        let (bytes, _) = build_geoparquet(
            &[vec![row]],
            &[
                ("id", TestColKind::Int64 { signed: true }),
                ("name", TestColKind::String),
                ("extra", TestColKind::Double),
            ],
            &cfg,
        );
        let store = MemoryByteStore::new();
        store.insert("mem://proj.parquet", bytes);

        let src = GeoparquetZoneSource::open_with_store(store, "mem://proj.parquet", 0)
            .await
            .unwrap();
        let mut stream = src
            .prepare_query(None, Some("id"), Some(&["name".to_string()]), 10)
            .await
            .unwrap();
        let feat = stream.next_batch().await.unwrap().unwrap().remove(0);
        assert_eq!(feat.id, Some(ZoneValue::Int(7)));
        assert_eq!(feat.properties.len(), 1);
        assert_eq!(
            feat.properties.get("name"),
            Some(&ZoneValue::String("alpha".into()))
        );
        assert!(!feat.properties.contains_key("id"));
        assert!(!feat.properties.contains_key("extra"));
    }

    #[test]
    fn encode_json_str_array_escapes_special_chars() {
        let items = vec![
            Some("a\"b\\c\n\r\t\x01".to_string()),
            None,
            Some("plain".to_string()),
        ];
        assert_eq!(
            encode_json_str_array(&items),
            r#"["a\"b\\c\n\r\t\u0001",null,"plain"]"#
        );
    }

    #[test]
    fn format_uuid_bytes_formats_rfc4122_lowercase_hex() {
        let raw: [u8; 16] = [
            0x01, 0x23, 0x45, 0x67, 0x89, 0xab, 0xcd, 0xef, 0xfe, 0xdc, 0xba, 0x98, 0x76, 0x54,
            0x32, 0x10,
        ];
        assert_eq!(
            format_uuid_bytes(&raw),
            "01234567-89ab-cdef-fedc-ba9876543210"
        );
    }
}

#[cfg(test)]
mod streaming_edge_case_tests {
    use super::test_parquet_builder::{
        GeoParquetBuildConfig, RowSpec, TestColKind, build_geoparquet, encode_wkb,
    };
    use super::*;
    use cogzilla_io::MemoryByteStore;
    use cogzilla_parquet::CompressionCodec;
    use cogzilla_parquet::writer::{
        GeoParquetV11Spec, ParquetWriterOptions, WriteColumn, WriteColumnData, encode_wkb_point,
        write_geoparquet,
    };

    #[tokio::test]
    async fn streaming_splits_more_than_64_features_into_bounded_batches() {
        let rows: Vec<RowSpec> = (0..130i64)
            .map(|i| {
                let mut props = BTreeMap::new();
                props.insert("id".to_string(), ZoneValue::Int(i));
                RowSpec {
                    wkb: encode_wkb(&ZoneGeometry::Point([i as f64, 0.0]), true, None),
                    bbox: None,
                    props,
                }
            })
            .collect();
        let cfg = GeoParquetBuildConfig {
            geom_col: "geometry",
            geo_json: None,
            include_bbox_cols: false,
            codec: CompressionCodec::Uncompressed,
            use_dict_v2_for_geom: false,
            pad_between_row_groups: 0,
        };
        let (bytes, _) =
            build_geoparquet(&[rows], &[("id", TestColKind::Int64 { signed: true })], &cfg);
        let store = MemoryByteStore::new();
        store.insert("mem://many.parquet", bytes);

        let src = GeoparquetZoneSource::open_with_store(store, "mem://many.parquet", 0)
            .await
            .unwrap();
        let mut stream = src.prepare_query(None, Some("id"), None, 200).await.unwrap();
        let mut batch_lens = Vec::new();
        while let Some(batch) = stream.next_batch().await.unwrap() {
            batch_lens.push(batch.len());
        }
        assert_eq!(batch_lens, vec![64, 64, 2]);
    }

    #[tokio::test]
    async fn streaming_enforces_max_features_limit() {
        let rows: Vec<RowSpec> = (0..5i64)
            .map(|i| RowSpec {
                wkb: encode_wkb(&ZoneGeometry::Point([i as f64, 0.0]), true, None),
                bbox: None,
                props: BTreeMap::new(),
            })
            .collect();
        let cfg = GeoParquetBuildConfig {
            geom_col: "geometry",
            geo_json: None,
            include_bbox_cols: false,
            codec: CompressionCodec::Uncompressed,
            use_dict_v2_for_geom: false,
            pad_between_row_groups: 0,
        };
        let (bytes, _) = build_geoparquet(&[rows], &[], &cfg);
        let store = MemoryByteStore::new();
        store.insert("mem://limit.parquet", bytes);

        let src = GeoparquetZoneSource::open_with_store(store, "mem://limit.parquet", 0)
            .await
            .unwrap();
        let mut stream = src.prepare_query(None, None, None, 3).await.unwrap();
        let err = stream.next_batch().await.unwrap_err();
        assert!(
            matches!(err, IoError::InvalidZone(ref m) if m.contains("max_features")),
            "unexpected error: {err:?}"
        );
    }

    #[tokio::test]
    async fn open_enforces_max_zones_bytes_too_small_for_footer() {
        let store = MemoryByteStore::new();
        store.insert("mem://tiny_cap.parquet", vec![0u8; 64]);

        let err = GeoparquetZoneSource::open_with_store(store, "mem://tiny_cap.parquet", 8)
            .await
            .unwrap_err();
        assert!(
            matches!(err, IoError::InvalidZone(ref m) if m.contains("max_zones_bytes")),
            "unexpected error: {err:?}"
        );
    }

    #[tokio::test]
    async fn streaming_reads_dictionary_v2_encoded_geometry() {
        let rows = vec![
            RowSpec {
                wkb: encode_wkb(&ZoneGeometry::Point([1.0, 2.0]), true, None),
                bbox: None,
                props: BTreeMap::new(),
            },
            RowSpec {
                wkb: encode_wkb(&ZoneGeometry::Point([3.0, 4.0]), true, None),
                bbox: None,
                props: BTreeMap::new(),
            },
        ];
        let cfg = GeoParquetBuildConfig {
            geom_col: "geometry",
            geo_json: None,
            include_bbox_cols: false,
            codec: CompressionCodec::Uncompressed,
            use_dict_v2_for_geom: true,
            pad_between_row_groups: 0,
        };
        let (bytes, _) = build_geoparquet(&[rows], &[], &cfg);
        let store = MemoryByteStore::new();
        store.insert("mem://dict_v2.parquet", bytes);

        let src = GeoparquetZoneSource::open_with_store(store, "mem://dict_v2.parquet", 0)
            .await
            .unwrap();
        let mut stream = src.prepare_query(None, None, None, 10).await.unwrap();
        let batch = stream.next_batch().await.unwrap().unwrap();
        assert_eq!(batch.len(), 2);
        assert_eq!(batch[0].geometry, ZoneGeometry::Point([1.0, 2.0]));
        assert_eq!(batch[1].geometry, ZoneGeometry::Point([3.0, 4.0]));
    }

    fn null_wkb_geoparquet() -> MemoryByteStore {
        let cols = [
            WriteColumn::required("id", WriteColumnData::Int32(vec![Some(1), Some(2)])),
            WriteColumn::optional(
                "geometry",
                WriteColumnData::Binary(vec![None, Some(encode_wkb_point(5.0, 6.0))]),
            ),
        ];
        let geo = GeoParquetV11Spec {
            geometry_types: vec!["Point".into()],
            bbox_column: None,
            ..GeoParquetV11Spec::default()
        };
        let bytes = write_geoparquet(&cols, &geo, ParquetWriterOptions::default()).unwrap();
        let store = MemoryByteStore::new();
        store.insert("mem://null_geom.parquet", bytes);
        store
    }

    #[tokio::test]
    async fn streaming_yields_null_wkb_geometry_when_unfiltered() {
        let store = null_wkb_geoparquet();
        let src = GeoparquetZoneSource::open_with_store(store, "mem://null_geom.parquet", 0)
            .await
            .unwrap();
        let mut stream = src.prepare_query(None, Some("id"), None, 10).await.unwrap();
        let batch = stream.next_batch().await.unwrap().unwrap();
        assert_eq!(batch.len(), 2);
        assert_eq!(batch[0].geometry, ZoneGeometry::Null);
        assert_eq!(batch[1].geometry, ZoneGeometry::Point([5.0, 6.0]));
    }

    #[tokio::test]
    async fn streaming_excludes_null_wkb_geometry_when_bbox_filtered() {
        let store = null_wkb_geoparquet();
        let src = GeoparquetZoneSource::open_with_store(store, "mem://null_geom.parquet", 0)
            .await
            .unwrap();
        let mut stream = src
            .prepare_query(Some([0.0, 0.0, 10.0, 10.0]), Some("id"), None, 10)
            .await
            .unwrap();
        let filtered = stream.next_batch().await.unwrap().unwrap();
        assert_eq!(filtered.len(), 1);
        assert_eq!(filtered[0].id, Some(ZoneValue::Int(2)));
    }

    #[tokio::test]
    async fn flat_property_columns_excludes_primary_geometry_and_nested_bbox() {
        let cfg = GeoParquetBuildConfig {
            geom_col: "geometry",
            geo_json: None,
            include_bbox_cols: true,
            codec: CompressionCodec::Uncompressed,
            use_dict_v2_for_geom: false,
            pad_between_row_groups: 0,
        };
        let row = RowSpec {
            wkb: encode_wkb(&ZoneGeometry::Point([0.0, 0.0]), true, None),
            bbox: Some([0.0, 0.0, 0.0, 0.0]),
            props: BTreeMap::new(),
        };
        let (bytes, _) = build_geoparquet(
            &[vec![row]],
            &[
                ("id", TestColKind::Int32 { signed: true }),
                ("label", TestColKind::String),
            ],
            &cfg,
        );
        let store = MemoryByteStore::new();
        store.insert("mem://flat_cols.parquet", bytes);

        let src = GeoparquetZoneSource::open_with_store(store, "mem://flat_cols.parquet", 0)
            .await
            .unwrap();
        assert_eq!(src.flat_property_columns(), vec!["id", "label"]);
    }
}
