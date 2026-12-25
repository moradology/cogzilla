#![warn(missing_docs)]

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
use super::PhysicalBlockIndex;
use super::blocks::synthetic_tile_for_ifd_scalar;
#[cfg(doc)]
use super::fetch_cog_blocks_with_store;
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
use crate::backend::CogSource;
use crate::cache::{BlockKey, SingleflightBlockCache};
use cogzilla_codec::DecodedTile;
use cogzilla_raster::grid::pick_strided_coords;
use cogzilla_tiff::CogIndex;
use std::sync::Arc;
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
use std::sync::atomic::{AtomicU64, Ordering};

/// Source freshness metadata used to detect overwritten/deleted local files and replaced remote
/// objects (`ETag` / `Last-Modified` / bounded TTL).
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
#[derive(Debug)]
pub enum SourceFreshness {
    /// Filesystem identity observed when the source was opened.
    Local {
        /// Canonical local file path.
        path: std::path::PathBuf,
        /// File length in bytes.
        len: u64,
        /// Last modification time, when supplied by the filesystem.
        mtime: Option<std::time::SystemTime>,
        /// Filesystem inode used to detect replacement.
        inode: u64,
    },
    /// Remote HTTP or cloud (`s3://`, `gs://`, `az://`, `abfs(s)://`) object store:
    /// carries the object's `ETag` / `Last-Modified` validator for `If-Match` range reads,
    /// TTL-bounded conditional revalidation, and validator-scoped disk-cache keys.
    Remote {
        /// Identifier of the owning store.
        store_id: u64,
        /// Monotonic mount ID when backed by a custom scheme store (`register_scheme_store`),
        /// so remounting a scheme namespaces disk-cache keys and invalidates old handles (#3358).
        mount_id: Option<u64>,
        /// Entity tag or modification date supplied by the origin.
        validator: crate::backend::RemoteValidator,
        /// Start of the freshness interval.
        opened_at: std::time::Instant,
        /// Elapsed milliseconds since opening at the last successful check.
        last_checked_ms: AtomicU64,
        /// Monotonic counter incremented when a conditional revalidation probe fails
        /// inconclusively, so callers queued behind it share the error without depending on clock
        /// granularity.
        revalidate_seq: AtomicU64,
        /// Serializes TTL-expired conditional revalidation so N concurrent requests don't fire N
        /// simultaneous `Range: bytes=0-0` GETs when the TTL ticks over. Holds the last
        /// inconclusive check's `(seq, error)` for callers queued behind it.
        revalidate_lock: tokio::sync::Mutex<Option<(u64, std::sync::Arc<crate::IoError>)>>,
    },
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
impl SourceFreshness {
    /// Independent copy of these validators (fresh atomics and lock) for a derived view.
    pub(super) fn snapshot(&self) -> Self {
        match self {
            SourceFreshness::Local {
                path,
                len,
                mtime,
                inode,
            } => SourceFreshness::Local {
                path: path.clone(),
                len: *len,
                mtime: *mtime,
                inode: *inode,
            },
            SourceFreshness::Remote {
                store_id,
                mount_id,
                validator,
                opened_at,
                last_checked_ms,
                ..
            } => SourceFreshness::Remote {
                store_id: *store_id,
                mount_id: *mount_id,
                validator: validator.clone(),
                opened_at: *opened_at,
                last_checked_ms: AtomicU64::new(last_checked_ms.load(Ordering::Relaxed)),
                revalidate_seq: AtomicU64::new(0),
                revalidate_lock: Default::default(),
            },
        }
    }
}

/// Decoded tiles sampled on a strided grid of the selected overview.
#[derive(Debug)]
pub struct CoarseBlockSample {
    /// Index of the sampled IFD.
    pub ifd_idx: usize,
    /// Tile coordinates in sampling order.
    pub tile_coords: Vec<(u32, u32)>,
    /// Whether each sample plane occupies separate TIFF blocks.
    pub planar: bool,
    /// Zero-based planes fetched for planar data.
    pub planes: Vec<u16>,
    /// Decoded blocks, ordered by plane and then coordinate.
    pub tiles: Vec<Option<Arc<DecodedTile>>>,
}

impl CoarseBlockSample {
    /// Plan a sample of at most `max_tiles` (clamped to `1..=64`) evenly distributed blocks from
    /// the coarsest overview (`ifds.last()`, or `ifds[0]` without overviews). Returns the sample
    /// with `tiles` still empty, and the tile indices to fetch into it. When there is nothing to
    /// fetch, `tile_coords`, `planes` and the indices are all empty.
    pub fn plan(
        cog: &OpenedCog,
        bands_1based: &[u16],
        max_tiles: usize,
    ) -> (Self, Vec<Option<u32>>) {
        let ifd_idx = cog.index.ifds.len().saturating_sub(1);
        let ifd = &cog.index.ifds[ifd_idx];
        let planar = matches!(ifd.planar_config, cogzilla_tiff::PlanarConfig::Planar);
        let mut sample = Self {
            ifd_idx,
            tile_coords: Vec::new(),
            planar,
            planes: Vec::new(),
            tiles: Vec::new(),
        };
        let tile_coords =
            pick_strided_coords(ifd.tiles_across, ifd.tiles_down, max_tiles.clamp(1, 64));
        let planes: Vec<u16> = if bands_1based.is_empty() {
            Vec::new()
        } else if planar {
            let mut p: Vec<u16> = bands_1based
                .iter()
                .filter(|&&b| b >= 1 && b <= ifd.samples_per_pixel)
                .map(|&b| b - 1)
                .collect();
            p.sort_unstable();
            p.dedup();
            p
        } else {
            vec![0]
        };
        if tile_coords.is_empty() || planes.is_empty() {
            return (sample, Vec::new());
        }
        let mut indices = Vec::with_capacity(planes.len() * tile_coords.len());
        for &plane in &planes {
            for &(tx, ty) in &tile_coords {
                indices.push(Some(ifd.tile_index(tx, ty, plane) as u32));
            }
        }
        sample.tile_coords = tile_coords;
        sample.planes = planes;
        (sample, indices)
    }

    /// Look up the decoded band for `(coord_pos, band_1based)`.
    pub fn band_at(
        &self,
        coord_pos: usize,
        band_1based: u16,
    ) -> Option<&cogzilla_codec::DecodedBand> {
        let per_plane = self.tile_coords.len();
        if coord_pos >= per_plane || band_1based == 0 {
            return None;
        }
        if self.planar {
            let plane = band_1based - 1;
            let p_idx = self.planes.iter().position(|&p| p == plane)?;
            let tile = self.tiles.get(p_idx * per_plane + coord_pos)?.as_ref()?;
            tile.bands.first()
        } else {
            let tile = self.tiles.get(coord_pos)?.as_ref()?;
            tile.bands.get(usize::from(band_1based - 1))
        }
    }
}

static NEXT_DATASET_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

/// Allocate an [`OpenedCog::id`] that is unique in this process.
///
/// Block caches and GPU slab caches key on the id alone and can be shared between stores and
/// contexts (a GPU backend shared by several `TilerContext`s, for example), so every opener
/// must draw from this one counter.
#[inline]
pub fn next_dataset_id() -> u64 {
    NEXT_DATASET_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
}

/// A parsed TIFF index and the source identity used to fetch and cache its blocks.
pub struct OpenedCog {
    /// Identity of these decoded blocks in the block and GPU caches. Unique in the process;
    /// see [`next_dataset_id`].
    pub id: u64,
    /// `id` of the opened source the URI cache holds: `id` itself, but a `?nodata=` view's
    /// parent's, so a source found changed through a view evicts the parent.
    pub source_id: u64,
    /// Value for tiles the file leaves unwritten (`byte_count == 0`), when GDAL treats them as
    /// valid data rather than no data: `Some(0.0)` when the file declares no `GDAL_NODATA` and no
    /// mask/alpha band, or `Some(file_nodata)` on a `?nodata=` view whose override differs from it.
    pub sparse_fill: Option<f64>,
    /// Exact scalar representation of [`Self::sparse_fill`], preserving 64-bit integer values
    /// above `2^53` without rounding through `f64` (#3353).
    pub(crate) sparse_fill_scalar: Option<cogzilla_raster::ScalarValue>,
    /// Immutable physical sparse-tile fill of the underlying file (its original `GDAL_NODATA`, or
    /// `0` when undeclared and unmasked; `None` when masked or NaN). Never overwritten by
    /// [`Self::nodata_view`], so nested views (`7 -> 10 -> 12`) and direct views (`7 -> 12`)
    /// always derive the same physical fill (#3353).
    pub(crate) physical_fill: Option<cogzilla_raster::ScalarValue>,
    /// `true` when this handle was produced by [`Self::nodata_view`] (an explicit query override)
    /// rather than directly opened from the underlying file's metadata.
    pub(crate) nodata_overridden: bool,
    /// Location used to open the dataset.
    pub uri: String,
    /// Parsed TIFF image and overview directories.
    pub index: Arc<CogIndex>,
    /// HTTP cache validators (`ETag` / `Last-Modified`) captured when opening a remote source.
    pub validator: Option<crate::backend::RemoteValidator>,
    /// Lazily-computed WGS84 `[min_lon, min_lat, max_lon, max_lat]` bounds cached per opened COG
    /// so warm tile requests avoid repeating the 68-point inverse-projection edge walk (#955).
    pub(super) wgs84_bounds: std::sync::OnceLock<[f64; 4]>,
    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    pub(crate) physical_indices: Arc<[std::sync::OnceLock<Arc<PhysicalBlockIndex>>]>,
    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    pub(crate) source: Option<CogSource>,
    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    pub(crate) freshness: Option<SourceFreshness>,
}

impl std::fmt::Debug for OpenedCog {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OpenedCog")
            .field("id", &self.id)
            .field("source_id", &self.source_id)
            .field("uri", &self.uri)
            .field("ifds", &self.index.ifds.len())
            .field("sparse_fill", &self.sparse_fill)
            .finish_non_exhaustive()
    }
}

/// Extract the immutable physical unwritten-tile fill of a parsed [`CogIndex`] (#3353):
/// - `None` if any IFD has a mask IFD or alpha channel, or if the file's `GDAL_NODATA` is `NaN`.
/// - Otherwise `Some(ScalarValue)` holding the file's exact `GDAL_NODATA` (`I64`/`U64`/`F64`),
///   or `U64(0)` when the file declares no `GDAL_NODATA`.
pub(super) fn physical_sparse_fill(index: &CogIndex) -> Option<cogzilla_raster::ScalarValue> {
    let masked = index.ifds.iter().any(|ifd| {
        ifd.mask_ifd.is_some()
            || cogzilla_codec::alpha_channel_index(
                ifd.samples_per_pixel as usize,
                &ifd.extra_samples,
            )
            .is_some()
    });
    if masked {
        return None;
    }
    if let Some(u) = index.nodata_u64 {
        return Some(cogzilla_raster::ScalarValue::U64(u));
    }
    if let Some(i) = index.nodata_i64 {
        return Some(cogzilla_raster::ScalarValue::I64(i));
    }
    if let Some(f) = index.nodata_f64.or(index.nodata.map(f64::from)) {
        return (!f.is_nan()).then_some(cogzilla_raster::ScalarValue::F64(f));
    }
    Some(cogzilla_raster::ScalarValue::U64(0))
}

/// Per GDAL `SPARSE_OK` semantics, an unwritten sparse tile (`TileByteCounts == 0`) is filled
/// with the file's `GDAL_NODATA` (masked -> `None`), or with `0.0` as valid data when the file
/// declares no `GDAL_NODATA` and no mask/alpha band.
pub(super) fn default_sparse_fill(index: &CogIndex) -> Option<cogzilla_raster::ScalarValue> {
    if index.nodata_f64.is_some()
        || index.nodata.is_some()
        || index.nodata_i64.is_some()
        || index.nodata_u64.is_some()
    {
        return None;
    }
    physical_sparse_fill(index)
}

pub(super) fn resolve_exact_nodata_ints(
    nd: f64,
    exact_i64: Option<i64>,
    exact_u64: Option<u64>,
) -> (Option<i64>, Option<u64>) {
    match (exact_i64, exact_u64) {
        (Some(i), Some(u)) => (Some(i), Some(u)),
        (Some(i), None) => (Some(i), u64::try_from(i).ok()),
        (None, Some(u)) => (i64::try_from(u).ok(), Some(u)),
        (None, None) => (
            cogzilla_raster::exact_i64_from_f64(nd),
            cogzilla_raster::exact_u64_from_f64(nd),
        ),
    }
}

impl OpenedCog {
    /// Returns `true` when this handle was constructed as an explicit `?nodata=` override view.
    #[inline]
    pub const fn has_nodata_override(&self) -> bool {
        self.nodata_overridden
    }

    /// Returns `true` when the internal mask of `ifd` decides validity in place of the file's
    /// `GDAL_NODATA`, as in GDAL. A caller's `?nodata=` override still applies beside a mask.
    pub fn mask_replaces_nodata(&self, ifd: &cogzilla_tiff::IfdMeta) -> bool {
        !self.nodata_overridden && ifd.has_usable_mask_ifd()
    }

    /// The nodata value to decode the tiles of `ifd` with.
    pub fn ifd_tile_nodata(&self, ifd: &cogzilla_tiff::IfdMeta) -> cogzilla_codec::TileNodata {
        if self.mask_replaces_nodata(ifd) {
            Default::default()
        } else {
            self.index.tile_nodata()
        }
    }

    /// The nodata value that marks samples of `ifd` as missing, for readers that compare
    /// decoded samples themselves. Pass the level the samples were read from.
    pub fn ifd_sample_nodata(&self, ifd: &cogzilla_tiff::IfdMeta) -> Option<f64> {
        if self.mask_replaces_nodata(ifd) {
            return None;
        }
        self.index.nodata_f64.or(self.index.nodata.map(f64::from))
    }

    /// Create a distinct decode view with replacement nodata, or return None for no change.
    /// Supply integer tokens directly when the sentinel cannot round-trip through f64.
    pub fn nodata_view(
        &self,
        nd: f64,
        exact_i64: Option<i64>,
        exact_u64: Option<u64>,
    ) -> Option<Self> {
        // NaN is no data whatever the file says, so a NaN override over no nodata is no change.
        // The file's value is compared at full f64/64-bit integer precision so large integer
        // nodata overrides (> 2^24 and > 2^53) are never rounded.
        let (nd_i64, nd_u64) = resolve_exact_nodata_ints(nd, exact_i64, exact_u64);
        let same = match self.index.nodata_f64.or(self.index.nodata.map(f64::from)) {
            Some(own) => {
                // Naming the file's own value still has to apply it beside a mask.
                !self
                    .index
                    .ifds
                    .iter()
                    .any(|ifd| self.mask_replaces_nodata(ifd))
                    && (own == nd || (own.is_nan() && nd.is_nan()))
                    && self.index.nodata_i64 == nd_i64
                    && self.index.nodata_u64 == nd_u64
            }
            None => {
                nd.is_nan()
                    && !self.index.ifds.iter().any(|ifd| {
                        ifd.alpha_channel().is_some()
                            && cogzilla_codec::TileNodata::from_f64(Some(nd))
                                .replaces_alpha(ifd.sample_type)
                    })
            }
        };
        if same {
            // Preserve explicit exact 64-bit override provenance (without allocating a new block
            // cache id) when the caller explicitly requested an exact integer matching on-disk
            // metadata, so downstream narrowed f64 forwarding cannot overwrite it (#3330).
            if (exact_i64.is_some() || exact_u64.is_some()) && !self.nodata_overridden {
                return Some(Self {
                    id: self.id,
                    source_id: self.source_id,
                    sparse_fill: self.sparse_fill,
                    sparse_fill_scalar: self.sparse_fill_scalar,
                    physical_fill: self.physical_fill,
                    nodata_overridden: true,
                    uri: self.uri.clone(),
                    index: Arc::clone(&self.index),
                    validator: self.validator.clone(),
                    wgs84_bounds: self
                        .wgs84_bounds
                        .get()
                        .copied()
                        .map(std::sync::OnceLock::from)
                        .unwrap_or_default(),
                    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
                    physical_indices: self.physical_indices.clone(),
                    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
                    source: self.source.clone(),
                    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
                    freshness: self.freshness.as_ref().map(SourceFreshness::snapshot),
                });
            }
            return None;
        }
        // GDAL fills an unwritten tile with the file's immutable physical nodata (0 with none);
        // under an override that is data unless it matches the override itself or the file is
        // masked/NaN. Derive from `self.physical_fill` so nested views (`7 -> 10 -> 12`) and
        // direct views (`7 -> 12`) agree and preserve exact 64-bit integers (#3353).
        let override_scalar = if let Some(u) = nd_u64 {
            cogzilla_raster::ScalarValue::U64(u)
        } else if let Some(i) = nd_i64 {
            cogzilla_raster::ScalarValue::I64(i)
        } else {
            cogzilla_raster::ScalarValue::F64(nd)
        };
        let sparse_fill_scalar = self
            .physical_fill
            .filter(|phys| !phys.exact_eq(override_scalar));
        let sparse_fill = sparse_fill_scalar.map(cogzilla_raster::ScalarValue::as_f64);
        let mut index = (*self.index).clone();
        index.nodata = Some(nd as f32);
        index.nodata_f64 = Some(nd);
        index.nodata_i64 = nd_i64;
        index.nodata_u64 = nd_u64;
        Some(Self {
            id: next_dataset_id(),
            source_id: self.source_id,
            sparse_fill,
            sparse_fill_scalar,
            physical_fill: self.physical_fill,
            nodata_overridden: true,
            uri: self.uri.clone(),
            index: Arc::new(index),
            validator: self.validator.clone(),
            wgs84_bounds: self
                .wgs84_bounds
                .get()
                .copied()
                .map(std::sync::OnceLock::from)
                .unwrap_or_default(),
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            physical_indices: self.physical_indices.clone(),
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            source: self.source.clone(),
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            freshness: self.freshness.as_ref().map(SourceFreshness::snapshot),
        })
    }

    /// Construct a view of this dataset with an external RPC00B sensor model attached,
    /// preserving `source_id` and immutable physical/sparse fill metadata (#3353).
    /// Returns `None` if `rpc` is invalid or already attached.
    pub fn rpc_view(&self, rpc: cogzilla_tiff::RpcCoeffs) -> Option<Self> {
        if !rpc.is_valid() {
            return None;
        }
        if self.index.rpc.as_deref() == Some(&rpc) {
            return None;
        }
        let mut index = (*self.index).clone();
        index.attach_rpc(rpc);
        Some(Self {
            id: next_dataset_id(),
            source_id: self.source_id,
            sparse_fill: self.sparse_fill,
            sparse_fill_scalar: self.sparse_fill_scalar,
            physical_fill: self.physical_fill,
            nodata_overridden: self.nodata_overridden,
            uri: self.uri.clone(),
            index: Arc::new(index),
            validator: self.validator.clone(),
            wgs84_bounds: std::sync::OnceLock::new(),
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            physical_indices: self.physical_indices.clone(),
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            source: self.source.clone(),
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            freshness: self.freshness.as_ref().map(SourceFreshness::snapshot),
        })
    }

    /// Construct a view whose only band is the internal mask of this dataset, zero where invalid,
    /// on the same grid. Leaves out levels without a mask. `None` without any.
    pub fn mask_view(&self) -> Option<Self> {
        if self.index.ifds.iter().all(|ifd| ifd.mask_ifd.is_none()) {
            return None;
        }
        let as_image = |ifd: &cogzilla_tiff::IfdMeta| {
            let mask = ifd.mask_ifd.as_deref()?;
            let sample_type = if mask.bits_per_sample == 1 {
                cogzilla_raster::SampleType::Uint1
            } else {
                cogzilla_raster::SampleType::Uint8
            };
            let planar_config = cogzilla_tiff::PlanarConfig::Chunky;
            Some(cogzilla_tiff::IfdMeta {
                width: mask.width,
                height: mask.height,
                tile_width: mask.tile_width,
                tile_height: mask.tile_height,
                tiles_across: mask.tiles_across,
                tiles_down: mask.tiles_down,
                sample_type,
                samples_per_pixel: 1,
                planar_config,
                compression: mask.compression,
                predictor: mask.predictor,
                photometric: 1,
                extra_samples: Vec::new(),
                jpeg_tables: None,
                mask_ifd: None,
                is_stripped: mask.is_stripped,
                layout: cogzilla_tiff::BlockLayout {
                    tile_width: mask.tile_width,
                    tile_height: mask.tile_height,
                    sample_type,
                    samples_per_pixel: 1,
                    planar_config,
                    compression: mask.compression,
                    predictor: mask.predictor,
                    byte_order: ifd.layout.byte_order,
                    photometric: 1,
                    extra_samples: Vec::new(),
                    jpeg_tables: None,
                    is_stripped: mask.is_stripped,
                    ycbcr: None,
                },
                pixel_to_crs: ifd.pixel_to_crs,
                crs_to_pixel: ifd.crs_to_pixel,
                gcp_poly: ifd.gcp_poly.clone(),
                tile_offsets: mask.tile_offsets.clone(),
                tile_byte_counts: mask.tile_byte_counts.clone(),
            })
        };
        let mut index = (*self.index).clone();
        index.ifds = self.index.ifds.iter().filter_map(as_image).collect();
        index.nodata = None;
        index.nodata_f64 = None;
        index.nodata_i64 = None;
        index.nodata_u64 = None;
        index.color_map = None;
        Some(Self {
            source_id: self.source_id,
            validator: self.validator.clone(),
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            source: self.source.clone(),
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            freshness: self.freshness.as_ref().map(SourceFreshness::snapshot),
            ..Self::from_index(next_dataset_id(), self.uri.clone(), index)
        })
    }

    /// Construct a store-agnostic [`OpenedCog`] from an already-parsed [`CogIndex`].
    pub fn from_index(id: u64, uri: impl Into<String>, index: CogIndex) -> Self {
        let physical_fill = physical_sparse_fill(&index);
        let sparse_fill_scalar = default_sparse_fill(&index);
        let sparse_fill = sparse_fill_scalar.map(cogzilla_raster::ScalarValue::as_f64);
        #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
        let n_ifds = index.ifds.len();
        Self {
            id,
            source_id: id,
            sparse_fill,
            sparse_fill_scalar,
            physical_fill,
            nodata_overridden: false,
            uri: uri.into(),
            index: Arc::new(index),
            validator: None,
            wgs84_bounds: std::sync::OnceLock::new(),
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            physical_indices: Arc::from_iter((0..n_ifds).map(|_| std::sync::OnceLock::new())),
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            source: None,
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            freshness: None,
        }
    }

    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    pub(crate) fn physical_index_for_ifd(
        &self,
        ifd_idx: usize,
    ) -> Option<&Arc<PhysicalBlockIndex>> {
        let ifd = self.index.ifds.get(ifd_idx)?;
        let cell = self.physical_indices.get(ifd_idx)?;
        Some(cell.get_or_init(|| {
            Arc::new(PhysicalBlockIndex::build(
                &ifd.tile_offsets,
                &ifd.tile_byte_counts,
            ))
        }))
    }

    /// Return the cached WGS84 `[min_lon, min_lat, max_lon, max_lat]` bounds for this opened
    /// COG, computing them once via `compute` on the first call (#955).
    #[inline]
    pub fn cached_wgs84_bounds(&self, compute: impl FnOnce() -> [f64; 4]) -> [f64; 4] {
        *self.wgs84_bounds.get_or_init(compute)
    }

    /// Compute the TIFF tile or strip indices covering pixel window `[x0..x1, y0..y1]` in IFD
    /// `ifd_idx`.
    ///
    /// Coordinates are half-open (`x0..x1`, `y0..y1`) and clamped to the IFD dimensions; an
    /// out-of-range `ifd_idx` or empty/inverted window returns an empty `Vec`. For planar TIFFs
    /// (`PlanarConfig::Planar`), indices for every band plane (`0..samples_per_pixel`) are
    /// returned in plane-major, then row-major order. The returned indices can be passed directly
    /// (wrapped in `Some`) to `CogStore::get_blocks` or [`fetch_cog_blocks_with_store`].
    pub fn block_indices_for_window(
        &self,
        ifd_idx: usize,
        x0: u32,
        y0: u32,
        x1: u32,
        y1: u32,
    ) -> Vec<u32> {
        self.window_indices(ifd_idx, [x0, y0, x1, y1])
            .into_iter()
            .flatten()
            .collect()
    }

    pub(super) fn window_indices(
        &self,
        ifd_idx: usize,
        [x0, y0, x1, y1]: [u32; 4],
    ) -> Option<impl Iterator<Item = u32> + '_> {
        let ifd = self.index.ifds.get(ifd_idx)?;
        if ifd.width == 0
            || ifd.height == 0
            || ifd.tile_width == 0
            || ifd.tile_height == 0
            || ifd.tiles_across == 0
            || ifd.tiles_down == 0
        {
            return None;
        }
        let x_start = x0.min(ifd.width);
        let x_end = x1.min(ifd.width);
        let y_start = y0.min(ifd.height);
        let y_end = y1.min(ifd.height);
        if x_start >= x_end || y_start >= y_end {
            return None;
        }
        let tx0 = (x_start / ifd.tile_width).min(ifd.tiles_across - 1);
        let tx1 = ((x_end - 1) / ifd.tile_width).min(ifd.tiles_across - 1);
        let ty0 = (y_start / ifd.tile_height).min(ifd.tiles_down - 1);
        let ty1 = ((y_end - 1) / ifd.tile_height).min(ifd.tiles_down - 1);

        let planes: u16 = match ifd.planar_config {
            cogzilla_tiff::PlanarConfig::Chunky => 1,
            cogzilla_tiff::PlanarConfig::Planar => ifd.samples_per_pixel,
        };
        Some((0..planes).flat_map(move |band| {
            (ty0..=ty1).flat_map(move |ty| {
                (tx0..=tx1).filter_map(move |tx| u32::try_from(ifd.tile_index(tx, ty, band)).ok())
            })
        }))
    }

    /// Attach the remote validator used for conditional reads.
    pub fn with_validator(mut self, validator: Option<crate::backend::RemoteValidator>) -> Self {
        self.validator = validator;
        self
    }

    /// Validator used to pin reads to this object version.
    pub fn remote_validator(&self) -> Option<&crate::backend::RemoteValidator> {
        self.validator.as_ref()
    }

    /// Native backend attached to this handle, when opened by a store.
    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    pub fn source(&self) -> Option<&CogSource> {
        self.source.as_ref()
    }

    /// Share disk blocks across opens only when a strong ETag identifies the bytes.
    /// Local files bypass the disk cache.
    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    pub fn disk_cache_uri(&self) -> Option<std::borrow::Cow<'_, str>> {
        match self.freshness.as_ref()? {
            SourceFreshness::Local { .. } => None,
            SourceFreshness::Remote {
                store_id,
                mount_id,
                validator,
                ..
            } => {
                static PROCESS_NONCE: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
                let nonce = || {
                    *PROCESS_NONCE.get_or_init(|| {
                        let nanos = std::time::SystemTime::now()
                            .duration_since(std::time::UNIX_EPOCH)
                            .map(|d| d.as_nanos() as u64)
                            .unwrap_or(0);
                        nanos ^ ((std::process::id() as u64).rotate_left(32))
                    })
                };
                match validator.strong_etag() {
                    Some(tag) => match mount_id {
                        Some(mid) => Some(std::borrow::Cow::Owned(format!(
                            "{}#m={:x}-{mid}-v={tag}",
                            self.uri,
                            nonce()
                        ))),
                        None => Some(std::borrow::Cow::Owned(format!("{}#v={tag}", self.uri))),
                    },
                    None => {
                        let n = nonce();
                        match mount_id {
                            Some(mid) => Some(std::borrow::Cow::Owned(format!(
                                "{}#m={n:x}-{mid}-g={store_id}-{}",
                                self.uri, self.id
                            ))),
                            None => Some(std::borrow::Cow::Owned(format!(
                                "{}#g={n:x}-{store_id}-{}",
                                self.uri, self.id
                            ))),
                        }
                    }
                }
            }
        }
    }
}

/// Build or fetch from `cache` the shared fill tile for an unwritten (`byte_count == 0`) sparse
/// tile of `cog`'s IFD `ifd_idx`.
pub(crate) fn sparse_tile_for_cog(
    cache: &SingleflightBlockCache,
    cog: &OpenedCog,
    ifd_idx: usize,
) -> Option<Arc<DecodedTile>> {
    let fill = cog.sparse_fill_scalar?;
    let key = BlockKey {
        dataset_id: cog.source_id,
        ifd_idx,
        tile_idx: u32::MAX,
    };
    if let Some(t) = cache.try_get_fast(&key) {
        return Some(t);
    }
    let ifd = &cog.index.ifds[ifd_idx];
    let tile = Arc::new(synthetic_tile_for_ifd_scalar(
        ifd,
        ifd.tile_height,
        Some(fill),
    ));
    cache.insert_ready(key, tile.clone());
    Some(tile)
}
