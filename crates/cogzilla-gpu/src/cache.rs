use std::collections::HashMap;
use std::hash::Hash;
use std::sync::{Arc, Mutex};

use cogzilla_raster::DecodeMask;

use crate::context::GpuError;
use crate::expr::GpuMultiBandSlab;
use crate::resample::GpuSlab;

/// Cache key identifying a decoded raster block/slab resident on the GPU.
///
/// `domain` separates source families (`DOMAIN_COG`, `DOMAIN_ZARR`) so 64-bit `dataset_id`
/// values can never collide across backends. `dataset_id` is a collision-free 64-bit
/// dataset + freshness/epoch + slice + override identity hash (e.g. a COG `cog_id`, or a
/// Zarr hash over store URL/validator, array path, slice selection, `lon_wrap_shift`, and
/// `scale_offset` / `nodata_override`). `decode_mask` separates masked (`DecodeMask::Apply`)
/// and unmasked (`DecodeMask::Bypass`) decodes of the same IFD. `tx` / `ty` hold full 32-bit
/// block origins and `grid_w` / `grid_h` hold full 32-bit block-grid extents.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SlabKey {
    pub domain: u8,
    pub dataset_id: u64,
    pub ifd_idx: u16,
    pub decode_mask: DecodeMask,
    pub band: u16,
    pub tx: u32,
    pub ty: u32,
    pub grid_w: u32,
    pub grid_h: u32,
}

impl SlabKey {
    pub const DOMAIN_COG: u8 = 0;
    pub const DOMAIN_ZARR: u8 = 1;
}

#[derive(Debug, Clone, Copy, Default)]
pub struct GpuCacheStats {
    pub entries: usize,
    pub used_bytes: usize,
    pub max_bytes: usize,
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
}

struct LruEntry<V> {
    value: Arc<V>,
    bytes: usize,
    last_used: u64,
}

struct LruInner<K, V> {
    map: HashMap<K, LruEntry<V>>,
    used_bytes: usize,
    max_bytes: usize,
    tick: u64,
    hits: u64,
    misses: u64,
    evictions: u64,
}

struct LruByteCache<K, V> {
    inner: Mutex<LruInner<K, V>>,
}

impl<K: Eq + Hash + Copy, V> LruByteCache<K, V> {
    fn new(max_bytes: usize) -> Self {
        Self {
            inner: Mutex::new(LruInner {
                map: HashMap::new(),
                used_bytes: 0,
                max_bytes: max_bytes.max(1024 * 1024),
                tick: 0,
                hits: 0,
                misses: 0,
                evictions: 0,
            }),
        }
    }

    fn stats(&self) -> GpuCacheStats {
        let g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        GpuCacheStats {
            entries: g.map.len(),
            used_bytes: g.used_bytes,
            max_bytes: g.max_bytes,
            hits: g.hits,
            misses: g.misses,
            evictions: g.evictions,
        }
    }

    fn get(&self, key: &K) -> Option<Arc<V>> {
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let next_tick = g.tick.wrapping_add(1);
        g.tick = next_tick;
        if let Some(entry) = g.map.get_mut(key) {
            entry.last_used = next_tick;
            let value = Arc::clone(&entry.value);
            g.hits += 1;
            Some(value)
        } else {
            g.misses += 1;
            None
        }
    }

    fn insert(&self, key: K, value: Arc<V>, bytes: usize) {
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if bytes > g.max_bytes {
            return;
        }
        if let Some(old) = g.map.remove(&key) {
            g.used_bytes = g.used_bytes.saturating_sub(old.bytes);
        }
        while g.used_bytes.saturating_add(bytes) > g.max_bytes && !g.map.is_empty() {
            let lru_key = g
                .map
                .iter()
                .min_by_key(|(_, e)| e.last_used)
                .map(|(k, _)| *k);
            if let Some(ek) = lru_key
                && let Some(removed) = g.map.remove(&ek)
            {
                g.used_bytes = g.used_bytes.saturating_sub(removed.bytes);
                g.evictions += 1;
            } else {
                break;
            }
        }
        let next_tick = g.tick.wrapping_add(1);
        g.tick = next_tick;
        g.used_bytes = g.used_bytes.saturating_add(bytes);
        g.map.insert(
            key,
            LruEntry {
                value,
                bytes,
                last_used: next_tick,
            },
        );
    }

    fn clear(&self) {
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        g.map.clear();
        g.used_bytes = 0;
    }

    fn retain_keys(&self, keep: impl Fn(&K) -> bool) {
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let mut removed = 0usize;
        g.map.retain(|k, entry| {
            if keep(k) {
                true
            } else {
                removed = removed.saturating_add(entry.bytes);
                false
            }
        });
        g.used_bytes = g.used_bytes.saturating_sub(removed);
    }
}

/// Thread-safe byte-bounded LRU cache of GPU-resident `GpuSlab` buffers.
///
/// Uploading a decoded COG block once and keeping it resident in VRAM / unified memory
/// eliminates host->device copy overhead across overlapping tiles, zoom levels, and styling changes.
pub struct GpuSlabCache {
    inner: LruByteCache<SlabKey, GpuSlab>,
}

impl std::fmt::Debug for GpuSlabCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GpuSlabCache")
            .field("stats", &self.stats())
            .finish_non_exhaustive()
    }
}

impl GpuSlabCache {
    pub fn new(max_bytes: usize) -> Self {
        Self {
            inner: LruByteCache::new(max_bytes),
        }
    }

    pub fn stats(&self) -> GpuCacheStats {
        self.inner.stats()
    }

    pub fn get(&self, key: &SlabKey) -> Option<Arc<GpuSlab>> {
        self.inner.get(key)
    }

    pub fn insert(&self, key: SlabKey, slab: Arc<GpuSlab>) {
        let bytes = (slab.height as usize)
            .saturating_mul(slab.stride as usize)
            .saturating_mul(std::mem::size_of::<f32>());
        self.inner.insert(key, slab, bytes);
    }

    /// Look up `key`, or upload `data` on miss and cache the resulting `GpuSlab`.
    pub fn get_or_upload(
        &self,
        key: SlabKey,
        data: &[f32],
        width: u32,
        height: u32,
        stride: u32,
        device: &wgpu::Device,
    ) -> Result<Arc<GpuSlab>, GpuError> {
        if let Some(hit) = self.get(&key) {
            return Ok(hit);
        }
        let slab = Arc::new(GpuSlab::upload(device, data, width, height, stride)?);
        self.insert(key, Arc::clone(&slab));
        Ok(slab)
    }

    pub fn clear(&self) {
        self.inner.clear();
    }

    /// Evict all GPU slabs belonging to `dataset_id`.
    pub fn evict_dataset(&self, dataset_id: u64) {
        self.inner.retain_keys(|k| k.dataset_id != dataset_id);
    }
}

/// Cache key identifying a stacked multi-band `GpuMultiBandSlab` resident on the GPU.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct MultiBandSlabKey {
    pub domain: u8,
    pub dataset_id: u64,
    pub ifd_idx: u16,
    pub decode_mask: DecodeMask,
    pub num_bands: u8,
    pub bands: [u16; 8],
    pub tx: u32,
    pub ty: u32,
    pub grid_w: u32,
    pub grid_h: u32,
}

/// Thread-safe byte-bounded LRU cache of GPU-resident `GpuMultiBandSlab` buffers.
///
/// Eliminates repeated CPU multi-band stitching and host->device PCIe uploads across warm
/// `CustomExpr` (NDVI/EVI/SAR) and 3-band `RGB` tile, preview, and bounding-box renders.
pub struct GpuMultiBandCache {
    inner: LruByteCache<MultiBandSlabKey, GpuMultiBandSlab>,
}

impl std::fmt::Debug for GpuMultiBandCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GpuMultiBandCache")
            .field("stats", &self.stats())
            .finish_non_exhaustive()
    }
}

impl GpuMultiBandCache {
    pub fn new(max_bytes: usize) -> Self {
        Self {
            inner: LruByteCache::new(max_bytes),
        }
    }

    pub fn stats(&self) -> GpuCacheStats {
        self.inner.stats()
    }

    pub fn get(&self, key: &MultiBandSlabKey) -> Option<Arc<GpuMultiBandSlab>> {
        self.inner.get(key)
    }

    pub fn insert(&self, key: MultiBandSlabKey, slab: Arc<GpuMultiBandSlab>) {
        let bytes = (slab.num_bands as usize)
            .saturating_mul(slab.band_stride as usize)
            .saturating_mul(std::mem::size_of::<f32>());
        self.inner.insert(key, slab, bytes);
    }

    pub fn clear(&self) {
        self.inner.clear();
    }

    /// Evict all GPU slabs belonging to `dataset_id`.
    pub fn evict_dataset(&self, dataset_id: u64) {
        self.inner.retain_keys(|k| k.dataset_id != dataset_id);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpu_slab_cache_lru_eviction_and_stats() {
        let Some(ctx) = crate::context::test_gpu_context("gpu_slab_cache_lru_eviction_and_stats") else {
            return;
        };
        // Each 512x512 f32 slab is 1 MiB; cap at 2 MiB so 3rd insert evicts LRU.
        let cache = GpuSlabCache::new(2 * 1024 * 1024);
        let data = vec![1.0f32; 512 * 512];

        let k0 = SlabKey { domain: SlabKey::DOMAIN_COG, dataset_id: 1, ifd_idx: 0, decode_mask: DecodeMask::Apply, band: 0, tx: 0, ty: 0, grid_w: 1, grid_h: 1 };
        let k1 = SlabKey { domain: SlabKey::DOMAIN_COG, dataset_id: 1, ifd_idx: 0, decode_mask: DecodeMask::Apply, band: 0, tx: 1, ty: 0, grid_w: 1, grid_h: 1 };
        let k2 = SlabKey { domain: SlabKey::DOMAIN_COG, dataset_id: 1, ifd_idx: 0, decode_mask: DecodeMask::Apply, band: 0, tx: 2, ty: 0, grid_w: 1, grid_h: 1 };

        let _ = cache.get_or_upload(k0, &data, 512, 512, 512, &ctx.device).unwrap();
        let _ = cache.get_or_upload(k1, &data, 512, 512, 512, &ctx.device).unwrap();
        // Touch k0 so k1 becomes LRU
        assert!(cache.get(&k0).is_some());
        let _ = cache.get_or_upload(k2, &data, 512, 512, 512, &ctx.device).unwrap();

        let st = cache.stats();
        assert_eq!(st.entries, 2);
        assert_eq!(st.evictions, 1);
        assert_eq!(st.hits, 1);
        assert_eq!(st.misses, 3);
        assert!(cache.get(&k0).is_some());
        assert!(cache.get(&k1).is_none());
        assert!(cache.get(&k2).is_some());
    }

    #[test]
    fn slab_key_domain_constants_and_field_distinctness() {
        use std::collections::HashSet;

        assert_ne!(SlabKey::DOMAIN_COG, SlabKey::DOMAIN_ZARR);

        let base = SlabKey {
            domain: SlabKey::DOMAIN_COG,
            dataset_id: 42,
            ifd_idx: 1,
            decode_mask: DecodeMask::Apply,
            band: 2,
            tx: 10,
            ty: 20,
            grid_w: 4,
            grid_h: 4,
        };
        let variants = [
            base,
            SlabKey {
                domain: SlabKey::DOMAIN_ZARR,
                ..base
            },
            SlabKey {
                dataset_id: u64::MAX,
                ..base
            },
            SlabKey {
                ifd_idx: u16::MAX,
                ..base
            },
            SlabKey {
                decode_mask: DecodeMask::Bypass,
                ..base
            },
            SlabKey {
                band: u16::MAX,
                ..base
            },
            SlabKey {
                tx: u32::MAX,
                ..base
            },
            SlabKey {
                ty: u32::MAX,
                ..base
            },
            SlabKey {
                grid_w: u32::MAX,
                ..base
            },
            SlabKey {
                grid_h: u32::MAX,
                ..base
            },
        ];

        let set: HashSet<SlabKey> = variants.into_iter().collect();
        assert_eq!(set.len(), variants.len());
    }

    #[test]
    fn multi_band_slab_key_distinctness_and_band_order_sensitivity() {
        use std::collections::HashSet;

        let base = MultiBandSlabKey {
            domain: SlabKey::DOMAIN_COG,
            dataset_id: 7,
            ifd_idx: 0,
            decode_mask: DecodeMask::Apply,
            num_bands: 3,
            bands: [1, 2, 3, 0, 0, 0, 0, 0],
            tx: 0,
            ty: 0,
            grid_w: 2,
            grid_h: 2,
        };
        let reordered_bands = MultiBandSlabKey {
            bands: [3, 2, 1, 0, 0, 0, 0, 0],
            ..base
        };
        let different_count = MultiBandSlabKey {
            num_bands: 4,
            ..base
        };
        let different_domain = MultiBandSlabKey {
            domain: SlabKey::DOMAIN_ZARR,
            ..base
        };
        let different_mask = MultiBandSlabKey {
            decode_mask: DecodeMask::Bypass,
            ..base
        };

        let set: HashSet<MultiBandSlabKey> = [
            base,
            reordered_bands,
            different_count,
            different_domain,
            different_mask,
        ]
        .into_iter()
        .collect();
        assert_eq!(set.len(), 5);
    }

    #[test]
    fn lru_byte_cache_enforces_min_capacity_and_rejects_oversized_entries() {
        let default_stats = GpuCacheStats::default();
        assert_eq!(default_stats.entries, 0);
        assert_eq!(default_stats.used_bytes, 0);
        assert_eq!(default_stats.max_bytes, 0);
        assert_eq!(default_stats.hits, 0);
        assert_eq!(default_stats.misses, 0);
        assert_eq!(default_stats.evictions, 0);

        // Capacities below 1 MiB clamp up to 1 MiB.
        let cache: LruByteCache<SlabKey, u32> = LruByteCache::new(0);
        assert_eq!(cache.stats().max_bytes, 1024 * 1024);

        let k_fit = SlabKey {
            domain: SlabKey::DOMAIN_COG,
            dataset_id: 1,
            ifd_idx: 0,
            decode_mask: DecodeMask::Apply,
            band: 0,
            tx: 0,
            ty: 0,
            grid_w: 1,
            grid_h: 1,
        };
        let k_huge = SlabKey { tx: 1, ..k_fit };

        cache.insert(k_fit, Arc::new(10), 512 * 1024);
        // Oversized entry (> 1 MiB) is ignored and must not evict existing entries.
        cache.insert(k_huge, Arc::new(99), 1024 * 1024 + 1);

        let st = cache.stats();
        assert_eq!(st.entries, 1);
        assert_eq!(st.used_bytes, 512 * 1024);
        assert_eq!(st.evictions, 0);
        assert_eq!(cache.get(&k_fit).as_deref(), Some(&10));
        assert!(cache.get(&k_huge).is_none());
    }

    #[test]
    fn lru_byte_cache_eviction_replacement_clear_and_retain_keys() {
        let mib = 1024 * 1024;
        let cache: LruByteCache<SlabKey, u32> = LruByteCache::new(2 * mib);

        let mk = |dataset_id, tx| SlabKey {
            domain: SlabKey::DOMAIN_COG,
            dataset_id,
            ifd_idx: 0,
            decode_mask: DecodeMask::Apply,
            band: 0,
            tx,
            ty: 0,
            grid_w: 1,
            grid_h: 1,
        };
        let k0 = mk(1, 0);
        let k1 = mk(1, 1);
        let k2 = mk(2, 0);

        cache.insert(k0, Arc::new(100), mib);
        cache.insert(k1, Arc::new(200), mib);
        // Replacing an existing key updates bytes without counting as an eviction.
        cache.insert(k0, Arc::new(101), mib / 2);
        assert_eq!(cache.stats().used_bytes, mib + mib / 2);
        assert_eq!(cache.stats().evictions, 0);
        assert_eq!(cache.get(&k0).as_deref(), Some(&101));

        // Inserting k2 (1 MiB) exceeds 2 MiB -> evicts LRU (k1, since k0 was just hit).
        cache.insert(k2, Arc::new(300), mib);
        assert_eq!(cache.stats().evictions, 1);
        assert!(cache.get(&k1).is_none());
        assert_eq!(cache.get(&k0).as_deref(), Some(&101));
        assert_eq!(cache.get(&k2).as_deref(), Some(&300));

        // retain_keys evicts only dataset 1, keeping dataset 2 and adjusting used_bytes.
        cache.retain_keys(|k| k.dataset_id != 1);
        assert_eq!(cache.stats().entries, 1);
        assert_eq!(cache.stats().used_bytes, mib);
        assert!(cache.get(&k0).is_none());
        assert_eq!(cache.get(&k2).as_deref(), Some(&300));

        // clear resets entries and used_bytes while preserving cumulative counters.
        let before_clear = cache.stats();
        cache.clear();
        let after_clear = cache.stats();
        assert_eq!(after_clear.entries, 0);
        assert_eq!(after_clear.used_bytes, 0);
        assert_eq!(after_clear.hits, before_clear.hits);
        assert_eq!(after_clear.misses, before_clear.misses);
        assert_eq!(after_clear.evictions, before_clear.evictions);
    }
}
