//! Overview-backed COG quantile `rescale=auto` / `rescale=p<lo>,p<hi>` resolver (#730).

use std::sync::Arc;

use cogzilla_io::{CoarseBlockSample, OpenedCog};
use cogzilla_kernel::{ExprProgram, SpectralExpr};
use cogzilla_raster::SampleType;

use crate::algorithms::{AlgorithmId, AlgorithmKind, lookup_algorithm};
use crate::block_store::CogBlockStore;
use crate::context::TilerContext;
use crate::error::TilerError;
use crate::array_type::default_rescale_for_dtype;
use crate::algorithm_math;
use crate::style::resolve::compose_algorithm_over_expression;

use super::{
    AutoChannel, MAX_SAMPLE_BLOCKS, cog_validator_tag, range_from_sketch, resolve_stack_slot,
    sample_channel_from_preloaded,
};

/// Rescale specification slot: either a fixed numeric `(min, max)` or percentile `(p_lo, p_hi)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum RescaleInput {
    Numeric(f32, f32),
    Percentile(f32, f32),
}

impl RescaleInput {
    pub fn is_percentile(&self) -> bool {
        matches!(self, Self::Percentile(_, _))
    }
}

/// Query parameters required to build [`AutoChannel`]s for COG percentile rescale resolution.
#[derive(Debug, Clone)]
pub struct AutoChannelQuery {
    pub algorithm: Option<String>,
    pub expr_raw: Option<String>,
    pub expr_op_budget: usize,
    pub bidx: Vec<u16>,
    pub cast_dtype: Option<String>,
    pub threshold: f32,
    pub unscale: bool,
    pub nodata: Option<f64>,
    pub band_math_type: Option<SampleType>,
}

fn format_resolved_etag(specs: &[RescaleInput], tag: &str) -> String {
    let mut s = format!("ar:{tag}:");
    for (i, r) in specs.iter().enumerate() {
        if i > 0 {
            s.push(';');
        }
        if let RescaleInput::Numeric(a, b) = *r {
            s.push_str(&format!("{:08x},{:08x}", a.to_bits(), b.to_bits()));
        }
    }
    s
}

fn build_auto_channels(
    pq: &AutoChannelQuery,
    default_bands: u16,
    sample_type: SampleType,
) -> Result<(Vec<AutoChannel>, bool), TilerError> {
    if let Some(composed) = compose_algorithm_over_expression(
        pq.algorithm.as_deref(),
        pq.expr_raw.as_deref(),
        pq.band_math_type,
        pq.unscale,
        pq.cast_dtype.as_deref(),
        pq.threshold,
        Some(sample_type),
    )? {
        let mut next = pq.clone();
        next.expr_raw = Some(composed.expr_raw);
        next.expr_op_budget = composed.expr_op_budget;
        next.algorithm = None;
        return build_auto_channels(&next, default_bands, sample_type);
    }
    if let Some(def) = pq.algorithm.as_deref().and_then(lookup_algorithm) {
        if def.kind == AlgorithmKind::Dem {
            return Err(TilerError::BadRequest(format!(
                "rescale=auto / percentile rescale is not supported with terrain/DEM algorithm '{}'",
                def.name
            )));
        }
        let alg_lower = def.name.to_ascii_lowercase();
        let alg = alg_lower.as_str();
        let bands: Vec<u16> = if !pq.bidx.is_empty() {
            pq.bidx.clone()
        } else {
            (1..=default_bands.clamp(1, 16)).collect()
        };
        let whole = algorithm_math::whole_numbers(sample_type, pq.unscale);
        let source_range = default_rescale_for_dtype(sample_type, true);
        if matches!(
            def.id,
            AlgorithmId::Cast | AlgorithmId::Ceil | AlgorithmId::Floor
        ) && bands.len() >= 3
        {
            let mut ch = Vec::with_capacity(3);
            for &b in &bands[..3] {
                let (expr, range) =
                    algorithm_math::integer_band(alg, b, whole, pq.cast_dtype.as_deref());
                let prog = ExprProgram::compile(&expr).map_err(TilerError::BadRequest)?;
                ch.push(AutoChannel::Expr {
                    raw: expr,
                    prog,
                    fallback: range.unwrap_or(source_range),
                });
            }
            return Ok((ch, true));
        }
        let expr_str = algorithm_math::band_math(
            alg,
            &bands,
            whole,
            pq.cast_dtype.as_deref(),
            pq.threshold,
        )
        .map_err(TilerError::BadRequest)?;
        let fallback = match def.id {
            AlgorithmId::NormalizedIndex => (-1.0, 1.0),
            AlgorithmId::Cast | AlgorithmId::Ceil | AlgorithmId::Floor => {
                algorithm_math::integer_band(alg, bands[0], whole, pq.cast_dtype.as_deref())
                    .1
                    .unwrap_or(source_range)
            }
            AlgorithmId::Bitonal => (0.0, 255.0),
            AlgorithmId::Sum => (source_range.0, source_range.1 * bands.len() as f32),
            _ => source_range,
        };
        let prog = ExprProgram::compile(&expr_str).map_err(TilerError::BadRequest)?;
        return Ok((
            vec![AutoChannel::Expr {
                raw: expr_str,
                prog,
                fallback,
            }],
            false,
        ));
    }

    if let Some(raw_expr) = &pq.expr_raw {
        if let Some(preset) = SpectralExpr::from_str_opt(raw_expr) {
            return match preset {
                SpectralExpr::Db => {
                    let b = pq.bidx.first().copied().unwrap_or(1);
                    Ok((
                        vec![AutoChannel::Spectral1 {
                            expr: preset,
                            band_1based: b,
                            fallback: (-25.0, 0.0),
                        }],
                        false,
                    ))
                }
                SpectralExpr::SarRgb => {
                    let bs = if pq.bidx.len() >= 2 {
                        [pq.bidx[0], pq.bidx[1]]
                    } else {
                        [1, 2]
                    };
                    Ok((
                        vec![
                            AutoChannel::SarRgb {
                                bands: bs,
                                component: 0,
                                fallback: (-20.0, 0.0),
                            },
                            AutoChannel::SarRgb {
                                bands: bs,
                                component: 1,
                                fallback: (-25.0, -5.0),
                            },
                            AutoChannel::SarRgb {
                                bands: bs,
                                component: 2,
                                fallback: (0.0, 15.0),
                            },
                        ],
                        true,
                    ))
                }
                SpectralExpr::Evi => {
                    let bs = if pq.bidx.len() >= 3 {
                        [pq.bidx[0], pq.bidx[1], pq.bidx[2]]
                    } else {
                        [1, 2, 3]
                    };
                    Ok((
                        vec![AutoChannel::Spectral3 {
                            expr: preset,
                            bands: bs,
                            fallback: (-0.2, 0.8),
                        }],
                        false,
                    ))
                }
                _ => {
                    let bs = if pq.bidx.len() >= 2 {
                        [pq.bidx[0], pq.bidx[1]]
                    } else {
                        [1, 2]
                    };
                    Ok((
                        vec![AutoChannel::Spectral2 {
                            expr: preset,
                            bands: bs,
                            fallback: (-1.0, 1.0),
                        }],
                        false,
                    ))
                }
            };
        }

        let parts: Vec<&str> = raw_expr
            .split(';')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .collect();
        if parts.is_empty() {
            return Err(TilerError::BadRequest("empty expression".into()));
        }
        let multi_default = if parts.len() == 3 {
            default_rescale_for_dtype(sample_type, false)
        } else {
            (-1.0, 1.0)
        };
        let mut ch = Vec::with_capacity(parts.len());
        for p in parts {
            let prog = ExprProgram::compile_with_limit(p, pq.expr_op_budget)
                .map_err(TilerError::BadRequest)?;
            ch.push(AutoChannel::Expr {
                raw: p.to_string(),
                prog,
                fallback: multi_default,
            });
        }
        let is_three = ch.len() == 3;
        return Ok((ch, is_three));
    }

    if !pq.bidx.is_empty() && pq.bidx.len() != 1 && pq.bidx.len() != 3 {
        let fallback = default_rescale_for_dtype(sample_type, false);
        let ch = pq
            .bidx
            .iter()
            .map(|&b| AutoChannel::Band {
                stack_band_1based: b,
                fallback,
                cache_tag: format!("b{b}"),
            })
            .collect();
        return Ok((ch, false));
    }

    if pq.bidx.len() == 3 || (pq.bidx.is_empty() && default_bands >= 3) {
        let bs = if pq.bidx.len() == 3 {
            [pq.bidx[0], pq.bidx[1], pq.bidx[2]]
        } else {
            [1, 2, 3]
        };
        let fallback = default_rescale_for_dtype(sample_type, false);
        let ch = bs
            .iter()
            .map(|&b| AutoChannel::Band {
                stack_band_1based: b,
                fallback,
                cache_tag: format!("b{b}"),
            })
            .collect();
        return Ok((ch, true));
    }

    let b = pq.bidx.first().copied().unwrap_or(1);
    let fallback = default_rescale_for_dtype(sample_type, true);
    Ok((
        vec![AutoChannel::Band {
            stack_band_1based: b,
            fallback,
            cache_tag: format!("b{b}"),
        }],
        false,
    ))
}

/// Resolve any `RescaleInput::Percentile` entries via `tiler.auto_rescale_cache` and overview
/// block sampling, returning `Ok(Some((resolved_numeric_bounds, etag_salt)))` when percentiles
/// were resolved or `Ok(None)` when none were requested.
pub async fn resolve_cog_rescale_core<S: CogBlockStore>(
    tiler: &TilerContext<S>,
    rescale: &[RescaleInput],
    pq: &AutoChannelQuery,
    cogs: &[Arc<OpenedCog>],
    slot_bands: Option<&[u16]>,
    default_bands: u16,
    sample_type: SampleType,
) -> Result<Option<(Vec<(f32, f32)>, String)>, TilerError> {
    if !rescale.iter().any(RescaleInput::is_percentile) {
        return Ok(None);
    }
    if cogs.is_empty() {
        return Err(TilerError::BadRequest("no dataset URL provided".into()));
    }

    let (mut channels, _is_three_band) = build_auto_channels(pq, default_bands, sample_type)?;

    let target_specs: Vec<RescaleInput> = if rescale.len() == 1 && channels.len() > 1 {
        if rescale[0].is_percentile() {
            vec![rescale[0]; channels.len()]
        } else {
            return Ok(None);
        }
    } else if rescale.len() == channels.len() {
        rescale.to_vec()
    } else if channels.len() == 3 && rescale.len() > 1 {
        return Err(TilerError::BadRequest(format!(
            "rescale count ({}) does not match band count (3); expected 1 or 3 rescale ranges",
            rescale.len()
        )));
    } else if channels.len() == 1 && rescale.len() > 1 {
        return Err(TilerError::BadRequest(format!(
            "expected 1 rescale pair for single-band output, got {}",
            rescale.len()
        )));
    } else {
        let n = rescale.len().min(channels.len());
        channels.truncate(n);
        rescale[..n].to_vec()
    };

    let mut stack_sig = String::new();
    for (idx, cog) in cogs.iter().enumerate() {
        if idx > 0 {
            stack_sig.push(',');
        }
        stack_sig.push_str(&cog_validator_tag(cog));
        if let Some(sb) = slot_bands.and_then(|s| s.get(idx)) {
            stack_sig.push_str(&format!(".s{sb}"));
        }
    }

    let mut keys: Vec<Option<String>> = vec![None; channels.len()];
    let mut cached_sketches: Vec<Option<Arc<Vec<f64>>>> = vec![None; channels.len()];
    let mut per_cog_bands: Vec<Vec<u16>> = vec![Vec::new(); cogs.len()];
    let mut any_miss = false;

    for (i, (spec, ch)) in target_specs.iter().zip(&channels).enumerate() {
        if !spec.is_percentile() {
            continue;
        }
        let k = ch.cache_key(&stack_sig, pq.unscale, pq.nodata);
        if let Some(hit) = tiler.auto_rescale_cache.get_cached(&k) {
            cached_sketches[i] = Some(hit);
        } else {
            any_miss = true;
            for stack_b in ch.needed_stack_bands() {
                let (slot, actual_b) = resolve_stack_slot(stack_b, cogs, slot_bands)?;
                per_cog_bands[slot].push(actual_b);
            }
        }
        keys[i] = Some(k);
    }

    let preloaded: Option<Arc<Vec<CoarseBlockSample>>> = if any_miss {
        let mut loaded = Vec::with_capacity(cogs.len());
        for (slot, cog) in cogs.iter().enumerate() {
            if per_cog_bands[slot].is_empty() {
                loaded.push(CoarseBlockSample {
                    ifd_idx: 0,
                    tile_coords: Vec::new(),
                    planar: false,
                    planes: Vec::new(),
                    tiles: Vec::new(),
                });
            } else {
                let s = tiler
                    .store
                    .sample_coarse_blocks(
                        &tiler.block_cache,
                        &tiler.raw_block_cache,
                        cog,
                        &per_cog_bands[slot],
                        MAX_SAMPLE_BLOCKS,
                        true,
                    )
                    .await?;
                loaded.push(s);
            }
        }
        Some(Arc::new(loaded))
    } else {
        None
    };

    let mut resolved = Vec::with_capacity(channels.len());
    let mut resolved_pairs = Vec::with_capacity(channels.len());
    for (i, (spec, ch)) in target_specs.iter().zip(&channels).enumerate() {
        match *spec {
            RescaleInput::Numeric(a, b) => {
                resolved.push(RescaleInput::Numeric(a, b));
                resolved_pairs.push((a, b));
            }
            RescaleInput::Percentile(p_lo, p_hi) => {
                let sketch = if let Some(hit) = cached_sketches[i].take() {
                    hit
                } else {
                    let (Some(key), Some(pre_arc)) = (keys[i].take(), preloaded.as_ref()) else {
                        return Err(TilerError::BadRequest(
                            "internal error: missing auto-rescale key or preloaded sample".into(),
                        ));
                    };
                    let pre = Arc::clone(pre_arc);
                    let ch_clone = ch.clone();
                    let cogs_vec = cogs.to_vec();
                    let slot_vec = slot_bands.map(|s| s.to_vec());
                    let unscale = pq.unscale;
                    let source_ids: Vec<u64> = cogs.iter().map(|c| c.source_id).collect();
                    tiler
                        .auto_rescale_cache
                        .get_or_sample_from(key, &source_ids, || async move {
                            sample_channel_from_preloaded(
                                &ch_clone,
                                &cogs_vec,
                                slot_vec.as_deref(),
                                &pre,
                                unscale,
                            )
                        })
                        .await?
                };
                let (lo, hi) =
                    range_from_sketch(&sketch, f64::from(p_lo), f64::from(p_hi), ch.fallback());
                resolved.push(RescaleInput::Numeric(lo, hi));
                resolved_pairs.push((lo, hi));
            }
        }
    }

    let etag_salt = format_resolved_etag(&resolved, &stack_sig);
    Ok(Some((resolved_pairs, etag_salt)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use std::future::Future;
    use std::sync::Mutex;

    use cogzilla_codec::DecodedTile;
    use cogzilla_io::{
        ByteStore, IoError, MaybeSend, RangeResponse, RawBlockCache, RemoteValidator,
        SingleflightBlockCache,
    };
    use cogzilla_raster::{BandData, BlockStats, DecodedBand};
    use cogzilla_tiff::{
        Affine2D, BlockLayout, ByteOrder, CogIndex, Compression, GeoKeys, IfdMeta, PlanarConfig,
        Predictor,
    };

    fn default_query() -> AutoChannelQuery {
        AutoChannelQuery {
            algorithm: None,
            expr_raw: None,
            expr_op_budget: ExprProgram::MAX_OPS,
            bidx: Vec::new(),
            cast_dtype: None,
            threshold: 0.0,
            unscale: false,
            nodata: None,
            band_math_type: None,
        }
    }

    fn synthetic_cog(
        id: u64,
        samples_per_pixel: u16,
        sample_type: SampleType,
        scales: Vec<f64>,
        offsets: Vec<f64>,
        validator: Option<RemoteValidator>,
    ) -> Arc<OpenedCog> {
        let pixel_to_crs = Affine2D::from_gdal([0.0, 1.0, 0.0, 16.0, 0.0, -1.0]);
        let ifd = IfdMeta {
            width: 16,
            height: 16,
            tile_width: 16,
            tile_height: 16,
            tiles_across: 1,
            tiles_down: 1,
            samples_per_pixel,
            sample_type,
            planar_config: PlanarConfig::Chunky,
            compression: Compression::None,
            predictor: Predictor::None,
            photometric: 1,
            extra_samples: vec![],
            is_stripped: false,
            layout: BlockLayout {
                tile_width: 16,
                tile_height: 16,
                sample_type,
                samples_per_pixel,
                planar_config: PlanarConfig::Chunky,
                compression: Compression::None,
                predictor: Predictor::None,
                byte_order: ByteOrder::Little,
                photometric: 1,
                extra_samples: vec![],
                jpeg_tables: None,
                is_stripped: false,
                ycbcr: None,
            },
            tile_offsets: vec![256].into_boxed_slice(),
            tile_byte_counts: vec![256].into_boxed_slice(),
            jpeg_tables: None,
            pixel_to_crs,
            crs_to_pixel: pixel_to_crs.invert().unwrap(),
            gcp_poly: None,
            mask_ifd: None,
        };
        let scales_f32: Vec<f32> = scales.iter().map(|&v| v as f32).collect();
        let offsets_f32: Vec<f32> = offsets.iter().map(|&v| v as f32).collect();
        let index = CogIndex {
            byte_order: ByteOrder::Little,
            is_bigtiff: false,
            main_ifd_offset: 8,
            ifd_offsets: vec![8],
            geo_keys: GeoKeys::default(),
            nodata: None,
            nodata_f64: None,
            nodata_i64: None,
            nodata_u64: None,
            nodata_raw: None,
            color_map: None,
            scales: scales_f32,
            offsets: offsets_f32,
            scales_f64: scales,
            offsets_f64: offsets,
            band_descriptions: vec![],
            band_metadata: vec![],
            is_georeferenced: true,
            has_geo_transform: true,
            has_rpc: false,
            rpc: None,
            gcp_residual_px: None,
            ifds: vec![ifd].into(),
        };
        let mut cog = OpenedCog::from_index(id, format!("mem://resolve_test_{id}.tif"), index);
        cog.validator = validator;
        Arc::new(cog)
    }

    fn simple_cog(id: u64, samples_per_pixel: u16, sample_type: SampleType) -> Arc<OpenedCog> {
        let n = usize::from(samples_per_pixel);
        synthetic_cog(
            id,
            samples_per_pixel,
            sample_type,
            vec![1.0; n],
            vec![0.0; n],
            None,
        )
    }

    fn make_tile_f64(
        bands_data: Vec<Vec<f64>>,
        width: u32,
        height: u32,
        all_nodata: bool,
    ) -> Arc<DecodedTile> {
        let bands = bands_data
            .into_iter()
            .map(|vals| {
                let stats = if all_nodata {
                    BlockStats::ALL_NODATA
                } else {
                    let mut min = f32::INFINITY;
                    let mut max = f32::NEG_INFINITY;
                    let mut has_nodata = false;
                    for &v in &vals {
                        if v.is_finite() {
                            let vf = v as f32;
                            min = min.min(vf);
                            max = max.max(vf);
                        } else {
                            has_nodata = true;
                        }
                    }
                    BlockStats {
                        all_nodata: false,
                        no_nodata: !has_nodata,
                        min,
                        max,
                    }
                };
                DecodedBand {
                    data: BandData::F64(vals.into_boxed_slice()),
                    width,
                    height,
                    stats,
                }
            })
            .collect();
        Arc::new(DecodedTile { bands })
    }

    fn make_coarse_sample(tiles: Vec<Option<Arc<DecodedTile>>>) -> CoarseBlockSample {
        let tile_coords = (0..tiles.len()).map(|i| (i as u32, 0)).collect();
        CoarseBlockSample {
            ifd_idx: 0,
            tile_coords,
            planar: false,
            planes: vec![0],
            tiles,
        }
    }

    #[derive(Default)]
    struct MockStoreState {
        samples: HashMap<u64, Result<CoarseBlockSample, String>>,
        calls: Vec<(u64, Vec<u16>)>,
    }

    #[derive(Clone, Default)]
    struct MockBlockStore {
        state: Arc<Mutex<MockStoreState>>,
    }

    impl MockBlockStore {
        fn with_sample(&self, source_id: u64, sample: CoarseBlockSample) {
            self.state
                .lock()
                .unwrap()
                .samples
                .insert(source_id, Ok(sample));
        }

        fn with_error(&self, source_id: u64, msg: impl Into<String>) {
            self.state
                .lock()
                .unwrap()
                .samples
                .insert(source_id, Err(msg.into()));
        }

        fn calls(&self) -> Vec<(u64, Vec<u16>)> {
            self.state.lock().unwrap().calls.clone()
        }

        fn clear_calls(&self) {
            self.state.lock().unwrap().calls.clear();
        }
    }

    impl ByteStore for MockBlockStore {
        fn get_range(
            &self,
            uri: &str,
            _offset: u64,
            _len: u64,
        ) -> impl Future<Output = Result<RangeResponse, IoError>> + MaybeSend {
            let msg = format!("unexpected get_range({uri})");
            async move { Err(IoError::Transport(msg)) }
        }

        fn get_suffix(
            &self,
            uri: &str,
            _suffix_len: u64,
        ) -> impl Future<Output = Result<Option<RangeResponse>, IoError>> + MaybeSend {
            let msg = format!("unexpected get_suffix({uri})");
            async move { Err(IoError::Transport(msg)) }
        }

        async fn get_size(&self, _uri: &str) -> Result<Option<u64>, IoError> {
            Ok(None)
        }

        fn get_bytes_capped(
            &self,
            uri: &str,
            _max_bytes: usize,
        ) -> impl Future<Output = Result<bytes::Bytes, IoError>> + MaybeSend {
            let msg = format!("unexpected get_bytes_capped({uri})");
            async move { Err(IoError::Transport(msg)) }
        }
    }

    fn clone_coarse_sample(s: &CoarseBlockSample) -> CoarseBlockSample {
        CoarseBlockSample {
            ifd_idx: s.ifd_idx,
            tile_coords: s.tile_coords.clone(),
            planar: s.planar,
            planes: s.planes.clone(),
            tiles: s.tiles.clone(),
        }
    }

    impl CogBlockStore for MockBlockStore {
        fn sample_coarse_blocks(
            &self,
            _cache: &Arc<SingleflightBlockCache>,
            _raw_cache: &Arc<RawBlockCache>,
            cog: &OpenedCog,
            bands_1based: &[u16],
            _max_tiles: usize,
            _apply_mask: bool,
        ) -> impl Future<Output = Result<CoarseBlockSample, IoError>> + MaybeSend {
            let state = Arc::clone(&self.state);
            let source_id = cog.source_id;
            let bands = bands_1based.to_vec();
            async move {
                let mut guard = state.lock().unwrap();
                guard.calls.push((source_id, bands));
                match guard.samples.get(&source_id) {
                    Some(Ok(sample)) => Ok(clone_coarse_sample(sample)),
                    Some(Err(msg)) => Err(IoError::Transport(msg.clone())),
                    None => Err(IoError::Transport(format!(
                        "no mock sample registered for source_id={source_id}"
                    ))),
                }
            }
        }
    }

    fn make_tiler(store: MockBlockStore) -> TilerContext<MockBlockStore> {
        TilerContext::new_with_gpu(store, 1024 * 1024, crate::gpu::GpuSlot::none())
    }

    // -----------------------------------------------------------------------
    // RescaleInput & format_resolved_etag tests
    // -----------------------------------------------------------------------

    #[test]
    fn rescale_input_is_percentile_distinguishes_variants() {
        assert!(!RescaleInput::Numeric(0.0, 255.0).is_percentile());
        assert!(RescaleInput::Percentile(2.0, 98.0).is_percentile());
    }

    #[test]
    fn format_resolved_etag_encodes_single_multi_and_signed_zero_bits() {
        assert_eq!(format_resolved_etag(&[], "tag0"), "ar:tag0:");

        let single = format_resolved_etag(&[RescaleInput::Numeric(0.0, 1.0)], "s1");
        assert_eq!(
            single,
            format!("ar:s1:{:08x},{:08x}", 0.0_f32.to_bits(), 1.0_f32.to_bits())
        );

        let neg_zero = format_resolved_etag(&[RescaleInput::Numeric(-0.0, 1.0)], "s1");
        assert_ne!(single, neg_zero);

        let multi = format_resolved_etag(
            &[
                RescaleInput::Numeric(-1.5, 2.5),
                RescaleInput::Numeric(10.0, 20.0),
            ],
            "m2",
        );
        assert_eq!(
            multi,
            format!(
                "ar:m2:{:08x},{:08x};{:08x},{:08x}",
                (-1.5_f32).to_bits(),
                2.5_f32.to_bits(),
                10.0_f32.to_bits(),
                20.0_f32.to_bits()
            )
        );
    }

    // -----------------------------------------------------------------------
    // build_auto_channels tests
    // -----------------------------------------------------------------------

    #[test]
    fn build_auto_channels_default_single_two_three_and_four_band_selection() {
        // Default 1-band -> single channel, is_three = false
        let (ch, is_three) = build_auto_channels(&default_query(), 1, SampleType::Uint16).unwrap();
        assert!(!is_three);
        assert_eq!(ch.len(), 1);
        assert_eq!(ch[0].needed_stack_bands(), vec![1]);
        assert_eq!(ch[0].fallback(), default_rescale_for_dtype(SampleType::Uint16, true));

        // Default 2-band -> single channel (band 1), is_three = false
        let (ch, is_three) = build_auto_channels(&default_query(), 2, SampleType::Uint8).unwrap();
        assert!(!is_three);
        assert_eq!(ch.len(), 1);
        assert_eq!(ch[0].needed_stack_bands(), vec![1]);

        // Default 3-band -> 3 channels [1, 2, 3], is_three = true
        let (ch, is_three) = build_auto_channels(&default_query(), 4, SampleType::Uint16).unwrap();
        assert!(is_three);
        assert_eq!(ch.len(), 3);
        assert_eq!(ch[0].needed_stack_bands(), vec![1]);
        assert_eq!(ch[1].needed_stack_bands(), vec![2]);
        assert_eq!(ch[2].needed_stack_bands(), vec![3]);
        assert_eq!(ch[0].fallback(), default_rescale_for_dtype(SampleType::Uint16, false));

        // Explicit single band bidx=[3]
        let mut q = default_query();
        q.bidx = vec![3];
        let (ch, is_three) = build_auto_channels(&q, 4, SampleType::Float32).unwrap();
        assert!(!is_three);
        assert_eq!(ch.len(), 1);
        assert_eq!(ch[0].needed_stack_bands(), vec![3]);
        assert_eq!(ch[0].fallback(), default_rescale_for_dtype(SampleType::Float32, true));

        // Explicit 3 bands bidx=[4, 3, 2]
        q.bidx = vec![4, 3, 2];
        let (ch, is_three) = build_auto_channels(&q, 4, SampleType::Uint8).unwrap();
        assert!(is_three);
        assert_eq!(ch.len(), 3);
        assert_eq!(ch[0].needed_stack_bands(), vec![4]);
        assert_eq!(ch[1].needed_stack_bands(), vec![3]);
        assert_eq!(ch[2].needed_stack_bands(), vec![2]);

        // Explicit 2 bands bidx=[2, 5] -> 2 Band channels, is_three = false
        q.bidx = vec![2, 5];
        let (ch, is_three) = build_auto_channels(&q, 6, SampleType::Uint16).unwrap();
        assert!(!is_three);
        assert_eq!(ch.len(), 2);
        assert_eq!(ch[0].needed_stack_bands(), vec![2]);
        assert_eq!(ch[1].needed_stack_bands(), vec![5]);
        assert_eq!(ch[0].fallback(), default_rescale_for_dtype(SampleType::Uint16, false));

        // Explicit 4 bands bidx=[1, 2, 3, 4] -> 4 Band channels, is_three = false
        q.bidx = vec![1, 2, 3, 4];
        let (ch, is_three) = build_auto_channels(&q, 4, SampleType::Uint8).unwrap();
        assert!(!is_three);
        assert_eq!(ch.len(), 4);
    }

    #[test]
    fn build_auto_channels_spectral_presets() {
        // db: default band 1 and custom bidx=[3]
        let mut q = default_query();
        q.expr_raw = Some("db".into());
        let (ch, is_three) = build_auto_channels(&q, 2, SampleType::Float32).unwrap();
        assert!(!is_three);
        assert_eq!(ch.len(), 1);
        assert_eq!(ch[0].needed_stack_bands(), vec![1]);
        assert_eq!(ch[0].fallback(), (-25.0, 0.0));

        q.bidx = vec![3];
        let (ch, _) = build_auto_channels(&q, 4, SampleType::Float32).unwrap();
        assert_eq!(ch[0].needed_stack_bands(), vec![3]);

        // sar_rgb: 3 components with distinct fallbacks, default [1, 2] and custom [4, 2]
        let mut q = default_query();
        q.expr_raw = Some("sar_rgb".into());
        let (ch, is_three) = build_auto_channels(&q, 2, SampleType::Float32).unwrap();
        assert!(is_three);
        assert_eq!(ch.len(), 3);
        assert_eq!(ch[0].needed_stack_bands(), vec![1, 2]);
        assert_eq!(ch[0].fallback(), (-20.0, 0.0));
        assert_eq!(ch[1].fallback(), (-25.0, -5.0));
        assert_eq!(ch[2].fallback(), (0.0, 15.0));

        q.bidx = vec![4, 2];
        let (ch, _) = build_auto_channels(&q, 4, SampleType::Float32).unwrap();
        assert_eq!(ch[0].needed_stack_bands(), vec![4, 2]);

        // evi: 3 bands, fallback (-0.2, 0.8)
        let mut q = default_query();
        q.expr_raw = Some("evi".into());
        let (ch, is_three) = build_auto_channels(&q, 3, SampleType::Uint16).unwrap();
        assert!(!is_three);
        assert_eq!(ch.len(), 1);
        assert_eq!(ch[0].needed_stack_bands(), vec![1, 2, 3]);
        assert_eq!(ch[0].fallback(), (-0.2, 0.8));

        q.bidx = vec![5, 4, 2];
        let (ch, _) = build_auto_channels(&q, 6, SampleType::Uint16).unwrap();
        assert_eq!(ch[0].needed_stack_bands(), vec![5, 4, 2]);

        // ndvi: 2-band spectral preset, fallback (-1.0, 1.0)
        let mut q = default_query();
        q.expr_raw = Some("ndvi".into());
        let (ch, is_three) = build_auto_channels(&q, 4, SampleType::Uint16).unwrap();
        assert!(!is_three);
        assert_eq!(ch.len(), 1);
        assert_eq!(ch[0].needed_stack_bands(), vec![1, 2]);
        assert_eq!(ch[0].fallback(), (-1.0, 1.0));

        q.bidx = vec![4, 3];
        let (ch, _) = build_auto_channels(&q, 4, SampleType::Uint16).unwrap();
        assert_eq!(ch[0].needed_stack_bands(), vec![4, 3]);
    }

    #[test]
    fn build_auto_channels_custom_expressions_and_error_paths() {
        // Single custom expression -> fallback (-1.0, 1.0), is_three = false
        let mut q = default_query();
        q.expr_raw = Some("b1 * 2.0 + b2".into());
        let (ch, is_three) = build_auto_channels(&q, 2, SampleType::Uint16).unwrap();
        assert!(!is_three);
        assert_eq!(ch.len(), 1);
        assert_eq!(ch[0].fallback(), (-1.0, 1.0));
        assert_eq!(ch[0].needed_stack_bands(), vec![1, 2]);

        // 2-part expression -> fallback (-1.0, 1.0), is_three = false
        q.expr_raw = Some("b1; b2".into());
        let (ch, is_three) = build_auto_channels(&q, 2, SampleType::Uint16).unwrap();
        assert!(!is_three);
        assert_eq!(ch.len(), 2);
        assert_eq!(ch[0].fallback(), (-1.0, 1.0));

        // 3-part expression -> dtype fallback (is_single_band = false), is_three = true
        q.expr_raw = Some("b3; b2; b1".into());
        let (ch, is_three) = build_auto_channels(&q, 3, SampleType::Uint16).unwrap();
        assert!(is_three);
        assert_eq!(ch.len(), 3);
        assert_eq!(
            ch[0].fallback(),
            default_rescale_for_dtype(SampleType::Uint16, false)
        );

        // Empty / semicolon-only expression -> BadRequest
        q.expr_raw = Some(" ;  ; ".into());
        let err = build_auto_channels(&q, 1, SampleType::Uint8).unwrap_err();
        assert!(matches!(err, TilerError::BadRequest(ref msg) if msg.contains("empty expression")));

        // Syntax error -> BadRequest
        q.expr_raw = Some("b1 + *".into());
        assert!(matches!(
            build_auto_channels(&q, 1, SampleType::Uint8),
            Err(TilerError::BadRequest(_))
        ));

        // Exceeding default expr_op_budget (256) fails, raising expr_op_budget succeeds
        let long_expr = vec!["b1"; 150].join(" + ");
        q.expr_raw = Some(long_expr);
        q.expr_op_budget = ExprProgram::MAX_OPS;
        assert!(matches!(
            build_auto_channels(&q, 1, SampleType::Uint8),
            Err(TilerError::BadRequest(_))
        ));
        q.expr_op_budget = 512;
        assert!(build_auto_channels(&q, 1, SampleType::Uint8).is_ok());
    }

    #[test]
    fn build_auto_channels_algorithms_and_dem_rejection() {
        // DEM algorithms must be rejected
        for dem_alg in ["hillshade", "slope", "contours", "terrarium", "terrainrgb"] {
            let mut q = default_query();
            q.algorithm = Some(dem_alg.into());
            let err = build_auto_channels(&q, 1, SampleType::Float32).unwrap_err();
            assert!(
                matches!(err, TilerError::BadRequest(ref msg) if msg.contains("terrain/DEM")),
                "expected DEM rejection for {dem_alg}, got {err:?}"
            );
        }

        // normalizedIndex: requires >= 2 bands; fallback (-1.0, 1.0)
        let mut q = default_query();
        q.algorithm = Some("normalizedIndex".into());
        assert!(matches!(
            build_auto_channels(&q, 1, SampleType::Uint16),
            Err(TilerError::BadRequest(_))
        ));
        let (ch, is_three) = build_auto_channels(&q, 2, SampleType::Uint16).unwrap();
        assert!(!is_three);
        assert_eq!(ch.len(), 1);
        assert_eq!(ch[0].fallback(), (-1.0, 1.0));

        // bitonal: fallback (0.0, 255.0)
        let mut q = default_query();
        q.algorithm = Some("bitonal".into());
        q.threshold = 128.0;
        let (ch, is_three) = build_auto_channels(&q, 1, SampleType::Uint8).unwrap();
        assert!(!is_three);
        assert_eq!(ch.len(), 1);
        assert_eq!(ch[0].fallback(), (0.0, 255.0));

        // sum: fallback scales upper bound by band count
        let mut q = default_query();
        q.algorithm = Some("sum".into());
        q.bidx = vec![1, 2, 3];
        let src_range = default_rescale_for_dtype(SampleType::Uint8, true);
        let (ch, is_three) = build_auto_channels(&q, 3, SampleType::Uint8).unwrap();
        assert!(!is_three);
        assert_eq!(ch.len(), 1);
        assert_eq!(ch[0].fallback(), (src_range.0, src_range.1 * 3.0));

        // mean: fallback is source_range
        let mut q = default_query();
        q.algorithm = Some("mean".into());
        q.bidx = vec![1, 2];
        let (ch, is_three) = build_auto_channels(&q, 2, SampleType::Uint16).unwrap();
        assert!(!is_three);
        assert_eq!(ch.len(), 1);
        assert_eq!(ch[0].fallback(), default_rescale_for_dtype(SampleType::Uint16, true));

        // ceil/floor/cast with >= 3 bands -> 3 channels clamped to first 3, is_three = true
        let mut q = default_query();
        q.algorithm = Some("cast".into());
        q.cast_dtype = Some("uint8".into());
        q.bidx = vec![4, 3, 2, 1];
        let (ch, is_three) = build_auto_channels(&q, 4, SampleType::Float32).unwrap();
        assert!(is_three);
        assert_eq!(ch.len(), 3);
        assert_eq!(ch[0].fallback(), (0.0, 255.0));
        assert_eq!(ch[0].needed_stack_bands(), vec![4]);
        assert_eq!(ch[1].needed_stack_bands(), vec![3]);
        assert_eq!(ch[2].needed_stack_bands(), vec![2]);

        // ceil/floor/cast with < 3 bands -> single channel, is_three = false
        let mut q = default_query();
        q.algorithm = Some("ceil".into());
        q.bidx = vec![2];
        let (ch, is_three) = build_auto_channels(&q, 2, SampleType::Float32).unwrap();
        assert!(!is_three);
        assert_eq!(ch.len(), 1);
        assert_eq!(ch[0].needed_stack_bands(), vec![2]);

        // Unknown algorithm name falls through to band selection
        let mut q = default_query();
        q.algorithm = Some("nonexistent_alg_xyz".into());
        let (ch, is_three) = build_auto_channels(&q, 1, SampleType::Uint8).unwrap();
        assert!(!is_three);
        assert_eq!(ch.len(), 1);
        assert!(matches!(ch[0], AutoChannel::Band { stack_band_1based: 1, .. }));
    }

    #[test]
    fn build_auto_channels_composes_algorithm_over_expression() {
        let mut q = default_query();
        q.algorithm = Some("ceil".into());
        q.expr_raw = Some("b1 * 1.5".into());
        let (ch, is_three) = build_auto_channels(&q, 1, SampleType::Float32).unwrap();
        assert!(!is_three);
        assert_eq!(ch.len(), 1);
        match &ch[0] {
            AutoChannel::Expr { raw, .. } => {
                assert!(
                    raw.contains("ceil"),
                    "expected composed ceil expression, got '{raw}'"
                );
            }
            other => panic!("expected AutoChannel::Expr, got {other:?}"),
        }

        // DEM algorithm composed over expression must return Err(BadRequest)
        let mut q = default_query();
        q.algorithm = Some("hillshade".into());
        q.expr_raw = Some("b1 * 2.0".into());
        assert!(matches!(
            build_auto_channels(&q, 1, SampleType::Float32),
            Err(TilerError::BadRequest(_))
        ));
    }

    // -----------------------------------------------------------------------
    // resolve_cog_rescale_core async offline tests
    // -----------------------------------------------------------------------

    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    mod async_tests {
        use super::*;

        #[tokio::test]
        async fn resolve_returns_none_when_no_percentiles_even_with_empty_cogs() {
            let store = MockBlockStore::default();
            let tiler = make_tiler(store.clone());
            let q = default_query();

            let r1 = resolve_cog_rescale_core(&tiler, &[], &q, &[], None, 1, SampleType::Uint8)
                .await
                .unwrap();
            assert!(r1.is_none());

            let r2 = resolve_cog_rescale_core(
                &tiler,
                &[RescaleInput::Numeric(0.0, 255.0)],
                &q,
                &[],
                None,
                1,
                SampleType::Uint8,
            )
            .await
            .unwrap();
            assert!(r2.is_none());
            assert!(store.calls().is_empty());
        }

        #[tokio::test]
        async fn resolve_errors_when_percentile_requested_with_empty_cogs() {
            let store = MockBlockStore::default();
            let tiler = make_tiler(store);
            let q = default_query();

            let err = resolve_cog_rescale_core(
                &tiler,
                &[RescaleInput::Percentile(2.0, 98.0)],
                &q,
                &[],
                None,
                1,
                SampleType::Uint8,
            )
            .await
            .unwrap_err();
            assert!(matches!(err, TilerError::BadRequest(ref msg) if msg.contains("no dataset")));
        }

        #[tokio::test]
        async fn resolve_single_band_percentile_and_etag_salt_with_validator() {
            let store = MockBlockStore::default();
            let vals: Vec<f64> = (0..=100).map(f64::from).collect();
            let tile = make_tile_f64(vec![vals], 101, 1, false);
            store.with_sample(7, make_coarse_sample(vec![Some(tile)]));

            let validator = RemoteValidator {
                etag: Some("\"etag-v1\"".into()),
                last_modified: Some("Wed, 01 Jan 2025 00:00:00 GMT".into()),
            };
            let cog = synthetic_cog(
                7,
                1,
                SampleType::Float32,
                vec![1.0],
                vec![0.0],
                Some(validator),
            );
            let tiler = make_tiler(store.clone());
            let q = default_query();

            let (pairs, etag) = resolve_cog_rescale_core(
                &tiler,
                &[RescaleInput::Percentile(2.0, 98.0)],
                &q,
                &[cog],
                None,
                1,
                SampleType::Float32,
            )
            .await
            .unwrap()
            .expect("expected resolved percentile bounds");

            assert_eq!(pairs.len(), 1);
            assert!((pairs[0].0 - 2.0).abs() < 1e-4, "got {:?}", pairs[0]);
            assert!((pairs[0].1 - 98.0).abs() < 1e-4, "got {:?}", pairs[0]);
            assert!(
                etag.starts_with("ar:7:\"etag-v1\":Wed, 01 Jan 2025 00:00:00 GMT:"),
                "unexpected etag salt: {etag}"
            );
            assert_eq!(store.calls(), vec![(7, vec![1])]);
        }

        #[tokio::test]
        async fn resolve_broadcasts_single_percentile_across_three_bands() {
            let store = MockBlockStore::default();
            let b1: Vec<f64> = (0..=100).map(f64::from).collect();
            let b2: Vec<f64> = (100..=200).map(f64::from).collect();
            let b3: Vec<f64> = (200..=300).map(f64::from).collect();
            let tile = make_tile_f64(vec![b1, b2, b3], 101, 1, false);
            store.with_sample(11, make_coarse_sample(vec![Some(tile)]));

            let cog = simple_cog(11, 3, SampleType::Uint16);
            let tiler = make_tiler(store);
            let q = default_query();

            let (pairs, _) = resolve_cog_rescale_core(
                &tiler,
                &[RescaleInput::Percentile(10.0, 90.0)],
                &q,
                &[cog],
                None,
                3,
                SampleType::Uint16,
            )
            .await
            .unwrap()
            .unwrap();

            assert_eq!(pairs.len(), 3);
            assert!((pairs[0].0 - 10.0).abs() < 1e-3 && (pairs[0].1 - 90.0).abs() < 1e-3);
            assert!((pairs[1].0 - 110.0).abs() < 1e-3 && (pairs[1].1 - 190.0).abs() < 1e-3);
            assert!((pairs[2].0 - 210.0).abs() < 1e-3 && (pairs[2].1 - 290.0).abs() < 1e-3);
        }

        #[tokio::test]
        async fn resolve_mixed_numeric_and_percentile_skips_unused_cog_slots() {
            let store = MockBlockStore::default();
            let vals: Vec<f64> = (0..=100).map(f64::from).collect();
            store.with_sample(
                22,
                make_coarse_sample(vec![Some(make_tile_f64(vec![vals], 101, 1, false))]),
            );
            // Intentionally do NOT register samples for slots 0 (id=21) and 2 (id=23):
            // if resolve tries to sample them, it would error.
            let c1 = simple_cog(21, 1, SampleType::Float32);
            let c2 = simple_cog(22, 1, SampleType::Float32);
            let c3 = simple_cog(23, 1, SampleType::Float32);
            let tiler = make_tiler(store.clone());
            let q = default_query();

            let (pairs, _) = resolve_cog_rescale_core(
                &tiler,
                &[
                    RescaleInput::Numeric(5.0, 50.0),
                    RescaleInput::Percentile(5.0, 95.0),
                    RescaleInput::Numeric(1.0, 2.0),
                ],
                &q,
                &[c1, c2, c3],
                None,
                3,
                SampleType::Float32,
            )
            .await
            .unwrap()
            .unwrap();

            assert_eq!(pairs.len(), 3);
            assert_eq!(pairs[0], (5.0, 50.0));
            assert!((pairs[1].0 - 5.0).abs() < 1e-3 && (pairs[1].1 - 95.0).abs() < 1e-3);
            assert_eq!(pairs[2], (1.0, 2.0));
            assert_eq!(store.calls(), vec![(22, vec![1])]);
        }

        #[tokio::test]
        async fn resolve_clamping_and_mismatch_errors() {
            let store = MockBlockStore::default();
            let b: Vec<f64> = (0..=100).map(f64::from).collect();
            let tile = make_tile_f64(vec![b.clone(), b.clone(), b.clone(), b], 101, 1, false);
            store.with_sample(31, make_coarse_sample(vec![Some(tile)]));

            let cog = simple_cog(31, 4, SampleType::Float32);
            let tiler = make_tiler(store);

            // 3-band output with 2 rescale specs -> BadRequest
            let err = resolve_cog_rescale_core(
                &tiler,
                &[
                    RescaleInput::Percentile(0.0, 100.0),
                    RescaleInput::Numeric(0.0, 1.0),
                ],
                &default_query(),
                &[Arc::clone(&cog)],
                None,
                3,
                SampleType::Float32,
            )
            .await
            .unwrap_err();
            assert!(
                matches!(err, TilerError::BadRequest(ref msg) if msg.contains("does not match band count (3)"))
            );

            // 1-band output with 2 rescale specs -> BadRequest
            let err = resolve_cog_rescale_core(
                &tiler,
                &[
                    RescaleInput::Percentile(0.0, 100.0),
                    RescaleInput::Numeric(0.0, 1.0),
                ],
                &default_query(),
                &[Arc::clone(&cog)],
                None,
                1,
                SampleType::Float32,
            )
            .await
            .unwrap_err();
            assert!(
                matches!(err, TilerError::BadRequest(ref msg) if msg.contains("expected 1 rescale pair"))
            );

            // 2-band output (bidx=[1,2]) with 3 rescale specs -> truncates to min(3, 2) = 2
            let mut q2 = default_query();
            q2.bidx = vec![1, 2];
            let (pairs, _) = resolve_cog_rescale_core(
                &tiler,
                &[
                    RescaleInput::Percentile(0.0, 100.0),
                    RescaleInput::Numeric(10.0, 20.0),
                    RescaleInput::Numeric(30.0, 40.0),
                ],
                &q2,
                &[Arc::clone(&cog)],
                None,
                4,
                SampleType::Float32,
            )
            .await
            .unwrap()
            .unwrap();
            assert_eq!(pairs.len(), 2);
            assert_eq!(pairs[0], (0.0, 100.0));
            assert_eq!(pairs[1], (10.0, 20.0));

            // 4-band output (bidx=[1,2,3,4]) with 2 rescale specs -> truncates to min(2, 4) = 2
            let mut q4 = default_query();
            q4.bidx = vec![1, 2, 3, 4];
            let (pairs, _) = resolve_cog_rescale_core(
                &tiler,
                &[
                    RescaleInput::Numeric(1.0, 2.0),
                    RescaleInput::Percentile(25.0, 75.0),
                ],
                &q4,
                &[cog],
                None,
                4,
                SampleType::Float32,
            )
            .await
            .unwrap()
            .unwrap();
            assert_eq!(pairs.len(), 2);
            assert_eq!(pairs[0], (1.0, 2.0));
            assert!((pairs[1].0 - 25.0).abs() < 1e-3 && (pairs[1].1 - 75.0).abs() < 1e-3);
        }

        #[tokio::test]
        async fn resolve_degenerate_fallbacks_empty_all_nodata_nonfinite_and_constant() {
            let fallback_u16 = default_rescale_for_dtype(SampleType::Uint16, true);

            // 1. Empty tile list -> fallback
            let store = MockBlockStore::default();
            store.with_sample(41, make_coarse_sample(vec![]));
            let tiler = make_tiler(store);
            let (pairs, _) = resolve_cog_rescale_core(
                &tiler,
                &[RescaleInput::Percentile(2.0, 98.0)],
                &default_query(),
                &[simple_cog(41, 1, SampleType::Uint16)],
                None,
                1,
                SampleType::Uint16,
            )
            .await
            .unwrap()
            .unwrap();
            assert_eq!(pairs, vec![fallback_u16]);

            // 2. All-nodata tile (BlockStats::ALL_NODATA) -> fallback
            let store = MockBlockStore::default();
            store.with_sample(
                42,
                make_coarse_sample(vec![Some(make_tile_f64(vec![vec![1.0; 16]], 4, 4, true))]),
            );
            let tiler = make_tiler(store);
            let (pairs, _) = resolve_cog_rescale_core(
                &tiler,
                &[RescaleInput::Percentile(2.0, 98.0)],
                &default_query(),
                &[simple_cog(42, 1, SampleType::Uint16)],
                None,
                1,
                SampleType::Uint16,
            )
            .await
            .unwrap()
            .unwrap();
            assert_eq!(pairs, vec![fallback_u16]);

            // 3. All non-finite values (NaN / +Inf / -Inf) -> fallback
            let store = MockBlockStore::default();
            store.with_sample(
                43,
                make_coarse_sample(vec![Some(make_tile_f64(
                    vec![vec![f64::NAN, f64::INFINITY, f64::NEG_INFINITY, f64::NAN]],
                    2,
                    2,
                    false,
                ))]),
            );
            let tiler = make_tiler(store);
            let (pairs, _) = resolve_cog_rescale_core(
                &tiler,
                &[RescaleInput::Percentile(2.0, 98.0)],
                &default_query(),
                &[simple_cog(43, 1, SampleType::Uint16)],
                None,
                1,
                SampleType::Uint16,
            )
            .await
            .unwrap()
            .unwrap();
            assert_eq!(pairs, vec![fallback_u16]);

            // 4. Mixed finite and non-finite -> ignores non-finite
            let store = MockBlockStore::default();
            store.with_sample(
                44,
                make_coarse_sample(vec![Some(make_tile_f64(
                    vec![vec![f64::NAN, 10.0, f64::INFINITY, 20.0, 30.0, f64::NEG_INFINITY]],
                    6,
                    1,
                    false,
                ))]),
            );
            let tiler = make_tiler(store);
            let (pairs, _) = resolve_cog_rescale_core(
                &tiler,
                &[RescaleInput::Percentile(0.0, 100.0)],
                &default_query(),
                &[simple_cog(44, 1, SampleType::Float32)],
                None,
                1,
                SampleType::Float32,
            )
            .await
            .unwrap()
            .unwrap();
            assert_eq!(pairs, vec![(10.0, 30.0)]);

            // 5. Constant value (lo == hi) -> widens non-degenerately
            let store = MockBlockStore::default();
            store.with_sample(
                45,
                make_coarse_sample(vec![Some(make_tile_f64(vec![vec![42.0; 16]], 4, 4, false))]),
            );
            let tiler = make_tiler(store);
            let (pairs, _) = resolve_cog_rescale_core(
                &tiler,
                &[RescaleInput::Percentile(2.0, 98.0)],
                &default_query(),
                &[simple_cog(45, 1, SampleType::Float32)],
                None,
                1,
                SampleType::Float32,
            )
            .await
            .unwrap()
            .unwrap();
            assert!(pairs[0].0.is_finite() && pairs[0].1.is_finite());
            assert!(
                pairs[0].1 > pairs[0].0,
                "constant sketch must widen to non-degenerate range, got {:?}",
                pairs[0]
            );
            assert!(pairs[0].0 < 42.0 && pairs[0].1 > 42.0);
        }

        #[tokio::test]
        async fn resolve_unscale_applies_scale_offset_and_separates_cache_keys() {
            let store = MockBlockStore::default();
            let tile = make_tile_f64(vec![vec![10.0, 20.0, 30.0, 40.0]], 4, 1, false);
            store.with_sample(51, make_coarse_sample(vec![Some(tile)]));

            let cog = synthetic_cog(
                51,
                1,
                SampleType::Uint16,
                vec![0.5],
                vec![100.0],
                None,
            );
            let tiler = make_tiler(store.clone());

            // unscale = false -> raw [10, 40]
            let mut q_raw = default_query();
            q_raw.unscale = false;
            let (raw_pairs, _) = resolve_cog_rescale_core(
                &tiler,
                &[RescaleInput::Percentile(0.0, 100.0)],
                &q_raw,
                &[Arc::clone(&cog)],
                None,
                1,
                SampleType::Uint16,
            )
            .await
            .unwrap()
            .unwrap();
            assert_eq!(raw_pairs, vec![(10.0, 40.0)]);
            assert_eq!(store.calls().len(), 1);

            // unscale = true -> 0.5 * raw + 100.0 = [105, 120]; distinct cache key -> triggers sample
            let mut q_unscaled = default_query();
            q_unscaled.unscale = true;
            let (unscaled_pairs, _) = resolve_cog_rescale_core(
                &tiler,
                &[RescaleInput::Percentile(0.0, 100.0)],
                &q_unscaled,
                &[Arc::clone(&cog)],
                None,
                1,
                SampleType::Uint16,
            )
            .await
            .unwrap()
            .unwrap();
            assert_eq!(unscaled_pairs, vec![(105.0, 120.0)]);
            assert_eq!(store.calls().len(), 2);

            // nodata = Some(0.0) vs None -> distinct cache key -> triggers sample
            let mut q_nd = default_query();
            q_nd.nodata = Some(0.0);
            let _ = resolve_cog_rescale_core(
                &tiler,
                &[RescaleInput::Percentile(0.0, 100.0)],
                &q_nd,
                &[cog],
                None,
                1,
                SampleType::Uint16,
            )
            .await
            .unwrap()
            .unwrap();
            assert_eq!(store.calls().len(), 3);
        }

        #[tokio::test]
        async fn resolve_cache_hit_skips_store_and_partial_hit_samples_only_missing_bands() {
            let store = MockBlockStore::default();
            let b1: Vec<f64> = (0..=100).map(f64::from).collect();
            let b2: Vec<f64> = (100..=200).map(f64::from).collect();
            let b3: Vec<f64> = (200..=300).map(f64::from).collect();
            let tile = make_tile_f64(vec![b1, b2, b3], 101, 1, false);
            store.with_sample(61, make_coarse_sample(vec![Some(tile)]));

            let cog = simple_cog(61, 3, SampleType::Uint16);
            let tiler = make_tiler(store.clone());

            // Warm band 1 via 3-band request where only band 1 is Percentile
            let (p1, _) = resolve_cog_rescale_core(
                &tiler,
                &[
                    RescaleInput::Percentile(0.0, 100.0),
                    RescaleInput::Numeric(0.0, 1.0),
                    RescaleInput::Numeric(0.0, 1.0),
                ],
                &default_query(),
                &[Arc::clone(&cog)],
                None,
                3,
                SampleType::Uint16,
            )
            .await
            .unwrap()
            .unwrap();
            assert_eq!(p1[0], (0.0, 100.0));
            assert_eq!(store.calls(), vec![(61, vec![1])]);

            // Repeat with different percentiles on already-cached band 1 -> 0 store calls!
            store.clear_calls();
            let (p2, _) = resolve_cog_rescale_core(
                &tiler,
                &[
                    RescaleInput::Percentile(10.0, 90.0),
                    RescaleInput::Numeric(0.0, 1.0),
                    RescaleInput::Numeric(0.0, 1.0),
                ],
                &default_query(),
                &[Arc::clone(&cog)],
                None,
                3,
                SampleType::Uint16,
            )
            .await
            .unwrap()
            .unwrap();
            assert!((p2[0].0 - 10.0).abs() < 1e-3 && (p2[0].1 - 90.0).abs() < 1e-3);
            assert!(store.calls().is_empty(), "expected full cache hit");

            // Partial cache hit: band 1 cached, band 2 Numeric, band 3 cold miss -> only band 3 requested
            store.clear_calls();
            let (p3, _) = resolve_cog_rescale_core(
                &tiler,
                &[
                    RescaleInput::Percentile(0.0, 100.0),
                    RescaleInput::Numeric(5.0, 6.0),
                    RescaleInput::Percentile(0.0, 100.0),
                ],
                &default_query(),
                &[cog],
                None,
                3,
                SampleType::Uint16,
            )
            .await
            .unwrap()
            .unwrap();
            assert_eq!(p3, vec![(0.0, 100.0), (5.0, 6.0), (200.0, 300.0)]);
            assert_eq!(store.calls(), vec![(61, vec![3])]);
        }

        #[tokio::test]
        async fn resolve_multi_cog_with_slot_bands_and_spectral_expr() {
            let store = MockBlockStore::default();
            // COG 71 has 2 bands; slot_bands selects band 2 (NIR = [30, 60, 90])
            let tile1 = make_tile_f64(vec![vec![1.0, 1.0, 1.0], vec![30.0, 60.0, 90.0]], 3, 1, false);
            // COG 72 has 2 bands; slot_bands selects band 1 (Red = [10, 20, 10])
            let tile2 = make_tile_f64(vec![vec![10.0, 20.0, 10.0], vec![99.0, 99.0, 99.0]], 3, 1, false);
            store.with_sample(71, make_coarse_sample(vec![Some(tile1)]));
            store.with_sample(72, make_coarse_sample(vec![Some(tile2)]));

            let c1 = simple_cog(71, 2, SampleType::Float32);
            let c2 = simple_cog(72, 2, SampleType::Float32);
            let tiler = make_tiler(store.clone());

            let mut q = default_query();
            q.expr_raw = Some("ndvi".into());
            // NDVI = (b1 - b2) / (b1 + b2):
            // px0: (30-10)/(30+10) = 0.5
            // px1: (60-20)/(60+20) = 0.5
            // px2: (90-10)/(90+10) = 0.8
            let (pairs, etag) = resolve_cog_rescale_core(
                &tiler,
                &[RescaleInput::Percentile(0.0, 100.0)],
                &q,
                &[c1, c2],
                Some(&[2, 1]),
                2,
                SampleType::Float32,
            )
            .await
            .unwrap()
            .unwrap();

            assert_eq!(pairs.len(), 1);
            assert!((pairs[0].0 - 0.5).abs() < 1e-4, "got {:?}", pairs[0]);
            assert!((pairs[0].1 - 0.8).abs() < 1e-4, "got {:?}", pairs[0]);
            assert!(
                etag.starts_with("ar:71.s2,72.s1:"),
                "expected slot_bands in stack_sig, got {etag}"
            );
            assert_eq!(store.calls(), vec![(71, vec![2]), (72, vec![1])]);
        }

        #[tokio::test]
        async fn resolve_error_paths_band_oob_and_store_io_error() {
            let store = MockBlockStore::default();
            store.with_error(81, "simulated object store failure");

            let cog = simple_cog(81, 2, SampleType::Uint8);
            let tiler = make_tiler(store.clone());

            // Out-of-range band index fails before hitting store
            let mut q_oob = default_query();
            q_oob.bidx = vec![99];
            let err = resolve_cog_rescale_core(
                &tiler,
                &[RescaleInput::Percentile(2.0, 98.0)],
                &q_oob,
                &[Arc::clone(&cog)],
                None,
                2,
                SampleType::Uint8,
            )
            .await
            .unwrap_err();
            assert!(matches!(err, TilerError::BadRequest(ref msg) if msg.contains("out of range")));
            assert!(store.calls().is_empty());

            // Valid band index hitting failing store propagates TilerError::Io
            let err = resolve_cog_rescale_core(
                &tiler,
                &[RescaleInput::Percentile(2.0, 98.0)],
                &default_query(),
                &[cog],
                None,
                1,
                SampleType::Uint8,
            )
            .await
            .unwrap_err();
            assert!(matches!(err, TilerError::Io(IoError::Transport(_))));
            assert_eq!(store.calls(), vec![(81, vec![1])]);
        }
    }
}
