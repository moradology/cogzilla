//! Per-group Modular subimage encoding (transforms, MA tree, residuals).

use super::*;

#[allow(clippy::too_many_arguments)]
pub(super) fn encode_subimage(
    bw: &mut LsbBitWriter,
    raw_channels: &[Vec<i32>],
    width: u32,
    height: u32,
    bit_depth: JxlBitDepth,
    color_channels: usize,
    has_alpha: bool,
    q_step: u32,
) {
    let prequant_storage = (q_step > 1 && bit_depth == JxlBitDepth::Uint8).then(|| {
        prequantize_visual_u8_channels(
            raw_channels,
            width,
            height,
            color_channels,
            has_alpha,
            q_step,
        )
    });
    let eff_channels: &[Vec<i32>] = prequant_storage.as_deref().unwrap_or(raw_channels);

    // Fast path 0: all channels are constant 0 (e.g. empty transparent tile) -> 1-leaf Zero tree
    // with single-symbol Prefix alphabet_size=1 (0 payload bits, 0 allocations)!
    if eff_channels.iter().all(|ch| ch.iter().all(|&v| v == 0)) {
        write_modular_header(bw, &[]);
        write_trivial_zero_ma_config(bw);
        return;
    }

    // Stage 1 & 2: Choose lossless Palette or Reversible Color / Inter-Band Transform.
    let mut transforms: Vec<SubimageTransform> = Vec::new();
    let planes: Vec<ChannelPlane> = if eff_channels.len() == 1 {
        if let Some((tr, pal_planes)) =
            try_single_channel_palette(&eff_channels[0], width, height, bit_depth)
        {
            transforms.push(tr);
            pal_planes
        } else {
            vec![ChannelPlane {
                width,
                height,
                samples: eff_channels[0].clone(),
            }]
        }
    } else if bit_depth == JxlBitDepth::Uint8
        && matches!(eff_channels.len(), 3 | 4)
        && let Some((tr, pal_planes)) = try_multichannel_u8_palette(eff_channels, width, height)
    {
        transforms.push(tr);
        pal_planes
    } else if !bit_depth.is_float() && eff_channels.len() >= 3 {
        let mut work = eff_channels.to_vec();
        // Decorrelate extra scientific bands `k >= 3` (excluding any trailing alpha mask) via
        // `Rct { begin_c: k - 2, rct_type: 1 }` (`band[k]' = band[k] - band[k - 2]`) in descending
        // order so reverse-order decoder inversion restores each band against its untouched reference.
        let spectral_end = if has_alpha {
            work.len() - 1
        } else {
            work.len()
        };
        for k in (3..spectral_end).rev() {
            if should_subtract_ref_band(&work[k], &work[k - 2], width, height) {
                transforms.push(SubimageTransform::Rct {
                    begin_c: (k - 2) as u32,
                    rct_type: 1,
                });
                let (head, tail) = work.split_at_mut(k);
                let ref_band = &head[k - 2];
                for (dst, &r) in tail[0].iter_mut().zip(ref_band.iter()) {
                    *dst = dst.wrapping_sub(r);
                }
            }
        }
        if should_use_ycocgr(&work, width, height) {
            transforms.push(SubimageTransform::Rct {
                begin_c: 0,
                rct_type: 6,
            });
            let npix = work[0].len();
            let (first3, _) = work.split_at_mut(3);
            let (c0, rest) = first3.split_at_mut(1);
            let (c1, c2) = rest.split_at_mut(1);
            for i in 0..npix {
                let (y, co, cg) = forward_ycocgr_pixel(c0[0][i], c1[0][i], c2[0][i]);
                c0[0][i] = y;
                c1[0][i] = co;
                c2[0][i] = cg;
            }
        }
        work.into_iter()
            .map(|samples| ChannelPlane {
                width,
                height,
                samples,
            })
            .collect()
    } else {
        eff_channels
            .iter()
            .map(|ch| ChannelPlane {
                width,
                height,
                samples: ch.clone(),
            })
            .collect()
    };

    let has_palette = transforms
        .iter()
        .any(|t| matches!(t, SubimageTransform::Palette { .. }));

    // Stage 3 & 4: Build MA tree tailored to the transformed planes.
    let (t_flat, t_edge) = match bit_depth {
        JxlBitDepth::Uint8 => (2i32, 20i32),
        JxlBitDepth::Uint12 => (16i32, 192i32),
        JxlBitDepth::Uint16 | JxlBitDepth::Float16 => (32i32, 512i32),
        JxlBitDepth::Float32 => (16i32, 1024i32),
    };

    let root = if has_palette {
        // Plane 0 is the sorted palette (1 x D or num_c x D): Predictor::West in cluster 0.
        // Plane 1 is the 2D index grid (W x H): WP or Gradient 3-bucket subtree in clusters 1..=3.
        let use_wp_idx =
            prefers_self_correcting(&planes[1].samples, planes[1].width, planes[1].height);
        let idx_pred = if use_wp_idx {
            PredictorId::SelfCorrecting
        } else {
            PredictorId::Gradient
        };
        let pal_max = (planes[0].width as i32).max(4);
        let idx_t1 = (pal_max / 64).clamp(1, 16);
        let idx_t2 = (pal_max / 8).clamp(4, 256);
        let pal_tz = channel_trailing_zeros(&planes[0].samples);
        let ch0_tree = MaTreeNode::leaf(0, PredictorId::West, 1u32 << pal_tz);
        let ch1_tree = build_integer_channel_subtree(1, idx_pred, 1, idx_t1, idx_t2);
        build_channel_dispatch_tree(&[ch0_tree, ch1_tree])
    } else if bit_depth == JxlBitDepth::Float32 {
        let mut ch_trees = Vec::with_capacity(planes.len());
        for pl in &planes {
            if channel_is_constant(&pl.samples) {
                let c0 = pl.samples.first().copied().unwrap_or(0);
                ch_trees.push(MaTreeNode::Leaf {
                    cluster: 0,
                    predictor: PredictorId::Zero,
                    offset: c0,
                    mul_log: 0,
                    mul_bits: 0,
                });
            } else {
                let tz = channel_trailing_zeros(&pl.samples);
                let interior_pred =
                    if tz == 0 && prefers_self_correcting_f32(&pl.samples, pl.width, pl.height) {
                        PredictorId::SelfCorrecting
                    } else {
                        PredictorId::Gradient
                    };
                ch_trees.push(build_float32_channel_subtree(1u32 << tz, interior_pred));
            }
        }
        build_channel_dispatch_tree(&ch_trees)
    } else {
        // Integer / Float16 direct planes (1 to N channels)
        let mut ch_trees = Vec::with_capacity(planes.len());
        for (i, pl) in planes.iter().enumerate() {
            if channel_is_constant(&pl.samples) {
                let c0 = pl.samples.first().copied().unwrap_or(0);
                ch_trees.push(MaTreeNode::Leaf {
                    cluster: 0,
                    predictor: PredictorId::Zero,
                    offset: c0,
                    mul_log: 0,
                    mul_bits: 0,
                });
                continue;
            }

            // Group channels into at most 2 cluster triads (`0..3` for luma/band0, `3..6` for
            // chroma/extra) so total clusters stay <= 7 (+1 LZ77 = 8 <= 3-bit simple cluster map).
            let base_cluster = if planes.len() == 1 || i == 0 {
                0u8
            } else {
                3u8
            };

            let tz = if bit_depth == JxlBitDepth::Float16 {
                0
            } else {
                channel_trailing_zeros(&pl.samples)
            };
            if tz >= 2 {
                // Exact power-of-two trailing-zero multiplier beats WP whenever >= 2 LSBs are 0.
                ch_trees.push(build_integer_channel_subtree(
                    base_cluster,
                    PredictorId::Gradient,
                    1u32 << tz,
                    t_flat,
                    t_edge,
                ));
            } else if bit_depth != JxlBitDepth::Float16
                && prefers_self_correcting(&pl.samples, pl.width, pl.height)
            {
                ch_trees.push(build_integer_channel_subtree(
                    base_cluster,
                    PredictorId::SelfCorrecting,
                    1,
                    t_flat,
                    t_edge,
                ));
            } else {
                ch_trees.push(build_integer_channel_subtree(
                    base_cluster,
                    PredictorId::Gradient,
                    1u32 << tz,
                    t_flat,
                    t_edge,
                ));
            }
        }
        build_channel_dispatch_tree(&ch_trees)
    };

    // Enforce ISO/IEC 18181-1 / `jxl-modular` local MA-tree node budget `(1024 + local_samples)`
    // and depth limit `2048`. For tiny multi-band tiles (e.g. `2x1 x 64-band Float32`), per-channel
    // trees can exceed `1024 + local_samples`; fall back to a channel-agnostic shared subtree.
    let raw_samples: u64 = eff_channels.iter().map(|c| c.len() as u64).sum();
    let plane_samples: u64 = planes
        .iter()
        .map(|p| u64::from(p.width) * u64::from(p.height))
        .sum();
    let local_samples = raw_samples.min(plane_samples);
    let node_limit = (1024 + local_samples).min(1 << 20) as usize;
    let root = if root.node_count() >= node_limit || root.max_depth() >= 2048 {
        let shared = if !has_palette && bit_depth == JxlBitDepth::Float32 {
            build_float32_channel_subtree(1, PredictorId::Gradient)
        } else if !has_palette {
            build_integer_channel_subtree(0, PredictorId::Gradient, 1, t_flat, t_edge)
        } else {
            MaTreeNode::leaf(0, PredictorId::Gradient, 1)
        };
        if shared.node_count() < node_limit && shared.max_depth() < 2048 {
            shared
        } else {
            MaTreeNode::leaf(0, PredictorId::Gradient, 1)
        }
    } else {
        root
    };

    // Simulate predictor state & emit packed `(raw_cluster, packed_residual)` sequence.
    let total_samples: usize = planes.iter().map(|p| p.samples.len()).sum();
    let mut seq: Vec<(u8, u32)> = Vec::with_capacity(total_samples);

    for (ch_idx, pl) in planes.iter().enumerate() {
        let use_sc = root.uses_self_correcting_for_channel(ch_idx as u32);
        let mut pred_state = ChannelPredictorState::new(pl.width, use_sc);

        for &val in &pl.samples {
            let (props, sc_pred) = pred_state.step_properties(ch_idx as u32);
            let leaf = root.eval(&props);
            let pred = pred_state.predict(leaf.predictor, sc_pred);

            let diff = val.wrapping_sub(pred).wrapping_sub(leaf.offset);
            let q = if let Some(shift) = leaf.mul_shift {
                debug_assert_eq!((diff as u32) & ((1u32 << shift) - 1), 0);
                diff >> shift
            } else {
                diff / (leaf.multiplier as i32)
            };
            let recon = q
                .wrapping_mul(leaf.multiplier as i32)
                .wrapping_add(leaf.offset)
                .wrapping_add(pred);
            debug_assert_eq!(recon, val);
            seq.push((leaf.cluster, pack_signed(q)));
            pred_state.record(props[9], sc_pred, recon);
        }
    }

    let dist_multiplier = planes.iter().map(|p| p.width).max().unwrap_or(0);
    write_modular_header(bw, &transforms);
    let leaf_raw_clusters = write_ma_tree_header(bw, &root);

    // Renumber active leaf clusters densely `0..num_active_clusters` so `read_clusters` never
    // encounters a `ClusterHole` even if a branch of the MA tree had noleaves or unused IDs.
    let mut raw_to_dense = [u8::MAX; 256];
    let mut next_dense = 0u8;
    let mut leaf_cluster_map = Vec::with_capacity(leaf_raw_clusters.len());
    for &rc in &leaf_raw_clusters {
        if raw_to_dense[rc as usize] == u8::MAX {
            raw_to_dense[rc as usize] = next_dense;
            next_dense += 1;
        }
        leaf_cluster_map.push(raw_to_dense[rc as usize]);
    }
    for (c, _) in &mut seq {
        *c = raw_to_dense[*c as usize];
    }

    encode_data_entropy_stream(bw, &leaf_cluster_map, &seq, dist_multiplier);
}
