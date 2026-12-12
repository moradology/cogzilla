//! Meta-adaptive (MA) tree representation, per-channel subtree builders, and predictor cost heuristics.

use super::*;

/// `f32::to_bits() as i32` values `<= NEG_FIN_MAX` are negative finite (including `-0.0`).
const NEG_FIN_MAX: i32 = -8_388_609;
/// `f32::to_bits() as i32` values in `0..=POS_FIN_MAX` (`f32::MAX`) are positive finite.
const POS_FIN_MAX: i32 = 0x7F7F_FFFF;

#[derive(Debug, Clone)]
pub(super) enum MaTreeNode {
    /// If `props[property] > value` -> `left`, else (`<= value`) -> `right`.
    Decision {
        property: u32,
        value: i32,
        left: Box<MaTreeNode>,
        right: Box<MaTreeNode>,
    },
    Leaf {
        cluster: u8,
        predictor: PredictorId,
        offset: i32,
        mul_log: u32,
        mul_bits: u32,
    },
}

#[derive(Debug, Clone, Copy)]
pub(super) struct LeafEval {
    pub(super) cluster: u8,
    pub(super) predictor: PredictorId,
    pub(super) offset: i32,
    pub(super) multiplier: u32,
    pub(super) mul_shift: Option<u32>,
}

impl MaTreeNode {
    pub(super) fn decision(property: u32, value: i32, left: Self, right: Self) -> Self {
        Self::Decision {
            property,
            value,
            left: Box::new(left),
            right: Box::new(right),
        }
    }

    pub(super) fn leaf(cluster: u8, predictor: PredictorId, multiplier: u32) -> Self {
        let mul = multiplier.max(1);
        let mul_log = mul.trailing_zeros().min(30);
        let mul_bits = (mul >> mul_log) - 1;
        Self::Leaf {
            cluster,
            predictor,
            offset: 0,
            mul_log,
            mul_bits,
        }
    }

    #[inline(always)]
    pub(super) fn eval(&self, props: &[i32; 16]) -> LeafEval {
        let mut cur = self;
        loop {
            match cur {
                Self::Decision {
                    property,
                    value,
                    left,
                    right,
                } => {
                    if props[*property as usize] > *value {
                        cur = left;
                    } else {
                        cur = right;
                    }
                }
                &Self::Leaf {
                    cluster,
                    predictor,
                    offset,
                    mul_log,
                    mul_bits,
                } => {
                    let multiplier = (mul_bits + 1) << mul_log;
                    let mul_shift = (mul_bits == 0).then_some(mul_log);
                    return LeafEval {
                        cluster,
                        predictor,
                        offset,
                        multiplier,
                        mul_shift,
                    };
                }
            }
        }
    }

    pub(super) fn uses_self_correcting_for_channel(&self, channel_idx: u32) -> bool {
        match self {
            Self::Decision {
                property: 0,
                value,
                left,
                right,
            } => {
                if (channel_idx as i32) > *value {
                    left.uses_self_correcting_for_channel(channel_idx)
                } else {
                    right.uses_self_correcting_for_channel(channel_idx)
                }
            }
            Self::Decision {
                property,
                left,
                right,
                ..
            } => {
                *property == 15
                    || left.uses_self_correcting_for_channel(channel_idx)
                    || right.uses_self_correcting_for_channel(channel_idx)
            }
            Self::Leaf { predictor, .. } => *predictor == PredictorId::SelfCorrecting,
        }
    }

    pub(super) fn node_count(&self) -> usize {
        match self {
            Self::Decision { left, right, .. } => 1 + left.node_count() + right.node_count(),
            Self::Leaf { .. } => 1,
        }
    }

    pub(super) fn max_depth(&self) -> usize {
        match self {
            Self::Decision { left, right, .. } => 1 + left.max_depth().max(right.max_depth()),
            Self::Leaf { .. } => 1,
        }
    }
}

/// Serialize the `MaConfig` tree nodes in BFS (level-order) and return the per-leaf cluster map
/// (`leaf_ctx -> raw_cluster_id`).
pub(super) fn write_ma_tree_header(bw: &mut LsbBitWriter, root: &MaTreeNode) -> Vec<u8> {
    let mut ctx_streams: [Vec<u32>; 6] = Default::default();
    let mut seq: Vec<(u8, u32)> = Vec::with_capacity(64);
    let mut leaf_clusters = Vec::with_capacity(16);

    let mut queue = std::collections::VecDeque::with_capacity(32);
    queue.push_back(root);
    while let Some(node) = queue.pop_front() {
        match node {
            MaTreeNode::Decision {
                property,
                value,
                left,
                right,
            } => {
                let p_tok = property + 1;
                let v_tok = pack_signed(*value);
                ctx_streams[1].push(p_tok);
                seq.push((1, p_tok));
                ctx_streams[0].push(v_tok);
                seq.push((0, v_tok));
                queue.push_back(left);
                queue.push_back(right);
            }
            &MaTreeNode::Leaf {
                cluster,
                predictor,
                offset,
                mul_log,
                mul_bits,
            } => {
                ctx_streams[1].push(0);
                seq.push((1, 0));
                let pred_tok = predictor as u32;
                ctx_streams[2].push(pred_tok);
                seq.push((2, pred_tok));
                let off_tok = pack_signed(offset);
                ctx_streams[3].push(off_tok);
                seq.push((3, off_tok));
                ctx_streams[4].push(mul_log);
                seq.push((4, mul_log));
                ctx_streams[5].push(mul_bits);
                seq.push((5, mul_bits));
                leaf_clusters.push(cluster);
            }
        }
    }

    // Compact empty tree contexts with non-empty ones or assign identity clusters 0..6.
    let cluster_map: Vec<u8> = (0..6u8).collect();
    let configs = [IntegerConfig::new(0, 0, 0); 6];
    encode_entropy_stream_no_lz77(bw, &cluster_map, &configs, &seq);
    leaf_clusters
}

#[inline(always)]
pub(super) fn grad_i32(n: i32, w: i32, nw: i32) -> i32 {
    let n64 = i64::from(n);
    let w64 = i64::from(w);
    let nw64 = i64::from(nw);
    (n64 + w64 - nw64).clamp(w64.min(n64), w64.max(n64)) as i32
}

#[inline(always)]
pub(super) fn residual_bit_cost(diff: i32) -> u64 {
    let z = pack_signed(diff);
    if z == 0 {
        1
    } else {
        u64::from(33 - z.leading_zeros())
    }
}

pub(super) fn estimate_plane_grad_bits(plane: &[i32], width: u32, height: u32) -> u64 {
    let w = width as usize;
    let h = height as usize;
    if w == 0 || h == 0 {
        return 0;
    }
    let step_y = (h / 16).max(1);
    let mut sampled_rows = 0u64;
    let mut bits = 0u64;
    for y in (0..h).step_by(step_y) {
        sampled_rows += 1;
        let row = y * w;
        if y == 0 {
            let mut prev = 0i32;
            for x in 0..w {
                let v = plane[row + x];
                bits += residual_bit_cost(v.wrapping_sub(prev));
                prev = v;
            }
        } else {
            let prow = (y - 1) * w;
            bits += residual_bit_cost(plane[row].wrapping_sub(plane[prow]));
            for x in 1..w {
                let pred = grad_i32(plane[prow + x], plane[row + x - 1], plane[prow + x - 1]);
                bits += residual_bit_cost(plane[row + x].wrapping_sub(pred));
            }
        }
    }
    (bits * (h as u64)) / sampled_rows.max(1)
}

pub(super) fn channel_is_constant(samples: &[i32]) -> bool {
    let Some(&first) = samples.first() else {
        return true;
    };
    samples.iter().all(|&v| v == first)
}

pub(super) fn channel_trailing_zeros(samples: &[i32]) -> u32 {
    let mut or_all = 0u32;
    for &v in samples {
        or_all |= v as u32;
        if (or_all & 1) != 0 {
            return 0;
        }
    }
    if or_all == 0 {
        0
    } else {
        or_all.trailing_zeros().min(30)
    }
}

/// Compare `SelfCorrecting` vs `Gradient` on 16 active contiguous rows of an integer plane.
pub(super) fn prefers_self_correcting(plane: &[i32], width: u32, height: u32) -> bool {
    let w = width as usize;
    let h = height as usize;
    if w < 8 || h < 8 {
        return false;
    }
    // Start at the first non-constant row so empty/transparent top margins do not skew sampling.
    let mut start_y = 0usize;
    while start_y + 8 < h {
        let r = &plane[start_y * w..(start_y + 1) * w];
        let c0 = r[0];
        if r.iter().any(|&v| v != c0) {
            break;
        }
        start_y += 1;
    }
    let end_y = (start_y + 16).min(h);
    let mut st_grad = ChannelPredictorState::new(width, false);
    let mut st_sc = ChannelPredictorState::new(width, true);
    let mut grad_bits = 0u64;
    let mut sc_bits = 0u64;

    for y in start_y..end_y {
        let row = y * w;
        for x in 0..w {
            let v = plane[row + x];
            let (pg, _) = st_grad.step_properties(0);
            let pred_g = st_grad.predict(PredictorId::Gradient, None);
            grad_bits += residual_bit_cost(v.wrapping_sub(pred_g));
            st_grad.record(pg[9], None, v);

            let (ps, sp) = st_sc.step_properties(0);
            let pred_s = st_sc.predict(PredictorId::SelfCorrecting, sp);
            sc_bits += residual_bit_cost(v.wrapping_sub(pred_s));
            st_sc.record(ps[9], sp, v);
        }
    }
    // Use SelfCorrecting when it saves at least 1.5% over Gradient.
    sc_bits * 200 < grad_bits * 197
}

/// Compare `SelfCorrecting` vs `Gradient` on 16 active contiguous rows of a `Float32` bitcast plane,
/// accumulating bit costs only on finite same-sign interior pixels (matching `finite_interior` leaves).
pub(super) fn prefers_self_correcting_f32(plane: &[i32], width: u32, height: u32) -> bool {
    let is_pos_fin = |v: i32| (0..=POS_FIN_MAX).contains(&v);
    let is_neg_fin = |v: i32| v <= NEG_FIN_MAX;

    let w = width as usize;
    let h = height as usize;
    if w < 8 || h < 8 {
        return false;
    }
    let mut start_y = 0usize;
    while start_y + 8 < h {
        let r = &plane[start_y * w..(start_y + 1) * w];
        if r.iter().any(|&v| is_pos_fin(v) || is_neg_fin(v)) && r.iter().any(|&v| v != r[0]) {
            break;
        }
        start_y += 1;
    }
    let end_y = (start_y + 16).min(h);
    let mut st_grad = ChannelPredictorState::new(width, false);
    let mut st_sc = ChannelPredictorState::new(width, true);
    let mut grad_bits = 0u64;
    let mut sc_bits = 0u64;
    let mut counted = 0u32;

    for y in start_y..end_y {
        let row = y * w;
        for x in 0..w {
            let v = plane[row + x];
            let (pg, _) = st_grad.step_properties(0);
            let pred_g = st_grad.predict(PredictorId::Gradient, None);
            st_grad.record(pg[9], None, v);

            let (ps, sp) = st_sc.step_properties(0);
            let pred_s = st_sc.predict(PredictorId::SelfCorrecting, sp);
            st_sc.record(ps[9], sp, v);

            let n = ps[6];
            let w_nb = ps[7];
            let same_sign_finite = (is_pos_fin(n) && is_pos_fin(w_nb) && is_pos_fin(v))
                || (is_neg_fin(n) && is_neg_fin(w_nb) && is_neg_fin(v));
            if same_sign_finite {
                grad_bits += residual_bit_cost(v.wrapping_sub(pred_g));
                sc_bits += residual_bit_cost(v.wrapping_sub(pred_s));
                counted += 1;
            }
        }
    }
    counted >= 64 && sc_bits * 200 < grad_bits * 198
}

/// Build the `Float32` NaN / Sign / Multi-scale Smoothness subtree for a single channel
/// (`7` clusters `0..=6`, multiplier `mul`, finite interior predictor `interior_pred`).
///
/// Signed `i32` intervals of IEEE-754 `f32::to_bits() as i32`:
/// - `i32::MIN ..= -8_388_609`: negative finite (including `-0.0`)
/// - `-8_388_608 ..= -1`: `-Inf` and negative `NaN`
/// - `0 ..= 2_139_095_039` (`0x7F7F_FFFF`): positive finite (including `+0.0`)
/// - `2_139_095_040 ..= i32::MAX`: `+Inf` and positive `NaN`
pub(super) fn build_float32_channel_subtree(mul: u32, interior_pred: PredictorId) -> MaTreeNode {

    let finite_interior = if interior_pred == PredictorId::SelfCorrecting {
        // 5-bucket WP `max_error` (`prop 15`, scaled by `<< 3`) variance ladder:
        // <= 256 (32 ULPs), <= 4096 (512 ULPs), <= 65536 (8192 ULPs), <= 1048576 (131k ULPs), > 131k ULPs.
        let band_0_1 = MaTreeNode::decision(
            15,
            256,
            MaTreeNode::leaf(3, interior_pred, mul),
            MaTreeNode::decision(
                15,
                -257,
                MaTreeNode::leaf(2, interior_pred, mul),
                MaTreeNode::leaf(3, interior_pred, mul),
            ),
        );
        let band_2 = MaTreeNode::decision(
            15,
            4096,
            MaTreeNode::leaf(4, interior_pred, mul),
            MaTreeNode::decision(
                15,
                -4097,
                band_0_1,
                MaTreeNode::leaf(4, interior_pred, mul),
            ),
        );
        let band_3 = MaTreeNode::decision(
            15,
            65_536,
            MaTreeNode::leaf(5, interior_pred, mul),
            MaTreeNode::decision(
                15,
                -65_537,
                band_2,
                MaTreeNode::leaf(5, interior_pred, mul),
            ),
        );
        MaTreeNode::decision(
            15,
            1_048_576,
            MaTreeNode::leaf(6, interior_pred, mul),
            MaTreeNode::decision(
                15,
                -1_048_577,
                band_3,
                MaTreeNode::leaf(6, interior_pred, mul),
            ),
        )
    } else {
        // 5-bucket variance ladder on `prop 10 = W - NW` (`|W - NW|` bands: <=16, <=512, <=16384, <=524288, >524288)
        let ultra_or_smooth = MaTreeNode::decision(
            10,
            16,
            MaTreeNode::leaf(3, PredictorId::Gradient, mul),
            MaTreeNode::decision(
                10,
                -17,
                MaTreeNode::decision(
                    11,
                    16,
                    MaTreeNode::leaf(3, PredictorId::Gradient, mul),
                    MaTreeNode::decision(
                        11,
                        -17,
                        MaTreeNode::leaf(2, PredictorId::Gradient, mul),
                        MaTreeNode::leaf(3, PredictorId::Gradient, mul),
                    ),
                ),
                MaTreeNode::leaf(3, PredictorId::Gradient, mul),
            ),
        );
        let smooth_band = MaTreeNode::decision(
            10,
            512,
            MaTreeNode::leaf(4, PredictorId::Gradient, mul),
            MaTreeNode::decision(
                10,
                -513,
                ultra_or_smooth,
                MaTreeNode::leaf(4, PredictorId::Gradient, mul),
            ),
        );
        let med_band = MaTreeNode::decision(
            10,
            16_384,
            MaTreeNode::leaf(5, PredictorId::Gradient, mul),
            MaTreeNode::decision(
                10,
                -16_385,
                smooth_band,
                MaTreeNode::leaf(5, PredictorId::Gradient, mul),
            ),
        );
        MaTreeNode::decision(
            10,
            524_288,
            MaTreeNode::leaf(6, PredictorId::Gradient, mul),
            MaTreeNode::decision(
                10,
                -524_289,
                med_band,
                MaTreeNode::leaf(6, PredictorId::Gradient, mul),
            ),
        )
    };

    // Given N is non-finite: if W is finite -> West (cluster 1); else -> West (cluster 0, NaN run!)
    let n_nonfinite_branch = MaTreeNode::decision(
        7, // W
        -1,
        // W >= 0: PosNonFinite (> POS_FIN_MAX) vs PosFinite (<= POS_FIN_MAX)
        MaTreeNode::decision(
            7,
            POS_FIN_MAX,
            MaTreeNode::leaf(0, PredictorId::West, mul),
            MaTreeNode::leaf(1, PredictorId::West, mul),
        ),
        // W < 0: NegNonFinite (> NEG_FIN_MAX) vs NegFinite (<= NEG_FIN_MAX)
        MaTreeNode::decision(
            7,
            NEG_FIN_MAX,
            MaTreeNode::leaf(0, PredictorId::West, mul),
            MaTreeNode::leaf(1, PredictorId::West, mul),
        ),
    );

    // Given N is positive finite (`0..=POS_FIN_MAX`):
    // - W > POS_FIN_MAX (PosNonFinite) -> North (cluster 1)
    // - 0 <= W <= POS_FIN_MAX (PosFinite, same sign!) -> finite_interior
    // - NEG_FIN_MAX < W <= -1 (NegNonFinite) -> North (cluster 1)
    // - W <= NEG_FIN_MAX (NegFinite, zero-crossing!) -> North (cluster 1)
    let n_pos_finite_branch = MaTreeNode::decision(
        7,
        -1,
        MaTreeNode::decision(
            7,
            POS_FIN_MAX,
            MaTreeNode::leaf(1, PredictorId::North, mul),
            finite_interior.clone(),
        ),
        MaTreeNode::leaf(1, PredictorId::North, mul),
    );

    // Given N is negative finite (`<= NEG_FIN_MAX`):
    // - W <= NEG_FIN_MAX (NegFinite, same sign!) -> finite_interior
    // - otherwise (W non-finite or positive zero-crossing) -> North (cluster 1)
    let n_neg_finite_branch = MaTreeNode::decision(
        7,
        NEG_FIN_MAX,
        MaTreeNode::leaf(1, PredictorId::North, mul),
        finite_interior,
    );

    // Root split on prop 6 (N):
    MaTreeNode::decision(
        6,
        -1,
        // N >= 0
        MaTreeNode::decision(6, POS_FIN_MAX, n_nonfinite_branch.clone(), n_pos_finite_branch),
        // N < 0
        MaTreeNode::decision(6, NEG_FIN_MAX, n_nonfinite_branch, n_neg_finite_branch),
    )
}

/// Build a 3-bucket variance-adaptive integer subtree (`base_cluster .. base_cluster + 3`)
/// using either `SelfCorrecting` (splitting on `prop 15` `max_error` + `prop 10`) or `Gradient`
/// (splitting on `prop 10 = W - NW` and `prop 11 = NW - N`).
pub(super) fn build_integer_channel_subtree(
    base_cluster: u8,
    pred: PredictorId,
    mul: u32,
    t_flat: i32,
    t_edge: i32,
) -> MaTreeNode {
    if pred == PredictorId::SelfCorrecting {
        // Note: in SelfCorrectingPredictor, `max_error` is scaled by `<< 3` (signed!).
        let e1 = t_flat.saturating_mul(8).max(8);
        let e2 = t_edge.saturating_mul(8).max(32);
        let flat_or_med = MaTreeNode::decision(
            15,
            e1,
            MaTreeNode::leaf(base_cluster + 1, pred, mul),
            MaTreeNode::decision(
                15,
                -e1 - 1,
                MaTreeNode::leaf(base_cluster, pred, mul),
                MaTreeNode::leaf(base_cluster + 1, pred, mul),
            ),
        );
        MaTreeNode::decision(
            15,
            e2,
            MaTreeNode::leaf(base_cluster + 2, pred, mul),
            MaTreeNode::decision(
                15,
                -e2 - 1,
                flat_or_med,
                MaTreeNode::leaf(base_cluster + 2, pred, mul),
            ),
        )
    } else {
        let flat_node = MaTreeNode::decision(
            11,
            t_flat,
            MaTreeNode::leaf(base_cluster + 1, pred, mul),
            MaTreeNode::decision(
                11,
                -t_flat - 1,
                MaTreeNode::leaf(base_cluster, pred, mul),
                MaTreeNode::leaf(base_cluster + 1, pred, mul),
            ),
        );
        let med_or_flat = MaTreeNode::decision(
            10,
            t_flat,
            MaTreeNode::leaf(base_cluster + 1, pred, mul),
            MaTreeNode::decision(
                10,
                -t_flat - 1,
                flat_node,
                MaTreeNode::leaf(base_cluster + 1, pred, mul),
            ),
        );
        MaTreeNode::decision(
            10,
            t_edge,
            MaTreeNode::leaf(base_cluster + 2, pred, mul),
            MaTreeNode::decision(
                10,
                -t_edge - 1,
                med_or_flat,
                MaTreeNode::leaf(base_cluster + 2, pred, mul),
            ),
        )
    }
}

/// Stitch per-channel subtrees together by splitting on `property 0` (`channel`).
pub(super) fn build_channel_dispatch_tree(per_channel: &[MaTreeNode]) -> MaTreeNode {
    fn rec(slice: &[MaTreeNode], offset: usize) -> MaTreeNode {
        if slice.len() == 1 {
            return slice[0].clone();
        }
        let mid = slice.len() / 2;
        let split_val = (offset + mid - 1) as i32;
        // Left is `channel > split_val` (`slice[mid..]`), Right is `channel <= split_val` (`slice[..mid]`)
        let left = rec(&slice[mid..], offset + mid);
        let right = rec(&slice[..mid], offset);
        MaTreeNode::decision(0, split_val, left, right)
    }
    rec(per_channel, 0)
}
