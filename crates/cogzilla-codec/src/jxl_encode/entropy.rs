//! Hybrid-uint configs, LZ77, ANS histograms, and the rANS cluster encoder.

use super::*;

/// ANS probability distribution table precision (`1 << 12 = 4096`).
pub(super) const ANS_LOG_TAB_SIZE: u32 = 12;

pub(super) const ANS_TAB_SIZE: usize = 1 << ANS_LOG_TAB_SIZE;

pub(super) const ANS_SIGNATURE: u32 = 0x0013_0000;

/// LZ77 special token threshold (`min_symbol = 224`, leaving `0..224` for literal tokens).
pub(super) const LZ77_MIN_SYMBOL: u32 = 224;

pub(super) const LZ77_MIN_LENGTH: u32 = 3;

#[derive(Debug, Clone, Copy)]
pub(super) struct IntegerConfig {
    pub(super) split_exponent: u32,
    pub(super) split: u32,
    pub(super) msb_in_token: u32,
    pub(super) lsb_in_token: u32,
}

impl IntegerConfig {
    #[inline]
    pub(super) const fn new(split_exponent: u32, msb_in_token: u32, lsb_in_token: u32) -> Self {
        Self {
            split_exponent,
            split: 1u32 << split_exponent,
            msb_in_token,
            lsb_in_token,
        }
    }
}

/// Candidate `IntegerConfig`s whose maximum token for `u32::MAX` (`e = 31`) is strictly `< 224`
/// (`LZ77_MIN_SYMBOL`), guaranteeing zero collision with LZ77 length tokens and `token < 256`
/// for 12-bit rANS (`log_alphabet_size <= 8`).
pub(super) const SAFE_INT_CONFIGS: [IntegerConfig; 14] = [
    IntegerConfig::new(0, 0, 0), // max token 32
    IntegerConfig::new(2, 0, 0), // max token 33
    IntegerConfig::new(3, 1, 0), // max token 65
    IntegerConfig::new(4, 1, 0), // max token 71
    IntegerConfig::new(4, 2, 0), // max token 127
    IntegerConfig::new(4, 1, 1), // max token 127
    IntegerConfig::new(5, 1, 0), // max token 85
    IntegerConfig::new(5, 1, 1), // max token 139
    IntegerConfig::new(5, 2, 0), // max token 139
    IntegerConfig::new(6, 1, 0), // max token 115
    IntegerConfig::new(6, 1, 1), // max token 167
    IntegerConfig::new(6, 2, 0), // max token 167
    IntegerConfig::new(7, 0, 0), // max token 152
    IntegerConfig::new(7, 1, 0), // max token 177
];

#[inline(always)]
pub(super) fn encode_hybrid_uint(cfg: IntegerConfig, val: u32) -> (u32, u32, u32) {
    if val < cfg.split {
        return (val, 0, 0);
    }
    let e = 31 - val.leading_zeros();
    let in_tok = cfg.msb_in_token + cfg.lsb_in_token;
    let nbits = e - in_tok;
    let low_bits = if cfg.lsb_in_token == 0 {
        0
    } else {
        val & ((1u32 << cfg.lsb_in_token) - 1)
    };
    let msb_val = if cfg.msb_in_token == 0 {
        0
    } else {
        (val >> (nbits + cfg.lsb_in_token)) & ((1u32 << cfg.msb_in_token) - 1)
    };
    let rest_bits = if nbits == 0 {
        0
    } else if nbits == 32 {
        val >> cfg.lsb_in_token
    } else {
        (val >> cfg.lsb_in_token) & ((1u32 << nbits) - 1)
    };
    let token = cfg.split
        + (((e - cfg.split_exponent) << in_tok) | (msb_val << cfg.lsb_in_token) | low_bits);
    (token, rest_bits, nbits)
}

pub(super) fn write_integer_config(
    bw: &mut LsbBitWriter,
    cfg: IntegerConfig,
    log_alphabet_size: u32,
) {
    let split_bits = add_log2_ceil(log_alphabet_size);
    bw.write_bits(cfg.split_exponent, split_bits);
    if cfg.split_exponent != log_alphabet_size {
        let msb_bits = add_log2_ceil(cfg.split_exponent);
        bw.write_bits(cfg.msb_in_token, msb_bits);
        let lsb_bits = add_log2_ceil(cfg.split_exponent - cfg.msb_in_token);
        bw.write_bits(cfg.lsb_in_token, lsb_bits);
    }
}

pub(super) fn write_cluster_map(bw: &mut LsbBitWriter, cluster_map: &[u8]) {
    let num_dist = cluster_map.len();
    if num_dist <= 1 {
        return;
    }
    let max_c = cluster_map.iter().copied().max().unwrap_or(0);
    let num_clusters = u32::from(max_c) + 1;
    if num_clusters <= 8 {
        // Simple cluster descriptor: `1` + `2`-bit `nbits` + `num_dist * nbits`
        let nbits = if num_clusters <= 1 {
            0
        } else {
            (num_clusters - 1).ilog2() + 1
        };
        bw.write_bool(true);
        bw.write_bits(nbits, 2);
        for &c in cluster_map {
            bw.write_bits(u32::from(c), nbits);
        }
    } else {
        // Complex cluster descriptor without MTF
        bw.write_bool(false);
        bw.write_bool(false); // use_mtf = false
        let seq: Vec<(u8, u32)> = cluster_map.iter().map(|&c| (0u8, u32::from(c))).collect();
        encode_entropy_stream_no_lz77(bw, &[0], &[IntegerConfig::new(0, 0, 0)], &seq);
    }
}

#[inline(always)]
pub(super) fn log2_fixed_q8(x: u32) -> u64 {
    // 256 * log2(1 + k/16) for k in 0..16
    const FRAC_Q8: [u64; 16] = [
        0, 22, 44, 64, 82, 100, 117, 134, 150, 165, 179, 193, 207, 220, 232, 244,
    ];
    debug_assert!(x > 0);
    let e = 31 - x.leading_zeros();
    let frac = if e >= 4 {
        ((x >> (e - 4)) & 0xF) as usize
    } else {
        ((x << (4 - e)) & 0xF) as usize
    };
    (u64::from(e) << 8) + FRAC_Q8[frac]
}

/// Choose the lowest-entropy `IntegerConfig` for a single cluster's values.
pub(super) fn pick_best_integer_config(values: &[u32]) -> IntegerConfig {
    if values.is_empty() {
        return IntegerConfig::new(0, 0, 0);
    }
    let step = (values.len() / 2048).max(1);
    let mut best_cfg = SAFE_INT_CONFIGS[0];
    let mut best_cost = u64::MAX;

    for &cfg in &SAFE_INT_CONFIGS {
        let mut counts = [0u32; 224];
        let mut extra_bits = 0u64;
        let mut total = 0u32;
        for &v in values.iter().step_by(step) {
            let (tok, _, nb) = encode_hybrid_uint(cfg, v);
            counts[tok as usize] += 1;
            extra_bits += u64::from(nb);
            total += 1;
        }
        if total == 0 {
            continue;
        }
        // Sub-bit Q8 fixed-point Shannon entropy + rANS histogram header penalty (~5.5 bits/sym).
        let total_log2_q8 = log2_fixed_q8(total);
        let mut sym_bits_q8 = 0u64;
        let mut active = 0u64;
        for &c in &counts {
            if c > 0 {
                active += 1;
                let len_q8 = total_log2_q8.saturating_sub(log2_fixed_q8(c)).max(2);
                sym_bits_q8 += u64::from(c) * len_q8;
            }
        }
        let cost_q8 = sym_bits_q8 + (extra_bits << 8) + active * (11 << 7);
        if cost_q8 < best_cost {
            best_cost = cost_q8;
            best_cfg = cfg;
        }
    }
    best_cfg
}

#[derive(Clone, Copy)]
pub(super) struct EncodedToken {
    pub(super) cluster: u8,
    pub(super) sym: u16,
    pub(super) extra_val: u32,
    pub(super) extra_bits: u8,
}

/// Apply O(1) 1D (`dist = 1`, `SPECIAL_DISTANCES[1] = [1, 0]` -> `lz_dist = 1`) and 2D
/// (`dist = dist_multiplier`, `SPECIAL_DISTANCES[0] = [0, 1]` -> `lz_dist = 0`, 1 row above)
/// LZ77 matching over the decoded `u32` stream when it yields a net reduction.
pub(super) fn encode_data_entropy_stream(
    bw: &mut LsbBitWriter,
    leaf_cluster_map: &[u8],
    seq: &[(u8, u32)],
    dist_multiplier: u32,
) {
    let num_data_clusters = leaf_cluster_map
        .iter()
        .copied()
        .max()
        .map_or(1usize, |m| usize::from(m) + 1);

    // Fast 4-window (`<= 2048` items) pre-screen: on textured scientific planes with negligible
    // 1D/2D run density (<0.5%), skip the full `Vec<LzOp>` scan & allocation completely.
    let row_stride = dist_multiplier as usize;
    let can_2d = row_stride >= 2;
    let max_match_len: usize = (1usize << 24) - 1;

    let worth_full_lz77_scan = if seq.len() < 32 {
        false
    } else if seq.len() < 4096 {
        true
    } else {
        let win = 512usize;
        let starts = [
            1usize,
            seq.len() / 8,
            seq.len() / 3,
            (seq.len() * 2) / 3,
            seq.len() - win,
        ];
        let mut probe_saved = 0usize;
        for st in starts {
            let end = (st + win).min(seq.len());
            let mut idx = st.max(1);
            while idx < end {
                let mut l1 = 0usize;
                let prev = seq[idx - 1].1;
                while idx + l1 < end && seq[idx + l1].1 == prev {
                    l1 += 1;
                }
                let mut l2 = 0usize;
                if can_2d && idx >= row_stride {
                    while idx + l2 < end && seq[idx + l2].1 == seq[idx - row_stride + l2].1 {
                        l2 += 1;
                    }
                }
                let best = l1.max(l2);
                if best >= 4 {
                    probe_saved += best - 2;
                    idx += best;
                } else {
                    idx += 1;
                }
            }
        }
        probe_saved >= 8
    };

    enum LzOp {
        Lit {
            cluster: u8,
            val: u32,
        },
        Copy {
            cluster: u8,
            len: u32,
            dist_sym: u32,
        },
    }

    let mut match_saved_items = 0usize;
    let mut match_count = 0usize;
    let mut ops = Vec::new();
    let mut per_cluster_vals: Vec<Vec<u32>> = Vec::new();

    if worth_full_lz77_scan {
        ops.reserve(seq.len());
        per_cluster_vals.resize_with(num_data_clusters, Vec::new);
        let mut i = 0usize;
        while i < seq.len() {
            let (cluster, val) = seq[i];
            if i == 0 {
                per_cluster_vals[cluster as usize].push(val);
                ops.push(LzOp::Lit { cluster, val });
                i += 1;
                continue;
            }
            let mut len1 = 0usize;
            let prev = seq[i - 1].1;
            while i + len1 < seq.len() && seq[i + len1].1 == prev && len1 < max_match_len {
                len1 += 1;
            }
            let mut len2 = 0usize;
            if can_2d && i >= row_stride {
                while i + len2 < seq.len()
                    && seq[i + len2].1 == seq[i - row_stride + len2].1
                    && len2 < max_match_len
                {
                    len2 += 1;
                }
            }
            if len1 >= 4 && len1 >= len2 {
                let dist_sym = u32::from(dist_multiplier > 0);
                ops.push(LzOp::Copy {
                    cluster,
                    len: len1 as u32,
                    dist_sym,
                });
                match_saved_items += len1 - 2;
                match_count += 1;
                i += len1;
            } else if len2 >= 4 {
                ops.push(LzOp::Copy {
                    cluster,
                    len: len2 as u32,
                    dist_sym: 0,
                });
                match_saved_items += len2 - 2;
                match_count += 1;
                i += len2;
            } else {
                per_cluster_vals[cluster as usize].push(val);
                ops.push(LzOp::Lit { cluster, val });
                i += 1;
            }
        }
    }

    let use_lz77 = match_saved_items >= 24 && match_saved_items > match_count * 2;

    if !use_lz77 {
        // Bounded strided sample (`<= 4096` items per cluster) to select per-cluster IntegerConfig
        // without allocating full-tile duplicate vectors.
        let stride = (seq.len() / 8192).max(1);
        let mut sampled_vals: Vec<Vec<u32>> = vec![Vec::with_capacity(2048); num_data_clusters];
        for &(c, v) in seq.iter().step_by(stride) {
            let bucket = &mut sampled_vals[c as usize];
            if bucket.len() < 4096 {
                bucket.push(v);
            }
        }
        // Ensure any small/rare cluster skipped by `stride` still has exact samples.
        if stride > 1 && sampled_vals.iter().any(Vec::is_empty) {
            for &(c, v) in seq {
                let bucket = &mut sampled_vals[c as usize];
                if bucket.len() < 256 {
                    bucket.push(v);
                }
            }
        }
        let configs: Vec<IntegerConfig> = sampled_vals
            .iter()
            .map(|vals| pick_best_integer_config(vals))
            .collect();
        encode_entropy_stream_no_lz77(bw, leaf_cluster_map, &configs, seq);
        return;
    }

    let lz_dist_cluster = num_data_clusters as u8;
    let lz_len_conf = IntegerConfig::new(2, 0, 0);
    let lz_dist_conf = IntegerConfig::new(0, 0, 0);

    let mut configs: Vec<IntegerConfig> = Vec::with_capacity(num_data_clusters + 1);
    for vals in &per_cluster_vals {
        configs.push(pick_best_integer_config(vals));
    }
    configs.push(lz_dist_conf);

    let mut full_cluster_map = Vec::with_capacity(leaf_cluster_map.len() + 1);
    full_cluster_map.extend_from_slice(leaf_cluster_map);
    full_cluster_map.push(lz_dist_cluster);

    let mut tokens = Vec::with_capacity(ops.len() + match_count);
    for op in ops {
        match op {
            LzOp::Lit { cluster, val } => {
                let (tok, eb, nb) = encode_hybrid_uint(configs[cluster as usize], val);
                debug_assert!(tok < LZ77_MIN_SYMBOL);
                tokens.push(EncodedToken {
                    cluster,
                    sym: tok as u16,
                    extra_val: eb,
                    extra_bits: nb as u8,
                });
            }
            LzOp::Copy {
                cluster,
                len,
                dist_sym,
            } => {
                let (ltok, leb, lnb) = encode_hybrid_uint(lz_len_conf, len - LZ77_MIN_LENGTH);
                let sym = LZ77_MIN_SYMBOL + ltok;
                debug_assert!(sym < 256);
                tokens.push(EncodedToken {
                    cluster,
                    sym: sym as u16,
                    extra_val: leb,
                    extra_bits: lnb as u8,
                });
                let (dtok, deb, dnb) = encode_hybrid_uint(lz_dist_conf, dist_sym);
                tokens.push(EncodedToken {
                    cluster: lz_dist_cluster,
                    sym: dtok as u16,
                    extra_val: deb,
                    extra_bits: dnb as u8,
                });
            }
        }
    }

    // Write Lz77::Enabled header
    bw.write_bool(true);
    bw.write_u32(LZ77_MIN_SYMBOL, [(224, 0), (512, 0), (4096, 0), (8, 15)]);
    bw.write_u32(LZ77_MIN_LENGTH, [(3, 0), (4, 0), (5, 2), (9, 8)]);
    write_integer_config(bw, lz_len_conf, 8);

    write_decoder_inner_and_tokens(bw, &full_cluster_map, &configs, &tokens);
}

pub(super) fn encode_entropy_stream_no_lz77(
    bw: &mut LsbBitWriter,
    cluster_map: &[u8],
    configs: &[IntegerConfig],
    seq: &[(u8, u32)],
) {
    bw.write_bool(false); // lz77_enabled = false
    let mut tokens = Vec::with_capacity(seq.len());
    for &(cluster, val) in seq {
        let (tok, eb, nb) = encode_hybrid_uint(configs[cluster as usize], val);
        tokens.push(EncodedToken {
            cluster,
            sym: tok as u16,
            extra_val: eb,
            extra_bits: nb as u8,
        });
    }
    write_decoder_inner_and_tokens(bw, cluster_map, configs, &tokens);
}

pub(super) fn write_decoder_inner_and_tokens(
    bw: &mut LsbBitWriter,
    cluster_map: &[u8],
    configs: &[IntegerConfig],
    tokens: &[EncodedToken],
) {
    write_cluster_map(bw, cluster_map);
    let num_clusters = configs.len();

    let mut counts: Vec<[u32; 256]> = vec![[0u32; 256]; num_clusters];
    let mut max_sym_per_cluster = vec![0usize; num_clusters];
    for t in tokens {
        let c = t.cluster as usize;
        let s = t.sym as usize;
        counts[c][s] += 1;
        if s > max_sym_per_cluster[c] {
            max_sym_per_cluster[c] = s;
        }
    }

    let mut max_active = 0usize;
    let mut global_max_sym = 0usize;
    for c in 0..num_clusters {
        let active = counts[c][..=max_sym_per_cluster[c]]
            .iter()
            .filter(|&&n| n > 0)
            .count();
        if active > max_active {
            max_active = active;
        }
        if max_sym_per_cluster[c] > global_max_sym {
            global_max_sym = max_sym_per_cluster[c];
        }
    }

    // Use Simple Prefix when every cluster has <= 4 active symbols and the stream is tiny
    // (saves the 32-bit ANS state on MaConfig tree headers and constant/small tiles).
    if max_active <= 4 && tokens.len() < 96 {
        bw.write_bool(true); // use_prefix_code = true
        for &cfg in configs {
            write_integer_config(bw, cfg, 15);
        }
        let mut code_tables: Vec<[(u8, u8); 256]> = vec![[(0, 0); 256]; num_clusters];
        let mut alphabet_sizes = vec![1u32; num_clusters];

        // Pass 1: alphabet counts per cluster
        for c in 0..num_clusters {
            let mut active_syms: Vec<(u32, u16)> = counts[c][..=max_sym_per_cluster[c]]
                .iter()
                .enumerate()
                .filter_map(|(s, &cnt)| (cnt > 0).then_some((cnt, s as u16)))
                .collect();
            let alpha_sz =
                if active_syms.is_empty() || (active_syms.len() == 1 && active_syms[0].1 == 0) {
                    1u32
                } else {
                    u32::from(max_sym_per_cluster[c] as u16) + 1
                };
            alphabet_sizes[c] = alpha_sz;
            if alpha_sz == 1 {
                bw.write_bool(false);
            } else {
                let v = alpha_sz - 1;
                let n = 31 - v.leading_zeros();
                bw.write_bool(true);
                bw.write_bits(n, 4);
                bw.write_bits(v - (1u32 << n), n);
            }
            let _ = &mut active_syms;
        }

        // Pass 2: Simple Prefix histograms per cluster
        for c in 0..num_clusters {
            let alpha_sz = alphabet_sizes[c];
            if alpha_sz == 1 {
                continue;
            }
            let alpha_bits = alpha_sz.next_power_of_two().trailing_zeros();
            let mut active_syms: Vec<(u32, u16)> = counts[c][..=max_sym_per_cluster[c]]
                .iter()
                .enumerate()
                .filter_map(|(s, &cnt)| (cnt > 0).then_some((cnt, s as u16)))
                .collect();
            if active_syms.is_empty() {
                active_syms.push((1, 0));
            }
            // Sort descending by frequency so shortest code goes to the most frequent symbol.
            active_syms.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

            bw.write_bits(1, 2); // hskip = 1 (simple prefix code)
            match active_syms.len() {
                1 => {
                    bw.write_bits(0, 2); // nsym - 1 = 0
                    bw.write_bits(u32::from(active_syms[0].1), alpha_bits);
                }
                2 => {
                    let s0 = active_syms[0].1.min(active_syms[1].1);
                    let s1 = active_syms[0].1.max(active_syms[1].1);
                    bw.write_bits(1, 2); // nsym - 1 = 1
                    bw.write_bits(u32::from(s0), alpha_bits);
                    bw.write_bits(u32::from(s1), alpha_bits);
                    code_tables[c][s0 as usize] = (0b0, 1);
                    code_tables[c][s1 as usize] = (0b1, 1);
                }
                3 => {
                    let top = active_syms[0].1;
                    let s1 = active_syms[1].1.min(active_syms[2].1);
                    let s2 = active_syms[1].1.max(active_syms[2].1);
                    bw.write_bits(2, 2); // nsym - 1 = 2
                    bw.write_bits(u32::from(top), alpha_bits);
                    bw.write_bits(u32::from(s1), alpha_bits);
                    bw.write_bits(u32::from(s2), alpha_bits);
                    // Canonical lengths: top=1 (code 0), s1=2 (code 10 -> rev 01), s2=2 (code 11 -> rev 11)
                    code_tables[c][top as usize] = (0b0, 1);
                    code_tables[c][s1 as usize] = (0b01, 2);
                    code_tables[c][s2 as usize] = (0b11, 2);
                }
                4 => {
                    // Use [1, 2, 3, 3] tree when top symbol has > 40% share, else flat [2, 2, 2, 2].
                    let sum4: u32 = active_syms.iter().map(|x| x.0).sum();
                    if active_syms[0].0 * 5 > sum4 * 2 {
                        let a = active_syms[0].1;
                        let b = active_syms[1].1;
                        let c1 = active_syms[2].1.min(active_syms[3].1);
                        let d1 = active_syms[2].1.max(active_syms[3].1);
                        bw.write_bits(3, 2); // nsym - 1 = 3
                        bw.write_bits(u32::from(a), alpha_bits);
                        bw.write_bits(u32::from(b), alpha_bits);
                        bw.write_bits(u32::from(c1), alpha_bits);
                        bw.write_bits(u32::from(d1), alpha_bits);
                        bw.write_bool(true); // tree_selector = true -> [1, 2, 3, 3]
                        // Canonical: a(1)=0, b(2)=10->rev 01, c1(3)=110->rev 011, d1(3)=111->rev 111
                        code_tables[c][a as usize] = (0b0, 1);
                        code_tables[c][b as usize] = (0b01, 2);
                        code_tables[c][c1 as usize] = (0b011, 3);
                        code_tables[c][d1 as usize] = (0b111, 3);
                    } else {
                        let mut syms = [
                            active_syms[0].1,
                            active_syms[1].1,
                            active_syms[2].1,
                            active_syms[3].1,
                        ];
                        syms.sort_unstable();
                        bw.write_bits(3, 2);
                        for &s in &syms {
                            bw.write_bits(u32::from(s), alpha_bits);
                        }
                        bw.write_bool(false); // tree_selector = false -> [2, 2, 2, 2]
                        // Canonical: 00->00, 01->10, 10->01, 11->11
                        code_tables[c][syms[0] as usize] = (0b00, 2);
                        code_tables[c][syms[1] as usize] = (0b10, 2);
                        code_tables[c][syms[2] as usize] = (0b01, 2);
                        code_tables[c][syms[3] as usize] = (0b11, 2);
                    }
                }
                _ => {}
            }
        }

        // Emit prefix-coded tokens + hybrid extra bits
        for t in tokens {
            let (code, len) = code_tables[t.cluster as usize][t.sym as usize];
            bw.write_bits(u32::from(code), u32::from(len));
            bw.write_bits(t.extra_val, u32::from(t.extra_bits));
        }
        return;
    }

    // 12-bit rANS path (`use_prefix_code = false`)
    // Ensure `log_alphabet_size >= split_exponent` (and strictly `> split_exponent` whenever
    // `msb_in_token` or `lsb_in_token` is non-zero) for 100% ISO/IEC 18181-1 compliance.
    let min_alpha = (global_max_sym + 1).max(2);
    let min_log_alpha_cfg = configs
        .iter()
        .map(|c| {
            if c.msb_in_token == 0 && c.lsb_in_token == 0 {
                c.split_exponent
            } else {
                c.split_exponent + 1
            }
        })
        .max()
        .unwrap_or(5);
    let log_alphabet_size = min_alpha
        .next_power_of_two()
        .trailing_zeros()
        .max(min_log_alpha_cfg)
        .clamp(5, 8);
    let table_size = 1usize << log_alphabet_size;

    bw.write_bool(false); // use_prefix_code = false
    bw.write_bits(log_alphabet_size - 5, 2);
    for &cfg in configs {
        write_integer_config(bw, cfg, log_alphabet_size);
    }

    let mut cluster_tables = Vec::with_capacity(num_clusters);
    for c in 0..num_clusters {
        let dist = normalize_ans_counts(&counts[c], max_sym_per_cluster[c], table_size);
        write_ans_histogram(bw, &dist, max_sym_per_cluster[c] + 1);
        cluster_tables.push(AnsClusterEncoder::from_dist(&dist, log_alphabet_size));
    }

    if tokens.is_empty() {
        return;
    }

    // Reverse rANS pass starting from ANS_SIGNATURE = 0x0013_0000
    let mut state: u32 = ANS_SIGNATURE;
    // `u32::MAX` sentinel means no 16-bit refill word was emitted for token `i`.
    let mut refills = vec![u32::MAX; tokens.len()];
    for (i, t) in tokens.iter().enumerate().rev() {
        let enc = &cluster_tables[t.cluster as usize];
        let sym = t.sym as usize;
        let freq = u32::from(enc.dist[sym]);
        if u64::from(state) >= (u64::from(freq) << 20) {
            refills[i] = state & 0xFFFF;
            state >>= 16;
        }
        let q = state / freq;
        let slot = (state % freq) as usize;
        let idx = u32::from(enc.inv_alias[enc.sym_start[sym] + slot]);
        state = (q << 12) | idx;
    }

    // Forward emission: 32-bit initial ANS state, then each token's optional 16-bit ANS refill
    // immediately followed by its hybrid integer extra bits!
    bw.write_bits(state, 32);
    for (i, t) in tokens.iter().enumerate() {
        let word = refills[i];
        if word != u32::MAX {
            bw.write_bits(word, 16);
        }
        bw.write_bits(t.extra_val, u32::from(t.extra_bits));
    }
}

pub(super) fn normalize_ans_counts(
    counts: &[u32; 256],
    max_sym: usize,
    table_size: usize,
) -> Vec<u16> {
    let mut dist = vec![0u16; table_size];
    let slice = &counts[..=max_sym];
    let total: u64 = slice.iter().map(|&c| u64::from(c)).sum();
    if total == 0 {
        dist[0] = ANS_TAB_SIZE as u16;
        return dist;
    }

    let active: Vec<usize> = slice
        .iter()
        .enumerate()
        .filter_map(|(s, &c)| (c > 0).then_some(s))
        .collect();
    if active.len() == 1 {
        dist[active[0]] = ANS_TAB_SIZE as u16;
        return dist;
    }

    let mut sum = 0i32;
    let mut best_sym = active[0];
    let mut best_cnt = 0u32;
    for &s in &active {
        let c = counts[s];
        if c > best_cnt {
            best_cnt = c;
            best_sym = s;
        }
        let scaled = ((u64::from(c) * (ANS_TAB_SIZE as u64) + (total / 2)) / total) as u16;
        let d = scaled.clamp(1, (ANS_TAB_SIZE - active.len() + 1) as u16);
        dist[s] = d;
        sum += i32::from(d);
    }

    let mut diff = (ANS_TAB_SIZE as i32) - sum;
    if diff > 0 {
        dist[best_sym] = (i32::from(dist[best_sym]) + diff) as u16;
    } else if diff < 0 {
        // Shave excess from the largest buckets first while keeping every active bucket >= 1.
        let mut sorted_active = active;
        sorted_active.sort_unstable_by(|&a, &b| dist[b].cmp(&dist[a]));
        while diff < 0 {
            for &s in &sorted_active {
                if diff == 0 {
                    break;
                }
                if dist[s] > 1 {
                    let take = i32::from(dist[s] - 1).min((-diff).max(1));
                    // Shave 1 at a time across large symbols if needed, or take directly from top
                    let step = if dist[s] > 8 {
                        take.min(i32::from(dist[s]) / 2).max(1)
                    } else {
                        1
                    };
                    let step = step.min(-diff);
                    dist[s] -= step as u16;
                    diff += step;
                }
            }
        }
    }
    debug_assert_eq!(
        dist.iter().map(|&d| usize::from(d)).sum::<usize>(),
        ANS_TAB_SIZE
    );
    dist
}

#[inline]
pub(super) fn write_ans_u8(bw: &mut LsbBitWriter, val: u8) {
    if val == 0 {
        bw.write_bool(false);
    } else {
        bw.write_bool(true);
        let n = 7 - val.leading_zeros();
        bw.write_bits(n, 3);
        bw.write_bits(u32::from(val) - (1u32 << n), n);
    }
}

/// Inverse of `read_prefix` in `jxl-coding-1.0.1/src/ans.rs:338-369`.
#[inline]
pub(super) fn write_ans_prefix(bw: &mut LsbBitWriter, code: u16) {
    match code {
        0 => {
            bw.write_bits(1, 3);
            bw.write_bool(false);
            bw.write_bool(true);
        }
        1 => {
            bw.write_bits(3, 3);
            bw.write_bool(true);
        }
        2 => {
            bw.write_bits(7, 3);
            bw.write_bool(true);
        }
        3 => {
            bw.write_bits(3, 3);
            bw.write_bool(false);
        }
        4 => {
            bw.write_bits(1, 3);
            bw.write_bool(true);
        }
        5 => {
            bw.write_bits(7, 3);
            bw.write_bool(false);
        }
        6 => bw.write_bits(4, 3),
        7 => bw.write_bits(2, 3),
        8 => bw.write_bits(5, 3),
        9 => bw.write_bits(6, 3),
        10 => bw.write_bits(0, 3),
        11 => {
            bw.write_bits(1, 3);
            bw.write_bool(false);
            bw.write_bool(false);
            bw.write_bool(true);
        }
        12 => {
            bw.write_bits(1, 3);
            bw.write_bool(false);
            bw.write_bool(false);
            bw.write_bool(false);
            bw.write_bool(false);
        }
        13 => {
            bw.write_bits(1, 3);
            bw.write_bool(false);
            bw.write_bool(false);
            bw.write_bool(false);
            bw.write_bool(true);
        }
        _ => unreachable!(),
    }
}

pub(super) fn write_ans_histogram(bw: &mut LsbBitWriter, dist: &[u16], min_alphabet_size: usize) {
    let active: Vec<usize> = dist
        .iter()
        .enumerate()
        .filter_map(|(s, &d)| (d > 0).then_some(s))
        .collect();

    if active.len() == 1 {
        // Unary distribution (`1`, `0`, `u8`)
        bw.write_bool(true);
        bw.write_bool(false);
        write_ans_u8(bw, active[0] as u8);
        return;
    }
    if active.len() == 2 {
        // Binary distribution (`1`, `1`, `v0`, `v1`, `12`-bit `prob(v0)`)
        let v0 = active[0];
        let v1 = active[1];
        bw.write_bool(true);
        bw.write_bool(true);
        write_ans_u8(bw, v0 as u8);
        write_ans_u8(bw, v1 as u8);
        bw.write_bits(u32::from(dist[v0]), 12);
        return;
    }

    // Compressed distribution (`0`, `0`, `shift = 12`, `alphabet_size >= 3`)
    bw.write_bool(false);
    bw.write_bool(false);
    // Encode shift = 12: 3 true bits (`len = 3`), then 3-bit value `12 - 7 = 5`.
    bw.write_bits(0b111, 3);
    bw.write_bits(5, 3);

    let alphabet_size = min_alphabet_size.max(3);
    write_ans_u8(bw, (alphabet_size - 3) as u8);

    let mut codes = vec![0u16; alphabet_size];
    let mut omit_pos = 0usize;
    let mut max_code = 0u16;
    for idx in 0..alphabet_size {
        let d = dist[idx];
        let c = if d == 0 {
            0
        } else {
            (32 - u32::from(d).leading_zeros()) as u16
        };
        codes[idx] = c;
        if idx == 0 || c > max_code {
            max_code = c;
            omit_pos = idx;
        }
    }

    // Emit prefix-coded log-counts, compressing long runs of zeros (`>= 5` zeros) via `code = 13`
    // after emitting the first `0` literally (guarantees `prev_dist == 0`, `idx != omit_pos + 1`,
    // and never places two `code = 13` ranges back-to-back).
    let mut rle_skip = vec![false; alphabet_size];
    let mut idx = 0usize;
    while idx < alphabet_size {
        if codes[idx] == 0
            && idx > 0
            && codes[idx - 1] == 0
            && !rle_skip[idx - 1]
            && idx != omit_pos + 1
        {
            let mut run = 0usize;
            while idx + run < alphabet_size && codes[idx + run] == 0 && idx + run != omit_pos {
                run += 1;
            }
            if run >= 4 {
                write_ans_prefix(bw, 13);
                write_ans_u8(bw, (run - 4) as u8);
                for flag in &mut rle_skip[idx..idx + run] {
                    *flag = true;
                }
                idx += run;
                continue;
            }
        }
        write_ans_prefix(bw, codes[idx]);
        idx += 1;
    }

    // Emit mantissa bits (`shift = 12` gives exact 1-unit precision `bitcount == zeros` for all `d`).
    for idx in 0..alphabet_size {
        if rle_skip[idx] || idx == omit_pos {
            continue;
        }
        let c = codes[idx];
        if c > 1 {
            let zeros = u32::from(c - 1);
            let extra = u32::from(dist[idx]) - (1u32 << zeros);
            bw.write_bits(extra, zeros);
        }
    }
}

pub(super) struct AnsClusterEncoder {
    pub(super) dist: Vec<u16>,
    pub(super) sym_start: [usize; 256],
    pub(super) inv_alias: Box<[u16; ANS_TAB_SIZE]>,
}

impl AnsClusterEncoder {
    /// Replicate `jxl-coding/src/ans.rs:180-255` verbatim across `0..table_size` and invert
    /// `(idx -> (symbol, offset))` across all `4096` ANS states.
    pub(super) fn from_dist(dist: &[u16], log_alphabet_size: u32) -> Self {
        let table_size = 1usize << log_alphabet_size;
        debug_assert_eq!(dist.len(), table_size);
        let log_bucket_size = 12 - log_alphabet_size;
        let bucket_size = 1u16 << log_bucket_size;
        let bucket_mask = bucket_size - 1;

        let mut sym_start = [0usize; 256];
        let mut acc = 0usize;
        for (i, &d) in dist.iter().enumerate() {
            sym_start[i] = acc;
            acc += usize::from(d);
        }
        debug_assert_eq!(acc, ANS_TAB_SIZE);

        let mut inv_alias = Box::new([0u16; ANS_TAB_SIZE]);

        if let Some(_single_sym) = dist.iter().position(|&d| usize::from(d) == ANS_TAB_SIZE) {
            for idx in 0..(ANS_TAB_SIZE as u16) {
                inv_alias[idx as usize] = idx;
            }
            return Self {
                dist: dist.to_vec(),
                sym_start,
                inv_alias,
            };
        }

        #[derive(Clone, Copy)]
        struct WorkingBucket {
            dist: u16,
            alias_symbol: u16,
            alias_offset: u16,
            alias_cutoff: u16,
        }

        let mut buckets: Vec<WorkingBucket> = dist
            .iter()
            .enumerate()
            .map(|(i, &d)| WorkingBucket {
                dist: d,
                alias_symbol: i as u16,
                alias_offset: 0,
                alias_cutoff: d,
            })
            .collect();

        let mut underfull = Vec::with_capacity(table_size);
        let mut overfull = Vec::with_capacity(table_size);
        for (idx, b) in buckets.iter().enumerate() {
            match b.dist.cmp(&bucket_size) {
                std::cmp::Ordering::Less => underfull.push(idx),
                std::cmp::Ordering::Equal => {}
                std::cmp::Ordering::Greater => overfull.push(idx),
            }
        }
        while let (Some(o), Some(u)) = (overfull.pop(), underfull.pop()) {
            let by = bucket_size - buckets[u].alias_cutoff;
            buckets[o].alias_cutoff -= by;
            buckets[u].alias_symbol = o as u16;
            buckets[u].alias_offset = buckets[o].alias_cutoff;
            match buckets[o].alias_cutoff.cmp(&bucket_size) {
                std::cmp::Ordering::Less => underfull.push(o),
                std::cmp::Ordering::Equal => {}
                std::cmp::Ordering::Greater => overfull.push(o),
            }
        }

        for idx in 0..(ANS_TAB_SIZE as u16) {
            let i = (idx >> log_bucket_size) as usize;
            let pos = idx & bucket_mask;
            let b = &buckets[i];
            let (sym, slot) = if b.alias_cutoff != bucket_size && pos >= b.alias_cutoff {
                let offset = (b.alias_offset - b.alias_cutoff) + pos;
                (b.alias_symbol as usize, offset as usize)
            } else {
                (i, pos as usize)
            };
            inv_alias[sym_start[sym] + slot] = idx;
        }

        Self {
            dist: dist.to_vec(),
            sym_start,
            inv_alias,
        }
    }
}
