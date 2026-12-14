use super::CoalescerConfig;
use cogzilla_tiler::{
    TileByteReq, coalesce_ranges, parse_content_range_total_str, validate_content_range_headers,
};

#[test]
fn default_config_uses_1ms_window_streaming_and_32k_gap_coalescing() {
    let cfg = CoalescerConfig::default();
    assert!(cfg.enabled);
    assert!(cfg.streaming);
    assert_eq!(cfg.window_ms, 1);
    assert_eq!(cfg.max_gap_bytes, 32 * 1024);
    assert_eq!(cfg.max_span_bytes, 2 * 1024 * 1024);
    assert!(cfg.early_flush_items >= 16);
    assert!(cfg.early_flush_bytes >= cfg.max_span_bytes);
}

#[test]
fn custom_config_copy_and_equality() {
    let a = CoalescerConfig {
        enabled: false,
        window_ms: 0,
        max_gap_bytes: 0,
        max_span_bytes: 64 * 1024,
        early_flush_items: 4,
        early_flush_bytes: 64 * 1024,
        streaming: false,
    };
    let b = a;
    assert_eq!(a, b);
    assert_ne!(a, CoalescerConfig::default());
}

#[test]
fn coalescing_empty_and_single_inputs() {
    assert!(coalesce_ranges(vec![], 32 * 1024, 2 * 1024 * 1024).is_empty());

    let single = coalesce_ranges(
        vec![TileByteReq {
            slot: 7,
            offset: 4096,
            len: 256,
        }],
        0,
        1024,
    );
    assert_eq!(single.len(), 1);
    assert_eq!((single[0].start, single[0].end), (4096, 4352));
    assert_eq!(single[0].items.len(), 1);
    assert_eq!(single[0].items[0].slot, 7);
}

#[test]
fn coalescing_respects_gap_threshold_and_zero_gap_mode() {
    let reqs = vec![
        TileByteReq {
            slot: 0,
            offset: 1000,
            len: 500,
        },
        TileByteReq {
            slot: 1,
            offset: 1500,
            len: 500,
        }, // adjacent
        TileByteReq {
            slot: 2,
            offset: 1200,
            len: 400,
        }, // overlapping
        TileByteReq {
            slot: 3,
            offset: 2001,
            len: 100,
        }, // 1-byte gap
        TileByteReq {
            slot: 4,
            offset: 50_000,
            len: 100,
        }, // > 32 KiB gap
    ];
    let zero_spans = coalesce_ranges(reqs.clone(), 0, 2 * 1024 * 1024);
    assert_eq!(zero_spans.len(), 3);
    assert_eq!((zero_spans[0].start, zero_spans[0].end), (1000, 2000));
    assert_eq!((zero_spans[1].start, zero_spans[1].end), (2001, 2101));
    assert_eq!((zero_spans[2].start, zero_spans[2].end), (50_000, 50_100));

    let cfg = CoalescerConfig::default();
    let default_spans = coalesce_ranges(reqs, cfg.max_gap_bytes, cfg.max_span_bytes);
    assert_eq!(default_spans.len(), 2);
    assert_eq!((default_spans[0].start, default_spans[0].end), (1000, 2101));
    assert_eq!(default_spans[0].items.len(), 4);
    assert_eq!(
        (default_spans[1].start, default_spans[1].end),
        (50_000, 50_100)
    );
}

#[test]
fn coalescing_gap_exact_boundary_merges_and_plus_one_splits() {
    let gap = 1024u64;
    let max_span = 100_000u64;

    let exact_gap = vec![
        TileByteReq {
            slot: 0,
            offset: 0,
            len: 100,
        },
        TileByteReq {
            slot: 1,
            offset: 100 + gap,
            len: 100,
        },
    ];
    let merged = coalesce_ranges(exact_gap, gap, max_span);
    assert_eq!(merged.len(), 1);
    assert_eq!((merged[0].start, merged[0].end), (0, 200 + gap));
    assert_eq!(merged[0].items.len(), 2);

    let over_gap = vec![
        TileByteReq {
            slot: 0,
            offset: 0,
            len: 100,
        },
        TileByteReq {
            slot: 1,
            offset: 100 + gap + 1,
            len: 100,
        },
    ];
    let split = coalesce_ranges(over_gap, gap, max_span);
    assert_eq!(split.len(), 2);
    assert_eq!((split[0].start, split[0].end), (0, 100));
    assert_eq!(
        (split[1].start, split[1].end),
        (100 + gap + 1, 200 + gap + 1)
    );
}

#[test]
fn coalescing_max_span_cap_exact_boundary_and_chain_splitting() {
    // Exact max_span_bytes merges; +1 byte splits.
    let exact = coalesce_ranges(
        vec![
            TileByteReq {
                slot: 0,
                offset: 0,
                len: 500,
            },
            TileByteReq {
                slot: 1,
                offset: 500,
                len: 500,
            },
        ],
        1024,
        1000,
    );
    assert_eq!(exact.len(), 1);
    assert_eq!((exact[0].start, exact[0].end), (0, 1000));

    let over = coalesce_ranges(
        vec![
            TileByteReq {
                slot: 0,
                offset: 0,
                len: 500,
            },
            TileByteReq {
                slot: 1,
                offset: 500,
                len: 501,
            },
        ],
        1024,
        1000,
    );
    assert_eq!(over.len(), 2);
    assert_eq!((over[0].start, over[0].end), (0, 500));
    assert_eq!((over[1].start, over[1].end), (500, 1001));

    // Chain of 6 adjacent 400-byte ranges with max_span = 1000 -> 3 spans of 800 bytes each.
    let chain: Vec<TileByteReq> = (0..6u64)
        .map(|i| TileByteReq {
            slot: i as usize,
            offset: i * 400,
            len: 400,
        })
        .collect();
    let spans = coalesce_ranges(chain, 0, 1000);
    assert_eq!(spans.len(), 3);
    for span in &spans {
        assert!(span.end - span.start <= 1000);
        assert_eq!(span.items.len(), 2);
    }
    assert_eq!((spans[0].start, spans[0].end), (0, 800));
    assert_eq!((spans[1].start, spans[1].end), (800, 1600));
    assert_eq!((spans[2].start, spans[2].end), (1600, 2400));
}

#[test]
fn coalescing_single_oversized_range_still_emits_span() {
    let spans = coalesce_ranges(
        vec![
            TileByteReq {
                slot: 0,
                offset: 0,
                len: 5000,
            },
            TileByteReq {
                slot: 1,
                offset: 5000,
                len: 100,
            },
        ],
        1024,
        1000,
    );
    assert_eq!(spans.len(), 2);
    assert_eq!((spans[0].start, spans[0].end), (0, 5000));
    assert_eq!((spans[1].start, spans[1].end), (5000, 5100));
}

#[test]
fn coalescing_out_of_order_duplicates_and_contained_ranges_preserve_slots() {
    let reqs = vec![
        TileByteReq {
            slot: 3,
            offset: 2000,
            len: 200,
        },
        TileByteReq {
            slot: 1,
            offset: 100,
            len: 500,
        }, // outer: 100..600
        TileByteReq {
            slot: 4,
            offset: 2000,
            len: 200,
        }, // exact duplicate of slot 3
        TileByteReq {
            slot: 2,
            offset: 200,
            len: 100,
        }, // strictly contained in 100..600
        TileByteReq {
            slot: 0,
            offset: 50,
            len: 100,
        }, // partial overlap: 50..150
    ];
    let spans = coalesce_ranges(reqs, 0, 10_000);
    assert_eq!(spans.len(), 2);

    assert_eq!((spans[0].start, spans[0].end), (50, 600));
    let mut s0_slots: Vec<usize> = spans[0].items.iter().map(|i| i.slot).collect();
    s0_slots.sort_unstable();
    assert_eq!(s0_slots, vec![0, 1, 2]);

    assert_eq!((spans[1].start, spans[1].end), (2000, 2200));
    let mut s1_slots: Vec<usize> = spans[1].items.iter().map(|i| i.slot).collect();
    s1_slots.sort_unstable();
    assert_eq!(s1_slots, vec![3, 4]);
}

#[test]
fn parse_content_range_total_handles_valid_wildcard_and_malformed_headers() {
    assert_eq!(parse_content_range_total_str("bytes 0-99/1000"), Some(1000));
    assert_eq!(
        parse_content_range_total_str("  bytes 100-199 / 9876543210  "),
        Some(9_876_543_210)
    );
    assert_eq!(parse_content_range_total_str("bytes 0-99/*"), None);
    assert_eq!(parse_content_range_total_str("bytes 0-99/ * "), None);
    assert_eq!(parse_content_range_total_str("bytes 0-99"), None);
    assert_eq!(parse_content_range_total_str("bytes 0-99/notanumber"), None);
    assert_eq!(parse_content_range_total_str(""), None);
}

#[test]
fn content_range_starts_at_validates_prefix_case_and_offset() {
    assert!(validate_content_range_headers(
        None,
        Some("bytes 0-99/1000"),
        0
    ));
    assert!(validate_content_range_headers(
        None,
        Some("  bytes 4096-8191/65536  "),
        4096
    ));
    assert!(validate_content_range_headers(
        None,
        Some("BYTES 128-255/*"),
        128
    ));
    assert!(!validate_content_range_headers(
        None,
        Some("bytes 0-99/1000"),
        1
    ));
    assert!(!validate_content_range_headers(
        None,
        Some("items 0-99/1000"),
        0
    ));
    assert!(!validate_content_range_headers(
        None,
        Some("bytes */1000"),
        0
    ));
    assert!(!validate_content_range_headers(
        None,
        Some("bytes abc-99/1000"),
        0
    ));
    assert!(!validate_content_range_headers(None, Some(""), 0));
    assert!(!validate_content_range_headers(
        Some("multipart/byteranges; boundary=abc"),
        Some("bytes 0-99/1000"),
        0
    ));
}

#[test]
fn coalescing_near_u64_max_does_not_wrap_or_panic_1665() {
    let spans = coalesce_ranges(
        vec![
            TileByteReq {
                slot: 0,
                offset: u64::MAX,
                len: 1,
            },
            TileByteReq {
                slot: 1,
                offset: u64::MAX - 10,
                len: 20,
            },
        ],
        32 * 1024,
        1024 * 1024,
    );
    assert_eq!(spans.len(), 1);
    assert_eq!(spans[0].start, u64::MAX - 10);
    assert_eq!(spans[0].end, u64::MAX);
    assert_eq!(spans[0].items.len(), 2);
}

#[test]
fn user_settings_preserve_streaming_and_recompute_flush_threshold() {
    let cfg = CoalescerConfig {
        streaming: false,
        ..Default::default()
    }
    .with_user_settings(false, 3, 123, 8 * 1024 * 1024);
    assert!(!cfg.streaming);
    assert!(!cfg.enabled);
    assert_eq!(cfg.window_ms, 3);
    assert_eq!(cfg.max_gap_bytes, 123);
    assert_eq!(cfg.early_flush_bytes, 8 * 1024 * 1024);

    let small = cfg.with_user_settings(true, 0, 0, 1024);
    assert_eq!(small.max_span_bytes, 1024);
    assert_eq!(small.early_flush_bytes, 2 * 1024 * 1024);
    let reset = cfg.with_user_settings(true, 0, 0, 0);
    assert!(!reset.streaming);
    assert_eq!(reset.max_span_bytes, 2 * 1024 * 1024);
    assert_eq!(reset.early_flush_bytes, 2 * 1024 * 1024);
}
