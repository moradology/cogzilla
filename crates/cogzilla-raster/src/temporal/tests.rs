use super::*;

#[test]
fn supports_gpu_agrees_with_gpu_mode_for_all_variants() {
    let mut gpu_count = 0usize;
    let mut cpu_only_count = 0usize;
    for op in TemporalOp::ALL {
        assert_eq!(op.supports_gpu(), op.gpu_mode().is_some(), "op={op:?}");
        if op.gpu_mode().is_some() {
            gpu_count += 1;
        } else {
            cpu_only_count += 1;
        }
    }
    assert_eq!(gpu_count, 7);
    assert_eq!(cpu_only_count, 7);
}

#[test]
fn parsing_aliases_case_whitespace_and_overflow_length() {
    assert_eq!(TemporalOp::from_str_opt("  MEAN  "), Some(TemporalOp::Mean));
    assert_eq!(TemporalOp::from_str_opt("STDEV"), Some(TemporalOp::Std));
    assert_eq!(TemporalOp::from_str_opt("std"), Some(TemporalOp::Std));
    assert_eq!(
        TemporalOp::from_str_opt("Deseasonalized_Anomaly"),
        Some(TemporalOp::DeseasonalizedAnomaly)
    );
    assert_eq!(TemporalOp::from_str_opt(""), None);
    assert_eq!(TemporalOp::from_str_opt("   "), None);
    // Longer than the 32-byte stack buffer
    assert_eq!(TemporalOp::from_str_opt(&"a".repeat(33)), None);
    assert_eq!(TemporalOp::from_str_opt("median"), None);
}

#[test]
fn classification_predicates_and_gpu_wire_codes() {
    let mut harmonic = Vec::new();
    let mut threshold = Vec::new();
    for op in TemporalOp::ALL {
        assert_eq!(op.requires_cf_time(), op.is_harmonic(), "op={op:?}");
        if op.is_harmonic() {
            harmonic.push(op);
        }
        if op.requires_threshold() {
            threshold.push(op);
        }
    }
    assert_eq!(
        harmonic,
        vec![
            TemporalOp::HarmonicAmp,
            TemporalOp::HarmonicPhase,
            TemporalOp::DeseasonalizedAnomaly,
        ]
    );
    assert_eq!(
        threshold,
        vec![
            TemporalOp::CountAbove,
            TemporalOp::CountBelow,
            TemporalOp::DegreeDays,
        ]
    );
    for (i, op) in TemporalOp::ALL.into_iter().take(7).enumerate() {
        assert_eq!(op.gpu_mode(), Some(i as u32));
    }
    for op in TemporalOp::ALL.into_iter().skip(7) {
        assert_eq!(op.gpu_mode(), None);
    }
}
