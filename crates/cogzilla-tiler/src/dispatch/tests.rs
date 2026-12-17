use super::{ExecutionReceipt, GpuDecision, MosaicReceiptSummary, PathChoice};
use crate::plan::RenderPath;

#[test]
fn receipt_is_compact_and_projects_honestly() {
    assert!(std::mem::size_of::<ExecutionReceipt>() <= 2);

    let pt = ExecutionReceipt::passthrough();
    assert_eq!(pt.path, PathChoice::ZeroDecodePassthrough);
    assert_eq!(pt.to_render_path(), RenderPath::Passthrough);

    let empty = ExecutionReceipt::synthesized_empty();
    assert_eq!(empty.path, PathChoice::SynthesizedEmpty);
    assert_eq!(empty.to_render_path(), RenderPath::FusedCpu);

    let gpu = ExecutionReceipt::gpu();
    assert_eq!(gpu.path, PathChoice::Gpu);
    assert_eq!(gpu.gpu, GpuDecision::Succeeded);
    assert_eq!(gpu.to_render_path(), RenderPath::Gpu);

    let fallback = ExecutionReceipt::fused_cpu(GpuDecision::Declined);
    assert_eq!(fallback.path, PathChoice::FusedCpu);
    assert_eq!(fallback.gpu, GpuDecision::Declined);
    assert_eq!(fallback.to_render_path(), RenderPath::FusedCpu);
}

#[test]
fn mosaic_receipt_summary_is_two_bytes_and_distinguishes_empty_homogeneous_mixed() {
    assert_eq!(std::mem::size_of::<MosaicReceiptSummary>(), 2);

    let empty = MosaicReceiptSummary::default();
    assert!(empty.is_empty());
    assert!(!empty.is_homogeneous());
    assert!(!empty.is_mixed());
    assert_eq!(empty.to_receipt(), ExecutionReceipt::synthesized_empty());

    let mut homogeneous_gpu = MosaicReceiptSummary::default();
    homogeneous_gpu.record(ExecutionReceipt::gpu());
    homogeneous_gpu.record(ExecutionReceipt::gpu());
    assert!(!homogeneous_gpu.is_empty());
    assert!(homogeneous_gpu.is_homogeneous());
    assert!(!homogeneous_gpu.is_mixed());
    assert_eq!(homogeneous_gpu.to_receipt(), ExecutionReceipt::gpu());

    let mut mixed_with_gpu_fallback = MosaicReceiptSummary::default();
    mixed_with_gpu_fallback.record(ExecutionReceipt::passthrough());
    mixed_with_gpu_fallback.record(ExecutionReceipt::fused_cpu(GpuDecision::Declined));
    assert!(mixed_with_gpu_fallback.is_mixed());
    assert!(!mixed_with_gpu_fallback.is_homogeneous());
    assert_eq!(
        mixed_with_gpu_fallback.to_receipt(),
        ExecutionReceipt::generic(GpuDecision::Declined)
    );

    let mut mixed_with_gpu_success = MosaicReceiptSummary::default();
    mixed_with_gpu_success.record(ExecutionReceipt::fused_cpu(GpuDecision::Declined));
    mixed_with_gpu_success.record(ExecutionReceipt::gpu());
    assert!(mixed_with_gpu_success.is_mixed());
    assert_eq!(
        mixed_with_gpu_success.to_receipt(),
        ExecutionReceipt::generic(GpuDecision::Succeeded)
    );
}
