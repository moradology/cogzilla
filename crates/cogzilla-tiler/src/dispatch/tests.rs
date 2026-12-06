use super::{ExecutionReceipt, GpuDecision, PathChoice};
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
