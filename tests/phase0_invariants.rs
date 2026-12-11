//! Cross-crate Phase 0 invariant tests for Project Mnemosyne.

use mnemosyne_core::{
    DType, Device, Layout, MemoryBudget, MemoryCategory, MemoryLedger, MnemosyneError,
};
use mnemosyne_cpu::{CpuBackendInfo, detect_cpu_features};

#[test]
fn transformer_kv_and_weight_layout_invariants() {
    // 4D KV cache tensor: [batch=2, n_kv_heads=8, seq_len=16, head_dim=64] in BF16.
    let kv = Layout::contiguous(DType::BF16, [2, 8, 16, 64]).expect("valid 4D KV layout");
    assert_eq!(kv.strides().as_slice(), &[8192, 1024, 64, 1]);
    assert_eq!(kv.num_elements().expect("elements"), 16_384);
    assert_eq!(kv.size_bytes().expect("bytes"), 32_768);
    assert!(kv.is_contiguous());

    // Transpose heads and sequence axes (zero-copy view).
    let kv_seq_first = kv.transpose(1, 2).expect("transpose dims 1 and 2");
    assert_eq!(kv_seq_first.shape().dims(), &[2, 16, 8, 64]);
    assert_eq!(kv_seq_first.strides().as_slice(), &[8192, 64, 1024, 1]);
    assert!(!kv_seq_first.is_contiguous());
    assert_eq!(
        kv.byte_offset(&[1, 5, 11, 42]).expect("orig offset"),
        kv_seq_first
            .byte_offset(&[1, 11, 5, 42])
            .expect("transposed offset")
    );

    // 2D linear weight matrix: [out_features=4096, in_features=1024] in F32.
    let weight = Layout::contiguous(DType::F32, [4096, 1024]).expect("valid 2D weight layout");
    assert_eq!(weight.strides().as_slice(), &[1024, 1]);
    assert_eq!(
        weight.required_storage_bytes().expect("bytes"),
        4096 * 1024 * 4
    );
}

#[test]
fn absurd_shape_overflow_is_rejected_explicitly() {
    let err = Layout::contiguous(DType::F32, [usize::MAX, 2])
        .expect_err("must reject element count overflow");
    assert!(matches!(err, MnemosyneError::SizeOverflow { .. }));
}

#[test]
fn simulated_16gb_budget_enforces_hard_ceiling() {
    const GIB: usize = 1024 * 1024 * 1024;
    let budget = MemoryBudget::new(12 * GIB)
        .with_weights_target(8 * GIB)
        .with_kv_cache_target(3 * GIB)
        .with_activations_target(512 * 1024 * 1024)
        .with_scratch_target(512 * 1024 * 1024);
    let ledger = MemoryLedger::new(budget);

    ledger
        .try_allocate(MemoryCategory::Weights, 7 * GIB)
        .expect("7 GiB weights fit");
    ledger
        .try_allocate(MemoryCategory::KvCache, 3 * GIB)
        .expect("3 GiB KV cache fits");
    ledger
        .try_allocate(MemoryCategory::Activations, GIB)
        .expect("1 GiB activations fit");

    // 2 GiB expansion exceeds 12 GiB hard limit (only 1 GiB remaining).
    let err = ledger
        .try_allocate(MemoryCategory::KvCache, 2 * GIB)
        .expect_err("over-budget KV cache expansion must fail");
    assert_eq!(
        err,
        MnemosyneError::MemoryBudgetExceeded {
            category: MemoryCategory::KvCache,
            requested_bytes: 2 * GIB,
            available_bytes: GIB,
            limit_bytes: 12 * GIB,
        }
    );

    // Ledger state must remain intact after failed reservation.
    let snap = ledger.snapshot().expect("snapshot");
    assert_eq!(snap.total_bytes, 11 * GIB);
    assert_eq!(snap.peak_bytes, 11 * GIB);
    assert_eq!(snap.available_bytes(), GIB);
}

#[test]
fn host_cpu_detection_is_consistent() {
    let features = detect_cpu_features();
    let info = CpuBackendInfo::probe();
    assert_eq!(info.device, Device::Cpu);
    assert!(info.device.is_available_on_host());
    assert!(!Device::Metal { index: 0 }.is_available_on_host());
    assert_eq!(info.features, features);
    assert_eq!(
        info.active_kernel_tier(),
        mnemosyne_cpu::active_kernel_tier().as_str()
    );
    if cfg!(target_arch = "x86_64") && features.avx2 && features.fma {
        assert_eq!(info.active_kernel_tier(), "x86_64-avx2-fma");
    }
}
