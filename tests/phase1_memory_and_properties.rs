//! Phase 1 memory accounting invariants (1-12) and property-based view tests.

use std::sync::Arc;
use std::thread;

use mnemosyne_core::{
    CpuStorage, DType, MemoryBudget, MemoryCategory, MemoryLedger, MnemosyneError, Tensor,
};
use proptest::prelude::*;

#[test]
fn invariant_01_creating_storage_reserves_memory() {
    let ledger = MemoryLedger::new_shared(MemoryBudget::new(4096));
    let t = Tensor::zeros([16, 8], DType::F32, MemoryCategory::Weights, &ledger).expect("alloc");
    let snap = ledger.snapshot().expect("snap");
    assert_eq!(snap.weights_bytes, 16 * 8 * 4);
    assert_eq!(snap.total_bytes, 16 * 8 * 4);
    assert_eq!(t.storage_diagnostics().storage_allocated_bytes, 512);
    assert_eq!(t.storage_diagnostics().guaranteed_alignment_bytes, 4);
}

#[test]
fn invariant_02_cloning_tensor_does_not_duplicate_accounting() {
    let ledger = MemoryLedger::new_shared(MemoryBudget::new(4096));
    let a = Tensor::full([4, 8], 1.5, MemoryCategory::Activations, &ledger).expect("alloc");
    let before = ledger.snapshot().expect("before").total_bytes;
    let b = a.clone();
    let after = ledger.snapshot().expect("after").total_bytes;

    assert_eq!(before, 128);
    assert_eq!(after, before);
    assert!(a.shares_storage_with(&b));
    assert_eq!(a.storage_ref_count(), 2);
}

#[test]
fn invariant_03_transposing_tensor_does_not_allocate_data_buffer() {
    let ledger = MemoryLedger::new_shared(MemoryBudget::new(4096));
    let a = Tensor::zeros([4, 8, 2], DType::F32, MemoryCategory::KvCache, &ledger).expect("alloc");
    let t = a.transpose(0, 2).expect("transpose");
    let p = t.permute(&[2, 0, 1]).expect("permute");
    assert_eq!(ledger.snapshot().expect("snap").total_bytes, 256);
    assert!(a.shares_storage_with(&t));
    assert!(a.shares_storage_with(&p));
    assert_eq!(a.storage_ref_count(), 3);
}

#[test]
fn invariant_04_slicing_tensor_does_not_duplicate_accounting() {
    let ledger = MemoryLedger::new_shared(MemoryBudget::new(4096));
    let a = Tensor::zeros([8, 8], DType::F32, MemoryCategory::Activations, &ledger).expect("alloc");
    let n = a.narrow(0, 2, 4).expect("narrow");
    let s = n.slice(1, 1, 7, 2).expect("slice");
    assert_eq!(ledger.snapshot().expect("snap").total_bytes, 256);
    assert!(a.shares_storage_with(&s));
    assert_eq!(s.storage_offset(), 17);
    assert_eq!(s.logical_bytes(), 4 * 3 * 4);
    assert_eq!(s.storage_diagnostics().storage_allocated_bytes, 256);
}

#[test]
fn invariant_05_dropping_original_keeps_existing_views_valid() {
    let ledger = MemoryLedger::new_shared(MemoryBudget::new(4096));
    #[allow(clippy::cast_precision_loss)]
    let data: Vec<f32> = (0..12).map(|i| i as f32).collect();
    let orig = Tensor::from_vec(data, [3, 4], MemoryCategory::Activations, &ledger).expect("alloc");
    let view = orig
        .narrow(0, 1, 2)
        .expect("narrow")
        .transpose(0, 1)
        .expect("transpose");
    drop(orig);

    assert_eq!(view.storage_ref_count(), 1);
    assert_eq!(ledger.snapshot().expect("snap").total_bytes, 48);
    assert_eq!(view.get_f32(&[2, 1]).expect("read"), 10.0);
    assert_eq!(
        view.to_vec_f32().expect("vec"),
        vec![4.0, 8.0, 5.0, 9.0, 6.0, 10.0, 7.0, 11.0]
    );
}

#[test]
fn invariant_06_dropping_final_owner_releases_reservation() {
    let ledger = MemoryLedger::new_shared(MemoryBudget::new(4096));
    let a = Tensor::zeros([10, 10], DType::F32, MemoryCategory::Weights, &ledger).expect("alloc");
    let b = a.transpose(0, 1).expect("transpose");
    let c = b.narrow(0, 1, 4).expect("narrow");
    drop(a);
    drop(b);
    assert_eq!(ledger.snapshot().expect("still live").total_bytes, 400);
    drop(c);
    assert_eq!(ledger.snapshot().expect("released").total_bytes, 0);
}

#[test]
fn invariant_07_budget_violations_return_explicit_errors() {
    let ledger = MemoryLedger::new_shared(MemoryBudget::new(256));
    let _a = Tensor::zeros([32], DType::F32, MemoryCategory::Weights, &ledger).expect("128B fits");
    let err = Tensor::zeros([33], DType::F32, MemoryCategory::KvCache, &ledger)
        .expect_err("132B exceeds remaining 128B");
    assert_eq!(
        err,
        MnemosyneError::MemoryBudgetExceeded {
            category: MemoryCategory::KvCache,
            requested_bytes: 132,
            available_bytes: 128,
            limit_bytes: 256,
        }
    );
    assert_eq!(ledger.snapshot().expect("snap").total_bytes, 128);
}

#[test]
fn invariant_08_failed_allocations_do_not_leak_reservations() {
    let ledger = MemoryLedger::new_shared(MemoryBudget::unlimited());
    let absurd_elems = (isize::MAX as usize / DType::F32.size_bytes()) + 1;
    let err = CpuStorage::zeros(absurd_elems, DType::F32, MemoryCategory::Scratch, &ledger)
        .expect_err("must fail host allocation cleanly");
    assert!(matches!(err, MnemosyneError::AllocationFailed { .. }));
    assert_eq!(ledger.snapshot().expect("no leaked bytes").total_bytes, 0);
}

#[test]
fn invariant_09_and_10_materialization_accounts_both_live_and_tracks_peak() {
    let ledger = MemoryLedger::new_shared(MemoryBudget::new(4096));
    let t = Tensor::zeros([4, 8], DType::F32, MemoryCategory::Activations, &ledger).expect("128B");
    let non_contig = t.transpose(0, 1).expect("transpose");
    assert_eq!(ledger.snapshot().expect("before").total_bytes, 128);

    let materialized = non_contig.contiguous().expect("materializes 128B");
    assert!(!t.shares_storage_with(&materialized));
    let both_live = ledger.snapshot().expect("both live");
    assert_eq!(both_live.total_bytes, 256);
    assert_eq!(both_live.peak_bytes, 256);

    drop(non_contig);
    drop(t);
    let after_drop_orig = ledger.snapshot().expect("one left");
    assert_eq!(after_drop_orig.total_bytes, 128);
    assert_eq!(after_drop_orig.peak_bytes, 256);

    drop(materialized);
    let after_all = ledger.snapshot().expect("zero");
    assert_eq!(after_all.total_bytes, 0);
    assert_eq!(after_all.peak_bytes, 256);
}

#[test]
fn invariant_11_zero_element_tensors_behave_consistently() {
    let ledger = MemoryLedger::new_shared(MemoryBudget::new(64));
    let z = Tensor::zeros([2, 0, 4], DType::F32, MemoryCategory::Activations, &ledger)
        .expect("zero-element tensor");
    assert_eq!(z.numel(), 0);
    assert_eq!(z.logical_bytes(), 0);
    assert!(z.is_contiguous());
    assert_eq!(z.strides().as_slice(), &[4, 4, 1]);
    assert_eq!(z.as_contiguous_f32_slice().expect("empty slice"), &[]);
    assert_eq!(z.to_vec_f32().expect("empty vec"), Vec::<f32>::new());

    let zt = z.transpose(0, 2).expect("transpose empty");
    assert!(zt.is_contiguous());
    assert!(zt.contiguous().expect("noop").shares_storage_with(&z));
    assert_eq!(ledger.snapshot().expect("snap").total_bytes, 0);
}

#[test]
fn invariant_12_concurrent_reservation_and_release_respect_budget() {
    const LIMIT: usize = 4096;
    let ledger = MemoryLedger::new_shared(MemoryBudget::new(LIMIT));
    let mut handles = Vec::new();

    for tid in 0..8_usize {
        let l = Arc::clone(&ledger);
        handles.push(thread::spawn(move || {
            for iter in 0..100_usize {
                let elems = ((tid * 13 + iter * 7) % 128) + 1;
                match Tensor::zeros([elems], DType::F32, MemoryCategory::Scratch, &l) {
                    Ok(tensor) => {
                        let snap = l.snapshot().expect("snap");
                        assert!(
                            snap.total_bytes <= LIMIT,
                            "observed total {} > limit {}",
                            snap.total_bytes,
                            LIMIT
                        );
                        assert_eq!(
                            snap.weights_bytes
                                + snap.kv_cache_bytes
                                + snap.activations_bytes
                                + snap.scratch_bytes
                                + snap.other_bytes,
                            snap.total_bytes
                        );
                        let view = tensor.narrow(0, 0, elems).expect("narrow");
                        drop(tensor);
                        drop(view);
                    }
                    Err(MnemosyneError::MemoryBudgetExceeded { .. }) => {}
                    Err(other) => panic!("unexpected concurrent error: {other}"),
                }
            }
        }));
    }

    for h in handles {
        h.join().expect("worker joined");
    }

    let final_snap = ledger.snapshot().expect("final snap");
    assert_eq!(final_snap.total_bytes, 0);
    assert!(final_snap.peak_bytes <= LIMIT);
}

#[test]
fn constructor_rejects_mismatched_shape_and_overflow_without_mutating_ledger() {
    let ledger = MemoryLedger::new_shared(MemoryBudget::new(4096));
    let mismatch = Tensor::from_vec(
        vec![1.0, 2.0, 3.0],
        [2, 2],
        MemoryCategory::Weights,
        &ledger,
    )
    .expect_err("length mismatch must fail before allocation");
    assert!(matches!(mismatch, MnemosyneError::IncompatibleShape { .. }));

    let overflow = Tensor::zeros(
        [usize::MAX, 2],
        DType::F32,
        MemoryCategory::Weights,
        &ledger,
    )
    .expect_err("shape overflow must fail before allocation");
    assert!(matches!(overflow, MnemosyneError::SizeOverflow { .. }));

    let snap = ledger.snapshot().expect("snap");
    assert_eq!(snap.total_bytes, 0);
    assert_eq!(snap.peak_bytes, 0);
}

fn shape_strategy() -> impl Strategy<Value = Vec<usize>> {
    prop::collection::vec(0_usize..=5, 0..=4)
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    #[test]
    fn prop_views_and_contiguous_preserve_data_and_release_ledger(shape in shape_strategy()) {
        let ledger = MemoryLedger::new_shared(MemoryBudget::unlimited());
        let numel: usize = shape.iter().product();
        #[allow(clippy::cast_precision_loss)]
        let data: Vec<f32> = (0..numel).map(|i| (i as f32) * 0.5).collect();

        let t = Tensor::from_vec(data.clone(), shape.clone(), MemoryCategory::Activations, &ledger)
            .expect("from_vec");
        prop_assert_eq!(t.numel(), numel);
        prop_assert!(t.is_contiguous());
        prop_assert_eq!(t.to_vec_f32().expect("to_vec"), data.clone());

        let rank = t.rank();
        if rank >= 2 {
            let rev_axes: Vec<usize> = (0..rank).rev().collect();
            let perm = t.permute(&rev_axes).expect("reverse permute");
            let back = perm.permute(&rev_axes).expect("double reverse permute");
            prop_assert_eq!(back.shape().dims(), shape.as_slice());
            prop_assert_eq!(back.strides(), t.strides());
            prop_assert_eq!(back.to_vec_f32().expect("back vec"), data);

            let dense_perm = perm.contiguous().expect("contiguous");
            prop_assert!(dense_perm.is_contiguous());
            prop_assert_eq!(dense_perm.to_vec_f32().expect("dense"), perm.to_vec_f32().expect("perm"));
            prop_assert_eq!(dense_perm.shares_storage_with(&perm), perm.is_contiguous());

            let flat = perm.reshape([numel]).expect("reshape flat");
            prop_assert_eq!(flat.to_vec_f32().expect("flat vec"), perm.to_vec_f32().expect("perm"));
        }

        if rank >= 1 && shape[0] >= 2 {
            let sliced = t.slice(0, 1, shape[0], 2).expect("strided slice");
            let dense_sliced = sliced.contiguous().expect("contiguous slice");
            prop_assert_eq!(dense_sliced.to_vec_f32().expect("sliced"), sliced.to_vec_f32().expect("orig"));
        }

        drop(t);
        prop_assert_eq!(ledger.snapshot().expect("snap").total_bytes, 0);
    }
}
