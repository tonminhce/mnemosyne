//! Phase 2B memory accounting, zero-expansion GQA, and property tests.

use mnemosyne_core::{DType, MemoryBudget, MemoryCategory, MemoryLedger, MnemosyneError, Tensor};
use mnemosyne_cpu::{matmul, repeat_kv, scaled_dot_product_attention};
use proptest::prelude::*;

#[test]
fn gqa_sdpa_avoids_kv_head_expansion_and_tracks_scratch() {
    let ledger = MemoryLedger::new_shared(MemoryBudget::new(8192));

    // Q: [1, 6, 4, 8] = 768 B
    let q = Tensor::full([1, 6, 4, 8], 0.25, MemoryCategory::Activations, &ledger).expect("q");
    // K, V: [1, 2, 16, 8] = 1024 B each (GQA 3:1 ratio).
    // Full H_q-expanded K/V copy would be 3072 B each!
    let k = Tensor::full([1, 2, 16, 8], 0.5, MemoryCategory::KvCache, &ledger).expect("k");
    let v = Tensor::full([1, 2, 16, 8], -0.25, MemoryCategory::KvCache, &ledger).expect("v");
    let before = ledger.snapshot().expect("before").total_bytes;
    assert_eq!(before, 768 + 1024 + 1024);

    // Output [1, 6, 4, 8] = 768 B + single-row score scratch [16] = 64 B -> peak = before + 64 + 768.
    let out = scaled_dot_product_attention(
        &q,
        &k,
        &v,
        None,
        true,
        12,
        None,
        MemoryCategory::Activations,
        &ledger,
    )
    .expect("sdpa");
    let snap = ledger.snapshot().expect("after");
    assert_eq!(snap.total_bytes, before + 768);
    assert_eq!(snap.peak_bytes, before + 64 + 768);
    assert_eq!(out.shape().dims(), &[1, 6, 4, 8]);

    drop(out);
    drop(v);
    drop(k);
    drop(q);
    assert_eq!(ledger.snapshot().expect("released").total_bytes, 0);
}

#[test]
fn repeat_kv_n1_is_zero_copy_and_sdpa_tight_budget_rejects_cleanly() {
    let ledger = MemoryLedger::new_shared(MemoryBudget::unlimited());
    let kv = Tensor::full([1, 2, 4, 8], 1.0, MemoryCategory::KvCache, &ledger).expect("kv");
    let rep1 = repeat_kv(&kv, 1, MemoryCategory::KvCache, &ledger).expect("rep1");
    assert!(rep1.shares_storage_with(&kv));
    assert_eq!(ledger.snapshot().expect("snap").total_bytes, 256);

    // Budget allows Q (64B) + K (128B) + V (128B) = 320B, plus scratch (16B) = 336B,
    // leaving insufficient room for output (64B) under cap 360B.
    let tight = MemoryLedger::new_shared(MemoryBudget::new(360));
    let q = Tensor::zeros(
        [1, 2, 2, 4],
        DType::F32,
        MemoryCategory::Activations,
        &tight,
    )
    .expect("q");
    let k = Tensor::zeros([1, 2, 4, 4], DType::F32, MemoryCategory::KvCache, &tight).expect("k");
    let v = Tensor::zeros([1, 2, 4, 4], DType::F32, MemoryCategory::KvCache, &tight).expect("v");
    let err = scaled_dot_product_attention(
        &q,
        &k,
        &v,
        None,
        true,
        0,
        None,
        MemoryCategory::Activations,
        &tight,
    )
    .expect_err("tight budget must reject SDPA output");
    assert!(matches!(err, MnemosyneError::MemoryBudgetExceeded { .. }));
    assert_eq!(tight.snapshot().expect("no leak").total_bytes, 320);
}

#[test]
fn unsqueeze_squeeze_and_cat_ledger_accounting() {
    let ledger = MemoryLedger::new_shared(MemoryBudget::unlimited());
    let a = Tensor::full([2, 3], 1.0, MemoryCategory::Activations, &ledger).expect("24B");
    let b = Tensor::full([2, 1], 2.0, MemoryCategory::Activations, &ledger).expect("8B");
    let c = Tensor::cat(&[&a, &b], 1, MemoryCategory::Activations, &ledger).expect("32B");
    assert_eq!(c.shape().dims(), &[2, 4]);
    assert_eq!(ledger.snapshot().expect("snap").total_bytes, 24 + 8 + 32);
    drop(a);
    drop(b);
    drop(c);
    assert_eq!(ledger.snapshot().expect("zero").total_bytes, 0);
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(32))]

    #[test]
    fn prop_causal_sdpa_does_not_depend_on_future_tokens(
        q_vals in prop::collection::vec(-2.0_f32..2.0_f32, 32),
        k_vals in prop::collection::vec(-2.0_f32..2.0_f32, 32),
        v_vals in prop::collection::vec(-2.0_f32..2.0_f32, 32),
        cutoff in 0_usize..4,
    ) {
        let ledger = MemoryLedger::new_shared(MemoryBudget::unlimited());
        // [1, 2, 4, 4]
        let q = Tensor::from_vec(q_vals, [1, 2, 4, 4], MemoryCategory::Activations, &ledger)
            .expect("q");
        let k1 = Tensor::from_vec(k_vals.clone(), [1, 2, 4, 4], MemoryCategory::KvCache, &ledger)
            .expect("k1");
        let v1 = Tensor::from_vec(v_vals.clone(), [1, 2, 4, 4], MemoryCategory::KvCache, &ledger)
            .expect("v1");

        // Corrupt all future tokens > cutoff across both heads.
        let mut k2_vals = k_vals;
        let mut v2_vals = v_vals;
        for h in 0..2 {
            for pos in (cutoff + 1)..4 {
                for d in 0..4 {
                    let idx = (h * 4 + pos) * 4 + d;
                    k2_vals[idx] += 50.0;
                    v2_vals[idx] -= 50.0;
                }
            }
        }
        let k2 = Tensor::from_vec(k2_vals, [1, 2, 4, 4], MemoryCategory::KvCache, &ledger)
            .expect("k2");
        let v2 = Tensor::from_vec(v2_vals, [1, 2, 4, 4], MemoryCategory::KvCache, &ledger)
            .expect("v2");

        let out1 = scaled_dot_product_attention(
            &q, &k1, &v1, None, true, 0, None, MemoryCategory::Activations, &ledger,
        )
        .expect("out1")
        .to_vec_f32()
        .expect("v1");
        let out2 = scaled_dot_product_attention(
            &q, &k2, &v2, None, true, 0, None, MemoryCategory::Activations, &ledger,
        )
        .expect("out2")
        .to_vec_f32()
        .expect("v2");

        // Outputs for positions 0..=cutoff must be bit-identical regardless of future tokens!
        for h in 0..2 {
            for pos in 0..=cutoff {
                for d in 0..4 {
                    let idx = (h * 4 + pos) * 4 + d;
                    prop_assert_eq!(out1[idx].to_bits(), out2[idx].to_bits());
                }
            }
        }
    }

    #[test]
    fn prop_batched_matmul_matches_per_slice_2d(
        lhs_vals in prop::collection::vec(-3.0_f32..3.0_f32, 3 * 2 * 4),
        rhs_vals in prop::collection::vec(-3.0_f32..3.0_f32, 4 * 5),
    ) {
        let ledger = MemoryLedger::new_shared(MemoryBudget::unlimited());
        let lhs = Tensor::from_vec(lhs_vals, [3, 2, 4], MemoryCategory::Activations, &ledger)
            .expect("lhs");
        let rhs = Tensor::from_vec(rhs_vals, [1, 4, 5], MemoryCategory::Weights, &ledger)
            .expect("rhs");
        let batched = matmul(&lhs, &rhs, MemoryCategory::Activations, &ledger)
            .expect("batched")
            .to_vec_f32()
            .expect("vec");

        let rhs_2d = rhs.squeeze(0).expect("squeeze rhs");
        for b in 0..3 {
            let lhs_slice = lhs.narrow(0, b, 1).expect("narrow").squeeze(0).expect("squeeze lhs");
            let single = matmul(&lhs_slice, &rhs_2d, MemoryCategory::Activations, &ledger)
                .expect("2d")
                .to_vec_f32()
                .expect("v");
            prop_assert_eq!(&batched[b * 10..(b + 1) * 10], single.as_slice());
        }
    }
}
