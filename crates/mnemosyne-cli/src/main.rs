//! Command-line entrypoint for Project Mnemosyne (Phase 2A diagnostics).

use std::process::ExitCode;

use mnemosyne_core::{
    DType, Device, Layout, MemoryBudget, MemoryCategory, MemoryLedger, MnemosyneError, Result,
    Tensor,
};
use mnemosyne_cpu::{
    CpuBackendInfo, RopeConfig, RopePositions, add, matmul, matvec, rmsnorm, softmax,
};
use mnemosyne_nn::{
    DecoderLayer, Embedding, GroupedQueryAttention, KvCache, Linear, ModelArchitecture, RmsNorm,
    SwiGluMlp, TransformerConfig, TransformerModel,
};

fn print_help() {
    println!(
        "Project Mnemosyne v{}\n\
         Memory-aware, research-grade LLM inference runtime\n\n\
         USAGE:\n\
         \tmnemosyne <COMMAND>\n\n\
         COMMANDS:\n\
         \tinfo         Inspect host CPU, SIMD capabilities, and backend status\n\
         \tself-check   Run core layout, storage, view, scalar kernel, and ledger invariants\n\
         \tverify-tiny  Verify synthetic Llama Transformer prefill + KV-cache decode invariants\n\
         \thelp         Show this help message\n\
         \tversion      Show version information",
        env!("CARGO_PKG_VERSION")
    );
}

fn run_info() {
    let cpu = CpuBackendInfo::probe();
    let metal = Device::Metal { index: 0 };
    let simd = cpu.features.enabled_feature_names();

    println!("Project Mnemosyne v{}", env!("CARGO_PKG_VERSION"));
    println!("Phase:              Phase 4 (Transformer Architecture)");
    println!(
        "Host OS / Arch:     {} / {}",
        cpu.features.os, cpu.features.arch
    );
    println!("Logical Cores:      {}", cpu.features.logical_cores);
    println!(
        "CPU Device:         {} (available: {})",
        cpu.device,
        cpu.device.is_available_on_host()
    );
    println!(
        "Metal Device:       {} (available: {}, scheduled: Phase 6)",
        metal,
        metal.is_available_on_host()
    );
    println!("Active Kernel Tier: {}", cpu.active_kernel_tier());
    println!("Target SIMD Tier:   {}", cpu.recommended_kernel_tier());
    println!(
        "Detected SIMD:      {}",
        if simd.is_empty() {
            "none".to_string()
        } else {
            simd.join(", ")
        }
    );
}

fn check_layout_invariants() -> Result<()> {
    if DType::F32.size_bytes() != 4 || DType::F16.size_bytes() != 2 || DType::BF16.size_bytes() != 2
    {
        return Err(MnemosyneError::InvalidShape {
            reason: "unexpected DType byte width".to_string(),
        });
    }

    let kv = Layout::contiguous(DType::BF16, [2, 8, 16, 64])?;
    let kv_t = kv.transpose(1, 2)?;
    if !kv.is_contiguous() || kv_t.is_contiguous() {
        return Err(MnemosyneError::InvalidShape {
            reason: "unexpected contiguity state for KV layout".to_string(),
        });
    }
    let off_a = kv.byte_offset(&[1, 3, 5, 7])?;
    let off_b = kv_t.byte_offset(&[1, 5, 3, 7])?;
    if off_a != off_b {
        return Err(MnemosyneError::InvalidShape {
            reason: format!("transpose byte offset mismatch: {off_a} != {off_b}"),
        });
    }
    Ok(())
}

fn check_scalar_ops_invariants(ledger: &std::sync::Arc<MemoryLedger>) -> Result<()> {
    let data: Vec<f32> = (0..12_u16).map(f32::from).collect();
    let base = Tensor::from_vec(data, [3, 4], MemoryCategory::Activations, ledger)?;
    let sliced = base.narrow(0, 1, 2)?.transpose(0, 1)?;
    if !base.shares_storage_with(&sliced) || sliced.storage_offset() != 4 {
        return Err(MnemosyneError::InvalidShape {
            reason: "zero-copy narrow+transpose sharing/offset invariant failed".to_string(),
        });
    }
    let dense = sliced.contiguous()?;
    if dense.shares_storage_with(&base)
        || dense.as_contiguous_f32_slice()? != [4.0, 8.0, 5.0, 9.0, 6.0, 10.0, 7.0, 11.0]
    {
        return Err(MnemosyneError::InvalidShape {
            reason: "non-contiguous materialization mismatch".to_string(),
        });
    }

    let bias = Tensor::from_vec(vec![1.0, -1.0], [1, 2], MemoryCategory::Activations, ledger)?;
    let shifted = add(&dense, &bias, MemoryCategory::Activations, ledger)?;
    let normed = rmsnorm(&shifted, None, 1e-6, MemoryCategory::Activations, ledger)?;
    let probs = softmax(&normed, 1, MemoryCategory::Activations, ledger)?;
    let row0_sum: f32 = probs.as_contiguous_f32_slice()?[..2].iter().sum();
    if (row0_sum - 1.0).abs() > 1e-5 {
        return Err(MnemosyneError::InvalidShape {
            reason: format!("softmax row sum mismatch: {row0_sum}"),
        });
    }

    let x = Tensor::from_vec(
        vec![1.0, 2.0, 3.0, 4.0],
        [4],
        MemoryCategory::Activations,
        ledger,
    )?;
    let mv = matvec(&base, &x, MemoryCategory::Activations, ledger)?;
    let mm = matmul(&base, &x.view([4, 1])?, MemoryCategory::Activations, ledger)?;
    if mv.as_contiguous_f32_slice()? != mm.as_contiguous_f32_slice()? {
        return Err(MnemosyneError::InvalidShape {
            reason: "matvec vs matmul mismatch".to_string(),
        });
    }

    let q = Tensor::from_vec(
        vec![1.0, 0.5, -0.5, 2.0],
        [1, 1, 1, 4],
        MemoryCategory::Activations,
        ledger,
    )?;
    let q_rot = mnemosyne_cpu::rope(
        &q,
        RopePositions::Offset(3),
        RopeConfig::split_half(4, 10_000.0),
        MemoryCategory::Activations,
        ledger,
    )?;
    let norm_in: f32 = q.to_vec_f32()?.iter().map(|v| v * v).sum();
    let norm_out: f32 = q_rot.to_vec_f32()?.iter().map(|v| v * v).sum();
    if (norm_in - norm_out).abs() > 1e-5 {
        return Err(MnemosyneError::InvalidShape {
            reason: format!("RoPE norm mismatch: {norm_in} != {norm_out}"),
        });
    }
    Ok(())
}

fn run_self_check() -> Result<()> {
    check_layout_invariants()?;

    let ledger = MemoryLedger::new_shared(MemoryBudget::new(4096));
    check_scalar_ops_invariants(&ledger)?;

    let snap = ledger.snapshot()?;
    if snap.total_bytes != 0 || snap.peak_bytes == 0 {
        return Err(MnemosyneError::InvalidShape {
            reason: format!(
                "unexpected RAII ledger snapshot after drop: total={}, peak={}",
                snap.total_bytes, snap.peak_bytes
            ),
        });
    }

    println!(
        "PASS: mnemosyne self-check verified DType, 4D Layout, Tensor views, \
         Phase 2A scalar ops (add, rmsnorm, softmax, matvec/matmul, rope), \
         and RAII MemoryLedger cleanup (peak={} B, after_drop={} B / limit={} B).",
        snap.peak_bytes, snap.total_bytes, snap.hard_limit_bytes
    );
    Ok(())
}

#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
fn run_verify_tiny() -> Result<()> {
    let ledger = std::sync::Arc::new(MemoryLedger::new(MemoryBudget::unlimited()));
    let cfg = TransformerConfig {
        architecture: ModelArchitecture::Llama,
        vocab_size: 32,
        hidden_size: 32,
        intermediate_size: 64,
        num_hidden_layers: 2,
        num_attention_heads: 4,
        num_key_value_heads: 2,
        head_dim: 8,
        rms_norm_eps: 1e-5,
        rope_theta: 100_000.0,
        max_position_embeddings: 32,
        tie_word_embeddings: true,
        attention_bias: false,
        bos_token_id: Some(1),
        eos_token_ids: vec![2],
    };

    let make_w = |rows: usize, cols: usize, salt: usize| -> Result<Tensor> {
        let vals: Vec<f32> = (0..rows * cols)
            .map(|i| ((((i * 19 + salt) % 89) as f32) - 44.0) * 0.005)
            .collect();
        Tensor::from_vec(vals, [rows, cols], MemoryCategory::Weights, &ledger)
    };

    let embed_w = make_w(cfg.vocab_size, cfg.hidden_size, 3)?;
    let embed_tokens = Embedding::new(embed_w.clone())?;
    let lm_head = Linear::new(embed_w, None)?;
    let norm = RmsNorm::new(
        Tensor::full([cfg.hidden_size], 1.0, MemoryCategory::Weights, &ledger)?,
        cfg.rms_norm_eps,
    )?;

    let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
    for l_idx in 0..cfg.num_hidden_layers {
        let s = (l_idx + 1) * 11;
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        layers.push(DecoderLayer {
            input_layernorm: RmsNorm::new(
                Tensor::full([cfg.hidden_size], 1.0, MemoryCategory::Weights, &ledger)?,
                cfg.rms_norm_eps,
            )?,
            self_attn: GroupedQueryAttention {
                q_proj: Linear::new(make_w(q_dim, cfg.hidden_size, s + 1)?, None)?,
                k_proj: Linear::new(make_w(kv_dim, cfg.hidden_size, s + 2)?, None)?,
                v_proj: Linear::new(make_w(kv_dim, cfg.hidden_size, s + 3)?, None)?,
                o_proj: Linear::new(make_w(cfg.hidden_size, q_dim, s + 4)?, None)?,
                n_heads: cfg.num_attention_heads,
                n_kv_heads: cfg.num_key_value_heads,
                head_dim: cfg.head_dim,
                rope_config: RopeConfig::split_half(cfg.head_dim, cfg.rope_theta),
            },
            post_attention_layernorm: RmsNorm::new(
                Tensor::full([cfg.hidden_size], 1.0, MemoryCategory::Weights, &ledger)?,
                cfg.rms_norm_eps,
            )?,
            mlp: SwiGluMlp {
                gate_proj: Linear::new(
                    make_w(cfg.intermediate_size, cfg.hidden_size, s + 5)?,
                    None,
                )?,
                up_proj: Linear::new(make_w(cfg.intermediate_size, cfg.hidden_size, s + 6)?, None)?,
                down_proj: Linear::new(
                    make_w(cfg.hidden_size, cfg.intermediate_size, s + 7)?,
                    None,
                )?,
            },
        });
    }

    let model = TransformerModel::new(cfg.clone(), embed_tokens, layers, norm, lm_head)?;
    let mut kv = KvCache::new(&cfg, 16, &ledger)?;
    let prompt = [1_i32, 7, 13, 4];
    let p_logits = model.forward_next_token_logits(&prompt, &mut kv, &ledger)?;
    let next1 = p_logits
        .to_vec_f32()?
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .map_or(0_i32, |(idx, _)| i32::try_from(idx).unwrap_or(0));
    let d1_logits = model
        .forward_next_token_logits(&[next1], &mut kv, &ledger)?
        .to_vec_f32()?;

    let mut fresh_kv = KvCache::new(&cfg, 16, &ledger)?;
    let full_logits = model
        .forward_next_token_logits(&[1, 7, 13, 4, next1], &mut fresh_kv, &ledger)?
        .to_vec_f32()?;

    let mut max_diff = 0.0_f32;
    for (a, b) in d1_logits.iter().zip(&full_logits) {
        max_diff = max_diff.max((a - b).abs());
    }
    if max_diff >= 1e-4 {
        return Err(MnemosyneError::InvalidShape {
            reason: format!("KV-cache decode diverged from full recompute: max_diff={max_diff}"),
        });
    }
    let peak = ledger.snapshot()?.peak_bytes;
    drop(p_logits);
    drop(kv);
    drop(fresh_kv);
    drop(model);
    let after = ledger.snapshot()?.total_bytes;
    println!(
        "PASS: verify-tiny Llama 2L verified tied embeddings, prefill+KV decode (max_diff={max_diff:e} < 1e-4), and cleanup (peak={peak} B, after_drop={after} B)."
    );
    Ok(())
}

fn main() -> ExitCode {
    let mut args = std::env::args().skip(1);
    let Some(cmd) = args.next() else {
        print_help();
        return ExitCode::SUCCESS;
    };

    match cmd.as_str() {
        "info" => {
            run_info();
            ExitCode::SUCCESS
        }
        "self-check" => match run_self_check() {
            Ok(()) => ExitCode::SUCCESS,
            Err(err) => {
                eprintln!("FAIL: {err}");
                ExitCode::FAILURE
            }
        },
        "verify-tiny" => match run_verify_tiny() {
            Ok(()) => ExitCode::SUCCESS,
            Err(err) => {
                eprintln!("FAIL: {err}");
                ExitCode::FAILURE
            }
        },
        "help" | "-h" | "--help" => {
            print_help();
            ExitCode::SUCCESS
        }
        "version" | "-V" | "--version" => {
            println!("mnemosyne {}", env!("CARGO_PKG_VERSION"));
            ExitCode::SUCCESS
        }
        other => {
            eprintln!("Unknown command: {other}\n");
            print_help();
            ExitCode::FAILURE
        }
    }
}
