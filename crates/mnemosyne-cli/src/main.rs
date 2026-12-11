//! Command-line entrypoint for Project Mnemosyne (Phase 5 real-model inference & diagnostics).

use std::io::Write;
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;

use mnemosyne_core::{
    DType, Device, Layout, MemoryBudget, MemoryCategory, MemoryLedger, MnemosyneError, Result,
    Tensor,
};
use mnemosyne_cpu::{
    CpuBackendInfo, ExecutionConfig, KernelTier, RopeConfig, RopePositions, active_kernel_tier,
    add, dispatch::detect_best_tier, matmul, matvec, rmsnorm, set_execution_config, softmax,
};
use mnemosyne_models::{
    generate::{GenerationConfig, generate_tokens},
    hf_loader::{load_hf_llama_or_qwen2, parse_hf_config},
    safetensors::SafetensorsArchive,
    tokenizer::TextTokenizer,
};
use mnemosyne_nn::{
    DecoderLayer, Embedding, GroupedQueryAttention, KvCache, Linear, ModelArchitecture, RmsNorm,
    SwiGluMlp, TransformerConfig, TransformerModel,
};
use serde::Deserialize;

fn print_help() {
    println!(
        "Project Mnemosyne v{}\n\
         Memory-aware, research-grade LLM inference runtime\n\n\
         USAGE:\n\
         \tmnemosyne <COMMAND> [OPTIONS]\n\n\
         COMMANDS:\n\
         \tinspect-model  Inspect config.json, safetensors dtypes/shapes, and memory estimates\n\
         \trun            Load a Hugging Face safetensors model and generate text\n\
         \tinfo           Inspect host CPU, SIMD capabilities, and backend status\n\
         \tself-check     Run core layout, storage, view, scalar kernel, and ledger invariants\n\
         \tverify-tiny    Verify synthetic Llama Transformer prefill + KV-cache decode invariants\n\
         \thelp           Show this help message\n\
         \tversion        Show version information",
        env!("CARGO_PKG_VERSION")
    );
}

fn run_info() {
    let cpu = CpuBackendInfo::probe();
    let metal = Device::Metal { index: 0 };
    let simd = cpu.features.enabled_feature_names();

    println!("Project Mnemosyne v{}", env!("CARGO_PKG_VERSION"));
    println!("Phase:              Phase 5 (End-to-End Pretrained Inference)");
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

fn next_arg_value(args: &mut impl Iterator<Item = String>, flag: &str) -> Result<String> {
    args.next().ok_or_else(|| MnemosyneError::InvalidParameter {
        name: "cli_arg",
        reason: format!("missing value for {flag}"),
    })
}

fn parse_inspect_args(mut args: impl Iterator<Item = String>) -> Result<PathBuf> {
    let mut model_dir: Option<PathBuf> = None;
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--model-dir" => {
                model_dir = Some(PathBuf::from(next_arg_value(&mut args, "--model-dir")?));
            }
            "-h" | "--help" => {
                println!("USAGE:\n\tmnemosyne inspect-model --model-dir <DIR>");
                std::process::exit(0);
            }
            other => {
                return Err(MnemosyneError::InvalidParameter {
                    name: "cli_arg",
                    reason: format!("unknown flag for inspect-model: {other}"),
                });
            }
        }
    }
    model_dir.ok_or_else(|| MnemosyneError::InvalidParameter {
        name: "model_dir",
        reason: "--model-dir <DIR> is required".to_string(),
    })
}

#[allow(clippy::cast_precision_loss)]
fn run_inspect_model(args: impl Iterator<Item = String>) -> Result<()> {
    let model_dir = parse_inspect_args(args)?;
    let cfg = parse_hf_config(&model_dir)?;
    let archive = SafetensorsArchive::open_dir(&model_dir)?;
    let est_params: usize = archive
        .entries()
        .map(|(_, e)| e.shape.iter().product::<usize>())
        .sum();
    let raw_bytes: usize = archive
        .entries()
        .map(|(_, e)| {
            usize::try_from(e.byte_end.saturating_sub(e.byte_start)).unwrap_or(usize::MAX)
        })
        .sum();
    let f32_weights_bytes = est_params.saturating_mul(4);
    let kv_512 = cfg.kv_cache_bytes(512)?;
    let kv_2048 = cfg.kv_cache_bytes(2048)?;

    println!("Model Directory:      {}", model_dir.display());
    println!("Architecture:         {:?}", cfg.architecture);
    println!("Vocab Size:           {}", cfg.vocab_size);
    println!("Hidden Size:          {}", cfg.hidden_size);
    println!("Intermediate Size:    {}", cfg.intermediate_size);
    println!("Layers:               {}", cfg.num_hidden_layers);
    println!(
        "Attention Heads:      {} Q / {} KV (head_dim={}, GQA {}x)",
        cfg.num_attention_heads,
        cfg.num_key_value_heads,
        cfg.head_dim,
        cfg.num_attention_heads / cfg.num_key_value_heads
    );
    println!("RMSNorm Eps:          {:e}", cfg.rms_norm_eps);
    println!("RoPE Theta:           {}", cfg.rope_theta);
    println!("Max Position Emb:     {}", cfg.max_position_embeddings);
    println!("Tied Embeddings:      {}", cfg.tie_word_embeddings);
    println!("Attention Bias:       {}", cfg.attention_bias);
    println!("Safetensors Shards:   {}", archive.shard_count());
    println!("Safetensors Tensors:  {}", archive.len());
    println!(
        "Stored Param Count:   {} ({:.2} M)",
        est_params,
        (est_params as f64) / 1e6
    );
    println!(
        "On-Disk Weight Bytes: {} B ({:.2} MiB)",
        raw_bytes,
        (raw_bytes as f64) / (1024.0 * 1024.0)
    );
    println!(
        "In-Memory F32 Weights: {} B ({:.2} MiB)",
        f32_weights_bytes,
        (f32_weights_bytes as f64) / (1024.0 * 1024.0)
    );
    println!(
        "KV Cache (512 ctx):   {} B ({:.2} MiB)",
        kv_512,
        (kv_512 as f64) / (1024.0 * 1024.0)
    );
    println!(
        "KV Cache (2048 ctx):  {} B ({:.2} MiB)",
        kv_2048,
        (kv_2048 as f64) / (1024.0 * 1024.0)
    );
    Ok(())
}

struct RunCliOptions {
    model_dir: PathBuf,
    prompt: String,
    max_tokens: usize,
    temperature: f32,
    top_k: usize,
    top_p: f32,
    seed: u64,
    max_context: usize,
    budget_mb: Option<usize>,
    threads: Option<usize>,
    tier: Option<KernelTier>,
    add_special_tokens: bool,
    verify_json: Option<PathBuf>,
    json_output: bool,
}

fn parse_tier(raw: &str) -> Result<Option<KernelTier>> {
    match raw {
        "auto" => Ok(None),
        "scalar" => Ok(Some(KernelTier::ScalarReference)),
        "blocked" => Ok(Some(KernelTier::BlockedSafe)),
        "simd" => Ok(Some(detect_best_tier())),
        other => Err(MnemosyneError::InvalidParameter {
            name: "tier",
            reason: format!("expected auto|scalar|blocked|simd, got {other}"),
        }),
    }
}

#[allow(clippy::too_many_lines)]
fn parse_run_args(mut args: impl Iterator<Item = String>) -> Result<RunCliOptions> {
    let mut model_dir: Option<PathBuf> = None;
    let mut prompt = String::from("The capital of France is");
    let mut max_tokens = 32_usize;
    let mut temperature = 0.0_f32;
    let mut top_k = 40_usize;
    let mut top_p = 0.95_f32;
    let mut seed = 42_u64;
    let mut max_context = 512_usize;
    let mut budget_mb: Option<usize> = None;
    let mut threads: Option<usize> = None;
    let mut tier: Option<KernelTier> = None;
    let mut add_special_tokens = true;
    let mut verify_json: Option<PathBuf> = None;
    let mut json_output = false;

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--model-dir" => {
                model_dir = Some(PathBuf::from(next_arg_value(&mut args, "--model-dir")?));
            }
            "--prompt" => prompt = next_arg_value(&mut args, "--prompt")?,
            "--max-tokens" => {
                let raw = next_arg_value(&mut args, "--max-tokens")?;
                max_tokens = raw.parse().map_err(|e| MnemosyneError::InvalidParameter {
                    name: "max_tokens",
                    reason: format!("invalid usize '{raw}': {e}"),
                })?;
            }
            "--temperature" => {
                let raw = next_arg_value(&mut args, "--temperature")?;
                temperature = raw.parse().map_err(|e| MnemosyneError::InvalidParameter {
                    name: "temperature",
                    reason: format!("invalid f32 '{raw}': {e}"),
                })?;
            }
            "--top-k" => {
                let raw = next_arg_value(&mut args, "--top-k")?;
                top_k = raw.parse().map_err(|e| MnemosyneError::InvalidParameter {
                    name: "top_k",
                    reason: format!("invalid usize '{raw}': {e}"),
                })?;
            }
            "--top-p" => {
                let raw = next_arg_value(&mut args, "--top-p")?;
                top_p = raw.parse().map_err(|e| MnemosyneError::InvalidParameter {
                    name: "top_p",
                    reason: format!("invalid f32 '{raw}': {e}"),
                })?;
            }
            "--seed" => {
                let raw = next_arg_value(&mut args, "--seed")?;
                seed = raw.parse().map_err(|e| MnemosyneError::InvalidParameter {
                    name: "seed",
                    reason: format!("invalid u64 '{raw}': {e}"),
                })?;
            }
            "--max-context" => {
                let raw = next_arg_value(&mut args, "--max-context")?;
                max_context = raw.parse().map_err(|e| MnemosyneError::InvalidParameter {
                    name: "max_context",
                    reason: format!("invalid usize '{raw}': {e}"),
                })?;
            }
            "--budget-mb" => {
                let raw = next_arg_value(&mut args, "--budget-mb")?;
                budget_mb = Some(raw.parse().map_err(|e| MnemosyneError::InvalidParameter {
                    name: "budget_mb",
                    reason: format!("invalid usize '{raw}': {e}"),
                })?);
            }
            "--threads" => {
                let raw = next_arg_value(&mut args, "--threads")?;
                threads = Some(raw.parse().map_err(|e| MnemosyneError::InvalidParameter {
                    name: "threads",
                    reason: format!("invalid usize '{raw}': {e}"),
                })?);
            }
            "--tier" => {
                let raw = next_arg_value(&mut args, "--tier")?;
                tier = parse_tier(&raw)?;
            }
            "--no-special-tokens" => add_special_tokens = false,
            "--verify-json" => {
                verify_json = Some(PathBuf::from(next_arg_value(&mut args, "--verify-json")?));
            }
            "--json" => json_output = true,
            "-h" | "--help" => {
                println!(
                    "USAGE:\n\tmnemosyne run --model-dir <DIR> [--prompt <TEXT>] [--max-tokens N] \
                     [--temperature F] [--top-k K] [--top-p P] [--seed S] [--max-context N] \
                     [--budget-mb MB] [--threads N] [--tier auto|scalar|blocked|simd] \
                     [--no-special-tokens] [--verify-json PATH] [--json]"
                );
                std::process::exit(0);
            }
            other => {
                return Err(MnemosyneError::InvalidParameter {
                    name: "cli_arg",
                    reason: format!("unknown flag for run: {other}"),
                });
            }
        }
    }

    let model_dir = model_dir.ok_or_else(|| MnemosyneError::InvalidParameter {
        name: "model_dir",
        reason: "--model-dir <DIR> is required".to_string(),
    })?;
    Ok(RunCliOptions {
        model_dir,
        prompt,
        max_tokens,
        temperature,
        top_k,
        top_p,
        seed,
        max_context,
        budget_mb,
        threads,
        tier,
        add_special_tokens,
        verify_json,
        json_output,
    })
}

#[derive(Debug, Deserialize)]
struct HfReferenceLayerSample {
    layer_idx: usize,
    output: Vec<f32>,
}

#[derive(Debug, Deserialize)]
struct HfReferenceFixture {
    model_name: String,
    prompt: String,
    add_special_tokens: bool,
    prompt_ids: Vec<i32>,
    embed_out: Vec<f32>,
    layer_samples: Vec<HfReferenceLayerSample>,
    final_norm_out: Vec<f32>,
    prefill_last_logits: Vec<f32>,
    greedy_generated_ids: Vec<i32>,
    greedy_generated_text: String,
}

fn compare_slice(
    label: &str,
    got: &[f32],
    want: &[f32],
    rel_l2_tol: f64,
    cos_tol: f64,
) -> Result<f32> {
    if got.len() != want.len() {
        return Err(MnemosyneError::InvalidShape {
            reason: format!(
                "{label} length mismatch: got {} vs expected {}",
                got.len(),
                want.len()
            ),
        });
    }
    let mut max_abs = 0.0_f32;
    let mut max_mag = 0.0_f32;
    let mut dot = 0.0_f64;
    let mut na = 0.0_f64;
    let mut nb = 0.0_f64;
    let mut diff_sq = 0.0_f64;
    for (&a, &b) in got.iter().zip(want) {
        let d = (a - b).abs();
        max_abs = max_abs.max(d);
        max_mag = max_mag.max(b.abs());
        dot += f64::from(a) * f64::from(b);
        na += f64::from(a) * f64::from(a);
        nb += f64::from(b) * f64::from(b);
        diff_sq += f64::from(d) * f64::from(d);
    }
    let denom = na.sqrt() * nb.sqrt();
    let cos = if denom > 0.0 { dot / denom } else { 1.0 };
    let rel_l2 = if nb > 0.0 {
        diff_sq.sqrt() / nb.sqrt()
    } else {
        diff_sq.sqrt()
    };
    println!(
        "  [HF check] {label:<24} len={:<6} max|x|={max_mag:<8.2} max_abs={max_abs:.4e} rel_l2={rel_l2:.4e} cos={cos:.8}",
        got.len()
    );
    if rel_l2 > rel_l2_tol || cos < cos_tol {
        return Err(MnemosyneError::InvalidParameter {
            name: "hf_verification",
            reason: format!(
                "{label} diverged: rel_l2={rel_l2:e} (tol={rel_l2_tol:e}), cos={cos:.8} (min={cos_tol:.6})"
            ),
        });
    }
    Ok(max_abs)
}

#[allow(clippy::too_many_lines)]
fn run_verify_against_hf(
    model: &TransformerModel,
    tokenizer: &TextTokenizer,
    ref_path: &std::path::Path,
    ledger: &Arc<MemoryLedger>,
) -> Result<()> {
    let raw = std::fs::read_to_string(ref_path).map_err(|e| MnemosyneError::InvalidParameter {
        name: "verify_json",
        reason: format!("failed to read {}: {e}", ref_path.display()),
    })?;
    let fixture: HfReferenceFixture =
        serde_json::from_str(&raw).map_err(|e| MnemosyneError::InvalidParameter {
            name: "verify_json",
            reason: format!("invalid HF reference JSON: {e}"),
        })?;

    println!("Verifying against HF reference: {}", fixture.model_name);
    let tok_ids = tokenizer.encode(&fixture.prompt, fixture.add_special_tokens)?;
    if tok_ids != fixture.prompt_ids {
        return Err(MnemosyneError::InvalidParameter {
            name: "tokenizer_parity",
            reason: format!(
                "prompt token IDs mismatch: Rust={tok_ids:?} vs HF={:?}",
                fixture.prompt_ids
            ),
        });
    }
    println!("  [HF check] tokenizer_ids            PASS ({tok_ids:?})");

    let max_seq = fixture.prompt_ids.len() + fixture.greedy_generated_ids.len() + 8;
    let mut kv = KvCache::new(&model.config, max_seq, ledger)?;
    let (logits, maybe_trace) = model.forward_tokens(&tok_ids, &mut kv, true, true, ledger)?;
    let trace = maybe_trace.ok_or_else(|| MnemosyneError::InvalidParameter {
        name: "forward_trace",
        reason: "expected trace when record_trace=true".to_string(),
    })?;

    let embed_vec = trace.embed_out.to_vec_f32()?;
    let _ = compare_slice("embed_out", &embed_vec, &fixture.embed_out, 1e-5, 0.999_999)?;
    for sample in &fixture.layer_samples {
        let got = trace
            .layer_outputs
            .get(sample.layer_idx)
            .ok_or_else(|| MnemosyneError::InvalidShape {
                reason: format!("layer_idx {} out of range", sample.layer_idx),
            })?
            .to_vec_f32()?;
        let _ = compare_slice(
            &format!("layer_{}_out", sample.layer_idx),
            &got,
            &sample.output,
            1e-4,
            0.999_99,
        )?;
    }
    let norm_vec = trace.final_norm_out.to_vec_f32()?;
    let _ = compare_slice(
        "final_norm_out",
        &norm_vec,
        &fixture.final_norm_out,
        1e-4,
        0.999_99,
    )?;

    let logits_vec = logits.to_vec_f32()?;
    let _ = compare_slice(
        "prefill_last_logits",
        &logits_vec,
        &fixture.prefill_last_logits,
        1e-4,
        0.999_99,
    )?;

    drop(trace);
    drop(logits);
    kv.reset();
    let gen_cfg = GenerationConfig {
        max_new_tokens: fixture.greedy_generated_ids.len(),
        temperature: 0.0,
        top_k: 0,
        top_p: 1.0,
        seed: 0,
        stop_tokens: Vec::new(),
    };
    let (rust_gen_ids, metrics) = generate_tokens(
        model,
        tokenizer,
        &mut kv,
        &tok_ids,
        &gen_cfg,
        ledger,
        |_| {},
    )?;
    if rust_gen_ids != fixture.greedy_generated_ids {
        let rust_text = tokenizer.decode(&rust_gen_ids, true)?;
        return Err(MnemosyneError::InvalidParameter {
            name: "greedy_parity",
            reason: format!(
                "greedy token sequence diverged!\n  Rust IDs: {rust_gen_ids:?}\n  HF   IDs: {:?}\n  Rust txt: {rust_text:?}\n  HF   txt: {:?}",
                fixture.greedy_generated_ids, fixture.greedy_generated_text
            ),
        });
    }
    let rust_text = tokenizer.decode(&rust_gen_ids, true)?;
    println!(
        "  [HF check] greedy_tokens ({} steps)  100% EXACT MATCH",
        rust_gen_ids.len()
    );
    println!("  [HF check] generated_text:          {rust_text:?}");
    println!(
        "  [Perf]     TTFT={:.2} ms | Prefill={:.2} tok/s | Decode={:.2} tok/s ({:.2} ms/tok)",
        metrics.ttft_ms, metrics.prefill_tok_per_sec, metrics.decode_tok_per_sec, metrics.tpot_ms
    );
    Ok(())
}

#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
fn run_inference_cmd(args: impl Iterator<Item = String>) -> Result<()> {
    let opts = parse_run_args(args)?;
    set_execution_config(ExecutionConfig {
        tier: opts.tier,
        num_threads: opts.threads,
    });

    let budget = match opts.budget_mb {
        Some(mb) => MemoryBudget::new(mb.saturating_mul(1024 * 1024)),
        None => MemoryBudget::unlimited(),
    };
    let ledger = Arc::new(MemoryLedger::new(budget));

    let loaded = load_hf_llama_or_qwen2(&opts.model_dir, &ledger)?;
    let tokenizer = TextTokenizer::from_model_dir(&opts.model_dir)?;

    if let Some(ref_path) = &opts.verify_json {
        return run_verify_against_hf(&loaded.model, &tokenizer, ref_path, &ledger);
    }

    let prompt_ids = tokenizer.encode(&opts.prompt, opts.add_special_tokens)?;
    let mut kv_cache = KvCache::new(&loaded.model.config, opts.max_context, &ledger)?;

    let gen_cfg = GenerationConfig {
        max_new_tokens: opts.max_tokens,
        temperature: opts.temperature,
        top_k: opts.top_k,
        top_p: opts.top_p,
        seed: opts.seed,
        stop_tokens: Vec::new(),
    };

    if !opts.json_output {
        println!(
            "Loaded {} ({} layers, hidden={}, vocab={}, tier={}, threads={:?}) in {:.2} ms ({:.2} MiB weights)",
            opts.model_dir.display(),
            loaded.model.config.num_hidden_layers,
            loaded.model.config.hidden_size,
            loaded.model.config.vocab_size,
            active_kernel_tier(),
            opts.threads,
            loaded.stats.elapsed.as_secs_f64() * 1000.0,
            (loaded.stats.weights_bytes as f64) / (1024.0 * 1024.0),
        );
        print!("{}", opts.prompt);
        let _ = std::io::stdout().flush();
    }

    let (generated_ids, metrics) = generate_tokens(
        &loaded.model,
        &tokenizer,
        &mut kv_cache,
        &prompt_ids,
        &gen_cfg,
        &ledger,
        |piece| {
            if !opts.json_output {
                print!("{piece}");
                let _ = std::io::stdout().flush();
            }
        },
    )?;

    if opts.json_output {
        let generated_text = tokenizer.decode(&generated_ids, true)?;
        println!(
            "{}",
            serde_json::json!({
                "model_dir": opts.model_dir.display().to_string(),
                "tier": active_kernel_tier().to_string(),
                "threads": opts.threads,
                "load_ms": loaded.stats.elapsed.as_secs_f64() * 1000.0,
                "prompt_tokens": metrics.prompt_tokens,
                "generated_tokens": metrics.generated_tokens,
                "ttft_ms": metrics.ttft_ms,
                "prefill_tok_per_sec": metrics.prefill_tok_per_sec,
                "decode_ms": metrics.decode_ms,
                "tpot_ms": metrics.tpot_ms,
                "decode_tok_per_sec": metrics.decode_tok_per_sec,
                "weights_bytes": metrics.weights_bytes,
                "kv_cache_bytes": metrics.kv_cache_bytes,
                "peak_tracked_bytes": metrics.peak_tracked_bytes,
                "generated_text": generated_text,
            })
        );
    } else {
        println!();
        println!(
            "\n--- telemetry ---\n\
             prompt_tokens={} | generated_tokens={} | TTFT={:.2} ms | prefill={:.2} tok/s\n\
             decode={:.2} ms | TPOT={:.2} ms/tok | decode_speed={:.2} tok/s\n\
             ledger weights={:.2} MiB | kv_cache={:.2} MiB | peak_tracked={:.2} MiB",
            metrics.prompt_tokens,
            metrics.generated_tokens,
            metrics.ttft_ms,
            metrics.prefill_tok_per_sec,
            metrics.decode_ms,
            metrics.tpot_ms,
            metrics.decode_tok_per_sec,
            (metrics.weights_bytes as f64) / (1024.0 * 1024.0),
            (metrics.kv_cache_bytes as f64) / (1024.0 * 1024.0),
            (metrics.peak_tracked_bytes as f64) / (1024.0 * 1024.0),
        );
    }
    Ok(())
}

fn main() -> ExitCode {
    let mut args = std::env::args().skip(1);
    let Some(cmd) = args.next() else {
        print_help();
        return ExitCode::SUCCESS;
    };

    match cmd.as_str() {
        "inspect-model" => match run_inspect_model(args) {
            Ok(()) => ExitCode::SUCCESS,
            Err(err) => {
                eprintln!("FAIL: {err}");
                ExitCode::FAILURE
            }
        },
        "run" => match run_inference_cmd(args) {
            Ok(()) => ExitCode::SUCCESS,
            Err(err) => {
                eprintln!("FAIL: {err}");
                ExitCode::FAILURE
            }
        },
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
