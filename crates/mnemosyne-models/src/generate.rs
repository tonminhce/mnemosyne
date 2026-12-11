//! Autoregressive text generation loop, greedy/top-k/top-p sampling, & telemetry.

use std::sync::Arc;
use std::time::Instant;

use mnemosyne_core::{MemoryLedger, MnemosyneError, Result};
use mnemosyne_nn::{KvCache, TransformerModel};

use crate::tokenizer::TextTokenizer;

/// Autoregressive sampling and stopping configuration.
#[derive(Debug, Clone)]
pub struct GenerationConfig {
    /// Maximum number of new tokens to sample after prompt prefill.
    pub max_new_tokens: usize,
    /// Sampling temperature (`<= 0.0` triggers deterministic greedy `argmax`).
    pub temperature: f32,
    /// Optional top-k truncation (`0` disables top-k filtering).
    pub top_k: usize,
    /// Optional nucleus probability threshold `(0.0..=1.0]`.
    pub top_p: f32,
    /// Deterministic PRNG seed for stochastic sampling.
    pub seed: u64,
    /// Stop token IDs (in addition to `model.config.eos_token_ids` if caller wishes).
    pub stop_tokens: Vec<i32>,
}

impl Default for GenerationConfig {
    fn default() -> Self {
        Self {
            max_new_tokens: 32,
            temperature: 0.0,
            top_k: 40,
            top_p: 0.95,
            seed: 42,
            stop_tokens: Vec::new(),
        }
    }
}

/// Measured latency, throughput, and memory metrics from one generation run.
#[derive(Debug, Clone)]
pub struct GenerationMetrics {
    /// Number of prompt tokens processed during prefill.
    pub prompt_tokens: usize,
    /// Number of newly generated tokens emitted.
    pub generated_tokens: usize,
    /// Time to first generated token (`prefill` + first sample) in milliseconds.
    pub ttft_ms: f64,
    /// Prompt tokens processed per second during prefill.
    pub prefill_tok_per_sec: f64,
    /// Total decode wall time (excluding first token emitted after prefill) in ms.
    pub decode_ms: f64,
    /// Average Time Per Output Token across decode steps (`steps = generated_tokens - 1` or `1`).
    pub tpot_ms: f64,
    /// Decode tokens per second.
    pub decode_tok_per_sec: f64,
    /// Peak `MemoryLedger` managed bytes observed during the generation run.
    pub peak_tracked_bytes: usize,
    /// Weight bytes managed in `MemoryLedger`.
    pub weights_bytes: usize,
    /// KV cache bytes reserved in `MemoryLedger`.
    pub kv_cache_bytes: usize,
}

#[derive(Debug, Clone)]
struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    #[allow(clippy::cast_precision_loss)]
    fn next_f32_unit(&mut self) -> f32 {
        let bits = (self.next_u64() >> 40) as u32;
        (bits as f32) / ((1_u32 << 24) as f32)
    }
}

/// Samples or greedily selects the next token ID from unnormalized `logits`.
#[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
pub fn select_next_token(
    logits: &[f32],
    cfg: &GenerationConfig,
    seed_state: &mut u64,
) -> Result<i32> {
    if logits.is_empty() {
        return Err(MnemosyneError::InvalidShape {
            reason: "cannot sample from empty logits".to_string(),
        });
    }
    for (idx, &v) in logits.iter().enumerate() {
        if v.is_nan() {
            return Err(MnemosyneError::InvalidParameter {
                name: "logits",
                reason: format!("encountered NaN logit at index {idx}"),
            });
        }
    }

    if cfg.temperature <= 0.0 {
        let best = logits
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.total_cmp(b))
            .map_or(0, |(idx, _)| idx);
        return i32::try_from(best).map_err(|_| MnemosyneError::SizeOverflow {
            context: "greedy token id fits in i32",
        });
    }

    let inv_temp = 1.0_f32 / cfg.temperature;
    let mut candidates: Vec<(usize, f32)> = logits
        .iter()
        .enumerate()
        .map(|(i, &v)| (i, v * inv_temp))
        .collect();
    candidates.sort_by(|a, b| b.1.total_cmp(&a.1));

    if cfg.top_k > 0 && cfg.top_k < candidates.len() {
        candidates.truncate(cfg.top_k);
    }

    let max_l = candidates[0].1;
    let mut sum = 0.0_f64;
    let mut probs: Vec<(usize, f64)> = Vec::with_capacity(candidates.len());
    for (idx, l) in candidates {
        let e = f64::from(l - max_l).exp();
        sum += e;
        probs.push((idx, e));
    }
    for (_, p) in &mut probs {
        *p /= sum;
    }

    if cfg.top_p > 0.0 && cfg.top_p < 1.0 {
        let mut cum = 0.0_f64;
        let mut keep = 0_usize;
        for (_, p) in &probs {
            cum += *p;
            keep += 1;
            if cum >= f64::from(cfg.top_p) {
                break;
            }
        }
        probs.truncate(keep.max(1));
        let re_sum: f64 = probs.iter().map(|(_, p)| *p).sum();
        for (_, p) in &mut probs {
            *p /= re_sum;
        }
    }

    let mut rng = SplitMix64(*seed_state);
    let u = f64::from(rng.next_f32_unit());
    *seed_state = rng.0;
    let mut cum = 0.0_f64;
    let mut chosen = probs[0].0;
    for (idx, p) in probs {
        cum += p;
        chosen = idx;
        if u <= cum {
            break;
        }
    }
    i32::try_from(chosen).map_err(|_| MnemosyneError::SizeOverflow {
        context: "sampled token id fits in i32",
    })
}

/// Runs autoregressive prefill + decode loop, invoking `on_text(&str)` with each
/// newly decoded UTF-8 piece and returning `(generated_token_ids, metrics)`.
#[allow(
    clippy::cast_precision_loss,
    clippy::too_many_arguments,
    clippy::too_many_lines
)]
pub fn generate_tokens<F>(
    model: &TransformerModel,
    tokenizer: &TextTokenizer,
    kv_cache: &mut KvCache,
    prompt_tokens: &[i32],
    gen_cfg: &GenerationConfig,
    ledger: &Arc<MemoryLedger>,
    mut on_text: F,
) -> Result<(Vec<i32>, GenerationMetrics)>
where
    F: FnMut(&str),
{
    if prompt_tokens.is_empty() {
        return Err(MnemosyneError::InvalidShape {
            reason: "generate_tokens requires at least 1 prompt token".to_string(),
        });
    }
    let max_needed = prompt_tokens.len().saturating_add(gen_cfg.max_new_tokens);
    if max_needed > kv_cache.max_seq_len() {
        return Err(MnemosyneError::InvalidParameter {
            name: "max_seq_len",
            reason: format!(
                "prompt ({}) + max_new_tokens ({}) exceeds KvCache capacity ({})",
                prompt_tokens.len(),
                gen_cfg.max_new_tokens,
                kv_cache.max_seq_len()
            ),
        });
    }

    let mut stop_set = model.config.eos_token_ids.clone();
    for &s in &gen_cfg.stop_tokens {
        if !stop_set.contains(&s) {
            stop_set.push(s);
        }
    }

    let mut rng_state = gen_cfg.seed;
    let prefill_start = Instant::now();
    let first_logits = model
        .forward_next_token_logits(prompt_tokens, kv_cache, ledger)?
        .to_vec_f32()?;
    let first_tok = select_next_token(&first_logits, gen_cfg, &mut rng_state)?;
    let ttft_secs = prefill_start.elapsed().as_secs_f64();

    if gen_cfg.max_new_tokens == 0 || stop_set.contains(&first_tok) {
        let snap = ledger.snapshot()?;
        return Ok((
            Vec::new(),
            GenerationMetrics {
                prompt_tokens: prompt_tokens.len(),
                generated_tokens: 0,
                ttft_ms: ttft_secs * 1000.0,
                prefill_tok_per_sec: (prompt_tokens.len() as f64) / ttft_secs.max(1e-9),
                decode_ms: 0.0,
                tpot_ms: 0.0,
                decode_tok_per_sec: 0.0,
                peak_tracked_bytes: snap.peak_bytes,
                weights_bytes: snap.weights_bytes,
                kv_cache_bytes: snap.kv_cache_bytes,
            },
        ));
    }

    let mut generated = vec![first_tok];
    let mut emitted_text = tokenizer.decode(&generated, true)?;
    if !emitted_text.is_empty() {
        on_text(&emitted_text);
    }

    let decode_start = Instant::now();
    let mut current_tok = first_tok;
    for _ in 1..gen_cfg.max_new_tokens {
        let logits = model
            .forward_next_token_logits(&[current_tok], kv_cache, ledger)?
            .to_vec_f32()?;
        let next_tok = select_next_token(&logits, gen_cfg, &mut rng_state)?;
        if stop_set.contains(&next_tok) {
            break;
        }
        generated.push(next_tok);
        current_tok = next_tok;

        let full_decoded = tokenizer.decode(&generated, true)?;
        if full_decoded.len() > emitted_text.len()
            && full_decoded.is_char_boundary(emitted_text.len())
        {
            let piece = &full_decoded[emitted_text.len()..];
            on_text(piece);
            emitted_text = full_decoded;
        } else if !full_decoded.starts_with(&emitted_text) {
            emitted_text = full_decoded;
        }
    }
    let decode_secs = decode_start.elapsed().as_secs_f64();
    let decode_steps = generated.len().saturating_sub(1);
    let tpot_ms = if decode_steps > 0 {
        (decode_secs * 1000.0) / (decode_steps as f64)
    } else {
        0.0
    };
    let decode_tok_per_sec = if decode_steps > 0 && decode_secs > 0.0 {
        (decode_steps as f64) / decode_secs
    } else {
        0.0
    };
    let generated_tokens = generated.len();
    let snap = ledger.snapshot()?;

    Ok((
        generated,
        GenerationMetrics {
            prompt_tokens: prompt_tokens.len(),
            generated_tokens,
            ttft_ms: ttft_secs * 1000.0,
            prefill_tok_per_sec: (prompt_tokens.len() as f64) / ttft_secs.max(1e-9),
            decode_ms: decode_secs * 1000.0,
            tpot_ms,
            decode_tok_per_sec,
            peak_tracked_bytes: snap.peak_bytes,
            weights_bytes: snap.weights_bytes,
            kv_cache_bytes: snap.kv_cache_bytes,
        },
    ))
}
