# Learning Guide 05 — Model Loading, BPE Tokenization, and Autoregressive Generation

In Phase 5 (`crates/mnemosyne-models` and `crates/mnemosyne-cli`), Project Mnemosyne connects everything built in Phases 0–4—tensor layouts, `MemoryLedger`, AVX2/FMA SIMD kernels, KV cache, and the Transformer decoder—to **real pretrained open weights on disk**.

---

## 1. Mathematical Foundations

### A. Byte-Pair Encoding (BPE) Tokenization
Language models operate on discrete integer token IDs $t_0, t_1, \dots, t_{S-1} \in \{0, \dots, V-1\}$ rather than raw characters:
1. **Pre-tokenization:** Input UTF-8 text is normalized and split into pre-tokens (in GPT-2/SmolLM2 byte-level BPE, UTF-8 bytes map bijectively onto printable byte symbols so out-of-vocabulary `<unk>` never occurs).
2. **Iterative Greedy Pair Merging:** Starting from a sequence of byte symbols, BPE looks up all adjacent pairs $(u, v)$ present in its learned merge table, merges the pair with the lowest merge rank first into $uv$, and repeats until no mergeable pair remains.
3. **Decoding & Streaming UTF-8:** Individual BPE tokens may end mid-UTF-8 multibyte codepoint (e.g., an emoji or accented letter split across 2 tokens). Streaming correctly requires decoding prefix/full token buffers or handling incomplete UTF-8 sequences cleanly as tokens arrive.

### B. Autoregressive Language Modeling & Sampling
Given prompt tokens $x_{0..S-1}$, a decoder-only Transformer models the joint probability via the autoregressive chain rule:

$$P(x_0, \dots, x_{T-1}) = \prod_{t=0}^{T-1} P(x_t \mid x_{<t})$$

At step $t$, the final linear projection (`lm_head`) yields unnormalized logits $z \in \mathbb{R}^V$:
- **Greedy decoding ($T_{\text{temp}} \le 0$):** Deterministically selects $\arg\max_i z_i$. Zero randomness; ideal for numerical parity tests against PyTorch/Hugging Face.
- **Temperature-scaled sampling ($T_{\text{temp}} > 0$):** Scales logits $z'_i = z_i / T_{\text{temp}}$, filters to the top-$K$ highest logits, computes numerically stable probabilities $p_i = \frac{\exp(z'_i - m)}{\sum_j \exp(z'_j - m)}$ where $m = \max_j z'_j$, truncates to the smallest prefix summing to at least $p_{\text{nuc}}$ (**Top-$p$ / Nucleus sampling**, Holtzman et al., ICLR 2020), renormalizes, and samples via inverse CDF lookup using a deterministic PRNG (`SplitMix64`).

### C. IEEE-754 `BF16` and `F16` Upcasting to `F32`
Pretrained Hugging Face checkpoints almost always store weights in 16-bit floating point (`BF16` or `F16`):
- **`BF16` (bfloat16):** 1 sign bit, **8 exponent bits** (identical dynamic range to `F32`!), 7 mantissa bits. Upcasting to `F32` is an exact lossless left bit-shift by 16 bits (`(bits as u32) << 16`)! Every representable `BF16` value maps bit-for-bit to an exact `F32` number.
- **`F16` (IEEE binary16):** 1 sign bit, 5 exponent bits, 10 mantissa bits; narrower range ($65504$ max) requires denormal/exponent-bias adjustment (`half::f16::to_f32()`).

### D. Measuring Deep-Model Numerical Parity: Relative $L_2$ Error & Massive Activations
In a 30-layer Transformer like `SmolLM2-135M-Instruct`, residual stream magnitudes vary dramatically across layers. On our measured test prompt `"The capital of France is"`, token position 0 develops **massive activations** (studied in Sun et al., *Massive Activations in Large Language Models*, COLM 2024):

| Stage | Observed Max Magnitude | Max Abs Diff vs HF FP32 | Relative $L_2$ Error ($\frac{\|y - \hat{y}\|_2}{\|\hat{y}\|_2}$) | Cosine Similarity |
| :--- | :--- | :--- | :--- | :--- |
| `embed_out` | `0.62` | `0.0000e0` | `0.0000e0` | `1.00000000` |
| `layer_0_out` | `30.57` | `1.9073e-5` | `7.0590e-7` | `1.00000000` |
| `layer_14_out` | **`24098.02`** | `3.1250e-2` | **`1.2933e-6`** | **`1.00000000`** |
| `layer_29_out` | `2982.82` | `2.7832e-2` | `5.6568e-6` | `1.00000000` |
| `final_norm_out` | `28.49` | `1.0681e-4` | `2.2154e-6` | `1.00000000` |
| `prefill_last_logits` (`49152` elems) | `20.60` | `3.2425e-5` | `1.6437e-6` | `1.00000000` |

Notice why absolute tolerance alone fails on deep Transformers: at magnitude $24{,}098$, a single FP32 unit-in-last-place (ULP) is $24098 \times 2^{-23} \approx 2.9 \times 10^{-3}$, so `max_abs = 3.125e-2` represents only **~11 ULPs** of FMA rounding drift (`rel_l2 = 1.29e-6`)! Final logits agree to `3.24e-5` and greedy tokens match Hugging Face **16 / 16 (100%)**.

---

## 2. Tensor Dimensions (`HuggingFaceTB/SmolLM2-135M-Instruct`)

- Architecture: `Llama` (`config.json`), `30` decoder layers
- Vocabulary: $V = 49{,}152$, hidden dimension $d = 576$, SwiGLU intermediate $d_{\text{ff}} = 1{,}536$
- Attention: $H_q = 9$ query heads, $H_{kv} = 3$ KV heads (3:1 GQA), $d_{\text{head}} = 64$, `RoPE` $\theta = 100{,}000$, no attention bias
- Tied embeddings: `model.embed_tokens.weight` (`[49152, 576]` = `28.31 M` params) shares storage with `lm_head`, leaving `272` distinct safetensors tensors totaling **`134,515,008` stored parameters (`134.52 M`)**.

During forward execution:
- **Prefill (`prompt_tokens` length $S$):** Embedding `[1, S, 576]` -> 30 layers -> final norm -> slice last position (`[1, 1, 576]`) -> `lm_head` `[49152, 576]` -> logits `[1, 1, 49152]`.
- **Autoregressive Decode (per new token):** `[1, 1, 576]` through 30 layers reading growing `[3, seq_len, 64]` KV cache per layer -> `[1, 1, 49152]` logits.

---

## 3. Memory Representation & Ledger Coverage

The Hugging Face `.safetensors` binary format consists of:
1. Bytes `[0..8)`: little-endian `u64` header length $L$.
2. Bytes `[8..8+L)`: UTF-8 JSON mapping tensor names to `dtype`, `shape`, and `[begin, end)` byte offsets relative to `8 + L`.
3. Bytes `[8+L..)`: raw tightly packed little-endian tensor payloads (zero padding waste).

Mnemosyne avoids holding two full weight buffers by parsing headers first, reserving destination capacity in `MemoryLedger` via `Tensor::from_f32_writer`, and streaming directly from disk in fixed `65,536`-element chunks (`128 KiB` for `BF16`!).

On Windows 11 (`SmolLM2-135M-Instruct`, `max_context = 512`):
- **On-disk BF16 weights:** `269,030,016 B` (`256.57 MiB`)
- **In-memory F32 weights (`MemoryCategory::Weights`):** `538,060,032 B` (`513.13 MiB`)
- **KV cache (`MemoryCategory::KvCache`, 30 layers $\times$ 2 K/V $\times$ 3 KV heads $\times$ 512 $\times$ 64 $\times$ 4 B):** `23,592,960 B` (`22.50 MiB`)
- **Measured `MemoryLedger::peak_bytes` (60-token run):** `563,173,872 B` (`537.1 MiB`)
- **Measured Windows OS `PeakWorkingSetSize`:** `581,435,392 B` (`554.5 MiB`) — `MemoryLedger` accounts for **~96.9% of total OS process RSS**!

---

## 4. Numerical Stability

- **Pre-load validation:** Header length capped at `100 MiB` (`OOM` bomb protection); byte ranges validated against file length and shape product.
- **No silent NaN masking:** `select_next_token` explicitly scans logits for `NaN` and returns `MnemosyneError::InvalidParameter` rather than sorting `NaN` arbitrarily or replacing with `0`.
- **Upcast determinism:** Converting `BF16` weights deterministically on load ensures `F32` scalar, blocked, and AVX2+FMA kernels operate on exact IEEE-754 inputs.

---

## 5. Computational Complexity

Ignoring small norms/activations, each forward pass over $L=30$ layers does dense projections ($Q, K, V, O, \text{gate}, \text{up}, \text{down}$) plus the `lm_head`:
- Total layer parameters (excluding `embed_tokens`): $134.52\text{M} - 28.31\text{M} \approx 106.2\text{M}$.
- Every **decode step** reads all layer parameters **plus** the $28.31\text{M}$ tied `lm_head` once per generated token: $\approx 134.5\text{M}$ weights $= 269\text{ MFLOPs}$ per generated token (excluding small $O(S \cdot d)$ attention FLOPs).
- Therefore decoding 1 token moves at least **`538 MB` of weight data for `269 MFLOPs`** -> arithmetic intensity **$\text{AI}_{\text{decode}} = 0.5\text{ FLOP/byte}$**!

---

## 6. Memory Bandwidth Roofline Analysis (Measured End-to-End Results)

Running `target/release/mnemosyne.exe` on Windows 11 (`Intel Core i5-14600K`, dual-channel DDR, `SmolLM2-135M-Instruct`, measured in `benchmarks/baselines/phase5_smollm2_135m_windows_x86_64.json`):

| Workload / Config | Load (ms) | TTFT (ms) | Prefill (tok/s) | Decode (tok/s) | TPOT (ms/tok) | Peak RSS (MiB) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `scalar_1t_short` (11 tok) | `305.5` | `1010.8` | `10.88` | `9.63` | `103.83` | `551.7` |
| `blocked_1t_short` (11 tok) | `301.0` | `210.6` | `52.23` | `17.03` | `58.72` | `552.1` |
| `simd_1t_short` (`AVX2+FMA`, 1T) | `327.4` | `147.3` | `74.70` | `25.10` | `39.85` | `551.7` |
| `simd_6t_short` (`AVX2+FMA`, 6T) | `226.6` | `91.7` | `119.90` | `37.44` | `26.71` | `552.4` |
| `simd_auto_short` (20T) | `241.3` | `97.0` | `113.45` | **`42.42`** | **`23.57`** | `552.4` |
| `simd_auto_64tok` (60 tok, 20T) | `238.4` | `167.5` | **`358.27`** | `39.95` | `25.03` | `554.5` |

Look at what the roofline explains immediately:
1. **Prefill scales strongly with compute (`10.88 -> 358.27 tok/s` = `32.9x`):** Processing 60 prompt tokens simultaneously raises linear-layer arithmetic intensity to $\sim 30\text{ FLOP/byte}$, moving out of DRAM starvation into AVX2+FMA cache reuse (`358 tok/s`).
2. **Decode saturates DRAM bandwidth at `42.4 tok/s`:** At `42.42 tok/s` $\times 538\text{ MB/tok}$, the CPU streams `22.8 GB/s` of F32 weights plus activation/cache traffic and LM-head vocab scans — scaling only modestly from 6 threads (`37.44 tok/s`) to 20 threads (`42.42 tok/s`) because dual-channel system RAM bandwidth is the physical wall.

---

## 7. Hardware Optimization Opportunities (Phases 6–8 Roadmap)

The Phase 5 baseline directly pinpoints why the next three phases deliver huge real-world speedups:
- **Phase 6 (Apple Metal Unified Memory):** On Apple M4, GPU memory bandwidth (~120 GB/s vs typical ~45 GB/s desktop DDR) can accelerate both decode matvec (`~2.5–3x` theoretical ceiling) and batched prefill matmul using Metal compute shaders sharing zero-copy `MTLBuffer` unified memory.
- **Phase 7 (Weight Quantization: `Q8_0` / `Q4_0`):** Because FP32 decode speed is purely `bytes_moved`-bound (`538 MB/tok` at `42.4 tok/s`), cutting weights from `32 bits` -> `4.5 bits` reduces weight RAM and per-token DRAM traffic by **~7x**, unlocking **150+ tok/s** class decode headroom on commodity CPUs and making 3B–7B models fit comfortably inside 16 GB RAM.
- **Phase 8 (FlashAttention):** Eliminates quadratic $O(S^2)$ score allocation during long-context prefill.

---

## 8. Trade-Offs

| Dimension | Phase 5 Choice | Alternative | Trade-Off Rationale |
| :--- | :--- | :--- | :--- |
| Weight Storage | Streaming upcast to `F32` | Native `BF16` or `Q4_0` | Doubles RAM vs disk (`513 MiB` vs `257 MiB`), but reuses verified Phase 3B FP32 AVX2/NEON kernels with near-exact HF accuracy (`rel_l2 = 1.6e-6`) before adding quantized kernels in Phase 7. |
| File Reading | Safe chunked `File::seek` + `Read` | `memmap2` (`unsafe`) | Slightly slower cold load (~`240 ms` for 257 MiB, negligible vs decode) while preserving `unsafe_code = "deny"` and strict upfront `MemoryLedger` accounting. |
| Tokenizer | Pure-Rust `tokenizers` (`fancy-regex`) | Custom BPE or C++ `onig` | Avoids brittle C toolchain on Windows while guaranteeing exact Hugging Face tokenization parity. |

---

## Review Questions & Mini Exercises

1. **Roofline Question:** Why does `simd_6t_short` -> `simd_auto_short` (6 threads -> 20 threads) increase decode speed by only `+13%` (`37.44 -> 42.42 tok/s`), while 60-token prefill hits `358.27 tok/s`?
2. **Numerical Question:** If layer 14 of `SmolLM2-135M-Instruct` has `max|x| = 24,098` and `max_abs = 0.03125`, why does `prefill_last_logits` drop back to `max_abs = 3.24e-5`? *(Hint: think about what `RMSNorm` before `lm_head` divides by!)*
3. **Hands-On Exercise:** Run `target\release\mnemosyne.exe run --model-dir models\SmolLM2-135M-Instruct --prompt "Write a haiku about Rust:" --temperature 0.7 --top-k 40 --seed 1 --no-special-tokens` and then test `--budget-mb 256` to observe `MemoryBudgetExceeded` rollback.
