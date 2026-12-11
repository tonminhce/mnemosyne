# Project Mnemosyne — Long-Term Roadmap

Every phase ends with a concrete verification gate and a corresponding learning
document in `docs/learning/`. **Advanced optimizations must not begin until the
core tensor runtime and transformer forward pass pass PyTorch parity tests.**

| Release | Phases | Milestone Theme | Key Verification Gate |
| :--- | :--- | :--- | :--- |
| **`v0.0.1`** | **Phase 0** *(Done)* | Foundation, landscape review, core metadata, CI | `cargo test --workspace`, `clippy -D warnings`, CLI `self-check`, Python oracle check |
| **`v0.1.0`** | **Phases 1–4** *(Complete on Windows x86-64)* | Tensor storage, CPU scalar/attention/SIMD kernels, & verified Transformer forward pass | All ops & tiny Llama/Qwen2 forward logits match PyTorch within documented tolerances |
| **`v0.2.0`** | **Phases 4–5** *(Phase 5 Complete on Windows x86-64)* | Tokenizer integration, Safetensors loader, real model CLI generation (GGUF in Phase 7) | HF `SmolLM2-135M-Instruct` parity (`rel_l2=1.64e-6`, 16/16 greedy) & `phase5_model_loading` |
| **`v0.3.0`** | **Phase 6** | Apple Metal GPU compute backend (unified memory) | Metal vs CPU scalar/PyTorch parity tests pass on Mac mini M4; Windows builds unaffected |
| **`v0.4.0`** | **Phases 7–8** | Weight quantization (`Q8_0`/`Q4_0`/`Q4_K`) & FlashAttention-style tiled attention | Bounded activation memory in long prefill; perplexity & cosine similarity gates pass |
| **`v0.5.0`** | **Phases 9–11** | Paged KV Cache, KIVI KV quantization, SnapKV context compression | Zero-fragmentation paged allocation; KV memory reduction verified with quality metrics |
| **`v0.6.0`** | **Phase 12** | Adaptive memory budgeting controller (primary research core) | Runtime stays inside fixed RAM ceiling (e.g., 4 GB / 8 GB / 12 GB) across stress workloads |
| **`v0.7.0`** | **Phases 13–15** | Compute graph optimization, speculative decoding, continuous batching | Verified throughput/latency gains with identical greedy/seeded output distributions |
| **`v1.0.0`** | **Phases 16–17** | OpenAI-compatible streaming API & inference profiling studio | Streaming SSE compliance + live memory/roofline telemetry dashboard |

---

## Detailed Phase Breakdown (Phases 0–17)

- **Phase 0 — Architecture & Workspace Foundation:** Landscape review, hardware inspection, `mnemosyne-core` (`DType`, `Shape`, `Strides`, `Layout`, `Device`, `MemoryLedger`), `mnemosyne-cpu` ISA probing, `mnemosyne-cli`, `reference-python/` oracle scaffold, `benchmarks/` schema, CI, ADRs, `DEVLOG.md`.
- **Phase 1 — Tensor Runtime & Memory Runtime *(Complete)*:** Safe `CpuStorage` & `Storage`, immutable-storage `Tensor` (`Arc<Storage>` + `Layout`), RAII `MemoryReservation` wired to `MemoryLedger`, zero-copy `transpose`/`permute`/`narrow`/`slice`/`view`, `reshape` & `contiguous()`, PyTorch parity + property tests, and release baselines. (Custom 64B aligned allocators & buffer arenas deferred to a dedicated safety-reviewed phase per ADR 0005.)
- **Phase 2 — CPU Scalar & Attention Kernels *(Complete on Windows x86-64)*:**
  - *Phase 2A:* Safe FP32 scalar reference ops (`add`, `mul`, `silu`, `rmsnorm`, `softmax`, `embedding_lookup`, `rope` SplitHalf, rank-2 `matmul`, `matvec`), `(0, 1) -> 0` broadcasting & `LayoutOdometer`.
  - *Phase 2B:* Core `unsqueeze`/`squeeze`/`cat`, `sub`/`div`/`scale`, rank >= 2 broadcast batched `matmul`, `linear`, `causal_mask`, `repeat_kv`, and $O(K)$-scratch GQA `scaled_dot_product_attention`.
- **Phase 3 — Profiling, Cache-Blocked Kernels, & SIMD Dispatch *(Complete on Windows x86-64; ARM64 runtime verification pending Mac mini M4)*:**
  - *Phase 3A (Done):* Safe cache-blocked `i,p,j` `matmul` (`24.9 GFLOP/s`), 4x4 transposed micro-kernel (`26.0 GFLOP/s`), 4-row unrolled `matvec` (`9.8 GFLOP/s`), fast contiguous norms/softmax, and `ScratchWorkspace`.
  - *Phase 3B (Done on Windows x86-64):* Isolated `simd_x86.rs` (AVX2+FMA up to `289.6 GFLOP/s` prefill / `45.1 GB/s` DRAM decode) + `simd_arm.rs` (NEON pending Mac mini M4), runtime `KernelTier` / `ExecutionConfig` dispatch, and `rayon` row parallelism.
- **Phase 4 — Transformer Forward Pass (`mnemosyne-nn`) *(Complete on Windows x86-64)*:**
  - Explicit `TransformerConfig` (`Llama` / `Qwen2`), `Embedding`, `RmsNorm`, `Linear`, `SwiGluMlp`, `GroupedQueryAttention`, `DecoderLayer`, `TransformerModel`, `ForwardTrace`, and pre-allocated `[n_kv_heads, max_seq_len, head_dim]` `KvCache` tracked under `MemoryCategory::KvCache`. Verified layer-by-layer against PyTorch (`max_abs <= 1.48e-6`, bit-identical KV-cache vs full recompute) and `mnemosyne verify-tiny`.
- **Phase 5 — Real Pretrained Model Loading, Tokenization, & CLI Inference *(Complete on Windows x86-64; macOS ARM64 verification pending Home Mac mini M4)*:**
  - Zero-`unsafe` chunked streaming Safetensors reader (`F32`/`BF16`/`F16`, single & multi-shard index), HF `config.json` mapper (`Llama` & `Qwen2`), pure-Rust `tokenizers` BPE integration, autoregressive greedy & seeded top-k/top-p generator, CLI `inspect-model` & `run`, verified 100% greedy parity against `HuggingFaceTB/SmolLM2-135M-Instruct` (`prefill=358.27 tok/s`, `decode=42.42 tok/s`). *(GGUF deferred to Phase 7 weight quantization.)*
- **Phase 6 — Apple Metal Compute Backend *(Next)*:** `mnemosyne-metal` (`target_os = "macos"`), unified-memory buffer sharing, MSL kernels for GEMV/GEMM/RMSNorm/RoPE/Attention, CPU-vs-Metal parity suite.
- **Phase 7 — Weight Quantization:** Symmetric/asymmetric group quantization (`Q8_0`, `Q4_0`, `Q4_K`-style blocks), quantized matvec/matmul kernels (CPU AVX2/NEON + Metal), quantization error & perplexity evaluation.
- **Phase 8 — FlashAttention-Style Tiled Attention:** Online-softmax tiled attention (`O(N)` -> `O(B_r)` scratch memory), causal masking, GQA support, peak activation memory reduction proof.
- **Phase 9 — Paged KV Cache:** Fixed-size block tables (`page_size` tokens), free-block allocator integrated with `MemoryLedger`, copy-on-write prefix sharing.
- **Phase 10 — KIVI-Style KV Cache Quantization:** Asymmetric per-channel Key quantization + per-token Value quantization (2-bit / 4-bit) with full-precision residual buffer for recent tokens.
- **Phase 11 — SnapKV-Style Context Compression:** Observation-window attention pooling, head-wise/layer-wise importance scoring, bounded KV cache eviction.
- **Phase 12 — Adaptive Memory Budgeting (Research Core):** Closed-loop budget controller reading `MemoryLedger` pressure and dynamically selecting KV precision, SnapKV budget, FlashAttention tile sizes, buffer reuse, and CPU vs Metal placement under fixed RAM ceilings.
- **Phase 13 — Compute Graph Optimization:** Static operator graph capture, dead-buffer liveness analysis, in-place elementwise & RMSNorm+Linear epilogue fusion.
- **Phase 14 — Speculative Decoding:** Draft-target verification loop, exact rejection sampling preserving target distribution, tree/linear acceptance rate telemetry.
- **Phase 15 — Continuous Batching & Scheduling:** Iteration-level scheduler, chunked prefill to cap peak memory spikes, preemption/swap policy under tight memory budgets.
- **Phase 16 — OpenAI-Compatible Streaming API:** `/v1/chat/completions` & `/v1/models` with SSE token streaming, cancellation, and per-request memory accounting.
- **Phase 17 — Inference Research & Profiling Studio:** Real-time roofline visualizer, per-layer memory breakdown (`Weights` vs `KvCache` vs `Activations`), KV eviction/precision heatmaps, and reproducible experiment runner.
