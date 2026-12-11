# ADR 0011 — Phase 5 Streaming Safetensors Loader, Pure-Rust BPE Tokenizer, and Generation

- **Status:** Accepted
- **Date:** 2026-12-11
- **Phase:** Phase 5 (`mnemosyne-models`, `mnemosyne-cli`)

## Context

To transition from synthetic tiny Transformers (Phase 4) to real pretrained LLM execution (`HuggingFaceTB/SmolLM2-135M-Instruct` and compatible Llama/Qwen2 checkpoints), Mnemosyne needs:
1. A safe weight loader for `.safetensors` (single-file and `model.safetensors.index.json` multi-shard formats) that respects `[workspace.lints.rust] unsafe_code = "deny"` and accounts for 100% of weight memory inside `MemoryLedger`.
2. A cross-platform tokenizer matching Hugging Face `tokenizer.json` identically on Windows MSVC and macOS ARM64 without brittle C/C++ build dependencies.
3. An autoregressive generation loop supporting greedy decoding, reproducible seeded top-k/top-p sampling, incremental UTF-8 streaming, and prefill/decode telemetry.

## Decisions

### 1. Zero-`unsafe` Chunked Streaming `SafetensorsArchive` (vs `memmap2`)
- **Choice:** Parse the 8-byte little-endian header length + JSON header safely with bounds validation (`MAX_HEADER_BYTES = 100 MiB`), then stream byte ranges via `File::seek` + fixed 64K-element chunk buffer (`Tensor::from_f32_writer`), converting `BF16` and `F16` (`half`) on the fly into `F32` `CpuStorage` reserved upfront in `MemoryLedger`.
- **Why not `memmap2` yet:** Memory-mapped file I/O in Rust requires `unsafe { Mmap::map(&file) }` (soundness depends on external processes not truncating/mutating the backing file). Streaming direct to `MemoryLedger`-tracked storage preserves zero `unsafe` in `mnemosyne-models`, works identically on Windows and macOS, avoids loading a second copy of the file into heap buffers, and ensures out-of-budget weights fail cleanly via `MemoryBudgetExceeded` before full allocation.
- **Measured load speed:** Cold streaming + BF16->F32 upcast for all 272 tensors (134.52M params) of `SmolLM2-135M-Instruct` takes **~238–306 ms** in release mode, with `MemoryLedger` tracking **535.9 MiB** out of **552.4 MiB** OS peak RSS (~97.0%).

### 2. Pure-Rust Hugging Face `tokenizers` (`fancy-regex`)
- **Choice:** Depend on `tokenizers = "0.23.2"` with `default-features = false, features = ["fancy-regex"]`.
- **Why:** Disabling `onig` removes the C/bindgen `oniguruma` dependency that frequently fails or slows down Windows MSVC cross-builds, while compiling cleanly and producing 100% identical token IDs to Python `transformers` `AutoTokenizer` (verified on `SmolLM2-135M-Instruct`).

### 3. `Llama` & `Qwen2` Weight Mapping with Tied Embeddings
- **Choice:** `load_hf_llama_or_qwen2` parses `config.json` (plus optional `generation_config.json` EOS list fallback) and maps standard Hugging Face tensor names (`model.embed_tokens.weight`, `model.layers.{i}.*`, `model.norm.weight`, and optional `lm_head.weight`), sharing `embed_tokens` storage via `Arc` clone when `tie_word_embeddings` is enabled or `lm_head.weight` is omitted.

### 4. Generation Loop, Sampling, and NaN Guard
- **Choice:** `generate_tokens` separates prefill (first token telemetry = TTFT & prefill tok/s) from single-token cached decode (TPOT & decode tok/s), implements deterministic `argmax` for `temperature <= 0.0` and SplitMix64 seeded top-k/top-p sampling otherwise, and rejects any `NaN` logit with an explicit `MnemosyneError::InvalidParameter`.

### 5. Deferred Scope
- **Native `BF16`/`F16` weight storage & quantized formats (`GGUF`, `Q8_0`, `Q4_0`)** are deferred to Phase 6 (Metal) and Phase 7 (Weight Quantization). Currently all weights upcast to `F32` at load time (2x on-disk BF16 footprint).
- **Chat template rendering (`tokenizer_config.json` Jinja templates)** is deferred; `mnemosyne run` currently operates directly on raw text prompts with configurable `--no-special-tokens`.

## Consequences

- **Positive:** Complete end-to-end Rust LLM execution verified layer-by-layer and greedy-token-for-token against Hugging Face `transformers 5.27.0` with zero `unsafe` in `mnemosyne-models`, `mnemosyne-nn`, and `mnemosyne-cli`.
- **Trade-off:** Upcasting `BF16` -> `F32` doubles model RAM vs on-disk size (`256.6 MiB` BF16 -> `513.1 MiB` F32 for SmolLM2-135M), motivating Phase 7 weight quantization to reduce memory footprint and boost decode bandwidth.
