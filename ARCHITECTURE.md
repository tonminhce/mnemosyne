# Project Mnemosyne — Architecture

This document defines the layered system architecture, cross-platform portability
contracts, tensor metadata invariants, and memory-aware design of Project
Mnemosyne.

## 1. Layered System Architecture

```text
+-----------------------------------------------------------------------+
|  Frontends & Observability                                            |
|  - mnemosyne-cli (`info`, `self-check`, `verify-tiny`, `inspect-model`, `run`) |
|  - OpenAI-compatible HTTP/SSE server (Phase 16)                       |
|  - Inference Research & Profiling Studio (Phase 17)                   |
+-----------------------------------------------------------------------+
                                    |
                                    v
+-----------------------------------------------------------------------+
|  Scheduler, Engine & Adaptive Memory Controller                       |
|  - Continuous batching & token sampling (Phase 15)                    |
|  - Speculative decoding (Phase 14)                                    |
|  - Adaptive Memory Policy Planner (Phase 12):                         |
|    jointly selects weight dtype, KV dtype, eviction, tiling, device   |
+-----------------------------------------------------------------------+
                                    |
                                    v
+-----------------------------------------------------------------------+
|  Transformer Execution & KV Subsystem                                 |
|  - Decoder blocks (RMSNorm, RoPE, GQA, SwiGLU) (Phase 4)              |
|  - Tokenizer & Safetensors loaders + generation (Phase 5; GGUF Ph.7)   |
|  - Paged KV Cache (Phase 9), KIVI 2/4-bit (Phase 10), SnapKV (Phase 11)|
|  - Compute graph fusion & workspace planning (Phase 13)               |
+-----------------------------------------------------------------------+
                                    |
                                    v
+-----------------------------------------------------------------------+
|  Tensor Runtime & Memory Ledger (`mnemosyne-core`)                    |
|  - Explicit `DType`, `Shape`, `Strides`, `Layout`, `Device`           |
|  - `MemoryLedger` & `MemoryBudget` (hard ceiling + RAII `MemoryReservation`) |
|  - Safe `CpuStorage`, `Storage`, `Tensor`, & zero-copy views (Phase 1)  |
+-----------------------------------------------------------------------+
                                    |
          +-------------------------+-------------------------+
          |                                                   |
          v                                                   v
+-------------------------------------------------------------------+   +-------------------------------+
|  CPU Backend (`mnemosyne-cpu`)    |   |  Apple Metal Backend          |
|  - Phase 0: ISA feature probing   |   |  (`mnemosyne-metal`, Phase 6) |
|  - Phase 2A: Scalar FP32 ref ops  |   |  - Compiled only on macOS     |
|  - Phase 2B: AVX2+FMA / NEON SIMD |   |  - Unified memory zero-copy   |
|  - Phase 7: Quantized dot kernels |   |  - MSL compute shaders        |
+-----------------------------------+   +-------------------------------+
          |                                                   |
          v                                                   v
  Windows/Linux x86-64 CPU                              Apple M4 Unified SoC
```

## 2. Dual-Platform Portability Contract

The repository must compile and pass all CPU tests identically on both:
1. **Work Machine:** Windows 11 x86-64 (Intel Core i5-14600K, 16 GB RAM, CPU-only).
2. **Home Machine:** macOS ARM64 (Apple Mac mini M4, 16 GB unified memory, Metal GPU).

To guarantee zero platform breakage:
- **Device descriptors are platform-agnostic:** `Device::Cpu` and `Device::Metal { index }` exist unconditionally in `mnemosyne-core` without linking Apple frameworks.
- **Metal backend is strictly feature- and OS-gated:** Future `mnemosyne-metal` will be gated behind `#[cfg(all(target_os = "macos", feature = "metal"))]`. On Windows and Linux, Cargo builds never depend on `objc2-metal` or Xcode SDKs.
- **Runtime ISA dispatch:** CPU SIMD kernels are selected at runtime via `mnemosyne_cpu::detect_cpu_features()`, falling back transparently to portable scalar reference kernels whenever an extension is absent.
- **`unsafe` isolation:** The workspace sets `unsafe_code = "deny"` globally. When Phase 2 introduces SIMD intrinsics or Phase 6 introduces Metal FFI, `unsafe` will be confined strictly to small, audited leaf modules with `#[allow(unsafe_code)]` and mandatory scalar-equivalence tests.

## 3. Explicit Tensor Metadata Model (`mnemosyne-core`)

Every tensor view is described explicitly by:
- **`DType`**: `F32`, `F16`, `BF16`, `I8`, `U8`, `I32`. Each type defines exact byte width and alignment (`I32` added to `CpuStorage`/`Tensor` in Phase 2A for token indices and RoPE position IDs). Sub-byte block-quantized formats (e.g., `Q4_0`, KIVI 2-bit KV blocks) will use dedicated block-storage descriptors in Phases 7 and 10 rather than misrepresenting fractional element strides.
- **`Shape` & Broadcasting**: Ordered `Vec<usize>`. Empty `[]` represents a rank-0 scalar (1 element); any `0` dimension represents an empty tensor (0 elements). Element count calculations use `checked_mul` and return `MnemosyneError::SizeOverflow` on overflow. Right-aligned broadcasting (`broadcast_shapes`, `Layout::broadcast_strides_for`, stack-backed `LayoutOdometer`) enforces `(0, 1) -> 0` and avoids physical buffer expansion.
- **`Strides`**: Element strides (not byte strides), decoupled from `DType` width. Row-major C-order is computed by `Strides::row_major(&shape)`.
- **`Layout`**: `(dtype, shape, strides, offset_elements)`. Supports zero-copy views such as `transpose(dim0, dim1)`. `Layout::required_storage_bytes()` computes the exact backing span (`offset_elements + max_reachable_index + 1`) so sliced or transposed views can never index past buffer bounds.
- **`Tensor::from_f32_writer` & 4-Layer Operator Split (ADR 0006)**: `mnemosyne-cpu` separates input validation, ledger-first output allocation (`Tensor::from_f32_writer`, which reserves `MemoryLedger` capacity before materializing output storage and rolls back on kernel error), and pure slice-writing `kernels::scalar::*_into` kernels.
- **`MnemosyneError`**: No silent casting, no silent overflow wrapping, explicit `InvalidParameter` validation errors, and PyTorch parity checks including non-finite separation (`NaN` / `+/-inf`).

## 4. Memory-Aware Runtime Foundation (`MemoryLedger`)

Both target machines have **16 GB total system memory** shared with the OS and tools.
Running a 7B/8B parameter model or long-context 3B model leaves narrow headroom (~10–12 GB).
Therefore, memory accounting is built into `mnemosyne-core` from Phase 0:

- **`MemoryCategory`**: `Weights`, `KvCache`, `Activations`, `Scratch`, `Other`.
- **`MemoryBudget`**: A strict `hard_limit_bytes` ceiling plus optional advisory soft targets per category.
- **`MemoryLedger`**: Thread-safe atomic accounting (`try_allocate`, `try_reserve`, `deallocate`, `snapshot`) with RAII `MemoryReservation` guards. Any allocation exceeding `hard_limit_bytes` fails immediately with `MnemosyneError::MemoryBudgetExceeded` without mutating ledger totals. Peak high-water mark (`peak_bytes`) is tracked continuously.
- **Tracked vs Untracked Scope (ADR 0005):** `MemoryLedger` tracks managed backing buffer capacity (`Vec::capacity() * element_size_bytes`) across the 5 categories; it does **not** track OS process RSS, allocator slab metadata, stack frames, `Arc` control blocks, or tiny shape/stride metadata vectors.
- **Safe Storage & Alignment (ADR 0005):** Phase 1 `CpuStorage` uses 100% safe typed `Vec<T>` buffers (`unsafe_code = "deny"`), honestly reporting natural alignment (`align_of::<T>()`, e.g., 4 bytes for `F32`). Custom 64-byte aligned allocation and buffer-pool arenas are deferred to a dedicated safety-reviewed phase.

In Phase 12, the **Adaptive Memory Policy Planner** will read live `MemorySnapshot` pressure and sequence context length to dynamically trade off:
- Weight bit-width (where multiple/repackable representations are available)
- KV cache quantization (FP16 vs KIVI 4-bit/2-bit)
- KV token retention (full vs SnapKV compression)
- Attention algorithm (standard vs FlashAttention tiled to cap scratch/activation peak)
- Buffer reuse and CPU vs Metal placement (on Apple Silicon unified memory).

## 5. Crate Map (Current vs Planned)

| Crate | Status | Responsibility |
| :--- | :--- | :--- |
| `mnemosyne-core` | **Active (Phase 5)** | `DType` (`F32`, `I32` storage), `Shape`, `Strides`, `broadcast_shapes`, `LayoutOdometer`, `Device`, `MnemosyneError`, `MemoryLedger`, `MemoryReservation`, `CpuStorage`, `Tensor` (`from_f32_writer`) |
| `mnemosyne-cpu` | **Active (Phase 5)** | Runtime ISA dispatch (`KernelTier`, `ExecutionConfig`), FP32 scalar reference + cache-blocked kernels + isolated AVX2+FMA / ARM64 NEON + `rayon` + `ScratchWorkspace` |
| `mnemosyne-cli` | **Active (Phase 5)** | CLI binary (`mnemosyne info`, `self-check`, `verify-tiny`, `inspect-model`, `run`) |
| `mnemosyne-nn` | **Active (Phase 5)** | Decoder-only Transformer layers (`Embedding`, `RmsNorm`, `Linear`, `SwiGluMlp`, `GroupedQueryAttention`), tied embeddings, `KvCache`, & `ForwardTrace` |
| `mnemosyne-models` | **Active (Phase 5)** | Zero-`unsafe` streaming Safetensors loader (`F32`/`BF16`/`F16`), HF `Llama`/`Qwen2` config mapper, pure-Rust `tokenizers` BPE, autoregressive sampling & telemetry (GGUF deferred to Phase 7) |
| `mnemosyne-metal` | Planned (Phase 6) | Apple Metal GPU backend & MSL shaders (macOS-only feature) |
| `mnemosyne-quant` | Planned (Phases 7, 10) | Weight quantization & KIVI asymmetric KV quantization blocks |
| `mnemosyne-engine` | Planned (Phases 9–15) | Paged KV allocator, SnapKV, adaptive budget planner, scheduler, speculative decoding |
| `mnemosyne-server` | Planned (Phases 16–17) | OpenAI-compatible SSE server & profiling/observability endpoints |

## 6. External Dependency Policy

Phase 0 uses **zero external Rust crates** to keep the core metadata cleanly auditable and fast to build offline. External crates are introduced only when their phase begins, behind justified ADRs:
- **Phase 1–2:** `half` (`f16`/`bf16` conversions), `rayon` (optional CPU thread pool), `criterion` (benchmarks).
- **Phase 4–5:** `tokenizers` (`fancy-regex`, pure Rust), `serde`/`serde_json` (`config.json` & `.safetensors` header parsing); safe chunked `File` streaming per ADR 0011 instead of `unsafe memmap2`.
- **Phase 6:** `objc2-metal` / `objc2-foundation` (Apple Metal bindings, macOS-only).
- **Phase 16:** `axum` / `tokio` (async HTTP + SSE streaming server).
