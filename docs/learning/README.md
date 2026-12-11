# Project Mnemosyne — Learning Curriculum

Every major algorithm and systems component in Project Mnemosyne has a dedicated
mentor-grade study guide in `docs/learning/`.

## Mandatory 8-Part Structure for Every Guide

To ensure deep mechanical understanding rather than shallow code copying, each
document in this directory must explain:

1. **Mathematical Foundations** — Exact equations and derivations.
2. **Tensor Dimensions** — Input, weight, intermediate, and output shapes.
3. **Memory Representation** — Byte layouts, strides, alignments, and block packing.
4. **Numerical Stability** — Overflow/underflow risks, accumulation width, epsilon guards.
5. **Computational Complexity** — Exact FLOP counts and asymptotic scaling.
6. **Memory Bandwidth Implications** — Bytes moved vs arithmetic intensity (roofline analysis).
7. **Hardware-Specific Optimization Opportunities** — x86-64 AVX2/FMA vs Apple Silicon NEON & Metal.
8. **Trade-Offs (Speed, Memory, Accuracy)** — Concrete engineering compromises.

## Curriculum Index

- [00 — Memory Roofline & Strided Tensor Layouts](00-memory-roofline-and-tensor-layouts.md) *(Phase 0 — Active)*
- [01 — Tensor Storage, Views, Reference Counting, & Memory Accounting](01-tensor-storage-and-arenas.md) *(Phase 1 — Active)*
- [02 — Scalar Tensor Operators, Numerical Stability, and Arithmetic Intensity](02-scalar-tensor-operators.md) *(Phase 2A — Active)*
- [02b — Batched Matmul, Causal Masking, GQA, and Scaled Dot-Product Attention](02b-batched-matmul-masking-and-attention.md) *(Phase 2B — Active)*
- [03a — Profiling, Cache Blocking, Memory Locality, and Scratch Workspaces](03a-profiling-cache-blocking-and-locality.md) *(Phase 3A — Active)*
- [03b — AVX2+FMA, ARM64 NEON, Runtime Dispatch, and Hybrid-Core Parallelism](03b-simd-avx2-neon-and-dispatch.md) *(Phase 3B — Active)*
- [04 — Explicit Transformer Architecture, Residual Stream, SwiGLU, and KV Cache](04-transformer-architecture-and-kv-cache.md) *(Phase 4 — Active)*
- `05 — Real Pretrained Model Loading, BPE Tokenization, and Generation` *(Phase 5 — Planned)*
- `03 — Decoder-Only Transformer Forward Pass & KV Cache` *(Phase 3 — Planned)*
- `04 — BPE Tokenization & Zero-Copy Safetensors / GGUF Loading` *(Phases 4–5 — Planned)*
- `05 — Apple Metal Compute Shaders & Unified Memory` *(Phase 6 — Planned)*
- `06 — Group Weight Quantization (Q8_0, Q4_0, Q4_K)` *(Phase 7 — Planned)*
- `07 — FlashAttention Online-Softmax Tiling` *(Phase 8 — Planned)*
- `08 — Paged KV Cache, KIVI Quantization, & SnapKV Eviction` *(Phases 9–11 — Planned)*
- `09 — Closed-Loop Adaptive Memory Budgeting` *(Phase 12 — Planned)*
- `10 — Graph Fusion, Speculative Decoding, & Continuous Batching` *(Phases 13–15 — Planned)*
