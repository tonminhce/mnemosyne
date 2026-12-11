# ADR 0004: Correctness Oracle and Reproducible Benchmark Methodology

- **Status:** Accepted
- **Date:** 2026-12-11
- **Deciders:** Project Mnemosyne

## Context

In an educational and research-grade inference engine, unverified optimizations or hand-waved benchmark numbers undermine both learning and scientific validity.

## Decision

1. **PyTorch as Reference Oracle Only (`reference-python/`):**
   - Python and PyTorch (`torch` in deterministic CPU mode) serve exclusively to compute reference outputs and generate deterministic test fixtures. They are never invoked by the production Rust runtime.
2. **Mandatory Scalar-First Parity:**
   - Every Rust operator must first pass PyTorch parity in a scalar implementation, and every SIMD, Metal, or quantized variant must pass against both the scalar reference and PyTorch within the tolerances in `docs/methodology.md`.
3. **Structured, Anti-Fabrication Benchmarks:**
   - Every performance record must be measured on `--release` builds, include warmup + distribution stats (`median`, `p95`, `min`, `max`), record machine/commit metadata, and conform to `benchmarks/schema/benchmark_record.schema.json`. Lossy optimizations must report output quality metrics alongside speed/memory gains.

## Consequences

- **Positive:** High confidence in numerical correctness when porting between x86-64 CPU and Apple Silicon Metal; trustworthy research comparisons in Phase 12.
- **Negative / Trade-off:** Slightly slower initial feature velocity because every kernel requires a scalar reference + Python parity test before SIMD/Metal optimization.
