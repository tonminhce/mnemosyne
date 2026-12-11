# ADR 0003: MemoryLedger and Adaptive Memory Budget Architecture

- **Status:** Accepted
- **Date:** 2026-12-11
- **Deciders:** Project Mnemosyne

## Context

Both target machines have ~16 GB of total system memory. Unlike datacenter servers with 80 GB GPUs, 16 GB consumer hardware leaves roughly 10–12 GB of safe headroom for weights, KV caches, activations, and scratchpads combined. Without centralized accounting, KV cache growth during long-context generation triggers OS swapping or sudden OOM crashes.

## Decision

1. **`MemoryLedger` in `mnemosyne-core` from Phase 0:**
   - Every allocation is categorized into `Weights`, `KvCache`, `Activations`, `Scratch`, or `Other`.
   - `MemoryBudget` enforces a strict `hard_limit_bytes` ceiling with optional per-category advisory soft targets.
   - `MemoryLedger::try_allocate` atomically checks headroom under a `Mutex` and rejects over-budget requests with `MnemosyneError::MemoryBudgetExceeded` before any backing buffer is allocated, while tracking `peak_bytes`.
2. **Foundation for Phase 12 Adaptive Policy:**
   - Separating accounting (`MemoryLedger`) from policy allows later phases (Paged KV, KIVI quantization, SnapKV eviction, FlashAttention tiling, buffer reuse, CPU/Metal placement) to report into one ledger and be coordinated by a closed-loop memory budget controller.

## Consequences

- **Positive:** Deterministic memory ceilings, exact attribution of peak memory across subsystems, and clean hooks for future adaptive policies.
- **Negative / Trade-off:** Requires all future tensor allocators and KV page pools to route allocations/deallocations through `MemoryLedger` (enforced via RAII drop guards in Phase 1).
