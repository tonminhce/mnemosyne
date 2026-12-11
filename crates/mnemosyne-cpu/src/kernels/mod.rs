//! CPU compute kernels.
//!
//! Phase 2A provides pure, portable scalar reference kernels (`scalar`).
//! Hardware-specific SIMD kernels (`avx2`, `neon`) will be added in Phase 2B
//! and verified directly against `scalar`.

pub mod scalar;
