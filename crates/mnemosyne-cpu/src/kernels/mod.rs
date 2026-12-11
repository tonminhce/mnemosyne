//! CPU compute kernels.
//!
//! - `scalar`: Pure, portable scalar reference kernels (Phase 2A/2B).
//! - `blocked`: 100% safe cache-blocked and register-tiled kernels (Phase 3A).
//! - `simd_x86`: Isolated `x86_64` AVX2+FMA kernels (Phase 3B).
//! - `simd_arm`: Isolated `aarch64` NEON kernels (Phase 3B; pending ARM64 verification).

pub mod blocked;
pub mod scalar;
#[cfg(target_arch = "aarch64")]
pub mod simd_arm;
#[cfg(target_arch = "x86_64")]
pub mod simd_x86;
