//! CPU capability detection, portable scalar operators, and backend metadata.
//!
//! In Phase 2A, `mnemosyne-cpu` implements a 100% safe scalar numerical
//! reference backend (`kernels::scalar` and `ops`) verified against `PyTorch`.
//! Architecture-specific SIMD kernels (`AVX2`/`FMA`, `NEON`) are deferred to
//! Phase 2B.

pub mod dispatch;
pub mod kernels;
pub mod ops;
pub mod workspace;

use std::fmt;

use mnemosyne_core::Device;

pub use dispatch::{
    ExecutionConfig, KernelTier, active_kernel_tier, axpy_f32, dot_f32, get_execution_config,
    set_execution_config,
};

pub use kernels::scalar::{RopeConfig, RopePairing, RopePositions};
pub use ops::{
    add, causal_mask, div, embedding_lookup, linear, matmul, matvec, mul, repeat_kv, rmsnorm, rope,
    scale, scaled_dot_product_attention, silu, softmax, sub,
};
pub use workspace::ScratchWorkspace;

/// Runtime-detected CPU architecture and SIMD instruction set extensions.
#[derive(Debug, Clone, PartialEq, Eq)]
#[allow(clippy::struct_excessive_bools)]
pub struct CpuFeatures {
    /// Target CPU architecture (`std::env::consts::ARCH`).
    pub arch: &'static str,
    /// Target operating system (`std::env::consts::OS`).
    pub os: &'static str,
    /// Logical hardware thread count reported by the OS.
    pub logical_cores: usize,
    /// x86/x86-64 AVX support.
    pub avx: bool,
    /// x86/x86-64 AVX2 support.
    pub avx2: bool,
    /// x86/x86-64 FMA (fused multiply-add) support.
    pub fma: bool,
    /// x86/x86-64 F16C (half-precision float conversion) support.
    pub f16c: bool,
    /// x86/x86-64 AVX-VNNI (int8 dot-product acceleration) support.
    pub avx_vnni: bool,
    /// x86/x86-64 AVX-512 Foundation support.
    pub avx512f: bool,
    /// ARM64 NEON SIMD support.
    pub neon: bool,
    /// ARM64 FP16 arithmetic support.
    pub fp16: bool,
    /// ARM64 int8 dot-product (`dotprod`) support.
    pub dotprod: bool,
    /// ARM64 int8 matrix multiply (`i8mm`) support.
    pub i8mm: bool,
    /// ARM64 BF16 (`bf16`) arithmetic support.
    pub bf16: bool,
}

impl CpuFeatures {
    /// Returns a human-readable list of detected SIMD features on this host.
    pub fn enabled_feature_names(&self) -> Vec<&'static str> {
        let mut names = Vec::new();
        let candidates = [
            ("avx", self.avx),
            ("avx2", self.avx2),
            ("fma", self.fma),
            ("f16c", self.f16c),
            ("avx-vnni", self.avx_vnni),
            ("avx512f", self.avx512f),
            ("neon", self.neon),
            ("fp16", self.fp16),
            ("dotprod", self.dotprod),
            ("i8mm", self.i8mm),
            ("bf16", self.bf16),
        ];
        for (name, enabled) in candidates {
            if enabled {
                names.push(name);
            }
        }
        names
    }
}

/// Detects host CPU architecture, core count, and SIMD extensions at runtime.
pub fn detect_cpu_features() -> CpuFeatures {
    let logical_cores = std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get);

    let mut features = CpuFeatures {
        arch: std::env::consts::ARCH,
        os: std::env::consts::OS,
        logical_cores,
        avx: false,
        avx2: false,
        fma: false,
        f16c: false,
        avx_vnni: false,
        avx512f: false,
        neon: false,
        fp16: false,
        dotprod: false,
        i8mm: false,
        bf16: false,
    };

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        features.avx = std::is_x86_feature_detected!("avx");
        features.avx2 = std::is_x86_feature_detected!("avx2");
        features.fma = std::is_x86_feature_detected!("fma");
        features.f16c = std::is_x86_feature_detected!("f16c");
        features.avx_vnni = std::is_x86_feature_detected!("avxvnni");
        features.avx512f = std::is_x86_feature_detected!("avx512f");
    }

    #[cfg(target_arch = "aarch64")]
    {
        features.neon = std::arch::is_aarch64_feature_detected!("neon");
        features.fp16 = std::arch::is_aarch64_feature_detected!("fp16");
        features.dotprod = std::arch::is_aarch64_feature_detected!("dotprod");
        features.i8mm = std::arch::is_aarch64_feature_detected!("i8mm");
        features.bf16 = std::arch::is_aarch64_feature_detected!("bf16");
    }

    features
}

/// Summary of the CPU backend state and future SIMD acceleration tier.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CpuBackendInfo {
    /// Target logical device (`Device::Cpu`).
    pub device: Device,
    /// Detected host CPU features.
    pub features: CpuFeatures,
}

impl CpuBackendInfo {
    /// Probes the current host and constructs [`CpuBackendInfo`].
    pub fn probe() -> Self {
        Self {
            device: Device::Cpu,
            features: detect_cpu_features(),
        }
    }

    /// Returns the currently active kernel execution tier in this build.
    pub fn active_kernel_tier(&self) -> &'static str {
        dispatch::active_kernel_tier().as_str()
    }

    /// Returns the highest SIMD kernel tier supported by the host hardware
    /// (targeted in Phase 2B).
    pub const fn recommended_kernel_tier(&self) -> &'static str {
        if self.features.avx512f {
            "x86_64-avx512f"
        } else if self.features.avx2 && self.features.fma && self.features.f16c {
            "x86_64-avx2-fma-f16c"
        } else if self.features.avx2 {
            "x86_64-avx2"
        } else if self.features.neon && self.features.fp16 && self.features.dotprod {
            "aarch64-neon-fp16-dotprod"
        } else if self.features.neon {
            "aarch64-neon"
        } else {
            "scalar-reference"
        }
    }
}

impl fmt::Display for CpuBackendInfo {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let simd = self.features.enabled_feature_names();
        let simd_list = if simd.is_empty() {
            "none".to_string()
        } else {
            simd.join(", ")
        };
        write!(
            f,
            "device={} arch={} os={} logical_cores={} active_tier={} target_simd_tier={} features=[{}]",
            self.device,
            self.features.arch,
            self.features.os,
            self.features.logical_cores,
            self.active_kernel_tier(),
            self.recommended_kernel_tier(),
            simd_list
        )
    }
}

#[cfg(test)]
mod tests {
    use super::{CpuBackendInfo, detect_cpu_features};
    use mnemosyne_core::Device;

    #[test]
    fn cpu_feature_detection_invariants() {
        let features = detect_cpu_features();
        assert_ne!(features.arch, "");
        assert_ne!(features.os, "");
        assert!(features.logical_cores >= 1);

        if features.avx2 {
            assert!(features.avx, "AVX2 implies AVX");
        }
    }

    #[test]
    fn cpu_backend_info_reports_active_tier() {
        let info = CpuBackendInfo::probe();
        assert_eq!(info.device, Device::Cpu);
        assert_eq!(
            info.active_kernel_tier(),
            super::active_kernel_tier().as_str()
        );
        assert_ne!(info.recommended_kernel_tier(), "");
    }
}
