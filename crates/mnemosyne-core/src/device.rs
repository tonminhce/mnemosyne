//! Hardware device descriptors.

use std::fmt;

/// Execution target descriptor for tensor storage and compute kernels.
///
/// The descriptor enum is identical on all platforms so model configs, tests,
/// and memory planners compile uniformly on both Windows/Linux x86-64 and
/// macOS ARM64. Actual backend dispatch is gated behind platform backends.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Device {
    /// Host CPU memory and execution.
    #[default]
    Cpu,
    /// Apple Metal GPU device (unified memory on Apple Silicon).
    Metal {
        /// Zero-based Metal device index.
        index: usize,
    },
}

impl Device {
    /// Returns `true` if this device represents the host CPU.
    pub const fn is_cpu(self) -> bool {
        matches!(self, Self::Cpu)
    }

    /// Returns `true` if this device represents an Apple Metal GPU.
    pub const fn is_metal(self) -> bool {
        matches!(self, Self::Metal { .. })
    }

    /// Reports whether this device has an active execution backend in the
    /// current build on the current host.
    ///
    /// In Phase 0, only `Device::Cpu` is active; the Apple Metal backend is
    /// scheduled for Phase 6 (`v0.3.0`).
    pub const fn is_available_on_host(self) -> bool {
        match self {
            Self::Cpu => true,
            Self::Metal { .. } => false,
        }
    }
}

impl fmt::Display for Device {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Cpu => f.write_str("cpu"),
            Self::Metal { index } => write!(f, "metal:{index}"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::Device;

    #[test]
    fn device_availability_and_formatting() {
        let cpu = Device::Cpu;
        assert!(cpu.is_cpu());
        assert!(!cpu.is_metal());
        assert!(cpu.is_available_on_host());
        assert_eq!(cpu.to_string(), "cpu");

        let metal = Device::Metal { index: 0 };
        assert!(!metal.is_cpu());
        assert!(metal.is_metal());
        assert!(!metal.is_available_on_host());
        assert_eq!(metal.to_string(), "metal:0");
    }
}
