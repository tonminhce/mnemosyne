//! Explicit tensor element data types.

use std::fmt;

/// Supported scalar element data types for tensors.
///
/// Sub-byte packed quantization formats (e.g. `Q4_0`, `Q4_K`, KIVI 2-bit KV blocks)
/// will be represented via explicit quantized block storage formats in Phase 7
/// and Phase 10 rather than pretending to have fractional byte strides here.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DType {
    /// IEEE 754 32-bit floating point (`f32`).
    F32,
    /// IEEE 754 16-bit floating point (`f16`).
    F16,
    /// Brain floating point 16-bit (`bf16`).
    BF16,
    /// Signed 8-bit integer (`i8`).
    I8,
    /// Unsigned 8-bit integer (`u8`).
    U8,
    /// Signed 32-bit integer (`i32`), commonly used for token IDs and indices.
    I32,
}

impl DType {
    /// Size of a single element in bytes.
    pub const fn size_bytes(self) -> usize {
        match self {
            Self::F32 | Self::I32 => 4,
            Self::F16 | Self::BF16 => 2,
            Self::I8 | Self::U8 => 1,
        }
    }

    /// Natural alignment requirement in bytes for scalar storage of this type.
    pub const fn alignment(self) -> usize {
        self.size_bytes()
    }

    /// Returns `true` if the type represents a floating-point number.
    pub const fn is_float(self) -> bool {
        matches!(self, Self::F32 | Self::F16 | Self::BF16)
    }

    /// Returns `true` if the type represents a signed integer.
    pub const fn is_signed_int(self) -> bool {
        matches!(self, Self::I8 | Self::I32)
    }

    /// Canonical lowercase name of the data type.
    pub const fn name(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::F16 => "f16",
            Self::BF16 => "bf16",
            Self::I8 => "i8",
            Self::U8 => "u8",
            Self::I32 => "i32",
        }
    }
}

impl fmt::Display for DType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

#[cfg(test)]
mod tests {
    use super::DType;

    #[test]
    fn dtype_sizes_and_classifications() {
        assert_eq!(DType::F32.size_bytes(), 4);
        assert_eq!(DType::F16.size_bytes(), 2);
        assert_eq!(DType::BF16.size_bytes(), 2);
        assert_eq!(DType::I8.size_bytes(), 1);
        assert_eq!(DType::U8.size_bytes(), 1);
        assert_eq!(DType::I32.size_bytes(), 4);

        assert!(DType::F32.is_float());
        assert!(DType::F16.is_float());
        assert!(DType::BF16.is_float());
        assert!(!DType::I8.is_float());
        assert!(!DType::U8.is_float());
        assert!(!DType::I32.is_float());

        assert!(DType::I8.is_signed_int());
        assert!(DType::I32.is_signed_int());
        assert!(!DType::U8.is_signed_int());
        assert!(!DType::F32.is_signed_int());
    }

    #[test]
    fn dtype_display_names() {
        assert_eq!(DType::F32.to_string(), "f32");
        assert_eq!(DType::BF16.to_string(), "bf16");
        assert_eq!(DType::I32.to_string(), "i32");
    }
}
