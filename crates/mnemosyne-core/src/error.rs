//! Explicit error types for Project Mnemosyne.
//!
//! Numerical errors, shape/stride mismatches, integer overflows, allocation
//! failures, and memory budget violations are always surfaced explicitly rather
//! than truncated or silently coerced.

use std::fmt;

use crate::device::Device;
use crate::dtype::DType;
use crate::memory::MemoryCategory;

/// Convenient result alias for `mnemosyne-core` operations.
pub type Result<T> = std::result::Result<T, MnemosyneError>;

/// Errors produced by core tensor metadata, storage, view, device, and memory subsystems.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MnemosyneError {
    /// Expected a different tensor rank than provided.
    ShapeRankMismatch {
        /// Expected number of dimensions.
        expected: usize,
        /// Actual number of dimensions provided.
        actual: usize,
    },
    /// Number of stride entries did not match the shape rank.
    StrideLengthMismatch {
        /// Number of shape dimensions.
        dims: usize,
        /// Number of stride entries.
        strides: usize,
    },
    /// A tensor axis index was outside `0..rank`.
    AxisOutOfBounds {
        /// Axis index requested.
        axis: usize,
        /// Tensor rank.
        rank: usize,
    },
    /// Arithmetic overflow occurred while computing element counts or byte sizes.
    SizeOverflow {
        /// Human-readable context describing where overflow occurred.
        context: &'static str,
    },
    /// Multi-dimensional element index fell outside the tensor shape bounds.
    IndexOutOfBounds {
        /// Index provided by caller.
        index: Vec<usize>,
        /// Shape of the tensor being indexed.
        shape: Vec<usize>,
    },
    /// A shape violated an invariant.
    InvalidShape {
        /// Explanation of the invariant violation.
        reason: String,
    },
    /// An operator hyperparameter or configuration value was invalid.
    InvalidParameter {
        /// Name of the invalid parameter.
        name: &'static str,
        /// Explanation of why the value is invalid.
        reason: String,
    },
    /// Target shape is incompatible with the source tensor's element count or strided layout.
    IncompatibleShape {
        /// Source tensor shape.
        from: Vec<usize>,
        /// Requested target shape.
        to: Vec<usize>,
        /// Explanation of why the transformation is invalid.
        reason: String,
    },
    /// A permutation axis list did not form a valid bijection over `0..rank`.
    InvalidPermutation {
        /// Requested permutation axes.
        permutation: Vec<usize>,
        /// Rank of the tensor being permuted.
        rank: usize,
    },
    /// A slice or narrow specification fell outside dimension bounds or used an invalid step.
    InvalidSlice {
        /// Target axis index.
        axis: usize,
        /// Starting element index.
        start: usize,
        /// Requested slice length or end offset.
        len: usize,
        /// Positive step size.
        step: usize,
        /// Total length of the axis being sliced.
        dim_size: usize,
    },
    /// A layout requires more elements than the backing storage contains.
    StorageOutOfBounds {
        /// Minimum backing elements required by the layout.
        required_elements: usize,
        /// Actual elements present in the backing storage.
        storage_elements: usize,
    },
    /// Tensor element data type did not match the requested operation or storage.
    DTypeMismatch {
        /// Expected element data type.
        expected: DType,
        /// Actual element data type.
        actual: DType,
    },
    /// Element data type is not yet supported for the requested operation.
    UnsupportedDType {
        /// Provided data type.
        dtype: DType,
        /// Name of the operation that rejected it.
        operation: &'static str,
    },
    /// Host memory allocator failed to satisfy a backing buffer reservation.
    AllocationFailed {
        /// Number of bytes requested from the host allocator.
        requested_bytes: usize,
        /// Allocation context.
        context: &'static str,
    },
    /// An allocation request would exceed the configured hard memory limit.
    MemoryBudgetExceeded {
        /// Category of the requested allocation.
        category: MemoryCategory,
        /// Number of bytes requested.
        requested_bytes: usize,
        /// Bytes remaining under the hard limit prior to the request.
        available_bytes: usize,
        /// Configured hard limit in bytes.
        limit_bytes: usize,
    },
    /// Attempted to release more bytes than currently recorded for a category.
    MemoryUnderflow {
        /// Category being released.
        category: MemoryCategory,
        /// Bytes requested for release.
        released_bytes: usize,
        /// Currently accounted bytes in that category.
        current_bytes: usize,
    },
    /// Target device is not supported or not available on the current host.
    UnsupportedDevice {
        /// Requested device.
        device: Device,
        /// Reason the device cannot be used.
        reason: &'static str,
    },
    /// An internal synchronization primitive was poisoned.
    InternalStatePoisoned {
        /// Subsystem whose lock was poisoned.
        context: &'static str,
    },
}

impl fmt::Display for MnemosyneError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ShapeRankMismatch { expected, actual } => {
                write!(f, "shape rank mismatch: expected {expected}, got {actual}")
            }
            Self::StrideLengthMismatch { dims, strides } => {
                write!(
                    f,
                    "stride length mismatch: shape has {dims} dims, got {strides} strides"
                )
            }
            Self::AxisOutOfBounds { axis, rank } => {
                write!(f, "axis {axis} out of bounds for tensor of rank {rank}")
            }
            Self::SizeOverflow { context } => {
                write!(f, "integer size overflow while computing {context}")
            }
            Self::IndexOutOfBounds { index, shape } => {
                write!(f, "index {index:?} out of bounds for shape {shape:?}")
            }
            Self::InvalidShape { reason } => write!(f, "invalid shape: {reason}"),
            Self::InvalidParameter { name, reason } => {
                write!(f, "invalid parameter `{name}`: {reason}")
            }
            Self::IncompatibleShape { from, to, reason } => {
                write!(f, "cannot transform shape {from:?} into {to:?}: {reason}")
            }
            Self::InvalidPermutation { permutation, rank } => write!(
                f,
                "invalid permutation {permutation:?} for tensor of rank {rank}"
            ),
            Self::InvalidSlice {
                axis,
                start,
                len,
                step,
                dim_size,
            } => write!(
                f,
                "invalid slice on axis {axis} (dim_size={dim_size}): start={start}, len={len}, step={step}"
            ),
            Self::StorageOutOfBounds {
                required_elements,
                storage_elements,
            } => write!(
                f,
                "layout requires {required_elements} storage elements, but backing storage only has {storage_elements}"
            ),
            Self::DTypeMismatch { expected, actual } => {
                write!(f, "dtype mismatch: expected {expected}, got {actual}")
            }
            Self::UnsupportedDType { dtype, operation } => {
                write!(f, "dtype {dtype} is not supported for {operation}")
            }
            Self::AllocationFailed {
                requested_bytes,
                context,
            } => write!(
                f,
                "host allocation failed for {requested_bytes} bytes in {context}"
            ),
            Self::MemoryBudgetExceeded {
                category,
                requested_bytes,
                available_bytes,
                limit_bytes,
            } => write!(
                f,
                "memory budget exceeded for {category}: requested {requested_bytes} bytes, \
                 available {available_bytes} bytes (hard limit {limit_bytes} bytes)"
            ),
            Self::MemoryUnderflow {
                category,
                released_bytes,
                current_bytes,
            } => write!(
                f,
                "memory ledger underflow for {category}: attempted to release {released_bytes} \
                 bytes, but only {current_bytes} bytes are recorded"
            ),
            Self::UnsupportedDevice { device, reason } => {
                write!(f, "unsupported device {device}: {reason}")
            }
            Self::InternalStatePoisoned { context } => {
                write!(f, "internal state poisoned in {context}")
            }
        }
    }
}

impl std::error::Error for MnemosyneError {}
