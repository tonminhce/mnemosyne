//! Core types, tensor storage, views, and memory accounting for Project Mnemosyne.
//!
//! `mnemosyne-core` defines the hardware-independent foundation of the inference
//! runtime:
//! - Explicit element data types (`DType`)
//! - Explicit tensor shapes, element strides, and byte layouts (`Shape`, `Strides`, `Layout`)
//! - Device descriptors (`Device`)
//! - Structured, non-silent error handling (`MnemosyneError`, `Result`)
//! - Explicit memory budget enforcement and RAII reservations (`MemoryLedger`, `MemoryBudget`, `MemoryReservation`)
//! - Safe owned backing storage (`CpuStorage`, `Storage`) and immutable-storage `Tensor` views

pub mod device;
pub mod dtype;
pub mod error;
pub mod layout;
pub mod memory;
pub mod storage;
pub mod tensor;

pub use device::Device;
pub use dtype::DType;
pub use error::{MnemosyneError, Result};
pub use layout::{Layout, LayoutOdometer, Shape, Strides, broadcast_shapes};
pub use memory::{MemoryBudget, MemoryCategory, MemoryLedger, MemoryReservation, MemorySnapshot};
pub use storage::{CpuStorage, Storage};
pub use tensor::{StorageDiagnostics, Tensor};
