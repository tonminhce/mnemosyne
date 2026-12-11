//! Explicit decoder-only Transformer architecture and managed KV cache (Phase 4).

pub mod config;
pub mod kv_cache;
pub mod modules;

pub use config::{ModelArchitecture, TransformerConfig};
pub use kv_cache::{KvCache, LayerKvCache};
pub use modules::{
    DecoderLayer, Embedding, ForwardTrace, GroupedQueryAttention, Linear, RmsNorm, SwiGluMlp,
    TransformerModel,
};
