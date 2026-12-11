//! Hugging Face `tokenizer.json` BPE tokenizer integration.

use std::path::Path;

use mnemosyne_core::{MnemosyneError, Result};
use tokenizers::Tokenizer as HfTokenizer;

/// Safe Rust wrapper around `tokenizers::Tokenizer` loaded from `tokenizer.json`.
#[derive(Debug, Clone)]
pub struct TextTokenizer {
    inner: HfTokenizer,
}

impl TextTokenizer {
    /// Loads `tokenizer.json` inside `model_dir` or at `path`.
    pub fn from_file(path: &Path) -> Result<Self> {
        let inner = HfTokenizer::from_file(path).map_err(|e| MnemosyneError::InvalidParameter {
            name: "tokenizer_json",
            reason: format!("failed to load tokenizer {}: {e}", path.display()),
        })?;
        Ok(Self { inner })
    }

    /// Loads `model_dir/tokenizer.json`.
    pub fn from_model_dir(model_dir: &Path) -> Result<Self> {
        Self::from_file(&model_dir.join("tokenizer.json"))
    }

    /// Encodes `text` into signed `i32` token IDs suitable for `embedding_lookup`.
    pub fn encode(&self, text: &str, add_special_tokens: bool) -> Result<Vec<i32>> {
        let encoding = self.inner.encode(text, add_special_tokens).map_err(|e| {
            MnemosyneError::InvalidParameter {
                name: "tokenizer_encode",
                reason: format!("tokenization failed: {e}"),
            }
        })?;
        encoding
            .get_ids()
            .iter()
            .map(|&id| {
                i32::try_from(id).map_err(|_| MnemosyneError::SizeOverflow {
                    context: "token id fits in i32",
                })
            })
            .collect()
    }

    /// Decodes a sequence of `i32` token IDs back into a UTF-8 string.
    pub fn decode(&self, ids: &[i32], skip_special_tokens: bool) -> Result<String> {
        let u32_ids: Vec<u32> = ids
            .iter()
            .map(|&id| {
                u32::try_from(id).map_err(|_| MnemosyneError::InvalidParameter {
                    name: "token_id",
                    reason: format!("negative token ID {id}"),
                })
            })
            .collect::<Result<Vec<u32>>>()?;
        self.inner
            .decode(&u32_ids, skip_special_tokens)
            .map_err(|e| MnemosyneError::InvalidParameter {
                name: "tokenizer_decode",
                reason: format!("detokenization failed: {e}"),
            })
    }
}
