//! Byte-level BPE tokenizer and streaming UTF-8 detokenizer.
//!
//! Direct port of `tools/strata_tokenizer.py`, supporting:
//! - GPT-2 byte-to-unicode mapping (`bytes_to_unicode`)
//! - Multi-stage regex pre-tokenizers (`qwen35`, `laguna`, `qwen2`, `glm4`, `default`)
//! - Exact BPE merge ordering (lowest merge rank first, leftmost tie-break) with heap fast-path
//! - Special (type 4 `USER_DEFINED`) and control (type 3 `CONTROL`) token splitting and `plain` spans
//! - Loading from extracted tokenizer directories or directly from GGUF headers/metadata
//! - Incremental streaming UTF-8 `Detokenizer` (`U+FFFD` replacement on invalid sequences, buffering incomplete multi-byte sequences)

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use std::fs::File;
use std::io::{BufReader, Cursor, Read};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, RwLock};

use aho_corasick::{AhoCorasick, AhoCorasickBuilder, MatchKind};
use fancy_regex::Regex;
use thiserror::Error;

/// Qwen3.5 pre-tokenizer regex pattern (`tokenizer.ggml.pre == "qwen35"`).
pub const QWEN35_PATTERN: &str = concat!(
    r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])",
    r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+",
    r"|\p{N}",
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*",
    r"|\s*[\r\n]+",
    r"|\s+(?!\S)",
    r"|\s+",
);

/// Qwen2 pre-tokenizer regex pattern (`tokenizer.ggml.pre == "qwen2"` and Laguna stage 2).
pub const QWEN2_PATTERN: &str = concat!(
    r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])",
    r"|[^\r\n\p{L}\p{N}]?\p{L}+",
    r"|\p{N}",
    r"| ?[^\s\p{L}\p{N}]+[\r\n]*",
    r"|\s*[\r\n]+",
    r"|\s+(?!\S)",
    r"|\s+",
);

/// Laguna two-stage pre-tokenizer regex patterns (`tokenizer.ggml.pre == "laguna"`).
pub const LAGUNA_PATTERNS: [&str; 2] = [r"[^\n]+|[\n]+", QWEN2_PATTERN];

/// GLM-4 / Llama-3 pre-tokenizer regex pattern (`tokenizer.ggml.pre == "glm4"`).
pub const GLM4_PATTERN: &str = concat!(
    r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])",
    r"|[^\r\n\p{L}\p{N}]?\p{L}+",
    r"|\p{N}{1,3}",
    r"| ?[^\s\p{L}\p{N}]+[\r\n]*",
    r"|\s*[\r\n]+",
    r"|\s+(?!\S)",
    r"|\s+",
);

/// GPT-2 pre-tokenizer regex pattern (`tokenizer.ggml.pre == "gpt2"`).
pub const GPT2_PATTERN: &str =
    r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+";

/// Mistral Tekken pre-tokenizer regex pattern (`tokenizer.ggml.pre == "tekken"` / `"pixtral"`).
pub const TEKKEN_PATTERN: &str = concat!(
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+",
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*",
    r"|\p{N}",
    r"| ?[^\s\p{L}\p{N}]+[\r\n/]*",
    r"|\s*[\r\n]+",
    r"|\s+(?!\S)",
    r"|\s+",
);

/// Mistral Tekken-Num3 pre-tokenizer regex pattern (`tokenizer.ggml.pre == "tekken-num3"`, NemoChonk).
/// Same as Tekken, except digits are grouped right-aligned into chunks of up to 3.
pub const TEKKEN_NUM3_PATTERN: &str = concat!(
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+",
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*",
    r"|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))",
    r"|\p{N}{1,2}",
    r"| ?[^\s\p{L}\p{N}]+[\r\n/]*",
    r"|\s*[\r\n]+",
    r"|\s+(?!\S)",
    r"|\s+",
);

/// Gemma-pattern pre-tokenizer: HF's `Split(" ")` with `MergedWithPrevious`, the
/// sentencepiece contract behind byte-fallback BPE vocabularies (`tokenizer.json`'s
/// `pre_tokenizer`, house name `gemma`). Segments split *only* on the literal
/// space, and each segment keeps its leading space attached (` systemd`) so the
/// vocabulary's `Ġ`-prefixed pieces remain reachable by BPE; newlines and
/// punctuation stay inside segments. Splitting spaces off as their own pieces —
/// what every other house pattern does — strands `Ġ` tokens BPE can never fold
/// back, and the model then reads its prompt one re-segmentation off training.
/// A run of 2+ spaces forms its own segment and the next word starts clean
/// (HF emits e.g. `['a', '  ', 'b']` for `"a  b"` — verified against
/// `tokenizers`); emitting each space of an alignment run separately
/// multiplies tokens on code prompts (~57% on C++ sources).
pub const GEMMA_PATTERN: &str = r" ?[^ ]+| +";
/// Pre-P23 gemma pattern (each lone space its own segment); kill-switch fallback.
pub const GEMMA_PATTERN_LEGACY: &str = r" ?[^ ]+| ?";

/// Whether the gemma space-run segmentation is active (`TALUS_TEXT_GEMMA_SPACES=0`
/// restores the legacy per-space pattern).
pub fn gemma_spaces_fixed() -> bool {
    !std::env::var_os("TALUS_TEXT_GEMMA_SPACES")
        .is_some_and(|v| v == "0" || v.eq_ignore_ascii_case("off"))
}

/// Inkling-2-Mini / Neutrino-2 (`o200k_base`) pre-tokenizer regex (`tokenizer.ggml.pre == "inkling2"`).
pub const INKLING2_PATTERN: &str = concat!(
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?",
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?",
    r"|\p{N}{1,3}",
    r"| ?[^\s\p{L}\p{N}]+[\r\n/]*",
    r"|\s*[\r\n]+",
    r"|\s+(?!\S)",
    r"|\s+",
);

/// Return the pre-tokenizer regex stages for a `tokenizer.ggml.pre` identifier.
pub fn pre_patterns(pre: &str) -> Result<&'static [&'static str], TokenizerError> {
    match pre {
        "qwen35" | "qwen4" | "default" | "" => Ok(&[QWEN35_PATTERN]),
        "laguna" => Ok(&LAGUNA_PATTERNS),
        "qwen2" => Ok(&[QWEN2_PATTERN]),
        "glm4" | "glm5" | "chatglm4" | "llama3" | "llama-bpe" => Ok(&[GLM4_PATTERN]),
        "gpt2" => Ok(&[GPT2_PATTERN]),
        "tekken" | "pixtral" => Ok(&[TEKKEN_PATTERN]),
        "tekken-num3" => Ok(&[TEKKEN_NUM3_PATTERN]),
        "inkling2" | "o200k" | "o200k_base" => Ok(&[INKLING2_PATTERN]),
        "gemma" | "gemma4" | "gemma3" => Ok(&[GEMMA_PATTERN]),
        other => Err(TokenizerError::UnknownPreTokenizer(other.to_string())),
    }
}

/// Whether `tokenizer.ggml.pre` uses `ignore_merges` (emit a pre-token piece directly when
/// its byte-mapped string is already in the vocabulary, matching `llama-vocab.cpp`).
pub fn pre_ignores_merges(pre: &str) -> bool {
    matches!(
        pre,
        "qwen4" | "glm4" | "glm5" | "chatglm4" | "tekken" | "pixtral" | "tekken-num3"
    )
}

/// Errors produced when loading or using a [`Tokenizer`].
#[derive(Debug, Error)]
pub enum TokenizerError {
    #[error("unknown pre-tokenizer for tokenizer.ggml.pre = {0:?}")]
    UnknownPreTokenizer(String),
    #[error("regex compilation failed: {0}")]
    Regex(String),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("invalid GGUF file: {0}")]
    InvalidGguf(String),
    #[error("missing required tokenizer metadata: {0}")]
    MissingMetadata(String),
}

/// GGUF tokenizer metadata fields used to construct a [`Tokenizer`].
#[derive(Debug, Clone, Default)]
pub struct GgufTokenizerMetadata {
    pub tokens: Vec<String>,
    pub merges: Vec<String>,
    pub token_type: Option<Vec<i32>>,
    pub pre: Option<String>,
    pub bos_token_id: Option<u32>,
    pub eos_token_id: Option<u32>,
    pub pad_token_id: Option<u32>,
    pub add_bos_token: Option<bool>,
    pub chat_template: Option<String>,
}

/// Build the GPT-2 reversible byte-to-unicode mapping tables.
pub fn bytes_to_unicode() -> ([char; 256], Vec<Option<u8>>) {
    let mut byte_to_char = ['\0'; 256];
    let mut char_to_byte = vec![None; 324];
    let mut n = 0u32;

    for b in 0u16..=255 {
        let byte = b as u8;
        let is_direct = (b'!'..=b'~').contains(&byte)
            || (0xA1..=0xAC).contains(&byte)
            || (0xAE..=0xFF).contains(&byte);
        let code = if is_direct {
            b as u32
        } else {
            let c = 256 + n;
            n += 1;
            c
        };
        let ch = char::from_u32(code).expect("valid unicode scalar");
        byte_to_char[b as usize] = ch;
        if (code as usize) < char_to_byte.len() {
            char_to_byte[code as usize] = Some(byte);
        }
    }
    (byte_to_char, char_to_byte)
}

/// Byte-to-unicode tables for sentencepiece-lineage byte-fallback BPE vocabularies
/// (`tokenizer.ggml.pre == "gemma"`, Gemma-3/4 and kin): every byte maps to the
/// unicode codepoint of the same value — plain identity — except 0x20, which the
/// training contract spells with U+2581 (`▁`), the sentencepiece word marker that
/// appears verbatim in the vocabulary pieces (`▁system`) and merge pairs. GPT-2's
/// table would map the space to U+0120 (`Ġ`) and every newline to U+010A (`Ċ`);
/// those chars also exist as byte-fallback entries in these vocabularies, so a
/// wrong table does not error — it silently encodes the whole prompt one
/// segmentation off training, which is what made Gemma-4 emit its byte-piece
/// salad band (ids 236_746+) on every request.
pub fn bytes_to_unicode_sentencepiece() -> ([char; 256], Vec<Option<u8>>) {
    let mut byte_to_char = ['\0'; 256];
    let space = '\u{2581}';
    for b in 0u16..=255 {
        byte_to_char[b as usize] = if b == 32 { space } else { char::from(b as u8) };
    }
    // Reverse map covers the identity range plus the space marker's codepoint.
    let mut char_to_byte = vec![None; 0x2582];
    for b in 0u16..=255 {
        char_to_byte[b as usize] = Some(b as u8);
    }
    char_to_byte[space as usize] = Some(0x20);
    (byte_to_char, char_to_byte)
}

#[derive(Debug)]
struct SpecialMatcher {
    ac: AhoCorasick,
    ids: Vec<u32>,
}

impl SpecialMatcher {
    fn build(mut pairs: Vec<(String, u32)>) -> Option<Self> {
        pairs.retain(|(s, _)| !s.is_empty());
        if pairs.is_empty() {
            return None;
        }
        // Match longer literals first in case one is a prefix of another, matching strata_tokenizer.py.
        pairs.sort_by_key(|a| Reverse(a.0.len()));
        let patterns: Vec<&str> = pairs.iter().map(|(s, _)| s.as_str()).collect();
        let ids: Vec<u32> = pairs.iter().map(|(_, id)| *id).collect();
        let ac = AhoCorasickBuilder::new()
            .match_kind(MatchKind::LeftmostFirst)
            .build(&patterns)
            .ok()?;
        Some(Self { ac, ids })
    }
}

/// Split `text` into subchunks of roughly `target_bytes` at `\n` boundaries followed immediately by
/// an ASCII alphanumeric byte. None of the supported pre-tokenizer regex patterns can match across
/// `\n` into an alphanumeric character, so encoding each subchunk independently is token-identical.
fn split_safe_subchunks(text: &str, target_bytes: usize) -> Vec<&str> {
    let bytes = text.as_bytes();
    let len = bytes.len();
    if len <= target_bytes {
        return vec![text];
    }
    let mut out = Vec::new();
    let mut start = 0usize;
    while len - start > target_bytes {
        let search_from = start + target_bytes;
        let mut split_at = None;
        for i in search_from..len {
            if bytes[i - 1] == b'\n' && bytes[i].is_ascii_alphanumeric() {
                split_at = Some(i);
                break;
            }
        }
        let Some(pos) = split_at else {
            break;
        };
        out.push(&text[start..pos]);
        start = pos;
    }
    if start < len {
        out.push(&text[start..]);
    }
    out
}

/// Byte-level BPE tokenizer matching `tools/strata_tokenizer.py`.
pub struct Tokenizer {
    pub tokens: Vec<String>,
    pub vocab: HashMap<String, u32>,
    pub token_type: Vec<i32>,
    pub pre: String,
    pub special_ids: HashMap<String, Option<u32>>,
    pub add_bos_token: bool,
    pub ignore_merges: bool,
    pub merges_list: Vec<String>,
    pub merges: HashMap<(String, String), usize>,
    merges_packed: HashMap<Box<str>, usize>,
    has_merges_packed: bool,
    pub chat_template: Option<String>,
    stages: Vec<Regex>,
    special_matcher: Option<SpecialMatcher>,
    all_special_matcher: Option<SpecialMatcher>,
    byte_to_char: [char; 256],
    token_raw_bytes: Vec<Vec<u8>>,
    bpe_caches: Vec<RwLock<BpeCache>>,
    segment_caches: Vec<RwLock<SegmentCache>>,
}

/// Most memory the BPE cache may hold across all shards, counted per entry.
const BPE_CACHE_MAX_BYTES: usize = 64 << 20;
const BPE_CACHE_SHARDS: usize = 32;
const BPE_CACHE_SHARD_MAX_BYTES: usize = BPE_CACHE_MAX_BYTES / BPE_CACHE_SHARDS;
/// Bookkeeping per entry, roughly: the map's slot and the allocators' overhead.
const BPE_CACHE_ENTRY_OVERHEAD: usize = 96;

/// Most memory the plain-segment token cache may hold across all shards.
const SEGMENT_CACHE_MAX_BYTES: usize = 64 << 20;
const SEGMENT_CACHE_SHARDS: usize = 16;
const SEGMENT_CACHE_SHARD_MAX_BYTES: usize = SEGMENT_CACHE_MAX_BYTES / SEGMENT_CACHE_SHARDS;
const SEGMENT_CACHE_MIN_LEN: usize = 64;
const SEGMENT_CACHE_MAX_LEN: usize = 1 << 20;
const PARALLEL_ENCODE_MIN_BYTES: usize = 16 * 1024;
const SAFE_SUBCHUNK_TARGET_BYTES: usize = 12 * 1024;

#[inline]
fn fnv1a_bytes(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

#[derive(Default)]
struct BpeCache {
    map: HashMap<String, Vec<u32>>,
    bytes: usize,
    limit: usize,
}

impl BpeCache {
    fn with_limit(limit: usize) -> Self {
        Self {
            map: HashMap::new(),
            bytes: 0,
            limit,
        }
    }

    fn insert(&mut self, key: String, ids: &[u32]) {
        let limit = if self.limit == 0 {
            BPE_CACHE_MAX_BYTES
        } else {
            self.limit
        };
        let cost = key.len() + std::mem::size_of_val(ids) + BPE_CACHE_ENTRY_OVERHEAD;
        if cost > limit {
            return;
        }
        if self.bytes + cost > limit {
            self.map.clear();
            self.map.shrink_to_fit();
            self.bytes = 0;
        }
        if self.map.insert(key, ids.to_vec()).is_none() {
            self.bytes += cost;
        }
    }
}

#[derive(Default)]
struct SegmentCache {
    map: HashMap<String, Arc<[u32]>>,
    bytes: usize,
}

impl SegmentCache {
    fn insert(&mut self, key: String, ids: Arc<[u32]>) {
        let cost = key.len() + std::mem::size_of_val(ids.as_ref()) + BPE_CACHE_ENTRY_OVERHEAD;
        if cost > SEGMENT_CACHE_SHARD_MAX_BYTES {
            return;
        }
        if self.bytes + cost > SEGMENT_CACHE_SHARD_MAX_BYTES {
            self.map.clear();
            self.map.shrink_to_fit();
            self.bytes = 0;
        }
        if self.map.insert(key, ids).is_none() {
            self.bytes += cost;
        }
    }
}

impl std::fmt::Debug for Tokenizer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Tokenizer")
            .field("vocab_size", &self.tokens.len())
            .field("merges_count", &self.merges.len())
            .field("pre", &self.pre)
            .field("special_ids", &self.special_ids)
            .finish()
    }
}

impl Tokenizer {
    /// Construct a [`Tokenizer`] from raw vocabulary, merges, token types, pre-tokenizer name, and special IDs.
    pub fn new(
        tokens: Vec<String>,
        merges: Vec<String>,
        token_type: Option<Vec<i32>>,
        pre: &str,
        special_ids: HashMap<String, Option<u32>>,
    ) -> Result<Self, TokenizerError> {
        let mut vocab = HashMap::with_capacity(tokens.len());
        for (i, t) in tokens.iter().enumerate() {
            vocab.insert(t.clone(), i as u32);
        }

        let mut token_type = token_type.unwrap_or_else(|| vec![1; tokens.len()]);
        if token_type.len() < tokens.len() {
            token_type.resize(tokens.len(), 1);
        }

        let add_bos_token = special_ids
            .get("add_bos")
            .and_then(|v| *v)
            .map(|v| v != 0)
            .unwrap_or(false);

        let mut merges_map = HashMap::with_capacity(merges.len());
        let mut merges_packed = HashMap::with_capacity(merges.len());
        let mut has_merges_packed = true;
        for (rank, m) in merges.iter().enumerate() {
            if let Some((a, b)) = m.split_once(' ') {
                if has_merges_packed && !a.contains('\0') && !b.contains('\0') {
                    let mut packed = String::with_capacity(a.len() + 1 + b.len());
                    packed.push_str(a);
                    packed.push('\0');
                    packed.push_str(b);
                    merges_packed.insert(packed.into_boxed_str(), rank);
                } else {
                    has_merges_packed = false;
                }
                merges_map.insert((a.to_string(), b.to_string()), rank);
            }
        }
        if !has_merges_packed {
            merges_packed.clear();
            merges_packed.shrink_to_fit();
        }

        let patterns: &[&str] =
            if matches!(pre, "gemma" | "gemma4" | "gemma3") && !gemma_spaces_fixed() {
                // Kill switch: pre-P23 per-space segmentation.
                &[GEMMA_PATTERN_LEGACY]
            } else {
                pre_patterns(pre)?
            };
        let mut stages = Vec::with_capacity(patterns.len());
        for pat in patterns {
            let rx = Regex::new(pat).map_err(|e| TokenizerError::Regex(e.to_string()))?;
            stages.push(rx);
        }

        // Token type 4 = USER_DEFINED (matched always); type 3 = CONTROL (matched when add_special=true).
        let mut special = Vec::new();
        let mut control = Vec::new();
        for (i, tok) in tokens.iter().enumerate() {
            match token_type[i] {
                4 => special.push((tok.clone(), i as u32)),
                3 => control.push((tok.clone(), i as u32)),
                _ => {}
            }
        }
        let mut all_special = special.clone();
        all_special.extend(control);

        let special_matcher = SpecialMatcher::build(special);
        let all_special_matcher = SpecialMatcher::build(all_special);

        // The byte table is dialect-owned: sentencepiece-lineage vocabularies
        // spell the space `▁` (U+2581), GPT-2 lineages a byte-range codepoint.
        let (byte_to_char, char_to_byte) = if pre.starts_with("gemma") {
            bytes_to_unicode_sentencepiece()
        } else {
            bytes_to_unicode()
        };
        let mut token_raw_bytes = Vec::with_capacity(tokens.len());
        for (i, s) in tokens.iter().enumerate() {
            if matches!(token_type[i], 3 | 4) {
                token_raw_bytes.push(s.as_bytes().to_vec());
            } else {
                let mut bytes = Vec::with_capacity(s.len());
                for c in s.chars() {
                    let code = c as usize;
                    if let Some(Some(b)) = char_to_byte.get(code) {
                        bytes.push(*b);
                    } else {
                        let mut buf = [0u8; 4];
                        bytes.extend_from_slice(c.encode_utf8(&mut buf).as_bytes());
                    }
                }
                token_raw_bytes.push(bytes);
            }
        }

        let bpe_caches = (0..BPE_CACHE_SHARDS)
            .map(|_| RwLock::new(BpeCache::with_limit(BPE_CACHE_SHARD_MAX_BYTES)))
            .collect();
        let segment_caches = (0..SEGMENT_CACHE_SHARDS)
            .map(|_| RwLock::new(SegmentCache::default()))
            .collect();

        Ok(Self {
            tokens,
            vocab,
            token_type,
            pre: if pre.is_empty() || pre == "default" {
                "qwen35".to_string()
            } else {
                pre.to_string()
            },
            special_ids,
            add_bos_token,
            ignore_merges: pre_ignores_merges(pre),
            merges_list: merges,
            merges: merges_map,
            merges_packed,
            has_merges_packed,
            chat_template: None,
            stages,
            special_matcher,
            all_special_matcher,
            byte_to_char,
            token_raw_bytes,
            bpe_caches,
            segment_caches,
        })
    }

    /// Construct a [`Tokenizer`] from [`GgufTokenizerMetadata`].
    pub fn from_gguf_metadata(meta: GgufTokenizerMetadata) -> Result<Self, TokenizerError> {
        if meta.tokens.is_empty() {
            return Err(TokenizerError::MissingMetadata(
                "tokenizer.ggml.tokens".to_string(),
            ));
        }
        let mut special = HashMap::new();
        special.insert("bos".to_string(), meta.bos_token_id);
        special.insert("eos".to_string(), meta.eos_token_id);
        special.insert("pad".to_string(), meta.pad_token_id);
        if let Some(add_bos) = meta.add_bos_token {
            special.insert("add_bos".to_string(), Some(u32::from(add_bos)));
        }
        let pre = meta.pre.as_deref().unwrap_or("qwen35");
        let mut tok = Self::new(meta.tokens, meta.merges, meta.token_type, pre, special)?;
        tok.chat_template = meta.chat_template;
        Ok(tok)
    }

    /// Load a [`Tokenizer`] directly from a GGUF file (or `.gguf.hdr` header file).
    pub fn from_gguf(path: impl AsRef<Path>) -> Result<Self, TokenizerError> {
        let file = File::open(path)?;
        let mut reader = BufReader::new(file);
        let meta = read_gguf_tokenizer_metadata(&mut reader)?;
        Self::from_gguf_metadata(meta)
    }

    /// Load a [`Tokenizer`] directly from in-memory GGUF header bytes.
    pub fn from_gguf_bytes(bytes: &[u8]) -> Result<Self, TokenizerError> {
        let mut cursor = Cursor::new(bytes);
        let meta = read_gguf_tokenizer_metadata(&mut cursor)?;
        Self::from_gguf_metadata(meta)
    }

    /// Load a [`Tokenizer`] from an extracted tokenizer directory (`vocab.json`, `merges.txt`,
    /// `token_type.json` / `special_tokens.json` / `tokenizer.json` / `tokenizer_config.json`)
    /// or a stock Hugging Face directory containing `tokenizer.json` (+ optional `chat_template.jinja`
    /// and `config.json`).
    pub fn from_dir(dir: impl AsRef<Path>) -> Result<Self, TokenizerError> {
        let dir = dir.as_ref();
        let vocab_path = dir.join("vocab.json");
        let tok_json_path = dir.join("tokenizer.json");
        let tokens: Vec<String> = if vocab_path.exists() {
            let vocab_val: serde_json::Value = serde_json::from_reader(File::open(&vocab_path)?)?;
            match vocab_val {
                serde_json::Value::Array(arr) => arr
                    .into_iter()
                    .map(|v| v.as_str().unwrap_or_default().to_string())
                    .collect(),
                serde_json::Value::Object(map) => {
                    let mut pairs: Vec<(usize, String)> = Vec::with_capacity(map.len());
                    for (tok, id_val) in map {
                        let id = id_val.as_u64().ok_or_else(|| {
                            TokenizerError::MissingMetadata(
                                "vocab.json token id must be u64".into(),
                            )
                        })? as usize;
                        pairs.push((id, tok));
                    }
                    pairs.sort_by_key(|(id, _)| *id);
                    let max_id = pairs.last().map(|(id, _)| *id + 1).unwrap_or(0);
                    let mut vec = vec![String::new(); max_id];
                    for (id, tok) in pairs {
                        vec[id] = tok;
                    }
                    vec
                }
                _ => {
                    return Err(TokenizerError::MissingMetadata(
                        "vocab.json must be object or array".into(),
                    ));
                }
            }
        } else if tok_json_path.exists() {
            let root: serde_json::Value = serde_json::from_reader(File::open(&tok_json_path)?)?;
            let vocab_map = root
                .get("model")
                .and_then(|m| m.get("vocab"))
                .and_then(|v| v.as_object())
                .ok_or_else(|| {
                    TokenizerError::MissingMetadata(format!(
                        "tokenizer.json in {} missing model.vocab object",
                        dir.display()
                    ))
                })?;
            let mut max_id = 0usize;
            for id_val in vocab_map.values() {
                if let Some(id) = id_val.as_u64() {
                    max_id = max_id.max(id as usize + 1);
                }
            }
            if let Some(added) = root.get("added_tokens").and_then(|v| v.as_array()) {
                for item in added {
                    if let Some(id) = item.get("id").and_then(|v| v.as_u64()) {
                        max_id = max_id.max(id as usize + 1);
                    }
                }
            }
            let mut vec = vec![String::new(); max_id];
            for (tok, id_val) in vocab_map {
                let id = id_val.as_u64().ok_or_else(|| {
                    TokenizerError::MissingMetadata(
                        "tokenizer.json model.vocab id must be u64".into(),
                    )
                })? as usize;
                vec[id] = tok.clone();
            }
            if let Some(added) = root.get("added_tokens").and_then(|v| v.as_array()) {
                for item in added {
                    if let (Some(id), Some(content)) = (
                        item.get("id").and_then(|v| v.as_u64()),
                        item.get("content").and_then(|v| v.as_str()),
                    ) {
                        vec[id as usize] = content.to_string();
                    }
                }
            }
            vec
        } else {
            return Err(TokenizerError::MissingMetadata(format!(
                "vocab.json and tokenizer.json not found in {}",
                dir.display()
            )));
        };

        let merges_path = dir.join("merges.txt");
        let mut merges: Vec<String> = if merges_path.exists() {
            let content = std::fs::read_to_string(&merges_path)?;
            content
                .lines()
                .filter(|line| !line.is_empty() && !line.starts_with("#version:"))
                .map(ToString::to_string)
                .collect()
        } else {
            Vec::new()
        };

        let mut token_type: Option<Vec<i32>> = None;
        let tt_path = dir.join("token_type.json");
        if tt_path.exists() {
            token_type = Some(serde_json::from_reader(File::open(&tt_path)?)?);
        }

        let mut pre = "qwen35".to_string();
        let mut special_ids: HashMap<String, Option<u32>> = HashMap::new();
        let mut chat_template: Option<String> = None;

        for cfg_name in [
            "tokenizer.json",
            "tokenizer_config.json",
            "special_tokens.json",
            "config.json",
        ] {
            let p = dir.join(cfg_name);
            if p.exists() {
                if let Ok(serde_json::Value::Object(cfg)) = serde_json::from_reader(File::open(&p)?)
                {
                    if let Some(p_str) = cfg.get("pre").and_then(|v| v.as_str()) {
                        pre = p_str.to_string();
                    }
                    // A stock HF `tokenizer.json` describes its pre-tokenizer as an object,
                    // which the sidecar-only `pre` string never conveys. Gemma's
                    // Split-on-space with MergedWithPrevious maps onto the house `gemma`
                    // pattern; Inkling-2 / Neutrino-2 (`o200k_base`) uses Sequence([Split(Regex(INKLING2_PATTERN)), ByteLevel]).
                    if let Some(pt) = cfg.get("pre_tokenizer") {
                        let split = pt.get("type").and_then(|v| v.as_str()) == Some("Split");
                        let space = pt
                            .get("pattern")
                            .and_then(|p| p.get("String"))
                            .and_then(|v| v.as_str())
                            == Some(" ");
                        let merged = pt.get("behavior").and_then(|v| v.as_str())
                            == Some("MergedWithPrevious");
                        if split && space && merged {
                            pre = "gemma".to_string();
                        } else if pt.get("type").and_then(|v| v.as_str()) == Some("Sequence") {
                            if let Some(subs) = pt.get("pretokenizers").and_then(|v| v.as_array()) {
                                for sub in subs {
                                    if sub.get("type").and_then(|v| v.as_str()) == Some("Split") {
                                        if let Some(rx) = sub
                                            .get("pattern")
                                            .and_then(|p| p.get("Regex"))
                                            .and_then(|v| v.as_str())
                                        {
                                            if rx == INKLING2_PATTERN {
                                                pre = "inkling2".to_string();
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    // HF's stock `tokenizer.json` carries merges as an array of
                    // `[first, second]` pairs — a richer format than the line-based
                    // sidecar can round-trip: gemma-4's very first merges stitch
                    // whitespace runs (`(\n×30, \n)`), whose embedded newlines shred
                    // across lines on write and skew every rank of the text file.
                    // Join pairs with one space — HF's own vocab proves no merge
                    // piece contains U+0020 — and treat the vector as authoritative
                    // over the lossy `merges.txt`, consumed via `new()`'s split_once.
                    if let Some(model) = cfg.get("model") {
                        if let Some(serde_json::Value::Array(ms)) = model.get("merges") {
                            let mut joined = Vec::with_capacity(ms.len());
                            let mut good = !ms.is_empty();
                            for entry in ms {
                                let Some(pair) = entry.as_array().filter(|p| p.len() == 2) else {
                                    good = false;
                                    break;
                                };
                                let (Some(a), Some(b)) = (pair[0].as_str(), pair[1].as_str())
                                else {
                                    good = false;
                                    break;
                                };
                                if a.contains(' ') || b.contains(' ') {
                                    good = false;
                                    break;
                                }
                                joined.push(format!("{a} {b}"));
                            }
                            if good {
                                merges = joined;
                            }
                        }
                    }
                    if let Some(serde_json::Value::Object(sp)) = cfg.get("special_ids") {
                        for (k, v) in sp {
                            special_ids.insert(k.clone(), v.as_u64().map(|x| x as u32));
                        }
                    }
                    if let Some(bos) = cfg.get("bos_token_id").and_then(|v| v.as_u64()) {
                        special_ids
                            .entry("bos".to_string())
                            .or_insert(Some(bos as u32));
                    }
                    if let Some(eos) = cfg.get("eos_token_id").and_then(|v| v.as_u64()) {
                        special_ids
                            .entry("eos".to_string())
                            .or_insert(Some(eos as u32));
                    }
                    if let Some(pad) = cfg.get("pad_token_id").and_then(|v| v.as_u64()) {
                        special_ids
                            .entry("pad".to_string())
                            .or_insert(Some(pad as u32));
                    }
                    if let Some(add_bos) = cfg.get("add_bos_token").and_then(|v| v.as_bool()) {
                        special_ids.insert("add_bos".to_string(), Some(u32::from(add_bos)));
                    }
                    if let Some(tpl) = cfg.get("chat_template").and_then(|v| v.as_str()) {
                        chat_template = Some(tpl.to_string());
                    }
                    if token_type.is_none() {
                        if let Some(serde_json::Value::Object(added)) =
                            cfg.get("added_tokens_decoder")
                        {
                            let mut tt = vec![1i32; tokens.len()];
                            for (id_str, info) in added {
                                if let Ok(idx) = id_str.parse::<usize>() {
                                    if idx < tt.len() {
                                        let is_special = info
                                            .get("special")
                                            .and_then(|v| v.as_bool())
                                            .unwrap_or(false);
                                        tt[idx] = if is_special { 3 } else { 4 };
                                    }
                                }
                            }
                            token_type = Some(tt);
                        } else if let Some(serde_json::Value::Array(added)) =
                            cfg.get("added_tokens")
                        {
                            // A stock HF `tokenizer.json` lists its control tokens as an array of
                            // {id, content, special} objects. Without this branch the extracted-
                            // directory loader learns *no* specials, and a chat template's turn
                            // and channel markers BPE into character confetti on the wire. Map
                            // flagged entries to USER_DEFINED (4), matching how the GGUF path
                            // types Qwen's `think` family: matched under both encode modes and
                            // kept by decode, so rendering splices real ids and the output
                            // splitter still sees the markers as text.
                            let mut tt = vec![1i32; tokens.len()];
                            let special_tt = if pre == "inkling2" { 3 } else { 4 };
                            for info in added {
                                let Some(idx) = info.get("id").and_then(|v| v.as_u64()) else {
                                    continue;
                                };
                                let idx = idx as usize;
                                if idx < tt.len()
                                    && info.get("special").and_then(|v| v.as_bool()) == Some(true)
                                {
                                    tt[idx] = special_tt;
                                }
                            }
                            token_type = Some(tt);
                        }
                    }
                }
            }
        }

        let jinja_path = dir.join("chat_template.jinja");
        if jinja_path.exists() {
            chat_template = Some(std::fs::read_to_string(&jinja_path)?);
        }

        let mut tok = Self::new(tokens, merges, token_type, &pre, special_ids)?;
        tok.chat_template = chat_template;
        Ok(tok)
    }

    /// Write the tokenizer files (`vocab.json`, `merges.txt`, `token_type.json`, `tokenizer.json`,
    /// and `chat_template.jinja` if present) to `out_dir`, matching `strata_tokenizer.py --extract`.
    pub fn extract_to_dir(&self, out_dir: impl AsRef<Path>) -> Result<(), TokenizerError> {
        let out_dir = out_dir.as_ref();
        std::fs::create_dir_all(out_dir)?;

        let vocab_map: serde_json::Map<String, serde_json::Value> = self
            .tokens
            .iter()
            .enumerate()
            .map(|(i, t)| (t.clone(), serde_json::Value::from(i)))
            .collect();
        std::fs::write(
            out_dir.join("vocab.json"),
            serde_json::to_string(&vocab_map)?,
        )?;

        let mut merges_txt = self.merges_list.join("\n");
        merges_txt.push('\n');
        std::fs::write(out_dir.join("merges.txt"), merges_txt)?;

        std::fs::write(
            out_dir.join("token_type.json"),
            serde_json::to_string(&self.token_type)?,
        )?;

        let pats = pre_patterns(&self.pre)?;
        let meta = serde_json::json!({
            "model": "gpt2",
            "pre": self.pre,
            "vocab_size": self.tokens.len(),
            "num_merges": self.merges_list.len(),
            "special_ids": self.special_ids,
            "add_bos_token": self.add_bos_token,
            "pre_pattern": pats.last().copied().unwrap_or(QWEN35_PATTERN),
            "pre_patterns": pats,
        });
        std::fs::write(
            out_dir.join("tokenizer.json"),
            serde_json::to_string_pretty(&meta)? + "\n",
        )?;

        if let Some(tpl) = &self.chat_template {
            std::fs::write(out_dir.join("chat_template.jinja"), tpl)?;
        }
        Ok(())
    }

    /// Number of tokens in the vocabulary.
    pub fn vocab_size(&self) -> usize {
        self.tokens.len()
    }

    /// Look up the token ID for a token string.
    pub fn token_to_id(&self, token: &str) -> Option<u32> {
        self.vocab.get(token).copied()
    }

    /// Look up the token string for a token ID.
    pub fn id_to_token(&self, id: u32) -> Option<&str> {
        self.tokens.get(id as usize).map(String::as_str)
    }

    /// Return all CONTROL (type 3) token strings.
    pub fn control_tokens(&self) -> Vec<&str> {
        self.tokens
            .iter()
            .enumerate()
            .filter_map(|(i, s)| (self.token_type[i] == 3).then_some(s.as_str()))
            .collect()
    }

    /// Return the BOS token ID if configured.
    pub fn bos_token_id(&self) -> Option<u32> {
        self.special_ids.get("bos").copied().flatten()
    }

    /// Return the EOS token ID if configured.
    pub fn eos_token_id(&self) -> Option<u32> {
        self.special_ids.get("eos").copied().flatten()
    }

    /// Create a streaming [`Detokenizer`] for this tokenizer.
    pub fn detokenizer(&self, skip_special: bool) -> Detokenizer<'_> {
        Detokenizer::new(self, skip_special)
    }

    /// Split `text` through the configured pre-tokenizer regex stages.
    pub fn pre_tokenize(&self, text: &str) -> Vec<String> {
        let mut pieces = vec![text.to_string()];
        for rx in &self.stages {
            let mut nxt = Vec::new();
            for p in &pieces {
                let mut pos = 0;
                let mut iter = rx.find_iter(p);
                while let Some(Ok(m)) = iter.next() {
                    if m.start() > pos {
                        nxt.push(p[pos..m.start()].to_string());
                    }
                    if !m.as_str().is_empty() {
                        nxt.push(m.as_str().to_string());
                    }
                    pos = m.end();
                }
                if pos < p.len() {
                    nxt.push(p[pos..].to_string());
                }
            }
            pieces = nxt;
        }
        pieces
    }

    #[inline]
    fn bpe_shard(&self, key: &str) -> &RwLock<BpeCache> {
        let idx = (fnv1a_bytes(key.as_bytes()) as usize) % self.bpe_caches.len();
        &self.bpe_caches[idx]
    }

    #[inline]
    fn segment_shard(&self, key: &str) -> &RwLock<SegmentCache> {
        let idx = (fnv1a_bytes(key.as_bytes()) as usize) % self.segment_caches.len();
        &self.segment_caches[idx]
    }

    #[inline]
    fn merge_rank(&self, a: &str, b: &str) -> Option<usize> {
        if self.has_merges_packed {
            let need = a.len() + 1 + b.len();
            if need <= 256 {
                let mut buf = [0u8; 256];
                buf[..a.len()].copy_from_slice(a.as_bytes());
                buf[a.len()] = 0;
                buf[a.len() + 1..need].copy_from_slice(b.as_bytes());
                // SAFETY: `a` and `b` are valid UTF-8 and `\0` is a valid 1-byte UTF-8 scalar.
                let s = unsafe { std::str::from_utf8_unchecked(&buf[..need]) };
                return self.merges_packed.get(s).copied();
            }
            let mut packed = String::with_capacity(need);
            packed.push_str(a);
            packed.push('\0');
            packed.push_str(b);
            return self.merges_packed.get(packed.as_str()).copied();
        }
        self.merges.get(&(a.to_string(), b.to_string())).copied()
    }

    fn bpe(&self, piece: &str) -> Vec<u32> {
        if piece.is_empty() {
            return Vec::new();
        }
        let mut mapped = String::with_capacity(piece.len() * 2);
        for &b in piece.as_bytes() {
            mapped.push(self.byte_to_char[b as usize]);
        }
        if piece.len() == 1 {
            return self.vocab.get(&mapped).copied().into_iter().collect();
        }
        if self.ignore_merges {
            if let Some(&id) = self.vocab.get(&mapped) {
                return vec![id];
            }
        }
        if let Ok(cache) = self.bpe_shard(&mapped).read() {
            if let Some(hit) = cache.map.get(&mapped) {
                return hit.clone();
            }
        }
        if piece.len() > 64 {
            return self.bpe_heap(piece, mapped);
        }

        let mut starts = [0usize; 65];
        let mut n = 0usize;
        for (off, _) in mapped.char_indices() {
            starts[n] = off;
            n += 1;
        }
        starts[n] = mapped.len();

        while n >= 2 {
            let mut best_rank = usize::MAX;
            let mut best_idx: Option<usize> = None;
            for i in 0..(n - 1) {
                let a = &mapped[starts[i]..starts[i + 1]];
                let b = &mapped[starts[i + 1]..starts[i + 2]];
                if let Some(r) = self.merge_rank(a, b) {
                    if r < best_rank {
                        best_rank = r;
                        best_idx = Some(i);
                    }
                }
            }
            let Some(best) = best_idx else {
                break;
            };
            starts.copy_within((best + 2)..=n, best + 1);
            n -= 1;
        }

        let mut ids = Vec::with_capacity(n);
        for i in 0..n {
            if let Some(&id) = self.vocab.get(&mapped[starts[i]..starts[i + 1]]) {
                ids.push(id);
            }
        }
        if let Ok(mut cache) = self.bpe_shard(&mapped).write() {
            cache.insert(mapped, &ids);
        }
        ids
    }

    fn bpe_heap(&self, piece: &str, mapped: String) -> Vec<u32> {
        let mut span_start = Vec::with_capacity(piece.len());
        let mut span_end = Vec::with_capacity(piece.len());
        for (off, ch) in mapped.char_indices() {
            span_start.push(off);
            span_end.push(off + ch.len_utf8());
        }
        let n = span_start.len();
        let mut dead = vec![false; n];
        let mut prev: Vec<isize> = (0..n).map(|i| i as isize - 1).collect();
        let mut nxt: Vec<usize> = (0..n).map(|i| i + 1).collect();
        if n > 0 {
            nxt[n - 1] = usize::MAX;
        }

        type HeapEntry = Reverse<(usize, usize, usize, usize, usize)>;
        let mut heap: BinaryHeap<HeapEntry> = BinaryHeap::with_capacity(n);
        for i in 0..n.saturating_sub(1) {
            let a = &mapped[span_start[i]..span_end[i]];
            let b = &mapped[span_start[i + 1]..span_end[i + 1]];
            if let Some(r) = self.merge_rank(a, b) {
                heap.push(Reverse((r, i, i + 1, span_end[i], span_end[i + 1])));
            }
        }

        while let Some(Reverse((_, i, j, ei, ej))) = heap.pop() {
            if dead[i] || dead[j] || nxt[i] != j || span_end[i] != ei || span_end[j] != ej {
                continue;
            }
            span_end[i] = span_end[j];
            dead[j] = true;
            let nj = nxt[j];
            nxt[i] = nj;
            let ab = &mapped[span_start[i]..span_end[i]];
            if nj != usize::MAX {
                prev[nj] = i as isize;
                let right = &mapped[span_start[nj]..span_end[nj]];
                if let Some(r) = self.merge_rank(ab, right) {
                    heap.push(Reverse((r, i, nj, span_end[i], span_end[nj])));
                }
            }
            let p = prev[i];
            if p >= 0 {
                let pu = p as usize;
                let left = &mapped[span_start[pu]..span_end[pu]];
                if let Some(r) = self.merge_rank(left, ab) {
                    heap.push(Reverse((r, pu, i, span_end[pu], span_end[i])));
                }
            }
        }

        let mut ids = Vec::new();
        let mut k = 0;
        while k != usize::MAX && k < n {
            if !dead[k] {
                if let Some(&id) = self.vocab.get(&mapped[span_start[k]..span_end[k]]) {
                    ids.push(id);
                }
            }
            k = nxt[k];
        }
        if let Ok(mut cache) = self.bpe_shard(&mapped).write() {
            cache.insert(mapped, &ids);
        }
        ids
    }

    fn encode_chunk_raw(&self, chunk: &str) -> Vec<u32> {
        let mut out = Vec::new();
        if self.stages.len() == 1 {
            let rx = &self.stages[0];
            let mut pos = 0usize;
            let mut iter = rx.find_iter(chunk);
            while let Some(Ok(m)) = iter.next() {
                if m.start() > pos {
                    out.extend(self.bpe(&chunk[pos..m.start()]));
                }
                if !m.as_str().is_empty() {
                    out.extend(self.bpe(m.as_str()));
                }
                pos = m.end();
            }
            if pos < chunk.len() {
                out.extend(self.bpe(&chunk[pos..]));
            }
            return out;
        }
        for piece in self.pre_tokenize(chunk) {
            out.extend(self.bpe(&piece));
        }
        out
    }

    fn encode_chunk(&self, chunk: &str) -> Vec<u32> {
        if chunk.len() < PARALLEL_ENCODE_MIN_BYTES {
            return self.encode_chunk_raw(chunk);
        }
        let subchunks = split_safe_subchunks(chunk, SAFE_SUBCHUNK_TARGET_BYTES);
        if subchunks.len() <= 1 {
            return self.encode_chunk_raw(chunk);
        }
        let nth = std::thread::available_parallelism()
            .map(|p| p.get())
            .unwrap_or(4)
            .min(8)
            .min(subchunks.len());
        if nth <= 1 {
            return self.encode_chunk_raw(chunk);
        }
        let mut results: Vec<Vec<u32>> = vec![Vec::new(); subchunks.len()];
        let next = AtomicUsize::new(0);
        let thread_outs = std::thread::scope(|sc| {
            let handles: Vec<_> = (0..nth)
                .map(|_| {
                    sc.spawn(|| {
                        let mut local = Vec::new();
                        loop {
                            let idx = next.fetch_add(1, Ordering::Relaxed);
                            if idx >= subchunks.len() {
                                break;
                            }
                            local.push((idx, self.encode_chunk_raw(subchunks[idx])));
                        }
                        local
                    })
                })
                .collect();
            handles
                .into_iter()
                .flat_map(|h| h.join().unwrap_or_default())
                .collect::<Vec<_>>()
        });
        for (idx, ids) in thread_outs {
            results[idx] = ids;
        }
        let total_len: usize = results.iter().map(Vec::len).sum();
        let mut out = Vec::with_capacity(total_len);
        for r in results {
            out.extend_from_slice(&r);
        }
        out
    }

    /// Encode `text` into token IDs.
    ///
    /// - `add_special = false`: splits on type-4 (`USER_DEFINED`) tokens (`<think>`, `<tool_call>`, etc.)
    ///   while encoding type-3 (`CONTROL`) tokens (`<|im_start|>`, `<|im_end|>`) as literal text.
    /// - `add_special = true`: splits on both type-4 and type-3 special tokens.
    pub fn encode(&self, text: &str, add_special: bool) -> Vec<u32> {
        self.encode_with_plain(text, add_special, &[])
    }

    /// Encode `text` into token IDs, leaving any special token matches whose start byte offset falls
    /// within one of the `plain` `(start, end)` byte spans to be encoded as ordinary BPE text.
    pub fn encode_with_plain<'a>(
        &self,
        text: &'a str,
        add_special: bool,
        plain: &[(usize, usize)],
    ) -> Vec<u32> {
        if text.is_empty() {
            return Vec::new();
        }
        let matcher = if add_special {
            self.all_special_matcher.as_ref()
        } else {
            self.special_matcher.as_ref()
        };
        let Some(matcher) = matcher else {
            return self.encode_chunk_cached(text);
        };

        enum Part<'a> {
            Special(u32),
            Cached(Arc<[u32]>),
            Miss {
                slice: &'a str,
                subchunks: Vec<&'a str>,
            },
        }

        let in_plain = |start: usize| -> bool {
            if plain.is_empty() {
                return false;
            }
            // `unmark_think_literals` produces sorted spans; binary search when monotonic, else linear.
            if plain.windows(2).all(|w| w[0].0 <= w[1].0) {
                let p = plain.partition_point(|&(a, _)| a <= start);
                p > 0 && start < plain[p - 1].1
            } else {
                plain.iter().any(|&(a, b)| a <= start && start < b)
            }
        };

        let mut parts: Vec<Part<'_>> = Vec::new();
        let mut miss_tasks: Vec<&str> = Vec::new();
        let mut miss_bytes = 0usize;
        let mut pos = 0usize;

        let push_plain = |seg: &'a str,
                          parts: &mut Vec<Part<'a>>,
                          miss_tasks: &mut Vec<&'a str>,
                          miss_bytes: &mut usize| {
            if seg.is_empty() {
                return;
            }
            if seg.len() >= SEGMENT_CACHE_MIN_LEN && seg.len() <= SEGMENT_CACHE_MAX_LEN {
                if let Ok(cache) = self.segment_shard(seg).read() {
                    if let Some(hit) = cache.map.get(seg) {
                        parts.push(Part::Cached(Arc::clone(hit)));
                        return;
                    }
                }
            }
            let subchunks = if seg.len() >= PARALLEL_ENCODE_MIN_BYTES {
                split_safe_subchunks(seg, SAFE_SUBCHUNK_TARGET_BYTES)
            } else {
                vec![seg]
            };
            *miss_bytes += seg.len();
            miss_tasks.extend_from_slice(&subchunks);
            parts.push(Part::Miss {
                slice: seg,
                subchunks,
            });
        };

        for m in matcher.ac.find_iter(text) {
            if in_plain(m.start()) {
                continue;
            }
            if m.start() > pos {
                push_plain(
                    &text[pos..m.start()],
                    &mut parts,
                    &mut miss_tasks,
                    &mut miss_bytes,
                );
            }
            parts.push(Part::Special(matcher.ids[m.pattern().as_usize()]));
            pos = m.end();
        }
        if pos < text.len() {
            push_plain(&text[pos..], &mut parts, &mut miss_tasks, &mut miss_bytes);
        }

        if miss_tasks.is_empty() {
            let total_len: usize = parts
                .iter()
                .map(|p| match p {
                    Part::Special(_) => 1,
                    Part::Cached(ids) => ids.len(),
                    Part::Miss { .. } => 0,
                })
                .sum();
            let mut out = Vec::with_capacity(total_len);
            for p in parts {
                match p {
                    Part::Special(id) => out.push(id),
                    Part::Cached(ids) => out.extend_from_slice(&ids),
                    Part::Miss { .. } => {}
                }
            }
            return out;
        }

        let mut task_out: Vec<Vec<u32>> = vec![Vec::new(); miss_tasks.len()];
        let nth = if miss_bytes >= PARALLEL_ENCODE_MIN_BYTES && miss_tasks.len() > 1 {
            std::thread::available_parallelism()
                .map(|p| p.get())
                .unwrap_or(4)
                .min(8)
                .min(miss_tasks.len())
        } else {
            1
        };
        if nth > 1 {
            let next = AtomicUsize::new(0);
            let done = std::thread::scope(|sc| {
                let handles: Vec<_> = (0..nth)
                    .map(|_| {
                        sc.spawn(|| {
                            let mut local = Vec::new();
                            loop {
                                let idx = next.fetch_add(1, Ordering::Relaxed);
                                if idx >= miss_tasks.len() {
                                    break;
                                }
                                local.push((idx, self.encode_chunk_raw(miss_tasks[idx])));
                            }
                            local
                        })
                    })
                    .collect();
                handles
                    .into_iter()
                    .flat_map(|h| h.join().unwrap_or_default())
                    .collect::<Vec<_>>()
            });
            for (idx, ids) in done {
                task_out[idx] = ids;
            }
        } else {
            for (idx, &slice) in miss_tasks.iter().enumerate() {
                task_out[idx] = self.encode_chunk_raw(slice);
            }
        }

        let mut task_cursor = 0usize;
        let mut out = Vec::with_capacity(text.len() / 3 + 16);
        for p in parts {
            match p {
                Part::Special(id) => out.push(id),
                Part::Cached(ids) => out.extend_from_slice(&ids),
                Part::Miss { slice, subchunks } => {
                    let count = subchunks.len();
                    let start_out = out.len();
                    for ids in &task_out[task_cursor..task_cursor + count] {
                        out.extend_from_slice(ids);
                    }
                    task_cursor += count;
                    if slice.len() >= SEGMENT_CACHE_MIN_LEN && slice.len() <= SEGMENT_CACHE_MAX_LEN
                    {
                        let arc: Arc<[u32]> = Arc::from(&out[start_out..]);
                        if let Ok(mut cache) = self.segment_shard(slice).write() {
                            cache.insert(slice.to_string(), arc);
                        }
                    }
                }
            }
        }
        out
    }

    fn encode_chunk_cached(&self, text: &str) -> Vec<u32> {
        if text.len() >= SEGMENT_CACHE_MIN_LEN && text.len() <= SEGMENT_CACHE_MAX_LEN {
            if let Ok(cache) = self.segment_shard(text).read() {
                if let Some(hit) = cache.map.get(text) {
                    return hit.to_vec();
                }
            }
        }
        let ids = self.encode_chunk(text);
        if text.len() >= SEGMENT_CACHE_MIN_LEN && text.len() <= SEGMENT_CACHE_MAX_LEN {
            let arc: Arc<[u32]> = Arc::from(ids.as_slice());
            if let Ok(mut cache) = self.segment_shard(text).write() {
                cache.insert(text.to_string(), arc);
            }
        }
        ids
    }

    /// Return the raw UTF-8 byte fragment represented by a single token ID.
    pub fn token_bytes(&self, tid: u32) -> &[u8] {
        self.token_raw_bytes
            .get(tid as usize)
            .map(Vec::as_slice)
            .unwrap_or(&[])
    }

    /// Decode a sequence of token IDs into a UTF-8 string (replacing invalid UTF-8 sequences with U+FFFD).
    ///
    /// When `skip_special` is `true`, control tokens (`token_type == 3`) are omitted.
    pub fn decode(&self, ids: &[u32], skip_special: bool) -> String {
        let mut raw = Vec::new();
        for &id in ids {
            if skip_special && self.token_type.get(id as usize).copied() == Some(3) {
                continue;
            }
            raw.extend_from_slice(self.token_bytes(id));
        }
        String::from_utf8_lossy(&raw).into_owned()
    }
}

/// Incremental UTF-8 detokenizer that buffers incomplete multi-byte UTF-8 sequences across tokens.
///
/// Matches Python's `codecs.getincrementaldecoder("utf-8")(errors="replace")` and `serve/test_detok.py`.
pub struct Detokenizer<'a> {
    tokenizer: &'a Tokenizer,
    skip_special: bool,
    pending: Vec<u8>,
}

impl<'a> Detokenizer<'a> {
    pub fn new(tokenizer: &'a Tokenizer, skip_special: bool) -> Self {
        Self {
            tokenizer,
            skip_special,
            pending: Vec::with_capacity(8),
        }
    }

    /// Push a single token ID and return any newly completed UTF-8 text.
    pub fn push(&mut self, token_id: u32) -> String {
        if self.skip_special && self.tokenizer.token_type.get(token_id as usize).copied() == Some(3)
        {
            return String::new();
        }
        self.push_bytes(self.tokenizer.token_bytes(token_id))
    }

    /// Push a slice of token IDs and return any newly completed UTF-8 text.
    pub fn push_tokens(&mut self, token_ids: &[u32]) -> String {
        let mut out = String::new();
        for &id in token_ids {
            out.push_str(&self.push(id));
        }
        out
    }

    /// Push raw token bytes and decode complete UTF-8 characters, holding only trailing incomplete
    /// multi-byte UTF-8 sequences (1–3 bytes) for the next call.
    pub fn push_bytes(&mut self, bytes: &[u8]) -> String {
        if bytes.is_empty() {
            return String::new();
        }
        self.pending.extend_from_slice(bytes);
        self.drain_ready(false)
    }

    /// Flush any remaining incomplete UTF-8 bytes at end of stream (emitting `U+FFFD` if incomplete).
    pub fn finish(&mut self) -> String {
        self.drain_ready(true)
    }

    fn drain_ready(&mut self, final_flush: bool) -> String {
        let mut out = String::new();
        while !self.pending.is_empty() {
            match std::str::from_utf8(&self.pending) {
                Ok(valid) => {
                    out.push_str(valid);
                    self.pending.clear();
                    break;
                }
                Err(err) => {
                    let valid_up_to = err.valid_up_to();
                    if valid_up_to > 0 {
                        let valid_str = std::str::from_utf8(&self.pending[..valid_up_to]).unwrap();
                        out.push_str(valid_str);
                        self.pending.drain(..valid_up_to);
                    }
                    match err.error_len() {
                        Some(invalid_len) => {
                            out.push(char::REPLACEMENT_CHARACTER);
                            self.pending.drain(..invalid_len);
                        }
                        None => {
                            if final_flush {
                                out.push(char::REPLACEMENT_CHARACTER);
                                self.pending.clear();
                            }
                            break;
                        }
                    }
                }
            }
        }
        out
    }
}

// ---------------------------------------------------------------------------
// Minimal GGUF v2/v3 metadata reader for tokenizer fields
// ---------------------------------------------------------------------------

fn read_u8<R: Read>(r: &mut R) -> std::io::Result<u8> {
    let mut b = [0u8; 1];
    r.read_exact(&mut b)?;
    Ok(b[0])
}

fn read_u32<R: Read>(r: &mut R) -> std::io::Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn read_i32<R: Read>(r: &mut R) -> std::io::Result<i32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(i32::from_le_bytes(b))
}

fn read_u64<R: Read>(r: &mut R) -> std::io::Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

/// Longest metadata string and largest metadata array accepted (the array limit is talus-gguf's). Length fields come from
/// the file: nothing is allocated from one before the bytes are there, and arrays nest only so far.
const MAX_GGUF_STRING: u64 = 1 << 28;
const MAX_GGUF_ARRAY: u64 = 1 << 24;
const MAX_GGUF_NESTING: u32 = 3;
/// Initial capacity of an array read from a file; a true large array grows normally.
const GGUF_ARRAY_PREALLOC: usize = 1 << 16;

fn read_gguf_string<R: Read>(r: &mut R) -> Result<String, TokenizerError> {
    let len = read_u64(r)?;
    if len > MAX_GGUF_STRING {
        return Err(TokenizerError::InvalidGguf(format!(
            "metadata string of {len} bytes (at most {MAX_GGUF_STRING})"
        )));
    }
    let mut buf = Vec::new();
    r.take(len).read_to_end(&mut buf)?;
    if buf.len() as u64 != len {
        return Err(TokenizerError::InvalidGguf(format!(
            "metadata string of {len} bytes is cut short at {}",
            buf.len()
        )));
    }
    Ok(String::from_utf8_lossy(&buf).into_owned())
}

fn read_gguf_array_len<R: Read>(r: &mut R) -> Result<usize, TokenizerError> {
    let count = read_u64(r)?;
    if count > MAX_GGUF_ARRAY {
        return Err(TokenizerError::InvalidGguf(format!(
            "metadata array of {count} items (at most {MAX_GGUF_ARRAY})"
        )));
    }
    Ok(count as usize)
}

fn skip_gguf_value<R: Read>(r: &mut R, vtype: u32) -> Result<(), TokenizerError> {
    skip_gguf_value_at(r, vtype, 0)
}

fn skip_gguf_value_at<R: Read>(r: &mut R, vtype: u32, depth: u32) -> Result<(), TokenizerError> {
    let fixed_size = match vtype {
        0 | 1 | 7 => Some(1usize),
        2 | 3 => Some(2usize),
        4..=6 => Some(4usize),
        10..=12 => Some(8usize),
        _ => None,
    };
    if let Some(sz) = fixed_size {
        let mut buf = [0u8; 8];
        r.read_exact(&mut buf[..sz])?;
        return Ok(());
    }
    match vtype {
        8 => {
            let len = read_u64(r)?;
            std::io::copy(&mut r.take(len), &mut std::io::sink())?;
            Ok(())
        }
        9 => {
            if depth >= MAX_GGUF_NESTING {
                return Err(TokenizerError::InvalidGguf(format!(
                    "metadata arrays nested deeper than {MAX_GGUF_NESTING}"
                )));
            }
            let elem_type = read_u32(r)?;
            let count = read_gguf_array_len(r)? as u64;
            let elem_fixed = match elem_type {
                0 | 1 | 7 => Some(1u64),
                2 | 3 => Some(2u64),
                4..=6 => Some(4u64),
                10..=12 => Some(8u64),
                _ => None,
            };
            if let Some(esz) = elem_fixed {
                std::io::copy(&mut r.take(count * esz), &mut std::io::sink())?;
            } else {
                for _ in 0..count {
                    skip_gguf_value_at(r, elem_type, depth + 1)?;
                }
            }
            Ok(())
        }
        other => Err(TokenizerError::InvalidGguf(format!(
            "unknown GGUF value type {other}"
        ))),
    }
}

fn read_gguf_string_array<R: Read>(r: &mut R) -> Result<Vec<String>, TokenizerError> {
    let elem_type = read_u32(r)?;
    let count = read_gguf_array_len(r)?;
    if elem_type != 8 {
        return Err(TokenizerError::InvalidGguf(format!(
            "expected string array (type 8), got {elem_type}"
        )));
    }
    let mut out = Vec::with_capacity(count.min(GGUF_ARRAY_PREALLOC));
    for _ in 0..count {
        out.push(read_gguf_string(r)?);
    }
    Ok(out)
}

fn read_gguf_i32_array<R: Read>(r: &mut R) -> Result<Vec<i32>, TokenizerError> {
    let elem_type = read_u32(r)?;
    let count = read_gguf_array_len(r)?;
    let mut out = Vec::with_capacity(count.min(GGUF_ARRAY_PREALLOC));
    match elem_type {
        4 => {
            for _ in 0..count {
                out.push(read_u32(r)? as i32);
            }
        }
        5 => {
            for _ in 0..count {
                out.push(read_i32(r)?);
            }
        }
        other => {
            return Err(TokenizerError::InvalidGguf(format!(
                "expected i32/u32 array (4 or 5), got {other}"
            )));
        }
    }
    Ok(out)
}

fn read_gguf_u32_scalar<R: Read>(r: &mut R, vtype: u32) -> Result<u32, TokenizerError> {
    match vtype {
        0 => Ok(read_u8(r)? as u32),
        4 => Ok(read_u32(r)?),
        5 => Ok(read_i32(r)? as u32),
        10 => Ok(read_u64(r)? as u32),
        other => Err(TokenizerError::InvalidGguf(format!(
            "expected integer scalar, got type {other}"
        ))),
    }
}

/// Read [`GgufTokenizerMetadata`] from a GGUF v2/v3 stream.
pub fn read_gguf_tokenizer_metadata<R: Read>(
    r: &mut R,
) -> Result<GgufTokenizerMetadata, TokenizerError> {
    let mut magic = [0u8; 4];
    r.read_exact(&mut magic)?;
    if &magic != b"GGUF" {
        return Err(TokenizerError::InvalidGguf(format!(
            "bad GGUF magic: {magic:?}"
        )));
    }
    let version = read_u32(r)?;
    if !(2..=3).contains(&version) {
        return Err(TokenizerError::InvalidGguf(format!(
            "unsupported GGUF version: {version}"
        )));
    }
    let _n_tensors = read_u64(r)?;
    let n_kv = read_u64(r)?;

    let mut meta = GgufTokenizerMetadata::default();
    for _ in 0..n_kv {
        let key = read_gguf_string(r)?;
        let vtype = read_u32(r)?;
        match key.as_str() {
            "tokenizer.ggml.tokens" if vtype == 9 => {
                meta.tokens = read_gguf_string_array(r)?;
            }
            "tokenizer.ggml.merges" if vtype == 9 => {
                meta.merges = read_gguf_string_array(r)?;
            }
            "tokenizer.ggml.token_type" if vtype == 9 => {
                meta.token_type = Some(read_gguf_i32_array(r)?);
            }
            "tokenizer.ggml.pre" if vtype == 8 => {
                meta.pre = Some(read_gguf_string(r)?);
            }
            "tokenizer.ggml.bos_token_id" => {
                meta.bos_token_id = Some(read_gguf_u32_scalar(r, vtype)?);
            }
            "tokenizer.ggml.eos_token_id" => {
                meta.eos_token_id = Some(read_gguf_u32_scalar(r, vtype)?);
            }
            "tokenizer.ggml.padding_token_id" => {
                meta.pad_token_id = Some(read_gguf_u32_scalar(r, vtype)?);
            }
            "tokenizer.ggml.add_bos_token" if vtype == 7 => {
                meta.add_bos_token = Some(read_u8(r)? != 0);
            }
            "tokenizer.chat_template" if vtype == 8 => {
                meta.chat_template = Some(read_gguf_string(r)?);
            }
            _ => {
                skip_gguf_value(r, vtype)?;
            }
        }
    }
    Ok(meta)
}

#[cfg(test)]
mod bpe_cache_tests {
    use super::*;

    fn tok() -> Tokenizer {
        let (b2u, _) = bytes_to_unicode();
        let mut tokens: Vec<String> = b2u.iter().map(|c| c.to_string()).collect();
        tokens.push("ab".to_string());
        let mut special = HashMap::new();
        special.insert("eos".to_string(), None);
        Tokenizer::new(tokens, vec!["a b".to_string()], None, "qwen35", special).unwrap()
    }

    fn word(mut i: usize) -> String {
        let mut w = String::from("ab");
        for _ in 0..8 {
            w.push(char::from(b'a' + (i % 26) as u8));
            i /= 26;
        }
        w
    }

    /// The cache stays within the limit, and encodings are the same after the cache has been cleared.
    #[test]
    fn stays_bounded_and_clearing_changes_nothing() {
        let t = tok();
        let probe = "abcab abab hello ab";
        let before = t.encode(probe, false);
        let n = BPE_CACHE_SHARD_MAX_BYTES / (10 + 40 + BPE_CACHE_ENTRY_OVERHEAD) + 1000;
        let mut c = t.bpe_caches[0].write().unwrap();
        for i in 0..n {
            c.insert(word(i), &[0; 10]);
            assert!(c.bytes <= BPE_CACHE_SHARD_MAX_BYTES);
        }
        assert!(c.map.len() < n, "it cleared at least once");
        drop(c);
        assert_eq!(t.encode(probe, false), before);
        let fresh = tok();
        assert_eq!(fresh.encode(probe, false), before);
    }

    #[test]
    fn real_encoding_goes_through_the_limit() {
        let t = tok();
        let text = (0..2000).map(word).collect::<Vec<_>>().join(" ");
        let first = t.encode(&text, false);
        let total_bpe_bytes: usize = t.bpe_caches.iter().map(|s| s.read().unwrap().bytes).sum();
        assert!(total_bpe_bytes > 0);
        assert_eq!(t.encode(&text, false), first, "cached");
        assert_eq!(tok().encode(&text, false), first, "uncached");
    }

    #[test]
    fn parallel_chunk_and_segment_cache_match_sequential() {
        for pre in ["qwen35", "qwen2", "laguna", "glm4", "gpt2"] {
            let (b2u, _) = bytes_to_unicode();
            let mut tokens: Vec<String> = b2u.iter().map(|c| c.to_string()).collect();
            let merges = vec![
                "t h".to_string(),
                "h e".to_string(),
                "th e".to_string(),
                "a b".to_string(),
                "1 2".to_string(),
            ];
            for m in &merges {
                tokens.push(m.replace(' ', ""));
            }
            let im_start_id = tokens.len() as u32;
            tokens.push("<|im_start|>".to_string());
            let im_end_id = tokens.len() as u32;
            tokens.push("<|im_end|>".to_string());
            let mut tt = vec![1i32; tokens.len()];
            tt[im_start_id as usize] = 3;
            tt[im_end_id as usize] = 3;
            let t = Tokenizer::new(tokens, merges, Some(tt), pre, HashMap::new()).unwrap();

            let block =
                "def test_fn_12(x):\n    the quick brown abab 1234\n\nNext line\n  indented\n";
            let long_plain = block.repeat(600); // > 40 KiB, triggers split_safe_subchunks + parallel encode
            let seq = t.encode_chunk_raw(&long_plain);
            let par = t.encode(&long_plain, false);
            assert_eq!(par, seq, "pre={pre} parallel plain encode mismatch");

            let chat = format!(
                "<|im_start|>user\n{long_plain}<|im_end|>\n<|im_start|>assistant\n{long_plain}<|im_end|>\n"
            );
            let chat_ids_1 = t.encode(&chat, true);
            let chat_ids_2 = t.encode(&chat, true); // hits SegmentCache
            assert_eq!(chat_ids_1, chat_ids_2);
            let mut want = Vec::new();
            want.push(im_start_id);
            want.extend(t.encode_chunk_raw(&format!("user\n{long_plain}")));
            want.push(im_end_id);
            want.extend(t.encode_chunk_raw("\n"));
            want.push(im_start_id);
            want.extend(t.encode_chunk_raw(&format!("assistant\n{long_plain}")));
            want.push(im_end_id);
            want.extend(t.encode_chunk_raw("\n"));
            assert_eq!(chat_ids_1, want, "pre={pre} chat segment cache mismatch");
        }
    }

    #[test]
    fn bpe_heap_matches_across_long_piece() {
        let (b2u, _) = bytes_to_unicode();
        let mut tokens: Vec<String> = b2u.iter().map(|c| c.to_string()).collect();
        tokens.push("ab".to_string());
        tokens.push("abab".to_string());
        let t = Tokenizer::new(
            tokens,
            vec!["a b".to_string(), "ab ab".to_string()],
            None,
            "qwen35",
            HashMap::new(),
        )
        .unwrap();
        let long_word = "ababab".repeat(30); // > 64 bytes -> bpe_heap
        let ids = t.encode(&long_word, false);
        let abab_id = t.token_to_id("abab").unwrap();
        assert_eq!(ids.len(), 45);
        assert!(ids.iter().all(|&id| id == abab_id));
    }

    #[test]
    fn a_huge_entry_is_not_cached() {
        let mut c = BpeCache::default();
        c.insert("x".repeat(BPE_CACHE_MAX_BYTES + 1), &[1]);
        assert!(c.map.is_empty());
        assert_eq!(c.bytes, 0);
    }

    #[test]
    fn qwen4_pre_tokenizer_uses_ignore_merges_and_qwen35_split() {
        let (b2u, _) = bytes_to_unicode();
        let mut tokens: Vec<String> = b2u.iter().map(|c| c.to_string()).collect();
        tokens.push("he".to_string());
        tokens.push("ll".to_string());
        tokens.push("hello".to_string());
        let merges = vec!["h e".to_string(), "l l".to_string()];
        let t35 = Tokenizer::new(
            tokens.clone(),
            merges.clone(),
            None,
            "qwen35",
            HashMap::new(),
        )
        .unwrap();
        let t4 = Tokenizer::new(tokens, merges, None, "qwen4", HashMap::new()).unwrap();
        assert!(!t35.ignore_merges);
        assert!(t4.ignore_merges);
        let he_id = t35.token_to_id("he").unwrap();
        let ll_id = t35.token_to_id("ll").unwrap();
        let o_id = t35.token_to_id("o").unwrap();
        let hello_id = t4.token_to_id("hello").unwrap();
        assert_eq!(t35.encode("hello", false), vec![he_id, ll_id, o_id]);
        assert_eq!(t4.encode("hello", false), vec![hello_id]);
    }

    #[test]
    fn tekken_num3_pre_tokenizer_and_real_nemochonk_gguf() {
        let pats = pre_patterns("tekken-num3").unwrap();
        assert_eq!(pats.len(), 1);
        assert!(pre_ignores_merges("tekken-num3"));
        assert!(pre_ignores_merges("tekken"));

        let p = Path::new("/home/jlo/hf/loom-fun/NemoChonk-Nano-95B-A7B-Preview-GGUF/NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE.gguf");
        if !p.exists() {
            return;
        }
        let tok = Tokenizer::from_gguf(p).expect("load Tekken tokenizer from real NemoChonk GGUF");
        assert_eq!(tok.vocab_size(), 262144);
        assert_eq!(tok.bos_token_id(), Some(1));
        assert_eq!(tok.eos_token_id(), Some(2));
        assert!(tok.ignore_merges);

        let tpl_src = tok
            .chat_template
            .as_deref()
            .expect("embedded NemoChonk chat template");
        let tpl = crate::ChatTemplate::from_str(tpl_src).expect("parse NemoChonk template");
        assert!(tpl.nemochonk_dialect);

        let msgs = vec![serde_json::json!({"role": "user", "content": "What is 17 * 23?"})];
        let mut kw = serde_json::Map::new();
        kw.insert("bos_token".into(), serde_json::Value::String("<s>".into()));
        kw.insert("eos_token".into(), serde_json::Value::String("</s>".into()));
        kw.insert(
            "reasoning_effort".into(),
            serde_json::Value::String("low".into()),
        );
        let rendered = tpl
            .render(&msgs, None, true, Some(&kw))
            .expect("render NemoChonk chat prompt");
        assert!(rendered.starts_with("<s>[MODEL_SETTINGS]"));
        assert!(rendered.contains("[INST]What is 17 * 23?[/INST]"));

        let ids = tok.encode(&rendered, true);
        assert_eq!(ids[0], 1); // <s>
        assert_eq!(ids[1], 36); // [MODEL_SETTINGS]
        assert!(ids.contains(&3)); // [INST]
        assert_eq!(*ids.last().unwrap(), 4); // [/INST]
    }
}

#[cfg(test)]
mod gguf_reader_tests {
    use super::*;

    fn header(n_kv: u64) -> Vec<u8> {
        let mut b = b"GGUF".to_vec();
        b.extend(3u32.to_le_bytes());
        b.extend(0u64.to_le_bytes());
        b.extend(n_kv.to_le_bytes());
        b
    }

    fn key(b: &mut Vec<u8>, k: &str, vtype: u32) {
        b.extend((k.len() as u64).to_le_bytes());
        b.extend(k.as_bytes());
        b.extend(vtype.to_le_bytes());
    }

    fn read(b: &[u8]) -> Result<GgufTokenizerMetadata, TokenizerError> {
        read_gguf_tokenizer_metadata(&mut Cursor::new(b))
    }

    // Found by rust/fuzz tok_gguf: each of these aborted the process before any error could be reported.
    #[test]
    fn huge_key_length_is_an_error() {
        let mut b = header(1);
        b.extend(u64::MAX.to_le_bytes());
        assert!(read(&b).is_err());
        let mut b = header(1);
        b.extend((MAX_GGUF_STRING).to_le_bytes());
        b.extend(b"short");
        assert!(read(&b).is_err(), "a length past the end of the file");
    }

    #[test]
    fn huge_array_counts_are_errors() {
        for (k, elem) in [
            ("tokenizer.ggml.tokens", 8u32),
            ("tokenizer.ggml.token_type", 5),
            ("x", 0),
            ("x", 8),
        ] {
            for count in [u64::MAX, u64::MAX / 4 + 2, 1u64 << 60, MAX_GGUF_ARRAY + 1] {
                let mut b = header(1);
                key(&mut b, k, 9);
                b.extend(elem.to_le_bytes());
                b.extend(count.to_le_bytes());
                assert!(read(&b).is_err(), "{k} elem {elem} count {count}");
            }
        }
    }

    #[test]
    fn endlessly_nested_arrays_are_an_error() {
        let mut b = header(1);
        key(&mut b, "x", 9);
        for _ in 0..200_000 {
            b.extend(9u32.to_le_bytes());
            b.extend(1u64.to_le_bytes());
        }
        assert!(read(&b).is_err());
    }

    #[test]
    fn real_shapes_still_read() {
        let mut b = header(3);
        key(&mut b, "tokenizer.ggml.tokens", 9);
        b.extend(8u32.to_le_bytes());
        b.extend(2u64.to_le_bytes());
        for t in ["a", "b"] {
            b.extend((t.len() as u64).to_le_bytes());
            b.extend(t.as_bytes());
        }
        key(&mut b, "nested", 9);
        b.extend(9u32.to_le_bytes());
        b.extend(1u64.to_le_bytes());
        b.extend(5u32.to_le_bytes());
        b.extend(1u64.to_le_bytes());
        b.extend(7i32.to_le_bytes());
        key(&mut b, "tokenizer.chat_template", 8);
        b.extend(3u64.to_le_bytes());
        b.extend(b"{{}");
        let m = read(&b).unwrap();
        assert_eq!(m.tokens, ["a", "b"]);
        assert_eq!(m.chat_template.as_deref(), Some("{{}"));
    }
}

#[cfg(test)]
mod gemma_pre_tests {
    use super::*;

    #[test]
    fn gemma_spaces_attach_forward_and_segments_survive() {
        let tok = Tokenizer::new(
            vec!["a".to_string(), "b".to_string()],
            Vec::new(),
            None,
            "gemma",
            std::collections::HashMap::new(),
        )
        .unwrap();
        // The GPT-2-family patterns cut ' systemd' loose from its space and strand
        // a stand-alone piece; gemma4's training contract keeps it fused.
        let segs = tok.pre_tokenize("Explain systemd timers briefly.");
        assert_eq!(segs, vec!["Explain", " systemd", " timers", " briefly."]);
        // Newlines and punctuation stay inside segments; a run of 2+ spaces forms
        // its own piece and the next word starts clean — HF Split(" ") with
        // MergedWithPrevious emits e.g. ['a', '  ', 'b'] for "a  b" (verified
        // against `tokenizers` on gemma-4's tokenizer.json).
        assert_eq!(tok.pre_tokenize("a\nb  c"), vec!["a\nb", "  ", "c"]);
    }
}

#[cfg(test)]
mod live_dir_discriminator {
    use super::*;
    #[test]
    fn real_gemma4_dir_segments_with_fused_spaces() {
        let dir = "/home/jlo/hf/google/gemma-4-26B-A4B-it";
        if !std::path::Path::new(dir).exists() {
            return;
        }
        let tok = Tokenizer::from_dir(dir).unwrap();
        let segs = tok.pre_tokenize("Explain systemd timers briefly.");
        println!("pre field behavior; segs = {segs:?}");
        assert_eq!(segs, vec!["Explain", " systemd", " timers", " briefly."]);
        // Full encode must equal the HF `tokenizers` oracle exactly:
        // ['Explain', ' system', 'd', ' timers', ' briefly', '.']
        let ids = tok.encode("Explain systemd timers briefly.", false);
        assert_eq!(
            ids,
            vec![155_122u32, 1_458, 236_753, 114_839, 21_485, 236_761]
        );
        // and the sentencepiece space must detokenize back to U+0020, not U+2581
        assert_eq!(tok.decode(&ids, false), "Explain systemd timers briefly.");
    }

    #[test]
    fn real_neutrino2_dir_loads_tokenizer_and_template() {
        let dir = "/home/jlo/hf/FermionResearch/Neutrino-2";
        if !std::path::Path::new(dir).exists() {
            return;
        }
        let tok = Tokenizer::from_dir(dir).expect("load Neutrino-2 tokenizer.json dir");
        assert_eq!(tok.tokens.len(), 200_058);
        assert_eq!(tok.special_ids.get("eos").copied().flatten(), Some(200_006));
        assert!(tok.chat_template.is_some());
        let text = "<|message_user|><|content_text|>Hello, world! 2 + 2 = 4<|end_message|>";
        let ids = tok.encode(text, true);
        assert_eq!(ids[0], 200_000); // <|message_user|>
        assert_eq!(ids[1], 200_004); // <|content_text|>
        assert_eq!(*ids.last().unwrap(), 200_010); // <|end_message|>
        assert_eq!(tok.decode(&ids, false), text);
        assert_eq!(tok.decode(&ids, true), "Hello, world! 2 + 2 = 4");
        // Verify chat_template.jinja compiles cleanly via ChatTemplate.
        let tpl = crate::ChatTemplate::from_str(tok.chat_template.as_deref().unwrap())
            .expect("compile Neutrino-2 chat_template.jinja");
        let rendered = tpl
            .render(
                &[serde_json::json!({"role": "user", "content": "Hi"})],
                None,
                true,
                None,
            )
            .expect("render Neutrino-2 template");
        assert!(rendered.contains("Neutrino-2"));
        assert!(rendered.contains("<|message_user|><|content_text|>Hi<|end_message|>"));
    }
}
