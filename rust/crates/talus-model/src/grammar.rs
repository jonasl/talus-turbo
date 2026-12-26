//! Shared grammar-constrained decoding (`response_format: json_schema`, E6).
//!
//! Moved from `talus-cli/src/grammar.rs` into `talus-model` so `qwen35`, `nemochonk`,
//! `gemma4`, and future engines can share `GrammarCtx` and `pick` without depending on `talus-cli`.

use std::path::Path;
use std::sync::Arc;
use std::time::Instant;
use talus_text::json_grammar::{self, mask_has, Grammar, Matcher, Vocab};

/// Compiled schemas kept per process (each also memoises its masks).
const CACHE: usize = 8;
/// Default approximate byte cap across compiled schemas + memoized bitmasks.
pub const DEFAULT_GRAMMAR_CACHE_BYTES: usize = 128 << 20;

struct CachedGrammar {
    schema: String,
    grammar: Arc<Grammar>,
    /// Cached byte footprint recorded at insertion (plus schema text length).
    bytes: usize,
}

pub struct GrammarCtx {
    vocab: Arc<Vocab>,
    cache: Vec<CachedGrammar>,
    max_bytes: usize,
}

impl GrammarCtx {
    /// Builds the vocabulary table from the model's tokenizer: ordinary tokens only (control and
    /// user-defined tokens such as `<think>` never appear inside JSON); `eos` are allowed once the
    /// value is complete.
    pub fn load(model: &Path, n_vocab: usize, eos: &[i32]) -> Result<Self, String> {
        let t0 = Instant::now();
        let tok = if model.is_dir() {
            talus_text::Tokenizer::from_dir(model)
        } else if model.extension().and_then(|s| s.to_str()) == Some("weights") {
            let dir = model.parent().unwrap_or(model);
            talus_text::Tokenizer::from_dir(dir)
        } else {
            talus_text::Tokenizer::from_gguf(model)
        }
        .map_err(|e| format!("json_schema: cannot load the tokenizer: {e}"))?;
        let eos: Vec<u32> = eos.iter().filter(|&&e| e >= 0).map(|&e| e as u32).collect();
        let n_tok = tok.tokens.len();
        let vocab = Vocab::new(
            n_vocab,
            |id| {
                let i = id as usize;
                (i < n_tok && tok.token_type.get(i).copied() == Some(1))
                    .then(|| tok.token_bytes(id).to_vec())
            },
            &eos,
        );
        eprintln!(
            "talus-serve: json_schema vocabulary ready ({n_tok} tokens) in {:.0} ms",
            t0.elapsed().as_secs_f64() * 1000.0
        );
        Ok(Self {
            vocab: Arc::new(vocab),
            cache: Vec::new(),
            max_bytes: DEFAULT_GRAMMAR_CACHE_BYTES,
        })
    }

    /// Number of compiled schemas currently cached.
    pub fn entries(&self) -> usize {
        self.cache.len()
    }

    /// Approximate resident bytes across cached schemas and their memoized bitmasks.
    pub fn approx_bytes(&self) -> usize {
        self.cache
            .iter()
            .map(|e| e.schema.len().saturating_add(e.grammar.approx_bytes()))
            .sum()
    }

    /// Drops every compiled schema (retaining the shared vocabulary trie) and returns bytes freed.
    pub fn clear(&mut self) -> usize {
        let freed = self.approx_bytes();
        self.cache.clear();
        freed
    }

    /// Evicts least-recently-used compiled schemas until at least `target_bytes` are reclaimed
    /// (`0` = clear all). Returns approximate bytes freed.
    pub fn reclaim_bytes(&mut self, target_bytes: usize) -> usize {
        if target_bytes == 0 {
            return self.clear();
        }
        let mut freed = 0usize;
        while !self.cache.is_empty() && freed < target_bytes {
            let old = self.cache.remove(0);
            freed =
                freed.saturating_add(old.schema.len().saturating_add(old.grammar.approx_bytes()));
        }
        freed
    }

    /// A fresh matcher for `schema` (compiled once per distinct schema text, LRU-cached by count
    /// and approximate byte budget).
    pub fn matcher(&mut self, schema: &str) -> Result<Matcher, String> {
        let g = match self.cache.iter().position(|e| e.schema == schema) {
            Some(i) => {
                // Move hit to back (MRU).
                let mut entry = self.cache.remove(i);
                entry.bytes = entry
                    .schema
                    .len()
                    .saturating_add(entry.grammar.approx_bytes());
                let g = entry.grammar.clone();
                self.cache.push(entry);
                g
            }
            None => {
                let g = Arc::new(json_grammar::compile(schema)?);
                let bytes = schema.len().saturating_add(g.approx_bytes());
                while self.cache.len() >= CACHE
                    || (self.max_bytes > 0
                        && !self.cache.is_empty()
                        && self.approx_bytes().saturating_add(bytes) > self.max_bytes)
                {
                    self.cache.remove(0);
                }
                self.cache.push(CachedGrammar {
                    schema: schema.to_string(),
                    grammar: g.clone(),
                    bytes,
                });
                g
            }
        };
        Ok(Matcher::new(g, self.vocab.clone()))
    }

    /// Lazily initializes `ctx` on first `schema = Some(...)` and compiles a fresh [`Matcher`].
    pub fn compile_lazy(
        ctx: &mut Option<Self>,
        model: &Path,
        n_vocab: usize,
        eos: &[i32],
        schema: Option<&str>,
    ) -> Result<Option<Matcher>, String> {
        let Some(schema) = schema else {
            return Ok(None);
        };
        if ctx.is_none() {
            *ctx = Some(Self::load(model, n_vocab, eos)?);
        }
        ctx.as_mut()
            .unwrap()
            .matcher(schema)
            .map(Some)
            .map_err(|e| format!("json_schema: {e}"))
    }
}

/// Picks the next token allowed by `m`: masked argmax when `greedy`, else `sample` over logits
/// with disallowed entries set to `-inf`. Returns `None` if no token can continue the schema.
pub fn pick(
    m: &Matcher,
    logits: &[f32],
    greedy: bool,
    scratch: &mut Vec<f32>,
    sample: impl FnOnce(&[f32]) -> i32,
) -> Option<i32> {
    let mask = m.mask();
    let masked_argmax = || {
        let mut best: Option<(usize, f32)> = None;
        for (i, &v) in logits.iter().enumerate() {
            if !mask_has(&mask, i) {
                continue;
            }
            match best {
                None => best = Some((i, v)),
                Some((_, bv)) if v > bv => best = Some((i, v)),
                _ => {}
            }
        }
        best.map(|(i, _)| i as i32)
    };
    if greedy {
        return masked_argmax();
    }
    scratch.clear();
    scratch.extend(logits.iter().enumerate().map(|(i, &v)| {
        if mask_has(&mask, i) {
            v
        } else {
            f32::NEG_INFINITY
        }
    }));
    let t = sample(scratch);
    if t >= 0 && mask_has(&mask, t as usize) {
        Some(t)
    } else {
        masked_argmax()
    }
}

/// Masks a sparse candidate logit buffer in place using `vocab_ids` (`-inf` for disallowed tokens).
/// Returns `true` if at least one candidate token remains allowed by `m`.
pub fn mask_sparse_logits(m: &Matcher, logits: &mut [f32], vocab_ids: &[i32]) -> bool {
    let mask = m.mask();
    let mut any = false;
    for (slot_v, &tid) in logits.iter_mut().zip(vocab_ids.iter()) {
        if tid >= 0 && mask_has(&mask, tid as usize) {
            any = true;
        } else {
            *slot_v = f32::NEG_INFINITY;
        }
    }
    any
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grammar_ctx_lru_and_reclaim_bytes() {
        let vocab = Arc::new(Vocab::new(
            4,
            |id| match id {
                0 => Some(b"{".to_vec()),
                1 => Some(b"}".to_vec()),
                2 => Some(b"\"a\"".to_vec()),
                _ => None,
            },
            &[3],
        ));
        let mut ctx = GrammarCtx {
            vocab,
            cache: Vec::new(),
            max_bytes: DEFAULT_GRAMMAR_CACHE_BYTES,
        };
        let schemas: Vec<String> = (0..CACHE)
            .map(|i| format!(r#"{{"type":"object","properties":{{"k{i}":{{"type":"string"}}}}}}"#))
            .collect();
        for s in &schemas {
            assert!(ctx.matcher(s).is_ok());
        }
        assert_eq!(ctx.entries(), CACHE);
        // Touch schemas[0] so schemas[1] becomes LRU.
        assert!(ctx.matcher(&schemas[0]).is_ok());
        let extra = r#"{"type":"object","properties":{"extra":{"type":"number"}}}"#;
        assert!(ctx.matcher(extra).is_ok());
        assert_eq!(ctx.entries(), CACHE);
        assert!(ctx.cache.iter().any(|e| e.schema == schemas[0]));
        assert!(!ctx.cache.iter().any(|e| e.schema == schemas[1]));
        let total = ctx.approx_bytes();
        assert!(total > 0);
        assert_eq!(ctx.reclaim_bytes(0), total);
        assert_eq!(ctx.entries(), 0);
    }

    #[test]
    fn mask_sparse_logits_filters_disallowed_candidates() {
        let vocab = Arc::new(Vocab::new(
            4,
            |id| match id {
                0 => Some(b"{".to_vec()),
                1 => Some(b"x".to_vec()),
                _ => None,
            },
            &[3],
        ));
        let g = Arc::new(json_grammar::compile(r#"{"type":"object"}"#).unwrap());
        let m = Matcher::new(g, vocab);
        let mut logits = [1.0f32, 2.0, 3.0];
        assert!(mask_sparse_logits(&m, &mut logits, &[1, 0, -1]));
        assert_eq!(logits[0], f32::NEG_INFINITY);
        assert_eq!(logits[1], 2.0);
        assert_eq!(logits[2], f32::NEG_INFINITY);
        let mut none_ok = [1.0f32, 2.0];
        assert!(!mask_sparse_logits(&m, &mut none_ok, &[1, -1]));
    }
}
