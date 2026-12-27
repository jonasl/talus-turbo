// Chunk-sizing helpers shared by `qwen4exp/weights/plan.rs` and `qwen4exp/prefill_owned.rs`.

/// How many tail slots of a cache hold `need` bytes (sized slots: walk the offset table backwards;
/// uniform: ceil division).
pub fn split_lend_slots(slots: i64, bytes: i64, off: Option<&[u64]>, blob: u64, need: u64) -> i64 {
    if slots <= 0 || need == 0 {
        return 0;
    }
    let bytes_u = bytes.max(0) as u64;
    if let Some(o) = off {
        if o.len() > slots as usize {
            let mut s = slots;
            while s > 0 && bytes_u.saturating_sub(o[(s - 1) as usize]) < need {
                s -= 1;
            }
            return (slots - s + 1).min(slots);
        }
    }
    if blob == 0 {
        return 0;
    }
    need.div_ceil(blob).min(slots as u64) as i64
}

/// `tokens` rounded up to the 256-token grid, at most `max_chunk`.
pub fn request_chunk(tokens: i64, max_chunk: i64) -> i64 {
    if tokens <= 0 || max_chunk <= 0 {
        return max_chunk.max(0);
    }
    let rounded = (tokens + 255) & !255;
    rounded.min(max_chunk)
}

/// Equal-chunk divider (`STRATA_PREFILL_EQUAL`: off by default -> `request_chunk`; `=1` -> equal
/// chunks). `stream_all_min` is the small-tail threshold below which plain chunking wins.
pub fn serve_equal_chunk(
    tokens: i64,
    max_chunk: i64,
    equal_chunks: bool,
    stream_all_min: i64,
) -> i64 {
    let plain = request_chunk(tokens, max_chunk);
    if !equal_chunks || tokens <= max_chunk || max_chunk <= 0 {
        return plain;
    }
    let tail = tokens % max_chunk;
    if tail > 0 && tail < stream_all_min {
        return plain;
    }
    let k = (tokens + max_chunk - 1) / max_chunk;
    let eq = (((tokens + k - 1) / k) + 255) & !255;
    eq.min(max_chunk)
}
