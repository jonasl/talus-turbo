#pragma once
// The row layout of a batch window (Verifier::stage_batch), as pure logic so a CPU test can pin it down.
//
// A batch window carries S rows, each a token of one slot.  A slot owns one row (plain --batch) or a contiguous group
// of rows at consecutive positions (--batch-mtp: the slot's current token and its MTP proposal; a layer split's every
// stage sees the same layout).  The rows travel between the stages of a layer split in hand-off buffers of
// `handoff_rows` rows, the window's group starting at row `hbase`.

#include <algorithm>
#include <cstdint>

namespace strata::core {

/// The widest window `batch_window_canonicalize` sorts.  A caller's own capacity is the real limit (the Verifier's
/// is `kVerifyMaxT`); this only bounds the helper's scratch, and the sort never sees more groups than rows.
constexpr int32_t kBatchWindowMaxRows = 64;

/// nullptr when the layout is valid, else why not.  `rows[t]` is row t's slot, `pos[t]` its position.  `n_slots`: the
/// slots the verifier holds; `max_t`: its window capacity; `via_handoff`: the stage hands its rows on or takes them from
/// another stage (a layer split), so [hbase, hbase + S) must fit the `handoff_rows` rows of the hand-off buffers.
inline const char* batch_rows_error(const int* rows, int S, const int64_t* pos, int n_slots, int max_t, int hbase,
                                    bool via_handoff, int handoff_rows) {
    if (S < 1 || S > max_t || hbase < 0 || (via_handoff && hbase + S > handoff_rows))
        return "verify: batch rows out of range (init_slots)";
    for (int t = 0; t < S; ++t) {
        if (rows[t] < 0 || rows[t] >= n_slots) return "verify: a batch row's slot is out of range";
        for (int u = 0; u < t - 1; ++u)
            if (rows[u] == rows[t] && rows[t - 1] != rows[t]) return "verify: a slot's proposed rows must be contiguous";
        if (t > 0 && rows[t] == rows[t - 1] && pos[t] != pos[t - 1] + 1)
            return "verify: proposed rows must have consecutive positions";
    }
    return nullptr;
}

/// The window's canonical form: the slot groups sorted by ascending slot ID, with `tokens` and `pos` permuted
/// alongside `rows` so every row keeps its token and position.
///
/// The scheduler picks slots in a rotating order, so the same active set arrives with its groups in any permutation
/// (`1,1,2,2` this window, `2,2,1,1` the next).  The Verifier's captured batch graphs (`exec_bm_` / `commit_bm_`) and
/// the MTP drafter's round and step graphs are keyed by the row layout, so a rotation alone captured a second graph
/// pair and stalled the decode loop mid-window on its capture.  Canonicalizing each window once collapses every
/// rotation of a set onto one layout, and one graph, for the rest of the session.
/// Precondition: `rows[0 .. S)` is a valid layout, i.e. every slot's rows form one contiguous group (the shape
/// `batch_rows_error` accepts), and S fits `kBatchWindowMaxRows` below.  A group moves as one block, so its
/// positions stay consecutive and ascending.
/// Idempotent: an already-canonical window is left untouched.
inline void batch_window_canonicalize(int* rows, int32_t* tokens, int64_t* pos, int S) {
    if (S < 2) return;
    // The group starts: a slot's rows are one contiguous run (the precondition), so a new group is any row whose ID
    // differs from its predecessor.  S is capped at kBatchWindowMaxRows by the callers.
    int start[kBatchWindowMaxRows];
    int n = 0;
    start[n++] = 0;
    for (int t = 1; t < S; ++t)
        if (rows[t] != rows[t - 1]) start[n++] = t;
    // An insertion sort on the group keys (slot IDs); every step exchanges two adjacent groups in place with
    // rotate, so the three row arrays stay parallel without scratch arrays of their own.  A group moves as one
    // block, hence its positions stay consecutive and ascending.
    for (int g = 1; g < n; ++g)
        while (g > 0 && rows[start[g]] < rows[start[g - 1]]) {
            const int hi = g - 1, lo = g;
            const int base = start[hi];
            const int len_hi = start[lo] - base, len_lo = (lo + 1 < n ? start[lo + 1] : S) - start[lo];
            std::rotate(rows + base, rows + base + len_hi, rows + base + len_hi + len_lo);
            std::rotate(tokens + base, tokens + base + len_hi, tokens + base + len_hi + len_lo);
            std::rotate(pos + base, pos + base + len_hi, pos + base + len_hi + len_lo);
            // The two groups traded places; every later group kept its absolute position (the joint length is the
            // same), so only these two starts move: position hi now holds the lo group (at the joint's base),
            // position lo the hi group (after it).
            start[hi] = base;
            start[lo] = base + len_lo;
            --g;   // the moved-up group keeps bubbling against its new neighbours
        }
}

}  // namespace strata::core
