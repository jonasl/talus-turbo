//! Step 2f-B5b: the Rust transcription of `serve_ctx.slot_prefill_begin` (generate.cpp:16072-16590) - the
//! source-kind scan state machine over the B5a/B5b op surface. The C++ closure stays as engine.rs's fallback until
//! generate.cpp dies. Deviations recorded in docs/CPP_REMOVAL_PLAN.md: `rust_slot_prefill_on` is always true in the
//! Rust driver branch (guard dropped); the `conversations.best/take/put` branches are dead (the p5 hooks - Rust's
//! ConvServe - are installed, so the parked cache is called directly here); the RNG seed falls back to this process's
//! clock nanoseconds instead of C++'s steady_clock epoch (same role, no wire observability, greedy ignores it).

use super::batch::{BatchConfig, BatchDev, BatchOps, BatchView, MuGuard};
use super::conv_state::serve::{ConvServe, P5ImgKey};
use super::verify_mtp::SamplerParams;

/// A slot's `std::vector<ImgKey>` as (start, hash) pairs - the i64 view reinterpreted (the layout is two 8-byte fields).
pub(super) unsafe fn img_pairs(p: *const i64, len_i64s: i64) -> Vec<(i64, u64)> {
    if p.is_null() || len_i64s < 2 {
        return Vec::new();
    }
    let raw = std::slice::from_raw_parts(p.cast::<(i64, u64)>(), (len_i64s / 2) as usize);
    raw.to_vec()
}

/// Step 2f-B5b: the Rust transcription of serve_ctx.slot_prefill_begin. Under batch_mu (the C++ closure locks it per
/// call); returns the C export's contract: 1 = admitted, 0 = refused (BPERR/ERR printed), -1 = bad argument.
#[allow(clippy::too_many_arguments)]
pub unsafe fn slot_prefill_begin(
    ops: &BatchOps,
    view: &BatchView,
    dev: &BatchDev,
    cfg: &BatchConfig,
    mut conv: Option<&mut ConvServe>,
    slot: i32,
    mn: i64,
    ids: &[i64],
    req_cvec: bool,
    req_ckpt: bool,
    req_ignore_eos: bool,
    req_cache: bool,
    req_pin: i64,
    req_short_read: i64,
    temp: f32,
    top_p: f32,
    top_k: i32,
    min_p: f32,
    pen_last_n: i32,
    pen_repeat: f32,
    pen_freq: f32,
    pen_present: f32,
    seed: u64,
    mrope: *const i32,
    cells: i64,
    key_start: *const i64,
    key_hash: *const u64,
    n_keys: i64,
    out_resume: *mut i64,
    out_pin_at: *mut i64,
    out_resumed_ckpt: *mut i64,
) -> i32 {
    // SAFETY: no Rust path holds batch_mu on this thread when a begin runs (they fire between steps).
    let _mu = unsafe { MuGuard::new(ops) };
    let f = view.facts();
    let n_slots = view.n_slots();
    if slot < 0 || slot as usize >= n_slots {
        println!("ERR BPREFILL: invalid slot or max_new");
        super::finish::flush();
        return 0;
    }
    // rust_slot_prefill_on is const-true in the Rust driver branch (deviation: its guard dropped).
    if mn < 1 || ids.is_empty() {
        println!("BPERR {slot} invalid slot_prefill or max_new");
        super::finish::flush();
        return 0;
    }
    let sl = slot as usize;
    if view.slot_read_bool_at(sl, f.off_active) || view.slot_read_bool_at(sl, f.off_prefilling) {
        println!("BPERR {slot} slot {slot} is already busy");
        super::finish::flush();
        return 0;
    }
    let n = ids.len() as i64;
    let n_us = ids.len();

    // ---- mrope/vision setup (generate.cpp:16100-16134). The BPERR lines print inside the exports.
    let mut key_pairs_i64: Vec<i64> = Vec::new(); // interleaved (start, hash) for main_scan/finalize/chain_trim
    let mut key_p5: Vec<P5ImgKey> = Vec::new();
    if !mrope.is_null() && cells > 0 {
        let mrope_slice = std::slice::from_raw_parts(mrope, (cells * 3) as usize);
        if !ops.mrope_upload(slot, mrope_slice, cells) {
            return 0;
        }
        // C++ populates pf_imgs ONLY inside the mrope branch (16161-16165): keys without a table are ignored.
        for k in 0..n_keys {
            // SAFETY: the caller's key arrays span n_keys entries each.
            let (st, hsh) = unsafe { (*key_start.add(k as usize), *key_hash.add(k as usize)) };
            key_pairs_i64.push(st);
            key_pairs_i64.push(hsh as i64);
            key_p5.push(P5ImgKey {
                start: st,
                hash: hsh,
            });
        }
    } else if !ops.mrope_identity_reset(slot) {
        return 0; // no-op unless o.vision && !identity (checked inside C++)
    }
    let req_imgs: Vec<(i64, u64)> = key_p5.iter().map(|k| (k.start, k.hash)).collect();

    // ---- nan_flush recovery (16135-16153): a no-op inside when the flag is clear.
    ops.nan_sweep();

    let want_cvec = if ops.cvec_loaded() { req_cvec } else { true };

    // ---- the scan helpers (16154-16173). starts_with: the candidate's ids prefix + its imgs must equal the
    // request's keys filtered below the candidate length.
    let starts_with = |pre_ids: &[i32], pre_imgs: &[(i64, u64)]| -> bool {
        let l = pre_ids.len() as i64;
        if l < 1 || l > n - 1 {
            return false;
        }
        for i in 0..l as usize {
            if ids[i] as i32 != pre_ids[i] {
                return false;
            }
        }
        let filtered: Vec<(i64, u64)> = req_imgs.iter().copied().filter(|k| k.0 < l).collect();
        filtered == *pre_imgs
    };
    let exact_match = |b: usize| -> bool {
        let cv = ops.end_ckpt_view(b as i32);
        if cv[0] != 1 || cv[6] != want_cvec as i64 || cv[1] != n || cv[7] != 1 {
            return false;
        }
        if cfg.batch_mtp != 0 && cv[8] != 1 {
            return false;
        }
        // SAFETY: cv[9] is the cache's ids data while the engine holds it; len == n checked above.
        let ck_ids = std::slice::from_raw_parts(cv[9] as *const i32, n as usize);
        for i in 0..n_us {
            if ids[i] as i32 != ck_ids[i] {
                return false;
            }
        }
        true
    };

    let mut resume = 0i64;
    let mut kind = 0i32;
    let mut source_slot = -1i32;
    let mut source_ck: Option<(i32, i32)> = None; // (slot, idx); slot == -1 names the main session's chain

    // ---- kinds 10/11: exact-end resend (16174-16193)
    if super::finish::exact_resend_on()
        && cfg.prompt_cache > 0
        && req_cache
        && req_imgs.is_empty()
        && n >= 1
    {
        if view.slot_read_bool_at(sl, f.off_cached) && exact_match(sl) {
            resume = n;
            kind = 10;
        } else {
            for b in 0..n_slots {
                if b == sl {
                    continue;
                }
                let bs_ = b as usize;
                let kv_intact = view.slot_read_bool_at(bs_, f.off_cached)
                    || view.slot_read_bool_at(bs_, f.off_active)
                    || (view.slot_read_bool_at(bs_, f.off_prefilling)
                        && view.slot_read_bool_at(bs_, f.off_pf_exact_end)
                        && view.slot_read_i64_at(bs_, f.off_pf_n) == n);
                if kv_intact && exact_match(b) {
                    resume = n;
                    kind = 11;
                    source_slot = b as i32;
                    break;
                }
            }
        }
    }

    // ---- kinds 1-5: prefix scans (16194-16238)
    if kind == 0 && cfg.prompt_cache > 0 && req_cache {
        // a candidate scan over one lane's ids log + checkpoint chain; returns the winning resume/hit/ck
        let scan_lane = |b: usize, floor: i64| -> (i64, bool, Option<i32>) {
            let mut best = floor;
            let mut hit = false;
            let mut ck_idx = None;
            // the lane's ids log
            let (p, l) = view.slot_vec_i32(b, f.off_ids);
            if !p.is_null() && l > best {
                // SAFETY: the slot's ids vector lives while the engine holds it.
                let ids_s = std::slice::from_raw_parts(p, l as usize);
                let (ip, il) = view.slot_vec_i64(b, f.off_imgs);
                let imgs_v = unsafe { img_pairs(ip, il) };
                if starts_with(ids_s, &imgs_v) {
                    best = l;
                    hit = true;
                    ck_idx = None;
                }
            }
            // the lane's checkpoint chain
            for i in 0..ops.checks_len(b as i32) {
                if let Some(cv4) = ops.checks_view(b as i32, i as i32) {
                    if cv4[1] > best {
                        // SAFETY: the checkpoint's ids/imgs live while the engine holds them.
                        let ids_s =
                            std::slice::from_raw_parts(cv4[0] as *const i32, cv4[1] as usize);
                        let imgs_v = img_pairs(cv4[2] as *const i64, cv4[3]);
                        if starts_with(ids_s, &imgs_v) {
                            best = cv4[1];
                            hit = true;
                            ck_idx = Some(i as i32);
                        }
                    }
                }
            }
            (best, hit, ck_idx)
        };
        let self_cvec = view.slot_read_bool_at(sl, f.off_cvec);
        if view.slot_read_bool_at(sl, f.off_cached) && self_cvec == want_cvec {
            let (r, hit, ck) = scan_lane(sl, resume);
            if hit {
                resume = r;
                // C++ 16239-16251: an ids-log win is kind 1; a checkpoint win REPLACES it with kind 2
                // (restore_ckpt from the lane's own chain).
                match ck {
                    Some(i) => {
                        kind = 2;
                        source_ck = Some((slot, i));
                    }
                    None => {
                        kind = 1;
                        source_ck = None;
                    }
                }
            }
        }
        for b in 0..n_slots {
            if b == sl {
                continue;
            }
            let bs_ = b as usize;
            if view.slot_read_bool_at(bs_, f.off_active)
                || view.slot_read_bool_at(bs_, f.off_prefilling)
                || !view.slot_read_bool_at(bs_, f.off_cached)
                || view.slot_read_bool_at(bs_, f.off_cvec) != want_cvec
            {
                continue;
            }
            let (r, hit, ck) = scan_lane(b, resume);
            if hit {
                resume = r;
                kind = 3;
                source_slot = b as i32;
                source_ck = ck.map(|i| (b as i32, i));
            }
        }
        // kinds 4/5: the main session's live/checks (the cvec gate lives inside C++)
        if let Some(sc) = ops.main_scan(ids, &key_pairs_i64, want_cvec) {
            if sc[0] > resume {
                resume = sc[0];
                kind = sc[1] as i32;
                source_ck = if sc[1] == 5 {
                    Some((-1, sc[2] as i32))
                } else {
                    None
                };
            }
        }
    }

    // ---- the parked cache (16239-16306): p5 flow - Rust's ConvServe directly (the conversations branch is dead).
    // C++ gates bg_park.flush on kind==0 && req_cache only (generate.cpp:16283, outside the prompt_cache guard).
    if kind == 0 && req_cache {
        ops.bg_flush(true);
    }
    let mut parked_tokens = 0i64;
    let mut parked_index = 0usize;
    let mut parked_bytes = 0i64;
    let mut parked_meta: Vec<i64> = Vec::new();
    if kind == 0 && req_cache {
        if let Some(ref mut conv) = conv {
            let m = unsafe {
                conv.slot_best(ids.as_ptr(), n_us, key_p5.as_ptr(), key_p5.len(), want_cvec)
            };
            if m.tokens > resume {
                parked_tokens = m.tokens;
                parked_index = m.index;
            }
        }
    }

    // ---- KV reservation (16275-16287). The p5 flow never holds an `incoming`, so want_cells is always n + 8.
    if ops.pool_active() {
        let keep = if kind == 3 || kind == 11 {
            source_slot
        } else {
            -1
        };
        // SAFETY: dev.slot_sessions spans the slot array; pool_reserve dereferences the SessionState*.
        let sess = unsafe { *dev.slot_sessions.add(slot as usize) };
        if !ops.pool_reserve(sess, n + 8, keep) {
            // the conversations putback is dead (deviation); nothing to return.
            println!(
                "BPERR {slot} KV pool full: the decoding lanes hold all {} cells of --kv-pool-tokens; \
try again when one finishes",
                ops.kv_total()
            );
            super::finish::flush();
            ops.pool_report();
            return 0;
        }
    }

    if parked_tokens > 0 {
        if let Some(ref mut conv) = conv {
            // slot_take hands out a handle the restore consumes (no putback - Cut 2A).
            if let Some(h) = conv.slot_take(parked_index) {
                let need = unsafe { conv.handle_meta(h, std::ptr::null_mut(), 0) };
                if need < -1 {
                    parked_meta = vec![0i64; (-need) as usize];
                    // SAFETY: the buffer spans (-need) i64s.
                    unsafe { conv.handle_meta(h, parked_meta.as_mut_ptr(), parked_meta.len()) };
                }
                parked_bytes = unsafe { conv.slot_handle_bytes(h) } as i64;
                if unsafe { conv.slot_restore(h, slot + 1) } == 1 {
                    resume = parked_tokens;
                    kind = 6;
                } else {
                    parked_bytes = 0; // dropped: the scan had found nothing better
                }
            }
        }
    }

    // ---- park the slot's own cached state before it is replaced (16307-16311)
    if kind != 1 && kind != 2 && kind != 10 {
        ops.park_cached(slot, parked_bytes);
    }

    // ---- the restore dispatch (16312-16529), per source kind
    let mut failed = false;
    let mut conv_ref: Option<&mut ConvServe> = conv;
    match kind {
        1 => {
            if cfg.batch_mtp != 0 {
                if resume > 0 {
                    ops.mtp_kv_restore(slot, resume);
                }
                ops.mtp_set_prompt_len(slot, n);
            }
        }
        2 => {
            let (_, idx) = source_ck.unwrap_or((slot, 0));
            let len = ops.checks_view(slot, idx).map(|v| v[1]).unwrap_or(0);
            let ok = conv_ref
                .as_mut()
                .map(|c| unsafe { c.slot_restore_ckpt(slot + 1, len, slot + 1) == 1 })
                .unwrap_or(false);
            if !ok {
                failed = true;
            } else if cfg.batch_mtp != 0 {
                ops.mtp_kv_restore(slot, resume);
                ops.mtp_set_prompt_len(slot, n);
            }
        }
        3 => {
            let src = source_slot;
            match source_ck {
                Some((_, idx)) => {
                    let len = ops.checks_view(src, idx).map(|v| v[1]).unwrap_or(0);
                    let ids_i32: Vec<i32> = ids.iter().map(|&x| x as i32).collect();
                    let _ = ids_i32; // the checkpoint path restores via the hook; no lane copy
                    let ok = conv_ref
                        .as_mut()
                        .map(|c| unsafe { c.slot_restore_ckpt(src + 1, len, slot + 1) == 1 })
                        .unwrap_or(false)
                        && ops.qsa_copy(src, slot, resume, false);
                    let ok = ok
                        && (cfg.batch_mtp == 0 || ops.mtp_adopt(src, slot, resume, false, false));
                    if !ok {
                        failed = true;
                    } else {
                        if cfg.batch_mtp != 0 {
                            ops.mtp_kv_restore(slot, resume);
                            ops.mtp_set_prompt_len(slot, n);
                        }
                        let _ = ops.checks_push(slot, src, idx, false);
                        if let Some(c) = conv_ref.as_mut() {
                            c.chain_select(slot + 1, src + 1, 1, len, &[], &[], -1);
                        }
                    }
                }
                None => {
                    // C++ copies the source lane's OWN id log (generate.cpp:16475), not the request's ids.
                    let (p, l) = view.slot_vec_i32(src as usize, f.off_ids);
                    let src_ids: Vec<i32> = if p.is_null() || l <= 0 {
                        Vec::new()
                    } else {
                        // SAFETY: the source slot's ids vector lives while the engine holds it.
                        unsafe { std::slice::from_raw_parts(p, l as usize).to_vec() }
                    };
                    if !ops.copy_ids_to_slot(src, slot, &src_ids) {
                        failed = true;
                    } else {
                        if cfg.batch_mtp != 0 {
                            ops.mtp_set_prompt_len(slot, n);
                        }
                        let _ = ops.checks_transfer(slot, src, false, false);
                        if let Some(c) = conv_ref.as_mut() {
                            c.chain_select(slot + 1, src + 1, 0, -1, &[], &[], -1);
                        }
                    }
                }
            }
        }
        4 => {
            if !ops.copy_live_to_slot(slot, n + 8) {
                failed = true;
            } else {
                if cfg.batch_mtp != 0 {
                    ops.mtp_set_prompt_len(slot, n);
                }
                let _ = ops.checks_transfer(slot, 0, false, true);
                if let Some(c) = conv_ref.as_mut() {
                    c.chain_select(slot + 1, 0, 0, -1, &[], &[], -1);
                }
            }
        }
        5 => {
            let (_, idx) = source_ck.unwrap_or((-1, 0));
            let len = ops.checks_view(-1, idx).map(|v| v[1]).unwrap_or(0);
            let ok = conv_ref
                .as_mut()
                .map(|c| unsafe { c.slot_restore_ckpt(0, len, slot + 1) == 1 })
                .unwrap_or(false)
                && ops.qsa_copy(-1, slot, resume, true);
            let ok = ok && (cfg.batch_mtp == 0 || ops.mtp_adopt(-1, slot, resume, true, true));
            if !ok {
                failed = true;
            } else {
                if cfg.batch_mtp != 0 {
                    ops.mtp_kv_restore(slot, resume);
                    ops.mtp_set_prompt_len(slot, n);
                }
                let _ = ops.checks_push(slot, 0, idx, true);
                if let Some(c) = conv_ref.as_mut() {
                    c.chain_select(slot + 1, 0, 1, len, &[], &[], -1);
                }
            }
        }
        6 => {
            let _ = ops.checks_take_meta(slot, &parked_meta);
            if cfg.batch_mtp != 0 {
                ops.mtp_kv_restore(slot, resume);
                ops.mtp_set_prompt_len(slot, n);
            }
        }
        10 => {
            if !ops.restore_ec(slot, slot) {
                failed = true;
            } else if cfg.batch_mtp != 0 {
                if n > 1 {
                    ops.mtp_kv_restore(slot, n - 1);
                }
                ops.mtp_set_prompt_len(slot, n);
            }
        }
        11 => {
            let src = source_slot;
            let ok = ops.restore_ec(slot, src) && ops.qsa_copy(src, slot, n, false);
            let ok = ok
                && (cfg.batch_mtp == 0
                    || ops.mtp_adopt(src, slot, if n > 1 { n - 1 } else { 0 }, false, false));
            if !ok {
                failed = true;
            } else {
                if cfg.batch_mtp != 0 {
                    if n > 1 {
                        ops.mtp_kv_restore(slot, n - 1);
                    }
                    ops.mtp_set_prompt_len(slot, n);
                }
                ops.end_ckpt_move(slot, src);
                let _ = ops.checks_transfer(slot, src, false, false);
            }
        }
        _ => {}
    }
    if failed {
        resume = 0;
        kind = 0;
    }

    // ---- the tail (16530-16549)
    ops.pool_shrink(slot, n + 8);
    if kind == 0 {
        resume = 0;
        ops.zero_slot(slot);
        if cfg.batch_mtp != 0 {
            ops.mtp_set_prompt_len(slot, n);
        }
    }
    // the chain trim: keep the checkpoints that are prefixes of the request at/below resume (16538-16546)
    let mut keep: Vec<i64> = Vec::new();
    for i in 0..ops.checks_len(slot) {
        if let Some(cv4) = ops.checks_view(slot, i as i32) {
            // SAFETY: the checkpoint's ids/imgs live while the engine holds them.
            let ids_s = std::slice::from_raw_parts(cv4[0] as *const i32, cv4[1].max(0) as usize);
            let imgs_v = img_pairs(cv4[2] as *const i64, cv4[3]);
            if !(cv4[1] > resume || !starts_with(ids_s, &imgs_v)) {
                keep.push(i as i64);
            }
        }
    }
    let _ = ops.checks_set_keep(slot, &keep);
    if let Some(c) = conv_ref.as_mut() {
        c.chain_trim(
            slot + 1,
            resume,
            ids,
            &req_imgs
                .iter()
                .map(|k| super::conv_state::ImageKey {
                    start: k.0,
                    hash: k.1,
                })
                .collect::<Vec<_>>(),
        );
    }

    let pin_at = if req_pin > 0
        && cfg.prompt_cache >= 3
        && req_ckpt
        && req_pin < n - 1
        && req_pin > resume
    {
        req_pin
    } else {
        -1
    };

    // ---- the full slot replacement (16550-16585): survivors per kind, a fresh BSlot, every field verbatim.
    let preserve_checks = kind != 0;
    let preserve_ec = kind == 10 || kind == 11; // kind 11's ec was moved in by end_ckpt_move before this call
    let preserve_tail = matches!(kind, 1 | 2 | 10);
    if !ops.begin_finalize(
        slot,
        mn,
        n,
        resume,
        pin_at,
        want_cvec,
        req_ignore_eos,
        req_cache,
        req_ckpt,
        req_pin,
        req_short_read,
        preserve_checks,
        preserve_ec,
        preserve_tail,
        ids,
        &key_pairs_i64,
    ) {
        return 0; // a bad slot - unreachable past the guards
    }
    if kind == 10 || kind == 11 {
        view.slot_write_bool_at(sl, f.off_pf_exact_end, true);
    }

    // ---- the sampling params (16572-16583; the seed fallback is a recorded deviation)
    let seed_eff = if seed != 0 {
        seed
    } else {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0)
    };
    let sp = SamplerParams {
        top_k,
        top_p,
        min_p: min_p.clamp(0.0, 1.0),
        temperature: temp,
        min_keep: 0,
        penalty_last_n: pen_last_n.max(0),
        penalty_repeat: pen_repeat,
        penalty_freq: pen_freq,
        penalty_present: pen_present,
        seed: seed_eff,
        counter: 0,
        greedy: temp <= 0.0,
        logit_bias: std::ptr::null(),
        gumbel: false,
    };
    let _ = ops.set_slot_sampling(slot, &sp);

    // ---- the out params (16586-16588)
    if !out_resume.is_null() {
        unsafe { *out_resume = resume };
    }
    if !out_pin_at.is_null() {
        unsafe { *out_pin_at = pin_at };
    }
    if !out_resumed_ckpt.is_null() {
        unsafe { *out_resumed_ckpt = if source_ck.is_some() { resume } else { 0 } };
    }
    1
}
