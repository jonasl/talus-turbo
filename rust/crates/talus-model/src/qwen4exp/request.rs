//! Step 2g-b: the Rust transcription of `serve_ctx.begin_request` (generate.cpp:14211-14922) - the per-request
//! resume/park orchestration over the 2g-a op surface. The C++ closure stays as engine.rs's fallback until
//! generate.cpp dies. Deviations recorded in docs/CPP_REMOVAL_PLAN.md: branch C (the `conversations.*` fallback) is
//! dead with the p5 hooks installed; the RNG seed falls back to this process's clock nanoseconds when the request
//! carries none (same role as C++'s steady_clock epoch, no wire observability, greedy ignores it).

use super::batch::{BatchConfig, BatchDev, BatchOps, BatchView};
use super::begin::img_pairs;
use super::conv_state::serve::ConvServe;
use super::ffi::TkQwen4ExpReqSampling;
use super::verify_mtp::SamplerParams;
use std::ffi::{c_int, c_void};
use std::time::Instant;

/// Step 2g-b: the Rust transcription of serve_ctx.begin_request. Returns the C export's contract: 1 = admitted,
/// 0 = refused (ERR/BPERR printed), -1 = fatal (ERR printed). `conv` must be Some - engine.rs only takes the native
/// path when ConvServe is up; branch A/B both delegate their conversation decisions to it.
#[allow(clippy::too_many_arguments)]
pub unsafe fn begin_request(
    ops: &BatchOps,
    view: &BatchView,
    dev: &BatchDev,
    cfg: &BatchConfig,
    conv: &mut ConvServe,
    cfg_batch: i64,
    cfg_prompt_cache_every: i64,
    ids: &[i64],
    req_cache: bool,
    req_ckpt: bool,
    req_pin: i64,
    req_cvec: bool,
    sampling: &TkQwen4ExpReqSampling,
    bias: &[f32],
    out_resume: *mut i64,
    out_read_from: *mut i64,
    out_resumed_from0: *mut c_int,
    out_reread_to: *mut i64,
    out_pin_at: *mut i64,
    out_resumed_checkpoint: *mut i64,
) -> i32 {
    let n = ids.len() as i64;
    let f = view.facts();

    // ---- begin_request's first line (generate.cpp:14227): the C++ prefill machinery (read_part/read_windows via
    // prefill_segment) reads `cur`; the native path must keep it in step or read_part passes a null token array.
    ops.cur_assign(ids.as_ptr(), ids.len());

    // ---- the head (generate.cpp:14216-14239): keep_imgs/nan_flush/req_imgs_empty + the identity upload.
    // C++ returns 0 when the identity upload fails (ERR printed inside the export).
    let Some(head) = ops.begin_head() else {
        return 0;
    };
    let keep_imgs = head[0] != 0;
    let nan_flush = head[1] != 0;
    let req_imgs_empty = head[2] != 0;

    let want_cvec = if ops.cvec_loaded() { req_cvec } else { true };

    if let Err(e) = ops.wait_commit() {
        // C++ prints "ERR %s" with the engine's message.
        println!("ERR {e}");
        super::finish::flush();
        return -1;
    }
    if !ops.head_alias_rebuild() {
        return -1; // ERR printed inside
    }
    let (kvg_on, _) = ops.kvg_state();
    if kvg_on && !ops.kvg_grow(n + 256) {
        println!("ERR the K/V cannot grow to this prompt: no VRAM is left");
        super::finish::flush();
        return -1;
    }

    let mut resume = 0i64;
    let mut reread_to = -1i64;
    let mut read_from = 0i64;
    let mut resumed_checkpoint = 0i64;
    let mut resumed_from0 = false;
    let mut exact_solo_hit = false;

    // ---- the solo exact-end resend (generate.cpp:14270-14304)
    if super::finish::exact_resend_on()
        && cfg.prompt_cache > 0
        && req_cache
        && !nan_flush
        && !keep_imgs
        && req_imgs_empty
        && n >= 1
    {
        let sv = ops.solo_ckpt_view();
        let same = match sv {
            Some(v) if v[0] == 1 && v[4] == want_cvec as i64 && v[2] == n && v[3] == 1 => {
                // SAFETY: the cache's ids live while the engine holds them; len == n checked above.
                let ck_ids = std::slice::from_raw_parts(v[1] as *const i32, n as usize);
                ids.iter().zip(ck_ids).all(|(a, b)| *a as i32 == *b)
            }
            _ => false,
        };
        if same {
            // SAFETY: dev.main_session is the main SessionState* the pool ops target.
            if ops.pool_active() && !ops.pool_reserve(dev.main_session, n + 8, -1) {
                println!(
                    "ERR KV pool full: the decoding lanes hold all {} cells of --kv-pool-tokens; try again when one finishes",
                    ops.kv_total()
                );
                super::finish::flush();
                return -1;
            }
            if ops.solo_ckpt_restore() {
                let mtp_ready = sv.map(|v| v[5] == 1).unwrap_or(false);
                if cfg.batch_mtp != 0 && mtp_ready {
                    ops.mtp_kv_restore(-1, n - 1);
                    ops.mtp_set_prompt_len(-1, n);
                }
                ops.cvec_set(want_cvec);
                ops.trace_what(c"request", n, 0);
                resume = n;
                read_from = n;
                resumed_checkpoint = n;
                exact_solo_hit = true;
            }
        }
    }

    if exact_solo_hit {
        // Jump past the conversation search: the solo exact-end restored state sits at position n.
    } else if cfg_batch <= 0 {
        // ---- branch A (generate.cpp:14307-14326): the whole conversation part is ConvServe's.
        // SAFETY: dev.main_session is the main SessionState*.
        if ops.pool_active() && !ops.pool_reserve(dev.main_session, n + 8, -1) {
            println!(
                "ERR KV pool full: the decoding lanes hold all {} cells of --kv-pool-tokens; try again when one finishes",
                ops.kv_total()
            );
            super::finish::flush();
            return -1;
        }
        match conv.begin(ids, req_cache, req_ckpt, req_pin, want_cvec) {
            Ok((r, rf, rr, rc)) => {
                resume = r;
                read_from = rf;
                reread_to = rr;
                resumed_checkpoint = rc;
            }
            Err(()) => return -1, // the hook printed its ERR
        }
        if let Some(v) = ops.solo_ckpt_view() {
            if v[0] == 1 {
                let l = v[2];
                let mut kept = resume >= l && n > l && req_imgs_empty && want_cvec as i64 == v[4];
                if kept {
                    // SAFETY: the cache's ids live while the engine holds them.
                    let ck_ids = std::slice::from_raw_parts(v[1] as *const i32, l as usize);
                    kept = ids.iter().zip(ck_ids).all(|(a, b)| *a as i32 == *b);
                }
                if !kept {
                    ops.solo_ckpt_reset();
                }
            }
        }
        ops.cvec_set(want_cvec);
        ops.trace_what(c"request", n, 0);
        if cfg.batch_mtp != 0 {
            ops.mtp_set_prompt_len(-1, n);
        }
    } else {
        // ---- branch B (generate.cpp:14327-14584): the batch cascade; :8091 and prod both land here.
        ops.solo_ckpt_reset();
        if nan_flush {
            ops.nan_sweep_begin_request();
        }

        // the slot scan (14361-14377): the best cached lane ids/checks prefix under want_cvec.
        let req_pairs: Vec<(i64, u64)> = conv.req_imgs.iter().map(|k| (k.start, k.hash)).collect();
        let starts_with = |pre_ids: &[i32], pre_imgs: &[(i64, u64)]| -> bool {
            let l = pre_ids.len() as i64;
            if l < 1 || l > n - 1 {
                return false;
            }
            if !ids.iter().zip(pre_ids).all(|(a, b)| *a as i32 == *b) {
                return false;
            }
            let filtered: Vec<(i64, u64)> = req_pairs.iter().copied().filter(|k| k.0 < l).collect();
            filtered == *pre_imgs
        };
        let mut slot_source = -1i32;
        let mut slot_tokens = 0i64;
        let mut slot_ck = -1i32; // the checkpoint index within bs[slot_source].checks; -1 = the ids log
        if cfg.prompt_cache > 0 && req_cache {
            for b in 0..view.n_slots() {
                let bs_ = b as usize;
                if view.slot_read_bool_at(bs_, f.off_active)
                    || view.slot_read_bool_at(bs_, f.off_prefilling)
                    || !view.slot_read_bool_at(bs_, f.off_cached)
                    || view.slot_read_bool_at(bs_, f.off_cvec) != want_cvec
                {
                    continue;
                }
                let (p, l) = view.slot_vec_i32(bs_, f.off_ids);
                if !p.is_null() && l > slot_tokens {
                    // SAFETY: the slot's ids/imgs vectors live while the engine holds them.
                    let ids_s = std::slice::from_raw_parts(p, l as usize);
                    let (ip, il) = view.slot_vec_i64(bs_, f.off_imgs);
                    let imgs_v = img_pairs(ip, il);
                    if starts_with(ids_s, &imgs_v) {
                        slot_source = b as i32;
                        slot_tokens = l;
                        slot_ck = -1;
                    }
                }
                for i in 0..ops.checks_len(b as i32) {
                    if let Some(cv4) = ops.checks_view(b as i32, i as i32) {
                        if cv4[1] > slot_tokens {
                            // SAFETY: the checkpoint's ids/imgs live while the engine holds them.
                            let ids_s = std::slice::from_raw_parts(
                                cv4[0] as *const i32,
                                cv4[1].max(0) as usize,
                            );
                            let imgs_v = img_pairs(cv4[2] as *const i64, cv4[3]);
                            if starts_with(ids_s, &imgs_v) {
                                slot_source = b as i32;
                                slot_tokens = cv4[1];
                                slot_ck = i as i32;
                            }
                        }
                    }
                }
            }
        }
        ops.bg_flush(true);

        // the conversation decision (14380-14391): Rust's ConvServe scans + picks the winner.
        let (
            sc_resume,
            mut from_live,
            mut winner,
            parked_tokens,
            parked_index,
            parked_live,
            pin_sibling,
            cache_enabled,
        ) = conv.begin_scan(ids, req_cache, req_ckpt, req_pin, want_cvec, slot_tokens);
        resume = sc_resume;

        if winner != 3 && ops.pool_active() && !ops.pool_reserve(dev.main_session, n + 8, -1) {
            println!(
                "ERR KV pool full: the decoding lanes hold all {} cells of --kv-pool-tokens; try again when one finishes",
                ops.kv_total()
            );
            super::finish::flush();
            return -1;
        }

        let mut incoming_h: *mut c_void = std::ptr::null_mut();
        if winner == 2 {
            match conv.slot_take(parked_index) {
                Some(h) => incoming_h = h.cast(),
                None => winner = i8::from(resume > 0), // cannot happen; be safe
            }
        } else {
            slot_source = -1; // the parked match suppresses the slot source even when not taken
        }
        let eff_ck = if winner == 3 { slot_ck } else { -1 };
        let slot_sup = winner != 2 && ops.slot_supersedes(slot_source, eff_ck);
        if slot_sup && cache_enabled {
            let live_len = ops.main_state_get().map(|v| v[0]).unwrap_or(0);
            eprintln!(
                "talus serve: conversation cache: skip parking (superseded by slot {slot_source}; {live_len} -> {slot_tokens} tokens)"
            );
        }
        if (!from_live || winner == 2 || slot_source >= 0) && !pin_sibling && !slot_sup {
            // SAFETY: incoming_h is the handle slot_take handed out (null when not taken).
            let held = if !incoming_h.is_null() {
                conv.slot_handle_bytes(incoming_h.cast()) as usize
            } else {
                0
            };
            if conv.park_outgoing(held).is_err() {
                return -1; // ERR printed by the hook
            }
            ops.report_live();
        }

        if winner == 3 && slot_source >= 0 {
            // ---- the slot -> main move (generate.cpp:14418-14493).
            let t0 = Instant::now();
            let src = slot_source as usize;
            let cur_state = ops.main_state_get().unwrap_or([0, 0, 0]);
            match ops.copy_from_slot(slot_source, eff_ck) {
                Err(e) => {
                    eprintln!("talus batch: restoring slot {slot_source} failed ({e}); reading the prompt");
                    ops.checks_clear_main();
                    ops.main_live_set(&[], &[], cur_state[1] != 0, cur_state[2] != 0);
                    resume = 0;
                    from_live = false;
                }
                Ok(()) => {
                    ops.checks_clear_main();
                    let slot_partial = view.slot_read_bool_at(src, f.off_partial);
                    if eff_ck < 0 && slot_partial && ops.admit_slot_get() == slot_source as i64 {
                        resumed_from0 = view.slot_read_i64_at(src, f.off_partial_from0) != 0;
                        for i in 0..ops.checks_len(slot_source) {
                            let _ = ops.checks_push_slot(slot_source, i as i32);
                        }
                        view.slot_write_bool_at(src, f.off_partial, false);
                    }
                    let carry_chain = ops.pool_active() && !slot_partial;
                    // the live source: the checkpoint's ids/imgs, else the lane's own log.
                    let (live_ids, live_imgs): (Vec<i32>, Vec<(i64, u64)>);
                    if eff_ck >= 0 {
                        if let Some(cv4) = ops.checks_view(slot_source, eff_ck) {
                            // SAFETY: the checkpoint's ids/imgs live while the engine holds them.
                            live_ids = std::slice::from_raw_parts(
                                cv4[0] as *const i32,
                                cv4[1].max(0) as usize,
                            )
                            .to_vec();
                            live_imgs = img_pairs(cv4[2] as *const i64, cv4[3]);
                        } else {
                            live_ids = Vec::new();
                            live_imgs = Vec::new();
                        }
                        if !carry_chain {
                            let _ = ops.checks_push_slot(slot_source, eff_ck);
                            ops.checks_bump_used(-1);
                        }
                    } else {
                        let (p, l) = view.slot_vec_i32(src, f.off_ids);
                        live_ids = if p.is_null() || l <= 0 {
                            Vec::new()
                        } else {
                            // SAFETY: the slot's ids vector lives while the engine holds it.
                            std::slice::from_raw_parts(p, l as usize).to_vec()
                        };
                        let (ip, il) = view.slot_vec_i64(src, f.off_imgs);
                        live_imgs = img_pairs(ip, il);
                    }
                    ops.main_live_set(
                        &live_ids,
                        &live_imgs
                            .iter()
                            .flat_map(|k| [k.0, k.1 as i64])
                            .collect::<Vec<i64>>(),
                        cur_state[1] != 0,
                        cur_state[2] != 0,
                    );
                    // the Rust chain follows the same selection (generate.cpp:14450-14465).
                    let ref_ids64: Vec<i64> = live_ids.iter().map(|&x| x as i64).collect();
                    let ref_keys: Vec<super::conv_state::ImageKey> = live_imgs
                        .iter()
                        .map(|k| super::conv_state::ImageKey {
                            start: k.0,
                            hash: k.1,
                        })
                        .collect();
                    if eff_ck < 0 && !carry_chain {
                        conv.chain_select(0, slot_source + 1, 3, -1, &ref_ids64, &ref_keys, -1);
                    } else if eff_ck >= 0 && !carry_chain {
                        let ck_len = ops
                            .checks_view(slot_source, eff_ck)
                            .map(|v| v[1])
                            .unwrap_or(0);
                        conv.chain_select(
                            0,
                            slot_source + 1,
                            1,
                            ck_len,
                            &ref_ids64,
                            &ref_keys,
                            live_ids.len() as i64,
                        );
                    } else {
                        let stamp = if eff_ck >= 0 {
                            live_ids.len() as i64
                        } else {
                            -1
                        };
                        conv.chain_select(0, slot_source + 1, 2, -1, &ref_ids64, &ref_keys, stamp);
                    }
                    if carry_chain {
                        ops.checkpoints_carry_main(slot_source);
                        if eff_ck >= 0 {
                            let live_len = ops.main_state_get().map(|v| v[0]).unwrap_or(0);
                            ops.checks_bump_used(live_len);
                        }
                    }
                    resume = slot_tokens;
                    from_live = true;
                    ops.main_cvec_set(view.slot_read_bool_at(src, f.off_cvec));
                    if ops.pool_active() {
                        view.slot_write_bool_at(src, f.off_cached, false);
                        view.slot_vec_clear(src, f.off_imgs);
                        view.slot_vec_clear(src, f.off_checks);
                        if !ops.pool_reserve(dev.main_session, n + 8, -1) {
                            println!(
                                "ERR KV pool full: the decoding lanes hold all {} cells of --kv-pool-tokens; try again when one finishes",
                                ops.kv_total()
                            );
                            super::finish::flush();
                            return -1;
                        }
                    }
                    eprintln!(
                        "talus batch: slot {slot_source} -> main: {resume} tokens ({} in {:.1} ms; {} checkpoint{})",
                        if ops.pool_active() { "moved" } else { "copied" },
                        t0.elapsed().as_secs_f64() * 1000.0,
                        ops.checks_len_main(),
                        if ops.checks_len_main() == 1 { "" } else { "s" }
                    );
                }
            }
        }

        if winner == 2 {
            // ---- the parked restore (generate.cpp:14494-14552).
            if !ops.kvg_grow(parked_tokens + 256) {
                println!("ERR the K/V cannot grow to the parked conversation: no VRAM is left");
                super::finish::flush();
                return -1;
            }
            if ops.pool_active() && !ops.pool_reserve(dev.main_session, parked_tokens + 8, -1) {
                println!(
                    "ERR KV pool full: the decoding lanes hold all {} cells of --kv-pool-tokens; try again when one finishes",
                    ops.kv_total()
                );
                super::finish::flush();
                return -1;
            }
            // the mirrors first: the restore consumes the handle.
            let mut meta: Vec<i64> = Vec::new();
            // SAFETY: incoming_h is the handle slot_take handed out (winner == 2 guarantees non-null here).
            let need = conv.handle_meta(incoming_h.cast(), std::ptr::null_mut(), 0);
            if need < -1 {
                meta = vec![0i64; (-need) as usize];
                // SAFETY: the buffer spans (-need) i64s.
                conv.handle_meta(incoming_h.cast(), meta.as_mut_ptr(), meta.len());
            }
            let t0 = Instant::now();
            // SAFETY: begin_restore_main consumes incoming_h (Box::from_raw inside).
            let rr = conv.begin_restore_main(incoming_h.cast(), parked_live);
            if rr < 0 {
                return -1; // ERR printed by the hook
            }
            if rr == 0 {
                // invalid: the scanned main-chain resume stands (C++ rewrites `winner` here too; nothing reads it after).
            } else {
                // the meta stream: [cvec][k live ids][k imgs][k checks]; the export parses the checks half.
                let mut mi = 1usize; // skip cvec (the export re-reads it)
                let k_ids = if mi < meta.len() { meta[mi] } else { 0 };
                mi += 1 + k_ids.max(0) as usize;
                let k_imgs = if mi < meta.len() { meta[mi] } else { 0 };
                mi += 1 + (2 * k_imgs.max(0)) as usize;
                let live_i64: Vec<i64> = if k_ids > 0 {
                    meta[1..1 + k_ids as usize].to_vec()
                } else {
                    Vec::new()
                };
                let live_img_pairs: Vec<(i64, u64)> = {
                    let base = 1 + k_ids.max(0) as usize + 1;
                    meta[base..base + (2 * k_imgs.max(0)) as usize]
                        .chunks(2)
                        .map(|c| (c[0], c[1] as u64))
                        .collect()
                };
                let cur_state = ops.main_state_get().unwrap_or([0, 0, 0]);
                let cvec_flag = ops.checks_take_meta_main(&meta).unwrap_or(false);
                let _ = mi;
                ops.main_live_set(
                    &live_i64.iter().map(|&x| x as i32).collect::<Vec<i32>>(),
                    &live_img_pairs
                        .iter()
                        .flat_map(|k| [k.0, k.1 as i64])
                        .collect::<Vec<i64>>(),
                    cur_state[1] != 0,
                    cvec_flag,
                );
                resume = parked_tokens;
                from_live = parked_live;
                eprintln!(
                    "talus serve: conversation cache: restored {resume} tokens ({}) in {:.1} ms",
                    if from_live { "live" } else { "checkpoint" },
                    t0.elapsed().as_secs_f64() * 1000.0
                );
            }
        }

        conv.begin_pre(ids, resume, want_cvec);
        // the C++ metadata mirror follows the same cvec switch + prefix trim (generate.cpp:14554-14564).
        ops.cvec_mirror_switch(want_cvec);
        let req_pairs_i64: Vec<i64> = req_pairs.iter().flat_map(|k| [k.0, k.1 as i64]).collect();
        let ids_i32: Vec<i32> = ids.iter().map(|&x| x as i32).collect();
        ops.checks_trim_main(resume, &ids_i32, &req_pairs_i64);
        ops.main_live_ok_clear();
        if kvg_on {
            ops.kv_quiesce();
            let hold_on = std::env::var("STRATA_KV_GROW_HOLD")
                .map(|v| v != "0" && !v.is_empty())
                .unwrap_or(false);
            let longest = conv.slot_longest_tokens();
            if !ops.kvg_trim(n + 256, if hold_on { longest + 256 } else { 0 }) {
                println!("ERR the K/V could not give its VRAM back to the expert cache");
                super::finish::flush();
                return -1;
            }
        }
        ops.pool_shrink_main(n + 8);
        resumed_checkpoint = if from_live { 0 } else { resume };
        match conv.begin_post(resume, from_live) {
            Some(post_reread) => reread_to = post_reread,
            None => return -1, // ERR printed inside the hook
        }
        if resume == 0 {
            ops.checks_clear_main(); // the mirror: a zeroed session keeps no checkpoints
        }
        ops.trace_what(c"request", n, 0);
        if cfg.batch_mtp != 0 {
            ops.mtp_set_prompt_len(-1, n);
        }
        read_from = if reread_to > 0 { 0 } else { resume };
    }

    // ---- the tail (generate.cpp:14840-14921).
    let next_check = if reread_to > 0 || !req_ckpt {
        i64::MAX
    } else {
        resume + cfg_prompt_cache_every
    };
    let tail_saved = reread_to > 0 || !req_ckpt;
    ops.set_request_state(n, read_from, read_from, next_check, tail_saved);
    ops.resume_line(resume, read_from);
    ops.apply_pending(true);
    if ops.adapt_tick().is_err() {
        println!("ERR an adaptive refill failed");
        super::finish::flush();
        return -1;
    }

    // ---- the request's sampling (14860-14886; the seed fallback is a recorded deviation).
    let seed_eff = if sampling.seed != 0 {
        sampling.seed
    } else {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0)
    };
    let sp = SamplerParams {
        top_k: sampling.top_k,
        top_p: sampling.top_p,
        min_p: sampling.min_p.clamp(0.0, 1.0),
        temperature: sampling.temperature,
        min_keep: 0,
        penalty_last_n: sampling.penalty_last_n.max(0),
        penalty_repeat: sampling.penalty_repeat,
        penalty_freq: sampling.penalty_freq,
        penalty_present: sampling.penalty_present,
        seed: seed_eff,
        counter: 0,
        greedy: sampling.temperature <= 0.0,
        logit_bias: std::ptr::null(),
        gumbel: false,
    };
    if let Err(e) = ops.ver_set_logit_bias(bias) {
        println!("ERR {e}");
        super::finish::flush();
        return -1;
    }
    let _ = ops.ver_set_sampling(&sp);
    if cfg.batch_mtp != 0 {
        ops.mtp_set_draft_sampling(&sp);
    }
    ops.aux_cpus_apply(sampling.aux_cpus);
    ops.pcie_set(sampling.pcie_frac);
    ops.hist_apply(sampling.penalty_last_n as i64);

    let mut pin_at = -1i64;
    if req_pin > 0 {
        if cfg.prompt_cache < 3 || !req_ckpt {
            eprintln!(
                "talus serve: pin={req_pin} ignored: {}",
                if req_ckpt {
                    "it needs --prompt-cache 3 or more"
                } else {
                    "ckpt=0 keeps no checkpoint"
                }
            );
        } else if req_pin >= n - 1 {
            eprintln!(
                "talus serve: pin={req_pin} ignored: the prefix must be shorter than the prompt ({n} tokens)"
            );
        } else if req_pin > read_from {
            pin_at = req_pin;
        } else if !ops.pin_checkpoint(req_pin) {
            eprintln!(
                "talus serve: pin={req_pin}: the cache has no checkpoint there to pin (it resumed from {read_from})"
            );
        }
    }

    if !out_resume.is_null() {
        unsafe { *out_resume = resume };
    }
    if !out_read_from.is_null() {
        unsafe { *out_read_from = read_from };
    }
    if !out_resumed_from0.is_null() {
        unsafe { *out_resumed_from0 = c_int::from(resumed_from0) };
    }
    if !out_reread_to.is_null() {
        unsafe { *out_reread_to = reread_to };
    }
    if !out_pin_at.is_null() {
        unsafe { *out_pin_at = pin_at };
    }
    if !out_resumed_checkpoint.is_null() {
        unsafe { *out_resumed_checkpoint = resumed_checkpoint };
    }
    1
}

/// Step 2m-b: the Rust transcription of `serve_ctx.finish_request` (generate.cpp:15347-15634).
/// Returns 1 on success, -1 on error (ERR printed).
#[allow(clippy::too_many_arguments)]
pub unsafe fn finish_request(
    ops: &BatchOps,
    view: &BatchView,
    cfg: &BatchConfig,
    conv: &mut ConvServe,
    cur: &[i64],
    cancelled: bool,
    nf_hit: bool,
    req_ckpt: bool,
    produced_n: i64,
    n_prompt_req: i64,
    resume: i64,
    prompt_ms: f64,
    decode_ms: f64,
    finish_reason: &str,
    draft_accepted: i64,
    draft_offered: i64,
    sfx_windows: i64,
    sfx_ok: i64,
    sfx_drafts: i64,
    chain_windows: i64,
    chain_ok: i64,
    chain_drafts: i64,
    dec_windows: i64,
    consumed: &[i32],
    pp_exact: bool,
    pp_reached: i64,
    lookup_chain: i32,
) -> c_int {
    if let Err(e) = unsafe { ops.wait_commit() } {
        println!("ERR {e}");
        let _ = std::io::Write::flush(&mut std::io::stdout());
        return -1;
    }
    let rreq = ops.rreq_stats();
    let ds = ops.drive_stats();
    let (ver_ms_wait, ver_ms_pool) = ops.ver_ms();
    let src = ops.src_stats();

    let dec_timing = std::env::var_os("STRATA_DECODE_TIMING").is_some();
    if dec_timing && dec_windows > 0 {
        let w = dec_windows as f64;
        let l = f64::from(cfg.n_layers);
        let sw_now = if ds.ajob_on != 0 {
            ds.a_swapped
        } else {
            rreq.adapt_nswaps
        };
        eprintln!(
            "talus decode timing: {dec_windows} windows, avg T {:.2}, {:.2} tokens/window, {:.2} ms/window = \
             verify {:.2} (GPU-reach wait {:.2} + per-layer host {:.2} [plan {:.2} actq {:.2} jobs {:.2} \
             CPU {:.2}] + stage {:.2}) + commit/emit {:.2} + draft {:.2}; per layer-window: CPU experts \
             {:.2} ({:.2} entries), VRAM hits {:.2}, PCIe {:.2}; adapt wait {:.2} join {:.2}, {:.1} swaps/window",
            rreq.dec_t as f64 / w,
            produced_n as f64 / w,
            decode_ms / w,
            rreq.dt_run / w,
            (ver_ms_wait - rreq.ds0_wait) / w,
            (ver_ms_pool - rreq.ds0_pool) / w,
            (ds.multi_misses as f64 - rreq.ds0_misses as f64) * 0.0 + 0.0, // plan/actq/jobs/run below
            0.0,
            0.0,
            0.0,
            (rreq.ver_ms_host - rreq.ds0_host) / w,
            rreq.dt_commit / w,
            rreq.dt_draft / w,
            (ds.multi_misses - rreq.ds0_misses) as f64 / (w * l),
            (ds.multi_entries - rreq.ds0_entries) as f64 / (w * l),
            (ds.cache_hits - rreq.ds0_hits) as f64 / (w * l),
            (ds.pcie_experts - rreq.ds0_pcie) as f64 / (w * l),
            rreq.dt_adapt_wait / w,
            rreq.dt_adapt_join / w,
            (sw_now - rreq.dt_sw0) as f64 / w,
        );
    }

    conv.finish(
        consumed, cur, cancelled, nf_hit, req_ckpt, pp_exact, pp_reached,
    );
    // Keep C++ live mirror in sync for move_live_to_slot / later clear.
    let live_pairs: Vec<i64> = conv
        .live_imgs
        .iter()
        .flat_map(|k| [k.start, k.hash as i64])
        .collect();
    ops.main_live_set(&conv.live, &live_pairs, conv.live_ok, rreq.cvec_cached != 0);

    let req_hits = ds.cache_hits - rreq.decode_hits0;
    let req_look = (ds.cache_hits + ds.multi_entries - rreq.decode_look0).max(0);
    let req_offload = ds.offload_entries - rreq.offload0;
    let fresh = n_prompt_req - resume;
    let read_n = if cancelled {
        (pp_reached - resume).clamp(0, fresh)
    } else {
        fresh
    };
    let chain_txt = if lookup_chain > 0 {
        format!(" {chain_ok} {chain_drafts} {sfx_ok} {sfx_drafts} {dec_windows}")
    } else {
        String::new()
    };
    println!(
        "DONE {produced_n} {n_prompt_req} {prompt_ms:.1} {decode_ms:.1} {finish_reason} \
         {draft_accepted} {draft_offered} {resume} {req_hits} {req_look} {} {} {:.1} {read_n} {req_offload}{chain_txt}",
        src.ram_reads - rreq.ram0,
        src.file_reads - rreq.files0,
        (src.file_read_bytes.saturating_sub(rreq.file_bytes0)) as f64 / 1e6,
    );
    let _ = std::io::Write::flush(&mut std::io::stdout());

    let admit_slot = ops.admit_slot_get() as i32;
    if admit_slot >= 0 {
        let p_end = n_prompt_req;
        let mut cont = !cancelled
            && produced_n == 1
            && rreq.admit_max_new > 1
            && finish_reason == "length"
            && conv.live.len() as i64 == p_end;
        let tc0 = Instant::now();
        if cont {
            let mut err_buf = [0u8; 512];
            let has_img = !conv.live_imgs.is_empty();
            if ops.move_live_to_slot(admit_slot, has_img, &mut err_buf) <= 0 {
                let msg = unsafe {
                    std::ffi::CStr::from_ptr(err_buf.as_ptr().cast())
                        .to_string_lossy()
                        .into_owned()
                };
                eprintln!("talus serve: batch admission failed: {msg}");
                cont = false;
                if ops.pool_active() {
                    conv.main_drop();
                }
            }
        }
        if cont {
            let live_ids = conv.live.clone();
            let live_imgs = conv.live_imgs.clone();
            ops.admit_slot_init(
                admit_slot,
                p_end,
                rreq.last_out_tok,
                rreq.admit_max_new,
                rreq.req_ignore_eos != 0,
                rreq.cvec_cached != 0,
                &live_ids,
            );
            if cfg.batch_mtp != 0 {
                let mut act = 1i32;
                for bi in 0..view.n_slots() {
                    if bi as i32 != admit_slot && view.slot_active(bi) {
                        act += 1;
                    }
                }
                let base_t = if cfg.mtp_max_t > 0 {
                    cfg.mtp_max_t as i32
                } else {
                    cfg.spec
                };
                let slot_mtp_t = base_t.min(cfg.k_verify_max_t_base);
                let cap = if act == 1 {
                    slot_mtp_t
                } else if act == 2 {
                    4.min(slot_mtp_t)
                } else if act <= 4 {
                    3.min(slot_mtp_t)
                } else {
                    (ops.max_t() / act).clamp(2, slot_mtp_t)
                };
                let want_d = (cap - 1).max(1);
                let _ = ops.set_max_drafts(admit_slot, want_d);
                if let (Some(drafts_ptr), Some(n_drafts_ptr)) = (
                    view.slot_draft_ptr(admit_slot as usize),
                    view.slot_n_drafts_ptr(admit_slot as usize),
                ) {
                    let drafts = unsafe {
                        std::slice::from_raw_parts_mut(
                            drafts_ptr,
                            view.facts().k_verify_max_t as usize,
                        )
                    };
                    if let Err(e) = ops.draft_first(
                        admit_slot,
                        ops.final_r(),
                        rreq.last_out_tok,
                        p_end - 1,
                        drafts,
                        cfg.spec_min_p as f32,
                        n_drafts_ptr,
                    ) {
                        eprintln!("talus batch: MTP admission for slot {admit_slot} failed: {e}");
                        return -1;
                    }
                    view.slot_write_bool_at(
                        admit_slot as usize,
                        view.facts().off_draft_ready,
                        true,
                    );
                }
            }
            let ref64: Vec<i64> = live_ids.iter().map(|&t| i64::from(t)).collect();
            if ops.pool_active() {
                conv.chain_select(admit_slot + 1, 0, 2, -1, &ref64, &live_imgs, -1);
                conv.main_drop();
            } else {
                let mut best_len: i64 = -1;
                for c in &conv.checks {
                    if c.ids.len() < live_ids.len()
                        && (best_len < 0 || c.ids.len() as i64 > best_len)
                        && c.ids == live_ids[..c.ids.len()]
                        && c.imgs
                            == live_imgs
                                .iter()
                                .filter(|k| k.start < c.ids.len() as i64)
                                .copied()
                                .collect::<Vec<_>>()
                    {
                        best_len = c.ids.len() as i64;
                    }
                }
                if best_len >= 0 {
                    conv.chain_select(admit_slot + 1, 0, 1, best_len, &ref64, &live_imgs, -1);
                } else {
                    conv.chain_select(admit_slot + 1, 0, 3, -1, &ref64, &live_imgs, -1);
                }
            }
            eprintln!(
                "talus batch: slot {admit_slot} takes {} tokens ({} in {:.1} ms)",
                live_ids.len(),
                if ops.pool_active() { "moved" } else { "copied" },
                tc0.elapsed().as_secs_f64() * 1000.0,
            );
        } else {
            ops.admit_slot_clear();
        }
        println!("BADM {admit_slot} {}", i32::from(cont));
        let _ = std::io::Write::flush(&mut std::io::stdout());
    }

    ops.pool_report();
    let read_txt = if cancelled {
        format!("{read_n} of {fresh}")
    } else {
        format!("{fresh}")
    };
    eprintln!(
        "talus serve: prompt {n_prompt_req} tokens = {resume} reused + {read_txt} read in {prompt_ms:.0} ms ({:.1} tok/s), \
         {produced_n} generated in {decode_ms:.0} ms ({:.1} tok/s), drafts accepted {draft_accepted} of {draft_offered}, {} checkpoints{}",
        if prompt_ms > 0.0 {
            1000.0 * read_n as f64 / prompt_ms
        } else {
            0.0
        },
        if decode_ms > 0.0 {
            1000.0 * produced_n as f64 / decode_ms
        } else {
            0.0
        },
        conv.checks.len(),
        if cancelled { " (cancelled)" } else { "" },
    );
    if req_look > 0 {
        let off = if req_offload > 0 {
            format!(
                "; {req_offload} more read by the GPU over PCIe or from another GPU ({:.1}% of all {} routed)",
                100.0 * req_offload as f64 / (req_look + req_offload) as f64,
                req_look + req_offload
            )
        } else {
            String::new()
        };
        eprintln!(
            "talus serve: decode expert cache hit rate: {:.1}% ({req_hits} hits / {req_look} lookups){off}",
            100.0 * req_hits as f64 / req_look as f64,
        );
    }
    if src.complement_ready != 0 {
        eprintln!(
            "talus serve: resident RAM: {:.2} GiB of experts in RAM, {} exchanged with the VRAM tier, {} blob reads from the file",
            src.resident_bytes as f64 / 1073741824.0,
            src.exchanges,
            src.file_reads,
        );
    }
    if rreq.kv_mode_ram != 0 {
        eprintln!(
            "talus serve: KV streaming: {:.2}% of {} block reads hit VRAM, {:.1} MiB read from RAM{}",
            if rreq.qsa_look != 0 {
                100.0 * (rreq.qsa_look - rreq.qsa_miss) as f64 / rreq.qsa_look as f64
            } else {
                100.0
            },
            rreq.qsa_look,
            rreq.qsa_miss as f64 * 4224.0 / 1048576.0,
            if rreq.qsa_over != 0 {
                " - OVERFLOW (too few resident cells)"
            } else {
                ""
            },
        );
    }
    if sfx_windows > 0 {
        eprintln!(
            "talus serve: suffix drafts: {sfx_windows} windows, {sfx_ok} of {sfx_drafts} drafts accepted"
        );
    }
    if lookup_chain > 0 {
        eprintln!(
            "talus serve: lookup chain: {chain_windows} of {dec_windows} windows, {chain_ok} of {chain_drafts} chained drafts accepted"
        );
    }
    1
}
