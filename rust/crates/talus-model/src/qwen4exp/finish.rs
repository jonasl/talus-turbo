//! Step 2f-B2: the Rust transcription of `serve_ctx.slot_prefill_finish` (generate.cpp). The wire output
//! (BPT/BPDONE/BPADMIT/BPERR) is byte-identical to the C++ closure's printfs, and every state write goes through
//! the same pf_* offsets + forwarders the C++ path uses - so the two are interchangeable mid-run. The C++ closure
//! stays as the fallback (engine.rs routes through `shared_ops`) until generate.cpp dies.

use std::ffi::{c_int, CStr};
use std::io::Write;
use std::sync::OnceLock;

use super::batch::{BatchConfig, BatchDev, BatchOps, BatchView, MuGuard, PoolMultiFn};
use super::verify_mtp::{SamplerParams, TkP4SlotDraftReq};

/// TALUS_EXACT_RESEND (default on; first char '0'/'f'/'F' = off) - the C++ closure's `exact_resend_on`.
pub(super) fn exact_resend_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| match std::env::var("TALUS_EXACT_RESEND") {
        Ok(v) => !(v.starts_with('0') || v.starts_with(['f', 'F'])),
        Err(_) => true,
    })
}

/// The wire's vision-tails suffix (" vision_ms=...[ vision_prep_ms=...]"), empty when vms < 0 (the C++ vms_tails).
fn vms_tails(vms: f64, vprep: f64) -> String {
    if vms < 0.0 {
        return String::new();
    }
    let mut s = format!(" vision_ms={:.1}", vms);
    if vprep >= 0.0 {
        s += &format!(" vision_prep_ms={:.1}", vprep);
    }
    s
}

pub(super) fn flush() {
    let _ = std::io::stdout().flush();
}

/// #879: the non-finite-logits termination both sampling branches share (stderr line + BPDONE nonfinite + BPADMIT).
unsafe fn nan_end(
    ops: &BatchOps,
    view: &BatchView,
    dev: &BatchDev,
    slot: i32,
    pf_n: i64,
    resume: i64,
    p: i64,
) -> i32 {
    eprintln!(
        "talus batch: non-finite logits (#879) in slot {slot} at position {p}: it ends \
(BPDONE nonfinite) and the next request reads its prompt from token 0"
    );
    ops.set_nan_flush();
    let fresh = std::cmp::max(0i64, pf_n - resume);
    let vms = view.slot_read_f64_at(slot as usize, view.facts().off_pf_vms);
    let vprep = view.slot_read_f64_at(slot as usize, view.facts().off_pf_vprep);
    let pf_ms = view.slot_read_f64_at(slot as usize, view.facts().off_pf_ms);
    println!(
        "BPDONE {slot} {pf_n} {:.1} 0.0 nonfinite {resume} {fresh}{}",
        pf_ms,
        vms_tails(vms, vprep),
    );
    println!("BPADMIT {slot} 0");
    flush();
    clear_pf(ops, view, dev, slot);
    1
}

/// The closure's clear_pf: slot back to idle, prefill state wiped, the slot's K/V released + reported (the C++
/// lambda does release+report inside itself - failure paths must not leak the reservation).
unsafe fn clear_pf(ops: &BatchOps, view: &BatchView, dev: &BatchDev, slot: i32) {
    let f = view.facts();
    let sl = slot as usize;
    view.slot_write_bool_at(sl, f.off_prefilling, false);
    view.slot_write_bool_at(sl, f.off_cached, false);
    let _ = ops.clear_slot(slot, 1); // imgs/checks/end_ckpt (the non-trivial members)
    view.slot_write_bool_at(sl, f.off_pf_exact_end, false);
    view.slot_write_bool_at(sl, f.off_pf_head_from_r, false);
    for off in [
        f.off_pf_final_r,
        f.off_pf_ids,
        f.off_pf_live,
        f.off_pf_cuts,
        f.off_pf_imgs,
        f.off_pf_img_rows,
        f.off_pf_row_ptr,
    ] {
        // SAFETY: every offset names a live trivially-destructible vector object inside the row.
        unsafe { view.slot_vec_clear(sl, off) };
    }
    view.slot_write_f64_at(sl, f.off_pf_vms, -1.0);
    view.slot_write_f64_at(sl, f.off_pf_vprep, -1.0);
    if !dev.slot_sessions.is_null() {
        // SAFETY: dev.slot_sessions spans the slot array; pool_release dereferences the SessionState*.
        ops.pool_release(unsafe { *dev.slot_sessions.add(slot as usize) });
    }
    ops.pool_report();
}

/// The closure's `slot_prefill_finish`. Returns >= 0 on its success paths, -1 when the slot is not prefilling.
#[allow(clippy::too_many_arguments)]
pub unsafe fn slot_prefill_finish(
    ops: &BatchOps,
    view: &BatchView,
    dev: &BatchDev,
    cfg: &BatchConfig,
    slot: i32,
    pf_ms: f64,
    vision_ms: f64,
    vision_prep_ms: f64,
) -> i32 {
    let f = view.facts();
    let sl = slot as usize;
    if !view.slot_read_bool_at(sl, f.off_prefilling) {
        return -1;
    }
    view.slot_write_f64_at(sl, f.off_pf_ms, pf_ms);
    view.slot_write_f64_at(sl, f.off_pf_vms, vision_ms);
    view.slot_write_f64_at(sl, f.off_pf_vprep, vision_prep_ms);

    let td0 = std::time::Instant::now();
    let pf_n = view.slot_read_i64_at(sl, f.off_pf_n);
    let p = pf_n - 1;
    // pf_ids is the slot's own prompt-token log at this position (the prefill wrote it).
    let x = view.slot_vec_i64_at(sl, f.off_pf_ids, p) as i32;
    let out_tok: i32; // every branch assigns it before the wire line (or returns)

    let cv = ops.end_ckpt_view(slot);
    let exact_hit = view.slot_read_bool_at(sl, f.off_pf_exact_end) && cv[0] == 1 && cv[1] == pf_n;
    let sp = match ops.slot_sampling(slot) {
        Ok(s) => s,
        Err(_) => return -1, // the export only fails on a bad slot; C++ would have indexed out of bounds
    };
    let pf_pen = sp.penalty_last_n > 0
        && (sp.penalty_repeat != 1.0 || sp.penalty_freq != 0.0 || sp.penalty_present != 0.0);
    let pf_hist_n: i32 = if pf_pen {
        std::cmp::min(sp.penalty_last_n, cfg.k_penalty_window_cap)
    } else {
        0
    };
    if pf_pen {
        if !ops.penalty_history(slot, x, pf_hist_n) {
            println!("BPERR {slot} prefill penalty history H2D failed");
            flush();
            clear_pf(ops, view, dev, slot);
            return 0;
        }
    } else {
        let _ = ops.set_history(std::ptr::null(), 0);
    }

    // ---- the sampling tree: exact-hit cache / head-from-R / one verify row -------------------------------
    if exact_hit {
        ops.set_slot_sampling(slot, &sp);
        if (sp.greedy || sp.temperature <= 0.0) && !pf_pen {
            out_tok = cv[2] as i32; // the cached greedy token
        } else {
            let mut spu = sp;
            spu.penalty_last_n = pf_hist_n;
            // SAFETY: exact_hit implies cv[4] is the cache's logit row (built at vocab width).
            match ops.sample_host(cv[4] as *const f32, &spu, p) {
                Ok(t) => out_tok = t,
                Err(e) => {
                    println!("BPERR {slot} {e}");
                    flush();
                    clear_pf(ops, view, dev, slot);
                    return 0;
                }
            }
        }
        ops.pf_live_push(slot, x);
    } else if view.slot_read_bool_at(sl, f.off_pf_head_from_r)
        && view.slot_vec_bytes_at(sl, f.off_pf_final_r) == dev.r_stride * 4
    {
        ops.set_slot_sampling(slot, &sp);
        let mut spu = sp;
        spu.penalty_last_n = pf_hist_n;
        ops.apply_pending(false);
        let (rptr, rlen) = view.slot_vec_f32(sl, f.off_pf_final_r);
        if rlen > 0 {
            // SAFETY: the slice spans the vector's live floats while the engine holds it.
            if !ops.upload_final_r(0, unsafe {
                std::slice::from_raw_parts(rptr, rlen as usize)
            }) {
                println!("BPERR {slot} prefill head R upload failed");
                flush();
                clear_pf(ops, view, dev, slot);
                return 0;
            }
        }
        match ops.run_head(&spu, p) {
            Ok((t, nf)) => {
                out_tok = t;
                if nf {
                    let resume = view.slot_read_i64_at(sl, f.off_pf_resume);
                    return nan_end(ops, view, dev, slot, pf_n, resume, p);
                }
            }
            Err(e) => {
                println!("BPERR {slot} {e}");
                flush();
                clear_pf(ops, view, dev, slot);
                return 0;
            }
        }
        ops.pf_live_push(slot, x);
    } else {
        ops.set_slot_sampling(slot, &sp);
        ops.drive_reset();
        ops.apply_pending(false);
        let rows = [slot];
        let tok = [x];
        let pos = [p];
        let mut outb = [0i32; 1];
        let pool_fn: PoolMultiFn = Some(std::mem::transmute::<
            *mut std::ffi::c_void,
            unsafe extern "C" fn(
                *mut std::ffi::c_void,
                *const f32,
                *const i32,
                i64,
                i64,
                *mut f32,
                i64,
            ),
        >(dev.win_pool_fn));
        let run_rc = ops.run_slot_rows(
            &rows[..1],
            &tok[..1],
            &pos[..1],
            pool_fn,
            dev.win_pool_user,
            &mut outb,
        );
        let ds = ops.drive_stats();
        if run_rc.is_err() || ds.failed != 0 {
            // C++: `!run_slot_rows(...) || drive.d.failed`, and the latch's message wins when present.
            let msg = match (run_rc, ds.failed != 0 && !ds.fail.is_null()) {
                (_, true) => {
                    // SAFETY: the engine's latched failure message.
                    CStr::from_ptr(ds.fail).to_string_lossy().into_owned()
                }
                (Err(e), false) => e,
                (Ok(()), false) => "batch window failed".to_string(),
            };
            println!("BPERR {slot} {msg}");
            flush();
            clear_pf(ops, view, dev, slot);
            return 0;
        }
        if ops.nonfinite(0) {
            let resume = view.slot_read_i64_at(sl, f.off_pf_resume);
            return nan_end(ops, view, dev, slot, pf_n, resume, p);
        }
        if let Err(e) = ops.commit_slots() {
            println!("BPERR {slot} {e}");
            flush();
            clear_pf(ops, view, dev, slot);
            return 0;
        }
        if let Err(e) = ops.wait_commit() {
            println!("BPERR {slot} {e}");
            flush();
            clear_pf(ops, view, dev, slot);
            return 0;
        }
        out_tok = outb[0];
        ops.pf_live_push(slot, x);
    }

    // ---- the wire line + the exact-end cache build ---------------------------------------------------------
    let dec_ms = td0.elapsed().as_secs_f64() * 1000.0;
    let eos = !view.slot_read_bool_at(sl, f.off_pf_ignore_eos)
        && ops.eos(cfg).contains(&(out_tok as i64));
    let cont = !eos && view.slot_read_i64_at(sl, f.off_pf_max_new) > 1 && pf_n < cfg.max_context;
    let fin = if eos { "stop" } else { "length" };
    let resume = view.slot_read_i64_at(sl, f.off_pf_resume);
    let fresh = std::cmp::max(0i64, pf_n - resume);
    println!("BPT {slot} {out_tok}");
    println!(
        "BPDONE {slot} {pf_n} {:.1} {:.1} {fin} {resume} {fresh}{}",
        pf_ms,
        dec_ms,
        vms_tails(vision_ms, vision_prep_ms),
    );
    flush();

    let req_ckpt = view.slot_read_bool_at(sl, f.off_pf_req_ckpt);
    let tainted = view.slot_read_bool_at(sl, f.off_tainted);
    if !exact_hit
        && exact_resend_on()
        && cfg.prompt_cache > 0
        && req_ckpt
        && !tainted
        && view.slot_vec_bytes_at(sl, f.off_pf_imgs) == 0
    {
        let greedy = sp.greedy || sp.temperature <= 0.0;
        ops.end_ckpt_build(slot, out_tok, greedy, 0);
    }

    // ---- the row pointers the admission paths write through (the slot's draft array + n_drafts) ------------
    let drafts_ptr = view
        .slot_row_mut(sl)
        .map(|r| unsafe { r.add(f.off_draft as usize).cast::<c_int>() })
        .unwrap_or(std::ptr::null_mut());
    let n_drafts_ptr = view
        .slot_row_mut(sl)
        .map(|r| unsafe { r.add(f.off_n_drafts as usize).cast::<c_int>() })
        .unwrap_or(std::ptr::null_mut());

    if cont {
        if cfg.batch_mtp != 0 {
            let n_slots = view.n_slots() as i32;
            let mut act = 1i32;
            for bi in 0..n_slots {
                if bi != slot && view.slot_active(bi as usize) {
                    act += 1;
                }
            }
            let slot_mtp_t = std::cmp::min(
                if cfg.mtp_max_t > 0 {
                    cfg.mtp_max_t
                } else {
                    cfg.spec as i64
                },
                cfg.k_verify_max_t_base as i64,
            );
            let bmax = ops.max_t() as i64;
            // C++'s two non-1 branches are the same clamp - collapsed.
            let cap = if act <= 1 {
                slot_mtp_t
            } else {
                std::cmp::min(std::cmp::max(bmax / act as i64, 2), slot_mtp_t)
            };
            let want_d = std::cmp::max(1i64, cap - 1);
            let coupled = ops.slot_coupled(slot).unwrap_or(false);
            if act <= cfg.dflash_batch_max_c && !coupled {
                let r_rows = if exact_hit {
                    std::ptr::null()
                } else {
                    ops.final_r()
                };
                let req = TkP4SlotDraftReq {
                    slot,
                    // SAFETY: dev.slot_mtp spans the slot array (g_batch_mtp_ptrs); the row pointers name the
                    // slot's own draft array / n_drafts field.
                    slot_mtp: unsafe { *dev.slot_mtp.add(slot as usize) },
                    r_rows,
                    tokens: &out_tok,
                    p: pf_n - 1,
                    keep: 1,
                    max_drafts: want_d as i32,
                    min_p: cfg.spec_min_p as f32,
                    drafts: drafts_ptr,
                    n_drafts: n_drafts_ptr,
                };
                if let Err(e) = ops.draft_slots(&[req]) {
                    println!("BPERR {slot} DFlash2 admission failed: {e}");
                    flush();
                    clear_pf(ops, view, dev, slot);
                    return 0;
                }
            } else {
                let _ = ops.set_max_drafts(slot, want_d as i32);
                if exact_hit {
                    // SAFETY: cv[3] is the cache's final_R row (hc*n_embd floats) while the engine holds it.
                    let rptr = cv[3] as *const f32;
                    if !rptr.is_null()
                        && !ops.upload_final_r(0, unsafe {
                            std::slice::from_raw_parts(rptr, dev.r_stride as usize)
                        })
                    {
                        println!("BPERR {slot} MTP exact-end R upload failed");
                        flush();
                        clear_pf(ops, view, dev, slot);
                        return 0;
                    }
                }
                // SAFETY: the drafts slice spans the row's draft array (kVerifyMaxT ints); n_drafts_out names the
                // row's own counter.
                let drafts = unsafe {
                    std::slice::from_raw_parts_mut(drafts_ptr, f.k_verify_max_t as usize)
                };
                if let Err(e) = ops.draft_first(
                    slot,
                    ops.final_r(),
                    out_tok,
                    pf_n - 1,
                    drafts,
                    cfg.spec_min_p as f32,
                    n_drafts_ptr,
                ) {
                    println!("BPERR {slot} MTP admission failed: {e}");
                    flush();
                    clear_pf(ops, view, dev, slot);
                    return 0;
                }
            }
            view.slot_write_bool_at(sl, f.off_draft_ready, true);
        }
        // ---- the admitted transition ----------------------------------------------------------------------
        let live_len = view.slot_vec_bytes_at(sl, f.off_pf_live) / 4;
        view.slot_write_bool_at(sl, f.off_prefilling, false);
        view.slot_write_bool_at(sl, f.off_pf_exact_end, false);
        view.slot_write_bool_at(sl, f.off_active, true);
        view.slot_write_bool_at(sl, f.off_stop, false);
        view.slot_write_i32_at(sl, f.off_x, out_tok);
        view.slot_write_i64_at(sl, f.off_p, pf_n);
        view.slot_write_i64_at(sl, f.off_produced, 1);
        view.slot_write_i64_at(
            sl,
            f.off_max_new,
            view.slot_read_i64_at(sl, f.off_pf_max_new),
        );
        ops.t0_reset(slot);
        ops.ids_take_pf_live(slot); // ids = move(pf_live)
        view.slot_write_bool_at(sl, f.off_cached, false);
        ops.imgs_set(slot, live_len);
        for off in [
            f.off_pf_ids,
            f.off_pf_cuts,
            f.off_pf_imgs,
            f.off_pf_img_rows,
            f.off_pf_row_ptr,
            f.off_pf_final_r,
        ] {
            // SAFETY: trivially-destructible vector objects inside the row (pf_live was moved out above).
            unsafe { view.slot_vec_clear(sl, off) };
        }
        view.slot_write_f64_at(sl, f.off_pf_vms, -1.0);
        view.slot_write_f64_at(sl, f.off_pf_vprep, -1.0);
        view.slot_write_bool_at(sl, f.off_pf_head_from_r, false);
        println!("BPADMIT {slot} 1");
    } else {
        // ---- the ended transition --------------------------------------------------------------------------
        let live_len = view.slot_vec_bytes_at(sl, f.off_pf_live) / 4;
        view.slot_write_bool_at(sl, f.off_prefilling, false);
        view.slot_write_bool_at(sl, f.off_pf_exact_end, false);
        view.slot_write_bool_at(sl, f.off_pf_head_from_r, false);
        // SAFETY: pf_final_R is a trivially-destructible vector object inside the row.
        unsafe { view.slot_vec_clear(sl, f.off_pf_final_r) };
        view.slot_write_bool_at(sl, f.off_active, false);
        ops.ids_take_pf_live(slot); // ids = move(pf_live)
        let cached = cfg.prompt_cache > 0 && !tainted;
        view.slot_write_bool_at(sl, f.off_cached, cached);
        view.slot_write_i64_at(sl, f.off_used, ops.used_bump());
        if cached {
            ops.imgs_set(slot, live_len);
        } else {
            // SAFETY: imgs is a trivially-destructible vector object inside the row.
            unsafe { view.slot_vec_clear(sl, f.off_imgs) };
        }
        for off in [
            f.off_pf_ids,
            f.off_pf_cuts,
            f.off_pf_imgs,
            f.off_pf_img_rows,
            f.off_pf_row_ptr,
        ] {
            // SAFETY: as above.
            unsafe { view.slot_vec_clear(sl, off) };
        }
        view.slot_write_f64_at(sl, f.off_pf_vms, -1.0);
        view.slot_write_f64_at(sl, f.off_pf_vprep, -1.0);
        if !cached {
            let _ = ops.clear_slot(slot, 1); // checks/end_ckpt (imgs already empty)
            if !dev.slot_sessions.is_null() {
                // SAFETY: dev.slot_sessions spans the slot array; pool_release dereferences the SessionState*.
                ops.pool_release(unsafe { *dev.slot_sessions.add(slot as usize) });
            }
        }
        println!("BPADMIT {slot} 0");
    }
    ops.pool_report();
    flush();
    1
}

/// strata::kernels::penalty_rows (header-inline, host-side): row t of `out` (T = window.len() rows of h slots) is
/// the last h tokens of tail[0..n_tail) followed by window[0..=t], newest LAST, -1 in the unused front slots.
fn penalty_rows(tail: &[i32], window: &[i32], h: usize, out: &mut [i32]) {
    for t in 0..window.len() {
        let row = &mut out[t * h..(t + 1) * h];
        let avail = tail.len() as i64 + t as i64 + 1; // tail + window[0..=t]
        let take = std::cmp::min(h as i64, avail).max(0) as usize;
        for x in row.iter_mut().take(h - take) {
            *x = -1;
        }
        for j in 0..take {
            let i = avail - take as i64 + j as i64; // index into the (tail, window) concatenation
            row[h - take + j] = if i < tail.len() as i64 {
                tail[i as usize]
            } else {
                window[(i - tail.len() as i64) as usize]
            };
        }
    }
}

/// The batched closure's clear_pf: like the single one minus pf_head_from_R/pf_final_R (the batch path never sets
/// them), plus the same K/V release + report.
unsafe fn clear_pf_batch(ops: &BatchOps, view: &BatchView, dev: &BatchDev, slot: i32) {
    let f = view.facts();
    let sl = slot as usize;
    view.slot_write_bool_at(sl, f.off_prefilling, false);
    view.slot_write_bool_at(sl, f.off_pf_exact_end, false);
    view.slot_write_bool_at(sl, f.off_cached, false);
    let _ = ops.clear_slot(slot, 1); // imgs/checks/end_ckpt
    for off in [
        f.off_pf_ids,
        f.off_pf_live,
        f.off_pf_cuts,
        f.off_pf_imgs,
        f.off_pf_img_rows,
        f.off_pf_row_ptr,
    ] {
        // SAFETY: trivially-destructible vector objects inside the row.
        unsafe { view.slot_vec_clear(sl, off) };
    }
    view.slot_write_f64_at(sl, f.off_pf_vms, -1.0);
    view.slot_write_f64_at(sl, f.off_pf_vprep, -1.0);
    if !dev.slot_sessions.is_null() {
        // SAFETY: dev.slot_sessions spans the slot array; pool_release dereferences the SessionState*.
        ops.pool_release(unsafe { *dev.slot_sessions.add(slot as usize) });
    }
    ops.pool_report();
}

/// Step 2f-B3: the Rust transcription of serve_ctx.slot_prefill_finish_batch - one verify window across up to
/// kVerifyMaxTBase slots, deferred wait_commit after MTP admission, per-slot tails. Wire-identical to the C++
/// closure; the C++ path stays as engine.rs's fallback until generate.cpp dies.
#[allow(clippy::too_many_arguments)]
pub unsafe fn slot_prefill_finish_batch(
    ops: &BatchOps,
    view: &BatchView,
    dev: &BatchDev,
    cfg: &BatchConfig,
    slots: &[i32],
    pf_ms_arr: &[f64],
    vms_arr: &[f64],
    vprep_arr: &[f64],
) -> i32 {
    let f = view.facts();
    let n = slots.len();
    if n < 1 || n > cfg.k_verify_max_t_base as usize {
        return -1;
    }

    // ---- head: per-slot state writes + the packed window rows ------------------------------------------
    let bmax = ops.max_t() as i64;
    let kvtb = cfg.k_verify_max_t_base as i64;
    let mut first = vec![0i64; n];
    let mut rem = vec![0i64; n];
    let mut at = vec![0i64; n];
    let mut sps: Vec<SamplerParams> = Vec::with_capacity(n);
    let mut srows: Vec<i32> = Vec::new(); // C++'s s_arr: the slot each row belongs to
    let mut rows: Vec<i32> = Vec::new();
    let mut pos: Vec<i64> = Vec::new();
    let mut s_total = 0i64;
    for i in 0..n {
        let slot = slots[i];
        let sl = slot as usize;
        view.slot_write_f64_at(sl, f.off_pf_ms, pf_ms_arr[i]);
        view.slot_write_f64_at(sl, f.off_pf_vms, vms_arr[i]);
        view.slot_write_f64_at(sl, f.off_pf_vprep, vprep_arr[i]);
        at[i] = view.slot_read_i64_at(sl, f.off_pf_read_at);
        let pf_n_i = view.slot_read_i64_at(sl, f.off_pf_n);
        rem[i] = pf_n_i - at[i];
        if rem[i] < 1 || rem[i] > kvtb || s_total + rem[i] > bmax {
            return -1; // C++ returns mid-loop after the writes above - mirrored exactly
        }
        first[i] = s_total;
        let sp = match ops.slot_sampling(slot) {
            Ok(s) => s,
            Err(_) => return -1,
        };
        if !ops.set_slot_sampling(slot, &sp) {
            return -1; // C++'s ver.set_slot_sampling is void; the export only fails outside the batch region
        }
        sps.push(sp);
        for j in 0..rem[i] {
            // pf_ids is the slot's prompt-token log at these positions (the prefill wrote them).
            srows.push(slot);
            rows.push(view.slot_vec_i64_at(sl, f.off_pf_ids, at[i] + j) as i32);
            pos.push(at[i] + j);
            s_total += 1;
        }
    }

    // ---- the shared penalty upload (rows span each slot's window slice of `rows`) -----------------------
    let td0 = std::time::Instant::now();
    let pen_active = |sp: &SamplerParams| {
        sp.penalty_last_n > 0
            && (sp.penalty_repeat != 1.0 || sp.penalty_freq != 0.0 || sp.penalty_present != 0.0)
    };
    let mut batch_hist_n = 0i32;
    for i in 0..n {
        if pen_active(&sps[i]) {
            batch_hist_n = std::cmp::max(
                batch_hist_n,
                std::cmp::min(sps[i].penalty_last_n, cfg.k_penalty_window_cap),
            );
        }
    }
    if batch_hist_n > 0 {
        let hn = batch_hist_n as usize;
        let mut hist = vec![0i32; (s_total * batch_hist_n as i64) as usize];
        for i in 0..n {
            if !pen_active(&sps[i]) {
                continue;
            }
            let sl = slots[i] as usize;
            // pf_live is the slot's live token log while the prefill holds it.
            let (lp, ll) = view.slot_vec_i32(sl, f.off_pf_live);
            let tail_n = std::cmp::min(at[i], ll);
            let tail = if tail_n > 0 {
                // SAFETY: the slice spans pf_live's first tail_n ints.
                unsafe { std::slice::from_raw_parts(lp, tail_n as usize) }
            } else {
                &[]
            };
            penalty_rows(
                tail,
                &rows[first[i] as usize..(first[i] + rem[i]) as usize],
                hn,
                // the slice spans this slot's rows inside hist (hn ints each)
                &mut hist[(first[i] * batch_hist_n as i64) as usize
                    ..((first[i] + rem[i]) * batch_hist_n as i64) as usize],
            );
        }
        if ops.upload_hist(&hist).is_err() {
            for i in 0..n {
                println!(
                    "BPERR {} prefill batch penalty history H2D failed",
                    slots[i]
                );
                clear_pf_batch(ops, view, dev, slots[i]);
            }
            flush();
            return 0;
        }
        let _ = ops.set_history(dev.d_hist.cast::<i32>(), batch_hist_n);
    } else {
        let _ = ops.set_history(std::ptr::null(), 0);
    }

    // ---- the window --------------------------------------------------------------------------------------
    ops.drive_reset();
    ops.apply_pending(false);
    let mut outb = vec![0i32; s_total as usize];
    let pool_fn: PoolMultiFn = Some(std::mem::transmute::<
        *mut std::ffi::c_void,
        unsafe extern "C" fn(
            *mut std::ffi::c_void,
            *const f32,
            *const i32,
            i64,
            i64,
            *mut f32,
            i64,
        ),
    >(dev.win_pool_fn));
    let run_rc = ops.run_slot_rows(&srows, &rows, &pos, pool_fn, dev.win_pool_user, &mut outb);
    let ds = ops.drive_stats();
    if run_rc.is_err() || ds.failed != 0 {
        let msg = match (run_rc, ds.failed != 0 && !ds.fail.is_null()) {
            (_, true) => {
                // SAFETY: the engine's latched failure message.
                CStr::from_ptr(ds.fail).to_string_lossy().into_owned()
            }
            (Err(e), false) => e,
            (Ok(()), false) => "batch window failed".to_string(),
        };
        for i in 0..n {
            println!("BPERR {} {msg}", slots[i]);
            clear_pf_batch(ops, view, dev, slots[i]);
        }
        flush();
        return 0;
    }
    if let Err(e) = ops.commit_slots() {
        for i in 0..n {
            println!("BPERR {} {e}", slots[i]);
            clear_pf_batch(ops, view, dev, slots[i]);
        }
        flush();
        return 0;
    }

    // ---- per-slot tails ----------------------------------------------------------------------------------
    let run_ms = td0.elapsed().as_secs_f64() * 1000.0;
    let mut is_nf = vec![false; n];
    let mut is_cont = vec![false; n];
    let mut out_toks = vec![0i32; n];
    let mut cont_idx: Vec<usize> = Vec::new();
    for i in 0..n {
        let slot = slots[i];
        let sl = slot as usize;
        let pf_n = view.slot_read_i64_at(sl, f.off_pf_n);
        let resume = view.slot_read_i64_at(sl, f.off_pf_resume);
        let mut nf = false;
        for r in first[i]..first[i] + rem[i] {
            nf |= ops.nonfinite(r as i32);
        }
        is_nf[i] = nf;
        if nf {
            eprintln!(
                "talus batch: non-finite logits (#879) in slot {slot} at position {}: it ends \
(BPDONE nonfinite) and the next request reads its prompt from token 0",
                pf_n - 1
            );
            ops.set_nan_flush();
            let fresh = std::cmp::max(0i64, pf_n - resume);
            println!(
                "BPDONE {slot} {pf_n} {:.1} 0.0 nonfinite {resume} {fresh}{}",
                pf_ms_arr[i],
                vms_tails(vms_arr[i], vprep_arr[i]),
            );
            println!("BPADMIT {slot} 0");
            clear_pf_batch(ops, view, dev, slot);
            continue;
        }
        // SAFETY: pf_ids[pf_n-1] is the last prompt token (the window's fed-back tail).
        let last_tok = view.slot_vec_i64_at(sl, f.off_pf_ids, pf_n - 1) as i32;
        ops.pf_live_push(slot, last_tok);
        view.slot_write_i64_at(sl, f.off_pf_read_at, pf_n);
        view.slot_write_i64_at(sl, f.off_pf_reached, pf_n);
        let dec_ms = if rem[i] > 1 {
            run_ms / rem[i] as f64
        } else {
            run_ms
        };
        if rem[i] > 1 {
            let new_pf_ms = view.slot_read_f64_at(sl, f.off_pf_ms) + (run_ms - dec_ms);
            view.slot_write_f64_at(sl, f.off_pf_ms, new_pf_ms);
            let tps = if new_pf_ms > 0.0 {
                1000.0 * std::cmp::max(1i64, pf_n - 1 - resume) as f64 / new_pf_ms
            } else {
                0.0
            };
            println!("BPP {slot} {} {pf_n} {:.0} {:.1}", pf_n - 1, new_pf_ms, tps);
        }
        let out_tok = outb[(first[i] + rem[i] - 1) as usize];
        out_toks[i] = out_tok;
        let eos = !view.slot_read_bool_at(sl, f.off_pf_ignore_eos)
            && ops.eos(cfg).contains(&(out_tok as i64));
        let cont =
            !eos && view.slot_read_i64_at(sl, f.off_pf_max_new) > 1 && pf_n < cfg.max_context;
        is_cont[i] = cont;
        if cont {
            cont_idx.push(i);
        }
        let fin = if eos { "stop" } else { "length" };
        let fresh = std::cmp::max(0i64, pf_n - resume);
        println!("BPT {slot} {out_tok}");
        println!(
            "BPDONE {slot} {pf_n} {:.1} {:.1} {fin} {resume} {fresh}{}",
            view.slot_read_f64_at(sl, f.off_pf_ms),
            dec_ms,
            vms_tails(vms_arr[i], vprep_arr[i]),
        );
    }
    flush();

    // ---- MTP admission (deferred: wait_commit comes after) ----------------------------------------------
    let n_cont = cont_idx.len();
    if n_cont > 0 && cfg.batch_mtp != 0 {
        let mut existing_act = 0i32;
        for bi in 0..view.n_slots() {
            if view.slot_active(bi) {
                existing_act += 1;
            }
        }
        let act = existing_act + n_cont as i32;
        let slot_mtp_t = std::cmp::min(
            if cfg.mtp_max_t > 0 {
                cfg.mtp_max_t
            } else {
                cfg.spec as i64
            },
            cfg.k_verify_max_t_base as i64,
        );
        // C++'s ladder: dflash branch first, then the act==2/act<=4 rungs.
        let cap = if act <= 1 {
            slot_mtp_t
        } else if (act as i64) <= cfg.dflash_batch_max_c as i64 {
            std::cmp::min(std::cmp::max(bmax / act as i64, 2), slot_mtp_t)
        } else if act == 2 {
            std::cmp::min(4, slot_mtp_t)
        } else if act <= 4 {
            std::cmp::min(3, slot_mtp_t)
        } else {
            std::cmp::min(std::cmp::max(bmax / act as i64, 2), slot_mtp_t)
        };
        let want_d = std::cmp::max(1i64, cap - 1);
        let mut any_coupled = false;
        for &idx in &cont_idx {
            if ops.slot_coupled(slots[idx]).unwrap_or(false) {
                any_coupled = true;
                break;
            }
        }
        let use_df = n_cont >= 1 && (act as i64) <= cfg.dflash_batch_max_c as i64 && !any_coupled;
        let mut merr = String::new();
        let mut mtp_ok = true;
        // SAFETY: ops.final_r() is the window's R base while the engine holds it; r_rows offsets index rows of
        // dev.r_stride floats each (the C++ does the same arithmetic on ver.final_R_all()).
        let r_base = ops.final_r();
        if (n_cont >= 2 || use_df) && !any_coupled {
            let mut nxts: Vec<Vec<i32>> = Vec::with_capacity(n_cont);
            let mut reqs: Vec<TkP4SlotDraftReq> = Vec::with_capacity(n_cont);
            for &idx in &cont_idx {
                let b = slots[idx];
                let sl = b as usize;
                let mut nxt = Vec::with_capacity(rem[idx] as usize);
                for j in 0..rem[idx] - 1 {
                    nxt.push(view.slot_vec_i64_at(sl, f.off_pf_ids, at[idx] + j + 1) as i32);
                }
                nxt.push(out_toks[idx]);
                let drafts_ptr = view
                    .slot_row_mut(sl)
                    .map(|r| r.add(f.off_draft as usize).cast::<c_int>())
                    .unwrap_or(std::ptr::null_mut());
                let n_drafts_ptr = view
                    .slot_row_mut(sl)
                    .map(|r| r.add(f.off_n_drafts as usize).cast::<c_int>())
                    .unwrap_or(std::ptr::null_mut());
                reqs.push(TkP4SlotDraftReq {
                    slot: b,
                    // SAFETY: dev.slot_mtp spans the slot array (g_batch_mtp_ptrs).
                    slot_mtp: unsafe { *dev.slot_mtp.add(b as usize) },
                    r_rows: unsafe { r_base.add((first[idx] * dev.r_stride) as usize) },
                    tokens: nxt.as_ptr(),
                    p: at[idx],
                    keep: rem[idx] as i32,
                    max_drafts: want_d as i32,
                    min_p: cfg.spec_min_p as f32,
                    drafts: drafts_ptr,
                    n_drafts: n_drafts_ptr,
                });
                nxts.push(nxt);
            }
            match ops.draft_slots(&reqs) {
                Ok(()) => {}
                Err(e) => {
                    merr = e;
                    mtp_ok = false;
                }
            }
        } else {
            for &idx in &cont_idx {
                let b = slots[idx];
                let sl = b as usize;
                if rem[idx] > 1 {
                    let mut nxt = Vec::with_capacity((rem[idx] - 1) as usize);
                    for j in 0..rem[idx] - 1 {
                        nxt.push(view.slot_vec_i64_at(sl, f.off_pf_ids, at[idx] + j + 1) as i32);
                    }
                    if let Err(e) = ops.mtp_prefill(
                        b,
                        unsafe { r_base.add((first[idx] * dev.r_stride) as usize) },
                        &nxt,
                        rem[idx] - 1,
                        at[idx],
                    ) {
                        merr = e;
                        mtp_ok = false;
                    }
                }
                if mtp_ok {
                    let _ = ops.set_max_drafts(b, want_d as i32);
                    // SAFETY: the drafts slice spans the row's draft array (kVerifyMaxT ints).
                    let drafts = unsafe {
                        std::slice::from_raw_parts_mut(
                            view.slot_row_mut(sl)
                                .map(|r| r.add(f.off_draft as usize).cast::<c_int>())
                                .unwrap_or(std::ptr::null_mut()),
                            f.k_verify_max_t as usize,
                        )
                    };
                    let n_drafts_ptr = view
                        .slot_row_mut(sl)
                        .map(|r| r.add(f.off_n_drafts as usize).cast::<c_int>())
                        .unwrap_or(std::ptr::null_mut());
                    if let Err(e) = ops.draft_first(
                        b,
                        unsafe {
                            r_base.add(((first[idx] + rem[idx] - 1) * dev.r_stride) as usize)
                        },
                        out_toks[idx],
                        view.slot_read_i64_at(sl, f.off_pf_n) - 1,
                        drafts,
                        cfg.spec_min_p as f32,
                        n_drafts_ptr,
                    ) {
                        merr = e;
                        mtp_ok = false;
                    }
                }
            }
        }
        if !mtp_ok {
            let _ = ops.wait_commit(); // C++: (void)ver.wait_commit(wc_err) - drain before the error lines
            for &idx in &cont_idx {
                println!("BPERR {} MTP admission failed: {merr}", slots[idx]);
                clear_pf_batch(ops, view, dev, slots[idx]);
            }
            flush();
            return 0;
        }
    }
    if let Err(e) = ops.wait_commit() {
        for i in 0..n {
            if !is_nf[i] {
                println!("BPERR {} {e}", slots[i]);
                clear_pf_batch(ops, view, dev, slots[i]);
            }
        }
        flush();
        return 0;
    }

    // ---- final per-slot transitions -----------------------------------------------------------------------
    for i in 0..n {
        if is_nf[i] {
            continue;
        }
        let slot = slots[i];
        let sl = slot as usize;
        let req_ckpt = view.slot_read_bool_at(sl, f.off_pf_req_ckpt);
        let tainted = view.slot_read_bool_at(sl, f.off_tainted);
        if exact_resend_on()
            && cfg.prompt_cache > 0
            && req_ckpt
            && !tainted
            && view.slot_vec_bytes_at(sl, f.off_pf_imgs) == 0
            && (cfg.batch_mtp == 0 || is_cont[i] || rem[i] == 1)
        {
            let last_row = first[i] + rem[i] - 1;
            let greedy = sps[i].greedy || sps[i].temperature <= 0.0;
            ops.end_ckpt_build(slot, out_toks[i], greedy, last_row);
        }
        if is_cont[i] {
            view.slot_write_bool_at(sl, f.off_draft_ready, cfg.batch_mtp != 0);
            let live_len = view.slot_vec_bytes_at(sl, f.off_pf_live) / 4;
            view.slot_write_bool_at(sl, f.off_prefilling, false);
            view.slot_write_bool_at(sl, f.off_pf_exact_end, false);
            view.slot_write_bool_at(sl, f.off_active, true);
            view.slot_write_bool_at(sl, f.off_stop, false);
            view.slot_write_i32_at(sl, f.off_x, out_toks[i]);
            view.slot_write_i64_at(sl, f.off_p, view.slot_read_i64_at(sl, f.off_pf_n));
            view.slot_write_i64_at(sl, f.off_produced, 1);
            view.slot_write_i64_at(
                sl,
                f.off_max_new,
                view.slot_read_i64_at(sl, f.off_pf_max_new),
            );
            ops.t0_reset(slot);
            ops.ids_take_pf_live(slot); // ids = move(pf_live)
            view.slot_write_bool_at(sl, f.off_cached, false);
            ops.imgs_set(slot, live_len);
            for off in [
                f.off_pf_ids,
                f.off_pf_cuts,
                f.off_pf_imgs,
                f.off_pf_img_rows,
                f.off_pf_row_ptr,
            ] {
                // SAFETY: trivially-destructible vector objects inside the row.
                unsafe { view.slot_vec_clear(sl, off) };
            }
            view.slot_write_f64_at(sl, f.off_pf_vms, -1.0);
            view.slot_write_f64_at(sl, f.off_pf_vprep, -1.0);
            println!("BPADMIT {slot} 1");
        } else {
            let live_len = view.slot_vec_bytes_at(sl, f.off_pf_live) / 4;
            view.slot_write_bool_at(sl, f.off_prefilling, false);
            view.slot_write_bool_at(sl, f.off_pf_exact_end, false);
            view.slot_write_bool_at(sl, f.off_active, false);
            ops.ids_take_pf_live(slot); // ids = move(pf_live)
            let cached = cfg.prompt_cache > 0 && !tainted;
            view.slot_write_bool_at(sl, f.off_cached, cached);
            view.slot_write_i64_at(sl, f.off_used, ops.used_bump());
            if cached {
                ops.imgs_set(slot, live_len);
            } else {
                // SAFETY: imgs is a trivially-destructible vector object inside the row.
                unsafe { view.slot_vec_clear(sl, f.off_imgs) };
            }
            for off in [
                f.off_pf_ids,
                f.off_pf_cuts,
                f.off_pf_imgs,
                f.off_pf_img_rows,
                f.off_pf_row_ptr,
            ] {
                // SAFETY: as above.
                unsafe { view.slot_vec_clear(sl, off) };
            }
            view.slot_write_f64_at(sl, f.off_pf_vms, -1.0);
            view.slot_write_f64_at(sl, f.off_pf_vprep, -1.0);
            if !cached {
                let _ = ops.clear_slot(slot, 1); // checks/end_ckpt (imgs already empty)
                if !dev.slot_sessions.is_null() {
                    // SAFETY: dev.slot_sessions spans the slot array; pool_release dereferences the SessionState*.
                    ops.pool_release(unsafe { *dev.slot_sessions.add(slot as usize) });
                }
            }
            println!("BPADMIT {slot} 0");
        }
    }
    ops.pool_report();
    flush();
    1
}

/// Step 2f-B4: the Rust transcription of serve_ctx.slot_prefill_cancel - under batch_mu (the overlap worker takes
/// the same mutex around decode slices), BPDONE with the reason + BPADMIT 0, then the slot's clears + K/V release.
/// `reason` null prints "cancel" (the C++'s `reason ? reason : "cancel"`).
pub unsafe fn slot_prefill_cancel(
    ops: &BatchOps,
    view: &BatchView,
    dev: &BatchDev,
    slot: i32,
    reason: *const std::ffi::c_char,
    pf_ms: f64,
    reached: i64,
    vision_ms: f64,
    vprep: f64,
) {
    // SAFETY: no Rust path holds batch_mu on this thread when a cancel runs (they fire between steps).
    let _mu = unsafe { MuGuard::new(ops) };
    let f = view.facts();
    let sl = slot as usize;
    if !view.slot_read_bool_at(sl, f.off_prefilling) {
        return; // the guard unlocks on drop
    }
    view.slot_write_f64_at(sl, f.off_pf_ms, pf_ms);
    view.slot_write_i64_at(sl, f.off_pf_reached, reached);
    view.slot_write_f64_at(sl, f.off_pf_vms, vision_ms);
    view.slot_write_f64_at(sl, f.off_pf_vprep, vprep);
    let pf_n = view.slot_read_i64_at(sl, f.off_pf_n);
    let resume = view.slot_read_i64_at(sl, f.off_pf_resume);
    let fresh = std::cmp::max(0i64, pf_n - resume);
    let read_n = (reached - resume).clamp(0, fresh); // i64::clamp: lo <= hi always (fresh >= 0)
    let reason_str = if reason.is_null() {
        std::borrow::Cow::Borrowed("cancel")
    } else {
        // SAFETY: the caller's CString outlives the call.
        std::borrow::Cow::Owned(
            unsafe { CStr::from_ptr(reason) }
                .to_string_lossy()
                .into_owned(),
        )
    };
    println!(
        "BPDONE {slot} {pf_n} {:.1} 0.0 {reason_str} {resume} {read_n}{}",
        pf_ms,
        vms_tails(vision_ms, vprep),
    );
    println!("BPADMIT {slot} 0");
    flush();
    view.slot_write_bool_at(sl, f.off_partial, false);
    clear_pf_batch(ops, view, dev, slot); // same clears + release + report as the C++ body's tail
}

#[cfg(test)]
mod tests {
    use super::*;

    /// vms_tails mirrors the C++ formatter byte for byte (the empty case, vision only, both fields).
    #[test]
    fn vms_tails_matches_the_cpp_formatter() {
        assert_eq!(vms_tails(-1.0, -1.0), "");
        assert_eq!(vms_tails(12.34, -1.0), " vision_ms=12.3");
        assert_eq!(vms_tails(0.0, 4.56), " vision_ms=0.0 vision_prep_ms=4.6");
    }

    /// penalty_rows mirrors strata::kernels::penalty_rows: hand-computed from the C++ loop (tail=[7,8], newest
    /// last, -1 front when the history is short).
    #[test]
    fn penalty_rows_matches_the_kernel() {
        let tail = [7i32, 8];
        let window = [5i32, 6];
        // h=3 (exact): row0 = [7,8,5], row1 = [8,5,6]
        let mut out = [0i32; 6];
        penalty_rows(&tail, &window, 3, &mut out);
        assert_eq!(out, [7, 8, 5, 8, 5, 6]);
        // h=5 (short history): front slots -1; row1 takes 4 (avail=4)
        let mut out = [0i32; 10];
        penalty_rows(&tail, &window, 5, &mut out);
        assert_eq!(out, [-1, -1, 7, 8, 5, -1, 7, 8, 5, 6]);
        // empty tail: the window alone, front-filled
        let mut out = [0i32; 6];
        penalty_rows(&[], &[5, 6], 3, &mut out);
        assert_eq!(out, [-1, -1, 5, -1, 5, 6]);
    }

    /// The env rule: unset = on; '0'/'f'/'F' first char = off; anything else = on.
    #[test]
    fn exact_resend_rule() {
        // OnceLock caches the process env, so only the current value is observable - assert it parses sanely.
        let v = std::env::var("TALUS_EXACT_RESEND");
        let expect = match &v {
            Ok(s) => !(s.starts_with('0') || s.starts_with(['f', 'F'])),
            Err(_) => true,
        };
        assert_eq!(exact_resend_on(), expect);
    }
}
