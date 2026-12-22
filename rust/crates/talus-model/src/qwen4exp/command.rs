//! Step 2h-b: the Rust transcription of `serve_ctx.pre_command` (generate.cpp:13952-14214) - the per-command
//! preamble plus the session/evict delegation. The SAVE/RESTORE session branch and the idle-evict main clear are
//! already Rust-owned (ConvServe::session_command / ConvServe::evict_idle); the preamble runs over the 2h-a op
//! surface. The C++ closure stays as engine.rs's fallback until generate.cpp dies. Deviation: the ~210-line C++
//! SAVE/RESTORE fallback body after the `p5_hooks.session` call is dead with the hooks installed and is not ported.

use super::batch::BatchOps;
use super::conv_state::serve::ConvServe;

/// Step 2h-b: the Rust transcription of serve_ctx.pre_command. Mirrors the C export's contract: <0 = fatal (the
/// engine stops), 0 = consumed (skip this request), 1 = proceed to begin_request. `conv` must be Some - engine.rs
/// only takes the native path when ConvServe is up; both the session branch and the idle-evict clear live there.
pub unsafe fn pre_command(ops: &BatchOps, conv: &mut ConvServe, line: &str, is_quit: i32) -> i32 {
    // generate.cpp:13953-13957 - the idle-evict path (is_quit == 2): the p5 evict_idle clear + evict_all_idle.
    if is_quit == 2 {
        conv.evict_idle();
        ops.evict_all_idle_now();
        return 0;
    }

    // generate.cpp:13959 - BSTOP/BYIELD are consumed without touching any state.
    if line.starts_with("BSTOP ") || line.starts_with("BYIELD") {
        return 0;
    }
    // generate.cpp:13960-13966 - the VRAM command (prints its own ERR, then consumed).
    if line.starts_with("VRAM") {
        let verr = ops.vram_command_run(line);
        if !verr.is_empty() {
            println!("ERR {verr}");
            super::finish::flush();
        }
        return 0;
    }
    // generate.cpp:13967-13970 - the adaptive refill tick (the drain variant pre_command runs per command).
    if !ops.pre_adapt_tick_drain() {
        println!("ERR an adaptive refill failed");
        super::finish::flush();
        return -1;
    }
    // generate.cpp:13971-13973 - the periodic expert-profile save (the C++ condition carries !is_quit).
    if is_quit == 0 {
        ops.profile_save_periodic();
    }
    // generate.cpp:13974 - a quit command stops here (before the per-request reset + session branch).
    if is_quit != 0 {
        return 0;
    }
    // generate.cpp:13975-13991 - the per-request low-VRAM warning (#2065, one-shot).
    ops.low_vram_warning();
    // generate.cpp:13992-13996 - clear the stop request + the Rust driver's stop flag + the engine's error string.
    ops.pre_reset_state();

    // generate.cpp:13997-14213 - SAVE/RESTORE; every other command proceeds to begin_request (return 1).
    if line.starts_with("SAVE ") || line.starts_with("RESTORE ") {
        if line.starts_with("RESTORE ") {
            ops.solo_ckpt_reset(); // generate.cpp:13998
        }
        // The C++ fallback body after the hook call is dead with p5 hooks installed; the native path calls
        // ConvServe directly - session_command wraps session_body in the same set_busy(1)/set_busy(0) guard.
        return conv.session_command(line);
    }
    1
}
