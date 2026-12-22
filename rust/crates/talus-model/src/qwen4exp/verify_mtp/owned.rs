//! Pure-Rust owned `Verifier` and `MtpDrafter` arena layouts, device allocations, and
//! [`talus_hip::GraphRegistry`] ownership (Cut 3B step 3).
//!
//! Mirrors the 256-byte-rounded bump carve order of `verify_mtp/setup.rs` (`ver_arena_sizes`
//! and `mtp_arena_sizes`) without depending on `qwen4exp_r2v.cpp`, `strata::core::Verifier`, or
//! `strata::core::MtpDrafter`.

use std::ffi::c_void;

use hip_sys::{hipFree, hipStream_t};
use talus_core_api::DeviceId;
use talus_hip::{DeviceBuf, GraphRegistry};

use crate::qwen4exp::session::{
    gr_workspace_bytes, qsa_decode_attn_scratch_floats, qsa_selection_width,
    shared_expert_scratch_bytes, K_STEP_COUNT, K_TOPK_MAX_CELLS, NG_HC_DIM, NG_HIST,
};
use crate::qwen4exp::skeleton::Qwen4ExpModelConfig;

/// Number of carved device buffer slots in `Verifier` (`TK_R2V_VER_ARENA`).
pub const VER_ARENA_SLOTS: usize = 63;
/// Number of carved device buffer slots in `MtpDrafter` (`TK_R2V_MTP_ARENA`).
pub const MTP_ARENA_SLOTS: usize = 51;

#[inline]
const fn round_up_256(bytes: u64) -> u64 {
    (bytes + 255) & !255u64
}

/// Inputs required to size a Rust-owned `Verifier` arena without C++ `VerFacts`.
#[derive(Clone, Copy, Debug)]
pub struct VerifierArenaSpec {
    pub cfg: Qwen4ExpModelConfig,
    pub max_t: i32,
    pub max_cells: i64,
    pub max_blob: u64,
    pub plan_i32: i64,
    pub q8_1_bytes: u64,
    pub q8_1_il_bytes: u64,
    pub hit_grouped_scratch: u64,
    pub native_expert_scratch: u64,
    pub argmax_scratch: u64,
}

impl VerifierArenaSpec {
    /// Exact byte sizes of each of the 63 `Verifier` device arena slots before 256-byte rounding.
    pub fn slot_sizes(&self) -> [u64; VER_ARENA_SLOTS] {
        let c = &self.cfg;
        let t = self.max_t.max(1) as u64;
        let n = c.n_embd as u64;
        let hc = c.hc as u64;
        let k = c.n_expert_used as u64;
        let ch = c.ssm_conv_channels as u64;
        let zv = c.ssm_value_dim as u64;
        let hv = c.ssm_v_heads as u64;
        let nh = c.n_head as u64;
        let hd = c.head_dim as u64;
        let nkv = c.n_head_kv as u64;
        let iq = c.idx_q_heads as u64;
        let id = c.idx_key_dim as u64;
        let ng = c.n_gdn_layers() as u64;
        let nq = c.n_qsa_layers() as u64;
        let hs = NG_HIST * NG_HC_DIM;
        let ts = (c.idx_block.max(1) as u64 - 1) * id;
        let sc = K_STEP_COUNT as u64;
        let max_blocks = (self.max_cells / c.idx_block.max(1) + 2) as u64;
        let cap = qsa_selection_width(K_TOPK_MAX_CELLS, c.idx_top_k, c.idx_block) as u64;
        let asf = qsa_decode_attn_scratch_floats(cap as i64, c.n_head);
        let nff = c.n_ff as u64;
        let (i4, f4) = (4u64, 4u64);
        [
            t * i4,                                                   // tok_
            t * sc * i4,                                              // step_
            t * (nh + nkv + iq) * i4,                                 // pos_
            (2 + t) * i4,                                             // commit_
            t * n * f4,                                               // ple_
            t * n * f4,                                               // emb_
            t * hc * n * f4,                                          // R_
            t * n * f4,                                               // mixed_
            t * n * f4,                                               // bo_
            t * hc * f4,                                              // inj_
            t * hc * f4,                                              // inj2_
            t * c.hc_lr as u64 * f4,                                  // lo_
            t * hc * f4,                                              // rs_
            t * hc * n * f4,                                          // xn_
            self.q8_1_bytes,                                          // xq_
            self.q8_1_bytes,                                          // sh_xq_
            self.q8_1_il_bytes,                                       // xil_
            ng * t * ch * f4,                                         // qkv_L_
            ng * t * ch * f4,                                         // h_L_
            ng * t * hv * f4,                                         // gate_L_
            ng * t * hv * f4,                                         // beta_L_
            t * zv * f4,                                              // z_
            t * zv * f4,                                              // y_
            t * zv * f4,                                              // y_dummy_
            t * nh * 2 * hd * f4,                                     // qfull_
            t * nh * hd * f4,                                         // qcur_
            t * nkv * hd * f4,                                        // kcur_
            t * nkv * hd * f4,                                        // vcur_
            nq * t * id * f4,                                         // idx_raw_L_
            t * iq * id * f4,                                         // qidx_
            t * max_blocks * f4,                                      // scores_
            t * cap * i4,                                             // sel_
            t * nh * hd * f4,                                         // attn_
            t * nh * hd * f4,                                         // attn32_
            t * asf * f4,                                             // attn_scratch_
            nq * ts * f4,                                             // tail_snap_
            t * c.n_expert as u64 * f4,                               // logits_
            t * k * f4,                                               // w_
            t * k * i4,                                               // ids_
            t * n * f4,                                               // shared_
            t * k * n * f4,                                           // parts_
            t * k * n * f4,                                           // hit_out_
            t * k * i4,                                               // hit_slot_
            t * k * i4,                                               // hit_dst_
            4 * i4,                                                   // hit_count_
            2 * (self.plan_i32 as u64 + 16) * i4,                     // plan_
            16 * self.max_blob,                                       // staging_
            t * (n / 32) * 34,                                        // hit_xq_
            t * (n / 32) * f4,                                        // hit_xs_
            t * (n / 32) * 36,                                        // nat_xq_
            self.hit_grouped_scratch.max(self.native_expert_scratch), // hit_scratch_
            t * n * f4,                                               // head_mixed_
            hc * f4,                                                  // head_inj_
            t * n * 2,                                                // sh_bf16_
            t * nff * f4,                                             // sh_gate_
            t * nff * f4,                                             // sh_up_
            (t + 4) * f4,                                             // sh_g_
            t * c.n_vocab as u64 * f4,                                // head_logits_
            self.argmax_scratch,                                      // arg_scratch_
            4 * i4,                                                   // one_
            t * hs * f4,                                              // hist_snap_
            t * NG_HC_DIM * f4,                                       // ple_key_
            t * n * f4,                                               // ple_val_
        ]
    }

    /// Total 256-byte-rounded byte offsets and arena size.
    pub fn layout(&self) -> ([u64; VER_ARENA_SLOTS], u64) {
        let sizes = self.slot_sizes();
        let mut offsets = [0u64; VER_ARENA_SLOTS];
        let mut used = 0u64;
        for (i, &sz) in sizes.iter().enumerate() {
            offsets[i] = used;
            used += round_up_256(sz);
        }
        (offsets, used)
    }
}

/// Rust-owned `Verifier` device arena and HIP graph registry (replaces C++ `Verifier` storage).
pub struct OwnedVerifierArena {
    pub arena: DeviceBuf<u8>,
    pub total_bytes: u64,
    pub ptrs: [*mut c_void; VER_ARENA_SLOTS],
    pub graphs: GraphRegistry,
}

// SAFETY: device pointers reference `self.arena` owned by this struct.
unsafe impl Send for OwnedVerifierArena {}

impl OwnedVerifierArena {
    pub fn alloc(
        device: DeviceId,
        spec: &VerifierArenaSpec,
        stream: hipStream_t,
    ) -> Result<Self, String> {
        let (offsets, total_bytes) = spec.layout();
        let arena = DeviceBuf::<u8>::alloc(device, total_bytes as usize)
            .map_err(|e| format!("verifier arena hipMalloc({total_bytes}): {e}"))?;
        let base = arena.as_mut_ptr();
        let mut ptrs = [std::ptr::null_mut(); VER_ARENA_SLOTS];
        for (i, &off) in offsets.iter().enumerate() {
            ptrs[i] = unsafe { base.add(off as usize) }.cast();
        }
        Ok(Self {
            arena,
            total_bytes,
            ptrs,
            graphs: GraphRegistry::new(stream),
        })
    }

    pub fn slot(&self, idx: usize) -> *mut c_void {
        self.ptrs[idx]
    }

    /// Capture a verify/decode window graph into this arena's Rust-owned [`GraphRegistry`].
    ///
    /// # Safety
    /// `self.graphs`'s stream must be valid and `body` must only enqueue capture-safe launches
    /// (for example `decode::WindowRecorder::record_window`).
    pub unsafe fn capture_window<F>(&mut self, kind: i32, t: i32, body: F) -> Result<(), String>
    where
        F: FnOnce(),
    {
        self.graphs.record(kind, t, body)
    }

    /// Launch a previously captured window graph and wait up to `timeout_ms` via `hipEventQuery`.
    ///
    /// # Safety
    /// Same safety contract as [`GraphRegistry::launch`].
    pub unsafe fn launch_window(&self, kind: i32, t: i32, timeout_ms: u64) -> Result<(), String> {
        self.graphs.launch(kind, t, timeout_ms)
    }
}

/// Inputs required to size a Rust-owned `MtpDrafter` arena without C++ `MtpFacts`.
#[derive(Clone, Copy, Debug)]
pub struct MtpArenaSpec {
    pub cfg: Qwen4ExpModelConfig,
    pub max_t: i32,
    pub max_cells: i64,
    pub q8_1_bytes: u64,
    pub hit_grouped_scratch: u64,
    pub argmax_scratch: u64,
    pub top_scratch: u64,
}

impl MtpArenaSpec {
    /// Exact byte sizes of each of the 51 `MtpDrafter` device arena slots before 256-byte rounding.
    pub fn slot_sizes(&self) -> [u64; MTP_ARENA_SLOTS] {
        let c = &self.cfg;
        let t = self.max_t.max(1) as u64;
        let n = c.n_embd as u64;
        let hc = c.hc as u64;
        let k = c.n_expert_used as u64;
        let nh = c.n_head as u64;
        let hd = c.head_dim as u64;
        let nkv = c.n_head_kv as u64;
        let cap = qsa_selection_width(K_TOPK_MAX_CELLS, c.idx_top_k, c.idx_block) as u64;
        let asf = qsa_decode_attn_scratch_floats(cap as i64, c.n_head);
        let gr_ws = gr_workspace_bytes(c);
        let shared = shared_expert_scratch_bytes(c.n_ff);
        let (i4, f4) = (4u64, 4u64);
        [
            t * i4,                   // tok_
            K_STEP_COUNT as u64 * i4, // step_
            nh * i4,                  // pos_
            i4,                       // row_
            cap * i4,                 // ident_
            hc * n * f4,              // Rin_
            hc * n * f4,              // R_
            n * f4,                   // emb_
            n * f4,                   // en_
            n * f4,                   // e2_
            n * f4,                   // hn_
            n * f4,                   // h2_
            n * f4,                   // mixed_
            hc * f4,                  // inj_
            hc * f4,                  // inj2_
            c.hc_lr as u64 * f4,      // lo_
            hc * f4,                  // rs_
            n * f4,                   // bo_
            hc * n * f4,              // xn_
            self.q8_1_bytes,          // xq_
            nh * 2 * hd * f4,         // qfull_
            nh * hd * f4,             // qcur_
            nkv * hd * f4,            // kcur_
            nkv * hd * f4,            // vcur_
            nh * hd * f4,             // attn_
            nh * hd * f4,             // attn32_
            asf * f4,                 // attn_scratch_
            c.n_expert as u64 * f4,   // logits_
            k * f4,                   // w_
            k * i4,                   // ids_
            n * f4,                   // shared_
            k * n * f4,               // parts_
            n * f4,                   // y_
            c.n_vocab as u64 * f4,    // sample_
            gr_ws,                    // gr_mem
            k * i4,                   // hit_slot_
            k * i4,                   // hit_dst_
            4 * i4,                   // hit_count_
            k * i4,                   // grp_ptr_
            k * i4,                   // grp_start_
            k * i4,                   // grp_counts_
            (n / 32) * 34,            // hit_xq_
            (n / 32) * f4,            // hit_xs_
            self.hit_grouped_scratch, // hit_scratch_
            shared,                   // sh_scratch_
            n * 2,                    // x_bf16_
            t * i4,                   // out_ids_
            t * f4,                   // probs_
            self.argmax_scratch,      // arg_scratch_
            self.top_scratch,         // top_scratch_
            hc * f4,                  // dummy_inj_
        ]
    }

    /// Total 256-byte-rounded byte offsets and arena size.
    pub fn layout(&self) -> ([u64; MTP_ARENA_SLOTS], u64) {
        let sizes = self.slot_sizes();
        let mut offsets = [0u64; MTP_ARENA_SLOTS];
        let mut used = 0u64;
        for (i, &sz) in sizes.iter().enumerate() {
            offsets[i] = used;
            used += round_up_256(sz);
        }
        (offsets, used)
    }
}

/// Rust-owned `MtpDrafter` device arena, experts buffer pointer, and HIP graph registry.
pub struct OwnedMtpArena {
    pub arena: DeviceBuf<u8>,
    pub total_bytes: u64,
    pub ptrs: [*mut c_void; MTP_ARENA_SLOTS],
    pub experts_dev: *mut c_void,
    pub graphs: GraphRegistry,
}

// SAFETY: device pointers reference `self.arena` and `experts_dev` owned by this struct.
unsafe impl Send for OwnedMtpArena {}

impl OwnedMtpArena {
    pub fn alloc(
        device: DeviceId,
        spec: &MtpArenaSpec,
        stream: hipStream_t,
    ) -> Result<Self, String> {
        let (offsets, total_bytes) = spec.layout();
        let arena = DeviceBuf::<u8>::alloc(device, total_bytes as usize)
            .map_err(|e| format!("mtp arena hipMalloc({total_bytes}): {e}"))?;
        let base = arena.as_mut_ptr();
        let mut ptrs = [std::ptr::null_mut(); MTP_ARENA_SLOTS];
        for (i, &off) in offsets.iter().enumerate() {
            ptrs[i] = unsafe { base.add(off as usize) }.cast();
        }
        Ok(Self {
            arena,
            total_bytes,
            ptrs,
            experts_dev: std::ptr::null_mut(),
            graphs: GraphRegistry::new(stream),
        })
    }

    pub fn slot(&self, idx: usize) -> *mut c_void {
        self.ptrs[idx]
    }

    /// Capture an MTP draft round/step graph into this arena's Rust-owned [`GraphRegistry`].
    ///
    /// # Safety
    /// `self.graphs`'s stream must be valid and `body` must only enqueue capture-safe launches.
    pub unsafe fn capture_round<F>(&mut self, kind: i32, t: i32, body: F) -> Result<(), String>
    where
        F: FnOnce(),
    {
        self.graphs.record(kind, t, body)
    }

    /// Launch a previously captured MTP draft graph and wait up to `timeout_ms` via `hipEventQuery`.
    ///
    /// # Safety
    /// Same safety contract as [`GraphRegistry::launch`].
    pub unsafe fn launch_round(&self, kind: i32, t: i32, timeout_ms: u64) -> Result<(), String> {
        self.graphs.launch(kind, t, timeout_ms)
    }
}

impl Drop for OwnedMtpArena {
    fn drop(&mut self) {
        if !self.experts_dev.is_null() {
            let _ = unsafe { hipFree(self.experts_dev) };
            self.experts_dev = std::ptr::null_mut();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn verifier_and_mtp_arena_layouts_are_aligned_and_monotonic() {
        let cfg = Qwen4ExpModelConfig::q4_lite();
        let vspec = VerifierArenaSpec {
            cfg,
            max_t: 8,
            max_cells: 131_072,
            max_blob: 1_900_544,
            plan_i32: 1024,
            q8_1_bytes: 8 * (2048 / 32) * 36,
            q8_1_il_bytes: 8 * (2048 / 32) * 36,
            hit_grouped_scratch: 64 << 10,
            native_expert_scratch: 128 << 10,
            argmax_scratch: 32 << 10,
        };
        let (voff, vtotal) = vspec.layout();
        assert_eq!(voff[0], 0);
        assert_eq!(vtotal % 256, 0);
        for i in 1..VER_ARENA_SLOTS {
            assert_eq!(voff[i] % 256, 0);
            assert!(voff[i] >= voff[i - 1]);
        }
        assert!(vtotal > voff[VER_ARENA_SLOTS - 1]);

        let mspec = MtpArenaSpec {
            cfg,
            max_t: 8,
            max_cells: 131_072,
            q8_1_bytes: (2048 / 32) * 36,
            hit_grouped_scratch: 64 << 10,
            argmax_scratch: 32 << 10,
            top_scratch: 16 << 10,
        };
        let (moff, mtotal) = mspec.layout();
        assert_eq!(moff[0], 0);
        assert_eq!(mtotal % 256, 0);
        for i in 1..MTP_ARENA_SLOTS {
            assert_eq!(moff[i] % 256, 0);
            assert!(moff[i] >= moff[i - 1]);
        }
        assert!(mtotal > moff[MTP_ARENA_SLOTS - 1]);
    }

    #[test]
    fn flash_next_verifier_arena_exceeds_q4_lite() {
        let mk = |cfg: Qwen4ExpModelConfig| VerifierArenaSpec {
            cfg,
            max_t: 8,
            max_cells: 131_072,
            max_blob: 2_000_000,
            plan_i32: 1024,
            q8_1_bytes: 8 * (cfg.n_embd as u64 / 32) * 36,
            q8_1_il_bytes: 8 * (cfg.n_embd as u64 / 32) * 36,
            hit_grouped_scratch: 64 << 10,
            native_expert_scratch: 128 << 10,
            argmax_scratch: 32 << 10,
        };
        let (_, fn_total) = mk(Qwen4ExpModelConfig::default()).layout();
        let (_, q4_total) = mk(Qwen4ExpModelConfig::q4_lite()).layout();
        assert!(fn_total > q4_total);
    }
}
