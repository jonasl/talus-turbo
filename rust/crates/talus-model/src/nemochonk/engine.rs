//! NemoChonk forward-pass executor:
//! - Stage 3: single-sequence 40-block hybrid GDP + NoPE MQA/DSA + Latent MXFP4 MoE
//! - Stage 4: multi-slot packed batch decode (`decode_batch`)
//! - Stage 5: lazy growing KV pool (`--kv-pool-tokens`, `--kv-grow`, `--kv-idle-evict`) + exact hybrid prefix caching
//! - Stage 6: native 1-layer MoE MTP speculative decoding (`--mtp-gguf`, `--spec`, `--batch-mtp`) with
//!   per-token GDP snapshot rollback (0.15 ms D2D, bitwise identical to step-by-step T=1).

use std::collections::HashMap;
use std::ffi::{c_int, c_void};
use std::path::{Path, PathBuf};
use std::ptr;

use talus_core_api::{CoreError, Result};
use talus_spec::sampling::{
    decide_sampled, decide_sparse_row, make_dist_sparse, sample_from_logits, Mt19937_64, SampCfg,
    SpecRowDecision,
};
use talus_spec::tree::{decide_tree_greedy, decide_tree_sampled, SpecTree, TreeOutcome};

use super::ffi::{
    block32_bytes, ck, ckh, hipStream_t, is_q8_1_weight_qtype, DevBuf, Tkn, TknNpuStats,
    TknSlotView, TKN_MAX_GDP_LAYERS, TKN_MAX_MQA_LAYERS, TKN_QTYPE_Q4_0, TKN_QTYPE_Q5_0,
    TKN_QTYPE_Q6_0, TKN_QTYPE_Q8_0, TKN_QTYPE_Q8_0_PACKED,
};
use super::mtp::{validate_mtp_gguf, NemochonkMtpWeights};
use super::vision::IMG_TOK;
use super::weights::{
    DevTensor, FfnKind, FfnWeights, MixerKind, MixerWeights, NemochonkHparams, NemochonkWeights,
    TrunkQuant,
};

/// Maximum concurrent slots in one packed decode window.
pub const MAX_BATCH_SLOTS: usize = 8;

/// Maximum packed token rows in one MTP verify window (`B * (D + 1) <= 16`).
pub const MAX_VERIFY_ROWS: usize = 16;

/// Initial KV rows allocated per session when `--kv-grow` is enabled (doubles on demand).
pub const INITIAL_KV_ROWS: usize = 2048;

/// Maximum host-RAM GDP recurrent state snapshots retained per session (~30.2 MiB each).
const MAX_SNAPS_PER_SESSION: usize = 16;

/// Periodic snapshot spacing during long prefills (tokens).
pub const SNAP_LADDER_TOKENS: usize = 2048;

/// Selective per-role / per-layer scope for opt-in Hadamard-rotated W4A4 (`iu4` WMMA) prefill
/// (`--prefill-i4` / `--prefill-i4-scope` / `TALUS_NEMOCHONK_PF_I4_SCOPE`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PrefillI4Scope {
    /// Disabled (default).
    #[default]
    Off,
    /// MLPs only: dense FFNs, MoE shared experts, and MoE latent projections (0 mixers touched).
    Ffn,
    /// Safe default when `--prefill-i4` is enabled: all MLPs + late GDP mixers (`layer >= start_layer`),
    /// keeping early GDP mixers (`0..start_layer`) and all 8 MQA attention mixers on exact `iu8` / BF16.
    FfnAndLateGdp { start_layer: usize },
    /// All MLPs + all 32 GDP mixers (still keeps all 8 MQA attention mixers on `iu8` / BF16).
    Gdp,
    /// All dense trunk projections (all MLPs + all 32 GDP + all 8 MQA mixers).
    All,
}

impl PrefillI4Scope {
    pub const DEFAULT_LATE_START: usize = 20;

    pub fn parse(s: &str) -> Option<Self> {
        let low = s.trim().to_ascii_lowercase();
        match low.as_str() {
            "off" | "none" | "0" | "false" => Some(Self::Off),
            "ffn" | "mlp" => Some(Self::Ffn),
            "safe" | "late" | "1" | "true" | "on" => Some(Self::FfnAndLateGdp {
                start_layer: Self::DEFAULT_LATE_START,
            }),
            "gdp" => Some(Self::Gdp),
            "all" => Some(Self::All),
            _ => {
                if let Some(rest) = low
                    .strip_prefix("ffn+gdp:")
                    .or_else(|| low.strip_prefix("late:"))
                    .or_else(|| low.strip_prefix("gdp:"))
                {
                    rest.parse::<usize>()
                        .ok()
                        .map(|start_layer| Self::FfnAndLateGdp { start_layer })
                } else {
                    None
                }
            }
        }
    }

    pub fn describe(self) -> String {
        match self {
            Self::Off => "off".to_string(),
            Self::Ffn => "ffn".to_string(),
            Self::FfnAndLateGdp { start_layer } => format!("ffn+gdp:{start_layer}"),
            Self::Gdp => "gdp".to_string(),
            Self::All => "all".to_string(),
        }
    }

    #[inline]
    pub fn is_enabled(self) -> bool {
        self != Self::Off
    }

    #[inline]
    pub fn use_mlp(self) -> bool {
        self != Self::Off
    }

    #[inline]
    pub fn use_gdp(self, layer: usize) -> bool {
        match self {
            Self::Off | Self::Ffn => false,
            Self::FfnAndLateGdp { start_layer } => layer >= start_layer,
            Self::Gdp | Self::All => true,
        }
    }

    #[inline]
    pub fn use_mqa(self) -> bool {
        matches!(self, Self::All)
    }
}

/// Engine creation options.
#[derive(Debug, Clone)]
pub struct NemochonkOptions {
    pub max_context: usize,
    pub max_chunk: usize,
    /// Number of independent session states (`1` for solo, `batch_slots + 1` for batched serve).
    pub n_sessions: usize,
    /// Engine-wide KV row budget (`--kv-pool-tokens N`; `0` = uncapped up to `max_context` per session).
    pub kv_pool_tokens: usize,
    /// Hybrid-lazy growing KV pool (`--kv-grow` / `--no-kv-grow`).
    pub kv_grow: bool,
    /// MQA K/V cache storage format (`--kv fp16|int8|q4_0|k8v4`; TKN_KV_* in
    /// talus_nemochonk_kernels.h). Fixed at boot; the DSA indexer key cache stays F16.
    pub kv_format: u32,
    /// Idle session eviction timeout in seconds (`--kv-idle-evict S`; `0` = off).
    pub kv_idle_evict_s: u64,
    /// Optional unified KV config (`talus_mem::kv::KvConfig`); drives growth policy & pooling.
    pub kv_config: Option<talus_mem::KvConfig>,
    /// Optional unified RAM+disk+async conversation cache config.
    pub conv_cache_config: Option<talus_state::ConvCacheCliConfig>,
    /// Optional unified MoE expert cache config (`--expert-cache auto|off|SLOTS`).
    pub expert_cache_config: Option<talus_mem::ExpertCacheConfig>,
    /// Optional path to NemoChonk MTP GGUF (`--mtp-gguf PATH`).
    pub mtp_gguf: Option<PathBuf>,
    /// Draft vocabulary size used for MTP LM head (`0` = full `n_vocab`, default `49152`).
    /// Trunk verify always evaluates the full vocabulary so output is 100% lossless.
    pub mtp_draft_vocab: usize,
    /// When `true` and `mtp_draft_vocab > 0`, auto-selects the top `mtp_draft_vocab` special +
    /// ASCII/code/English Tekken tokens from the GGUF tokenizer into a compact GPU draft head
    /// (~160 MiB for 49152 rows, 5.4x faster than full 262K). When `false`, uses a zero-VRAM prefix slice.
    pub mtp_draft_vocab_en: bool,
    /// Confidence early-stop threshold (`--spec-min-p`, `0.0` = disabled, default `0.45`).
    /// After draft step `s`, if top-1 softmax prob < `spec_min_p`, stop drafting further steps.
    pub spec_min_p: f32,
    /// Trailing prompt window (tokens) over which MTP catch-up prefill runs (`--mtp-window`,
    /// default `2048`; `0` = full MTP prefill on every chunk). Skipping early prefix chunks avoids
    /// ~48 GB of wasted 512-expert MTP reads on 32K prompts with zero trunk quality impact.
    pub mtp_window: usize,
    /// Dynamic load-time GPU requantization for `Q8_0` trunk tensors (`--trunk-quant off|ffn|balanced|fast`).
    pub trunk_quant: TrunkQuant,
    /// Opt-in zero-extra-VRAM W8A8 (`iu8` WMMA) dense trunk prefill (`--prefill-i8` or `TALUS_NEMOCHONK_PF_I8=1`).
    pub prefill_i8: bool,
    /// Opt-in Hadamard-rotated W4A4 (`iu4` WMMA) dense trunk prefill scope
    /// (`--prefill-i4`, `--prefill-i4-scope`, `TALUS_NEMOCHONK_PF_I4`, `TALUS_NEMOCHONK_PF_I4_SCOPE`).
    pub prefill_i4_scope: PrefillI4Scope,
    /// Opt-in exact `iu8` WMMA grouped `MXFP4` routed MoE prefill (`--mxfp4-i8` or `TALUS_NEMOCHONK_MXFP4_I8=1`).
    pub mxfp4_i8: bool,
    /// Optional XDNA2 NPU artifact directory (`--npu [DIR]` or `TALUS_NPU_DIR`) for hybrid GPU+NPU prefill.
    pub npu_dir: Option<PathBuf>,
    /// Optional generic DFlash2 block-diffusion drafter GGUF (`--dflash` / `TALUS_NEMOCHONK_DFLASH`).
    pub dflash_path: Option<PathBuf>,
    /// Drafter selection mode (`--drafter auto|mtp|dflash`).
    pub drafter_mode: crate::dflash::DrafterMode,
    pub kernels_lib: Option<PathBuf>,
}

impl Default for NemochonkOptions {
    fn default() -> Self {
        Self {
            max_context: 32768,
            max_chunk: 2048,
            n_sessions: 1,
            kv_pool_tokens: 0,
            kv_grow: false,
            kv_format: 0,
            kv_idle_evict_s: 0,
            kv_config: None,
            conv_cache_config: None,
            expert_cache_config: None,
            mtp_gguf: None,
            mtp_draft_vocab: 49152,
            mtp_draft_vocab_en: true,
            spec_min_p: 0.45,
            mtp_window: 2048,
            trunk_quant: TrunkQuant::Off,
            prefill_i8: false,
            prefill_i4_scope: PrefillI4Scope::Off,
            mxfp4_i8: false,
            npu_dir: None,
            dflash_path: None,
            drafter_mode: crate::dflash::DrafterMode::MtpOnly,
            kernels_lib: None,
        }
    }
}

/// Scalar pre-chunk state saved alongside `pf_npu_gdp_shadow` for exact GPU replay if an
/// async NPU prefill chunk fails mid-flight (e.g. external NPU contention TDR timeout).
#[derive(Clone, Copy)]
struct PrefillChunkRollback {
    pos: usize,
    live_len: usize,
    mtp_kv_start: usize,
    vision_cursor: usize,
    mtp_vision_cursor: usize,
}

/// Optional XDNA2 NPU prefill state holding pre-encoded weight BOs and reusable A/C tile buffers.
struct NpuPrefillState {
    ctx: *mut c_void,
    max_pad_m: usize,
    offload_shexp: bool,
    offload_wg: bool,
    offload_wv: bool,
    offload_mqa_q: bool,
    a_3072: i32,
    a_4096: i32,
    c_wg: [i32; 2],
    c_wv: [i32; 5],
    c_up_shexp: [i32; 4],
    c_down_shexp: [i32; 3],
    layer_wg_b: Vec<Option<[i32; 2]>>,
    layer_wv_b: Vec<Option<[i32; 5]>>,
    layer_mqa_q_b: Vec<Option<[i32; 4]>>,
    layer_up_shexp_b: Vec<Option<[i32; 4]>>,
    layer_down_shexp_b: Vec<Option<[i32; 3]>>,
    contention: std::sync::Mutex<talus_kernels::npu::NpuContentionGuard>,
    chunk_active: std::sync::atomic::AtomicBool,
}

impl NpuPrefillState {
    fn init(
        dir: &Path,
        tkn: &Tkn,
        weights: &NemochonkWeights,
        max_chunk: usize,
        stream: hipStream_t,
    ) -> Option<Self> {
        let hp = &weights.hp;
        if hp.n_embd != 3072 {
            eprintln!(
                "talus-nemochonk-npu: skipping (n_embd={} != 3072)",
                hp.n_embd
            );
            return None;
        }
        let cdir = std::ffi::CString::new(dir.to_string_lossy().as_bytes()).ok()?;
        let mut ctx: *mut c_void = ptr::null_mut();
        let mut err_buf = vec![0u8; 256];
        let rc = unsafe {
            (tkn.npu_create)(
                cdir.as_ptr(),
                &mut ctx,
                err_buf.as_mut_ptr() as *mut std::ffi::c_char,
                err_buf.len(),
            )
        };
        if rc != 0 || ctx.is_null() {
            let msg = unsafe {
                std::ffi::CStr::from_ptr(err_buf.as_ptr() as *const std::ffi::c_char)
                    .to_string_lossy()
                    .into_owned()
            };
            eprintln!(
                "talus-nemochonk-npu: disabled ({} -> {})",
                dir.display(),
                msg
            );
            return None;
        }

        let ops_env = std::env::var("TALUS_NPU_NEMOCHONK_OPS")
            .unwrap_or_else(|_| "shexp,wg,wv,mqa_q".to_string())
            .to_ascii_lowercase();
        let has_op = |k: &str| {
            ops_env
                .split(',')
                .any(|s| s.trim() == k || s.trim() == "all")
        };
        let offload_shexp = has_op("shexp");
        let offload_wg = has_op("wg");
        let offload_wv = has_op("wv");
        let offload_mqa_q = has_op("mqa_q");

        let max_pad_m = [256usize, 512, 1024, 2048]
            .into_iter()
            .find(|&m| m >= max_chunk)
            .unwrap_or(2048);

        let mut a_3072 = -1i32;
        let mut a_4096 = -1i32;
        let mut c_wg = [-1i32; 2];
        let mut c_wv = [-1i32; 5];
        let mut c_up_shexp = [-1i32; 4];
        let mut c_down_shexp = [-1i32; 3];
        let ok_alloc = unsafe {
            (tkn.npu_alloc_a)(ctx, max_pad_m as c_int, 3072, &mut a_3072) == 0
                && (tkn.npu_alloc_a)(ctx, max_pad_m as c_int, 4096, &mut a_4096) == 0
                && c_wg
                    .iter_mut()
                    .all(|id| (tkn.npu_alloc_c)(ctx, max_pad_m as c_int, 1024, id) == 0)
                && c_wv
                    .iter_mut()
                    .all(|id| (tkn.npu_alloc_c)(ctx, max_pad_m as c_int, 1024, id) == 0)
                && c_up_shexp
                    .iter_mut()
                    .all(|id| (tkn.npu_alloc_c)(ctx, max_pad_m as c_int, 1024, id) == 0)
                && c_down_shexp
                    .iter_mut()
                    .all(|id| (tkn.npu_alloc_c)(ctx, max_pad_m as c_int, 1024, id) == 0)
        };
        if !ok_alloc {
            eprintln!("talus-nemochonk-npu: failed to allocate A/C tile buffers, disabling");
            unsafe { (tkn.npu_destroy)(ctx) };
            return None;
        }

        let t0 = std::time::Instant::now();
        let s = stream as *mut c_void;
        let mut layer_wg_b = vec![None; hp.n_layer];
        let mut layer_wv_b = vec![None; hp.n_layer];
        let mut layer_mqa_q_b = vec![None; hp.n_layer];
        let mut layer_up_shexp_b = vec![None; hp.n_layer];
        let mut layer_down_shexp_b = vec![None; hp.n_layer];
        let mut n_wg = 0usize;
        let mut n_wv = 0usize;
        let mut n_mqa_q = 0usize;
        let mut n_shexp = 0usize;
        let mut total_b_bytes = 0usize;
        let c_v = hp.ssm_householder * hp.ssm_d_inner;
        let q_dim = hp.n_head * hp.head_dim;

        for il in 0..hp.n_layer {
            let l = &weights.layers[il];
            if let MixerWeights::Gdp { wg, wv, .. } = l.mixer {
                if offload_wg && hp.ssm_d_inner <= 2048 && is_q8_1_weight_qtype(wg.qtype) {
                    let mut bids = [-1i32; 2];
                    let mut ns: c_int = 0;
                    let rc = unsafe {
                        (tkn.npu_encode_weight_slices)(
                            ctx,
                            wg.qtype as c_int,
                            wg.ptr,
                            3072,
                            hp.ssm_d_inner as c_int,
                            0,
                            3072,
                            bids.as_mut_ptr(),
                            2,
                            &mut ns,
                            s,
                        )
                    };
                    if rc == 0 && ns == 2 {
                        layer_wg_b[il] = Some(bids);
                        n_wg += 1;
                        total_b_bytes += 2 * (3072 * 1024 / 8) * 9;
                    }
                }
                if offload_wv && c_v <= 5120 && is_q8_1_weight_qtype(wv.qtype) {
                    let mut bids = [-1i32; 5];
                    let mut ns: c_int = 0;
                    let rc = unsafe {
                        (tkn.npu_encode_weight_slices)(
                            ctx,
                            wv.qtype as c_int,
                            wv.ptr,
                            3072,
                            c_v as c_int,
                            0,
                            3072,
                            bids.as_mut_ptr(),
                            5,
                            &mut ns,
                            s,
                        )
                    };
                    if rc == 0 && ns == 5 {
                        layer_wv_b[il] = Some(bids);
                        n_wv += 1;
                        total_b_bytes += 5 * (3072 * 1024 / 8) * 9;
                    }
                }
            } else if let MixerWeights::Mqa { wq, .. } = l.mixer {
                if offload_mqa_q && q_dim <= 4096 && is_q8_1_weight_qtype(wq.qtype) {
                    let mut bids = [-1i32; 4];
                    let mut ns: c_int = 0;
                    let rc = unsafe {
                        (tkn.npu_encode_weight_slices)(
                            ctx,
                            wq.qtype as c_int,
                            wq.ptr,
                            3072,
                            q_dim as c_int,
                            0,
                            3072,
                            bids.as_mut_ptr(),
                            4,
                            &mut ns,
                            s,
                        )
                    };
                    if rc == 0 && ns == 4 {
                        layer_mqa_q_b[il] = Some(bids);
                        n_mqa_q += 1;
                        total_b_bytes += 4 * (3072 * 1024 / 8) * 9;
                    }
                }
            }
            if offload_shexp {
                if let (FfnKind::Moe { n_ff_exp }, FfnWeights::Moe(ref moe)) = (hp.ffns[il], &l.ffn)
                {
                    if n_ff_exp == 4096
                        && is_q8_1_weight_qtype(moe.up_shexp.qtype)
                        && is_q8_1_weight_qtype(moe.down_shexp.qtype)
                    {
                        let mut up_bids = [-1i32; 4];
                        let mut dn_bids = [-1i32; 3];
                        let mut ns_up: c_int = 0;
                        let mut ns_dn: c_int = 0;
                        let rc1 = unsafe {
                            (tkn.npu_encode_weight_slices)(
                                ctx,
                                moe.up_shexp.qtype as c_int,
                                moe.up_shexp.ptr,
                                3072,
                                4096,
                                0,
                                3072,
                                up_bids.as_mut_ptr(),
                                4,
                                &mut ns_up,
                                s,
                            )
                        };
                        let rc2 = if rc1 == 0 && ns_up == 4 {
                            unsafe {
                                (tkn.npu_encode_weight_slices)(
                                    ctx,
                                    moe.down_shexp.qtype as c_int,
                                    moe.down_shexp.ptr,
                                    4096,
                                    3072,
                                    0,
                                    4096,
                                    dn_bids.as_mut_ptr(),
                                    3,
                                    &mut ns_dn,
                                    s,
                                )
                            }
                        } else {
                            -1
                        };
                        if rc1 == 0 && rc2 == 0 && ns_up == 4 && ns_dn == 3 {
                            layer_up_shexp_b[il] = Some(up_bids);
                            layer_down_shexp_b[il] = Some(dn_bids);
                            n_shexp += 1;
                            total_b_bytes += 4 * (3072 * 1024 / 8) * 9 + 3 * (4096 * 1024 / 8) * 9;
                        }
                    }
                }
            }
        }

        eprintln!(
            "talus-nemochonk-npu: active from {} (ops={}, shexp={n_shexp}, wg={n_wg}, wv={n_wv}, mqa_q={n_mqa_q}, max_pad_M={max_pad_m}, {:.1} MiB pre-encoded in {:.2} s)",
            dir.display(),
            ops_env,
            total_b_bytes as f64 / (1024.0 * 1024.0),
            t0.elapsed().as_secs_f64(),
        );
        Some(Self {
            ctx,
            max_pad_m,
            offload_shexp,
            offload_wg,
            offload_wv,
            offload_mqa_q,
            a_3072,
            a_4096,
            c_wg,
            c_wv,
            c_up_shexp,
            c_down_shexp,
            layer_wg_b,
            layer_wv_b,
            layer_mqa_q_b,
            layer_up_shexp_b,
            layer_down_shexp_b,
            contention: std::sync::Mutex::new(talus_kernels::npu::NpuContentionGuard::from_env(
                "nemochonk-npu",
                5000,
                16,
            )),
            chunk_active: std::sync::atomic::AtomicBool::new(false),
        })
    }

    fn begin_chunk_lease(&self, tkn: &Tkn, t: usize) -> Option<talus_kernels::npu::NpuChunkLease> {
        use std::sync::atomic::Ordering;
        if t < 128 || unsafe { (tkn.npu_healthy)(self.ctx) } == 0 {
            self.chunk_active.store(false, Ordering::Relaxed);
            return None;
        }
        let lease = self
            .contention
            .lock()
            .ok()
            .and_then(|mut g| g.try_acquire_chunk_lease())?;
        unsafe {
            let _ = (tkn.npu_begin_chunk_check)(self.ctx);
        }
        self.chunk_active.store(true, Ordering::Relaxed);
        Some(lease)
    }

    fn end_chunk_lease(
        &self,
        tkn: &Tkn,
        lease: Option<talus_kernels::npu::NpuChunkLease>,
    ) -> c_int {
        use std::sync::atomic::Ordering;
        self.chunk_active.store(false, Ordering::Relaxed);
        let Some(lease) = lease else {
            return 0;
        };
        let rc = unsafe { (tkn.npu_end_chunk_check)(self.ctx) };
        drop(lease);
        let mut st = TknNpuStats::default();
        unsafe {
            (tkn.npu_get_stats)(self.ctx, &mut st);
        }
        if let Ok(mut g) = self.contention.lock() {
            g.mark_chunk_done();
            if rc != 0 {
                g.trip_cooldown(&format!("async chunk failed rc={rc}"));
            } else {
                g.observe(st.slices_run, st.npu_wait_us_total as u64);
            }
        }
        rc
    }

    #[inline]
    fn pad_m_for(&self, tkn: &Tkn, t: usize, k: usize) -> Option<usize> {
        if t < 128
            || !self.chunk_active.load(std::sync::atomic::Ordering::Relaxed)
            || unsafe { (tkn.npu_healthy)(self.ctx) } == 0
        {
            return None;
        }
        let m = [256usize, 512, 1024, 2048]
            .into_iter()
            .find(|&cand| cand >= t && cand <= self.max_pad_m)?;
        if unsafe { (tkn.npu_has_shape)(self.ctx, m as c_int, k as c_int, 1024) } != 0 {
            Some(m)
        } else {
            None
        }
    }

    /// Returns `(t0, pad0, t1, pad1)` for single-pass (`t <= 2048`, `t1 == 0`) or 2-pass (`2048 < t <= 4096`)
    /// XDNA2 NPU prefill offload.
    #[inline]
    fn pad_m_plan(&self, tkn: &Tkn, t: usize, k: usize) -> Option<(usize, usize, usize, usize)> {
        if let Some(p0) = self.pad_m_for(tkn, t, k) {
            return Some((t, p0, 0, 0));
        }
        if t > 2048 && t <= 4096 && self.max_pad_m >= 2048 {
            let p0 = self.pad_m_for(tkn, 2048, k)?;
            let t1 = t - 2048;
            let p1 = [256usize, 512, 1024, 2048]
                .into_iter()
                .find(|&cand| cand >= t1 && cand <= self.max_pad_m)?;
            if unsafe { (tkn.npu_has_shape)(self.ctx, p1 as c_int, k as c_int, 1024) } != 0 {
                return Some((2048, p0, t1, p1));
            }
        }
        None
    }
}

struct GdpLayerState {
    /// `[C, 3]` F32 causal conv1d ring state (`C = H*(d_k + r*(d_k + d_v)) = 16896`).
    conv_state: DevBuf,
    /// `[H, d_v, d_k]` F32 transposed recurrent state (`24 * 64 * 128`).
    ssm_state: DevBuf,
}

struct MqaLayerState {
    /// `[cap_rows, head_dim]` F16 K cache (`n_kv_heads = 1`).
    k_cache: DevBuf,
    /// `[cap_rows, head_dim]` F16 V cache (`n_kv_heads = 1`).
    v_cache: DevBuf,
    /// `[cap_rows, idx_dim]` F16 DSA indexer K cache.
    k_idx_cache: DevBuf,
}

/// Counts contiguous `[IMG]` runs inside `tokens` (each run = 1 image).
fn count_img_spans(tokens: &[i32]) -> usize {
    let mut n = 0usize;
    let mut in_run = false;
    for &t in tokens {
        if t == IMG_TOK {
            if !in_run {
                n += 1;
                in_run = true;
            }
        } else {
            in_run = false;
        }
    }
    n
}

/// Returns true if cutting `prompt` at `n` would split the middle of a contiguous `[IMG]` run.
#[inline]
fn splits_img_span(prompt: &[i32], n: usize) -> bool {
    n > 0 && n < prompt.len() && prompt[n - 1] == IMG_TOK && prompt[n] == IMG_TOK
}

/// Host-RAM snapshot of all 32 GDP layers' recurrent states (plus MTP `pending_h` when MTP is loaded).
#[derive(Clone)]
struct GdpSnapshot {
    tokens: Vec<i32>,
    img_keys: Vec<String>,
    payload: Vec<u8>,
    pending_h: Option<Vec<u8>>,
    mtp_kv_start: usize,
    /// Cached greedy first output token (`argmax(logits[0])`, no penalties/bias/grammar) for zero-GEMV exact resends.
    exact_greedy_tok: Option<i32>,
}

/// Complete parked conversation payload (GDP states + MQA K/V/idx + optional MTP K/V/idx + pending_h)
/// managed by [`talus_state::ConversationCache`] for LRU resume or atomic `SAVE`/`RESTORE`.
#[derive(Clone)]
struct ParkedPayload {
    gdp_payload: Vec<u8>,
    mqa_kv: Vec<u8>,
    mtp_kv: Option<Vec<u8>>,
    mtp_kv_start: usize,
    pending_h: Option<Vec<u8>>,
}

fn encode_nemo_parked_payload(p: &ParkedPayload) -> std::result::Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(p.payload_bytes() + 40);
    let push_u64 = |buf: &mut Vec<u8>, v: u64| buf.extend_from_slice(&v.to_le_bytes());
    push_u64(&mut out, p.mtp_kv_start as u64);
    push_u64(&mut out, p.gdp_payload.len() as u64);
    out.extend_from_slice(&p.gdp_payload);
    push_u64(&mut out, p.mqa_kv.len() as u64);
    out.extend_from_slice(&p.mqa_kv);
    let mtp_b = p.mtp_kv.as_deref().unwrap_or(&[]);
    push_u64(&mut out, mtp_b.len() as u64);
    out.extend_from_slice(mtp_b);
    let ph_b = p.pending_h.as_deref().unwrap_or(&[]);
    push_u64(&mut out, ph_b.len() as u64);
    out.extend_from_slice(ph_b);
    Ok(out)
}

fn decode_nemo_parked_payload(raw: &[u8]) -> std::result::Result<ParkedPayload, String> {
    let mut cur = 0usize;
    let take = |cur: &mut usize, n: usize| -> std::result::Result<&[u8], String> {
        if *cur + n > raw.len() {
            return Err("truncated nemochonk parked payload".into());
        }
        let s = &raw[*cur..*cur + n];
        *cur += n;
        Ok(s)
    };
    let take_u64 = |cur: &mut usize| -> std::result::Result<u64, String> {
        let b = take(cur, 8)?;
        Ok(u64::from_le_bytes(b.try_into().unwrap()))
    };
    let mtp_kv_start = take_u64(&mut cur)? as usize;
    let gdp_len = take_u64(&mut cur)? as usize;
    let gdp_payload = take(&mut cur, gdp_len)?.to_vec();
    let mqa_len = take_u64(&mut cur)? as usize;
    let mqa_kv = take(&mut cur, mqa_len)?.to_vec();
    let mtp_len = take_u64(&mut cur)? as usize;
    let mtp_kv = if mtp_len > 0 {
        Some(take(&mut cur, mtp_len)?.to_vec())
    } else {
        None
    };
    let ph_len = take_u64(&mut cur)? as usize;
    let pending_h = if ph_len > 0 {
        Some(take(&mut cur, ph_len)?.to_vec())
    } else {
        None
    };
    if cur != raw.len() {
        return Err("trailing bytes in nemochonk parked payload".into());
    }
    Ok(ParkedPayload {
        gdp_payload,
        mqa_kv,
        mtp_kv,
        mtp_kv_start,
        pending_h,
    })
}

impl ParkedPayload {
    fn payload_bytes(&self) -> usize {
        self.gdp_payload
            .len()
            .saturating_add(self.mqa_kv.len())
            .saturating_add(self.mtp_kv.as_ref().map_or(0, Vec::len))
            .saturating_add(self.pending_h.as_ref().map_or(0, Vec::len))
    }
}

struct SessionState {
    pos: usize,
    /// Trunk position corresponding to row 0 of `mtp_kv` (`mtp_kv` holds rows `[0 .. pos - mtp_kv_start)`).
    mtp_kv_start: usize,
    cap_rows: usize,
    cap_limit: usize,
    initial_rows: usize,
    lazy: bool,
    pinned: bool,
    gdp: Vec<GdpLayerState>,
    mqa: Vec<MqaLayerState>,
    /// Per-session 1-layer MTP KV cache + pending trunk hidden state (present when MTP is loaded).
    mtp_kv: Option<MqaLayerState>,
    mtp_pending_h: DevBuf,
    /// Exact token sequence whose KV rows `0..live_tokens.len()` and GDP state at `pos` are live.
    live_tokens: Vec<i32>,
    /// Ordered image content keys whose `[IMG]` spans appear inside `live_tokens`.
    live_img_keys: Vec<String>,
    /// Saved GDP snapshots whose prefixes match MQA KV rows `0..snap.tokens.len()`.
    snapshots: Vec<GdpSnapshot>,
    /// Populated by `prepare_prefix_with_imgs` on an exact full-prompt hit with a cached greedy token.
    exact_greedy_tok: Option<i32>,
    last_active: std::time::Instant,
}

impl SessionState {
    fn allocated_bytes(&self) -> usize {
        if self.lazy {
            return 0;
        }
        let g: usize = self
            .gdp
            .iter()
            .map(|s| s.conv_state.bytes() + s.ssm_state.bytes())
            .sum();
        let m: usize = self
            .mqa
            .iter()
            .map(|s| s.k_cache.bytes() + s.v_cache.bytes() + s.k_idx_cache.bytes())
            .sum();
        let mtp: usize = self
            .mtp_kv
            .as_ref()
            .map(|s| s.k_cache.bytes() + s.v_cache.bytes() + s.k_idx_cache.bytes())
            .unwrap_or(0)
            + self.mtp_pending_h.bytes();
        g + m + mtp
    }
}

use talus_mem::kv::{KvConfig, KvPoolLedger, KvStorageBackend};
#[cfg(test)]
use talus_mem::kv_pool::check_shared_kv_pool_fit;
/// Computes each session's KV row ceiling from `max_ctx`, `kv_pool_tokens`, and `n_sessions`.
pub use talus_mem::kv_pool::per_session_kv_cap;
use talus_mem::kv_pool::shared_session_kv_caps;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct GraphKey {
    b: usize,
    kind: u8, // 0 = solo_t1, 1 = verify_batch, 2 = decode_batch, 3..6 = mtp_step
    sparse_mask: u8,
    wlens: [usize; MAX_BATCH_SLOTS],
}

impl GraphKey {
    fn new(kind: u8, sparse_mask: u8, wlens: &[usize]) -> Self {
        let mut w = [0usize; MAX_BATCH_SLOTS];
        let b = wlens.len();
        // All B=1..=8 graphs use indirect TknSlotView[0..B] pointers (and dynamic GDP pointer tables
        // for B>1 decode_batch), so ONE captured graph serves every slot combination 0..7 and every
        // KV capacity with zero per-slot recapture and zero invalidation on KV grow!
        w[..b].copy_from_slice(wlens);
        Self {
            b,
            kind,
            sparse_mask,
            wlens: w,
        }
    }
}

/// Short name of a `--kv` format (TKN_KV_* in talus_nemochonk_kernels.h).
pub fn kv_format_name(fmt: u32) -> &'static str {
    talus_core_api::KvFormat::from_tkn_abi(fmt).as_str()
}

/// KV cache row bytes per (token, KV head) for a `--kv` format (TKN_KV_* in
/// talus_nemochonk_kernels.h; head_dim = 256 -> fp16 512, int8 264, q4_0/k8v4-V 144).
/// Delegates to the single canonical [`talus_core_api::KvFormat::inline_row_bytes`].
pub fn kv_row_bytes(fmt: u32, is_v: bool, head_dim: usize) -> usize {
    talus_core_api::KvFormat::from_tkn_abi(fmt).inline_row_bytes(head_dim, is_v)
}

/// Estimates initial boot-time device memory (initial sessions + scratch + optional MTP) in bytes.
pub fn estimate_runtime_bytes(
    hp: &NemochonkHparams,
    max_ctx: usize,
    max_chunk: usize,
    n_sessions: usize,
    kv_pool_tokens: usize,
    kv_grow: bool,
    kv_format: u32,
    mtp_weight_bytes: usize,
) -> usize {
    let n_sessions = n_sessions.max(1);
    let n_gdp = hp.n_gdp_layers();
    let has_mtp = mtp_weight_bytes > 0;
    let n_mqa = hp.n_mqa_layers() + usize::from(has_mtp);
    let h = hp.ssm_n_group;
    let d_k = hp.ssm_d_state;
    let d_v = hp.ssm_d_inner / h;
    let r = hp.ssm_householder;
    let conv_c = h * (d_k + r * (d_k + d_v));

    let session_caps = shared_session_kv_caps(max_ctx, kv_pool_tokens, n_sessions, kv_grow);
    let slot_cap = session_caps.iter().copied().max().unwrap_or(max_ctx);
    let per_session_gdp = n_gdp * (conv_c * 3 + h * d_v * d_k) * 4;
    let per_session_kv = |rows: usize| {
        n_mqa
            * rows
            * (kv_row_bytes(kv_format, false, hp.head_dim)
                + kv_row_bytes(kv_format, true, hp.head_dim)
                + hp.idx_dim * 2)
    };
    // Eager sessions can have different ceilings when the shared budget is divided with a
    // remainder.  Estimate their actual allocations instead of charging every session the largest
    // ceiling; growable engines still have only session 0 resident at boot.
    let sessions_bytes = if kv_grow {
        per_session_gdp + per_session_kv(INITIAL_KV_ROWS.min(slot_cap))
    } else {
        session_caps
            .iter()
            .map(|&cap| per_session_gdp + per_session_kv(cap))
            .sum()
    };

    let max_ff = hp
        .ffns
        .iter()
        .map(|f| match *f {
            FfnKind::Dense { n_ff } => n_ff,
            FfnKind::Moe { n_ff_exp } => n_ff_exp,
            FfnKind::None => 0,
        })
        .max()
        .unwrap_or(12288);
    let max_mat_elems = (hp.n_embd * max_ff).max(hp.n_embd * h * r * d_k);
    let blas_scratch = (max_mat_elems + max_chunk * max_ff.max(hp.n_embd)) * 2;
    let idx_chunk = max_chunk.min((8 * 1024 * 1024 / slot_cap.max(1)).max(1));
    let act_scratch = (max_chunk * hp.n_embd * (hp.hc_mult + 6)
        + max_chunk * conv_c * 2
        + max_chunk * hp.n_expert_used * (max_ff.min(4096) + hp.moe_latent_size)
        + idx_chunk * slot_cap
        + MAX_VERIFY_ROWS * hp.n_vocab)
        * 4;
    let mtp_verify_scratch = if has_mtp {
        MAX_VERIFY_ROWS * per_session_gdp + max_chunk * hp.n_embd * 5 * 4
    } else {
        0
    };
    sessions_bytes + blas_scratch + act_scratch + mtp_weight_bytes + mtp_verify_scratch
}

/// [`KvStorageBackend`] adapter over `NemochonkEngine`'s `SessionState` slice.
struct NemochonkKvBackend<'a> {
    sessions: &'a mut [SessionState],
    n_gdp: usize,
    n_mqa: usize,
    conv_c: usize,
    ssm_n_group: usize,
    ssm_d_v: usize,
    ssm_d_state: usize,
    head_dim: usize,
    idx_dim: usize,
    n_embd: usize,
    kv_format: u32,
    has_mtp: bool,
    stream: hipStream_t,
}

impl NemochonkKvBackend<'_> {
    fn session_bytes(s: &SessionState) -> u64 {
        let mut b = 0u64;
        for g in &s.gdp {
            b += (g.conv_state.bytes() + g.ssm_state.bytes()) as u64;
        }
        for m in &s.mqa {
            b += (m.k_cache.bytes() + m.v_cache.bytes() + m.k_idx_cache.bytes()) as u64;
        }
        if let Some(ref mtp) = s.mtp_kv {
            b += (mtp.k_cache.bytes() + mtp.v_cache.bytes() + mtp.k_idx_cache.bytes()) as u64;
        }
        b += s.mtp_pending_h.bytes() as u64;
        b
    }
}

impl KvStorageBackend for NemochonkKvBackend<'_> {
    fn align_rows(&self) -> usize {
        256
    }

    fn slot_count(&self) -> usize {
        self.sessions.len()
    }

    fn slot_cap_rows(&self, slot: usize) -> usize {
        let s = &self.sessions[slot];
        if s.lazy {
            0
        } else {
            s.cap_rows
        }
    }

    fn resize_slot(&mut self, slot: usize, new_cap: usize, copy_rows: usize) -> Result<()> {
        let sess = &mut self.sessions[slot];
        if sess.lazy {
            let (gdp, mqa, mtp_kv, mtp_pending_h) = NemochonkEngine::alloc_session_buffers(
                self.n_gdp,
                self.n_mqa,
                self.conv_c,
                self.ssm_n_group,
                self.ssm_d_v,
                self.ssm_d_state,
                new_cap,
                self.head_dim,
                self.kv_format,
                self.idx_dim,
                self.n_embd,
                self.has_mtp,
            )?;
            sess.gdp = gdp;
            sess.mqa = mqa;
            sess.mtp_kv = mtp_kv;
            sess.mtp_pending_h = mtp_pending_h;
            sess.cap_rows = new_cap;
            sess.pos = 0;
            sess.mtp_kv_start = 0;
            sess.lazy = false;
            sess.live_tokens.clear();
            sess.live_img_keys.clear();
            sess.snapshots.clear();
            return Ok(());
        }
        if new_cap <= sess.cap_rows {
            return Ok(());
        }
        let k_rb = kv_row_bytes(self.kv_format, false, self.head_dim);
        let v_rb = kv_row_bytes(self.kv_format, true, self.head_dim);
        let copy_n = copy_rows.min(sess.pos).min(sess.cap_rows);
        let mut new_mqa = Vec::with_capacity(self.n_mqa);
        for old in &sess.mqa {
            new_mqa.push(NemochonkEngine::grow_mqa_layer(
                old,
                copy_n,
                new_cap,
                k_rb,
                v_rb,
                self.idx_dim,
                self.stream,
            )?);
        }
        let new_mtp_kv = if let Some(ref old_mtp) = sess.mtp_kv {
            Some(NemochonkEngine::grow_mqa_layer(
                old_mtp,
                copy_n,
                new_cap,
                k_rb,
                v_rb,
                self.idx_dim,
                self.stream,
            )?)
        } else {
            None
        };
        ckh(
            unsafe { hip_sys::hipStreamSynchronize(self.stream) },
            "kv grow sync",
        )?;
        sess.mqa = new_mqa;
        sess.mtp_kv = new_mtp_kv;
        sess.cap_rows = new_cap;
        Ok(())
    }

    fn shrink_slot(&mut self, slot: usize, keep_rows: usize) -> Result<u64> {
        let sess = &mut self.sessions[slot];
        if sess.lazy || sess.pinned || keep_rows > 0 {
            return Ok(0);
        }
        let freed = Self::session_bytes(sess);
        sess.gdp.clear();
        sess.mqa.clear();
        sess.mtp_kv = None;
        sess.mtp_pending_h = DevBuf::empty();
        sess.cap_rows = 0;
        sess.pos = 0;
        sess.mtp_kv_start = 0;
        sess.lazy = true;
        sess.live_tokens.clear();
        sess.live_img_keys.clear();
        sess.snapshots.clear();
        Ok(freed)
    }

    fn resident_bytes(&self) -> u64 {
        self.sessions.iter().map(Self::session_bytes).sum()
    }
}

pub struct NemochonkEngine {
    tkn: Tkn,
    weights: NemochonkWeights,
    mtp: Option<NemochonkMtpWeights>,
    stream: hipStream_t,
    blas: *mut c_void,
    opts: NemochonkOptions,
    max_ctx: usize,
    max_chunk: usize,
    slot_cap: usize,
    n_gdp: usize,
    n_mqa: usize,
    conv_c: usize,
    scratch_bytes: usize,
    mem_dirty: bool,

    // Per-session persistent states
    sessions: Vec<SessionState>,
    pub kv_ledger: KvPoolLedger,
    pub expert_cache: std::sync::Mutex<Option<talus_mem::SparseVmmExpertCache>>,
    pub expert_source: std::sync::Mutex<Option<talus_mem::ShardedExpertSource>>,
    moe_sparse_pair: Vec<Option<usize>>,
    pub expert_cache_cfg: talus_mem::ExpertCacheConfig,
    /// True while capturing/running a GPU-guarded speculative HIP graph step.
    guard_active: bool,
    /// Lazily-allocated GPU shadow buffer for GDP state rollback on rare speculative decode misses.
    gdp_shadow: DevBuf,
    /// Separate lazily-allocated GPU shadow buffer for pre-chunk GDP/MTP rollback on NPU failure.
    pf_npu_gdp_shadow: DevBuf,
    active_session: usize,
    /// Sessions that must not be released by shared-pool pressure eviction.  The serve loop
    /// refreshes this set from its active decode/prefill/vision state before every quantum.
    pressure_protected: Vec<usize>,
    pressure_eviction_enabled: bool,
    /// Victims released inside an engine allocation, drained by the serve loop for BEVICT/POOL.
    pressure_evictions: Vec<usize>,
    layer_to_state_idx: Vec<usize>,
    gdp_conv_ptrs_d: DevBuf,
    gdp_ssm_ptrs_d: DevBuf,

    // MTP + verify rollback scratch (allocated only when mtp.is_some())
    verify_conv_snaps: Vec<DevBuf>,
    verify_ssm_snaps: Vec<DevBuf>,
    h_trunk_buf: DevBuf,
    mtp_x_buf: DevBuf,
    mtp_res_buf: DevBuf,
    mtp_h_out: DevBuf,
    mtp_h_in: DevBuf,

    // Shared activation scratch (sized for max_chunk)
    tok_d: DevBuf,
    streams: DevBuf,
    cur: DevBuf,
    cur_q8: DevBuf,
    cur_bf16: DevBuf,
    shortcut: DevBuf,
    shortcut_q8: DevBuf,
    act_q8: DevBuf,
    upd: DevBuf,

    // GDP scratch
    q_raw: DevBuf,
    k_raw: DevBuf,
    v_raw: DevBuf,
    q_mix: DevBuf,
    k_mix: DevBuf,
    v_mix: DevBuf,
    alpha_raw: DevBuf,
    beta_raw: DevBuf,
    gate_raw: DevBuf,
    gdp_out: DevBuf,

    // MQA + DSA scratch
    mqa_q: DevBuf,
    mqa_k: DevBuf,
    mqa_v: DevBuf,
    mqa_out: DevBuf,
    idx_k_buf: DevBuf,
    idx_q_buf: DevBuf,
    idx_w_buf: DevBuf,
    idx_scores: DevBuf,
    idx_topk: DevBuf,

    // FFN & MoE scratch
    dense_mid: DevBuf,
    router_logits: DevBuf,
    router_ids: DevBuf,
    router_w: DevBuf,
    latent: DevBuf,
    exp_up_q8: DevBuf,
    exp_down: DevBuf,
    shexp_mid: DevBuf,
    shexp_q8: DevBuf,
    shexp_out: DevBuf,

    // hipBLAS FP16 dequant scratch
    scratch_f16: DevBuf,

    // Output logits (up to MAX_VERIFY_ROWS rows)
    logits_d: DevBuf,
    argmax_d: DevBuf,
    argmax_prob_d: DevBuf,
    topk_ids_d: DevBuf,
    topk_vals_d: DevBuf,
    topk_max_d: DevBuf,
    topk_sum_d: DevBuf,
    nan_flag_d: DevBuf,
    logits_h: Vec<f32>,

    // Optional compact gathered MTP draft head (`--mtp-draft-vocab en:N`, e.g. 49152 rows = 160 MiB)
    draft_output_d: DevBuf,
    draft_to_target: Vec<i32>,

    // Shared-expert concurrent stream overlap (fork/join via HIP events, graph-capturable)
    sh_stream: hipStream_t,
    ev_sh_start: hip_sys::hipEvent_t,
    ev_sh_done: hip_sys::hipEvent_t,
    use_sh_stream: bool,

    // HIP graph capture cache (B=1 uses slot-independent TknSlotView; B=2..8 uses per-slot pos_d)
    pos_d: DevBuf,
    slot_view_d: DevBuf,
    mtp_slot_view_d: DevBuf,
    use_graphs: bool,
    graph_cache: HashMap<GraphKey, hip_sys::hipGraphExec_t>,

    // Active request's Pixtral vision embeddings (uploaded before prefill, spliced at IMG_TOK = 10)
    vision_rows_d: DevBuf,
    vision_total_rows: usize,
    vision_cursor: usize,
    mtp_vision_cursor: usize,

    // Optional XDNA2 NPU prefill accelerator (shexp + GDP wg overlap)
    npu: Option<NpuPrefillState>,

    // Optional generic DFlash2 block-diffusion drafter (`talus_model::dflash::DFlashEngine`)
    dflash: Option<crate::dflash::DFlashEngine>,
    /// Tap readout selector (`0` = hc_head_read, `1` = next layer hc_attn_read, `2` = stream mean)
    dflash_tap_sel: u8,
    dflash_min_p: f32,
    // Opt-in Tree-DFlash2 verification scratch (`TALUS_DFLASH_TREE=1`)
    dflash_tree_enabled: bool,
    dflash_tree_max_nodes: usize,
    dflash_tree_max_branch: usize,
    dflash_tree_max_depth: usize,
    dflash_tree_min_p: f32,
    tree_parent_d: DevBuf,
    tree_mask_d: DevBuf,
    tree_path_d: DevBuf,

    // Shared parked LRU conversation cache in host RAM (talus-state)
    conv_cache: talus_state::TieredConvCache<ParkedPayload>,

    // Optional zero-overhead-when-off HIP-event prefill stage profiler (`TALUS_NEMOCHONK_PF_PROF=1`)
    pf_prof: Option<std::cell::RefCell<PfEvProf>>,
    // Opt-in per-layer check_finite debugging (`TALUS_NEMOCHONK_CHECK_FINITE_LAYERS=1`);
    // by default we scan `streams` + `logits` once at end-of-chunk (saving ~57 ms/2048-tok chunk).
    check_finite_layers: bool,
    // Intra-chunk layer-yield HIP events & lazy 1.5 MiB streams prefix save buffer (`MAX_VERIFY_ROWS`).
    yield_ev_start: hip_sys::hipEvent_t,
    yield_ev_end: hip_sys::hipEvent_t,
    yield_ev_dec: hip_sys::hipEvent_t,
    yield_streams_save: Option<DevBuf>,
}

/// Result of [`NemochonkEngine::prefill_one_chunk_ex_yield`].
#[derive(Debug, Clone, Copy)]
pub struct NemoPrefillOutcome {
    /// Number of intra-chunk layer yields executed during this chunk.
    pub yields: usize,
    /// Estimated GPU ms for the un-yielded tail layers after the final yield (`None` when no
    /// intra-chunk yields occurred, so the caller accounts the full chunk wall time).
    pub unyielded_tail_ms: Option<f64>,
}

/// GPU-event timing handle handed to `NemochonkEngine`'s intra-chunk layer-yield callback.
pub struct NemoYieldGpuTimer {
    ev_start: hip_sys::hipEvent_t,
    ev_end: hip_sys::hipEvent_t,
    ev_dec: hip_sys::hipEvent_t,
    stream: hipStream_t,
}

impl NemoYieldGpuTimer {
    /// Measures `(prefill_slice_ms, first_decode_step_ms)` via HIP events after decode step 0
    /// has executed and synchronized on the shared stream.
    pub fn finish_first_decode_step(&self) -> (f64, f64) {
        let mut pf_ms = 0.0f32;
        let mut dec_ms = 0.0f32;
        unsafe {
            let _ = hip_sys::hipEventRecord(self.ev_dec, self.stream);
            let _ = hip_sys::hipEventSynchronize(self.ev_dec);
            let rc1 = hip_sys::hipEventElapsedTime(&mut pf_ms, self.ev_start, self.ev_end);
            let rc2 = hip_sys::hipEventElapsedTime(&mut dec_ms, self.ev_end, self.ev_dec);
            let pf = if rc1 == hip_sys::hipSuccess && pf_ms.is_finite() && pf_ms > 0.0 {
                f64::from(pf_ms)
            } else {
                0.0
            };
            let dec = if rc2 == hip_sys::hipSuccess && dec_ms.is_finite() && dec_ms > 0.0 {
                f64::from(dec_ms)
            } else {
                0.0
            };
            (pf, dec)
        }
    }
}

const PF_B_HC_NORM: usize = 0;
const PF_B_DENSE_GDP: usize = 1;
const PF_B_GDP_CONV: usize = 2;
const PF_B_GDP_STEP: usize = 3;
const PF_B_DENSE_MQA: usize = 4;
const PF_B_MQA_ATTN: usize = 5;
const PF_B_DENSE_FFN: usize = 6;
const PF_B_MOE_ROUTE: usize = 7;
const PF_B_MOE_MX_UP: usize = 8;
const PF_B_MOE_MX_DN: usize = 9;
const PF_B_MOE_COMB: usize = 10;
const PF_B_MOE_SHEXP: usize = 11;
const PF_B_NPU_SUB: usize = 12;
const PF_B_NPU_WAIT: usize = 13;
const PF_B_CHK_FIN: usize = 14;
const PF_B_MTP_TAIL: usize = 15;
const PF_N_BUCKETS: usize = 16;

const PF_BUCKET_NAMES: [&str; PF_N_BUCKETS] = [
    "hc_norm",
    "dense_gdp",
    "gdp_conv",
    "gdp_step",
    "dense_mqa",
    "mqa_attn",
    "dense_ffn",
    "moe_route",
    "moe_mx_up",
    "moe_mx_dn",
    "moe_comb",
    "moe_shexp",
    "npu_sub",
    "npu_wait",
    "chk_fin",
    "mtp_tail",
];

struct PfEvProf {
    events: Vec<hip_sys::hipEvent_t>,
    /// `marks[k]` is the bucket index for interval `(events[k], events[k + 1])`.
    marks: Vec<usize>,
    active: bool,
    t_wall: std::time::Instant,
    host_npu_sub_ms: f64,
    host_npu_wait_ms: f64,
    host_npu_dec_ms: f64,
}

impl PfEvProf {
    fn new() -> Self {
        Self {
            events: Vec::with_capacity(1024),
            marks: Vec::with_capacity(1024),
            active: false,
            t_wall: std::time::Instant::now(),
            host_npu_sub_ms: 0.0,
            host_npu_wait_ms: 0.0,
            host_npu_dec_ms: 0.0,
        }
    }

    fn ensure_event(&mut self, idx: usize) -> Option<hip_sys::hipEvent_t> {
        while self.events.len() <= idx {
            let mut ev: hip_sys::hipEvent_t = ptr::null_mut();
            let rc = unsafe { hip_sys::hipEventCreate(&mut ev) };
            if rc != hip_sys::hipSuccess {
                return None;
            }
            self.events.push(ev);
        }
        Some(self.events[idx])
    }

    fn begin(&mut self, stream: hipStream_t) {
        self.marks.clear();
        self.host_npu_sub_ms = 0.0;
        self.host_npu_wait_ms = 0.0;
        self.host_npu_dec_ms = 0.0;
        self.t_wall = std::time::Instant::now();
        if let Some(ev) = self.ensure_event(0) {
            unsafe {
                let _ = hip_sys::hipEventRecord(ev, stream);
            }
            self.active = true;
        } else {
            self.active = false;
        }
    }

    fn mark(&mut self, bucket: usize, stream: hipStream_t) {
        if !self.active {
            return;
        }
        let idx = self.marks.len() + 1;
        if let Some(ev) = self.ensure_event(idx) {
            unsafe {
                let _ = hip_sys::hipEventRecord(ev, stream);
            }
            self.marks.push(bucket);
        }
    }

    fn finish(&mut self, t: usize, pos0: usize, stream: hipStream_t) {
        if !self.active {
            return;
        }
        self.active = false;
        unsafe {
            let _ = hip_sys::hipStreamSynchronize(stream);
        }
        let wall_ms = self.t_wall.elapsed().as_secs_f64() * 1000.0;
        let mut totals = [0.0f64; PF_N_BUCKETS];
        for (i, &b) in self.marks.iter().enumerate() {
            let mut dt = 0.0f32;
            let rc = unsafe {
                hip_sys::hipEventElapsedTime(&mut dt, self.events[i], self.events[i + 1])
            };
            if rc == hip_sys::hipSuccess && b < PF_N_BUCKETS {
                totals[b] += dt as f64;
            }
        }
        let gpu_ms: f64 = totals.iter().sum();
        let tps = if wall_ms > 0.0 {
            (t as f64) / (wall_ms / 1000.0)
        } else {
            0.0
        };
        let mut parts = Vec::new();
        for (b, name) in PF_BUCKET_NAMES.iter().enumerate() {
            if totals[b] >= 0.05 {
                let pct = if gpu_ms > 0.0 {
                    totals[b] * 100.0 / gpu_ms
                } else {
                    0.0
                };
                parts.push(format!("{name}={:.1}ms({:.1}%)", totals[b], pct));
            }
        }
        eprintln!(
            "talus-nemochonk-pfprof: T={t} pos0={pos0} wall={wall_ms:.1}ms ({tps:.1} tok/s) gpu_ev={gpu_ms:.1}ms host_npu(sub={:.1}ms wait={:.1}ms dec={:.1}ms) | {}",
            self.host_npu_sub_ms,
            self.host_npu_wait_ms,
            self.host_npu_dec_ms,
            parts.join(" ")
        );
    }
}

impl Drop for PfEvProf {
    fn drop(&mut self) {
        for ev in self.events.drain(..) {
            if !ev.is_null() {
                unsafe {
                    let _ = hip_sys::hipEventDestroy(ev);
                }
            }
        }
    }
}

unsafe impl Send for NemochonkEngine {}

impl Drop for NemochonkEngine {
    fn drop(&mut self) {
        if let Some(npu) = self.npu.take() {
            if !npu.ctx.is_null() {
                unsafe {
                    (self.tkn.npu_destroy)(npu.ctx);
                }
            }
        }
        for (_, exec) in self.graph_cache.drain() {
            if !exec.is_null() {
                unsafe {
                    let _ = hip_sys::hipGraphExecDestroy(exec);
                }
            }
        }
        for ev in [
            &mut self.yield_ev_start,
            &mut self.yield_ev_end,
            &mut self.yield_ev_dec,
        ] {
            if !ev.is_null() {
                unsafe {
                    let _ = hip_sys::hipEventDestroy(*ev);
                }
                *ev = ptr::null_mut();
            }
        }
        if !self.ev_sh_start.is_null() {
            unsafe {
                let _ = hip_sys::hipEventDestroy(self.ev_sh_start);
            }
            self.ev_sh_start = ptr::null_mut();
        }
        if !self.ev_sh_done.is_null() {
            unsafe {
                let _ = hip_sys::hipEventDestroy(self.ev_sh_done);
            }
            self.ev_sh_done = ptr::null_mut();
        }
        if !self.sh_stream.is_null() {
            unsafe {
                let _ = hip_sys::hipStreamDestroy(self.sh_stream);
            }
            self.sh_stream = ptr::null_mut();
        }
        if !self.blas.is_null() {
            unsafe {
                let _ = (self.tkn.blas_destroy)(self.blas);
            }
            self.blas = ptr::null_mut();
        }
        if !self.stream.is_null() {
            unsafe {
                let _ = hip_sys::hipStreamDestroy(self.stream);
            }
            self.stream = ptr::null_mut();
        }
    }
}

/// Applies a sequence of replacement allocations to a simulated shared pool total.
/// Each tuple is `(session, current_rows, new_rows)`; no engine buffers are touched here.
#[cfg(test)]
fn check_shared_kv_capacity_plan(
    allocated_rows: usize,
    replacements: &[(usize, usize, usize)],
    kv_pool_tokens: usize,
) -> Result<usize> {
    let mut allocated = allocated_rows;
    for &(session, current_rows, new_rows) in replacements {
        check_shared_kv_pool_fit(session, allocated, current_rows, new_rows, kv_pool_tokens)?;
        allocated = allocated
            .saturating_sub(current_rows)
            .saturating_add(new_rows);
    }
    Ok(allocated)
}

impl NemochonkEngine {
    pub fn load(model_path: &Path, opt: &NemochonkOptions) -> Result<Self> {
        let (tkn, lib_path) = Tkn::load(opt.kernels_lib.as_deref())?;
        eprintln!("talus-nemochonk: loaded kernels {}", lib_path.display());

        let (hp_probe, _wbytes) = super::weights::validate_trunk_gguf(model_path)?;
        let mtp_probe_bytes = if let Some(ref mp) = opt.mtp_gguf {
            let (_blk, _ff, b) = validate_mtp_gguf(mp, &hp_probe)?;
            b
        } else {
            0
        };

        let max_ctx = opt.max_context.clamp(64, hp_probe.ctx_train);
        let max_chunk = opt.max_chunk.clamp(MAX_VERIFY_ROWS, 4096);
        let n_sessions = opt.n_sessions.clamp(1, MAX_BATCH_SLOTS + 1);
        let runtime_est = estimate_runtime_bytes(
            &hp_probe,
            max_ctx,
            max_chunk,
            n_sessions,
            opt.kv_pool_tokens,
            opt.kv_grow,
            opt.kv_format,
            mtp_probe_bytes,
        );

        let mut stream: hipStream_t = ptr::null_mut();
        ckh(
            unsafe { hip_sys::hipStreamCreate(&mut stream) },
            "hipStreamCreate",
        )?;

        let want_dflash = opt.drafter_mode.uses_dflash() && opt.dflash_path.is_some();
        let expert_cache_cfg = opt
            .expert_cache_config
            .clone()
            .unwrap_or_else(talus_mem::ExpertCacheConfig::from_env);
        let (weights, mut expert_cache, expert_source) = NemochonkWeights::load_with_expert_cache(
            model_path,
            runtime_est,
            opt.trunk_quant,
            want_dflash,
            Some((&tkn, stream)),
            &expert_cache_cfg,
        )?;
        let mut moe_sparse_pair = vec![None; weights.hp.n_layer];
        let mut next_moe_pair = 0usize;
        for (li, fk) in weights.hp.ffns.iter().enumerate() {
            if matches!(fk, FfnKind::Moe { .. }) {
                moe_sparse_pair[li] = Some(next_moe_pair);
                next_moe_pair += 1;
            }
        }
        if let Some(ref mut ec) = expert_cache {
            let pairs: Vec<(usize, usize)> =
                (0..next_moe_pair).map(|p| (2 * p, 2 * p + 1)).collect();
            let _ = ec.init_gpu_guard(talus_core_api::DeviceId(0), pairs);
        }
        unsafe {
            (tkn.set_prefill_i8)(i32::from(opt.prefill_i8));
            // Per-call tkn_linear_q8_i4 controls selective W4A4 routing; keep global toggle off.
            (tkn.set_prefill_i4)(0);
            (tkn.set_mxfp4_i8)(i32::from(opt.mxfp4_i8));
        }
        if opt.prefill_i4_scope.is_enabled() {
            eprintln!(
                "talus-nemochonk: prefill_i4={} (Hadamard-rotated W4A4 iu4 WMMA, WG=64+MSE-clip; fallback={})",
                opt.prefill_i4_scope.describe(),
                if opt.prefill_i8 { "iu8" } else { "bf16" },
            );
        } else if opt.prefill_i8 {
            eprintln!(
                "talus-nemochonk: prefill_i8=1 (zero-extra-VRAM W8A8 iu8 WMMA dense prefill)"
            );
        }
        if opt.mxfp4_i8 {
            eprintln!(
                "talus-nemochonk: mxfp4_i8=1 (exact iu8 WMMA grouped MXFP4 routed MoE prefill)"
            );
        }
        let hp = weights.hp.clone();

        let mtp = if let Some(ref mp) = opt.mtp_gguf {
            let m = NemochonkMtpWeights::load(mp, &hp, opt.trunk_quant, &tkn, stream)?;
            eprintln!(
                "talus-nemochonk: loaded MTP {} (blk.{}, {:.2} GiB)",
                mp.display(),
                m.block_idx,
                m.total_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            );
            Some(m)
        } else {
            None
        };
        let has_mtp = mtp.is_some();

        let mut sh_stream: hipStream_t = ptr::null_mut();
        ckh(
            unsafe { hip_sys::hipStreamCreate(&mut sh_stream) },
            "hipStreamCreate sh_stream",
        )?;
        let mut ev_sh_start: hip_sys::hipEvent_t = ptr::null_mut();
        let mut ev_sh_done: hip_sys::hipEvent_t = ptr::null_mut();
        ckh(
            unsafe {
                hip_sys::hipEventCreateWithFlags(&mut ev_sh_start, hip_sys::hipEventDisableTiming)
            },
            "hipEventCreate ev_sh_start",
        )?;
        ckh(
            unsafe {
                hip_sys::hipEventCreateWithFlags(&mut ev_sh_done, hip_sys::hipEventDisableTiming)
            },
            "hipEventCreate ev_sh_done",
        )?;
        let use_sh_stream = std::env::var("TALUS_SH_STREAM")
            .map(|v| v != "0")
            .unwrap_or(true);
        let use_graphs = std::env::var("TALUS_NO_GRAPH")
            .map(|v| v != "1")
            .unwrap_or(true);

        let mut blas: *mut c_void = ptr::null_mut();
        ck(unsafe { (tkn.blas_create)(&mut blas) }, "tkn_blas_create")?;

        let h = hp.ssm_n_group;
        let d_k = hp.ssm_d_state;
        let d_v = hp.ssm_d_inner / h;
        let r = hp.ssm_householder;
        let c_q = h * d_k;
        let c_k = r * h * d_k;
        let c_v = r * h * d_v;
        let conv_c = c_q + c_k + c_v;

        let mut n_gdp = 0usize;
        let mut n_mqa = 0usize;
        let mut layer_to_state_idx = Vec::with_capacity(hp.n_layer);
        for i in 0..hp.n_layer {
            match hp.mixers[i] {
                MixerKind::Gdp => {
                    layer_to_state_idx.push(n_gdp);
                    n_gdp += 1;
                }
                MixerKind::Mqa => {
                    layer_to_state_idx.push(n_mqa);
                    n_mqa += 1;
                }
            }
        }

        // Dynamic KV pool: when --kv-grow is active, any single session can grow up to
        // min(max_ctx, kv_pool_tokens) (unlocking 32K/131K single-slot prompts!).  The shared
        // allocation check below bounds the sum of resident capacities.  Eager sessions use
        // budget-safe ceilings so their boot-time allocations cannot oversubscribe the pool.
        let session_caps =
            shared_session_kv_caps(max_ctx, opt.kv_pool_tokens, n_sessions, opt.kv_grow);
        let slot_cap = session_caps.iter().copied().max().unwrap_or(max_ctx);
        let mut sessions = Vec::with_capacity(n_sessions);
        for s_idx in 0..n_sessions {
            let cap_limit = session_caps[s_idx];
            let initial_rows = if opt.kv_grow {
                INITIAL_KV_ROWS.min(cap_limit)
            } else {
                cap_limit
            };
            let lazy = opt.kv_grow && s_idx != 0;
            if lazy {
                sessions.push(SessionState {
                    pos: 0,
                    mtp_kv_start: 0,
                    cap_rows: 0,
                    cap_limit,
                    initial_rows,
                    lazy: true,
                    pinned: false,
                    gdp: Vec::new(),
                    mqa: Vec::new(),
                    mtp_kv: None,
                    mtp_pending_h: DevBuf::empty(),
                    live_tokens: Vec::new(),
                    live_img_keys: Vec::new(),
                    snapshots: Vec::new(),
                    exact_greedy_tok: None,
                    last_active: std::time::Instant::now(),
                });
            } else {
                let (gdp, mqa, mtp_kv, mtp_pending_h) = Self::alloc_session_buffers(
                    n_gdp,
                    n_mqa,
                    conv_c,
                    h,
                    d_v,
                    d_k,
                    initial_rows,
                    hp.head_dim,
                    opt.kv_format,
                    hp.idx_dim,
                    hp.n_embd,
                    has_mtp,
                )?;
                sessions.push(SessionState {
                    pos: 0,
                    mtp_kv_start: 0,
                    cap_rows: initial_rows,
                    cap_limit,
                    initial_rows,
                    lazy: false,
                    pinned: false,
                    gdp,
                    mqa,
                    mtp_kv,
                    mtp_pending_h,
                    live_tokens: Vec::new(),
                    live_img_keys: Vec::new(),
                    snapshots: Vec::new(),
                    exact_greedy_tok: None,
                    last_active: std::time::Instant::now(),
                });
            }
        }

        let max_dense_ff = hp
            .ffns
            .iter()
            .map(|f| match *f {
                FfnKind::Dense { n_ff } => n_ff,
                _ => 0,
            })
            .max()
            .unwrap_or(1)
            .max(1);
        let max_exp_ff = hp
            .ffns
            .iter()
            .map(|f| match *f {
                FfnKind::Moe { n_ff_exp } => n_ff_exp,
                _ => 0,
            })
            .max()
            .unwrap_or(1)
            .max(1);

        let idx_score_chunk = max_chunk
            .min((8 * 1024 * 1024 / slot_cap.max(1)).max(MAX_VERIFY_ROWS))
            .max(MAX_VERIFY_ROWS);

        let max_w_elems = (hp.n_embd * max_dense_ff)
            .max(hp.n_embd * c_k)
            .max(hp.n_embd * max_exp_ff)
            .max(hp.n_embd * hp.n_head * hp.head_dim)
            .max(2 * hp.n_embd * hp.n_embd);
        let max_x_elems = max_chunk * max_dense_ff.max(2 * hp.n_embd).max(hp.n_head * hp.head_dim);
        let scratch_f16 = DevBuf::alloc((max_w_elems + max_x_elems) * 2)?;

        let n_embd = hp.n_embd;
        let q_dim = hp.n_head * hp.head_dim;
        let ptr_sz = std::mem::size_of::<*mut f32>();

        // Verify rollback buffers + MTP activation scratch (allocated when MTP or DFlash2 is loaded)
        let has_dflash_opt = opt.drafter_mode.uses_dflash() && opt.dflash_path.is_some();
        let mut verify_conv_snaps = Vec::new();
        let mut verify_ssm_snaps = Vec::new();
        if has_mtp || has_dflash_opt {
            for _ in 0..n_gdp {
                verify_conv_snaps.push(DevBuf::alloc(MAX_VERIFY_ROWS * conv_c * 3 * 4)?);
                verify_ssm_snaps.push(DevBuf::alloc(MAX_VERIFY_ROWS * h * d_v * d_k * 4)?);
            }
        }
        let (h_trunk_buf, mtp_x_buf, mtp_res_buf, mtp_h_out, mtp_h_in) = if has_mtp {
            (
                DevBuf::alloc(max_chunk * n_embd * 4)?,
                DevBuf::alloc(max_chunk * n_embd * 4)?,
                DevBuf::alloc(max_chunk * n_embd * 4)?,
                DevBuf::alloc(max_chunk * n_embd * 4)?,
                DevBuf::alloc(max_chunk * n_embd * 4)?,
            )
        } else if has_dflash_opt {
            (
                DevBuf::alloc(MAX_VERIFY_ROWS * n_embd * 4)?,
                DevBuf::empty(),
                DevBuf::empty(),
                DevBuf::empty(),
                DevBuf::empty(),
            )
        } else {
            (
                DevBuf::empty(),
                DevBuf::empty(),
                DevBuf::empty(),
                DevBuf::empty(),
                DevBuf::empty(),
            )
        };

        let gdp_conv_ptrs_d = DevBuf::alloc(n_gdp.max(1) * MAX_BATCH_SLOTS * ptr_sz)?;
        let gdp_ssm_ptrs_d = DevBuf::alloc(n_gdp.max(1) * MAX_BATCH_SLOTS * ptr_sz)?;
        let tok_d = DevBuf::alloc(max_chunk * 4)?;
        let streams = DevBuf::alloc(max_chunk * hp.hc_mult * n_embd * 4)?;
        let cur = DevBuf::alloc(max_chunk * n_embd * 4)?;
        let cur_q8 = DevBuf::alloc(max_chunk * (n_embd / 32) * 36)?;
        let cur_bf16 = DevBuf::alloc(max_chunk * n_embd * 2)?;
        let shortcut = DevBuf::alloc(max_chunk * n_embd * 4)?;
        let shortcut_q8 = DevBuf::alloc(max_chunk * (n_embd / 32) * 36)?;
        let act_q8_cols = max_dense_ff
            .max(max_exp_ff)
            .max(2 * n_embd)
            .max(q_dim)
            .max(hp.moe_latent_size);
        let act_q8 = DevBuf::alloc(max_chunk * (act_q8_cols / 32) * 36)?;
        let upd = DevBuf::alloc(max_chunk * n_embd * 4)?;
        let q_raw = DevBuf::alloc(max_chunk * c_q * 4)?;
        let k_raw = DevBuf::alloc(max_chunk * c_k * 4)?;
        let v_raw = DevBuf::alloc(max_chunk * c_v * 4)?;
        let q_mix = DevBuf::alloc(max_chunk * c_q * 4)?;
        let k_mix = DevBuf::alloc(max_chunk * c_k * 4)?;
        let v_mix = DevBuf::alloc(max_chunk * c_v * 4)?;
        let alpha_raw = DevBuf::alloc(max_chunk * h * 4)?;
        let beta_raw = DevBuf::alloc(max_chunk * r * h * 4)?;
        let gate_raw = DevBuf::alloc(max_chunk * hp.ssm_d_inner * 4)?;
        let gdp_out = DevBuf::alloc(max_chunk * hp.ssm_d_inner * 4)?;
        let mqa_q = DevBuf::alloc(max_chunk * q_dim * 4)?;
        let mqa_k = DevBuf::alloc(max_chunk * hp.head_dim * 4)?;
        let mqa_v = DevBuf::alloc(max_chunk * hp.head_dim * 4)?;
        let mqa_out = DevBuf::alloc(max_chunk * q_dim * 4)?;
        let idx_k_buf = DevBuf::alloc(max_chunk * hp.idx_dim * 4)?;
        let idx_q_buf = DevBuf::alloc(max_chunk * hp.idx_heads * hp.idx_dim * 4)?;
        let idx_w_buf = DevBuf::alloc(max_chunk * hp.idx_heads * 4)?;
        let idx_scores = DevBuf::alloc(idx_score_chunk * slot_cap * 4)?;
        let idx_topk = DevBuf::alloc(max_chunk * hp.idx_topk * 4)?;
        let dense_mid = DevBuf::alloc(max_chunk * max_dense_ff * 4)?;
        let router_logits = DevBuf::alloc(max_chunk * hp.n_expert * 4)?;
        let router_ids = DevBuf::alloc(max_chunk * hp.n_expert_used * 4)?;
        let router_w = DevBuf::alloc(max_chunk * hp.n_expert_used * 4)?;
        let latent = DevBuf::alloc(max_chunk * hp.moe_latent_size * 4)?;
        let exp_up_q8_bytes = (max_chunk * hp.n_expert_used * (max_exp_ff / 32) * 36)
            .max(max_chunk * hp.n_expert_used * max_exp_ff * 2);
        let exp_up_q8 = DevBuf::alloc(exp_up_q8_bytes)?;
        let exp_down = DevBuf::alloc(max_chunk * hp.n_expert_used * hp.moe_latent_size * 4)?;
        let shexp_mid = DevBuf::alloc(max_chunk * max_exp_ff * 4)?;
        let shexp_q8 = DevBuf::alloc(max_chunk * (max_exp_ff / 32) * 36)?;
        let shexp_out = DevBuf::alloc(max_chunk * n_embd * 4)?;
        let logits_d = DevBuf::alloc(MAX_VERIFY_ROWS * hp.n_vocab * 4)?;
        let argmax_d = DevBuf::alloc(MAX_VERIFY_ROWS * 4)?;
        let argmax_prob_d = DevBuf::alloc(MAX_VERIFY_ROWS * 4)?;
        let topk_ids_d = DevBuf::alloc(MAX_VERIFY_ROWS * 128 * 4)?;
        let topk_vals_d = DevBuf::alloc(MAX_VERIFY_ROWS * 128 * 4)?;
        let topk_max_d = DevBuf::alloc(MAX_VERIFY_ROWS * 4)?;
        let topk_sum_d = DevBuf::alloc(MAX_VERIFY_ROWS * 4)?;
        let nan_flag_d = DevBuf::alloc(8)?;
        // HIP graph capture cache (all B=1..=8 graphs use slot-independent TknSlotView[0..B])
        let pos_d = DevBuf::alloc(MAX_BATCH_SLOTS * 4)?;
        let slot_view_d = DevBuf::alloc(MAX_BATCH_SLOTS * std::mem::size_of::<TknSlotView>())?;
        let mtp_slot_view_d = DevBuf::alloc(MAX_BATCH_SLOTS * std::mem::size_of::<TknSlotView>())?;

        // Optionally build compact English/code/special MTP draft head directly from GGUF tokenizer
        let (draft_output_d, draft_to_target) = if has_mtp
            && opt.mtp_draft_vocab_en
            && opt.mtp_draft_vocab > 0
            && opt.mtp_draft_vocab < hp.n_vocab
            && block32_bytes(weights.output.qtype).is_some()
            && (n_embd % 32) == 0
        {
            Self::build_en_draft_head(
                model_path,
                &tkn,
                weights.output,
                n_embd,
                hp.n_vocab,
                opt.mtp_draft_vocab,
                stream,
            )?
        } else {
            (DevBuf::empty(), Vec::new())
        };

        let snap_bytes: usize = verify_conv_snaps.iter().map(DevBuf::bytes).sum::<usize>()
            + verify_ssm_snaps.iter().map(DevBuf::bytes).sum::<usize>();
        let scratch_bytes = snap_bytes
            + h_trunk_buf.bytes()
            + mtp_x_buf.bytes()
            + mtp_res_buf.bytes()
            + mtp_h_out.bytes()
            + mtp_h_in.bytes()
            + gdp_conv_ptrs_d.bytes()
            + gdp_ssm_ptrs_d.bytes()
            + tok_d.bytes()
            + streams.bytes()
            + cur.bytes()
            + cur_q8.bytes()
            + cur_bf16.bytes()
            + shortcut.bytes()
            + shortcut_q8.bytes()
            + act_q8.bytes()
            + upd.bytes()
            + q_raw.bytes()
            + k_raw.bytes()
            + v_raw.bytes()
            + q_mix.bytes()
            + k_mix.bytes()
            + v_mix.bytes()
            + alpha_raw.bytes()
            + beta_raw.bytes()
            + gate_raw.bytes()
            + gdp_out.bytes()
            + mqa_q.bytes()
            + mqa_k.bytes()
            + mqa_v.bytes()
            + mqa_out.bytes()
            + idx_k_buf.bytes()
            + idx_q_buf.bytes()
            + idx_w_buf.bytes()
            + idx_scores.bytes()
            + idx_topk.bytes()
            + dense_mid.bytes()
            + router_logits.bytes()
            + router_ids.bytes()
            + router_w.bytes()
            + latent.bytes()
            + exp_up_q8.bytes()
            + exp_down.bytes()
            + shexp_mid.bytes()
            + shexp_q8.bytes()
            + shexp_out.bytes()
            + scratch_f16.bytes()
            + logits_d.bytes()
            + argmax_d.bytes()
            + argmax_prob_d.bytes()
            + draft_output_d.bytes();

        let npu_dir = opt
            .npu_dir
            .clone()
            .or_else(|| std::env::var_os("TALUS_NPU_DIR").map(PathBuf::from));
        let npu = npu_dir
            .as_deref()
            .and_then(|d| NpuPrefillState::init(d, &tkn, &weights, max_chunk, stream));

        let dflash = if opt.drafter_mode.uses_dflash() {
            if let Some(ref df_path) = opt.dflash_path {
                let emb_rb = block32_bytes(weights.tok_embd.qtype)
                    .map(|b| (hp.n_embd / 32) * b)
                    .unwrap_or(hp.n_embd * 2);
                let shortlist_map =
                    crate::dflash::build_ascii_shortlist_from_gguf(model_path, 65536);
                let target_head = crate::dflash::DFlashTargetHead {
                    embed_ptr: weights.tok_embd.ptr,
                    embed_qtype: weights.tok_embd.qtype as i32,
                    embed_row_bytes: emb_rb,
                    lm_head_ptr: weights.output.ptr,
                    lm_head_qtype: weights.output.qtype as i32,
                    n_vocab: hp.n_vocab as i32,
                    shortlist: crate::dflash::DFlashShortlist::default(),
                    shortlist_map,
                };
                match crate::dflash::DFlashEngine::load(df_path, target_head, n_sessions, stream) {
                    Ok(df) => Some(df),
                    Err(e) => {
                        eprintln!(
                            "talus-nemochonk: DFlash2 init failed ({e}); falling back to MTP"
                        );
                        None
                    }
                }
            } else {
                None
            }
        } else {
            None
        };
        let dflash_tap_sel: u8 = match std::env::var("TALUS_NEMOCHONK_DF_TAP")
            .unwrap_or_default()
            .trim()
            .to_ascii_lowercase()
            .as_str()
        {
            "head" => 0,
            "next" => 1,
            "mean" => 2,
            "s0" => 3,
            "s1" => 4,
            "s2" => 5,
            "norm_head" => 7,
            "cur_ffn" => 8,
            "unit_next" => 9,
            "unit_head" => 10,
            _ => 6, // "norm_next": RMSNorm(blk.{il+1}.hc_attn_read @ streams, blk.{il+1}.attn_norm) / output_norm
        };
        let dflash_min_p: f32 = std::env::var("TALUS_NEMOCHONK_DF_MIN_P")
            .ok()
            .and_then(|v| v.trim().parse::<f32>().ok())
            .unwrap_or(-1.0); // < 0: dynamic EV-optimal stopping; 0.0: full W; > 0: static floor
        let dflash_tree_enabled = dflash.is_some()
            && std::env::var("TALUS_DFLASH_TREE")
                .map(|v| matches!(v.trim(), "1" | "true" | "TRUE" | "yes" | "on"))
                .unwrap_or(false);
        let dflash_tree_max_nodes: usize = std::env::var("TALUS_DFLASH_TREE_NODES")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(MAX_VERIFY_ROWS)
            .clamp(2, MAX_VERIFY_ROWS);
        let dflash_tree_max_branch: usize = std::env::var("TALUS_DFLASH_TREE_BRANCH")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(4)
            .clamp(1, 8);
        let dflash_tree_max_depth: usize = std::env::var("TALUS_DFLASH_TREE_DEPTH")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(15)
            .clamp(1, 15);
        let dflash_tree_min_p: f32 = std::env::var("TALUS_DFLASH_TREE_MIN_P")
            .ok()
            .and_then(|v| v.trim().parse::<f32>().ok())
            .unwrap_or(0.02);
        let tree_parent_d = DevBuf::alloc(MAX_VERIFY_ROWS * 4)?;
        let tree_mask_d = DevBuf::alloc(MAX_VERIFY_ROWS * 4)?;
        let tree_path_d = DevBuf::alloc(MAX_VERIFY_ROWS * 4)?;
        if dflash_tree_enabled {
            eprintln!(
                "talus-nemochonk: Tree-DFlash2 enabled (max_nodes={dflash_tree_max_nodes} max_branch={dflash_tree_max_branch} max_depth={dflash_tree_max_depth} min_p={dflash_tree_min_p:.3})"
            );
        }

        let kv_cfg = opt.kv_config.clone().unwrap_or_else(|| KvConfig {
            format: Some(talus_core_api::KvFormat::from_tkn_abi(opt.kv_format)),
            format_explicit: true,
            pool_tokens: opt.kv_pool_tokens,
            grow: Some(opt.kv_grow),
            idle_evict_s: opt.kv_idle_evict_s,
            ..KvConfig::default()
        });
        let mut kv_ledger = KvPoolLedger::new(kv_cfg, max_ctx, n_sessions);
        {
            let backend = NemochonkKvBackend {
                sessions: &mut sessions,
                n_gdp,
                n_mqa,
                conv_c,
                ssm_n_group: h,
                ssm_d_v: d_v,
                ssm_d_state: d_k,
                head_dim: hp.head_dim,
                idx_dim: hp.idx_dim,
                n_embd: hp.n_embd,
                kv_format: opt.kv_format,
                has_mtp,
                stream,
            };
            kv_ledger.sync_from_backend(&backend);
        }

        Ok(Self {
            tkn,
            weights,
            mtp,
            stream,
            blas,
            opts: opt.clone(),
            max_ctx,
            max_chunk,
            slot_cap,
            n_gdp,
            n_mqa,
            conv_c,
            scratch_bytes,
            mem_dirty: true,
            sessions,
            kv_ledger,
            expert_cache: std::sync::Mutex::new(expert_cache),
            expert_source: std::sync::Mutex::new(expert_source),
            moe_sparse_pair,
            expert_cache_cfg,
            guard_active: false,
            gdp_shadow: DevBuf::empty(),
            pf_npu_gdp_shadow: DevBuf::empty(),
            active_session: 0,
            pressure_protected: Vec::new(),
            pressure_eviction_enabled: false,
            pressure_evictions: Vec::new(),
            layer_to_state_idx,
            gdp_conv_ptrs_d,
            gdp_ssm_ptrs_d,
            verify_conv_snaps,
            verify_ssm_snaps,
            h_trunk_buf,
            mtp_x_buf,
            mtp_res_buf,
            mtp_h_out,
            mtp_h_in,
            tok_d,
            streams,
            cur,
            cur_q8,
            cur_bf16,
            shortcut,
            shortcut_q8,
            act_q8,
            upd,
            q_raw,
            k_raw,
            v_raw,
            q_mix,
            k_mix,
            v_mix,
            alpha_raw,
            beta_raw,
            gate_raw,
            gdp_out,
            mqa_q,
            mqa_k,
            mqa_v,
            mqa_out,
            idx_k_buf,
            idx_q_buf,
            idx_w_buf,
            idx_scores,
            idx_topk,
            dense_mid,
            router_logits,
            router_ids,
            router_w,
            latent,
            exp_up_q8,
            exp_down,
            shexp_mid,
            shexp_q8,
            shexp_out,
            scratch_f16,
            logits_d,
            argmax_d,
            argmax_prob_d,
            topk_ids_d,
            topk_vals_d,
            topk_max_d,
            topk_sum_d,
            nan_flag_d,
            logits_h: vec![0.0f32; MAX_VERIFY_ROWS * hp.n_vocab],
            draft_output_d,
            draft_to_target,
            sh_stream,
            ev_sh_start,
            ev_sh_done,
            use_sh_stream,
            pos_d,
            slot_view_d,
            mtp_slot_view_d,
            use_graphs,
            graph_cache: HashMap::new(),
            vision_rows_d: DevBuf::empty(),
            vision_total_rows: 0,
            vision_cursor: 0,
            mtp_vision_cursor: 0,
            npu,
            dflash,
            dflash_tap_sel,
            dflash_min_p,
            dflash_tree_enabled,
            dflash_tree_max_nodes,
            dflash_tree_max_branch,
            dflash_tree_max_depth,
            dflash_tree_min_p,
            tree_parent_d,
            tree_mask_d,
            tree_path_d,
            conv_cache: {
                let cc_cfg = opt
                    .conv_cache_config
                    .clone()
                    .unwrap_or_else(talus_state::ConvCacheCliConfig::from_env);
                let ident = talus_state::disk::DiskIdentity {
                    hash: talus_state::fnv64(
                        format!(
                            "nemochonk:{}:{}:{}:{}:{}",
                            hp.n_layer, hp.n_embd, hp.n_head, hp.head_dim, opt.kv_format
                        )
                        .as_bytes(),
                    ),
                    desc: format!("nemochonk-L{}-kv{}", hp.n_layer, opt.kv_format),
                };
                talus_state::TieredConvCache::from_cli_config(
                    &cc_cfg,
                    ident,
                    std::sync::Arc::new(encode_nemo_parked_payload),
                    std::sync::Arc::new(decode_nemo_parked_payload),
                )
            },
            pf_prof: (std::env::var("TALUS_NEMOCHONK_PF_PROF").as_deref() == Ok("1"))
                .then(|| std::cell::RefCell::new(PfEvProf::new())),
            check_finite_layers: std::env::var("TALUS_NEMOCHONK_CHECK_FINITE_LAYERS").as_deref()
                == Ok("1"),
            yield_ev_start: ptr::null_mut(),
            yield_ev_end: ptr::null_mut(),
            yield_ev_dec: ptr::null_mut(),
            yield_streams_save: None,
        })
    }

    pub fn npu_stats(&self) -> Option<TknNpuStats> {
        let npu = self.npu.as_ref()?;
        let mut st = TknNpuStats::default();
        unsafe {
            (self.tkn.npu_get_stats)(npu.ctx, &mut st);
        }
        Some(st)
    }

    fn build_en_draft_head(
        model_path: &Path,
        tkn: &Tkn,
        output_w: DevTensor,
        n_embd: usize,
        n_vocab: usize,
        cap: usize,
        stream: hipStream_t,
    ) -> Result<(DevBuf, Vec<i32>)> {
        let g = talus_gguf::GgufModel::open(model_path)?;
        let Some(talus_gguf::GgufValue::Array(arr)) = g.get_metadata("tokenizer.ggml.tokens")
        else {
            return Ok((DevBuf::empty(), Vec::new()));
        };
        let mut selected: Vec<i32> = Vec::with_capacity(cap);
        for (idx, val) in arr.iter().enumerate() {
            if idx >= n_vocab || selected.len() >= cap {
                break;
            }
            let keep = if idx < 1256 {
                true
            } else if let Some(s) = val.as_str() {
                s.chars().all(|c| {
                    c.is_ascii()
                        || matches!(
                            c,
                            'Ġ' | 'Ċ'
                                | 'ĉ'
                                | '’'
                                | '‘'
                                | '“'
                                | '”'
                                | '—'
                                | '–'
                                | '•'
                                | '×'
                                | '÷'
                                | '≤'
                                | '≥'
                                | '≠'
                                | '→'
                                | '²'
                                | '³'
                        )
                })
            } else {
                false
            };
            if keep {
                selected.push(idx as i32);
            }
        }
        if selected.len() < 1024 || selected.len() >= n_vocab {
            return Ok((DevBuf::empty(), Vec::new()));
        }
        let n_rows = selected.len();
        let blk_bytes = block32_bytes(output_w.qtype).unwrap_or(34);
        let row_bytes = (n_embd / 32) * blk_bytes;
        let dst = DevBuf::alloc(n_rows * row_bytes)?;
        let ids_d = DevBuf::alloc(n_rows * 4)?;
        ckh(
            unsafe {
                hip_sys::hipMemcpyAsync(
                    ids_d.as_mut_ptr(),
                    selected.as_ptr() as *const c_void,
                    n_rows * 4,
                    hip_sys::hipMemcpyKind::hipMemcpyHostToDevice,
                    stream,
                )
            },
            "hipMemcpyAsync draft_vocab ids",
        )?;
        ck(
            unsafe {
                (tkn.gather_rows)(
                    output_w.ptr,
                    ids_d.as_i32(),
                    dst.as_mut_ptr(),
                    n_rows as c_int,
                    row_bytes,
                    stream as *mut c_void,
                )
            },
            "tkn_gather_rows draft_vocab",
        )?;
        ckh(
            unsafe { hip_sys::hipStreamSynchronize(stream) },
            "hipStreamSynchronize draft_vocab",
        )?;
        eprintln!(
            "talus-nemochonk: built compact MTP draft head ({n_rows} en/code/special rows up to id {}, {:.1} MiB)",
            selected.last().copied().unwrap_or(0),
            dst.bytes() as f64 / (1024.0 * 1024.0),
        );
        Ok((dst, selected))
    }

    /// Pre-captures solo/verify/MTP HIP graphs (including W=2..=8 + W=16 for CopyProposer/SuffixDrafter/MTP)
    /// on session 0 during server boot so live requests pay 0 ms capture overhead.
    pub fn warmup_graphs(&mut self, mtp_depth: usize) -> Result<()> {
        if !self.graphs_allowed() {
            return Ok(());
        }
        let t0 = std::time::Instant::now();
        let dummy = [1i32; MAX_VERIFY_ROWS];
        if self.mtp.is_some() && mtp_depth > 0 {
            for w in 2..=MAX_VERIFY_ROWS {
                self.launch_or_capture_batch_graph(&[0], &[&dummy[..w]], &[0], 1)?;
            }
            // Also pre-capture B=1 MTP single-step ping-pong draft graphs (even & odd steps, prob & argmax)
            let draft_vocab = self.mtp_draft_vocab_len();
            self.launch_or_capture_mtp_step_graph(&[0], &[1], &[0], draft_vocab, true, false)?;
            self.launch_or_capture_mtp_step_graph(&[0], &[1], &[0], draft_vocab, false, false)?;
            self.launch_or_capture_mtp_step_graph(&[0], &[1], &[0], draft_vocab, true, true)?;
            self.launch_or_capture_mtp_step_graph(&[0], &[1], &[0], draft_vocab, false, true)?;
        } else {
            self.launch_or_capture_batch_graph(&[0], &[&dummy[..1]], &[0], 0)?;
        }
        ckh(
            unsafe { hip_sys::hipStreamSynchronize(self.stream) },
            "hipStreamSynchronize warmup_graphs",
        )?;
        self.reset_session(0)?;
        eprintln!(
            "talus-nemochonk: pre-captured {} HIP graph(s) in {:.1} ms",
            self.graph_cache.len(),
            t0.elapsed().as_secs_f64() * 1000.0,
        );
        Ok(())
    }

    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn alloc_session_buffers(
        n_gdp: usize,
        n_mqa: usize,
        conv_c: usize,
        h: usize,
        d_v: usize,
        d_k: usize,
        kv_rows: usize,
        head_dim: usize,
        kv_format: u32,
        idx_dim: usize,
        n_embd: usize,
        has_mtp: bool,
    ) -> Result<(
        Vec<GdpLayerState>,
        Vec<MqaLayerState>,
        Option<MqaLayerState>,
        DevBuf,
    )> {
        let mut gdp = Vec::with_capacity(n_gdp);
        for _ in 0..n_gdp {
            gdp.push(GdpLayerState {
                conv_state: DevBuf::alloc_zeroed(conv_c * 3 * 4)?,
                ssm_state: DevBuf::alloc_zeroed(h * d_v * d_k * 4)?,
            });
        }
        let mut mqa = Vec::with_capacity(n_mqa);
        let k_rb = kv_row_bytes(kv_format, false, head_dim);
        let v_rb = kv_row_bytes(kv_format, true, head_dim);
        for _ in 0..n_mqa {
            mqa.push(MqaLayerState {
                k_cache: DevBuf::alloc_zeroed(kv_rows * k_rb)?,
                v_cache: DevBuf::alloc_zeroed(kv_rows * v_rb)?,
                k_idx_cache: DevBuf::alloc_zeroed(kv_rows * idx_dim * 2)?,
            });
        }
        let mtp_kv = if has_mtp {
            Some(MqaLayerState {
                k_cache: DevBuf::alloc_zeroed(kv_rows * k_rb)?,
                v_cache: DevBuf::alloc_zeroed(kv_rows * v_rb)?,
                k_idx_cache: DevBuf::alloc_zeroed(kv_rows * idx_dim * 2)?,
            })
        } else {
            None
        };
        let mtp_pending_h = DevBuf::alloc_zeroed(n_embd * 4)?;
        Ok((gdp, mqa, mtp_kv, mtp_pending_h))
    }

    pub fn tkn(&self) -> Tkn {
        self.tkn
    }

    /// Uploads pre-computed Pixtral vision embedding rows (`n_rows * n_embd` F32) to device
    /// memory so subsequent `prefill` chunks overwrite `[IMG]` (token ID 10) embeddings in order.
    pub fn set_vision_rows(&mut self, rows_flat: &[f32]) -> Result<()> {
        let n_embd = self.weights.hp.n_embd;
        if rows_flat.is_empty() {
            self.clear_vision_rows();
            return Ok(());
        }
        if rows_flat.len() % n_embd != 0 {
            return Err(CoreError::InvalidArgument {
                reason: format!(
                    "nemochonk vision: rows length {} not divisible by n_embd {n_embd}",
                    rows_flat.len()
                ),
            });
        }
        let n_bytes = rows_flat.len() * 4;
        if self.vision_rows_d.bytes() < n_bytes {
            self.vision_rows_d = DevBuf::alloc(n_bytes)?;
        }
        ckh(
            unsafe {
                hip_sys::hipMemcpyAsync(
                    self.vision_rows_d.as_mut_ptr(),
                    rows_flat.as_ptr() as *const c_void,
                    n_bytes,
                    hip_sys::hipMemcpyKind::hipMemcpyHostToDevice,
                    self.stream,
                )
            },
            "hipMemcpyAsync vision_rows",
        )?;
        self.vision_total_rows = rows_flat.len() / n_embd;
        self.vision_cursor = 0;
        self.mtp_vision_cursor = 0;
        Ok(())
    }

    pub fn clear_vision_rows(&mut self) {
        self.vision_total_rows = 0;
        self.vision_cursor = 0;
        self.mtp_vision_cursor = 0;
    }

    /// Release the device-side picture-row arena as part of an explicit cache eviction. Normal
    /// request completion only resets its cursors so the next picture can reuse the allocation.
    pub fn evict_vision_rows(&mut self) {
        self.clear_vision_rows();
        self.vision_rows_d = DevBuf::empty();
        self.mem_dirty = true;
    }

    fn splice_vision_into_cur(&self, tokens: &[i32], cursor: &mut usize) -> Result<()> {
        if self.vision_total_rows == 0 || *cursor >= self.vision_total_rows {
            return Ok(());
        }
        let n_embd = self.weights.hp.n_embd;
        let row_bytes = n_embd * 4;
        let mut i = 0usize;
        while i < tokens.len() && *cursor < self.vision_total_rows {
            if tokens[i] != super::vision::IMG_TOK {
                i += 1;
                continue;
            }
            // Coalesce contiguous runs of [IMG] tokens into one D2D memcpy!
            let start = i;
            let mut run = 0usize;
            while i < tokens.len()
                && tokens[i] == super::vision::IMG_TOK
                && *cursor + run < self.vision_total_rows
            {
                i += 1;
                run += 1;
            }
            ckh(
                unsafe {
                    hip_sys::hipMemcpyAsync(
                        self.cur.as_mut_f32().add(start * n_embd) as *mut c_void,
                        self.vision_rows_d.as_f32().add(*cursor * n_embd) as *const c_void,
                        run * row_bytes,
                        hip_sys::hipMemcpyKind::hipMemcpyDeviceToDevice,
                        self.stream,
                    )
                },
                "hipMemcpyAsync splice vision",
            )?;
            *cursor += run;
        }
        Ok(())
    }

    pub fn hp(&self) -> &NemochonkHparams {
        &self.weights.hp
    }

    pub fn opts(&self) -> &NemochonkOptions {
        &self.opts
    }

    /// KV cache format as a kernel launch arg (TKN_KV_*; fixed at boot, graph-safe).
    pub fn kvf(&self) -> c_int {
        self.opts.kv_format as c_int
    }

    /// MQA K/V cache row bytes per token for the configured `--kv` format.
    pub fn k_row_bytes(&self) -> usize {
        kv_row_bytes(self.opts.kv_format, false, self.weights.hp.head_dim)
    }

    pub fn v_row_bytes(&self) -> usize {
        kv_row_bytes(self.opts.kv_format, true, self.weights.hp.head_dim)
    }

    pub fn has_mtp(&self) -> bool {
        self.mtp.is_some()
    }

    pub fn has_dflash(&self) -> bool {
        self.dflash.is_some()
    }

    /// Returns true if DFlash2 is loaded and `slot`'s K/V ring is synchronized with the trunk's
    /// current position (so solo drafting can run immediately without a ring mismatch).
    pub fn dflash_ready_for_slot(&self, slot: usize) -> bool {
        self.dflash
            .as_ref()
            .is_some_and(|df| df.slot_pos(slot) == self.session_pos(slot))
    }

    pub fn dflash_is_causal(&self) -> bool {
        self.dflash.as_ref().is_some_and(|df| df.meta().causal)
    }

    pub fn dflash_tree_enabled(&self) -> bool {
        self.dflash_tree_enabled && self.dflash.is_some()
    }

    pub fn dflash_draft_tree_solo(
        &mut self,
        slot: usize,
        anchor: i32,
        max_depth_room: usize,
    ) -> Result<SpecTree> {
        let pos = self.session_pos(slot);
        let min_p = self.dflash_min_p;
        let max_nodes = self.dflash_tree_max_nodes.min(MAX_VERIFY_ROWS);
        let max_depth = self.dflash_tree_max_depth.min(max_depth_room);
        let max_branch = self.dflash_tree_max_branch;
        let min_branch_p = self.dflash_tree_min_p;
        let stream = self.stream;
        let Some(ref mut df) = self.dflash else {
            return Ok(SpecTree::from_chain(anchor, &[], &[]));
        };
        let tree = df.draft_tree_solo(
            slot,
            anchor,
            pos,
            max_nodes,
            max_depth,
            max_branch,
            min_branch_p,
            stream,
        )?;
        if min_p < 0.0 && tree.len() > 2 {
            let t_base: f32 = std::env::var("TALUS_NEMOCHONK_DF_TBASE")
                .ok()
                .and_then(|v| v.trim().parse::<f32>().ok())
                .unwrap_or(28.0);
            let dt: f32 = std::env::var("TALUS_NEMOCHONK_DF_DT")
                .ok()
                .and_then(|v| v.trim().parse::<f32>().ok())
                .unwrap_or(4.2);
            return Ok(tree.prune_ev_optimal(t_base, dt, max_nodes));
        }
        Ok(tree)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dflash_draft_solo(
        &mut self,
        slot: usize,
        anchor: i32,
        max_drafts: usize,
        tau: f32,
        seed: u32,
        ctr: u32,
    ) -> Result<crate::dflash::DFlashDraftOut> {
        let pos = self.session_pos(slot);
        let min_p = self.dflash_min_p;
        let stream = self.stream;
        let Some(ref mut df) = self.dflash else {
            return Ok(crate::dflash::DFlashDraftOut::default());
        };
        let mut out = df.draft_solo(slot, anchor, pos, max_drafts, tau, seed, ctr, stream)?;
        if out.tokens.is_empty() {
            return Ok(out);
        }
        if min_p < 0.0 {
            // Dynamic EV-optimal stopping: maximize E[tokens] / (T_base + dT * n_drafts)
            // Calibrated to NemoChonk gfx1151 verify latency curve (T_base ~ 26-30ms, dT ~ 4.2ms/draft).
            let t_base: f32 = std::env::var("TALUS_NEMOCHONK_DF_TBASE")
                .ok()
                .and_then(|v| v.trim().parse::<f32>().ok())
                .unwrap_or(28.0);
            let dt: f32 = std::env::var("TALUS_NEMOCHONK_DF_DT")
                .ok()
                .and_then(|v| v.trim().parse::<f32>().ok())
                .unwrap_or(4.2);
            let score_exp: f32 = std::env::var("TALUS_NEMOCHONK_DF_QEXP")
                .ok()
                .and_then(|v| v.trim().parse::<f32>().ok())
                .unwrap_or(1.0);
            let best_k = out.select_ev_optimal(t_base, dt, score_exp);
            out.truncate(best_k);
            return Ok(out);
        }
        let mut keep_n = 0usize;
        for (i, &sc) in out.scores.iter().enumerate() {
            keep_n = i + 1;
            // Always keep at least 3 drafts (matching MTP floor); stop further drafts once confidence drops.
            if min_p > 0.0 && i >= 2 && sc < min_p {
                break;
            }
        }
        out.truncate(keep_n);
        Ok(out)
    }

    #[inline]
    fn tap_dflash_layer(&self, il: usize, t: usize, is_prefill: bool) -> Result<()> {
        let Some(ref df) = self.dflash else {
            return Ok(());
        };
        let Some(tap_idx) = df.tap_index(il) else {
            return Ok(());
        };
        let hp = &self.weights.hp;
        let dst = if is_prefill {
            df.pf_tap_buf(tap_idx)
        } else {
            df.ver_tap_buf(tap_idx)
        };
        if matches!(self.dflash_tap_sel, 6 | 7 | 9 | 10) {
            let (w_read, norm_w) = match self.dflash_tap_sel {
                6 if il + 1 < hp.n_layer => (
                    self.weights.layers[il + 1].hc_attn_read.as_f32(),
                    self.weights.layers[il + 1].attn_norm.as_f32(),
                ),
                6 | 7 => (
                    self.weights.hc_head_read.as_f32(),
                    self.weights.output_norm.as_f32(),
                ),
                9 if il + 1 < hp.n_layer => (
                    self.weights.layers[il + 1].hc_attn_read.as_f32(),
                    ptr::null(),
                ),
                _ => (self.weights.hc_head_read.as_f32(), ptr::null()),
            };
            return ck(
                unsafe {
                    (self.tkn.hc_read_norm)(
                        self.streams.as_f32(),
                        w_read,
                        norm_w,
                        dst,
                        t as c_int,
                        hp.hc_mult as c_int,
                        hp.n_embd as c_int,
                        hp.rms_eps,
                        self.stream as *mut c_void,
                    )
                },
                "tkn_hc_read_norm dflash tap",
            );
        }
        let (w_read, ns_arg): (*const f32, c_int) = match self.dflash_tap_sel {
            1 => (
                if il + 1 < hp.n_layer {
                    self.weights.layers[il + 1].hc_attn_read.as_f32()
                } else {
                    self.weights.hc_head_read.as_f32()
                },
                hp.hc_mult as c_int,
            ),
            2 => (ptr::null(), hp.hc_mult as c_int),
            3 => (ptr::null(), -1),
            4 => (ptr::null(), -2),
            5 => (ptr::null(), -3),
            8 => {
                let w = match self.weights.layers[il].ffn {
                    FfnWeights::Dense { hc_ffn_read, .. } => hc_ffn_read.as_f32(),
                    FfnWeights::Moe(ref m) => m.hc_ffn_read.as_f32(),
                    FfnWeights::None => self.weights.layers[il].hc_attn_read.as_f32(),
                };
                (w, hp.hc_mult as c_int)
            }
            _ => (self.weights.hc_head_read.as_f32(), hp.hc_mult as c_int),
        };
        ck(
            unsafe {
                (self.tkn.hc_read)(
                    self.streams.as_f32(),
                    w_read,
                    dst,
                    t as c_int,
                    ns_arg,
                    hp.n_embd as c_int,
                    self.stream as *mut c_void,
                )
            },
            "tkn_hc_read dflash tap",
        )
    }

    pub fn mtp_bytes(&self) -> usize {
        let m = self.mtp.as_ref().map(|m| m.total_bytes).unwrap_or(0);
        let d = self
            .dflash
            .as_ref()
            .map(|df| {
                let (w, k) = df.footprint_bytes();
                (w + k) as usize
            })
            .unwrap_or(0);
        m + d
    }

    pub fn max_context(&self) -> usize {
        self.max_ctx
    }

    pub fn weights_bytes(&self) -> usize {
        self.weights.total_bytes
    }

    pub fn scratch_bytes(&self) -> usize {
        self.scratch_bytes
    }

    pub fn kv_bytes(&self) -> usize {
        self.sessions
            .iter()
            .map(SessionState::allocated_bytes)
            .sum()
    }

    pub fn kv_primary_bytes(&self) -> usize {
        self.sessions
            .first()
            .map(SessionState::allocated_bytes)
            .unwrap_or(0)
    }

    pub fn kv_slots_bytes(&self) -> usize {
        self.sessions
            .iter()
            .skip(1)
            .map(SessionState::allocated_bytes)
            .sum()
    }

    pub fn total_pos(&self) -> usize {
        self.sessions.iter().map(|s| s.pos).sum()
    }

    /// Live MoE expert-cache statistics (honest `reclaimable_bytes = 0` when eager/non-VMM).
    pub fn expert_cache_stats(&self) -> talus_mem::ExpertCacheStats {
        self.expert_cache
            .lock()
            .ok()
            .and_then(|g| g.as_ref().map(talus_mem::SparseVmmExpertCache::stats))
            .unwrap_or_default()
    }

    /// True when the GPU residency guard kernel is available and every MoE layer pair has at
    /// least one resident fallback expert.
    #[inline]
    fn can_speculate_guard(&self) -> bool {
        self.tkn.expert_residency_guard.is_some()
            && self.expert_cache.lock().ok().is_some_and(|g| {
                g.as_ref()
                    .is_some_and(talus_mem::SparseVmmExpertCache::guard_ready)
            })
    }

    #[inline]
    fn experts_all_resident(&self) -> bool {
        self.expert_cache.lock().ok().is_some_and(|g| {
            g.as_ref()
                .is_none_or(talus_mem::SparseVmmExpertCache::all_resident)
        })
    }

    /// True when HIP graphs may safely capture and replay: either expert caching is off, all
    /// experts are resident, or the GPU residency guard is ready for partial residency.
    #[inline]
    fn graphs_allowed(&self) -> bool {
        if !self.use_graphs {
            return false;
        }
        self.experts_all_resident() || self.can_speculate_guard()
    }

    /// Async GPU-side snapshot of `slots`' GDP recurrent states (`conv_state` + `ssm_state`) into
    /// `self.gdp_shadow` for exact rollback on a rare speculative decode miss.
    fn snapshot_gdp_dev(&mut self, slots: &[usize]) -> Result<()> {
        let total_b: usize = slots
            .iter()
            .flat_map(|&si| self.sessions[si].gdp.iter())
            .map(|g| g.conv_state.bytes() + g.ssm_state.bytes())
            .sum();
        if total_b == 0 {
            return Ok(());
        }
        if self.gdp_shadow.bytes() < total_b {
            self.gdp_shadow = DevBuf::alloc(total_b)?;
        }
        let mut off = 0usize;
        let base = self.gdp_shadow.as_mut_ptr() as *mut u8;
        for &si in slots {
            for g in &self.sessions[si].gdp {
                let cb = g.conv_state.bytes();
                ckh(
                    unsafe {
                        hip_sys::hipMemcpyAsync(
                            base.add(off) as *mut c_void,
                            g.conv_state.as_ptr(),
                            cb,
                            hip_sys::hipMemcpyKind::hipMemcpyDeviceToDevice,
                            self.stream,
                        )
                    },
                    "gdp shadow save conv D2D",
                )?;
                off += cb;
                let sb = g.ssm_state.bytes();
                ckh(
                    unsafe {
                        hip_sys::hipMemcpyAsync(
                            base.add(off) as *mut c_void,
                            g.ssm_state.as_ptr(),
                            sb,
                            hip_sys::hipMemcpyKind::hipMemcpyDeviceToDevice,
                            self.stream,
                        )
                    },
                    "gdp shadow save ssm D2D",
                )?;
                off += sb;
            }
        }
        Ok(())
    }

    /// Restores `slots`' GDP recurrent states from `self.gdp_shadow` after a speculative miss.
    fn restore_gdp_dev(&mut self, slots: &[usize]) -> Result<()> {
        let mut off = 0usize;
        let base = self.gdp_shadow.as_ptr() as *const u8;
        for &si in slots {
            for g in &mut self.sessions[si].gdp {
                let cb = g.conv_state.bytes();
                ckh(
                    unsafe {
                        hip_sys::hipMemcpyAsync(
                            g.conv_state.as_mut_ptr(),
                            base.add(off) as *const c_void,
                            cb,
                            hip_sys::hipMemcpyKind::hipMemcpyDeviceToDevice,
                            self.stream,
                        )
                    },
                    "gdp shadow restore conv D2D",
                )?;
                off += cb;
                let sb = g.ssm_state.bytes();
                ckh(
                    unsafe {
                        hip_sys::hipMemcpyAsync(
                            g.ssm_state.as_mut_ptr(),
                            base.add(off) as *const c_void,
                            sb,
                            hip_sys::hipMemcpyKind::hipMemcpyDeviceToDevice,
                            self.stream,
                        )
                    },
                    "gdp shadow restore ssm D2D",
                )?;
                off += sb;
            }
        }
        Ok(())
    }

    /// Saves `session`'s GDP recurrent states, `mtp_pending_h`, and scalar cursors into
    /// `self.pf_npu_gdp_shadow` (isolated from `self.gdp_shadow` used by interleaved decode yields)
    /// so a mid-chunk NPU timeout/corruption can roll back and replay the chunk cleanly on GPU.
    fn save_prefill_chunk_rollback(&mut self, session: usize) -> Result<PrefillChunkRollback> {
        let sess = &self.sessions[session];
        let rb = PrefillChunkRollback {
            pos: sess.pos,
            live_len: sess.live_tokens.len(),
            mtp_kv_start: sess.mtp_kv_start,
            vision_cursor: self.vision_cursor,
            mtp_vision_cursor: self.mtp_vision_cursor,
        };
        let gdp_b: usize = sess
            .gdp
            .iter()
            .map(|g| g.conv_state.bytes() + g.ssm_state.bytes())
            .sum();
        let mtp_b = sess.mtp_pending_h.bytes();
        let total_b = gdp_b + mtp_b;
        if total_b == 0 {
            return Ok(rb);
        }
        if self.pf_npu_gdp_shadow.bytes() < total_b {
            self.pf_npu_gdp_shadow = DevBuf::alloc(total_b)?;
        }
        let mut off = 0usize;
        let base = self.pf_npu_gdp_shadow.as_mut_ptr() as *mut u8;
        for g in &self.sessions[session].gdp {
            let cb = g.conv_state.bytes();
            ckh(
                unsafe {
                    hip_sys::hipMemcpyAsync(
                        base.add(off) as *mut c_void,
                        g.conv_state.as_ptr(),
                        cb,
                        hip_sys::hipMemcpyKind::hipMemcpyDeviceToDevice,
                        self.stream,
                    )
                },
                "pf npu shadow save conv D2D",
            )?;
            off += cb;
            let sb = g.ssm_state.bytes();
            ckh(
                unsafe {
                    hip_sys::hipMemcpyAsync(
                        base.add(off) as *mut c_void,
                        g.ssm_state.as_ptr(),
                        sb,
                        hip_sys::hipMemcpyKind::hipMemcpyDeviceToDevice,
                        self.stream,
                    )
                },
                "pf npu shadow save ssm D2D",
            )?;
            off += sb;
        }
        if mtp_b > 0 {
            ckh(
                unsafe {
                    hip_sys::hipMemcpyAsync(
                        base.add(off) as *mut c_void,
                        self.sessions[session].mtp_pending_h.as_ptr(),
                        mtp_b,
                        hip_sys::hipMemcpyKind::hipMemcpyDeviceToDevice,
                        self.stream,
                    )
                },
                "pf npu shadow save mtp_pending_h D2D",
            )?;
        }
        Ok(rb)
    }

    /// Restores `session`'s pre-chunk state saved by [`Self::save_prefill_chunk_rollback`].
    fn restore_prefill_chunk_rollback(
        &mut self,
        session: usize,
        rb: &PrefillChunkRollback,
    ) -> Result<()> {
        let mut off = 0usize;
        let base = self.pf_npu_gdp_shadow.as_ptr() as *const u8;
        for g in &mut self.sessions[session].gdp {
            let cb = g.conv_state.bytes();
            ckh(
                unsafe {
                    hip_sys::hipMemcpyAsync(
                        g.conv_state.as_mut_ptr(),
                        base.add(off) as *const c_void,
                        cb,
                        hip_sys::hipMemcpyKind::hipMemcpyDeviceToDevice,
                        self.stream,
                    )
                },
                "pf npu shadow restore conv D2D",
            )?;
            off += cb;
            let sb = g.ssm_state.bytes();
            ckh(
                unsafe {
                    hip_sys::hipMemcpyAsync(
                        g.ssm_state.as_mut_ptr(),
                        base.add(off) as *const c_void,
                        sb,
                        hip_sys::hipMemcpyKind::hipMemcpyDeviceToDevice,
                        self.stream,
                    )
                },
                "pf npu shadow restore ssm D2D",
            )?;
            off += sb;
        }
        let mtp_b = self.sessions[session].mtp_pending_h.bytes();
        if mtp_b > 0 {
            ckh(
                unsafe {
                    hip_sys::hipMemcpyAsync(
                        self.sessions[session].mtp_pending_h.as_mut_ptr(),
                        base.add(off) as *const c_void,
                        mtp_b,
                        hip_sys::hipMemcpyKind::hipMemcpyDeviceToDevice,
                        self.stream,
                    )
                },
                "pf npu shadow restore mtp_pending_h D2D",
            )?;
        }
        let sess = &mut self.sessions[session];
        sess.pos = rb.pos;
        sess.live_tokens.truncate(rb.live_len);
        sess.mtp_kv_start = rb.mtp_kv_start;
        self.vision_cursor = rb.vision_cursor;
        self.mtp_vision_cursor = rb.mtp_vision_cursor;
        Ok(())
    }

    /// Destroys all captured HIP graphs (re-captured lazily on next use).
    pub fn drop_graphs(&mut self) {
        if self.graph_cache.is_empty() {
            return;
        }
        unsafe {
            let _ = hip_sys::hipStreamSynchronize(self.stream);
        }
        for (_, exec) in self.graph_cache.drain() {
            if !exec.is_null() {
                unsafe {
                    let _ = hip_sys::hipGraphExecDestroy(exec);
                }
            }
        }
    }

    /// Reclaims up to `target_bytes` of cold unpinned VMM expert chunks (`ShedClass::ExpertCache`).
    pub fn shrink_expert_cache(&mut self, target_bytes: u64) -> u64 {
        let (rep, drop_g) = {
            let Ok(mut guard) = self.expert_cache.lock() else {
                return 0;
            };
            let Some(ref mut ec) = *guard else {
                return 0;
            };
            let rep = ec.evict_coldest(target_bytes);
            let drop_g = rep.slots > 0 && !ec.all_resident() && !ec.guard_ready();
            (rep, drop_g)
        };
        if drop_g {
            self.drop_graphs();
        }
        if rep.bytes > 0 {
            self.mem_dirty = true;
        }
        rep.bytes
    }

    pub fn conv_cache_bytes(&self) -> usize {
        self.conv_cache.bytes()
    }

    pub fn pin_session(&mut self, session: usize) -> usize {
        if let Some(sess) = self.sessions.get_mut(session) {
            sess.pinned = true;
            sess.pos
        } else {
            0
        }
    }

    pub fn unpin_all(&mut self) {
        for sess in &mut self.sessions {
            sess.pinned = false;
        }
        let pairs: Vec<(Vec<i32>, Vec<String>)> = self
            .conv_cache
            .entries()
            .iter()
            .map(|e| (e.tokens.clone(), e.img_keys.clone()))
            .collect();
        for (toks, imgs) in pairs {
            self.conv_cache.set_pinned(&toks, &imgs, false);
        }
    }

    pub fn clear_conv_cache(&mut self) -> usize {
        let n = self.conv_cache.len();
        if self.conv_cache.clear() > 0 {
            self.mem_dirty = true;
        }
        n
    }

    /// Evicts oldest unpinned parked conversations until at least `target_bytes` are freed
    /// (`0` = all unpinned). Returns exact bytes freed.
    pub fn shrink_conv_cache(&mut self, target_bytes: usize) -> usize {
        let freed = self.conv_cache.evict_unpinned_bytes(target_bytes, true);
        if freed > 0 {
            self.mem_dirty = true;
        }
        freed
    }

    /// Frees idle, unpinned session KV allocations (excluding `protected`) until at least
    /// `target_bytes` of device KV memory have been released (`0` = all idle unpinned).
    /// Returns `(freed_session_indices, exact_kv_bytes_released)`.
    pub fn shrink_idle_sessions(
        &mut self,
        protected: &[usize],
        target_bytes: u64,
    ) -> (Vec<usize>, u64) {
        let before = self.kv_bytes() as u64;
        let mut freed_sessions = Vec::new();
        for session in 0..self.n_sessions() {
            let reclaimed = before.saturating_sub(self.kv_bytes() as u64);
            if target_bytes > 0 && reclaimed >= target_bytes {
                break;
            }
            if protected.contains(&session) || self.sessions[session].pinned {
                continue;
            }
            if !self.sessions[session].lazy && self.free_session(session) {
                freed_sessions.push(session);
            }
        }
        let freed_bytes = before.saturating_sub(self.kv_bytes() as u64);
        if !freed_sessions.is_empty() {
            self.mem_dirty = true;
        }
        (freed_sessions, freed_bytes)
    }

    /// Evict all idle, unpinned KV and parked-conversation caches without unloading model weights.
    ///
    /// Sessions in `protected` and pinned sessions/parked entries are left untouched. Lazy
    /// sessions are already evicted and are simply omitted from the returned list of newly freed
    /// sessions.
    pub fn evict_idle_caches(&mut self, protected: &[usize]) -> Vec<usize> {
        let mut freed = Vec::new();
        for session in 0..self.n_sessions() {
            if protected.contains(&session) || self.sessions[session].pinned {
                continue;
            }
            if self.sessions[session].lazy {
                // A lazy session has no device arena, but it can still carry reset metadata after
                // an unusual restore/error path. Clear that metadata without allocating it.
                let _ = self.reset_session(session);
            } else if self.free_session(session) {
                freed.push(session);
            }
        }
        // Remove all unpinned parked entries while keeping pinned ones untouched.
        let unpinned: Vec<usize> = self
            .conv_cache
            .entries()
            .iter()
            .enumerate()
            .filter(|(_, e)| !e.pinned)
            .map(|(i, _)| i)
            .collect();
        if !unpinned.is_empty() {
            for idx in unpinned.into_iter().rev() {
                let _ = self.conv_cache.take(idx);
            }
            self.mem_dirty = true;
        }
        freed
    }

    pub fn take_mem_dirty(&mut self) -> bool {
        let d = self.mem_dirty;
        self.mem_dirty = false;
        d
    }

    pub fn set_spec_min_p(&mut self, v: f32) -> f32 {
        let prev = self.opts.spec_min_p;
        self.opts.spec_min_p = v.clamp(0.0, 1.0);
        prev
    }

    /// Enables shared-pool pressure eviction and sets the sessions that are currently in use.
    /// The serve loop calls this before each quantum and before admitting a new slot.  It is
    /// opt-in so embedders that do not track slot activity retain the old fail-fast behavior.
    pub fn set_pressure_eviction_protected(&mut self, protected: &[usize]) {
        self.pressure_protected = protected.to_vec();
        self.pressure_protected.sort_unstable();
        self.pressure_protected.dedup();
        self.pressure_eviction_enabled = true;
    }

    /// Returns sessions released by pressure eviction since the last call.
    pub fn take_pressure_evictions(&mut self) -> Vec<usize> {
        std::mem::take(&mut self.pressure_evictions)
    }

    /// Constructs the [`NemochonkKvBackend`] view and builds a busy mask combining
    /// `self.pressure_protected` with any `extra_busy` indices.
    fn kv_busy_mask(&self, extra_busy: &[bool], extra_protected: &[usize]) -> Vec<bool> {
        let mut mask = vec![false; self.sessions.len()];
        for (i, &b) in extra_busy.iter().enumerate() {
            if b && i < mask.len() {
                mask[i] = true;
            }
        }
        if self.pressure_eviction_enabled {
            for &s in &self.pressure_protected {
                if s < mask.len() {
                    mask[s] = true;
                }
            }
        } else {
            // When caller has not opted into pressure eviction, protect all sibling slots
            // during ensure_kv_capacity so legacy callers never see surprise evictions.
            mask.fill(true);
        }
        for &s in extra_protected {
            if s < mask.len() {
                mask[s] = true;
            }
        }
        mask
    }

    fn make_kv_backend(&mut self) -> (&mut KvPoolLedger, NemochonkKvBackend<'_>) {
        let hp = &self.weights.hp;
        let h = hp.ssm_n_group;
        let d_k = hp.ssm_d_state;
        let d_v = hp.ssm_d_inner / h;
        let backend = NemochonkKvBackend {
            sessions: &mut self.sessions,
            n_gdp: self.n_gdp,
            n_mqa: self.n_mqa,
            conv_c: self.conv_c,
            ssm_n_group: h,
            ssm_d_v: d_v,
            ssm_d_state: d_k,
            head_dim: hp.head_dim,
            idx_dim: hp.idx_dim,
            n_embd: hp.n_embd,
            kv_format: self.opts.kv_format,
            has_mtp: self.mtp.is_some(),
            stream: self.stream,
        };
        (&mut self.kv_ledger, backend)
    }

    /// Unified TTL idle eviction sweep (`--kv-idle-evict`) driven by [`KvPoolLedger`].
    pub fn evict_expired_idle(&mut self, now: std::time::Instant, busy: &[bool]) -> Vec<usize> {
        let (ledger, mut backend) = self.make_kv_backend();
        let evicted = ledger.evict_idle(&mut backend, now, busy, |_, _| {});
        if !evicted.is_empty() {
            self.mem_dirty = true;
        }
        evicted
    }

    /// Explicit `EVICT`/`BEVICT` driven by [`KvPoolLedger`].
    pub fn evict_now_idle(&mut self, busy: &[bool]) -> (bool, Vec<usize>) {
        let (any_busy, evicted) = {
            let (ledger, mut backend) = self.make_kv_backend();
            ledger.evict_now(&mut backend, busy, |_, _| {})
        };
        // Remove all unpinned parked entries while keeping pinned ones untouched.
        let unpinned: Vec<usize> = self
            .conv_cache
            .entries()
            .iter()
            .enumerate()
            .filter(|(_, e)| !e.pinned)
            .map(|(i, _)| i)
            .collect();
        if !unpinned.is_empty() {
            for idx in unpinned.into_iter().rev() {
                let _ = self.conv_cache.take(idx);
            }
            self.mem_dirty = true;
        }
        if !evicted.is_empty() {
            self.mem_dirty = true;
        }
        (any_busy, evicted)
    }

    /// Releases idle, unpinned, non-protected sessions in **LRU (`last_active`) order** until
    /// `freed >= target_bytes` via [`KvPoolLedger::shrink`].
    pub fn shrink_idle_caches_lru(
        &mut self,
        protected: &[usize],
        target_bytes: u64,
    ) -> (Vec<usize>, u64) {
        let mut busy = vec![false; self.sessions.len()];
        for &p in protected {
            if p < busy.len() {
                busy[p] = true;
            }
        }
        let (evicted, freed) = {
            let (ledger, mut backend) = self.make_kv_backend();
            ledger.shrink(&mut backend, target_bytes, &busy, |_, _| {})
        };
        if !evicted.is_empty() {
            self.mem_dirty = true;
        }
        (evicted, freed)
    }

    /// Ensures `session` is allocated and holds `needed_rows` via [`KvPoolLedger`].
    pub fn ensure_session_kv(
        &mut self,
        session: usize,
        needed_rows: usize,
        extra_protected: &[usize],
    ) -> Result<()> {
        let busy = self.kv_busy_mask(&[], extra_protected);
        let copy_rows = self.sessions[session].pos;
        let out = {
            let (ledger, mut backend) = self.make_kv_backend();
            ledger.ensure_capacity(
                &mut backend,
                session,
                needed_rows,
                copy_rows,
                &busy,
                |_, _| {},
            )?
        };
        if !out.evicted.is_empty() {
            for &victim in &out.evicted {
                self.pressure_evictions.push(victim);
                eprintln!("talus-nemochonk: KV pressure eviction session {victim}");
                if self.active_session == victim {
                    self.active_session = session;
                }
            }
            self.mem_dirty = true;
        }
        if out.resized {
            self.mem_dirty = true;
            eprintln!(
                "talus-nemochonk: session {session} KV resized to {} rows (total kv {:.1} MiB)",
                out.new_cap,
                self.kv_bytes() as f64 / (1024.0 * 1024.0),
            );
        }
        Ok(())
    }

    pub fn n_sessions(&self) -> usize {
        self.sessions.len()
    }

    pub fn session_cap_limit(&self, session: usize) -> usize {
        self.sessions[session].cap_limit
    }

    pub fn session_cap_rows(&self, session: usize) -> usize {
        let s = &self.sessions[session];
        if s.lazy {
            0
        } else {
            s.cap_rows
        }
    }

    pub fn activate(&mut self, session: usize) {
        debug_assert!(session < self.sessions.len());
        self.active_session = session;
        self.sessions[session].last_active = std::time::Instant::now();
        self.kv_ledger.touch(session);
    }

    pub fn pos(&self) -> usize {
        self.sessions[self.active_session].pos
    }

    pub fn session_pos(&self, session: usize) -> usize {
        self.sessions[session].pos
    }

    pub fn max_chunk(&self) -> usize {
        self.max_chunk
    }

    pub fn ensure_session(&mut self, session: usize) -> Result<()> {
        if !self.sessions[session].lazy {
            return Ok(());
        }
        let init_rows = self.sessions[session].initial_rows.max(1);
        self.ensure_session_kv(session, init_rows, &[])
    }

    fn invalidate_session_graphs(&mut self, _session: usize) {
        // All B=1..=8 HIP graphs read per-slot pointers indirectly from TknSlotView[0..B]
        // (and dynamic gdp_{conv,ssm}_ptrs_d), so session free / KV grow never invalidates graphs.
    }

    pub fn free_session(&mut self, session: usize) -> bool {
        if self.sessions[session].pinned {
            return false;
        }
        self.invalidate_session_graphs(session);
        let freed = {
            let (_ledger, mut backend) = self.make_kv_backend();
            backend.shrink_slot(session, 0).unwrap_or(0)
        };
        if freed > 0 || !self.sessions[session].lazy {
            let sess = &mut self.sessions[session];
            sess.lazy = true;
            sess.cap_rows = 0;
            sess.pos = 0;
            self.kv_ledger.mark_reset(session);
            self.mem_dirty = true;
            return true;
        }
        false
    }

    fn grow_mqa_layer(
        old: &MqaLayerState,
        copy_rows: usize,
        new_cap: usize,
        k_rb: usize,
        v_rb: usize,
        idx_dim: usize,
        stream: hipStream_t,
    ) -> Result<MqaLayerState> {
        let kc = DevBuf::alloc(new_cap * k_rb)?;
        let vc = DevBuf::alloc(new_cap * v_rb)?;
        let ki = DevBuf::alloc(new_cap * idx_dim * 2)?;
        if copy_rows > 0 {
            ckh(
                unsafe {
                    hip_sys::hipMemcpyAsync(
                        kc.as_mut_ptr(),
                        old.k_cache.as_ptr(),
                        copy_rows * k_rb,
                        hip_sys::hipMemcpyKind::hipMemcpyDeviceToDevice,
                        stream,
                    )
                },
                "kv grow k_cache",
            )?;
            ckh(
                unsafe {
                    hip_sys::hipMemcpyAsync(
                        vc.as_mut_ptr(),
                        old.v_cache.as_ptr(),
                        copy_rows * v_rb,
                        hip_sys::hipMemcpyKind::hipMemcpyDeviceToDevice,
                        stream,
                    )
                },
                "kv grow v_cache",
            )?;
            ckh(
                unsafe {
                    hip_sys::hipMemcpyAsync(
                        ki.as_mut_ptr(),
                        old.k_idx_cache.as_ptr(),
                        copy_rows * idx_dim * 2,
                        hip_sys::hipMemcpyKind::hipMemcpyDeviceToDevice,
                        stream,
                    )
                },
                "kv grow k_idx_cache",
            )?;
        }
        Ok(MqaLayerState {
            k_cache: kc,
            v_cache: vc,
            k_idx_cache: ki,
        })
    }

    pub fn ensure_kv_capacity(&mut self, session: usize, needed_rows: usize) -> Result<()> {
        let (cap_rows, lazy) = {
            let sess = &self.sessions[session];
            (sess.cap_rows, sess.lazy)
        };
        if !lazy && needed_rows <= cap_rows {
            self.kv_ledger.touch(session);
            return Ok(());
        }
        self.ensure_session_kv(session, needed_rows, &[])
    }

    /// Preflights every session in a packed operation before growing any of them via [`KvPoolLedger`].
    fn ensure_kv_capacities(&mut self, requests: &[(usize, usize)]) -> Result<()> {
        let protected: Vec<usize> = requests.iter().map(|(s, _)| *s).collect();
        for &(session, needed_rows) in requests {
            self.ensure_session_kv(session, needed_rows, &protected)?;
        }
        Ok(())
    }

    pub fn reset(&mut self) -> Result<()> {
        self.reset_session(self.active_session)
    }

    pub fn reset_session(&mut self, session: usize) -> Result<()> {
        if let Some(ref mut df) = self.dflash {
            df.reset_slot(session);
        }
        if session < self.sessions.len() && self.sessions[session].lazy {
            let sess = &mut self.sessions[session];
            sess.pos = 0;
            sess.mtp_kv_start = 0;
            sess.live_tokens.clear();
            sess.live_img_keys.clear();
            sess.snapshots.clear();
            return Ok(());
        }
        self.ensure_session(session)?;
        if self.opts.kv_grow {
            let cap_rows = self.sessions[session].cap_rows;
            let init_rows = INITIAL_KV_ROWS.min(self.sessions[session].cap_limit);
            if cap_rows > init_rows {
                self.invalidate_session_graphs(session);
                let head_dim = self.weights.hp.head_dim;
                let k_rb = kv_row_bytes(self.opts.kv_format, false, head_dim);
                let v_rb = kv_row_bytes(self.opts.kv_format, true, head_dim);
                let idx_dim = self.weights.hp.idx_dim;
                let mut new_mqa = Vec::with_capacity(self.n_mqa);
                for old in &self.sessions[session].mqa {
                    new_mqa.push(Self::grow_mqa_layer(
                        old,
                        0,
                        init_rows,
                        k_rb,
                        v_rb,
                        idx_dim,
                        self.stream,
                    )?);
                }
                let new_mtp_kv = if let Some(ref old_mtp) = self.sessions[session].mtp_kv {
                    Some(Self::grow_mqa_layer(
                        old_mtp,
                        0,
                        init_rows,
                        k_rb,
                        v_rb,
                        idx_dim,
                        self.stream,
                    )?)
                } else {
                    None
                };
                ckh(
                    unsafe { hip_sys::hipStreamSynchronize(self.stream) },
                    "kv shrink sync",
                )?;
                self.sessions[session].mqa = new_mqa;
                self.sessions[session].mtp_kv = new_mtp_kv;
                self.sessions[session].cap_rows = init_rows;
                self.mem_dirty = true;
                eprintln!(
                    "talus-nemochonk: session {session} KV shrank {cap_rows} -> {init_rows} rows (total kv {:.1} MiB)",
                    self.kv_bytes() as f64 / (1024.0 * 1024.0),
                );
            }
        }
        let sess = &mut self.sessions[session];
        for st in &sess.gdp {
            ckh(
                unsafe {
                    hip_sys::hipMemsetAsync(
                        st.conv_state.as_mut_ptr(),
                        0,
                        st.conv_state.bytes(),
                        self.stream,
                    )
                },
                "hipMemsetAsync conv_state",
            )?;
            ckh(
                unsafe {
                    hip_sys::hipMemsetAsync(
                        st.ssm_state.as_mut_ptr(),
                        0,
                        st.ssm_state.bytes(),
                        self.stream,
                    )
                },
                "hipMemsetAsync ssm_state",
            )?;
        }
        if !sess.mtp_pending_h.is_empty() {
            ckh(
                unsafe {
                    hip_sys::hipMemsetAsync(
                        sess.mtp_pending_h.as_mut_ptr(),
                        0,
                        sess.mtp_pending_h.bytes(),
                        self.stream,
                    )
                },
                "hipMemsetAsync mtp_pending_h",
            )?;
        }
        sess.pos = 0;
        sess.mtp_kv_start = 0;
        sess.live_tokens.clear();
        sess.live_img_keys.clear();
        sess.snapshots.clear();
        sess.exact_greedy_tok = None;
        Ok(())
    }

    pub fn peek_exact_greedy_tok(&self, session: usize) -> Option<i32> {
        self.sessions.get(session).and_then(|s| s.exact_greedy_tok)
    }

    pub fn take_exact_greedy_tok(&mut self, session: usize) -> Option<i32> {
        self.sessions
            .get_mut(session)
            .and_then(|s| s.exact_greedy_tok.take())
    }

    pub fn save_gdp_snapshot(&mut self, session: usize) -> Result<()> {
        self.save_gdp_snapshot_with_pred(session, None)
    }

    pub fn save_gdp_snapshot_with_pred(
        &mut self,
        session: usize,
        exact_greedy_tok: Option<i32>,
    ) -> Result<()> {
        if self.sessions[session].lazy || self.sessions[session].pos == 0 {
            return Ok(());
        }
        let pos = self.sessions[session].pos;
        if self.sessions[session].live_tokens.len() != pos {
            return Ok(());
        }
        {
            let sess = &mut self.sessions[session];
            if let Some(existing) = sess
                .snapshots
                .iter_mut()
                .find(|s| s.tokens.len() == pos && s.tokens == sess.live_tokens)
            {
                if existing.exact_greedy_tok.is_none() && exact_greedy_tok.is_some() {
                    existing.exact_greedy_tok = exact_greedy_tok;
                }
                return Ok(());
            }
        }
        let total_bytes: usize = self.sessions[session]
            .gdp
            .iter()
            .map(|g| g.conv_state.bytes() + g.ssm_state.bytes())
            .sum();
        let mut payload = vec![0u8; total_bytes];
        let mut off = 0usize;
        for g in &self.sessions[session].gdp {
            let cb = g.conv_state.bytes();
            ckh(
                unsafe {
                    hip_sys::hipMemcpyAsync(
                        payload[off..off + cb].as_mut_ptr() as *mut c_void,
                        g.conv_state.as_ptr(),
                        cb,
                        hip_sys::hipMemcpyKind::hipMemcpyDeviceToHost,
                        self.stream,
                    )
                },
                "snapshot conv D2H",
            )?;
            off += cb;
            let sb = g.ssm_state.bytes();
            ckh(
                unsafe {
                    hip_sys::hipMemcpyAsync(
                        payload[off..off + sb].as_mut_ptr() as *mut c_void,
                        g.ssm_state.as_ptr(),
                        sb,
                        hip_sys::hipMemcpyKind::hipMemcpyDeviceToHost,
                        self.stream,
                    )
                },
                "snapshot ssm D2H",
            )?;
            off += sb;
        }
        let pending_h = if !self.sessions[session].mtp_pending_h.is_empty() {
            let pb = self.sessions[session].mtp_pending_h.bytes();
            let mut buf = vec![0u8; pb];
            ckh(
                unsafe {
                    hip_sys::hipMemcpyAsync(
                        buf.as_mut_ptr() as *mut c_void,
                        self.sessions[session].mtp_pending_h.as_ptr(),
                        pb,
                        hip_sys::hipMemcpyKind::hipMemcpyDeviceToHost,
                        self.stream,
                    )
                },
                "snapshot pending_h D2H",
            )?;
            Some(buf)
        } else {
            None
        };
        ckh(
            unsafe { hip_sys::hipStreamSynchronize(self.stream) },
            "snapshot sync",
        )?;

        let sess = &mut self.sessions[session];
        // Never snapshot mid-image span (would leave partial image rows in a snapshot)
        if sess.live_tokens.last() == Some(&IMG_TOK) {
            return Ok(());
        }
        let n_imgs = count_img_spans(&sess.live_tokens);
        let snap_imgs = sess
            .live_img_keys
            .iter()
            .take(n_imgs)
            .cloned()
            .collect::<Vec<_>>();
        let snap = GdpSnapshot {
            tokens: sess.live_tokens.clone(),
            img_keys: snap_imgs,
            payload,
            pending_h,
            mtp_kv_start: sess.mtp_kv_start,
            exact_greedy_tok,
        };
        if let Some(slot) = sess.snapshots.iter_mut().find(|s| s.tokens.len() == pos) {
            *slot = snap;
        } else {
            if sess.snapshots.len() >= MAX_SNAPS_PER_SESSION {
                sess.snapshots.remove(0);
            }
            sess.snapshots.push(snap);
        }
        Ok(())
    }

    /// Computes `logits_d[0]` directly from `sessions[session].mtp_pending_h` (`h_trunk[pos - 1]`).
    /// Used when `prepare_prefix` hits an exact full-prompt cache match (`reuse == prompt.len()`),
    /// skipping all 40 transformer layers (`~3.7 ms` TTFT on repeat prompts!).
    pub fn logits_from_pending_h(&mut self, session: usize) -> Result<()> {
        let hp = &self.weights.hp;
        let s = self.stream as *mut c_void;
        let n_embd = hp.n_embd;
        ck(
            unsafe {
                (self.tkn.quantize_q8_1)(
                    self.sessions[session].mtp_pending_h.as_f32(),
                    self.cur_q8.as_mut_ptr(),
                    1,
                    n_embd as c_int,
                    s,
                )
            },
            "tkn_quantize_q8_1 pending_h",
        )?;
        self.linear_q8(
            self.weights.output,
            self.cur_q8.as_ptr(),
            Some(self.sessions[session].mtp_pending_h.as_f32()),
            self.logits_d.as_mut_f32(),
            n_embd,
            hp.n_vocab,
            1,
        )?;
        ckh(
            unsafe { hip_sys::hipStreamSynchronize(self.stream) },
            "hipStreamSynchronize logits_from_pending_h",
        )
    }

    pub fn prepare_prefix(
        &mut self,
        session: usize,
        prompt: &[i32],
        use_cache: bool,
    ) -> Result<usize> {
        self.prepare_prefix_with_imgs(session, prompt, &[], use_cache)
    }

    pub fn prepare_prefix_with_imgs(
        &mut self,
        session: usize,
        prompt: &[i32],
        img_keys: &[String],
        use_cache: bool,
    ) -> Result<usize> {
        self.ensure_session(session)?;
        self.sessions[session].exact_greedy_tok = None;
        if !use_cache || prompt.len() <= 1 {
            self.reset_session(session)?;
            self.sessions[session].live_img_keys = img_keys.to_vec();
            return Ok(0);
        }

        // Helper: check that the first `n` tokens of `prompt` match `cand_img_keys` for every image span in `prompt[..n]`.
        let imgs_match = |n: usize, cand_imgs: &[String]| -> bool {
            if splits_img_span(prompt, n) {
                return false;
            }
            let k = count_img_spans(&prompt[..n]);
            cand_imgs.len() >= k && img_keys.len() >= k && cand_imgs[..k] == img_keys[..k]
        };

        // 1. Fast path: `session` itself is ALREADY live at an exact prefix (or exact full match!)
        {
            let sess = &self.sessions[session];
            let n = sess.live_tokens.len();
            if !sess.live_tokens.is_empty()
                && n == sess.pos
                && (n < prompt.len() || (n == prompt.len() && self.mtp.is_some()))
                && prompt.starts_with(&sess.live_tokens)
                && imgs_match(n, &sess.live_img_keys)
            {
                let pos = sess.pos;
                let exact_pred = if n == prompt.len() {
                    sess.snapshots
                        .iter()
                        .find(|s| s.tokens.len() == n && s.tokens == sess.live_tokens)
                        .and_then(|s| s.exact_greedy_tok)
                } else {
                    None
                };
                self.sessions[session].live_img_keys = img_keys.to_vec();
                self.sessions[session].exact_greedy_tok = exact_pred;
                return Ok(pos);
            }
        }

        // 2. Cross-slot snapshot search: inspect `session` AND all other live/cached sessions for
        //    the longest saved snapshot whose tokens, image keys & MQA KV rows match `prompt`.
        let mut best: Option<(usize, usize, usize)> = None; // (src_session, snap_idx, reuse_len)
        for (src_idx, sess) in self.sessions.iter().enumerate() {
            if sess.lazy || sess.pos == 0 || sess.live_tokens.is_empty() {
                continue;
            }
            let lcp_live = sess
                .live_tokens
                .iter()
                .zip(prompt.iter())
                .take_while(|(a, b)| a == b)
                .count();
            if lcp_live == 0 {
                continue;
            }
            for (snap_idx, snap) in sess.snapshots.iter().enumerate() {
                let n = snap.tokens.len();
                if n == 0 || n > prompt.len() || n > lcp_live {
                    continue;
                }
                if n == prompt.len() && snap.pending_h.is_none() {
                    continue;
                }
                if prompt[..n] != snap.tokens[..] || !imgs_match(n, &snap.img_keys) {
                    continue;
                }
                let better = match best {
                    None => true,
                    Some((b_src, _, b_len)) => {
                        n > b_len || (n == b_len && src_idx == session && b_src != session)
                    }
                };
                if better {
                    best = Some((src_idx, snap_idx, n));
                }
            }
        }

        // 3. Tiered host-RAM + DiskCache conversation cache search (if no live session matched better).
        let best_live_len = best.map_or(0, |(_, _, n)| n);
        if let Some((tokens, keys, payload, _from_disk)) =
            self.conv_cache
                .find_and_restore_tiered(prompt, Some(img_keys), |n| {
                    n > best_live_len && !splits_img_span(prompt, n)
                })
        {
            let p_len = tokens.len();
            if !(p_len == prompt.len() && payload.pending_h.is_none()) {
                let _ = self.park_session_if_worthwhile(session);
                let payload_bytes = payload.payload_bytes();
                let entry = talus_state::ParkedEntry {
                    tokens,
                    img_keys: keys,
                    payload,
                    payload_bytes,
                    pinned: false,
                    last_used: 0,
                };
                self.restore_parked_into_session(session, &entry, img_keys)?;
                let _ = self.conv_cache.insert_with_admission(entry, None, true);
                self.mem_dirty = true;
                return Ok(p_len);
            }
        }

        if let Some((src_session, idx, reuse)) = best {
            if src_session != session {
                // Ensure dst KV has room for `reuse` rows and D2D-copy MQA + MTP KV rows 0..reuse!
                // The source is live input to the copy, so pressure eviction must not release it.
                let saved_protected = self.pressure_protected.clone();
                self.pressure_protected.push(src_session);
                let ensure_result = self.ensure_kv_capacity(session, reuse);
                self.pressure_protected = saved_protected;
                ensure_result?;
                let hp = &self.weights.hp;
                let k_bytes = reuse * kv_row_bytes(self.opts.kv_format, false, hp.head_dim);
                let v_bytes = reuse * kv_row_bytes(self.opts.kv_format, true, hp.head_dim);
                let idx_bytes = reuse * hp.idx_dim * 2;
                for l in 0..self.n_mqa {
                    let k_dst = self.sessions[session].mqa[l].k_cache.as_mut_ptr();
                    let k_src = self.sessions[src_session].mqa[l].k_cache.as_ptr();
                    let v_dst = self.sessions[session].mqa[l].v_cache.as_mut_ptr();
                    let v_src = self.sessions[src_session].mqa[l].v_cache.as_ptr();
                    let i_dst = self.sessions[session].mqa[l].k_idx_cache.as_mut_ptr();
                    let i_src = self.sessions[src_session].mqa[l].k_idx_cache.as_ptr();
                    ckh(
                        unsafe {
                            hip_sys::hipMemcpyAsync(
                                k_dst,
                                k_src,
                                k_bytes,
                                hip_sys::hipMemcpyKind::hipMemcpyDeviceToDevice,
                                self.stream,
                            )
                        },
                        "cross-slot share k_cache D2D",
                    )?;
                    ckh(
                        unsafe {
                            hip_sys::hipMemcpyAsync(
                                v_dst,
                                v_src,
                                v_bytes,
                                hip_sys::hipMemcpyKind::hipMemcpyDeviceToDevice,
                                self.stream,
                            )
                        },
                        "cross-slot share v_cache D2D",
                    )?;
                    ckh(
                        unsafe {
                            hip_sys::hipMemcpyAsync(
                                i_dst,
                                i_src,
                                idx_bytes,
                                hip_sys::hipMemcpyKind::hipMemcpyDeviceToDevice,
                                self.stream,
                            )
                        },
                        "cross-slot share k_idx D2D",
                    )?;
                }
                if let (Some(dst_m), Some(src_m)) = (
                    self.sessions[session].mtp_kv.as_ref(),
                    self.sessions[src_session].mtp_kv.as_ref(),
                ) {
                    let k_dst = dst_m.k_cache.as_mut_ptr();
                    let k_src = src_m.k_cache.as_ptr();
                    let v_dst = dst_m.v_cache.as_mut_ptr();
                    let v_src = src_m.v_cache.as_ptr();
                    let i_dst = dst_m.k_idx_cache.as_mut_ptr();
                    let i_src = src_m.k_idx_cache.as_ptr();
                    ckh(
                        unsafe {
                            hip_sys::hipMemcpyAsync(
                                k_dst,
                                k_src,
                                k_bytes,
                                hip_sys::hipMemcpyKind::hipMemcpyDeviceToDevice,
                                self.stream,
                            )
                        },
                        "cross-slot share mtp k_cache D2D",
                    )?;
                    ckh(
                        unsafe {
                            hip_sys::hipMemcpyAsync(
                                v_dst,
                                v_src,
                                v_bytes,
                                hip_sys::hipMemcpyKind::hipMemcpyDeviceToDevice,
                                self.stream,
                            )
                        },
                        "cross-slot share mtp v_cache D2D",
                    )?;
                    ckh(
                        unsafe {
                            hip_sys::hipMemcpyAsync(
                                i_dst,
                                i_src,
                                idx_bytes,
                                hip_sys::hipMemcpyKind::hipMemcpyDeviceToDevice,
                                self.stream,
                            )
                        },
                        "cross-slot share mtp k_idx D2D",
                    )?;
                }
                if let Some(ref mut df) = self.dflash {
                    if df.slot_pos(src_session) >= reuse {
                        let _ = df.copy_slot(src_session, session, reuse, self.stream);
                    } else {
                        df.reset_slot(session);
                    }
                }
            } else if let Some(ref mut df) = self.dflash {
                df.truncate_slot(session, reuse);
            }

            let mut off = 0usize;
            for l in 0..self.n_gdp {
                let cb = self.sessions[session].gdp[l].conv_state.bytes();
                let sb = self.sessions[session].gdp[l].ssm_state.bytes();
                let conv_dst = self.sessions[session].gdp[l].conv_state.as_mut_ptr();
                let ssm_dst = self.sessions[session].gdp[l].ssm_state.as_mut_ptr();
                let payload = &self.sessions[src_session].snapshots[idx].payload;
                ckh(
                    unsafe {
                        hip_sys::hipMemcpyAsync(
                            conv_dst,
                            payload[off..off + cb].as_ptr() as *const c_void,
                            cb,
                            hip_sys::hipMemcpyKind::hipMemcpyHostToDevice,
                            self.stream,
                        )
                    },
                    "restore conv H2D",
                )?;
                off += cb;
                ckh(
                    unsafe {
                        hip_sys::hipMemcpyAsync(
                            ssm_dst,
                            payload[off..off + sb].as_ptr() as *const c_void,
                            sb,
                            hip_sys::hipMemcpyKind::hipMemcpyHostToDevice,
                            self.stream,
                        )
                    },
                    "restore ssm H2D",
                )?;
                off += sb;
            }
            if let Some(ref ph) = self.sessions[src_session].snapshots[idx].pending_h {
                if !self.sessions[session].mtp_pending_h.is_empty() {
                    let ph_ptr = ph.as_ptr();
                    let ph_len = ph.len();
                    ckh(
                        unsafe {
                            hip_sys::hipMemcpyAsync(
                                self.sessions[session].mtp_pending_h.as_mut_ptr(),
                                ph_ptr as *const c_void,
                                ph_len,
                                hip_sys::hipMemcpyKind::hipMemcpyHostToDevice,
                                self.stream,
                            )
                        },
                        "restore pending_h H2D",
                    )?;
                }
            }
            ckh(
                unsafe { hip_sys::hipStreamSynchronize(self.stream) },
                "restore sync",
            )?;
            let src_mtp_start = self.sessions[src_session].mtp_kv_start;
            let snap_mtp_start = self.sessions[src_session].snapshots[idx].mtp_kv_start;
            let snap_pred = if reuse == prompt.len() {
                self.sessions[src_session].snapshots[idx].exact_greedy_tok
            } else {
                None
            };
            let cloned_snap = if src_session != session {
                Some(self.sessions[src_session].snapshots[idx].clone())
            } else {
                None
            };
            let mtp_kv_valid = src_mtp_start == snap_mtp_start && snap_mtp_start <= reuse;
            let next_mtp_start = if mtp_kv_valid { snap_mtp_start } else { reuse };
            let sess = &mut self.sessions[session];
            sess.pos = reuse;
            sess.mtp_kv_start = next_mtp_start;
            sess.live_tokens.clear();
            sess.live_tokens.extend_from_slice(&prompt[..reuse]);
            sess.live_img_keys = img_keys.to_vec();
            sess.exact_greedy_tok = snap_pred;
            if src_session == session {
                sess.snapshots.retain(|s| s.tokens.len() <= reuse);
            } else {
                sess.snapshots.clear();
                if let Some(cs) = cloned_snap {
                    sess.snapshots.push(cs);
                }
            }
            return Ok(reuse);
        }

        // Park outgoing session before resetting so another conversation can resume it later from RAM!
        let _ = self.park_session_if_worthwhile(session);
        self.reset_session(session)?;
        self.sessions[session].live_img_keys = img_keys.to_vec();
        Ok(0)
    }

    /// Captures a complete host-RAM `ParkedEntry<ParkedPayload>` image of `session`.
    fn capture_parked_session(
        &self,
        session: usize,
    ) -> Result<Option<talus_state::ParkedEntry<ParkedPayload>>> {
        let sess = &self.sessions[session];
        if sess.lazy || sess.pos == 0 || sess.live_tokens.len() != sess.pos {
            return Ok(None);
        }
        if sess.live_tokens.last() == Some(&IMG_TOK) {
            return Ok(None);
        }
        let pos = sess.pos;
        let hp = &self.weights.hp;
        let k_bytes = pos * kv_row_bytes(self.opts.kv_format, false, hp.head_dim);
        let v_bytes = pos * kv_row_bytes(self.opts.kv_format, true, hp.head_dim);
        let idx_bytes = pos * hp.idx_dim * 2;

        let gdp_total: usize = sess
            .gdp
            .iter()
            .map(|g| g.conv_state.bytes() + g.ssm_state.bytes())
            .sum();
        let mut gdp_payload = vec![0u8; gdp_total];
        let mut off = 0usize;
        for g in &sess.gdp {
            let cb = g.conv_state.bytes();
            ckh(
                unsafe {
                    hip_sys::hipMemcpyAsync(
                        gdp_payload[off..off + cb].as_mut_ptr() as *mut c_void,
                        g.conv_state.as_ptr(),
                        cb,
                        hip_sys::hipMemcpyKind::hipMemcpyDeviceToHost,
                        self.stream,
                    )
                },
                "park conv D2H",
            )?;
            off += cb;
            let sb = g.ssm_state.bytes();
            ckh(
                unsafe {
                    hip_sys::hipMemcpyAsync(
                        gdp_payload[off..off + sb].as_mut_ptr() as *mut c_void,
                        g.ssm_state.as_ptr(),
                        sb,
                        hip_sys::hipMemcpyKind::hipMemcpyDeviceToHost,
                        self.stream,
                    )
                },
                "park ssm D2H",
            )?;
            off += sb;
        }

        let per_mqa = k_bytes + v_bytes + idx_bytes;
        let mut mqa_kv = vec![0u8; self.n_mqa * per_mqa];
        let mut moff = 0usize;
        for m in &sess.mqa {
            for (ptr, len) in [
                (m.k_cache.as_ptr(), k_bytes),
                (m.v_cache.as_ptr(), v_bytes),
                (m.k_idx_cache.as_ptr(), idx_bytes),
            ] {
                ckh(
                    unsafe {
                        hip_sys::hipMemcpyAsync(
                            mqa_kv[moff..moff + len].as_mut_ptr() as *mut c_void,
                            ptr,
                            len,
                            hip_sys::hipMemcpyKind::hipMemcpyDeviceToHost,
                            self.stream,
                        )
                    },
                    "park mqa D2H",
                )?;
                moff += len;
            }
        }

        let mtp_rows = pos.saturating_sub(sess.mtp_kv_start);
        let mtp_k_bytes = mtp_rows * kv_row_bytes(self.opts.kv_format, false, hp.head_dim);
        let mtp_v_bytes = mtp_rows * kv_row_bytes(self.opts.kv_format, true, hp.head_dim);
        let mtp_idx_bytes = mtp_rows * hp.idx_dim * 2;
        let mtp_per_mqa = mtp_k_bytes + mtp_v_bytes + mtp_idx_bytes;
        let mtp_kv = if let Some(ref m) = sess.mtp_kv {
            let mut buf = vec![0u8; mtp_per_mqa];
            let mut boff = 0usize;
            if mtp_rows > 0 {
                for (ptr, len) in [
                    (m.k_cache.as_ptr(), mtp_k_bytes),
                    (m.v_cache.as_ptr(), mtp_v_bytes),
                    (m.k_idx_cache.as_ptr(), mtp_idx_bytes),
                ] {
                    ckh(
                        unsafe {
                            hip_sys::hipMemcpyAsync(
                                buf[boff..boff + len].as_mut_ptr() as *mut c_void,
                                ptr,
                                len,
                                hip_sys::hipMemcpyKind::hipMemcpyDeviceToHost,
                                self.stream,
                            )
                        },
                        "park mtp D2H",
                    )?;
                    boff += len;
                }
            }
            Some(buf)
        } else {
            None
        };

        let pending_h = if !sess.mtp_pending_h.is_empty() {
            let pb = sess.mtp_pending_h.bytes();
            let mut buf = vec![0u8; pb];
            ckh(
                unsafe {
                    hip_sys::hipMemcpyAsync(
                        buf.as_mut_ptr() as *mut c_void,
                        sess.mtp_pending_h.as_ptr(),
                        pb,
                        hip_sys::hipMemcpyKind::hipMemcpyDeviceToHost,
                        self.stream,
                    )
                },
                "park pending_h D2H",
            )?;
            Some(buf)
        } else {
            None
        };

        ckh(
            unsafe { hip_sys::hipStreamSynchronize(self.stream) },
            "park sync",
        )?;

        let n_imgs = count_img_spans(&sess.live_tokens);
        let payload = ParkedPayload {
            gdp_payload,
            mqa_kv,
            mtp_kv,
            mtp_kv_start: sess.mtp_kv_start,
            pending_h,
        };
        let payload_bytes = payload.payload_bytes();
        Ok(Some(talus_state::ParkedEntry {
            tokens: sess.live_tokens.clone(),
            img_keys: sess.live_img_keys.iter().take(n_imgs).cloned().collect(),
            payload,
            payload_bytes,
            pinned: sess.pinned,
            last_used: 0,
        }))
    }

    fn restore_parked_into_session(
        &mut self,
        session: usize,
        parked: &talus_state::ParkedEntry<ParkedPayload>,
        next_img_keys: &[String],
    ) -> Result<()> {
        let p = &parked.payload;
        let pos = parked.tokens.len();
        self.ensure_session(session)?;
        self.ensure_kv_capacity(session, pos)?;
        let hp = &self.weights.hp;
        let k_bytes = pos * kv_row_bytes(self.opts.kv_format, false, hp.head_dim);
        let v_bytes = pos * kv_row_bytes(self.opts.kv_format, true, hp.head_dim);
        let idx_bytes = pos * hp.idx_dim * 2;
        // A payload parked under a different --kv format has a different row layout;
        // refuse it instead of copying mismatched bytes into the caches.
        if p.mqa_kv.len() != self.n_mqa * (k_bytes + v_bytes + idx_bytes) {
            return Err(CoreError::InvalidArgument {
                reason: format!(
                    "parked session payload ({} B MQA KV) does not match the --kv {} row layout ({} B); re-prefill instead of restoring across KV formats",
                    p.mqa_kv.len(),
                    kv_format_name(self.opts.kv_format),
                    self.n_mqa * (k_bytes + v_bytes + idx_bytes)
                ),
            });
        }
        let mut off = 0usize;
        for l in 0..self.n_gdp {
            let cb = self.sessions[session].gdp[l].conv_state.bytes();
            let sb = self.sessions[session].gdp[l].ssm_state.bytes();
            ckh(
                unsafe {
                    hip_sys::hipMemcpyAsync(
                        self.sessions[session].gdp[l].conv_state.as_mut_ptr(),
                        p.gdp_payload[off..off + cb].as_ptr() as *const c_void,
                        cb,
                        hip_sys::hipMemcpyKind::hipMemcpyHostToDevice,
                        self.stream,
                    )
                },
                "unpark conv H2D",
            )?;
            off += cb;
            ckh(
                unsafe {
                    hip_sys::hipMemcpyAsync(
                        self.sessions[session].gdp[l].ssm_state.as_mut_ptr(),
                        p.gdp_payload[off..off + sb].as_ptr() as *const c_void,
                        sb,
                        hip_sys::hipMemcpyKind::hipMemcpyHostToDevice,
                        self.stream,
                    )
                },
                "unpark ssm H2D",
            )?;
            off += sb;
        }

        let mut moff = 0usize;
        for l in 0..self.n_mqa {
            for (dst, len) in [
                (self.sessions[session].mqa[l].k_cache.as_mut_ptr(), k_bytes),
                (self.sessions[session].mqa[l].v_cache.as_mut_ptr(), v_bytes),
                (
                    self.sessions[session].mqa[l].k_idx_cache.as_mut_ptr(),
                    idx_bytes,
                ),
            ] {
                ckh(
                    unsafe {
                        hip_sys::hipMemcpyAsync(
                            dst,
                            p.mqa_kv[moff..moff + len].as_ptr() as *const c_void,
                            len,
                            hip_sys::hipMemcpyKind::hipMemcpyHostToDevice,
                            self.stream,
                        )
                    },
                    "unpark mqa H2D",
                )?;
                moff += len;
            }
        }

        let mtp_rows = pos.saturating_sub(p.mtp_kv_start);
        let mtp_k_bytes = mtp_rows * kv_row_bytes(self.opts.kv_format, false, hp.head_dim);
        let mtp_v_bytes = mtp_rows * kv_row_bytes(self.opts.kv_format, true, hp.head_dim);
        let mtp_idx_bytes = mtp_rows * hp.idx_dim * 2;
        if let (Some(ref dst_m), Some(ref buf)) = (&self.sessions[session].mtp_kv, &p.mtp_kv) {
            if mtp_rows > 0 && buf.len() == mtp_k_bytes + mtp_v_bytes + mtp_idx_bytes {
                let mut boff = 0usize;
                for (dst, len) in [
                    (dst_m.k_cache.as_mut_ptr(), mtp_k_bytes),
                    (dst_m.v_cache.as_mut_ptr(), mtp_v_bytes),
                    (dst_m.k_idx_cache.as_mut_ptr(), mtp_idx_bytes),
                ] {
                    ckh(
                        unsafe {
                            hip_sys::hipMemcpyAsync(
                                dst,
                                buf[boff..boff + len].as_ptr() as *const c_void,
                                len,
                                hip_sys::hipMemcpyKind::hipMemcpyHostToDevice,
                                self.stream,
                            )
                        },
                        "unpark mtp H2D",
                    )?;
                    boff += len;
                }
            }
        }
        if let Some(ref ph) = p.pending_h {
            if !self.sessions[session].mtp_pending_h.is_empty() {
                ckh(
                    unsafe {
                        hip_sys::hipMemcpyAsync(
                            self.sessions[session].mtp_pending_h.as_mut_ptr(),
                            ph.as_ptr() as *const c_void,
                            ph.len(),
                            hip_sys::hipMemcpyKind::hipMemcpyHostToDevice,
                            self.stream,
                        )
                    },
                    "unpark pending_h H2D",
                )?;
            }
        }
        ckh(
            unsafe { hip_sys::hipStreamSynchronize(self.stream) },
            "unpark sync",
        )?;

        let sess = &mut self.sessions[session];
        sess.pos = pos;
        sess.mtp_kv_start = p.mtp_kv_start.min(pos);
        sess.live_tokens.clear();
        sess.live_tokens.extend_from_slice(&parked.tokens);
        sess.live_img_keys = if next_img_keys.is_empty() {
            parked.img_keys.clone()
        } else {
            next_img_keys.to_vec()
        };
        sess.snapshots.clear();
        Ok(())
    }

    fn session_fingerprints(&self) -> (u64, u64) {
        let hp = &self.weights.hp;
        let model_tag = format!(
            "nemochonk:{}:{}:{}:{}:{}:{}",
            hp.n_layer, self.n_gdp, self.n_mqa, hp.head_dim, hp.idx_dim, hp.n_embd
        );
        let cfg_tag = format!("mtp={}", u8::from(self.mtp.is_some()));
        (
            talus_state::fnv64(model_tag.as_bytes()),
            talus_state::fnv64(cfg_tag.as_bytes()),
        )
    }

    fn park_session_if_worthwhile(&mut self, session: usize) -> Result<()> {
        if !self.conv_cache.enabled()
            || self.sessions[session].pos < self.conv_cache.config().min_tokens
        {
            return Ok(());
        }
        let Some(parked) = self.capture_parked_session(session)? else {
            return Ok(());
        };
        if !self
            .conv_cache
            .eligible(parked.tokens.len(), parked.total_bytes())
        {
            return Ok(());
        }
        let avail =
            talus_mem::probe::sample_host_memory(&talus_mem::probe::MemoryProbePaths::default(), 0)
                .map(|r| r.available as u64);
        let outcome = self.conv_cache.insert_with_admission(parked, avail, false);
        if matches!(outcome, talus_state::AdmitOutcome::Inserted { .. }) {
            self.mem_dirty = true;
        }
        Ok(())
    }

    /// Atomically saves `session`'s full GDP + MQA/MTP KV state to `path` using the unified
    /// checksummed `STRSESS\x01` container (`talus_state::session_file`).
    pub fn save_session_to_file(&self, session: usize, path: &Path) -> Result<(usize, usize)> {
        let Some(parked) = self.capture_parked_session(session)? else {
            return Err(CoreError::InvalidArgument {
                reason: "session is empty (nothing to SAVE)".into(),
            });
        };
        let p = &parked.payload;
        let mut raw = Vec::with_capacity(parked.total_bytes() + 64);
        let push_u64 = |buf: &mut Vec<u8>, v: u64| buf.extend_from_slice(&v.to_le_bytes());
        push_u64(&mut raw, parked.tokens.len() as u64);
        for &tok in &parked.tokens {
            raw.extend_from_slice(&tok.to_le_bytes());
        }
        push_u64(&mut raw, parked.img_keys.len() as u64);
        for k in &parked.img_keys {
            push_u64(&mut raw, k.len() as u64);
            raw.extend_from_slice(k.as_bytes());
        }
        push_u64(&mut raw, p.gdp_payload.len() as u64);
        raw.extend_from_slice(&p.gdp_payload);
        push_u64(&mut raw, p.mqa_kv.len() as u64);
        raw.extend_from_slice(&p.mqa_kv);
        let mtp_slice = p.mtp_kv.as_deref().unwrap_or(&[]);
        push_u64(&mut raw, mtp_slice.len() as u64);
        raw.extend_from_slice(mtp_slice);
        let ph_slice = p.pending_h.as_deref().unwrap_or(&[]);
        push_u64(&mut raw, ph_slice.len() as u64);
        raw.extend_from_slice(ph_slice);
        let (model_fp, cfg_fp) = self.session_fingerprints();
        let (written, _status) = talus_state::write_session_container(path, model_fp, cfg_fp, &raw)
            .map_err(|(_st, msg)| CoreError::InvalidArgument {
                reason: format!("SAVE {msg}"),
            })?;
        Ok((parked.tokens.len(), written as usize))
    }

    /// Restores a saved unified `STRSESS\x01` session file from `path` into `session`.
    pub fn restore_session_from_file(
        &mut self,
        session: usize,
        path: &Path,
    ) -> Result<(usize, usize)> {
        let (model_fp, cfg_fp) = self.session_fingerprints();
        let (raw, total_bytes) = talus_state::read_session_container(path, model_fp, cfg_fp)
            .map_err(|(_err, msg)| CoreError::InvalidArgument {
                reason: format!("RESTORE {msg}"),
            })?;
        let mut cur = 0usize;
        let take = |cur: &mut usize, n: usize| -> Result<&[u8]> {
            if *cur + n > raw.len() {
                return Err(CoreError::InvalidArgument {
                    reason: "RESTORE truncated session payload".into(),
                });
            }
            let s = &raw[*cur..*cur + n];
            *cur += n;
            Ok(s)
        };
        let take_u64 = |cur: &mut usize| -> Result<u64> {
            let b = take(cur, 8)?;
            Ok(u64::from_le_bytes(b.try_into().unwrap()))
        };
        let n_tokens = take_u64(&mut cur)? as usize;
        if n_tokens == 0 || n_tokens > self.sessions[session].cap_limit {
            return Err(CoreError::InvalidArgument {
                reason: format!("RESTORE invalid token count {n_tokens}"),
            });
        }
        let mut tokens = Vec::with_capacity(n_tokens);
        for _ in 0..n_tokens {
            let b = take(&mut cur, 4)?;
            tokens.push(i32::from_le_bytes(b.try_into().unwrap()));
        }
        let n_imgs = take_u64(&mut cur)? as usize;
        let mut img_keys = Vec::with_capacity(n_imgs);
        for _ in 0..n_imgs {
            let len = take_u64(&mut cur)? as usize;
            let kb = take(&mut cur, len)?;
            img_keys.push(String::from_utf8_lossy(kb).into_owned());
        }
        let gdp_len = take_u64(&mut cur)? as usize;
        let gdp_payload = take(&mut cur, gdp_len)?.to_vec();
        let mqa_len = take_u64(&mut cur)? as usize;
        let mqa_kv = take(&mut cur, mqa_len)?.to_vec();
        let mtp_len = take_u64(&mut cur)? as usize;
        let mtp_kv = if mtp_len > 0 {
            Some(take(&mut cur, mtp_len)?.to_vec())
        } else {
            None
        };
        let ph_len = take_u64(&mut cur)? as usize;
        let pending_h = if ph_len > 0 {
            Some(take(&mut cur, ph_len)?.to_vec())
        } else {
            None
        };
        let hp = &self.weights.hp;
        let mtp_row_bytes = (kv_row_bytes(self.opts.kv_format, false, hp.head_dim)
            + kv_row_bytes(self.opts.kv_format, true, hp.head_dim)
            + hp.idx_dim * 2)
            .max(1);
        let mtp_rows_saved = if mtp_len > 0 && mtp_len % mtp_row_bytes == 0 {
            (mtp_len / mtp_row_bytes).min(n_tokens)
        } else {
            0
        };
        let payload = ParkedPayload {
            gdp_payload,
            mqa_kv,
            mtp_kv,
            mtp_kv_start: n_tokens.saturating_sub(mtp_rows_saved),
            pending_h,
        };
        let payload_bytes = payload.payload_bytes();
        let parked = talus_state::ParkedEntry {
            tokens,
            img_keys,
            payload,
            payload_bytes,
            pinned: false,
            last_used: 0,
        };
        self.restore_parked_into_session(session, &parked, &[])?;
        self.mem_dirty = true;
        Ok((n_tokens, total_bytes as usize))
    }

    #[inline]
    fn linear(
        &self,
        w: DevTensor,
        x: *const f32,
        y: *mut f32,
        n_in: usize,
        n_out: usize,
        t: usize,
    ) -> Result<()> {
        let scratch = if t > 8 {
            self.scratch_f16.as_mut_ptr()
        } else {
            ptr::null_mut()
        };
        let blas = if t > 8 { self.blas } else { ptr::null_mut() };
        ck(
            unsafe {
                (self.tkn.linear)(
                    blas,
                    w.qtype as c_int,
                    w.ptr,
                    x,
                    y,
                    n_in as c_int,
                    n_out as c_int,
                    t as c_int,
                    scratch,
                    self.stream as *mut c_void,
                )
            },
            "tkn_linear",
        )
    }

    #[inline]
    fn linear_q8(
        &self,
        w: DevTensor,
        x_q8: *const c_void,
        x_f32_fallback: Option<*const f32>,
        y: *mut f32,
        n_in: usize,
        n_out: usize,
        t: usize,
    ) -> Result<()> {
        if is_q8_1_weight_qtype(w.qtype) && (n_in % 32) == 0 {
            ck(
                unsafe {
                    (self.tkn.linear_q8)(
                        w.qtype as c_int,
                        w.ptr,
                        n_out as c_int,
                        x_q8,
                        y,
                        n_in as c_int,
                        n_out as c_int,
                        t as c_int,
                        self.stream as *mut c_void,
                    )
                },
                "tkn_linear_q8",
            )
        } else {
            let xf = x_f32_fallback.ok_or_else(|| CoreError::InvalidArgument {
                reason: format!("nemochonk: missing f32 fallback for qtype {}", w.qtype),
            })?;
            self.linear(w, xf, y, n_in, n_out, t)
        }
    }

    #[inline]
    fn linear_bf16_or_q8(
        &self,
        w: DevTensor,
        x_bf16: Option<*const c_void>,
        x_q8: *const c_void,
        x_f32_fallback: Option<*const f32>,
        y: *mut f32,
        n_in: usize,
        n_out: usize,
        t: usize,
    ) -> Result<()> {
        if let Some(xb) = x_bf16 {
            if t >= 64
                && (128..=32768).contains(&n_out)
                && (n_in % 32) == 0
                && matches!(
                    w.qtype,
                    TKN_QTYPE_Q8_0
                        | TKN_QTYPE_Q8_0_PACKED
                        | TKN_QTYPE_Q4_0
                        | TKN_QTYPE_Q5_0
                        | TKN_QTYPE_Q6_0
                )
            {
                let rc = unsafe {
                    (self.tkn.linear_bf16_x)(
                        w.qtype as c_int,
                        w.ptr,
                        n_out as c_int,
                        xb,
                        y,
                        n_in as c_int,
                        n_out as c_int,
                        t as c_int,
                        self.stream as *mut c_void,
                    )
                };
                if rc == 0 {
                    return Ok(());
                }
            }
        }
        self.linear_q8(w, x_q8, x_f32_fallback, y, n_in, n_out, t)
    }

    /// Dispatches a dense trunk projection through Hadamard-rotated W4A4 (`iu4` WMMA) when
    /// `allow_i4` is true and the prefill shape qualifies (`t >= 64, n_out >= 128, n_in % 256 == 0`),
    /// otherwise falling back to `linear_bf16_or_q8` (`iu8` WMMA when `--prefill-i8`, else BF16).
    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn linear_prefill_role(
        &self,
        w: DevTensor,
        x_bf16: Option<*const c_void>,
        x_q8: *const c_void,
        x_f32_fallback: Option<*const f32>,
        y: *mut f32,
        n_in: usize,
        n_out: usize,
        t: usize,
        allow_i4: bool,
    ) -> Result<()> {
        if allow_i4 && t >= 64 && n_out >= 128 && (n_in % 256) == 0 && is_q8_1_weight_qtype(w.qtype)
        {
            let rc = unsafe {
                (self.tkn.linear_q8_i4)(
                    w.qtype as c_int,
                    w.ptr,
                    n_out as c_int,
                    x_q8,
                    y,
                    n_in as c_int,
                    n_out as c_int,
                    t as c_int,
                    self.stream as *mut c_void,
                )
            };
            if rc == 0 {
                return Ok(());
            }
        }
        self.linear_bf16_or_q8(w, x_bf16, x_q8, x_f32_fallback, y, n_in, n_out, t)
    }

    /// Runs the latent MoE + shared expert block (shared between trunk MoE layers and the MTP block).
    /// Reads `shared_in_q8` (pre-quantized `cur_q8`), `routed_in_f32` (for F32 router), and
    /// `routed_in_q8` (for `latent_down`), writing `shared_out + routed_out` to `out_ptr`.
    #[allow(clippy::too_many_arguments)]
    fn run_moe_core(
        &self,
        gate_inp: DevTensor,
        exp_probs_b: DevTensor,
        latent_down: DevTensor,
        latent_up: DevTensor,
        routed_norm: DevTensor,
        up_exps: DevTensor,
        down_exps: DevTensor,
        up_shexp: DevTensor,
        down_shexp: DevTensor,
        n_ff_exp: usize,
        shared_in_f32: Option<*const f32>,
        shared_in_q8: *const c_void,
        routed_in_f32: *const f32,
        routed_in_q8: *const c_void,
        out_ptr: *mut f32,
        t: usize,
        npu_layer_idx: Option<usize>,
        sparse_pair_idx: Option<usize>,
    ) -> Result<()> {
        let hp = &self.weights.hp;
        let s = self.stream as *mut c_void;
        let n_embd = hp.n_embd;
        let d_lat = hp.moe_latent_size;
        let k = hp.n_expert_used;

        // Optional XDNA2 NPU prefill overlap for shared expert (supports 1x<=2048 and 2x2048 for T<=4096).
        let npu_shexp = npu_layer_idx.and_then(|il| {
            let npu = self.npu.as_ref()?;
            if !npu.offload_shexp {
                return None;
            }
            let up_b = npu.layer_up_shexp_b[il]?;
            let dn_b = npu.layer_down_shexp_b[il]?;
            let sh_f32 = shared_in_f32?;
            let plan = npu.pad_m_plan(&self.tkn, t, 3072)?;
            let _ = npu.pad_m_plan(&self.tkn, t, 4096)?;
            Some((npu, plan, up_b, dn_b, sh_f32))
        });

        let mut npu_shexp_active = false;
        if let Some((npu, (t0_n, pad0, _t1_n, _pad1), up_b, _dn_b, sh_f32)) = npu_shexp {
            let t0 = self.pf_prof.is_some().then(std::time::Instant::now);
            let rc = unsafe {
                (self.tkn.npu_submit_f32)(
                    npu.ctx,
                    sh_f32,
                    t0_n as c_int,
                    pad0 as c_int,
                    3072,
                    1024,
                    npu.a_3072,
                    up_b.as_ptr(),
                    npu.c_up_shexp.as_ptr(),
                    4,
                    s,
                )
            };
            if let Some(t0) = t0 {
                self.prof_host_npu(0, t0.elapsed().as_secs_f64() * 1000.0);
                self.prof_mark(PF_B_NPU_SUB);
            }
            if rc == 0 {
                npu_shexp_active = true;
            }
        }

        // Computes logits directly from `sessions[session].mtp_pending_h` (exact-repeat cache hit: 0 layers!).
        // Also see `prepare_prefix` below which returns `Ok(prompt.len())` on an exact full-prompt hit.
        // Fork shared-expert branch onto sh_stream only for decode/verify/batch (t <= 16);
        // during prefill (t >= 32), hipBLASLt saturates the GPU and shares g_pf_f16 scratch on self.stream.
        let overlap_sh = !npu_shexp_active
            && self.use_sh_stream
            && t <= 16
            && is_q8_1_weight_qtype(up_shexp.qtype)
            && is_q8_1_weight_qtype(down_shexp.qtype);
        if overlap_sh {
            let sh_s = self.sh_stream as *mut c_void;
            ckh(
                unsafe { hip_sys::hipEventRecord(self.ev_sh_start, self.stream) },
                "hipEventRecord sh_start",
            )?;
            ckh(
                unsafe { hip_sys::hipStreamWaitEvent(self.sh_stream, self.ev_sh_start, 0) },
                "hipStreamWaitEvent sh_start",
            )?;
            ck(
                unsafe {
                    (self.tkn.linear_q8)(
                        up_shexp.qtype as c_int,
                        up_shexp.ptr,
                        n_ff_exp as c_int,
                        shared_in_q8,
                        self.shexp_mid.as_mut_f32(),
                        n_embd as c_int,
                        n_ff_exp as c_int,
                        t as c_int,
                        sh_s,
                    )
                },
                "tkn_linear_q8 up_shexp sh",
            )?;
            ck(
                unsafe {
                    (self.tkn.relu_clamp_sqr_q8)(
                        self.shexp_mid.as_f32(),
                        self.shexp_q8.as_mut_ptr(),
                        t as c_int,
                        n_ff_exp as c_int,
                        hp.relu_clamp,
                        sh_s,
                    )
                },
                "tkn_relu_clamp_sqr_q8 shexp sh",
            )?;
            ck(
                unsafe {
                    (self.tkn.linear_q8)(
                        down_shexp.qtype as c_int,
                        down_shexp.ptr,
                        n_embd as c_int,
                        self.shexp_q8.as_ptr(),
                        self.shexp_out.as_mut_f32(),
                        n_ff_exp as c_int,
                        n_embd as c_int,
                        t as c_int,
                        sh_s,
                    )
                },
                "tkn_linear_q8 down_shexp sh",
            )?;
            ckh(
                unsafe { hip_sys::hipEventRecord(self.ev_sh_done, self.sh_stream) },
                "hipEventRecord sh_done",
            )?;
        }

        ck(
            unsafe {
                (self.tkn.f32_matvec)(
                    gate_inp.as_f32(),
                    routed_in_f32,
                    self.router_logits.as_mut_f32(),
                    n_embd as c_int,
                    hp.n_expert as c_int,
                    t as c_int,
                    s,
                )
            },
            "tkn_f32_matvec router",
        )?;
        ck(
            unsafe {
                (self.tkn.router)(
                    self.router_logits.as_f32(),
                    exp_probs_b.as_f32(),
                    self.router_ids.as_mut_i32(),
                    self.router_w.as_mut_f32(),
                    t as c_int,
                    hp.n_expert as c_int,
                    k as c_int,
                    hp.expert_weights_scale,
                    i32::from(hp.expert_weights_norm),
                    i32::from(hp.router_bias_on_logits),
                    s,
                )
            },
            "tkn_router",
        )?;
        // Prefill fast path (t >= 64): dequantize routed_in_q8 once into cur_bf16 so latent_down
        // (and up_shexp when shared_in_q8 == routed_in_q8) skip redundant Q8_1 -> BF16 conversion.
        // Skipped when prefill_i8 is enabled or MLPs run on prefill_i4.
        let use_mlp_i4 = self.opts.prefill_i4_scope.use_mlp();
        let routed_bf16 = if t >= 64 && !overlap_sh && !self.opts.prefill_i8 && !use_mlp_i4 {
            ck(
                unsafe {
                    (self.tkn.dequant_q8_1_to_bf16)(
                        routed_in_q8,
                        self.cur_bf16.as_mut_ptr(),
                        t as c_int,
                        n_embd as c_int,
                        s,
                    )
                },
                "tkn_dequant_q8_1_to_bf16 moe",
            )?;
            Some(self.cur_bf16.as_ptr())
        } else {
            None
        };
        let shared_bf16 = if shared_in_q8 == routed_in_q8 {
            routed_bf16
        } else {
            None
        };
        self.linear_prefill_role(
            latent_down,
            routed_bf16,
            routed_in_q8,
            Some(routed_in_f32),
            self.latent.as_mut_f32(),
            n_embd,
            d_lat,
            t,
            use_mlp_i4,
        )?;
        ck(
            unsafe {
                (self.tkn.quantize_q8_1)(
                    self.latent.as_f32(),
                    self.act_q8.as_mut_ptr(),
                    t as c_int,
                    d_lat as c_int,
                    s,
                )
            },
            "tkn_quantize_q8_1 latent",
        )?;
        self.prof_mark(PF_B_MOE_ROUTE);
        let up_exp_bytes = n_ff_exp * (d_lat / 32) * 17;
        let down_exp_bytes = d_lat * (n_ff_exp / 32) * 17;
        // For T >= 1536 (BF16 WMMA prefill, !mxfp4_i8), use contiguous grouped BF16 exp_up (x_per_id=3):
        // up skips Q8_1 quantization completely and down loads 128-bit uint4 BF16 with zero Q8_1 dequant!
        // For 2 <= T < 1536 or mxfp4_i8, use contiguous grouped Q8_1 (x_per_id=2).
        let use_bf16_mid =
            t >= 1536 && !self.opts.mxfp4_i8 && (n_ff_exp % 256) == 0 && (d_lat % 128) == 0;
        let up_x_mode: c_int = if use_bf16_mid {
            3
        } else if t >= 2 {
            2
        } else {
            0
        };
        let dn_x_mode: c_int = if use_bf16_mid {
            3
        } else if t >= 2 {
            2
        } else {
            1
        };
        struct SparsePinGuard<'a> {
            cache: &'a std::sync::Mutex<Option<talus_mem::SparseVmmExpertCache>>,
            pair: Option<usize>,
        }
        impl Drop for SparsePinGuard<'_> {
            fn drop(&mut self) {
                if let Some(pair_idx) = self.pair {
                    if let Ok(mut ec_g) = self.cache.lock() {
                        if let Some(ec) = ec_g.as_mut() {
                            ec.unpin_layer(2 * pair_idx);
                            ec.unpin_layer(2 * pair_idx + 1);
                        }
                    }
                }
            }
        }
        let mut _sparse_pin = SparsePinGuard {
            cache: &self.expert_cache,
            pair: None,
        };
        if let Some(pair_idx) = sparse_pair_idx {
            if self.guard_active {
                if let Some(guard_fn) = self.tkn.expert_residency_guard {
                    let gp_opt = self.expert_cache.lock().ok().and_then(|g| {
                        g.as_ref()
                            .and_then(|ec| ec.guard_pair_ptrs(2 * pair_idx, 2 * pair_idx + 1))
                    });
                    if let Some(gp) = gp_opt {
                        ck(
                            unsafe {
                                guard_fn(
                                    self.router_ids.as_mut_ptr() as *mut i32,
                                    (t * k) as c_int,
                                    gp.resident_a,
                                    gp.resident_b,
                                    gp.n_experts as c_int,
                                    gp.fallback_ptr,
                                    gp.layer_id as c_int,
                                    gp.miss_count,
                                    gp.miss_pairs,
                                    gp.max_misses as c_int,
                                    s,
                                )
                            },
                            "tkn_expert_residency_guard",
                        )?;
                    }
                }
            } else {
                let mut ec_g = self.expert_cache.lock().unwrap();
                let mut es_g = self.expert_source.lock().unwrap();
                if let (Some(ec), Some(es)) = (ec_g.as_mut(), es_g.as_mut()) {
                    if !ec.layer_all_resident(2 * pair_idx)
                        || !ec.layer_all_resident(2 * pair_idx + 1)
                    {
                        let n_ids = t * k;
                        let mut h_ids = vec![0i32; n_ids];
                        ckh(
                            unsafe {
                                hip_sys::hipMemcpyAsync(
                                    h_ids.as_mut_ptr() as *mut c_void,
                                    self.router_ids.as_ptr(),
                                    n_ids * 4,
                                    hip_sys::hipMemcpyDeviceToHost,
                                    self.stream,
                                )
                            },
                            "nemochonk sparse router_ids D2H",
                        )?;
                        ckh(
                            unsafe { hip_sys::hipStreamSynchronize(self.stream) },
                            "nemochonk sparse router_ids sync",
                        )?;
                        h_ids.sort_unstable();
                        h_ids.dedup();
                        ec.pin_layer(2 * pair_idx);
                        ec.pin_layer(2 * pair_idx + 1);
                        _sparse_pin.pair = Some(pair_idx);
                        let r_up = ec.ensure_experts(2 * pair_idx, &h_ids, es);
                        let r_dn =
                            r_up.and_then(|_| ec.ensure_experts(2 * pair_idx + 1, &h_ids, es));
                        if let Err(err) = r_dn {
                            return Err(CoreError::InvalidArgument { reason: err });
                        }
                    }
                }
            }
        }
        ck(
            unsafe {
                (self.tkn.mxfp4_up_relu2_q8)(
                    up_exps.ptr,
                    up_exp_bytes,
                    self.router_ids.as_i32(),
                    t as c_int,
                    k as c_int,
                    self.act_q8.as_ptr(),
                    up_x_mode,
                    self.exp_up_q8.as_mut_ptr(),
                    d_lat as c_int,
                    n_ff_exp as c_int,
                    hp.relu_clamp,
                    s,
                )
            },
            "tkn_mxfp4_up_relu2_q8",
        )?;
        self.prof_mark(PF_B_MOE_MX_UP);
        // After mxfp4_up (~9.5ms), NPU up_shexp[0..t0_n] is 100% done (0ms wait!):
        // chain down_shexp[0..t0_n] on NPU behind mxfp4_down (~14ms).
        // When t > 2048 (t1_n > 0), run tail [t0_n..t] on GPU concurrently with NPU down_shexp[0..t0_n]!
        if npu_shexp_active {
            if let Some((npu, (t0_n, pad0, _t1_n, _pad1), _up_b, dn_b, _sh_f32)) = npu_shexp {
                let t0 = self.pf_prof.is_some().then(std::time::Instant::now);
                let rc_w = unsafe { (self.tkn.npu_wait)(npu.ctx, s) };
                if let Some(t0) = t0 {
                    self.prof_host_npu(1, t0.elapsed().as_secs_f64() * 1000.0);
                }
                let t1 = self.pf_prof.is_some().then(std::time::Instant::now);
                let rc_c = if rc_w == 0 {
                    unsafe {
                        (self.tkn.npu_chain_relu2_submit)(
                            npu.ctx,
                            npu.c_up_shexp.as_ptr(),
                            4,
                            hp.relu_clamp,
                            t0_n as c_int,
                            pad0 as c_int,
                            4096,
                            1024,
                            npu.a_4096,
                            dn_b.as_ptr(),
                            npu.c_down_shexp.as_ptr(),
                            3,
                            s,
                        )
                    }
                } else {
                    -1
                };
                if let Some(t1) = t1 {
                    self.prof_host_npu(2, t1.elapsed().as_secs_f64() * 1000.0);
                    self.prof_mark(PF_B_NPU_WAIT);
                }
                if rc_c != 0 {
                    npu_shexp_active = false;
                }
            }
        }
        ck(
            unsafe {
                (self.tkn.mxfp4_ids_matvec_q8)(
                    down_exps.ptr,
                    down_exp_bytes,
                    self.router_ids.as_i32(),
                    t as c_int,
                    k as c_int,
                    self.exp_up_q8.as_ptr(),
                    dn_x_mode,
                    self.exp_down.as_mut_f32(),
                    n_ff_exp as c_int,
                    d_lat as c_int,
                    s,
                )
            },
            "tkn_mxfp4_ids_matvec_q8 down",
        )?;
        drop(_sparse_pin);
        self.prof_mark(PF_B_MOE_MX_DN);
        // For T > 2048 hybrid split: run shared expert tail [t0_n..t] on GPU while NPU finishes [0..t0_n]!
        if npu_shexp_active {
            if let Some((_npu, (t0_n, _pad0, t1_n, _pad1), _up_b, _dn_b, _sh_f32)) = npu_shexp {
                if t1_n > 0 {
                    let q8_row_bytes = (n_embd / 32) * 36;
                    let tail_q8 = unsafe {
                        (shared_in_q8 as *const u8).add(t0_n * q8_row_bytes) as *const c_void
                    };
                    let tail_bf16 = shared_bf16.map(|p| unsafe { p.add(t0_n * n_embd) });
                    self.linear_prefill_role(
                        up_shexp,
                        tail_bf16,
                        tail_q8,
                        None,
                        self.shexp_mid.as_mut_f32(),
                        n_embd,
                        n_ff_exp,
                        t1_n,
                        use_mlp_i4,
                    )?;
                    ck(
                        unsafe {
                            (self.tkn.relu_clamp_sqr_q8)(
                                self.shexp_mid.as_f32(),
                                self.shexp_q8.as_mut_ptr(),
                                t1_n as c_int,
                                n_ff_exp as c_int,
                                hp.relu_clamp,
                                s,
                            )
                        },
                        "tkn_relu_clamp_sqr_q8 shexp tail",
                    )?;
                    self.linear_prefill_role(
                        down_shexp,
                        None,
                        self.shexp_q8.as_ptr(),
                        None,
                        unsafe { self.shexp_out.as_mut_f32().add(t0_n * n_embd) },
                        n_ff_exp,
                        n_embd,
                        t1_n,
                        use_mlp_i4,
                    )?;
                    self.prof_mark(PF_B_MOE_SHEXP);
                }
            }
        }
        ck(
            unsafe {
                (self.tkn.moe_combine_norm_q8)(
                    self.exp_down.as_f32(),
                    self.router_w.as_f32(),
                    routed_norm.as_f32(),
                    ptr::null_mut(),
                    self.act_q8.as_mut_ptr(),
                    t as c_int,
                    k as c_int,
                    d_lat as c_int,
                    hp.rms_eps,
                    s,
                )
            },
            "tkn_moe_combine_norm_q8",
        )?;
        self.linear_prefill_role(
            latent_up,
            None,
            self.act_q8.as_ptr(),
            None,
            out_ptr,
            d_lat,
            n_embd,
            t,
            use_mlp_i4,
        )?;
        self.prof_mark(PF_B_MOE_COMB);
        if let Some(il) = npu_layer_idx {
            self.check_finite(out_ptr, t * n_embd, 1000 + (il as i32) * 10 + 7)?;
        }
        if npu_shexp_active {
            if let Some((npu, (t0_n, pad0, _t1_n, _pad1), _up_b, _dn_b, _sh_f32)) = npu_shexp {
                let t0 = self.pf_prof.is_some().then(std::time::Instant::now);
                let rc_w = unsafe { (self.tkn.npu_wait)(npu.ctx, s) };
                if let Some(t0) = t0 {
                    self.prof_host_npu(1, t0.elapsed().as_secs_f64() * 1000.0);
                }
                let t1 = self.pf_prof.is_some().then(std::time::Instant::now);
                let rc_d = if rc_w == 0 {
                    unsafe {
                        (self.tkn.npu_decode_slices_f32)(
                            npu.ctx,
                            npu.c_down_shexp.as_ptr(),
                            3,
                            pad0 as c_int,
                            t0_n as c_int,
                            1024,
                            n_embd as c_int,
                            self.shexp_out.as_mut_f32(),
                            0, // decode to shexp_out[0..t0_n] first so bad NPU output falls back cleanly
                            s,
                        )
                    }
                } else {
                    -1
                };
                if let Some(t1) = t1 {
                    self.prof_host_npu(2, t1.elapsed().as_secs_f64() * 1000.0);
                    self.prof_mark(PF_B_NPU_WAIT);
                }
                if rc_d == 0 {
                    if let Some(il) = npu_layer_idx {
                        self.check_finite(
                            self.shexp_out.as_f32(),
                            t * n_embd,
                            1000 + (il as i32) * 10 + 4,
                        )?;
                    }
                    let res = ck(
                        unsafe {
                            (self.tkn.add)(
                                out_ptr,
                                self.shexp_out.as_f32(),
                                (t * n_embd) as c_int,
                                s,
                            )
                        },
                        "tkn_add moe+npu_shexp",
                    );
                    self.prof_mark(PF_B_MOE_COMB);
                    return res;
                }
            }
        }
        if overlap_sh {
            ckh(
                unsafe { hip_sys::hipStreamWaitEvent(self.stream, self.ev_sh_done, 0) },
                "hipStreamWaitEvent sh_done",
            )?;
        } else {
            self.linear_prefill_role(
                up_shexp,
                shared_bf16,
                shared_in_q8,
                shared_in_f32,
                self.shexp_mid.as_mut_f32(),
                n_embd,
                n_ff_exp,
                t,
                use_mlp_i4,
            )?;
            ck(
                unsafe {
                    (self.tkn.relu_clamp_sqr_q8)(
                        self.shexp_mid.as_f32(),
                        self.shexp_q8.as_mut_ptr(),
                        t as c_int,
                        n_ff_exp as c_int,
                        hp.relu_clamp,
                        s,
                    )
                },
                "tkn_relu_clamp_sqr_q8 shexp",
            )?;
            self.linear_prefill_role(
                down_shexp,
                None,
                self.shexp_q8.as_ptr(),
                None,
                self.shexp_out.as_mut_f32(),
                n_ff_exp,
                n_embd,
                t,
                use_mlp_i4,
            )?;
            self.prof_mark(PF_B_MOE_SHEXP);
        }
        let res = ck(
            unsafe { (self.tkn.add)(out_ptr, self.shexp_out.as_f32(), (t * n_embd) as c_int, s) },
            "tkn_add moe+shexp",
        );
        self.prof_mark(PF_B_MOE_COMB);
        res
    }

    fn layer_needs_cur_f32(&self, il: usize, t: usize) -> bool {
        let l = &self.weights.layers[il];
        if matches!(l.mixer, MixerWeights::Mqa { .. }) {
            return true;
        }
        if let Some(ref n) = self.npu {
            if n.offload_wg
                && n.layer_wg_b[il].is_some()
                && n.pad_m_plan(&self.tkn, t, 3072).is_some()
            {
                return true;
            }
            if n.offload_wv
                && n.layer_wv_b[il].is_some()
                && n.pad_m_plan(&self.tkn, t, 3072).is_some()
            {
                return true;
            }
        }
        false
    }

    fn hc_commit_and_read_layer(
        &self,
        write: Option<(DevTensor, DevTensor)>,
        next_il: Option<usize>,
        t: usize,
    ) -> Result<()> {
        let hp = &self.weights.hp;
        let s = self.stream as *mut c_void;
        let n_embd = hp.n_embd;
        let hc = hp.hc_mult;
        match (write, next_il) {
            (Some((mix, w_write)), None) => {
                let res = ck(
                    unsafe {
                        (self.tkn.hc_write)(
                            self.streams.as_mut_f32(),
                            mix.as_f32(),
                            w_write.as_f32(),
                            self.upd.as_f32(),
                            t as c_int,
                            hc as c_int,
                            n_embd as c_int,
                            s,
                        )
                    },
                    "tkn_hc_write",
                );
                self.prof_mark(PF_B_HC_NORM);
                res
            }
            (write_opt, Some(nil)) => {
                let nl = &self.weights.layers[nil];
                let need_f32 = self.layer_needs_cur_f32(nil, t);
                let (mix_p, ww_p, upd_p) = match write_opt {
                    Some((mix, w_write)) => (mix.as_f32(), w_write.as_f32(), self.upd.as_f32()),
                    None => (ptr::null(), ptr::null(), ptr::null()),
                };
                let (wr2_p, nw2_p, f2_p, q2_p) = match nl.ffn {
                    FfnWeights::Moe(ref moe) => (
                        moe.hc_moe_read.as_f32(),
                        moe.pre_exp_norm.as_f32(),
                        self.shortcut.as_mut_f32(),
                        self.shortcut_q8.as_mut_ptr(),
                    ),
                    _ => (ptr::null(), ptr::null(), ptr::null_mut(), ptr::null_mut()),
                };
                let res = ck(
                    unsafe {
                        (self.tkn.hc_write_read2_norm_q8)(
                            self.streams.as_mut_f32(),
                            mix_p,
                            ww_p,
                            upd_p,
                            nl.hc_attn_read.as_f32(),
                            nl.attn_norm.as_f32(),
                            if need_f32 {
                                self.cur.as_mut_f32()
                            } else {
                                ptr::null_mut()
                            },
                            self.cur_q8.as_mut_ptr(),
                            wr2_p,
                            nw2_p,
                            f2_p,
                            q2_p,
                            t as c_int,
                            hc as c_int,
                            n_embd as c_int,
                            hp.rms_eps,
                            s,
                        )
                    },
                    "tkn_hc_write_read2_norm_q8",
                );
                self.prof_mark(PF_B_HC_NORM);
                res
            }
            (None, None) => Ok(()),
        }
    }

    /// Commits attention `self.upd` into `self.streams` (fusing `hc_write + hc_read_norm_q8` whenever
    /// the layer has an FFN) and executes the layer's Dense or MoE FFN block.
    fn finish_attn_and_run_ffn(&self, il: usize, t: usize) -> Result<()> {
        self.finish_attn_and_run_ffn_next(il, t, None)
    }

    fn finish_attn_and_run_ffn_next(
        &self,
        il: usize,
        t: usize,
        next_il: Option<usize>,
    ) -> Result<()> {
        let hp = &self.weights.hp;
        let l = &self.weights.layers[il];
        let s = self.stream as *mut c_void;
        let n_embd = hp.n_embd;
        let hc = hp.hc_mult;

        match l.ffn {
            FfnWeights::None => {
                self.hc_commit_and_read_layer(Some((l.hc_attn_mix, l.hc_attn_write)), next_il, t)
            }
            FfnWeights::Dense {
                ffn_norm,
                hc_ffn_read,
                hc_ffn_write,
                hc_ffn_mix,
                up,
                down,
            } => {
                let n_ff = match hp.ffns[il] {
                    FfnKind::Dense { n_ff } => n_ff,
                    _ => unreachable!(),
                };
                ck(
                    unsafe {
                        (self.tkn.hc_write_read_norm_q8)(
                            self.streams.as_mut_f32(),
                            l.hc_attn_mix.as_f32(),
                            l.hc_attn_write.as_f32(),
                            self.upd.as_f32(),
                            hc_ffn_read.as_f32(),
                            ffn_norm.as_f32(),
                            ptr::null_mut(),
                            self.cur_q8.as_mut_ptr(),
                            t as c_int,
                            hc as c_int,
                            n_embd as c_int,
                            hp.rms_eps,
                            s,
                        )
                    },
                    "tkn_hc_write_read_norm_q8 dense",
                )?;
                self.prof_mark(PF_B_HC_NORM);
                let use_mlp_i4 = self.opts.prefill_i4_scope.use_mlp();
                self.linear_prefill_role(
                    up,
                    None,
                    self.cur_q8.as_ptr(),
                    None,
                    self.dense_mid.as_mut_f32(),
                    n_embd,
                    n_ff,
                    t,
                    use_mlp_i4,
                )?;
                ck(
                    unsafe {
                        (self.tkn.relu_clamp_sqr_q8)(
                            self.dense_mid.as_f32(),
                            self.act_q8.as_mut_ptr(),
                            t as c_int,
                            n_ff as c_int,
                            hp.relu_clamp,
                            s,
                        )
                    },
                    "tkn_relu_clamp_sqr_q8 dense",
                )?;
                self.linear_prefill_role(
                    down,
                    None,
                    self.act_q8.as_ptr(),
                    None,
                    self.upd.as_mut_f32(),
                    n_ff,
                    n_embd,
                    t,
                    use_mlp_i4,
                )?;
                self.prof_mark(PF_B_DENSE_FFN);
                self.hc_commit_and_read_layer(Some((hc_ffn_mix, hc_ffn_write)), next_il, t)
            }
            FfnWeights::Moe(ref moe) => {
                let n_ff_exp = match hp.ffns[il] {
                    FfnKind::Moe { n_ff_exp } => n_ff_exp,
                    _ => unreachable!(),
                };
                let want_shexp_f32 = self.npu.as_ref().is_some_and(|n| {
                    n.offload_shexp && t >= 128 && n.layer_up_shexp_b[il].is_some()
                });
                ck(
                    unsafe {
                        (self.tkn.hc_write_read_norm_q8)(
                            self.streams.as_mut_f32(),
                            l.hc_attn_mix.as_f32(),
                            l.hc_attn_write.as_f32(),
                            self.upd.as_f32(),
                            moe.hc_ffn_read.as_f32(),
                            moe.ffn_norm.as_f32(),
                            if want_shexp_f32 {
                                self.cur.as_mut_f32()
                            } else {
                                ptr::null_mut()
                            },
                            self.cur_q8.as_mut_ptr(),
                            t as c_int,
                            hc as c_int,
                            n_embd as c_int,
                            hp.rms_eps,
                            s,
                        )
                    },
                    "tkn_hc_write_read_norm_q8 moe",
                )?;
                self.prof_mark(PF_B_HC_NORM);
                self.run_moe_core(
                    moe.gate_inp,
                    moe.exp_probs_b,
                    moe.latent_down,
                    moe.latent_up,
                    moe.routed_norm,
                    moe.up_exps,
                    moe.down_exps,
                    moe.up_shexp,
                    moe.down_shexp,
                    n_ff_exp,
                    if want_shexp_f32 {
                        Some(self.cur.as_f32())
                    } else {
                        None
                    },
                    self.cur_q8.as_ptr(),
                    self.shortcut.as_f32(),
                    self.shortcut_q8.as_ptr(),
                    self.upd.as_mut_f32(),
                    t,
                    if want_shexp_f32 { Some(il) } else { None },
                    self.moe_sparse_pair.get(il).copied().flatten(),
                )?;
                self.hc_commit_and_read_layer(Some((moe.hc_ffn_mix, moe.hc_ffn_write)), next_il, t)
            }
        }
    }

    fn mtp_draft_vocab_len(&self) -> usize {
        let hp = &self.weights.hp;
        if !self.draft_to_target.is_empty() {
            self.draft_to_target.len()
        } else if self.opts.mtp_draft_vocab > 0
            && self.opts.mtp_draft_vocab < hp.n_vocab
            && is_q8_1_weight_qtype(self.weights.output.qtype)
        {
            self.opts.mtp_draft_vocab
        } else {
            hp.n_vocab
        }
    }

    fn upload_slot_views(&self, slots: &[usize], positions: &[usize], dst: &DevBuf) -> Result<()> {
        let b = slots.len();
        debug_assert!(b <= MAX_BATCH_SLOTS && b == positions.len());
        let mut views = [TknSlotView::default(); MAX_BATCH_SLOTS];
        for (bi, (&session, &pos)) in slots.iter().zip(positions.iter()).enumerate() {
            let sess = &self.sessions[session];
            let view = &mut views[bi];
            view.pos = pos as i32;
            view.ld_scores = sess.cap_rows.min(self.slot_cap) as i32;
            for (l, gs) in sess.gdp.iter().enumerate().take(TKN_MAX_GDP_LAYERS) {
                view.gdp_conv[l] = gs.conv_state.as_mut_f32();
                view.gdp_ssm[l] = gs.ssm_state.as_mut_f32();
            }
            for (l, ms) in sess.mqa.iter().enumerate().take(TKN_MAX_MQA_LAYERS) {
                view.mqa_k[l] = ms.k_cache.as_mut_ptr();
                view.mqa_v[l] = ms.v_cache.as_mut_ptr();
                view.mqa_k_idx[l] = ms.k_idx_cache.as_mut_ptr();
            }
            if let Some(ref mtp_m) = sess.mtp_kv {
                if self.n_mqa < TKN_MAX_MQA_LAYERS {
                    view.mqa_k[self.n_mqa] = mtp_m.k_cache.as_mut_ptr();
                    view.mqa_v[self.n_mqa] = mtp_m.v_cache.as_mut_ptr();
                    view.mqa_k_idx[self.n_mqa] = mtp_m.k_idx_cache.as_mut_ptr();
                }
            }
        }
        ckh(
            unsafe {
                hip_sys::hipMemcpyAsync(
                    dst.as_mut_ptr(),
                    views.as_ptr() as *const c_void,
                    b * std::mem::size_of::<TknSlotView>(),
                    hip_sys::hipMemcpyKind::hipMemcpyHostToDevice,
                    self.stream,
                )
            },
            "hipMemcpyAsync slot_views",
        )
    }

    fn run_mtp_segments(
        &self,
        segments: &[(usize, usize, usize)], // (session_idx, pos0, count)
        tokens_opt: Option<&[i32]>,
        mtp_vcur: Option<&mut usize>,
        h_in_ptr: *const f32,
        compute_logits: bool,
    ) -> Result<()> {
        self.run_mtp_segments_ex(
            segments,
            tokens_opt,
            mtp_vcur,
            h_in_ptr,
            self.mtp_h_out.as_mut_f32(),
            compute_logits,
            None,
            0,
        )
    }

    /// Runs the 1-layer MTP block on a packed set of `(session_idx, mtp_pos0, len)` segments
    /// (total `T = sum(len)` rows), reading `tokens[0..T]` (already in `self.tok_d`) and `h_in_ptr` (`[T][n_embd]`),
    /// writing normalized output hidden states to `h_out_ptr`.
    /// When `pos_d_base` is `Some(p)`, uses graph-capturable `*_posd`/`*_view` KV/attention kernels.
    #[allow(clippy::too_many_arguments)]
    fn run_mtp_segments_ex(
        &self,
        segments: &[(usize, usize, usize)], // (session_idx, mtp_pos0, count)
        tokens_opt: Option<&[i32]>,
        mtp_vcur: Option<&mut usize>,
        h_in_ptr: *const f32,
        h_out_ptr: *mut f32,
        compute_logits: bool,
        pos_d_base: Option<*const i32>,
        sparse_mask: u8,
    ) -> Result<()> {
        let Some(ref mtp) = self.mtp else {
            return Ok(());
        };
        let t: usize = segments.iter().map(|s| s.2).sum();
        if t == 0 {
            return Ok(());
        }
        let hp = &self.weights.hp;
        let s = self.stream as *mut c_void;
        let n_embd = hp.n_embd;
        let q_dim = hp.n_head * hp.head_dim;

        // 1. Embed tokens -> self.cur, optional vision splice, concat_norm2(e, enorm, h, hnorm) -> mtp_eh_buf
        ck(
            unsafe {
                (self.tkn.embed)(
                    self.weights.tok_embd.qtype as c_int,
                    self.weights.tok_embd.ptr,
                    self.tok_d.as_i32(),
                    self.cur.as_mut_f32(),
                    t as c_int,
                    n_embd as c_int,
                    s,
                )
            },
            "tkn_embed mtp",
        )?;
        if let (Some(toks), Some(cur)) = (tokens_opt, mtp_vcur) {
            self.splice_vision_into_cur(toks, cur)?;
        }
        ck(
            unsafe {
                (self.tkn.concat_norm2_q8)(
                    self.cur.as_f32(),
                    mtp.enorm.as_f32(),
                    h_in_ptr,
                    mtp.hnorm.as_f32(),
                    self.act_q8.as_mut_ptr(),
                    t as c_int,
                    n_embd as c_int,
                    hp.rms_eps,
                    s,
                )
            },
            "tkn_concat_norm2_q8 mtp",
        )?;
        self.linear_q8(
            mtp.eh_proj,
            self.act_q8.as_ptr(),
            None,
            self.mtp_x_buf.as_mut_f32(),
            2 * n_embd,
            n_embd,
            t,
        )?;

        // 2. Attention pre-norm + batched Q/K/V/idx_K projections (pre-quantized once into cur_q8!)
        let need_any_sparse = if pos_d_base.is_some() {
            sparse_mask != 0
        } else {
            segments
                .iter()
                .any(|&(_, pos0, cnt)| pos0 + cnt > hp.idx_topk)
        };
        ck(
            unsafe {
                (self.tkn.rms_norm_q8)(
                    self.mtp_x_buf.as_f32(),
                    mtp.attn_norm.as_f32(),
                    if need_any_sparse {
                        self.cur.as_mut_f32()
                    } else {
                        ptr::null_mut()
                    },
                    self.cur_q8.as_mut_ptr(),
                    t as c_int,
                    n_embd as c_int,
                    hp.rms_eps,
                    s,
                )
            },
            "tkn_rms_norm_q8 mtp attn",
        )?;
        self.linear_q8(
            mtp.wq,
            self.cur_q8.as_ptr(),
            None,
            self.mqa_q.as_mut_f32(),
            n_embd,
            q_dim,
            t,
        )?;
        self.linear_q8(
            mtp.wk,
            self.cur_q8.as_ptr(),
            None,
            self.mqa_k.as_mut_f32(),
            n_embd,
            hp.head_dim,
            t,
        )?;
        self.linear_q8(
            mtp.wv,
            self.cur_q8.as_ptr(),
            None,
            self.mqa_v.as_mut_f32(),
            n_embd,
            hp.head_dim,
            t,
        )?;
        self.linear_q8(
            mtp.idx_k,
            self.cur_q8.as_ptr(),
            None,
            self.idx_k_buf.as_mut_f32(),
            n_embd,
            hp.idx_dim,
            t,
        )?;

        if need_any_sparse {
            ck(
                unsafe {
                    (self.tkn.layer_norm)(
                        self.cur.as_f32(),
                        mtp.idx_q_norm.as_f32(),
                        mtp.idx_q_norm_b.as_f32(),
                        self.upd.as_mut_f32(),
                        t as c_int,
                        n_embd as c_int,
                        hp.norm_eps,
                        s,
                    )
                },
                "tkn_layer_norm mtp idx_q",
            )?;
            ck(
                unsafe {
                    (self.tkn.quantize_q8_1)(
                        self.upd.as_f32(),
                        self.act_q8.as_mut_ptr(),
                        t as c_int,
                        n_embd as c_int,
                        s,
                    )
                },
                "tkn_quantize_q8_1 mtp idx_q",
            )?;
            self.linear_q8(
                mtp.idx_q_b,
                self.act_q8.as_ptr(),
                Some(self.upd.as_f32()),
                self.idx_q_buf.as_mut_f32(),
                n_embd,
                hp.idx_heads * hp.idx_dim,
                t,
            )?;
            self.linear_q8(
                mtp.idx_proj,
                self.cur_q8.as_ptr(),
                Some(self.cur.as_f32()),
                self.idx_w_buf.as_mut_f32(),
                n_embd,
                hp.idx_heads,
                t,
            )?;
        }

        // Per-segment MQA + DSA on each session's MTP KV cache
        let attn_scale = 1.0f32 / (hp.head_dim as f32).sqrt();
        let w_scale = 1.0f32 / ((hp.idx_heads * hp.idx_dim) as f32).sqrt();
        let mut row_off = 0usize;
        for (seg_idx, &(si, pos0, cnt)) in segments.iter().enumerate() {
            let ms = self.sessions[si]
                .mtp_kv
                .as_ref()
                .expect("mtp_kv allocated when mtp loaded");
            if let Some(pd_base) = pos_d_base {
                if self.n_mqa < TKN_MAX_MQA_LAYERS {
                    let view_ptr = unsafe {
                        (self.mtp_slot_view_d.as_ptr() as *const TknSlotView).add(seg_idx)
                    };
                    let mtp_l = self.n_mqa as c_int;
                    ck(
                        unsafe {
                            (self.tkn.kv_store_fmt_view)(
                                self.mqa_k.as_f32().add(row_off * hp.head_dim),
                                self.mqa_v.as_f32().add(row_off * hp.head_dim),
                                view_ptr,
                                mtp_l,
                                cnt as c_int,
                                1,
                                hp.head_dim as c_int,
                                self.kvf(),
                                s,
                            )
                        },
                        "tkn_kv_store_f16_view mtp",
                    )?;
                    ck(
                        unsafe {
                            (self.tkn.idx_store_f16_view)(
                                self.idx_k_buf.as_f32().add(row_off * hp.idx_dim),
                                mtp.idx_k_norm.as_f32(),
                                mtp.idx_k_norm_b.as_f32(),
                                hp.norm_eps,
                                view_ptr,
                                mtp_l,
                                cnt as c_int,
                                hp.idx_dim as c_int,
                                s,
                            )
                        },
                        "tkn_idx_store_f16_view mtp",
                    )?;
                    if (sparse_mask & (1u8 << seg_idx)) != 0 {
                        ck(
                            unsafe {
                                (self.tkn.idx_scores_view)(
                                    self.idx_q_buf
                                        .as_f32()
                                        .add(row_off * hp.idx_heads * hp.idx_dim),
                                    view_ptr,
                                    mtp_l,
                                    self.idx_w_buf.as_f32().add(row_off * hp.idx_heads),
                                    self.idx_scores.as_mut_f32(),
                                    cnt as c_int,
                                    hp.idx_heads as c_int,
                                    hp.idx_dim as c_int,
                                    w_scale,
                                    s,
                                )
                            },
                            "tkn_idx_scores_view mtp",
                        )?;
                        ck(
                            unsafe {
                                (self.tkn.idx_topk_view)(
                                    self.idx_scores.as_f32(),
                                    self.idx_topk.as_mut_i32(),
                                    view_ptr,
                                    cnt as c_int,
                                    hp.idx_topk as c_int,
                                    s,
                                )
                            },
                            "tkn_idx_topk_view mtp",
                        )?;
                        ck(
                            unsafe {
                                (self.tkn.mqa_attn_sparse_fmt_view)(
                                    self.mqa_q.as_f32().add(row_off * q_dim),
                                    view_ptr,
                                    mtp_l,
                                    self.idx_topk.as_i32(),
                                    hp.idx_topk as c_int,
                                    self.mqa_out.as_mut_f32().add(row_off * q_dim),
                                    cnt as c_int,
                                    hp.n_head as c_int,
                                    1,
                                    hp.head_dim as c_int,
                                    attn_scale,
                                    self.kvf(),
                                    s,
                                )
                            },
                            "tkn_mqa_attn_sparse_view mtp",
                        )?;
                    } else {
                        ck(
                            unsafe {
                                (self.tkn.mqa_attn_fmt_view)(
                                    self.mqa_q.as_f32().add(row_off * q_dim),
                                    view_ptr,
                                    mtp_l,
                                    self.mqa_out.as_mut_f32().add(row_off * q_dim),
                                    cnt as c_int,
                                    hp.n_head as c_int,
                                    1,
                                    hp.head_dim as c_int,
                                    attn_scale,
                                    self.kvf(),
                                    s,
                                )
                            },
                            "tkn_mqa_attn_view mtp",
                        )?;
                    }
                    row_off += cnt;
                    continue;
                }
                let pd = unsafe { pd_base.add(seg_idx) };
                ck(
                    unsafe {
                        (self.tkn.kv_store_fmt_posd)(
                            self.mqa_k.as_f32().add(row_off * hp.head_dim),
                            self.mqa_v.as_f32().add(row_off * hp.head_dim),
                            ms.k_cache.as_mut_ptr(),
                            ms.v_cache.as_mut_ptr(),
                            pd,
                            cnt as c_int,
                            1,
                            hp.head_dim as c_int,
                            self.kvf(),
                            s,
                        )
                    },
                    "tkn_kv_store_f16_posd mtp",
                )?;
                ck(
                    unsafe {
                        (self.tkn.idx_store_f16_posd)(
                            self.idx_k_buf.as_f32().add(row_off * hp.idx_dim),
                            mtp.idx_k_norm.as_f32(),
                            mtp.idx_k_norm_b.as_f32(),
                            hp.norm_eps,
                            ms.k_idx_cache.as_mut_ptr(),
                            pd,
                            cnt as c_int,
                            hp.idx_dim as c_int,
                            s,
                        )
                    },
                    "tkn_idx_store_f16_posd mtp",
                )?;
                if (sparse_mask & (1u8 << seg_idx)) != 0 {
                    let ld_scores = self.sessions[si].cap_rows.min(self.slot_cap);
                    ck(
                        unsafe {
                            (self.tkn.idx_scores_posd)(
                                self.idx_q_buf
                                    .as_f32()
                                    .add(row_off * hp.idx_heads * hp.idx_dim),
                                ms.k_idx_cache.as_ptr(),
                                self.idx_w_buf.as_f32().add(row_off * hp.idx_heads),
                                self.idx_scores.as_mut_f32(),
                                pd,
                                cnt as c_int,
                                ld_scores as c_int,
                                hp.idx_heads as c_int,
                                hp.idx_dim as c_int,
                                w_scale,
                                s,
                            )
                        },
                        "tkn_idx_scores_posd mtp",
                    )?;
                    ck(
                        unsafe {
                            (self.tkn.idx_topk_posd)(
                                self.idx_scores.as_f32(),
                                self.idx_topk.as_mut_i32(),
                                pd,
                                cnt as c_int,
                                ld_scores as c_int,
                                hp.idx_topk as c_int,
                                s,
                            )
                        },
                        "tkn_idx_topk_posd mtp",
                    )?;
                    ck(
                        unsafe {
                            (self.tkn.mqa_attn_sparse_fmt_posd)(
                                self.mqa_q.as_f32().add(row_off * q_dim),
                                ms.k_cache.as_ptr(),
                                ms.v_cache.as_ptr(),
                                self.idx_topk.as_i32(),
                                hp.idx_topk as c_int,
                                self.mqa_out.as_mut_f32().add(row_off * q_dim),
                                pd,
                                cnt as c_int,
                                hp.n_head as c_int,
                                1,
                                hp.head_dim as c_int,
                                attn_scale,
                                self.kvf(),
                                s,
                            )
                        },
                        "tkn_mqa_attn_sparse_posd mtp",
                    )?;
                } else {
                    ck(
                        unsafe {
                            (self.tkn.mqa_attn_fmt_posd)(
                                self.mqa_q.as_f32().add(row_off * q_dim),
                                ms.k_cache.as_ptr(),
                                ms.v_cache.as_ptr(),
                                self.mqa_out.as_mut_f32().add(row_off * q_dim),
                                pd,
                                cnt as c_int,
                                hp.n_head as c_int,
                                1,
                                hp.head_dim as c_int,
                                attn_scale,
                                self.kvf(),
                                s,
                            )
                        },
                        "tkn_mqa_attn_posd mtp",
                    )?;
                }
                row_off += cnt;
                continue;
            }
            ck(
                unsafe {
                    (self.tkn.kv_store_fmt)(
                        self.mqa_k.as_f32().add(row_off * hp.head_dim),
                        self.mqa_v.as_f32().add(row_off * hp.head_dim),
                        ms.k_cache.as_mut_ptr(),
                        ms.v_cache.as_mut_ptr(),
                        pos0 as c_int,
                        cnt as c_int,
                        1,
                        hp.head_dim as c_int,
                        self.kvf(),
                        s,
                    )
                },
                "tkn_kv_store_f16 mtp",
            )?;
            ck(
                unsafe {
                    (self.tkn.idx_store_f16)(
                        self.idx_k_buf.as_f32().add(row_off * hp.idx_dim),
                        mtp.idx_k_norm.as_f32(),
                        mtp.idx_k_norm_b.as_f32(),
                        hp.norm_eps,
                        ms.k_idx_cache.as_mut_ptr(),
                        pos0 as c_int,
                        cnt as c_int,
                        hp.idx_dim as c_int,
                        s,
                    )
                },
                "tkn_idx_store_f16 mtp",
            )?;
            let n_kv = pos0 + cnt;
            if n_kv <= hp.idx_topk {
                ck(
                    unsafe {
                        (self.tkn.mqa_attn_fmt)(
                            self.mqa_q.as_f32().add(row_off * q_dim),
                            ms.k_cache.as_ptr(),
                            ms.v_cache.as_ptr(),
                            ptr::null(),
                            0,
                            self.mqa_out.as_mut_f32().add(row_off * q_dim),
                            pos0 as c_int,
                            cnt as c_int,
                            hp.n_head as c_int,
                            1,
                            hp.head_dim as c_int,
                            attn_scale,
                            self.kvf(),
                            s,
                        )
                    },
                    "tkn_mqa_attn mtp dense",
                )?;
            } else {
                let scores_cap_elems = self.idx_scores.bytes() / 4;
                let max_sub = (scores_cap_elems / (pos0 + cnt).max(1)).max(1);
                let mut off = 0usize;
                while off < cnt {
                    let sub = (cnt - off).min(max_sub);
                    let sub_pos0 = pos0 + off;
                    let sub_n_kv = sub_pos0 + sub;
                    ck(
                        unsafe {
                            (self.tkn.idx_scores)(
                                self.idx_q_buf
                                    .as_f32()
                                    .add((row_off + off) * hp.idx_heads * hp.idx_dim),
                                ms.k_idx_cache.as_ptr(),
                                self.idx_w_buf.as_f32().add((row_off + off) * hp.idx_heads),
                                self.idx_scores.as_mut_f32(),
                                sub_pos0 as c_int,
                                sub as c_int,
                                hp.idx_heads as c_int,
                                hp.idx_dim as c_int,
                                w_scale,
                                s,
                            )
                        },
                        "tkn_idx_scores mtp",
                    )?;
                    ck(
                        unsafe {
                            (self.tkn.idx_topk)(
                                self.idx_scores.as_f32(),
                                self.idx_topk.as_mut_i32().add(off * hp.idx_topk),
                                sub_pos0 as c_int,
                                sub as c_int,
                                sub_n_kv as c_int,
                                hp.idx_topk as c_int,
                                s,
                            )
                        },
                        "tkn_idx_topk mtp",
                    )?;
                    off += sub;
                }
                ck(
                    unsafe {
                        (self.tkn.mqa_attn_fmt)(
                            self.mqa_q.as_f32().add(row_off * q_dim),
                            ms.k_cache.as_ptr(),
                            ms.v_cache.as_ptr(),
                            self.idx_topk.as_i32(),
                            hp.idx_topk as c_int,
                            self.mqa_out.as_mut_f32().add(row_off * q_dim),
                            pos0 as c_int,
                            cnt as c_int,
                            hp.n_head as c_int,
                            1,
                            hp.head_dim as c_int,
                            attn_scale,
                            self.kvf(),
                            s,
                        )
                    },
                    "tkn_mqa_attn mtp sparse",
                )?;
            }
            row_off += cnt;
        }

        // 3. Attention output projection + standard residual: mtp_res_buf = mtp_x_buf + wo * mqa_out
        ck(
            unsafe {
                (self.tkn.quantize_q8_1)(
                    self.mqa_out.as_f32(),
                    self.act_q8.as_mut_ptr(),
                    t as c_int,
                    q_dim as c_int,
                    s,
                )
            },
            "tkn_quantize_q8_1 mtp mqa_out",
        )?;
        self.linear_q8(
            mtp.wo,
            self.act_q8.as_ptr(),
            Some(self.mqa_out.as_f32()),
            self.mtp_res_buf.as_mut_f32(),
            q_dim,
            n_embd,
            t,
        )?;
        ck(
            unsafe {
                (self.tkn.add)(
                    self.mtp_res_buf.as_mut_f32(),
                    self.mtp_x_buf.as_f32(),
                    (t * n_embd) as c_int,
                    s,
                )
            },
            "tkn_add mtp attn_res",
        )?;

        // 4. MoE FFN: shared_in = rms_norm_q8(res, ffn_norm), routed_in = rms_norm_q8(x, pre_exp_norm)
        ck(
            unsafe {
                (self.tkn.rms_norm_q8)(
                    self.mtp_res_buf.as_f32(),
                    mtp.ffn_norm.as_f32(),
                    if mtp.pre_exp_norm.is_none() {
                        self.cur.as_mut_f32()
                    } else {
                        ptr::null_mut()
                    },
                    self.cur_q8.as_mut_ptr(),
                    t as c_int,
                    n_embd as c_int,
                    hp.rms_eps,
                    s,
                )
            },
            "tkn_rms_norm_q8 mtp ffn",
        )?;
        let (routed_f32, routed_q8) = if let Some(pen) = mtp.pre_exp_norm {
            ck(
                unsafe {
                    (self.tkn.rms_norm_q8)(
                        self.mtp_x_buf.as_f32(),
                        pen.as_f32(),
                        self.shortcut.as_mut_f32(),
                        self.shortcut_q8.as_mut_ptr(),
                        t as c_int,
                        n_embd as c_int,
                        hp.rms_eps,
                        s,
                    )
                },
                "tkn_rms_norm_q8 mtp pre_exp",
            )?;
            (self.shortcut.as_f32(), self.shortcut_q8.as_ptr())
        } else {
            (self.cur.as_f32(), self.cur_q8.as_ptr())
        };
        self.run_moe_core(
            mtp.gate_inp,
            mtp.exp_probs_b,
            mtp.latent_down,
            mtp.latent_up,
            mtp.routed_norm,
            mtp.up_exps,
            mtp.down_exps,
            mtp.up_shexp,
            mtp.down_shexp,
            mtp.n_ff_exp,
            None,
            self.cur_q8.as_ptr(),
            routed_f32,
            routed_q8,
            self.upd.as_mut_f32(),
            t,
            None,
            None,
        )?;

        // 5. FFN residual + shared_head_norm -> mtp_h_out (+ cur_q8 when computing logits)
        ck(
            unsafe {
                (self.tkn.add)(
                    self.mtp_res_buf.as_mut_f32(),
                    self.upd.as_f32(),
                    (t * n_embd) as c_int,
                    s,
                )
            },
            "tkn_add mtp ffn_res",
        )?;
        if compute_logits {
            ck(
                unsafe {
                    (self.tkn.rms_norm_q8)(
                        self.mtp_res_buf.as_f32(),
                        mtp.shared_head_norm.as_f32(),
                        h_out_ptr,
                        self.cur_q8.as_mut_ptr(),
                        t as c_int,
                        n_embd as c_int,
                        hp.rms_eps,
                        s,
                    )
                },
                "tkn_rms_norm_q8 mtp head",
            )?;
            if !self.draft_to_target.is_empty() {
                let dv = self.draft_to_target.len();
                ck(
                    unsafe {
                        (self.tkn.linear_q8)(
                            self.weights.output.qtype as c_int,
                            self.draft_output_d.as_ptr(),
                            dv as c_int,
                            self.cur_q8.as_ptr(),
                            self.logits_d.as_mut_f32(),
                            n_embd as c_int,
                            dv as c_int,
                            t as c_int,
                            s,
                        )
                    },
                    "tkn_linear_q8 mtp draft_head",
                )?;
            } else if is_q8_1_weight_qtype(self.weights.output.qtype) {
                let draft_vocab =
                    if self.opts.mtp_draft_vocab > 0 && self.opts.mtp_draft_vocab < hp.n_vocab {
                        self.opts.mtp_draft_vocab
                    } else {
                        hp.n_vocab
                    };
                ck(
                    unsafe {
                        (self.tkn.linear_q8)(
                            self.weights.output.qtype as c_int,
                            self.weights.output.ptr,
                            hp.n_vocab as c_int,
                            self.cur_q8.as_ptr(),
                            self.logits_d.as_mut_f32(),
                            n_embd as c_int,
                            draft_vocab as c_int,
                            t as c_int,
                            s,
                        )
                    },
                    "tkn_linear_q8 mtp lm_head",
                )?;
            } else {
                self.linear(
                    self.weights.output,
                    h_out_ptr as *const f32,
                    self.logits_d.as_mut_f32(),
                    n_embd,
                    hp.n_vocab,
                    t,
                )?;
            }
        } else {
            ck(
                unsafe {
                    (self.tkn.rms_norm)(
                        self.mtp_res_buf.as_f32(),
                        mtp.shared_head_norm.as_f32(),
                        h_out_ptr,
                        t as c_int,
                        n_embd as c_int,
                        hp.rms_eps,
                        s,
                    )
                },
                "tkn_rms_norm mtp head",
            )?;
        }
        Ok(())
    }

    /// Executes the full 40-layer dense trunk + final LM head across `B = slots.len()` (`1..=8`)
    /// sessions (`total = sum(wlens)`) using device-resident `self.pos_d[0..B]` (100% HIP-graph-capturable:
    /// zero host allocations, zero `hipMalloc`).
    /// `kind`: `0` = solo T=1, `1` = verify batch (saves GDP snapshots + h_trunk_buf), `2` = decode batch (T=1/slot).
    fn run_trunk_batch_posd(
        &self,
        slots: &[usize],
        wlens: &[usize],
        kind: u8,
        sparse_mask: u8,
    ) -> Result<()> {
        let hp = &self.weights.hp;
        let s = self.stream as *mut c_void;
        let n_embd = hp.n_embd;
        let hc = hp.hc_mult;
        let h = hp.ssm_n_group;
        let d_k = hp.ssm_d_state;
        let d_v = hp.ssm_d_inner / h;
        let r = hp.ssm_householder;
        let c_q = h * d_k;
        let c_k = r * h * d_k;
        let c_v = r * h * d_v;
        let q_dim = hp.n_head * hp.head_dim;
        let attn_scale = 1.0f32 / (hp.head_dim as f32).sqrt();
        let w_scale = 1.0f32 / ((hp.idx_heads * hp.idx_dim) as f32).sqrt();
        let b = slots.len();
        let t: usize = wlens.iter().sum();
        let verify_snaps = kind == 1;
        let conv_snap_stride = self.conv_c * 3;
        let ssm_snap_stride = h * d_v * d_k;

        ck(
            unsafe {
                (self.tkn.embed)(
                    self.weights.tok_embd.qtype as c_int,
                    self.weights.tok_embd.ptr,
                    self.tok_d.as_i32(),
                    self.cur.as_mut_f32(),
                    t as c_int,
                    n_embd as c_int,
                    s,
                )
            },
            "tkn_embed graph",
        )?;
        ck(
            unsafe {
                (self.tkn.hc_repeat)(
                    self.cur.as_f32(),
                    self.streams.as_mut_f32(),
                    t as c_int,
                    hc as c_int,
                    n_embd as c_int,
                    s,
                )
            },
            "tkn_hc_repeat graph",
        )?;

        for il in 0..hp.n_layer {
            let l = &self.weights.layers[il];
            let need_cur_f32 = sparse_mask != 0 && matches!(l.mixer, MixerWeights::Mqa { .. });
            ck(
                unsafe {
                    (self.tkn.hc_read_norm_q8)(
                        self.streams.as_f32(),
                        l.hc_attn_read.as_f32(),
                        l.attn_norm.as_f32(),
                        if need_cur_f32 {
                            self.cur.as_mut_f32()
                        } else {
                            ptr::null_mut()
                        },
                        self.cur_q8.as_mut_ptr(),
                        t as c_int,
                        hc as c_int,
                        n_embd as c_int,
                        hp.rms_eps,
                        s,
                    )
                },
                "tkn_hc_read_norm_q8 graph attn",
            )?;
            if let FfnWeights::Moe(ref moe) = l.ffn {
                ck(
                    unsafe {
                        (self.tkn.hc_read_norm_q8)(
                            self.streams.as_f32(),
                            moe.hc_moe_read.as_f32(),
                            moe.pre_exp_norm.as_f32(),
                            self.shortcut.as_mut_f32(),
                            self.shortcut_q8.as_mut_ptr(),
                            t as c_int,
                            hc as c_int,
                            n_embd as c_int,
                            hp.rms_eps,
                            s,
                        )
                    },
                    "tkn_hc_read_norm_q8 graph moe_shortcut",
                )?;
            }

            let st_idx = self.layer_to_state_idx[il];
            match l.mixer {
                MixerWeights::Gdp {
                    wq,
                    wk,
                    wv,
                    wo,
                    wg,
                    conv1d,
                    alpha,
                    beta,
                    ssm_a,
                    dt_b,
                    ssm_norm,
                } => {
                    self.linear_q8(
                        wq,
                        self.cur_q8.as_ptr(),
                        None,
                        self.q_raw.as_mut_f32(),
                        n_embd,
                        c_q,
                        t,
                    )?;
                    self.linear_q8(
                        wk,
                        self.cur_q8.as_ptr(),
                        None,
                        self.k_raw.as_mut_f32(),
                        n_embd,
                        c_k,
                        t,
                    )?;
                    self.linear_q8(
                        wv,
                        self.cur_q8.as_ptr(),
                        None,
                        self.v_raw.as_mut_f32(),
                        n_embd,
                        c_v,
                        t,
                    )?;
                    self.linear_q8(
                        alpha,
                        self.cur_q8.as_ptr(),
                        None,
                        self.alpha_raw.as_mut_f32(),
                        n_embd,
                        h,
                        t,
                    )?;
                    self.linear_q8(
                        beta,
                        self.cur_q8.as_ptr(),
                        None,
                        self.beta_raw.as_mut_f32(),
                        n_embd,
                        r * h,
                        t,
                    )?;
                    self.linear_q8(
                        wg,
                        self.cur_q8.as_ptr(),
                        None,
                        self.gate_raw.as_mut_f32(),
                        n_embd,
                        hp.ssm_d_inner,
                        t,
                    )?;

                    if verify_snaps {
                        let mut row_off = 0usize;
                        for (bi, &wlen) in wlens.iter().enumerate() {
                            let view_ptr = unsafe {
                                (self.slot_view_d.as_ptr() as *const TknSlotView).add(bi)
                            };
                            ck(
                                unsafe {
                                    (self.tkn.gdp_conv_silu_snaps_view)(
                                        self.q_raw.as_f32().add(row_off * c_q),
                                        self.k_raw.as_f32().add(row_off * c_k),
                                        self.v_raw.as_f32().add(row_off * c_v),
                                        view_ptr,
                                        st_idx as c_int,
                                        self.verify_conv_snaps[st_idx]
                                            .as_mut_f32()
                                            .add(row_off * conv_snap_stride),
                                        conv1d.as_f32(),
                                        self.q_mix.as_mut_f32().add(row_off * c_q),
                                        self.k_mix.as_mut_f32().add(row_off * c_k),
                                        self.v_mix.as_mut_f32().add(row_off * c_v),
                                        wlen as c_int,
                                        c_q as c_int,
                                        c_k as c_int,
                                        c_v as c_int,
                                        s,
                                    )
                                },
                                "tkn_gdp_conv_silu_snaps_view graph",
                            )?;
                            ck(
                                unsafe {
                                    (self.tkn.gdp_step_snaps_view)(
                                        self.q_mix.as_f32().add(row_off * c_q),
                                        self.k_mix.as_f32().add(row_off * c_k),
                                        self.v_mix.as_f32().add(row_off * c_v),
                                        self.alpha_raw.as_f32().add(row_off * h),
                                        self.beta_raw.as_f32().add(row_off * r * h),
                                        ssm_a.as_f32(),
                                        dt_b.as_f32(),
                                        view_ptr,
                                        st_idx as c_int,
                                        self.verify_ssm_snaps[st_idx]
                                            .as_mut_f32()
                                            .add(row_off * ssm_snap_stride),
                                        self.gdp_out.as_mut_f32().add(row_off * hp.ssm_d_inner),
                                        wlen as c_int,
                                        h as c_int,
                                        d_k as c_int,
                                        d_v as c_int,
                                        r as c_int,
                                        1e-6f32,
                                        hp.ssm_decay_min,
                                        s,
                                    )
                                },
                                "tkn_gdp_step_snaps_view graph",
                            )?;
                            row_off += wlen;
                        }
                    } else if b == 1 {
                        let view_ptr = self.slot_view_d.as_ptr() as *const TknSlotView;
                        let conv_ptrs = unsafe {
                            std::ptr::addr_of!((*view_ptr).gdp_conv[st_idx]) as *const *mut f32
                        };
                        let ssm_ptrs = unsafe {
                            std::ptr::addr_of!((*view_ptr).gdp_ssm[st_idx]) as *const *mut f32
                        };
                        ck(
                            unsafe {
                                (self.tkn.gdp_conv_silu_batch)(
                                    self.q_raw.as_f32(),
                                    self.k_raw.as_f32(),
                                    self.v_raw.as_f32(),
                                    conv_ptrs,
                                    conv1d.as_f32(),
                                    self.q_mix.as_mut_f32(),
                                    self.k_mix.as_mut_f32(),
                                    self.v_mix.as_mut_f32(),
                                    1,
                                    c_q as c_int,
                                    c_k as c_int,
                                    c_v as c_int,
                                    s,
                                )
                            },
                            "tkn_gdp_conv_silu_batch view graph",
                        )?;
                        ck(
                            unsafe {
                                (self.tkn.gdp_step_batch)(
                                    self.q_mix.as_f32(),
                                    self.k_mix.as_f32(),
                                    self.v_mix.as_f32(),
                                    self.alpha_raw.as_f32(),
                                    self.beta_raw.as_f32(),
                                    ssm_a.as_f32(),
                                    dt_b.as_f32(),
                                    ssm_ptrs,
                                    self.gdp_out.as_mut_f32(),
                                    1,
                                    h as c_int,
                                    d_k as c_int,
                                    d_v as c_int,
                                    r as c_int,
                                    1e-6f32,
                                    hp.ssm_decay_min,
                                    s,
                                )
                            },
                            "tkn_gdp_step_batch view graph",
                        )?;
                    } else {
                        let conv_ptrs = unsafe {
                            (self.gdp_conv_ptrs_d.as_ptr() as *const *mut f32).add(st_idx * b)
                        };
                        let ssm_ptrs = unsafe {
                            (self.gdp_ssm_ptrs_d.as_ptr() as *const *mut f32).add(st_idx * b)
                        };
                        ck(
                            unsafe {
                                (self.tkn.gdp_conv_silu_batch)(
                                    self.q_raw.as_f32(),
                                    self.k_raw.as_f32(),
                                    self.v_raw.as_f32(),
                                    conv_ptrs,
                                    conv1d.as_f32(),
                                    self.q_mix.as_mut_f32(),
                                    self.k_mix.as_mut_f32(),
                                    self.v_mix.as_mut_f32(),
                                    b as c_int,
                                    c_q as c_int,
                                    c_k as c_int,
                                    c_v as c_int,
                                    s,
                                )
                            },
                            "tkn_gdp_conv_silu_batch graph",
                        )?;
                        ck(
                            unsafe {
                                (self.tkn.gdp_step_batch)(
                                    self.q_mix.as_f32(),
                                    self.k_mix.as_f32(),
                                    self.v_mix.as_f32(),
                                    self.alpha_raw.as_f32(),
                                    self.beta_raw.as_f32(),
                                    ssm_a.as_f32(),
                                    dt_b.as_f32(),
                                    ssm_ptrs,
                                    self.gdp_out.as_mut_f32(),
                                    b as c_int,
                                    h as c_int,
                                    d_k as c_int,
                                    d_v as c_int,
                                    r as c_int,
                                    1e-6f32,
                                    hp.ssm_decay_min,
                                    s,
                                )
                            },
                            "tkn_gdp_step_batch graph",
                        )?;
                    }
                    ck(
                        unsafe {
                            (self.tkn.gdp_gate_norm_q8)(
                                self.gdp_out.as_f32(),
                                self.gate_raw.as_f32(),
                                ssm_norm.as_f32(),
                                self.act_q8.as_mut_ptr(),
                                t as c_int,
                                h as c_int,
                                d_v as c_int,
                                hp.rms_eps,
                                s,
                            )
                        },
                        "tkn_gdp_gate_norm_q8 graph",
                    )?;
                    self.linear_q8(
                        wo,
                        self.act_q8.as_ptr(),
                        None,
                        self.upd.as_mut_f32(),
                        hp.ssm_d_inner,
                        n_embd,
                        t,
                    )?;
                }
                MixerWeights::Mqa {
                    wq,
                    wk,
                    wv,
                    wo,
                    idx_q_norm,
                    idx_q_norm_b,
                    idx_k_norm,
                    idx_k_norm_b,
                    idx_q_b,
                    idx_k,
                    idx_proj,
                } => {
                    self.linear_q8(
                        wq,
                        self.cur_q8.as_ptr(),
                        None,
                        self.mqa_q.as_mut_f32(),
                        n_embd,
                        q_dim,
                        t,
                    )?;
                    self.linear_q8(
                        wk,
                        self.cur_q8.as_ptr(),
                        None,
                        self.mqa_k.as_mut_f32(),
                        n_embd,
                        hp.head_dim,
                        t,
                    )?;
                    self.linear_q8(
                        wv,
                        self.cur_q8.as_ptr(),
                        None,
                        self.mqa_v.as_mut_f32(),
                        n_embd,
                        hp.head_dim,
                        t,
                    )?;
                    self.linear_q8(
                        idx_k,
                        self.cur_q8.as_ptr(),
                        None,
                        self.idx_k_buf.as_mut_f32(),
                        n_embd,
                        hp.idx_dim,
                        t,
                    )?;
                    if sparse_mask != 0 {
                        ck(
                            unsafe {
                                (self.tkn.layer_norm)(
                                    self.cur.as_f32(),
                                    idx_q_norm.as_f32(),
                                    idx_q_norm_b.as_f32(),
                                    self.upd.as_mut_f32(),
                                    t as c_int,
                                    n_embd as c_int,
                                    hp.norm_eps,
                                    s,
                                )
                            },
                            "tkn_layer_norm graph idx_q",
                        )?;
                        ck(
                            unsafe {
                                (self.tkn.quantize_q8_1)(
                                    self.upd.as_f32(),
                                    self.act_q8.as_mut_ptr(),
                                    t as c_int,
                                    n_embd as c_int,
                                    s,
                                )
                            },
                            "tkn_quantize_q8_1 graph idx_q",
                        )?;
                        self.linear_q8(
                            idx_q_b,
                            self.act_q8.as_ptr(),
                            Some(self.upd.as_f32()),
                            self.idx_q_buf.as_mut_f32(),
                            n_embd,
                            hp.idx_heads * hp.idx_dim,
                            t,
                        )?;
                        self.linear_q8(
                            idx_proj,
                            self.cur_q8.as_ptr(),
                            Some(self.cur.as_f32()),
                            self.idx_w_buf.as_mut_f32(),
                            n_embd,
                            hp.idx_heads,
                            t,
                        )?;
                    }
                    let mut row_off = 0usize;
                    for (bi, &wlen) in wlens.iter().enumerate() {
                        let view_ptr =
                            unsafe { (self.slot_view_d.as_ptr() as *const TknSlotView).add(bi) };
                        ck(
                            unsafe {
                                (self.tkn.kv_store_fmt_view)(
                                    self.mqa_k.as_f32().add(row_off * hp.head_dim),
                                    self.mqa_v.as_f32().add(row_off * hp.head_dim),
                                    view_ptr,
                                    st_idx as c_int,
                                    wlen as c_int,
                                    1,
                                    hp.head_dim as c_int,
                                    self.kvf(),
                                    s,
                                )
                            },
                            "tkn_kv_store_f16_view",
                        )?;
                        ck(
                            unsafe {
                                (self.tkn.idx_store_f16_view)(
                                    self.idx_k_buf.as_f32().add(row_off * hp.idx_dim),
                                    idx_k_norm.as_f32(),
                                    idx_k_norm_b.as_f32(),
                                    hp.norm_eps,
                                    view_ptr,
                                    st_idx as c_int,
                                    wlen as c_int,
                                    hp.idx_dim as c_int,
                                    s,
                                )
                            },
                            "tkn_idx_store_f16_view",
                        )?;
                        if (sparse_mask & (1u8 << bi)) != 0 {
                            ck(
                                unsafe {
                                    (self.tkn.idx_scores_view)(
                                        self.idx_q_buf
                                            .as_f32()
                                            .add(row_off * hp.idx_heads * hp.idx_dim),
                                        view_ptr,
                                        st_idx as c_int,
                                        self.idx_w_buf.as_f32().add(row_off * hp.idx_heads),
                                        self.idx_scores.as_mut_f32(),
                                        wlen as c_int,
                                        hp.idx_heads as c_int,
                                        hp.idx_dim as c_int,
                                        w_scale,
                                        s,
                                    )
                                },
                                "tkn_idx_scores_view",
                            )?;
                            ck(
                                unsafe {
                                    (self.tkn.idx_topk_view)(
                                        self.idx_scores.as_f32(),
                                        self.idx_topk.as_mut_i32(),
                                        view_ptr,
                                        wlen as c_int,
                                        hp.idx_topk as c_int,
                                        s,
                                    )
                                },
                                "tkn_idx_topk_view",
                            )?;
                            ck(
                                unsafe {
                                    (self.tkn.mqa_attn_sparse_fmt_view)(
                                        self.mqa_q.as_f32().add(row_off * q_dim),
                                        view_ptr,
                                        st_idx as c_int,
                                        self.idx_topk.as_i32(),
                                        hp.idx_topk as c_int,
                                        self.mqa_out.as_mut_f32().add(row_off * q_dim),
                                        wlen as c_int,
                                        hp.n_head as c_int,
                                        1,
                                        hp.head_dim as c_int,
                                        attn_scale,
                                        self.kvf(),
                                        s,
                                    )
                                },
                                "tkn_mqa_attn_sparse_view",
                            )?;
                        } else {
                            ck(
                                unsafe {
                                    (self.tkn.mqa_attn_fmt_view)(
                                        self.mqa_q.as_f32().add(row_off * q_dim),
                                        view_ptr,
                                        st_idx as c_int,
                                        self.mqa_out.as_mut_f32().add(row_off * q_dim),
                                        wlen as c_int,
                                        hp.n_head as c_int,
                                        1,
                                        hp.head_dim as c_int,
                                        attn_scale,
                                        self.kvf(),
                                        s,
                                    )
                                },
                                "tkn_mqa_attn_view",
                            )?;
                        }
                        row_off += wlen;
                    }
                    ck(
                        unsafe {
                            (self.tkn.quantize_q8_1)(
                                self.mqa_out.as_f32(),
                                self.act_q8.as_mut_ptr(),
                                t as c_int,
                                q_dim as c_int,
                                s,
                            )
                        },
                        "tkn_quantize_q8_1 mqa_out graph",
                    )?;
                    self.linear_q8(
                        wo,
                        self.act_q8.as_ptr(),
                        None,
                        self.upd.as_mut_f32(),
                        q_dim,
                        n_embd,
                        t,
                    )?;
                }
            }

            self.finish_attn_and_run_ffn(il, t)?;
            if slots.len() == 1 && verify_snaps {
                self.tap_dflash_layer(il, t, false)?;
            }
        }

        // Final norm + LM head
        let h_dst = if verify_snaps || (kind == 2 && self.mtp.is_some()) {
            self.h_trunk_buf.as_mut_f32()
        } else {
            ptr::null_mut()
        };
        ck(
            unsafe {
                (self.tkn.hc_read_norm_q8)(
                    self.streams.as_f32(),
                    self.weights.hc_head_read.as_f32(),
                    self.weights.output_norm.as_f32(),
                    h_dst,
                    self.cur_q8.as_mut_ptr(),
                    t as c_int,
                    hc as c_int,
                    n_embd as c_int,
                    hp.rms_eps,
                    s,
                )
            },
            "tkn_hc_read_norm_q8 graph head",
        )?;
        self.linear_q8(
            self.weights.output,
            self.cur_q8.as_ptr(),
            None,
            self.logits_d.as_mut_f32(),
            n_embd,
            hp.n_vocab,
            t,
        )
    }

    fn launch_or_capture_batch_graph(
        &mut self,
        slots: &[usize],
        windows: &[&[i32]],
        positions: &[usize],
        kind: u8,
    ) -> Result<()> {
        let b = slots.len();
        let idx_topk = self.weights.hp.idx_topk;
        let mut wlens = [0usize; MAX_BATCH_SLOTS];
        let mut pos_i32 = [0i32; MAX_BATCH_SLOTS];
        let mut sparse_mask = 0u8;
        let mut total = 0usize;
        for bi in 0..b {
            wlens[bi] = windows[bi].len();
            pos_i32[bi] = positions[bi] as i32;
            if positions[bi] + wlens[bi] > idx_topk {
                sparse_mask |= 1u8 << bi;
            }
            total += wlens[bi];
        }
        let mut flat_toks = Vec::with_capacity(total);
        for w in windows {
            flat_toks.extend_from_slice(w);
        }
        let key = GraphKey::new(kind, sparse_mask, &wlens[..b]);

        // Upload indirect TknSlotView[0..B] (~1.4 KiB/slot) so ONE captured graph serves every
        // slot combination 0..7 and every KV capacity with zero recapture!
        self.upload_slot_views(slots, positions, &self.slot_view_d)?;
        // For decode_batch (kind == 2, b > 1), upload GDP pointer tables before launch
        if kind == 2 && b > 1 && self.n_gdp > 0 {
            let mut conv_ptrs_h: Vec<*mut f32> = Vec::with_capacity(self.n_gdp * b);
            let mut ssm_ptrs_h: Vec<*mut f32> = Vec::with_capacity(self.n_gdp * b);
            for g_idx in 0..self.n_gdp {
                for &si in slots {
                    conv_ptrs_h.push(self.sessions[si].gdp[g_idx].conv_state.as_mut_f32());
                    ssm_ptrs_h.push(self.sessions[si].gdp[g_idx].ssm_state.as_mut_f32());
                }
            }
            let ptr_sz = std::mem::size_of::<*mut f32>();
            ckh(
                unsafe {
                    hip_sys::hipMemcpyAsync(
                        self.gdp_conv_ptrs_d.as_mut_ptr(),
                        conv_ptrs_h.as_ptr() as *const c_void,
                        conv_ptrs_h.len() * ptr_sz,
                        hip_sys::hipMemcpyKind::hipMemcpyHostToDevice,
                        self.stream,
                    )
                },
                "hipMemcpyAsync graph conv_ptrs",
            )?;
            ckh(
                unsafe {
                    hip_sys::hipMemcpyAsync(
                        self.gdp_ssm_ptrs_d.as_mut_ptr(),
                        ssm_ptrs_h.as_ptr() as *const c_void,
                        ssm_ptrs_h.len() * ptr_sz,
                        hip_sys::hipMemcpyKind::hipMemcpyHostToDevice,
                        self.stream,
                    )
                },
                "hipMemcpyAsync graph ssm_ptrs",
            )?;
        }

        ckh(
            unsafe {
                hip_sys::hipMemcpyAsync(
                    self.tok_d.as_mut_ptr(),
                    flat_toks.as_ptr() as *const c_void,
                    total * 4,
                    hip_sys::hipMemcpyKind::hipMemcpyHostToDevice,
                    self.stream,
                )
            },
            "hipMemcpyAsync graph tokens",
        )?;
        ckh(
            unsafe {
                hip_sys::hipMemcpyAsync(
                    self.pos_d.as_mut_ptr(),
                    pos_i32.as_ptr() as *const c_void,
                    b * 4,
                    hip_sys::hipMemcpyKind::hipMemcpyHostToDevice,
                    self.stream,
                )
            },
            "hipMemcpyAsync graph pos",
        )?;

        let spec_guard = self.can_speculate_guard();
        let max_attempts = if spec_guard && !self.experts_all_resident() {
            4
        } else {
            1
        };
        for _attempt in 0..max_attempts {
            let need_miss_check = spec_guard && !self.experts_all_resident();
            if need_miss_check && kind != 1 {
                self.snapshot_gdp_dev(slots)?;
            }
            if spec_guard {
                if let Ok(mut ec_g) = self.expert_cache.lock() {
                    if let Some(ec) = ec_g.as_mut() {
                        ec.reset_guard_misses();
                    }
                }
                self.guard_active = true;
            }
            let launch_res: Result<()> = (|| {
                if let Some(&exec) = self.graph_cache.get(&key) {
                    return ckh(
                        unsafe { hip_sys::hipGraphLaunch(exec, self.stream) },
                        "hipGraphLaunch batch",
                    );
                }

                // Pre-allocate internal kernel scratch before capture so capture never calls hipMalloc!
                let hp = &self.weights.hp;
                ck(
                    unsafe {
                        (self.tkn.graph_prepare)(
                            (self.max_chunk.max(MAX_VERIFY_ROWS) * hp.n_expert_used) as c_int,
                            (MAX_VERIFY_ROWS * hp.n_head) as c_int,
                        )
                    },
                    "tkn_graph_prepare",
                )?;
                ckh(
                    unsafe { hip_sys::hipStreamSynchronize(self.stream) },
                    "hipStreamSynchronize pre-capture",
                )?;
                ckh(
                    unsafe {
                        hip_sys::hipStreamBeginCapture(
                            self.stream,
                            hip_sys::hipStreamCaptureMode::hipStreamCaptureModeThreadLocal,
                        )
                    },
                    "hipStreamBeginCapture",
                )?;
                let body_res = self.run_trunk_batch_posd(slots, &wlens[..b], kind, sparse_mask);
                let mut graph: hip_sys::hipGraph_t = ptr::null_mut();
                let end_rc = unsafe { hip_sys::hipStreamEndCapture(self.stream, &mut graph) };
                body_res?;
                ckh(end_rc, "hipStreamEndCapture")?;

                let mut exec: hip_sys::hipGraphExec_t = ptr::null_mut();
                let inst_rc = unsafe {
                    hip_sys::hipGraphInstantiate(
                        &mut exec,
                        graph,
                        ptr::null_mut(),
                        ptr::null_mut(),
                        0,
                    )
                };
                unsafe {
                    let _ = hip_sys::hipGraphDestroy(graph);
                }
                ckh(inst_rc, "hipGraphInstantiate")?;
                self.graph_cache.insert(key, exec);
                ckh(
                    unsafe { hip_sys::hipGraphLaunch(exec, self.stream) },
                    "hipGraphLaunch first",
                )
            })();
            self.guard_active = false;
            launch_res?;

            if !need_miss_check {
                return Ok(());
            }
            ckh(
                unsafe { hip_sys::hipStreamSynchronize(self.stream) },
                "hipStreamSynchronize guard miss check",
            )?;
            let misses = self
                .expert_cache
                .lock()
                .ok()
                .and_then(|mut g| {
                    g.as_mut()
                        .map(talus_mem::SparseVmmExpertCache::take_guard_misses)
                })
                .unwrap_or_default();
            if misses.is_empty() {
                return Ok(());
            }
            if kind != 1 {
                self.restore_gdp_dev(slots)?;
            }
            let mut ec_g = self.expert_cache.lock().unwrap();
            let mut es_g = self.expert_source.lock().unwrap();
            if let (Some(ec), Some(es)) = (ec_g.as_mut(), es_g.as_mut()) {
                ec.fault_guard_misses(&misses, es)
                    .map_err(|reason| CoreError::InvalidArgument { reason })?;
            }
        }
        // Pathological tiny slot cap: fall back to host-synced ungraphed trunk step.
        self.run_trunk_batch_posd(slots, &wlens[..b], kind, sparse_mask)
    }

    /// Runs a chunk of `1..=max_chunk` contiguous tokens into the active session.
    /// Automatically keeps MTP KV + `pending_h` synchronized when MTP is loaded.
    pub fn forward_chunk(&mut self, tokens: &[i32], compute_logits: bool) -> Result<()> {
        self.forward_chunk_ex(tokens, compute_logits, false)
    }

    /// Runs a chunk of `1..=max_chunk` contiguous tokens into the active session.
    /// When `skip_mtp` is true (early prefix chunks outside `--mtp-window`), skips 1-layer MTP
    /// catch-up while still updating `pending_h`, advancing `mtp_vision_cursor`, and shifting
    /// `mtp_kv_start` so subsequent MTP chunks start cleanly from relative index 0.
    pub fn forward_chunk_ex(
        &mut self,
        tokens: &[i32],
        compute_logits: bool,
        skip_mtp: bool,
    ) -> Result<()> {
        let mut disabled = talus_sched::LayerYieldPlanner::new(0.0);
        let _ = self.forward_chunk_ex_yield(
            tokens,
            compute_logits,
            skip_mtp,
            &mut disabled,
            false,
            0.0,
            &mut |_, _| Ok((0.0, false)),
        )?;
        Ok(())
    }

    fn ensure_yield_resources(&mut self, hc: usize, n_embd: usize) -> Result<()> {
        if self.yield_ev_start.is_null() {
            let mut s: hip_sys::hipEvent_t = ptr::null_mut();
            let mut e: hip_sys::hipEvent_t = ptr::null_mut();
            let mut d: hip_sys::hipEvent_t = ptr::null_mut();
            unsafe {
                ckh(
                    hip_sys::hipEventCreate(&mut s),
                    "hipEventCreate yield_start",
                )?;
                if let Err(err) = ckh(hip_sys::hipEventCreate(&mut e), "hipEventCreate yield_end") {
                    let _ = hip_sys::hipEventDestroy(s);
                    return Err(err);
                }
                if let Err(err) = ckh(hip_sys::hipEventCreate(&mut d), "hipEventCreate yield_dec") {
                    let _ = hip_sys::hipEventDestroy(s);
                    let _ = hip_sys::hipEventDestroy(e);
                    return Err(err);
                }
            }
            self.yield_ev_start = s;
            self.yield_ev_end = e;
            self.yield_ev_dec = d;
        }
        let need_bytes = MAX_VERIFY_ROWS * hc * n_embd * 4;
        if self
            .yield_streams_save
            .as_ref()
            .is_none_or(|b| b.bytes() < need_bytes)
        {
            self.yield_streams_save = Some(DevBuf::alloc(need_bytes)?);
        }
        Ok(())
    }

    /// Like [`Self::forward_chunk_ex`], with time-adaptive intra-chunk layer yielding driven by
    /// [`talus_sched::LayerYieldPlanner`]. Saves only the `<= 1.5 MiB` `MAX_VERIFY_ROWS` prefix of
    /// `self.streams` during a yield so active decoding slots can run on the same engine with
    /// zero impact on the remaining prefill rows.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_chunk_ex_yield(
        &mut self,
        tokens: &[i32],
        compute_logits: bool,
        skip_mtp: bool,
        yield_planner: &mut talus_sched::LayerYieldPlanner,
        has_active_decoders: bool,
        decode_share: f64,
        on_yield: &mut dyn FnMut(&mut NemochonkEngine, &NemoYieldGpuTimer) -> Result<(f64, bool)>,
    ) -> Result<NemoPrefillOutcome> {
        let t = tokens.len();
        if t == 0 {
            return Ok(NemoPrefillOutcome {
                yields: 0,
                unyielded_tail_ms: None,
            });
        }
        if t > self.max_chunk {
            return Err(CoreError::InvalidArgument {
                reason: format!("nemochonk: chunk {t} exceeds max_chunk {}", self.max_chunk),
            });
        }
        let sess_idx = self.active_session;
        let pos0 = self.sessions[sess_idx].pos;
        self.ensure_kv_capacity(sess_idx, pos0 + t)?;
        ckh(
            unsafe { hip_sys::hipMemsetAsync(self.nan_flag_d.as_mut_ptr(), 0, 8, self.stream) },
            "hipMemsetAsync nan_flag",
        )?;

        let hp = self.weights.hp.clone();
        if self.graphs_allowed()
            && t == 1
            && compute_logits
            && self.mtp.is_none()
            && self.vision_total_rows == 0
            && hp.head_dim == 256
            && is_q8_1_weight_qtype(self.weights.output.qtype)
        {
            self.launch_or_capture_batch_graph(&[sess_idx], &[tokens], &[pos0], 0)?;
            let sess = &mut self.sessions[sess_idx];
            sess.pos += 1;
            sess.live_tokens.push(tokens[0]);
            return Ok(NemoPrefillOutcome {
                yields: 0,
                unyielded_tail_ms: None,
            });
        }
        let s = self.stream as *mut c_void;
        let n_embd = hp.n_embd;
        let hc = hp.hc_mult;
        let h = hp.ssm_n_group;
        let d_k = hp.ssm_d_state;
        let d_v = hp.ssm_d_inner / h;
        let r = hp.ssm_householder;
        let c_q = h * d_k;
        let c_k = r * h * d_k;
        let c_v = r * h * d_v;
        let q_dim = hp.n_head * hp.head_dim;

        self.prof_begin(t);
        if let Some(ref mut df) = self.dflash {
            df.ensure_pf_tap_cap(t)?;
        }
        ckh(
            unsafe {
                hip_sys::hipMemcpyAsync(
                    self.tok_d.as_mut_ptr(),
                    tokens.as_ptr() as *const c_void,
                    t * 4,
                    hip_sys::hipMemcpyKind::hipMemcpyHostToDevice,
                    self.stream,
                )
            },
            "hipMemcpyAsync tokens",
        )?;
        ck(
            unsafe {
                (self.tkn.embed)(
                    self.weights.tok_embd.qtype as c_int,
                    self.weights.tok_embd.ptr,
                    self.tok_d.as_i32(),
                    self.cur.as_mut_f32(),
                    t as c_int,
                    n_embd as c_int,
                    s,
                )
            },
            "tkn_embed",
        )?;
        let mut vcur = self.vision_cursor;
        self.splice_vision_into_cur(tokens, &mut vcur)?;
        self.vision_cursor = vcur;
        ck(
            unsafe {
                (self.tkn.hc_repeat)(
                    self.cur.as_f32(),
                    self.streams.as_mut_f32(),
                    t as c_int,
                    hc as c_int,
                    n_embd as c_int,
                    s,
                )
            },
            "tkn_hc_repeat",
        )?;
        self.prof_mark(PF_B_HC_NORM);
        self.check_finite(self.cur.as_f32(), t * n_embd, 1)?;
        if hp.n_layer > 0 {
            self.hc_commit_and_read_layer(None, Some(0), t)?;
        }

        let mut yield_sess =
            yield_planner.begin_chunk(t, hp.n_layer, has_active_decoders, decode_share);
        if yield_sess.is_enabled() {
            self.ensure_yield_resources(hc, n_embd)?;
            unsafe {
                let _ = hip_sys::hipEventRecord(self.yield_ev_start, self.stream);
            }
        }

        for il in 0..hp.n_layer {
            let do_yield = yield_sess.should_yield_after(il, hp.n_layer);
            {
                let l = &self.weights.layers[il];
                let npu_wg = self.npu.as_ref().and_then(|n| {
                    if !n.offload_wg {
                        return None;
                    }
                    let bids = n.layer_wg_b[il]?;
                    let plan = n.pad_m_plan(&self.tkn, t, 3072)?;
                    Some((n, plan, bids))
                });
                let npu_wv = self.npu.as_ref().and_then(|n| {
                    if !n.offload_wv {
                        return None;
                    }
                    let bids = n.layer_wv_b[il]?;
                    let plan = n.pad_m_plan(&self.tkn, t, 3072)?;
                    Some((n, plan, bids))
                });
                let npu_mqa_q = self.npu.as_ref().and_then(|n| {
                    if !n.offload_mqa_q {
                        return None;
                    }
                    let bids = n.layer_mqa_q_b[il]?;
                    let plan = n.pad_m_plan(&self.tkn, t, 3072)?;
                    Some((n, plan, bids))
                });

                // Prefill fast path (t >= 64): dequantize cur_q8 -> cur_bf16 once per layer so sibling
                // projections (wq/wk/wv/wg or mqa wq/wk/wv/idx_k) share one BF16 activation buffer!
                // Skipped when prefill_i8 is enabled or this layer's mixer runs on prefill_i4.
                let layer_mixer_i4 = match l.mixer {
                    MixerWeights::Gdp { .. } => self.opts.prefill_i4_scope.use_gdp(il),
                    MixerWeights::Mqa { .. } => self.opts.prefill_i4_scope.use_mqa(),
                };
                let cur_bf16 = if t >= 64 && !self.opts.prefill_i8 && !layer_mixer_i4 {
                    ck(
                        unsafe {
                            (self.tkn.dequant_q8_1_to_bf16)(
                                self.cur_q8.as_ptr(),
                                self.cur_bf16.as_mut_ptr(),
                                t as c_int,
                                n_embd as c_int,
                                s,
                            )
                        },
                        "tkn_dequant_q8_1_to_bf16 attn",
                    )?;
                    self.prof_mark(PF_B_HC_NORM);
                    Some(self.cur_bf16.as_ptr())
                } else {
                    None
                };

                let st_idx = self.layer_to_state_idx[il];
                match l.mixer {
                    MixerWeights::Gdp {
                        wq,
                        wk,
                        wv,
                        wo,
                        wg,
                        conv1d,
                        alpha,
                        beta,
                        ssm_a,
                        dt_b,
                        ssm_norm,
                    } => {
                        // Phase 1: overlap GDP wv (5 slices) on NPU behind GPU wq + wk + alpha + beta
                        // Supports both 1-pass (T <= 2048) and 2-pass (2048 < T <= 4096) overlap!
                        let mut npu_wv_active = false;
                        if let Some((npu, (t0_n, pad0, _t1_n, _pad1), bids)) = npu_wv {
                            let t0 = self.pf_prof.is_some().then(std::time::Instant::now);
                            let rc = unsafe {
                                (self.tkn.npu_submit_f32)(
                                    npu.ctx,
                                    self.cur.as_f32(),
                                    t0_n as c_int,
                                    pad0 as c_int,
                                    3072,
                                    1024,
                                    npu.a_3072,
                                    bids.as_ptr(),
                                    npu.c_wv.as_ptr(),
                                    5,
                                    s,
                                )
                            };
                            if let Some(t0) = t0 {
                                self.prof_host_npu(0, t0.elapsed().as_secs_f64() * 1000.0);
                                self.prof_mark(PF_B_NPU_SUB);
                            }
                            if rc == 0 {
                                npu_wv_active = true;
                            }
                        }
                        self.linear_prefill_role(
                            wq,
                            cur_bf16,
                            self.cur_q8.as_ptr(),
                            None,
                            self.q_raw.as_mut_f32(),
                            n_embd,
                            c_q,
                            t,
                            layer_mixer_i4,
                        )?;
                        self.linear_prefill_role(
                            wk,
                            cur_bf16,
                            self.cur_q8.as_ptr(),
                            None,
                            self.k_raw.as_mut_f32(),
                            n_embd,
                            c_k,
                            t,
                            layer_mixer_i4,
                        )?;
                        if !npu_wv_active {
                            self.linear_prefill_role(
                                wv,
                                cur_bf16,
                                self.cur_q8.as_ptr(),
                                None,
                                self.v_raw.as_mut_f32(),
                                n_embd,
                                c_v,
                                t,
                                layer_mixer_i4,
                            )?;
                        } else if let Some((_npu, (t0_n, _pad0, t1_n, _pad1), _bids)) = npu_wv {
                            if t1_n > 0 {
                                // Hybrid T > 2048: GPU computes wv tail [t0_n..t] while NPU finishes [0..t0_n] (0ms stall!)
                                let q8_rb = (n_embd / 32) * 36;
                                let tail_q8 = unsafe {
                                    (self.cur_q8.as_ptr() as *const u8).add(t0_n * q8_rb)
                                        as *const c_void
                                };
                                let tail_bf = cur_bf16.map(|p| unsafe { p.add(t0_n * n_embd) });
                                self.linear_prefill_role(
                                    wv,
                                    tail_bf,
                                    tail_q8,
                                    None,
                                    unsafe { self.v_raw.as_mut_f32().add(t0_n * c_v) },
                                    n_embd,
                                    c_v,
                                    t1_n,
                                    layer_mixer_i4,
                                )?;
                            }
                        }
                        self.linear_q8(
                            alpha,
                            self.cur_q8.as_ptr(),
                            None,
                            self.alpha_raw.as_mut_f32(),
                            n_embd,
                            h,
                            t,
                        )?;
                        self.linear_q8(
                            beta,
                            self.cur_q8.as_ptr(),
                            None,
                            self.beta_raw.as_mut_f32(),
                            n_embd,
                            r * h,
                            t,
                        )?;
                        self.prof_mark(PF_B_DENSE_GDP);
                        let mut ok_wv = false;
                        let mut wv_reusable_a = false;
                        if npu_wv_active {
                            if let Some((npu, (t0_n, pad0, _t1_n, _pad1), _bids)) = npu_wv {
                                let t0 = self.pf_prof.is_some().then(std::time::Instant::now);
                                let rc_w = unsafe { (self.tkn.npu_wait)(npu.ctx, s) };
                                if let Some(t0) = t0 {
                                    self.prof_host_npu(1, t0.elapsed().as_secs_f64() * 1000.0);
                                }
                                let t1 = self.pf_prof.is_some().then(std::time::Instant::now);
                                let rc_d = if rc_w == 0 {
                                    unsafe {
                                        (self.tkn.npu_decode_slices_f32)(
                                            npu.ctx,
                                            npu.c_wv.as_ptr(),
                                            5,
                                            pad0 as c_int,
                                            t0_n as c_int,
                                            1024,
                                            c_v as c_int,
                                            self.v_raw.as_mut_f32(),
                                            0,
                                            s,
                                        )
                                    }
                                } else {
                                    -1
                                };
                                if let Some(t1) = t1 {
                                    self.prof_host_npu(2, t1.elapsed().as_secs_f64() * 1000.0);
                                    self.prof_mark(PF_B_NPU_WAIT);
                                }
                                ok_wv = rc_d == 0;
                                // a_3072 holds [0..t0_n] for both T<=2048 and T>2048 -> wg half 0 reuses it!
                                wv_reusable_a = ok_wv;
                                if ok_wv {
                                    self.check_finite(
                                        self.v_raw.as_f32(),
                                        t * c_v,
                                        1000 + (il as i32) * 10 + 1,
                                    )?;
                                }
                            }
                            if !ok_wv {
                                self.linear_q8(
                                    wv,
                                    self.cur_q8.as_ptr(),
                                    None,
                                    self.v_raw.as_mut_f32(),
                                    n_embd,
                                    c_v,
                                    t,
                                )?;
                                self.prof_mark(PF_B_DENSE_GDP);
                            }
                        }

                        // Phase 2: overlap GDP wg (2 slices) on NPU behind low-power conv_silu + gdp_step!
                        // Reuses already-encoded a_3072 when 1-pass wv ran on NPU (zero activation re-encode!).
                        let mut npu_wg_active = false;
                        if let Some((npu, (t0_n, pad0, _t1_n, _pad1), bids)) = npu_wg {
                            let t0 = self.pf_prof.is_some().then(std::time::Instant::now);
                            let rc = if wv_reusable_a {
                                unsafe {
                                    (self.tkn.npu_submit_reuse_a)(
                                        npu.ctx,
                                        pad0 as c_int,
                                        3072,
                                        1024,
                                        npu.a_3072,
                                        bids.as_ptr(),
                                        npu.c_wg.as_ptr(),
                                        2,
                                        s,
                                    )
                                }
                            } else {
                                unsafe {
                                    (self.tkn.npu_submit_f32)(
                                        npu.ctx,
                                        self.cur.as_f32(),
                                        t0_n as c_int,
                                        pad0 as c_int,
                                        3072,
                                        1024,
                                        npu.a_3072,
                                        bids.as_ptr(),
                                        npu.c_wg.as_ptr(),
                                        2,
                                        s,
                                    )
                                }
                            };
                            if let Some(t0) = t0 {
                                self.prof_host_npu(0, t0.elapsed().as_secs_f64() * 1000.0);
                                self.prof_mark(PF_B_NPU_SUB);
                            }
                            if rc == 0 {
                                npu_wg_active = true;
                            }
                        }
                        if !npu_wg_active {
                            self.linear_prefill_role(
                                wg,
                                cur_bf16,
                                self.cur_q8.as_ptr(),
                                None,
                                self.gate_raw.as_mut_f32(),
                                n_embd,
                                hp.ssm_d_inner,
                                t,
                                layer_mixer_i4,
                            )?;
                            self.prof_mark(PF_B_DENSE_GDP);
                        }

                        let gs = &self.sessions[sess_idx].gdp[st_idx];
                        ck(
                            unsafe {
                                (self.tkn.gdp_conv_silu)(
                                    self.q_raw.as_f32(),
                                    self.k_raw.as_f32(),
                                    self.v_raw.as_f32(),
                                    gs.conv_state.as_mut_f32(),
                                    conv1d.as_f32(),
                                    self.q_mix.as_mut_f32(),
                                    self.k_mix.as_mut_f32(),
                                    self.v_mix.as_mut_f32(),
                                    t as c_int,
                                    c_q as c_int,
                                    c_k as c_int,
                                    c_v as c_int,
                                    s,
                                )
                            },
                            "tkn_gdp_conv_silu",
                        )?;
                        self.prof_mark(PF_B_GDP_CONV);
                        if npu_wg_active {
                            if let Some((npu, (t0_n, pad0, t1_n, pad1), bids)) = npu_wg {
                                if t1_n > 0 {
                                    // Decode half 0 wg -> gate_raw[0..t0_n] and submit half 1 behind gdp_step (~13ms)!
                                    let t0 = self.pf_prof.is_some().then(std::time::Instant::now);
                                    let rc_w = unsafe { (self.tkn.npu_wait)(npu.ctx, s) };
                                    if let Some(t0) = t0 {
                                        self.prof_host_npu(1, t0.elapsed().as_secs_f64() * 1000.0);
                                    }
                                    let t1 = self.pf_prof.is_some().then(std::time::Instant::now);
                                    let rc_d = if rc_w == 0 {
                                        unsafe {
                                            (self.tkn.npu_decode_slices_f32)(
                                                npu.ctx,
                                                npu.c_wg.as_ptr(),
                                                2,
                                                pad0 as c_int,
                                                t0_n as c_int,
                                                1024,
                                                hp.ssm_d_inner as c_int,
                                                self.gate_raw.as_mut_f32(),
                                                0,
                                                s,
                                            )
                                        }
                                    } else {
                                        -1
                                    };
                                    let rc_s1 = if rc_d == 0 {
                                        unsafe {
                                            (self.tkn.npu_submit_f32)(
                                                npu.ctx,
                                                self.cur.as_f32().add(t0_n * n_embd),
                                                t1_n as c_int,
                                                pad1 as c_int,
                                                3072,
                                                1024,
                                                npu.a_3072,
                                                bids.as_ptr(),
                                                npu.c_wg.as_ptr(),
                                                2,
                                                s,
                                            )
                                        }
                                    } else {
                                        rc_d
                                    };
                                    if let Some(t1) = t1 {
                                        self.prof_host_npu(2, t1.elapsed().as_secs_f64() * 1000.0);
                                        self.prof_mark(PF_B_NPU_WAIT);
                                    }
                                    if rc_s1 != 0 {
                                        npu_wg_active = false;
                                    }
                                }
                            }
                        }
                        ck(
                            unsafe {
                                (self.tkn.gdp_step)(
                                    self.q_mix.as_f32(),
                                    self.k_mix.as_f32(),
                                    self.v_mix.as_f32(),
                                    self.alpha_raw.as_f32(),
                                    self.beta_raw.as_f32(),
                                    ssm_a.as_f32(),
                                    dt_b.as_f32(),
                                    gs.ssm_state.as_mut_f32(),
                                    self.gdp_out.as_mut_f32(),
                                    t as c_int,
                                    h as c_int,
                                    d_k as c_int,
                                    d_v as c_int,
                                    r as c_int,
                                    1e-6f32,
                                    hp.ssm_decay_min,
                                    s,
                                )
                            },
                            "tkn_gdp_step",
                        )?;
                        self.prof_mark(PF_B_GDP_STEP);
                        if npu_wg_active {
                            let mut ok_wg = false;
                            if let Some((npu, (t0_n, pad0, t1_n, pad1), _bids)) = npu_wg {
                                let t0 = self.pf_prof.is_some().then(std::time::Instant::now);
                                let rc_w = unsafe { (self.tkn.npu_wait)(npu.ctx, s) };
                                if let Some(t0) = t0 {
                                    self.prof_host_npu(1, t0.elapsed().as_secs_f64() * 1000.0);
                                }
                                let t1 = self.pf_prof.is_some().then(std::time::Instant::now);
                                let (dec_t, dec_pad, dec_off) = if t1_n > 0 {
                                    (t1_n, pad1, t0_n * hp.ssm_d_inner)
                                } else {
                                    (t0_n, pad0, 0)
                                };
                                let rc_d = if rc_w == 0 {
                                    unsafe {
                                        (self.tkn.npu_decode_slices_f32)(
                                            npu.ctx,
                                            npu.c_wg.as_ptr(),
                                            2,
                                            dec_pad as c_int,
                                            dec_t as c_int,
                                            1024,
                                            hp.ssm_d_inner as c_int,
                                            self.gate_raw.as_mut_f32().add(dec_off),
                                            0,
                                            s,
                                        )
                                    }
                                } else {
                                    -1
                                };
                                if let Some(t1) = t1 {
                                    self.prof_host_npu(2, t1.elapsed().as_secs_f64() * 1000.0);
                                    self.prof_mark(PF_B_NPU_WAIT);
                                }
                                ok_wg = rc_d == 0;
                                if ok_wg {
                                    self.check_finite(
                                        self.gate_raw.as_f32(),
                                        t * hp.ssm_d_inner,
                                        1000 + (il as i32) * 10 + 2,
                                    )?;
                                }
                            }
                            if !ok_wg {
                                self.linear_q8(
                                    wg,
                                    self.cur_q8.as_ptr(),
                                    None,
                                    self.gate_raw.as_mut_f32(),
                                    n_embd,
                                    hp.ssm_d_inner,
                                    t,
                                )?;
                                self.prof_mark(PF_B_DENSE_GDP);
                            }
                        }
                        ck(
                            unsafe {
                                (self.tkn.gdp_gate_norm_q8)(
                                    self.gdp_out.as_f32(),
                                    self.gate_raw.as_f32(),
                                    ssm_norm.as_f32(),
                                    self.act_q8.as_mut_ptr(),
                                    t as c_int,
                                    h as c_int,
                                    d_v as c_int,
                                    hp.rms_eps,
                                    s,
                                )
                            },
                            "tkn_gdp_gate_norm_q8",
                        )?;
                        self.prof_mark(PF_B_GDP_STEP);
                        self.linear_prefill_role(
                            wo,
                            None,
                            self.act_q8.as_ptr(),
                            None,
                            self.upd.as_mut_f32(),
                            hp.ssm_d_inner,
                            n_embd,
                            t,
                            layer_mixer_i4,
                        )?;
                        self.prof_mark(PF_B_DENSE_GDP);
                    }
                    MixerWeights::Mqa {
                        wq,
                        wk,
                        wv,
                        wo,
                        idx_q_norm,
                        idx_q_norm_b,
                        idx_k_norm,
                        idx_k_norm_b,
                        idx_q_b,
                        idx_k,
                        idx_proj,
                    } => {
                        let mut npu_mqa_q_active = false;
                        if let Some((npu, (t0_n, pad0, _t1_n, _pad1), bids)) = npu_mqa_q {
                            let t0 = self.pf_prof.is_some().then(std::time::Instant::now);
                            let rc = unsafe {
                                (self.tkn.npu_submit_f32)(
                                    npu.ctx,
                                    self.cur.as_f32(),
                                    t0_n as c_int,
                                    pad0 as c_int,
                                    3072,
                                    1024,
                                    npu.a_3072,
                                    bids.as_ptr(),
                                    npu.c_up_shexp.as_ptr(),
                                    4,
                                    s,
                                )
                            };
                            if let Some(t0) = t0 {
                                self.prof_host_npu(0, t0.elapsed().as_secs_f64() * 1000.0);
                                self.prof_mark(PF_B_NPU_SUB);
                            }
                            if rc == 0 {
                                npu_mqa_q_active = true;
                            }
                        }
                        if !npu_mqa_q_active {
                            self.linear_prefill_role(
                                wq,
                                cur_bf16,
                                self.cur_q8.as_ptr(),
                                Some(self.cur.as_f32()),
                                self.mqa_q.as_mut_f32(),
                                n_embd,
                                q_dim,
                                t,
                                layer_mixer_i4,
                            )?;
                        }
                        self.linear_prefill_role(
                            wk,
                            cur_bf16,
                            self.cur_q8.as_ptr(),
                            Some(self.cur.as_f32()),
                            self.mqa_k.as_mut_f32(),
                            n_embd,
                            hp.head_dim,
                            t,
                            layer_mixer_i4,
                        )?;
                        self.linear_prefill_role(
                            wv,
                            cur_bf16,
                            self.cur_q8.as_ptr(),
                            Some(self.cur.as_f32()),
                            self.mqa_v.as_mut_f32(),
                            n_embd,
                            hp.head_dim,
                            t,
                            layer_mixer_i4,
                        )?;
                        self.prof_mark(PF_B_DENSE_MQA);

                        let ms = &self.sessions[sess_idx].mqa[st_idx];
                        ck(
                            unsafe {
                                (self.tkn.kv_store_fmt)(
                                    self.mqa_k.as_f32(),
                                    self.mqa_v.as_f32(),
                                    ms.k_cache.as_mut_ptr(),
                                    ms.v_cache.as_mut_ptr(),
                                    pos0 as c_int,
                                    t as c_int,
                                    1,
                                    hp.head_dim as c_int,
                                    self.kvf(),
                                    s,
                                )
                            },
                            "tkn_kv_store_f16",
                        )?;
                        self.linear_bf16_or_q8(
                            idx_k,
                            cur_bf16,
                            self.cur_q8.as_ptr(),
                            Some(self.cur.as_f32()),
                            self.idx_k_buf.as_mut_f32(),
                            n_embd,
                            hp.idx_dim,
                            t,
                        )?;
                        ck(
                            unsafe {
                                (self.tkn.idx_store_f16)(
                                    self.idx_k_buf.as_f32(),
                                    idx_k_norm.as_f32(),
                                    idx_k_norm_b.as_f32(),
                                    hp.norm_eps,
                                    ms.k_idx_cache.as_mut_ptr(),
                                    pos0 as c_int,
                                    t as c_int,
                                    hp.idx_dim as c_int,
                                    s,
                                )
                            },
                            "tkn_idx_store_f16",
                        )?;

                        let attn_scale = 1.0f32 / (hp.head_dim as f32).sqrt();
                        // Split exact dense prefix (pos < idx_topk, <= 2048 causal keys -> 0 indexer work)
                        // from sparse DSA suffix (pos >= idx_topk). For T=4096 at pos0=0, saves half of DSA!
                        let t_dense = if pos0 < hp.idx_topk {
                            (hp.idx_topk - pos0).min(t)
                        } else {
                            0
                        };
                        let t_sparse = t - t_dense;
                        let mut npu_mqa_q_half1_submitted = false;
                        if t_sparse > 0 {
                            // If 2-pass NPU mqa_q is active, decode half 0 now and overlap half 1 behind DSA indexer!
                            if npu_mqa_q_active {
                                if let Some((npu, (t0_n, pad0, t1_n, pad1), bids)) = npu_mqa_q {
                                    if t1_n > 0 {
                                        let t0 =
                                            self.pf_prof.is_some().then(std::time::Instant::now);
                                        let rc_w = unsafe { (self.tkn.npu_wait)(npu.ctx, s) };
                                        if let Some(t0) = t0 {
                                            self.prof_host_npu(
                                                1,
                                                t0.elapsed().as_secs_f64() * 1000.0,
                                            );
                                        }
                                        let t1 =
                                            self.pf_prof.is_some().then(std::time::Instant::now);
                                        let rc_d = if rc_w == 0 {
                                            unsafe {
                                                (self.tkn.npu_decode_slices_f32)(
                                                    npu.ctx,
                                                    npu.c_up_shexp.as_ptr(),
                                                    4,
                                                    pad0 as c_int,
                                                    t0_n as c_int,
                                                    1024,
                                                    q_dim as c_int,
                                                    self.mqa_q.as_mut_f32(),
                                                    0,
                                                    s,
                                                )
                                            }
                                        } else {
                                            -1
                                        };
                                        let rc_s1 = if rc_d == 0 {
                                            unsafe {
                                                (self.tkn.npu_submit_f32)(
                                                    npu.ctx,
                                                    self.cur.as_f32().add(t0_n * n_embd),
                                                    t1_n as c_int,
                                                    pad1 as c_int,
                                                    3072,
                                                    1024,
                                                    npu.a_3072,
                                                    bids.as_ptr(),
                                                    npu.c_up_shexp.as_ptr(),
                                                    4,
                                                    s,
                                                )
                                            }
                                        } else {
                                            rc_d
                                        };
                                        if let Some(t1) = t1 {
                                            self.prof_host_npu(
                                                2,
                                                t1.elapsed().as_secs_f64() * 1000.0,
                                            );
                                            self.prof_mark(PF_B_NPU_WAIT);
                                        }
                                        if rc_s1 == 0 {
                                            npu_mqa_q_half1_submitted = true;
                                        } else {
                                            npu_mqa_q_active = false;
                                        }
                                    }
                                }
                            }
                            let cur_sp = unsafe { self.cur.as_f32().add(t_dense * n_embd) };
                            ck(
                                unsafe {
                                    (self.tkn.layer_norm)(
                                        cur_sp,
                                        idx_q_norm.as_f32(),
                                        idx_q_norm_b.as_f32(),
                                        self.upd.as_mut_f32(),
                                        t_sparse as c_int,
                                        n_embd as c_int,
                                        hp.norm_eps,
                                        s,
                                    )
                                },
                                "tkn_layer_norm idx_q",
                            )?;
                            self.linear(
                                idx_q_b,
                                self.upd.as_f32(),
                                self.idx_q_buf.as_mut_f32(),
                                n_embd,
                                hp.idx_heads * hp.idx_dim,
                                t_sparse,
                            )?;
                            self.linear(
                                idx_proj,
                                cur_sp,
                                self.idx_w_buf.as_mut_f32(),
                                n_embd,
                                hp.idx_heads,
                                t_sparse,
                            )?;
                            let w_scale = 1.0f32 / ((hp.idx_heads * hp.idx_dim) as f32).sqrt();
                            let scores_cap_elems = self.idx_scores.bytes() / 4;
                            let n_kv_max = (pos0 + t).max(1);
                            let cap_sub = (scores_cap_elems / n_kv_max).max(1);
                            // Keep idx_scores working set L2-resident (~8 MB = 2M floats) while staying >= 64
                            // so k_idx_scores_wmma_q64 always fires (even at --max-context 262144!).
                            let l2_sub = ((2 * 1024 * 1024) / n_kv_max).max(64);
                            let max_sub = l2_sub.min(cap_sub).max(1);
                            let mut off = 0usize;
                            while off < t_sparse {
                                let sub = (t_sparse - off).min(max_sub);
                                let sub_pos0 = pos0 + t_dense + off;
                                let sub_n_kv = sub_pos0 + sub;
                                ck(
                                    unsafe {
                                        (self.tkn.idx_scores)(
                                            self.idx_q_buf
                                                .as_f32()
                                                .add(off * hp.idx_heads * hp.idx_dim),
                                            ms.k_idx_cache.as_ptr(),
                                            self.idx_w_buf.as_f32().add(off * hp.idx_heads),
                                            self.idx_scores.as_mut_f32(),
                                            sub_pos0 as c_int,
                                            sub as c_int,
                                            hp.idx_heads as c_int,
                                            hp.idx_dim as c_int,
                                            w_scale,
                                            s,
                                        )
                                    },
                                    "tkn_idx_scores",
                                )?;
                                ck(
                                    unsafe {
                                        (self.tkn.idx_topk)(
                                            self.idx_scores.as_f32(),
                                            self.idx_topk.as_mut_i32().add(off * hp.idx_topk),
                                            sub_pos0 as c_int,
                                            sub as c_int,
                                            sub_n_kv as c_int,
                                            hp.idx_topk as c_int,
                                            s,
                                        )
                                    },
                                    "tkn_idx_topk",
                                )?;
                                off += sub;
                            }
                        }
                        self.prof_mark(PF_B_MQA_ATTN);
                        if npu_mqa_q_active {
                            let mut ok_q = false;
                            if let Some((npu, (t0_n, pad0, t1_n, pad1), bids)) = npu_mqa_q {
                                if t1_n > 0 && !npu_mqa_q_half1_submitted {
                                    let t0 = self.pf_prof.is_some().then(std::time::Instant::now);
                                    let rc_w0 = unsafe { (self.tkn.npu_wait)(npu.ctx, s) };
                                    if let Some(t0) = t0 {
                                        self.prof_host_npu(1, t0.elapsed().as_secs_f64() * 1000.0);
                                    }
                                    let t1 = self.pf_prof.is_some().then(std::time::Instant::now);
                                    let rc_d0 = if rc_w0 == 0 {
                                        unsafe {
                                            (self.tkn.npu_decode_slices_f32)(
                                                npu.ctx,
                                                npu.c_up_shexp.as_ptr(),
                                                4,
                                                pad0 as c_int,
                                                t0_n as c_int,
                                                1024,
                                                q_dim as c_int,
                                                self.mqa_q.as_mut_f32(),
                                                0,
                                                s,
                                            )
                                        }
                                    } else {
                                        -1
                                    };
                                    let rc_s1 = if rc_d0 == 0 {
                                        unsafe {
                                            (self.tkn.npu_submit_f32)(
                                                npu.ctx,
                                                self.cur.as_f32().add(t0_n * n_embd),
                                                t1_n as c_int,
                                                pad1 as c_int,
                                                3072,
                                                1024,
                                                npu.a_3072,
                                                bids.as_ptr(),
                                                npu.c_up_shexp.as_ptr(),
                                                4,
                                                s,
                                            )
                                        }
                                    } else {
                                        rc_d0
                                    };
                                    if let Some(t1) = t1 {
                                        self.prof_host_npu(2, t1.elapsed().as_secs_f64() * 1000.0);
                                        self.prof_mark(PF_B_NPU_WAIT);
                                    }
                                    npu_mqa_q_half1_submitted = rc_s1 == 0;
                                }
                                if t1_n == 0 || npu_mqa_q_half1_submitted {
                                    let t0 = self.pf_prof.is_some().then(std::time::Instant::now);
                                    let rc_w = unsafe { (self.tkn.npu_wait)(npu.ctx, s) };
                                    if let Some(t0) = t0 {
                                        self.prof_host_npu(1, t0.elapsed().as_secs_f64() * 1000.0);
                                    }
                                    let t1 = self.pf_prof.is_some().then(std::time::Instant::now);
                                    let (dec_t, dec_pad, dec_off) = if t1_n > 0 {
                                        (t1_n, pad1, t0_n * q_dim)
                                    } else {
                                        (t0_n, pad0, 0)
                                    };
                                    let rc_d = if rc_w == 0 {
                                        unsafe {
                                            (self.tkn.npu_decode_slices_f32)(
                                                npu.ctx,
                                                npu.c_up_shexp.as_ptr(),
                                                4,
                                                dec_pad as c_int,
                                                dec_t as c_int,
                                                1024,
                                                q_dim as c_int,
                                                self.mqa_q.as_mut_f32().add(dec_off),
                                                0,
                                                s,
                                            )
                                        }
                                    } else {
                                        -1
                                    };
                                    if let Some(t1) = t1 {
                                        self.prof_host_npu(2, t1.elapsed().as_secs_f64() * 1000.0);
                                        self.prof_mark(PF_B_NPU_WAIT);
                                    }
                                    ok_q = rc_d == 0;
                                    if ok_q {
                                        self.check_finite(
                                            self.mqa_q.as_f32(),
                                            t * q_dim,
                                            1000 + (il as i32) * 10 + 3,
                                        )?;
                                    }
                                }
                            }
                            if !ok_q {
                                self.linear_q8(
                                    wq,
                                    self.cur_q8.as_ptr(),
                                    Some(self.cur.as_f32()),
                                    self.mqa_q.as_mut_f32(),
                                    n_embd,
                                    q_dim,
                                    t,
                                )?;
                                self.prof_mark(PF_B_DENSE_MQA);
                            }
                        }
                        if t_dense > 0 {
                            ck(
                                unsafe {
                                    (self.tkn.mqa_attn_fmt)(
                                        self.mqa_q.as_f32(),
                                        ms.k_cache.as_ptr(),
                                        ms.v_cache.as_ptr(),
                                        ptr::null(),
                                        0,
                                        self.mqa_out.as_mut_f32(),
                                        pos0 as c_int,
                                        t_dense as c_int,
                                        hp.n_head as c_int,
                                        1,
                                        hp.head_dim as c_int,
                                        attn_scale,
                                        self.kvf(),
                                        s,
                                    )
                                },
                                "tkn_mqa_attn dense",
                            )?;
                        }
                        if t_sparse > 0 {
                            ck(
                                unsafe {
                                    (self.tkn.mqa_attn_fmt)(
                                        self.mqa_q.as_f32().add(t_dense * q_dim),
                                        ms.k_cache.as_ptr(),
                                        ms.v_cache.as_ptr(),
                                        self.idx_topk.as_i32(),
                                        hp.idx_topk as c_int,
                                        self.mqa_out.as_mut_f32().add(t_dense * q_dim),
                                        (pos0 + t_dense) as c_int,
                                        t_sparse as c_int,
                                        hp.n_head as c_int,
                                        1,
                                        hp.head_dim as c_int,
                                        attn_scale,
                                        self.kvf(),
                                        s,
                                    )
                                },
                                "tkn_mqa_attn sparse",
                            )?;
                        }
                        ck(
                            unsafe {
                                (self.tkn.quantize_q8_1)(
                                    self.mqa_out.as_f32(),
                                    self.act_q8.as_mut_ptr(),
                                    t as c_int,
                                    q_dim as c_int,
                                    s,
                                )
                            },
                            "tkn_quantize_q8_1 mqa_out",
                        )?;
                        self.prof_mark(PF_B_MQA_ATTN);
                        self.linear_prefill_role(
                            wo,
                            None,
                            self.act_q8.as_ptr(),
                            Some(self.mqa_out.as_f32()),
                            self.upd.as_mut_f32(),
                            q_dim,
                            n_embd,
                            t,
                            layer_mixer_i4,
                        )?;
                        self.prof_mark(PF_B_DENSE_MQA);
                    }
                }

                self.check_finite(self.upd.as_f32(), t * n_embd, 1000 + (il as i32) * 10 + 5)?;
                let next_il = if do_yield {
                    None
                } else {
                    (il + 1 < hp.n_layer).then_some(il + 1)
                };
                self.finish_attn_and_run_ffn_next(il, t, next_il)?;
                self.tap_dflash_layer(il, t, true)?;
                self.check_finite(
                    self.streams.as_f32(),
                    t * hc * n_embd,
                    1000 + (il as i32) * 10 + 6,
                )?;
            }
            if do_yield {
                let save_bytes = t.min(MAX_VERIFY_ROWS) * hc * n_embd * 4;
                let save_ptr = self.yield_streams_save.as_ref().unwrap().as_mut_ptr();
                ckh(
                    unsafe {
                        hip_sys::hipMemcpyAsync(
                            save_ptr,
                            self.streams.as_ptr(),
                            save_bytes,
                            hip_sys::hipMemcpyKind::hipMemcpyDeviceToDevice,
                            self.stream,
                        )
                    },
                    "yield save streams prefix",
                )?;
                unsafe {
                    let _ = hip_sys::hipEventRecord(self.yield_ev_end, self.stream);
                }
                let timer = NemoYieldGpuTimer {
                    ev_start: self.yield_ev_start,
                    ev_end: self.yield_ev_end,
                    ev_dec: self.yield_ev_dec,
                    stream: self.stream,
                };
                let (pf_ms, keep_yielding) = on_yield(self, &timer)?;
                self.active_session = sess_idx;
                let save_ptr = self.yield_streams_save.as_ref().unwrap().as_ptr();
                ckh(
                    unsafe {
                        hip_sys::hipMemcpyAsync(
                            self.streams.as_mut_ptr(),
                            save_ptr,
                            save_bytes,
                            hip_sys::hipMemcpyKind::hipMemcpyDeviceToDevice,
                            self.stream,
                        )
                    },
                    "yield restore streams prefix",
                )?;
                self.hc_commit_and_read_layer(None, Some(il + 1), t)?;
                yield_sess.record_yield(yield_planner, il, hp.n_layer, pf_ms);
                if !keep_yielding {
                    yield_sess = talus_sched::ChunkYieldSession::disabled();
                } else {
                    unsafe {
                        let _ = hip_sys::hipEventRecord(self.yield_ev_start, self.stream);
                    }
                }
            }
        }
        let yields_done = yield_sess.yields_done();
        let unyielded_tail_ms = if yields_done > 0 {
            let rem_layers = yield_sess.remaining_layers_after_last_yield(hp.n_layer);
            let ema = yield_planner.ema_ms_per_layer();
            Some(if ema > 0.0 {
                (rem_layers as f64) * ema
            } else {
                0.0
            })
        } else {
            None
        };
        self.check_finite(self.streams.as_f32(), t * hc * n_embd, 9000)?;
        if let Some(ref mut df) = self.dflash {
            df.observe_tokens(sess_idx, tokens);
            df.inject_prefill(sess_idx, pos0, t, self.stream)?;
        }

        let sess = &mut self.sessions[sess_idx];
        sess.pos += t;
        sess.live_tokens.extend_from_slice(tokens);

        if self.mtp.is_some() && !skip_mtp {
            // Compute all T normalized trunk hidden states for MTP catch-up prefill + pending_h!
            ck(
                unsafe {
                    (self.tkn.hc_read_norm)(
                        self.streams.as_f32(),
                        self.weights.hc_head_read.as_f32(),
                        self.weights.output_norm.as_f32(),
                        self.h_trunk_buf.as_mut_f32(),
                        t as c_int,
                        hc as c_int,
                        n_embd as c_int,
                        hp.rms_eps,
                        s,
                    )
                },
                "tkn_hc_read_norm all_h",
            )?;
            // Assemble shifted h_in: row 0 = pending_h (zeros at pos0==0), rows 1..t-1 = h_trunk[0..t-2]
            let row_bytes = n_embd * 4;
            ckh(
                unsafe {
                    hip_sys::hipMemcpyAsync(
                        self.mtp_h_in.as_mut_ptr(),
                        self.sessions[sess_idx].mtp_pending_h.as_ptr(),
                        row_bytes,
                        hip_sys::hipMemcpyKind::hipMemcpyDeviceToDevice,
                        self.stream,
                    )
                },
                "mtp h_in[0] = pending_h",
            )?;
            if t > 1 {
                ckh(
                    unsafe {
                        hip_sys::hipMemcpyAsync(
                            self.mtp_h_in.as_mut_f32().add(n_embd) as *mut c_void,
                            self.h_trunk_buf.as_ptr(),
                            (t - 1) * row_bytes,
                            hip_sys::hipMemcpyKind::hipMemcpyDeviceToDevice,
                            self.stream,
                        )
                    },
                    "mtp h_in[1..t]",
                )?;
            }
            // Save h_trunk[t-1] as new pending_h for next chunk / draft step 0
            ckh(
                unsafe {
                    hip_sys::hipMemcpyAsync(
                        self.sessions[sess_idx].mtp_pending_h.as_mut_ptr(),
                        self.h_trunk_buf.as_f32().add((t - 1) * n_embd) as *const c_void,
                        row_bytes,
                        hip_sys::hipMemcpyKind::hipMemcpyDeviceToDevice,
                        self.stream,
                    )
                },
                "mtp pending_h = h_trunk[t-1]",
            )?;
            // Run 1-layer MTP catch-up on relative MTP KV positions mtp_pos0..mtp_pos0+t-1
            let mtp_pos0 = pos0.saturating_sub(self.sessions[sess_idx].mtp_kv_start);
            let mut mvcur = self.mtp_vision_cursor;
            self.run_mtp_segments(
                &[(sess_idx, mtp_pos0, t)],
                Some(tokens),
                Some(&mut mvcur),
                self.mtp_h_in.as_f32(),
                false,
            )?;
            self.mtp_vision_cursor = mvcur;

            if compute_logits {
                let last_h = unsafe { self.h_trunk_buf.as_f32().add((t - 1) * n_embd) };
                ck(
                    unsafe {
                        (self.tkn.linear)(
                            ptr::null_mut(),
                            self.weights.output.qtype as c_int,
                            self.weights.output.ptr,
                            last_h,
                            self.logits_d.as_mut_f32(),
                            n_embd as c_int,
                            hp.n_vocab as c_int,
                            1,
                            ptr::null_mut(),
                            s,
                        )
                    },
                    "tkn_linear lm_head",
                )?;
            }
        } else if self.mtp.is_some() && skip_mtp {
            // Skipped early-chunk MTP prefill (--mtp-window): keep pending_h & mtp_vision_cursor
            // exact for the trailing chunk(s) and shift mtp_kv_start to new sess.pos.
            let last_streams = unsafe { self.streams.as_f32().add((t - 1) * hc * n_embd) };
            ck(
                unsafe {
                    (self.tkn.hc_read_norm)(
                        last_streams,
                        self.weights.hc_head_read.as_f32(),
                        self.weights.output_norm.as_f32(),
                        self.sessions[sess_idx].mtp_pending_h.as_mut_f32(),
                        1,
                        hc as c_int,
                        n_embd as c_int,
                        hp.rms_eps,
                        s,
                    )
                },
                "tkn_hc_read_norm skip_mtp pending_h",
            )?;
            let n_img_skipped = tokens.iter().filter(|&&id| id == IMG_TOK).count();
            self.mtp_vision_cursor += n_img_skipped;
            self.sessions[sess_idx].mtp_kv_start = pos0 + t;
            if compute_logits {
                let last_h = self.sessions[sess_idx].mtp_pending_h.as_f32();
                ck(
                    unsafe {
                        (self.tkn.linear)(
                            ptr::null_mut(),
                            self.weights.output.qtype as c_int,
                            self.weights.output.ptr,
                            last_h,
                            self.logits_d.as_mut_f32(),
                            n_embd as c_int,
                            hp.n_vocab as c_int,
                            1,
                            ptr::null_mut(),
                            s,
                        )
                    },
                    "tkn_linear lm_head skip_mtp",
                )?;
            }
        } else if compute_logits {
            let last_streams = unsafe { self.streams.as_f32().add((t - 1) * hc * n_embd) };
            ck(
                unsafe {
                    (self.tkn.hc_read_norm_q8)(
                        last_streams,
                        self.weights.hc_head_read.as_f32(),
                        self.weights.output_norm.as_f32(),
                        self.sessions[sess_idx].mtp_pending_h.as_mut_f32(),
                        self.cur_q8.as_mut_ptr(),
                        1,
                        hc as c_int,
                        n_embd as c_int,
                        hp.rms_eps,
                        s,
                    )
                },
                "tkn_hc_read_norm_q8 head",
            )?;
            self.linear_q8(
                self.weights.output,
                self.cur_q8.as_ptr(),
                None,
                self.logits_d.as_mut_f32(),
                n_embd,
                hp.n_vocab,
                1,
            )?;
        }
        if compute_logits {
            self.check_finite(self.logits_d.as_f32(), hp.n_vocab, 9001)?;
        }
        self.prof_mark(PF_B_MTP_TAIL);
        self.prof_finish(t, pos0);

        Ok(NemoPrefillOutcome {
            yields: yields_done,
            unyielded_tail_ms,
        })
    }

    /// Drafts `depth` (`1..=3`) greedy MTP tokens in parallel across `B = slots.len()` sessions.
    /// Each slot `bi` starts from `(seeds[bi], sessions[slots[bi]].mtp_pending_h)` at `pos = sessions[slots[bi]].pos`.
    pub fn mtp_draft_batch(
        &mut self,
        slots: &[usize],
        seeds: &[i32],
        depth: usize,
    ) -> Result<Vec<Vec<i32>>> {
        let b = slots.len();
        if b == 0 || depth == 0 || self.mtp.is_none() {
            return Ok(vec![Vec::new(); b]);
        }
        if b != seeds.len() || b > MAX_BATCH_SLOTS {
            return Err(CoreError::InvalidArgument {
                reason: format!("nemochonk mtp_draft_batch: invalid shape b={b}"),
            });
        }
        let mut requests = Vec::with_capacity(slots.len());
        for &si in slots {
            requests.push((si, self.sessions[si].pos + depth + 1));
        }
        self.ensure_kv_capacities(&requests)?;

        let n_embd = self.weights.hp.n_embd;
        let row_bytes = n_embd * 4;
        // Initialize mtp_h_in[0..b] from each slot's pending_h
        for (bi, &si) in slots.iter().enumerate() {
            ckh(
                unsafe {
                    hip_sys::hipMemcpyAsync(
                        self.mtp_h_in.as_mut_f32().add(bi * n_embd) as *mut c_void,
                        self.sessions[si].mtp_pending_h.as_ptr(),
                        row_bytes,
                        hip_sys::hipMemcpyKind::hipMemcpyDeviceToDevice,
                        self.stream,
                    )
                },
                "mtp draft h_in init",
            )?;
        }

        let mut cur_toks: Vec<i32> = seeds.to_vec();
        let mut drafts: Vec<Vec<i32>> = vec![Vec::with_capacity(depth); b];
        let has_en_map = !self.draft_to_target.is_empty();
        let draft_vocab = self.mtp_draft_vocab_len();
        let min_p = self.opts.spec_min_p;

        for step in 0..depth {
            let positions: Vec<usize> = slots
                .iter()
                .map(|&si| {
                    self.sessions[si]
                        .pos
                        .saturating_sub(self.sessions[si].mtp_kv_start)
                        + step
                })
                .collect();
            let can_graph = self.graphs_allowed();
            let want_prob = min_p > 0.0 && step + 1 < depth;
            // Ping-pong mtp_h_in <-> mtp_h_out across steps (zero inter-step D2D copies!).
            let swap_io = (step & 1) == 1;

            if can_graph {
                self.launch_or_capture_mtp_step_graph(
                    slots,
                    &cur_toks,
                    &positions,
                    draft_vocab,
                    want_prob,
                    swap_io,
                )?;
                let mut next_ids = vec![0i32; b];
                ckh(
                    unsafe {
                        hip_sys::hipMemcpyAsync(
                            next_ids.as_mut_ptr() as *mut c_void,
                            self.argmax_d.as_ptr(),
                            b * 4,
                            hip_sys::hipMemcpyKind::hipMemcpyDeviceToHost,
                            self.stream,
                        )
                    },
                    "hipMemcpyAsync mtp graph ids",
                )?;
                let mut probs = vec![0.0f32; if want_prob { b } else { 0 }];
                if want_prob {
                    ckh(
                        unsafe {
                            hip_sys::hipMemcpyAsync(
                                probs.as_mut_ptr() as *mut c_void,
                                self.argmax_prob_d.as_ptr(),
                                b * 4,
                                hip_sys::hipMemcpyKind::hipMemcpyDeviceToHost,
                                self.stream,
                            )
                        },
                        "hipMemcpyAsync mtp graph probs",
                    )?;
                }
                ckh(
                    unsafe { hip_sys::hipStreamSynchronize(self.stream) },
                    "hipStreamSynchronize mtp graph",
                )?;
                if has_en_map {
                    for id in &mut next_ids {
                        *id = self.draft_to_target[*id as usize];
                    }
                }
                for bi in 0..b {
                    drafts[bi].push(next_ids[bi]);
                }
                if want_prob && probs.iter().all(|&p| p < min_p) {
                    break;
                }
                cur_toks = next_ids;
            } else {
                ckh(
                    unsafe {
                        hip_sys::hipMemcpyAsync(
                            self.tok_d.as_mut_ptr(),
                            cur_toks.as_ptr() as *const c_void,
                            b * 4,
                            hip_sys::hipMemcpyKind::hipMemcpyHostToDevice,
                            self.stream,
                        )
                    },
                    "mtp draft tokens",
                )?;
                let segs: Vec<(usize, usize, usize)> = slots
                    .iter()
                    .zip(positions.iter())
                    .map(|(&si, &p)| (si, p, 1))
                    .collect();
                let (h_in_p, h_out_p) = if swap_io {
                    (self.mtp_h_out.as_f32(), self.mtp_h_in.as_mut_f32())
                } else {
                    (self.mtp_h_in.as_f32(), self.mtp_h_out.as_mut_f32())
                };
                self.run_mtp_segments_ex(&segs, None, None, h_in_p, h_out_p, true, None, 0)?;
                if want_prob {
                    let (mut next_ids, probs) = self.greedy_argmax_prob_batch(b, draft_vocab)?;
                    if has_en_map {
                        for id in &mut next_ids {
                            *id = self.draft_to_target[*id as usize];
                        }
                    }
                    for bi in 0..b {
                        drafts[bi].push(next_ids[bi]);
                    }
                    if probs.iter().all(|&p| p < min_p) {
                        break;
                    }
                    cur_toks = next_ids;
                } else {
                    let mut next_ids = self.greedy_argmax_batch_cols(b, draft_vocab)?;
                    if has_en_map {
                        for id in &mut next_ids {
                            *id = self.draft_to_target[*id as usize];
                        }
                    }
                    for bi in 0..b {
                        drafts[bi].push(next_ids[bi]);
                    }
                    cur_toks = next_ids;
                }
            }
        }
        Ok(drafts)
    }

    /// Launches (or captures once into `graph_cache`) a 1-token-per-slot MTP draft step
    /// including `argmax_prob_rows`/`argmax_rows` inside the HIP graph!
    fn launch_or_capture_mtp_step_graph(
        &mut self,
        slots: &[usize],
        tokens: &[i32],
        positions: &[usize],
        draft_vocab: usize,
        want_prob: bool,
        swap_io: bool,
    ) -> Result<()> {
        let b = slots.len();
        let idx_topk = self.weights.hp.idx_topk;
        let mut wlens = [1usize; MAX_BATCH_SLOTS];
        let mut pos_i32 = [0i32; MAX_BATCH_SLOTS];
        let mut sparse_mask = 0u8;
        for bi in 0..b {
            wlens[bi] = 1;
            pos_i32[bi] = positions[bi] as i32;
            if positions[bi] + 1 > idx_topk {
                sparse_mask |= 1u8 << bi;
            }
        }
        let kind: u8 = match (want_prob, swap_io) {
            (true, false) => 3,
            (false, false) => 4,
            (true, true) => 5,
            (false, true) => 6,
        };
        let key = GraphKey::new(kind, sparse_mask, &wlens[..b]);

        self.upload_slot_views(slots, positions, &self.mtp_slot_view_d)?;
        ckh(
            unsafe {
                hip_sys::hipMemcpyAsync(
                    self.tok_d.as_mut_ptr(),
                    tokens.as_ptr() as *const c_void,
                    b * 4,
                    hip_sys::hipMemcpyKind::hipMemcpyHostToDevice,
                    self.stream,
                )
            },
            "hipMemcpyAsync mtp graph tokens",
        )?;
        ckh(
            unsafe {
                hip_sys::hipMemcpyAsync(
                    self.pos_d.as_mut_ptr(),
                    pos_i32.as_ptr() as *const c_void,
                    b * 4,
                    hip_sys::hipMemcpyKind::hipMemcpyHostToDevice,
                    self.stream,
                )
            },
            "hipMemcpyAsync mtp graph pos",
        )?;

        if let Some(&exec) = self.graph_cache.get(&key) {
            return ckh(
                unsafe { hip_sys::hipGraphLaunch(exec, self.stream) },
                "hipGraphLaunch mtp",
            );
        }

        let hp = &self.weights.hp;
        ck(
            unsafe {
                (self.tkn.graph_prepare)(
                    (self.max_chunk.max(MAX_VERIFY_ROWS) * hp.n_expert_used) as c_int,
                    (MAX_VERIFY_ROWS * hp.n_head) as c_int,
                )
            },
            "tkn_graph_prepare mtp",
        )?;
        ckh(
            unsafe { hip_sys::hipStreamSynchronize(self.stream) },
            "hipStreamSynchronize pre-capture mtp",
        )?;
        ckh(
            unsafe {
                hip_sys::hipStreamBeginCapture(
                    self.stream,
                    hip_sys::hipStreamCaptureMode::hipStreamCaptureModeThreadLocal,
                )
            },
            "hipStreamBeginCapture mtp",
        )?;
        let segs: Vec<(usize, usize, usize)> = slots.iter().map(|&si| (si, 0, 1)).collect();
        let (h_in_p, h_out_p) = if swap_io {
            (self.mtp_h_out.as_f32(), self.mtp_h_in.as_mut_f32())
        } else {
            (self.mtp_h_in.as_f32(), self.mtp_h_out.as_mut_f32())
        };
        let body_res = self
            .run_mtp_segments_ex(
                &segs,
                None,
                None,
                h_in_p,
                h_out_p,
                true,
                Some(self.pos_d.as_i32()),
                sparse_mask,
            )
            .and_then(|()| {
                if want_prob {
                    ck(
                        unsafe {
                            (self.tkn.argmax_prob_rows)(
                                self.logits_d.as_f32(),
                                draft_vocab as c_int,
                                b as c_int,
                                draft_vocab as c_int,
                                self.argmax_d.as_mut_i32(),
                                self.argmax_prob_d.as_mut_f32(),
                                self.stream as *mut c_void,
                            )
                        },
                        "tkn_argmax_prob_rows mtp graph",
                    )
                } else {
                    ck(
                        unsafe {
                            (self.tkn.argmax_rows)(
                                self.logits_d.as_f32(),
                                draft_vocab as c_int,
                                b as c_int,
                                draft_vocab as c_int,
                                self.argmax_d.as_mut_i32(),
                                self.stream as *mut c_void,
                            )
                        },
                        "tkn_argmax_rows mtp graph",
                    )
                }
            });
        let mut graph: hip_sys::hipGraph_t = ptr::null_mut();
        let end_rc = unsafe { hip_sys::hipStreamEndCapture(self.stream, &mut graph) };
        if let Err(e) = body_res {
            if !graph.is_null() {
                unsafe {
                    hip_sys::hipGraphDestroy(graph);
                }
            }
            return Err(e);
        }
        ckh(end_rc, "hipStreamEndCapture mtp")?;
        let mut exec: hip_sys::hipGraphExec_t = ptr::null_mut();
        let inst_rc = unsafe {
            hip_sys::hipGraphInstantiate(&mut exec, graph, ptr::null_mut(), ptr::null_mut(), 0)
        };
        unsafe {
            hip_sys::hipGraphDestroy(graph);
        }
        ckh(inst_rc, "hipGraphInstantiate mtp")?;
        self.graph_cache.insert(key, exec);
        ckh(
            unsafe { hip_sys::hipGraphLaunch(exec, self.stream) },
            "hipGraphLaunch mtp first",
        )
    }

    /// Runs GPU argmax on the first `n_rows` rows of `logits_d` with row width `cols` (used by draft vocab).
    fn greedy_argmax_batch_cols(&self, n_rows: usize, cols: usize) -> Result<Vec<i32>> {
        ck(
            unsafe {
                (self.tkn.argmax_rows)(
                    self.logits_d.as_f32(),
                    cols as c_int,
                    n_rows as c_int,
                    cols as c_int,
                    self.argmax_d.as_mut_i32(),
                    self.stream as *mut c_void,
                )
            },
            "tkn_argmax_rows cols",
        )?;
        let mut out = vec![0i32; n_rows];
        ckh(
            unsafe {
                hip_sys::hipMemcpyAsync(
                    out.as_mut_ptr() as *mut c_void,
                    self.argmax_d.as_ptr(),
                    n_rows * 4,
                    hip_sys::hipMemcpyKind::hipMemcpyDeviceToHost,
                    self.stream,
                )
            },
            "hipMemcpyAsync argmax_cols",
        )?;
        ckh(
            unsafe { hip_sys::hipStreamSynchronize(self.stream) },
            "hipStreamSynchronize argmax_cols",
        )?;
        Ok(out)
    }

    /// Runs GPU argmax + top-1 softmax probability on `n_rows` rows of `logits_d` (`cols` columns).
    fn greedy_argmax_prob_batch(&self, n_rows: usize, cols: usize) -> Result<(Vec<i32>, Vec<f32>)> {
        ck(
            unsafe {
                (self.tkn.argmax_prob_rows)(
                    self.logits_d.as_f32(),
                    cols as c_int,
                    n_rows as c_int,
                    cols as c_int,
                    self.argmax_d.as_mut_i32(),
                    self.argmax_prob_d.as_mut_f32(),
                    self.stream as *mut c_void,
                )
            },
            "tkn_argmax_prob_rows",
        )?;
        let mut ids = vec![0i32; n_rows];
        let mut probs = vec![0.0f32; n_rows];
        ckh(
            unsafe {
                hip_sys::hipMemcpyAsync(
                    ids.as_mut_ptr() as *mut c_void,
                    self.argmax_d.as_ptr(),
                    n_rows * 4,
                    hip_sys::hipMemcpyKind::hipMemcpyDeviceToHost,
                    self.stream,
                )
            },
            "hipMemcpyAsync argmax_prob ids",
        )?;
        ckh(
            unsafe {
                hip_sys::hipMemcpyAsync(
                    probs.as_mut_ptr() as *mut c_void,
                    self.argmax_prob_d.as_ptr(),
                    n_rows * 4,
                    hip_sys::hipMemcpyKind::hipMemcpyDeviceToHost,
                    self.stream,
                )
            },
            "hipMemcpyAsync argmax_prob probs",
        )?;
        ckh(
            unsafe { hip_sys::hipStreamSynchronize(self.stream) },
            "hipStreamSynchronize argmax_prob",
        )?;
        Ok((ids, probs))
    }

    /// Runs ONE packed trunk verify pass over `B = slots.len()` slots' windows (`windows[bi]` of length `W_bi`),
    /// where `sum(W_bi) <= MAX_VERIFY_ROWS (16)`.
    /// Saves per-token GDP snapshots for every slot into `verify_{conv,ssm}_snaps` and computes
    /// `h_trunk_buf[0..total]` and `logits_d[0..total]`. Does NOT advance `session.pos` until `commit_verify_batch`.
    pub fn verify_windows_batch(&mut self, slots: &[usize], windows: &[&[i32]]) -> Result<()> {
        let b = slots.len();
        if b == 0 {
            return Ok(());
        }
        let total: usize = windows.iter().map(|w| w.len()).sum();
        if b != windows.len() || total == 0 || total > MAX_VERIFY_ROWS {
            return Err(CoreError::InvalidArgument {
                reason: format!("nemochonk verify_windows_batch: invalid total={total}"),
            });
        }
        let mut requests = Vec::with_capacity(slots.len());
        for (bi, &si) in slots.iter().enumerate() {
            requests.push((si, self.sessions[si].pos + windows[bi].len()));
        }
        self.ensure_kv_capacities(&requests)?;

        if self.graphs_allowed() && b <= MAX_BATCH_SLOTS {
            let hp = &self.weights.hp;
            if hp.head_dim == 256 && is_q8_1_weight_qtype(self.weights.output.qtype) {
                let positions: Vec<usize> = slots.iter().map(|&si| self.sessions[si].pos).collect();
                return self.launch_or_capture_batch_graph(slots, windows, &positions, 1);
            }
        }

        let mut flat_toks = Vec::with_capacity(total);
        for w in windows {
            flat_toks.extend_from_slice(w);
        }

        let hp = &self.weights.hp;
        let s = self.stream as *mut c_void;
        let n_embd = hp.n_embd;
        let hc = hp.hc_mult;
        let h = hp.ssm_n_group;
        let d_k = hp.ssm_d_state;
        let d_v = hp.ssm_d_inner / h;
        let r = hp.ssm_householder;
        let c_q = h * d_k;
        let c_k = r * h * d_k;
        let c_v = r * h * d_v;
        let q_dim = hp.n_head * hp.head_dim;

        ckh(
            unsafe {
                hip_sys::hipMemcpyAsync(
                    self.tok_d.as_mut_ptr(),
                    flat_toks.as_ptr() as *const c_void,
                    total * 4,
                    hip_sys::hipMemcpyKind::hipMemcpyHostToDevice,
                    self.stream,
                )
            },
            "hipMemcpyAsync verify tokens",
        )?;
        ck(
            unsafe {
                (self.tkn.embed)(
                    self.weights.tok_embd.qtype as c_int,
                    self.weights.tok_embd.ptr,
                    self.tok_d.as_i32(),
                    self.cur.as_mut_f32(),
                    total as c_int,
                    n_embd as c_int,
                    s,
                )
            },
            "tkn_embed verify",
        )?;
        ck(
            unsafe {
                (self.tkn.hc_repeat)(
                    self.cur.as_f32(),
                    self.streams.as_mut_f32(),
                    total as c_int,
                    hc as c_int,
                    n_embd as c_int,
                    s,
                )
            },
            "tkn_hc_repeat verify",
        )?;

        for il in 0..hp.n_layer {
            let l = &self.weights.layers[il];
            let need_cur_f32 = matches!(l.mixer, MixerWeights::Mqa { .. });
            ck(
                unsafe {
                    (self.tkn.hc_read_norm_q8)(
                        self.streams.as_f32(),
                        l.hc_attn_read.as_f32(),
                        l.attn_norm.as_f32(),
                        if need_cur_f32 {
                            self.cur.as_mut_f32()
                        } else {
                            ptr::null_mut()
                        },
                        self.cur_q8.as_mut_ptr(),
                        total as c_int,
                        hc as c_int,
                        n_embd as c_int,
                        hp.rms_eps,
                        s,
                    )
                },
                "tkn_hc_read_norm_q8 verify attn",
            )?;
            if let FfnWeights::Moe(ref moe) = l.ffn {
                ck(
                    unsafe {
                        (self.tkn.hc_read_norm_q8)(
                            self.streams.as_f32(),
                            moe.hc_moe_read.as_f32(),
                            moe.pre_exp_norm.as_f32(),
                            self.shortcut.as_mut_f32(),
                            self.shortcut_q8.as_mut_ptr(),
                            total as c_int,
                            hc as c_int,
                            n_embd as c_int,
                            hp.rms_eps,
                            s,
                        )
                    },
                    "tkn_hc_read_norm_q8 verify moe_shortcut",
                )?;
            }

            let st_idx = self.layer_to_state_idx[il];
            match l.mixer {
                MixerWeights::Gdp {
                    wq,
                    wk,
                    wv,
                    wo,
                    wg,
                    conv1d,
                    alpha,
                    beta,
                    ssm_a,
                    dt_b,
                    ssm_norm,
                } => {
                    self.linear_q8(
                        wq,
                        self.cur_q8.as_ptr(),
                        None,
                        self.q_raw.as_mut_f32(),
                        n_embd,
                        c_q,
                        total,
                    )?;
                    self.linear_q8(
                        wk,
                        self.cur_q8.as_ptr(),
                        None,
                        self.k_raw.as_mut_f32(),
                        n_embd,
                        c_k,
                        total,
                    )?;
                    self.linear_q8(
                        wv,
                        self.cur_q8.as_ptr(),
                        None,
                        self.v_raw.as_mut_f32(),
                        n_embd,
                        c_v,
                        total,
                    )?;
                    self.linear_q8(
                        alpha,
                        self.cur_q8.as_ptr(),
                        None,
                        self.alpha_raw.as_mut_f32(),
                        n_embd,
                        h,
                        total,
                    )?;
                    self.linear_q8(
                        beta,
                        self.cur_q8.as_ptr(),
                        None,
                        self.beta_raw.as_mut_f32(),
                        n_embd,
                        r * h,
                        total,
                    )?;
                    self.linear_q8(
                        wg,
                        self.cur_q8.as_ptr(),
                        None,
                        self.gate_raw.as_mut_f32(),
                        n_embd,
                        hp.ssm_d_inner,
                        total,
                    )?;

                    let conv_snap_stride = self.conv_c * 3;
                    let ssm_snap_stride = h * d_v * d_k;
                    let mut row_off = 0usize;
                    for (bi, &si) in slots.iter().enumerate() {
                        let wlen = windows[bi].len();
                        let gs = &self.sessions[si].gdp[st_idx];
                        ck(
                            unsafe {
                                (self.tkn.gdp_conv_silu_snaps)(
                                    self.q_raw.as_f32().add(row_off * c_q),
                                    self.k_raw.as_f32().add(row_off * c_k),
                                    self.v_raw.as_f32().add(row_off * c_v),
                                    gs.conv_state.as_mut_f32(),
                                    self.verify_conv_snaps[st_idx]
                                        .as_mut_f32()
                                        .add(row_off * conv_snap_stride),
                                    conv1d.as_f32(),
                                    self.q_mix.as_mut_f32().add(row_off * c_q),
                                    self.k_mix.as_mut_f32().add(row_off * c_k),
                                    self.v_mix.as_mut_f32().add(row_off * c_v),
                                    wlen as c_int,
                                    c_q as c_int,
                                    c_k as c_int,
                                    c_v as c_int,
                                    s,
                                )
                            },
                            "tkn_gdp_conv_silu_snaps",
                        )?;
                        ck(
                            unsafe {
                                (self.tkn.gdp_step_snaps)(
                                    self.q_mix.as_f32().add(row_off * c_q),
                                    self.k_mix.as_f32().add(row_off * c_k),
                                    self.v_mix.as_f32().add(row_off * c_v),
                                    self.alpha_raw.as_f32().add(row_off * h),
                                    self.beta_raw.as_f32().add(row_off * r * h),
                                    ssm_a.as_f32(),
                                    dt_b.as_f32(),
                                    gs.ssm_state.as_mut_f32(),
                                    self.verify_ssm_snaps[st_idx]
                                        .as_mut_f32()
                                        .add(row_off * ssm_snap_stride),
                                    self.gdp_out.as_mut_f32().add(row_off * hp.ssm_d_inner),
                                    wlen as c_int,
                                    h as c_int,
                                    d_k as c_int,
                                    d_v as c_int,
                                    r as c_int,
                                    1e-6f32,
                                    hp.ssm_decay_min,
                                    s,
                                )
                            },
                            "tkn_gdp_step_snaps",
                        )?;
                        row_off += wlen;
                    }

                    ck(
                        unsafe {
                            (self.tkn.gdp_gate_norm_q8)(
                                self.gdp_out.as_f32(),
                                self.gate_raw.as_f32(),
                                ssm_norm.as_f32(),
                                self.act_q8.as_mut_ptr(),
                                total as c_int,
                                h as c_int,
                                d_v as c_int,
                                hp.rms_eps,
                                s,
                            )
                        },
                        "tkn_gdp_gate_norm_q8 verify",
                    )?;
                    self.linear_q8(
                        wo,
                        self.act_q8.as_ptr(),
                        None,
                        self.upd.as_mut_f32(),
                        hp.ssm_d_inner,
                        n_embd,
                        total,
                    )?;
                }
                MixerWeights::Mqa {
                    wq,
                    wk,
                    wv,
                    wo,
                    idx_q_norm,
                    idx_q_norm_b,
                    idx_k_norm,
                    idx_k_norm_b,
                    idx_q_b,
                    idx_k,
                    idx_proj,
                } => {
                    self.linear_q8(
                        wq,
                        self.cur_q8.as_ptr(),
                        Some(self.cur.as_f32()),
                        self.mqa_q.as_mut_f32(),
                        n_embd,
                        q_dim,
                        total,
                    )?;
                    self.linear_q8(
                        wk,
                        self.cur_q8.as_ptr(),
                        Some(self.cur.as_f32()),
                        self.mqa_k.as_mut_f32(),
                        n_embd,
                        hp.head_dim,
                        total,
                    )?;
                    self.linear_q8(
                        wv,
                        self.cur_q8.as_ptr(),
                        Some(self.cur.as_f32()),
                        self.mqa_v.as_mut_f32(),
                        n_embd,
                        hp.head_dim,
                        total,
                    )?;
                    self.linear_q8(
                        idx_k,
                        self.cur_q8.as_ptr(),
                        Some(self.cur.as_f32()),
                        self.idx_k_buf.as_mut_f32(),
                        n_embd,
                        hp.idx_dim,
                        total,
                    )?;

                    let need_any_sparse = slots
                        .iter()
                        .enumerate()
                        .any(|(bi, &si)| self.sessions[si].pos + windows[bi].len() > hp.idx_topk);
                    if need_any_sparse {
                        ck(
                            unsafe {
                                (self.tkn.layer_norm)(
                                    self.cur.as_f32(),
                                    idx_q_norm.as_f32(),
                                    idx_q_norm_b.as_f32(),
                                    self.upd.as_mut_f32(),
                                    total as c_int,
                                    n_embd as c_int,
                                    hp.norm_eps,
                                    s,
                                )
                            },
                            "tkn_layer_norm verify idx_q",
                        )?;
                        self.linear(
                            idx_q_b,
                            self.upd.as_f32(),
                            self.idx_q_buf.as_mut_f32(),
                            n_embd,
                            hp.idx_heads * hp.idx_dim,
                            total,
                        )?;
                        self.linear(
                            idx_proj,
                            self.cur.as_f32(),
                            self.idx_w_buf.as_mut_f32(),
                            n_embd,
                            hp.idx_heads,
                            total,
                        )?;
                    }

                    let attn_scale = 1.0f32 / (hp.head_dim as f32).sqrt();
                    let w_scale = 1.0f32 / ((hp.idx_heads * hp.idx_dim) as f32).sqrt();
                    let mut row_off = 0usize;
                    for (bi, &si) in slots.iter().enumerate() {
                        let wlen = windows[bi].len();
                        let ms = &self.sessions[si].mqa[st_idx];
                        let pos0 = self.sessions[si].pos;
                        ck(
                            unsafe {
                                (self.tkn.kv_store_fmt)(
                                    self.mqa_k.as_f32().add(row_off * hp.head_dim),
                                    self.mqa_v.as_f32().add(row_off * hp.head_dim),
                                    ms.k_cache.as_mut_ptr(),
                                    ms.v_cache.as_mut_ptr(),
                                    pos0 as c_int,
                                    wlen as c_int,
                                    1,
                                    hp.head_dim as c_int,
                                    self.kvf(),
                                    s,
                                )
                            },
                            "tkn_kv_store_f16 verify",
                        )?;
                        ck(
                            unsafe {
                                (self.tkn.idx_store_f16)(
                                    self.idx_k_buf.as_f32().add(row_off * hp.idx_dim),
                                    idx_k_norm.as_f32(),
                                    idx_k_norm_b.as_f32(),
                                    hp.norm_eps,
                                    ms.k_idx_cache.as_mut_ptr(),
                                    pos0 as c_int,
                                    wlen as c_int,
                                    hp.idx_dim as c_int,
                                    s,
                                )
                            },
                            "tkn_idx_store_f16 verify",
                        )?;
                        let n_kv = pos0 + wlen;
                        if n_kv <= hp.idx_topk {
                            ck(
                                unsafe {
                                    (self.tkn.mqa_attn_fmt)(
                                        self.mqa_q.as_f32().add(row_off * q_dim),
                                        ms.k_cache.as_ptr(),
                                        ms.v_cache.as_ptr(),
                                        ptr::null(),
                                        0,
                                        self.mqa_out.as_mut_f32().add(row_off * q_dim),
                                        pos0 as c_int,
                                        wlen as c_int,
                                        hp.n_head as c_int,
                                        1,
                                        hp.head_dim as c_int,
                                        attn_scale,
                                        self.kvf(),
                                        s,
                                    )
                                },
                                "tkn_mqa_attn verify dense",
                            )?;
                        } else {
                            ck(
                                unsafe {
                                    (self.tkn.idx_scores)(
                                        self.idx_q_buf
                                            .as_f32()
                                            .add(row_off * hp.idx_heads * hp.idx_dim),
                                        ms.k_idx_cache.as_ptr(),
                                        self.idx_w_buf.as_f32().add(row_off * hp.idx_heads),
                                        self.idx_scores.as_mut_f32(),
                                        pos0 as c_int,
                                        wlen as c_int,
                                        hp.idx_heads as c_int,
                                        hp.idx_dim as c_int,
                                        w_scale,
                                        s,
                                    )
                                },
                                "tkn_idx_scores verify",
                            )?;
                            ck(
                                unsafe {
                                    (self.tkn.idx_topk)(
                                        self.idx_scores.as_f32(),
                                        self.idx_topk.as_mut_i32(),
                                        pos0 as c_int,
                                        wlen as c_int,
                                        n_kv as c_int,
                                        hp.idx_topk as c_int,
                                        s,
                                    )
                                },
                                "tkn_idx_topk verify",
                            )?;
                            ck(
                                unsafe {
                                    (self.tkn.mqa_attn_fmt)(
                                        self.mqa_q.as_f32().add(row_off * q_dim),
                                        ms.k_cache.as_ptr(),
                                        ms.v_cache.as_ptr(),
                                        self.idx_topk.as_i32(),
                                        hp.idx_topk as c_int,
                                        self.mqa_out.as_mut_f32().add(row_off * q_dim),
                                        pos0 as c_int,
                                        wlen as c_int,
                                        hp.n_head as c_int,
                                        1,
                                        hp.head_dim as c_int,
                                        attn_scale,
                                        self.kvf(),
                                        s,
                                    )
                                },
                                "tkn_mqa_attn verify sparse",
                            )?;
                        }
                        row_off += wlen;
                    }
                    self.linear(
                        wo,
                        self.mqa_out.as_f32(),
                        self.upd.as_mut_f32(),
                        q_dim,
                        n_embd,
                        total,
                    )?;
                }
            }

            self.finish_attn_and_run_ffn(il, total)?;
            if b == 1 {
                self.tap_dflash_layer(il, total, false)?;
            }
        }

        // Compute all `total` normalized trunk hidden states -> h_trunk_buf + cur_q8, and all `total` logit rows -> logits_d!
        ck(
            unsafe {
                (self.tkn.hc_read_norm_q8)(
                    self.streams.as_f32(),
                    self.weights.hc_head_read.as_f32(),
                    self.weights.output_norm.as_f32(),
                    self.h_trunk_buf.as_mut_f32(),
                    self.cur_q8.as_mut_ptr(),
                    total as c_int,
                    hc as c_int,
                    n_embd as c_int,
                    hp.rms_eps,
                    s,
                )
            },
            "tkn_hc_read_norm_q8 verify head",
        )?;
        self.linear_q8(
            self.weights.output,
            self.cur_q8.as_ptr(),
            Some(self.h_trunk_buf.as_f32()),
            self.logits_d.as_mut_f32(),
            n_embd,
            hp.n_vocab,
            total,
        )?;
        Ok(())
    }

    /// Solo Tree-DFlash2 verification forward pass for a topological [`SpecTree`] (`len <= MAX_VERIFY_ROWS`).
    ///
    /// Fast-paths pure linear chains directly into `verify_windows_batch` (reusing captured linear
    /// verify HIP graphs). For branching trees, evaluates all `T = tree.len()` nodes in one pass
    /// using indirect `TknSlotView` HIP graphs (`GraphKey kind = 7`, one graph per `(T, sparse)`
    /// shared across all slots and KV capacities) or eager fallback.
    pub fn verify_tree_solo(&mut self, slot: usize, tree: &SpecTree) -> Result<()> {
        let total = tree.len();
        if total == 0 || total > MAX_VERIFY_ROWS {
            return Err(CoreError::InvalidArgument {
                reason: format!("nemochonk verify_tree_solo: invalid len={total}"),
            });
        }
        if tree.is_chain() {
            return self.verify_windows_batch(&[slot], &[&tree.tokens]);
        }
        let pos0 = self.sessions[slot].pos;
        self.ensure_kv_capacities(&[(slot, pos0 + total)])?;

        ckh(
            unsafe {
                hip_sys::hipMemcpyAsync(
                    self.tok_d.as_mut_ptr(),
                    tree.tokens.as_ptr() as *const c_void,
                    total * 4,
                    hip_sys::hipMemcpyKind::hipMemcpyHostToDevice,
                    self.stream,
                )
            },
            "hipMemcpyAsync tree tokens",
        )?;
        ckh(
            unsafe {
                hip_sys::hipMemcpyAsync(
                    self.tree_parent_d.as_mut_ptr(),
                    tree.parent.as_ptr() as *const c_void,
                    total * 4,
                    hip_sys::hipMemcpyKind::hipMemcpyHostToDevice,
                    self.stream,
                )
            },
            "hipMemcpyAsync tree parent",
        )?;
        ckh(
            unsafe {
                hip_sys::hipMemcpyAsync(
                    self.tree_mask_d.as_mut_ptr(),
                    tree.mask.as_ptr() as *const c_void,
                    total * 4,
                    hip_sys::hipMemcpyKind::hipMemcpyHostToDevice,
                    self.stream,
                )
            },
            "hipMemcpyAsync tree mask",
        )?;

        let hp = &self.weights.hp;
        if self.graphs_allowed()
            && hp.head_dim == 256
            && is_q8_1_weight_qtype(self.weights.output.qtype)
        {
            let is_sparse = pos0 + total > hp.idx_topk;
            let sparse_mask = u8::from(is_sparse);
            let key = GraphKey::new(7, sparse_mask, &[total]);
            self.upload_slot_views(&[slot], &[pos0], &self.slot_view_d)?;
            let pos_i32 = pos0 as i32;
            ckh(
                unsafe {
                    hip_sys::hipMemcpyAsync(
                        self.pos_d.as_mut_ptr(),
                        (&pos_i32 as *const i32) as *const c_void,
                        4,
                        hip_sys::hipMemcpyKind::hipMemcpyHostToDevice,
                        self.stream,
                    )
                },
                "hipMemcpyAsync tree pos",
            )?;
            let spec_guard = self.can_speculate_guard();
            let max_attempts = if spec_guard && !self.experts_all_resident() {
                4
            } else {
                1
            };
            for _attempt in 0..max_attempts {
                let need_miss_check = spec_guard && !self.experts_all_resident();
                if spec_guard {
                    if let Ok(mut ec_g) = self.expert_cache.lock() {
                        if let Some(ec) = ec_g.as_mut() {
                            ec.reset_guard_misses();
                        }
                    }
                    self.guard_active = true;
                }
                let launch_res: Result<()> = (|| {
                    if let Some(&exec) = self.graph_cache.get(&key) {
                        return ckh(
                            unsafe { hip_sys::hipGraphLaunch(exec, self.stream) },
                            "hipGraphLaunch tree",
                        );
                    }
                    let hp = &self.weights.hp;
                    ck(
                        unsafe {
                            (self.tkn.graph_prepare)(
                                (self.max_chunk.max(MAX_VERIFY_ROWS) * hp.n_expert_used) as c_int,
                                (MAX_VERIFY_ROWS * hp.n_head) as c_int,
                            )
                        },
                        "tkn_graph_prepare tree",
                    )?;
                    ckh(
                        unsafe { hip_sys::hipStreamSynchronize(self.stream) },
                        "hipStreamSynchronize pre-tree-capture",
                    )?;
                    ckh(
                        unsafe {
                            hip_sys::hipStreamBeginCapture(
                                self.stream,
                                hip_sys::hipStreamCaptureMode::hipStreamCaptureModeThreadLocal,
                            )
                        },
                        "hipStreamBeginCapture tree",
                    )?;
                    let body_res = self.run_trunk_tree_view(total, is_sparse);
                    let mut graph: hip_sys::hipGraph_t = ptr::null_mut();
                    let end_rc = unsafe { hip_sys::hipStreamEndCapture(self.stream, &mut graph) };
                    body_res?;
                    ckh(end_rc, "hipStreamEndCapture tree")?;
                    let mut exec: hip_sys::hipGraphExec_t = ptr::null_mut();
                    let inst_rc = unsafe {
                        hip_sys::hipGraphInstantiate(
                            &mut exec,
                            graph,
                            ptr::null_mut(),
                            ptr::null_mut(),
                            0,
                        )
                    };
                    unsafe {
                        let _ = hip_sys::hipGraphDestroy(graph);
                    }
                    ckh(inst_rc, "hipGraphInstantiate tree")?;
                    self.graph_cache.insert(key, exec);
                    ckh(
                        unsafe { hip_sys::hipGraphLaunch(exec, self.stream) },
                        "hipGraphLaunch tree first",
                    )
                })();
                self.guard_active = false;
                launch_res?;
                if !need_miss_check {
                    return Ok(());
                }
                ckh(
                    unsafe { hip_sys::hipStreamSynchronize(self.stream) },
                    "hipStreamSynchronize tree guard miss check",
                )?;
                let misses = self
                    .expert_cache
                    .lock()
                    .ok()
                    .and_then(|mut g| {
                        g.as_mut()
                            .map(talus_mem::SparseVmmExpertCache::take_guard_misses)
                    })
                    .unwrap_or_default();
                if misses.is_empty() {
                    return Ok(());
                }
                let mut ec_g = self.expert_cache.lock().unwrap();
                let mut es_g = self.expert_source.lock().unwrap();
                if let (Some(ec), Some(es)) = (ec_g.as_mut(), es_g.as_mut()) {
                    ec.fault_guard_misses(&misses, es)
                        .map_err(|reason| CoreError::InvalidArgument { reason })?;
                }
            }
            return self.verify_tree_solo_eager(slot, pos0, total);
        }

        self.verify_tree_solo_eager(slot, pos0, total)
    }

    fn run_trunk_tree_view(&self, total: usize, is_sparse: bool) -> Result<()> {
        let hp = &self.weights.hp;
        let s = self.stream as *mut c_void;
        let n_embd = hp.n_embd;
        let hc = hp.hc_mult;
        let h = hp.ssm_n_group;
        let d_k = hp.ssm_d_state;
        let d_v = hp.ssm_d_inner / h;
        let r = hp.ssm_householder;
        let c_q = h * d_k;
        let c_k = r * h * d_k;
        let c_v = r * h * d_v;
        let q_dim = hp.n_head * hp.head_dim;
        let view_ptr = self.slot_view_d.as_ptr() as *const TknSlotView;
        let mask_ptr = self.tree_mask_d.as_ptr() as *const u32;

        ck(
            unsafe {
                (self.tkn.embed)(
                    self.weights.tok_embd.qtype as c_int,
                    self.weights.tok_embd.ptr,
                    self.tok_d.as_i32(),
                    self.cur.as_mut_f32(),
                    total as c_int,
                    n_embd as c_int,
                    s,
                )
            },
            "tkn_embed tree view",
        )?;
        ck(
            unsafe {
                (self.tkn.hc_repeat)(
                    self.cur.as_f32(),
                    self.streams.as_mut_f32(),
                    total as c_int,
                    hc as c_int,
                    n_embd as c_int,
                    s,
                )
            },
            "tkn_hc_repeat tree view",
        )?;

        for il in 0..hp.n_layer {
            let l = &self.weights.layers[il];
            let need_cur_f32 = matches!(l.mixer, MixerWeights::Mqa { .. });
            ck(
                unsafe {
                    (self.tkn.hc_read_norm_q8)(
                        self.streams.as_f32(),
                        l.hc_attn_read.as_f32(),
                        l.attn_norm.as_f32(),
                        if need_cur_f32 {
                            self.cur.as_mut_f32()
                        } else {
                            ptr::null_mut()
                        },
                        self.cur_q8.as_mut_ptr(),
                        total as c_int,
                        hc as c_int,
                        n_embd as c_int,
                        hp.rms_eps,
                        s,
                    )
                },
                "tkn_hc_read_norm_q8 tree view attn",
            )?;
            if let FfnWeights::Moe(ref moe) = l.ffn {
                ck(
                    unsafe {
                        (self.tkn.hc_read_norm_q8)(
                            self.streams.as_f32(),
                            moe.hc_moe_read.as_f32(),
                            moe.pre_exp_norm.as_f32(),
                            self.shortcut.as_mut_f32(),
                            self.shortcut_q8.as_mut_ptr(),
                            total as c_int,
                            hc as c_int,
                            n_embd as c_int,
                            hp.rms_eps,
                            s,
                        )
                    },
                    "tkn_hc_read_norm_q8 tree view moe_shortcut",
                )?;
            }

            let st_idx = self.layer_to_state_idx[il];
            match l.mixer {
                MixerWeights::Gdp {
                    wq,
                    wk,
                    wv,
                    wo,
                    wg,
                    conv1d,
                    alpha,
                    beta,
                    ssm_a,
                    dt_b,
                    ssm_norm,
                } => {
                    self.linear_q8(
                        wq,
                        self.cur_q8.as_ptr(),
                        None,
                        self.q_raw.as_mut_f32(),
                        n_embd,
                        c_q,
                        total,
                    )?;
                    self.linear_q8(
                        wk,
                        self.cur_q8.as_ptr(),
                        None,
                        self.k_raw.as_mut_f32(),
                        n_embd,
                        c_k,
                        total,
                    )?;
                    self.linear_q8(
                        wv,
                        self.cur_q8.as_ptr(),
                        None,
                        self.v_raw.as_mut_f32(),
                        n_embd,
                        c_v,
                        total,
                    )?;
                    self.linear_q8(
                        alpha,
                        self.cur_q8.as_ptr(),
                        None,
                        self.alpha_raw.as_mut_f32(),
                        n_embd,
                        h,
                        total,
                    )?;
                    self.linear_q8(
                        beta,
                        self.cur_q8.as_ptr(),
                        None,
                        self.beta_raw.as_mut_f32(),
                        n_embd,
                        r * h,
                        total,
                    )?;
                    self.linear_q8(
                        wg,
                        self.cur_q8.as_ptr(),
                        None,
                        self.gate_raw.as_mut_f32(),
                        n_embd,
                        hp.ssm_d_inner,
                        total,
                    )?;
                    ck(
                        unsafe {
                            (self.tkn.gdp_conv_silu_tree_snaps_view)(
                                self.q_raw.as_f32(),
                                self.k_raw.as_f32(),
                                self.v_raw.as_f32(),
                                view_ptr,
                                st_idx as c_int,
                                self.verify_conv_snaps[st_idx].as_mut_f32(),
                                conv1d.as_f32(),
                                self.tree_parent_d.as_i32(),
                                self.q_mix.as_mut_f32(),
                                self.k_mix.as_mut_f32(),
                                self.v_mix.as_mut_f32(),
                                total as c_int,
                                c_q as c_int,
                                c_k as c_int,
                                c_v as c_int,
                                s,
                            )
                        },
                        "tkn_gdp_conv_silu_tree_snaps_view",
                    )?;
                    ck(
                        unsafe {
                            (self.tkn.gdp_step_tree_snaps_view)(
                                self.q_mix.as_f32(),
                                self.k_mix.as_f32(),
                                self.v_mix.as_f32(),
                                self.alpha_raw.as_f32(),
                                self.beta_raw.as_f32(),
                                ssm_a.as_f32(),
                                dt_b.as_f32(),
                                view_ptr,
                                st_idx as c_int,
                                self.verify_ssm_snaps[st_idx].as_mut_f32(),
                                self.tree_parent_d.as_i32(),
                                self.gdp_out.as_mut_f32(),
                                total as c_int,
                                h as c_int,
                                d_k as c_int,
                                d_v as c_int,
                                r as c_int,
                                1e-6f32,
                                hp.ssm_decay_min,
                                s,
                            )
                        },
                        "tkn_gdp_step_tree_snaps_view",
                    )?;
                    ck(
                        unsafe {
                            (self.tkn.gdp_gate_norm_q8)(
                                self.gdp_out.as_f32(),
                                self.gate_raw.as_f32(),
                                ssm_norm.as_f32(),
                                self.act_q8.as_mut_ptr(),
                                total as c_int,
                                h as c_int,
                                d_v as c_int,
                                hp.rms_eps,
                                s,
                            )
                        },
                        "tkn_gdp_gate_norm_q8 tree view",
                    )?;
                    self.linear_q8(
                        wo,
                        self.act_q8.as_ptr(),
                        None,
                        self.upd.as_mut_f32(),
                        hp.ssm_d_inner,
                        n_embd,
                        total,
                    )?;
                }
                MixerWeights::Mqa {
                    wq,
                    wk,
                    wv,
                    wo,
                    idx_q_norm,
                    idx_q_norm_b,
                    idx_k_norm,
                    idx_k_norm_b,
                    idx_q_b,
                    idx_k,
                    idx_proj,
                } => {
                    self.linear_q8(
                        wq,
                        self.cur_q8.as_ptr(),
                        Some(self.cur.as_f32()),
                        self.mqa_q.as_mut_f32(),
                        n_embd,
                        q_dim,
                        total,
                    )?;
                    self.linear_q8(
                        wk,
                        self.cur_q8.as_ptr(),
                        Some(self.cur.as_f32()),
                        self.mqa_k.as_mut_f32(),
                        n_embd,
                        hp.head_dim,
                        total,
                    )?;
                    self.linear_q8(
                        wv,
                        self.cur_q8.as_ptr(),
                        Some(self.cur.as_f32()),
                        self.mqa_v.as_mut_f32(),
                        n_embd,
                        hp.head_dim,
                        total,
                    )?;
                    self.linear_q8(
                        idx_k,
                        self.cur_q8.as_ptr(),
                        Some(self.cur.as_f32()),
                        self.idx_k_buf.as_mut_f32(),
                        n_embd,
                        hp.idx_dim,
                        total,
                    )?;
                    if is_sparse {
                        ck(
                            unsafe {
                                (self.tkn.layer_norm)(
                                    self.cur.as_f32(),
                                    idx_q_norm.as_f32(),
                                    idx_q_norm_b.as_f32(),
                                    self.upd.as_mut_f32(),
                                    total as c_int,
                                    n_embd as c_int,
                                    hp.norm_eps,
                                    s,
                                )
                            },
                            "tkn_layer_norm tree view idx_q",
                        )?;
                        self.linear(
                            idx_q_b,
                            self.upd.as_f32(),
                            self.idx_q_buf.as_mut_f32(),
                            n_embd,
                            hp.idx_heads * hp.idx_dim,
                            total,
                        )?;
                        self.linear(
                            idx_proj,
                            self.cur.as_f32(),
                            self.idx_w_buf.as_mut_f32(),
                            n_embd,
                            hp.idx_heads,
                            total,
                        )?;
                    }
                    let attn_scale = 1.0f32 / (hp.head_dim as f32).sqrt();
                    let w_scale = 1.0f32 / ((hp.idx_heads * hp.idx_dim) as f32).sqrt();
                    ck(
                        unsafe {
                            (self.tkn.kv_store_fmt_view)(
                                self.mqa_k.as_f32(),
                                self.mqa_v.as_f32(),
                                view_ptr,
                                st_idx as c_int,
                                total as c_int,
                                1,
                                hp.head_dim as c_int,
                                self.kvf(),
                                s,
                            )
                        },
                        "tkn_kv_store_fmt_view tree",
                    )?;
                    ck(
                        unsafe {
                            (self.tkn.idx_store_f16_view)(
                                self.idx_k_buf.as_f32(),
                                idx_k_norm.as_f32(),
                                idx_k_norm_b.as_f32(),
                                hp.norm_eps,
                                view_ptr,
                                st_idx as c_int,
                                total as c_int,
                                hp.idx_dim as c_int,
                                s,
                            )
                        },
                        "tkn_idx_store_f16_view tree",
                    )?;
                    if !is_sparse {
                        ck(
                            unsafe {
                                (self.tkn.mqa_attn_tree_fmt_view)(
                                    self.mqa_q.as_f32(),
                                    view_ptr,
                                    st_idx as c_int,
                                    ptr::null(),
                                    0,
                                    mask_ptr,
                                    self.mqa_out.as_mut_f32(),
                                    total as c_int,
                                    hp.n_head as c_int,
                                    1,
                                    hp.head_dim as c_int,
                                    attn_scale,
                                    self.kvf(),
                                    s,
                                )
                            },
                            "tkn_mqa_attn_tree_fmt_view dense",
                        )?;
                    } else {
                        ck(
                            unsafe {
                                (self.tkn.idx_scores_view)(
                                    self.idx_q_buf.as_f32(),
                                    view_ptr,
                                    st_idx as c_int,
                                    self.idx_w_buf.as_f32(),
                                    self.idx_scores.as_mut_f32(),
                                    total as c_int,
                                    hp.idx_heads as c_int,
                                    hp.idx_dim as c_int,
                                    w_scale,
                                    s,
                                )
                            },
                            "tkn_idx_scores_view tree",
                        )?;
                        ck(
                            unsafe {
                                (self.tkn.idx_scores_tree_mask_view)(
                                    self.idx_scores.as_mut_f32(),
                                    view_ptr,
                                    total as c_int,
                                    mask_ptr,
                                    s,
                                )
                            },
                            "tkn_idx_scores_tree_mask_view",
                        )?;
                        ck(
                            unsafe {
                                (self.tkn.idx_topk_view)(
                                    self.idx_scores.as_f32(),
                                    self.idx_topk.as_mut_i32(),
                                    view_ptr,
                                    total as c_int,
                                    hp.idx_topk as c_int,
                                    s,
                                )
                            },
                            "tkn_idx_topk_view tree",
                        )?;
                        ck(
                            unsafe {
                                (self.tkn.mqa_attn_tree_fmt_view)(
                                    self.mqa_q.as_f32(),
                                    view_ptr,
                                    st_idx as c_int,
                                    self.idx_topk.as_i32(),
                                    hp.idx_topk as c_int,
                                    mask_ptr,
                                    self.mqa_out.as_mut_f32(),
                                    total as c_int,
                                    hp.n_head as c_int,
                                    1,
                                    hp.head_dim as c_int,
                                    attn_scale,
                                    self.kvf(),
                                    s,
                                )
                            },
                            "tkn_mqa_attn_tree_fmt_view sparse",
                        )?;
                    }
                    self.linear(
                        wo,
                        self.mqa_out.as_f32(),
                        self.upd.as_mut_f32(),
                        q_dim,
                        n_embd,
                        total,
                    )?;
                }
            }
            self.finish_attn_and_run_ffn(il, total)?;
            self.tap_dflash_layer(il, total, false)?;
        }

        ck(
            unsafe {
                (self.tkn.hc_read_norm_q8)(
                    self.streams.as_f32(),
                    self.weights.hc_head_read.as_f32(),
                    self.weights.output_norm.as_f32(),
                    self.h_trunk_buf.as_mut_f32(),
                    self.cur_q8.as_mut_ptr(),
                    total as c_int,
                    hc as c_int,
                    n_embd as c_int,
                    hp.rms_eps,
                    s,
                )
            },
            "tkn_hc_read_norm_q8 tree view head",
        )?;
        self.linear_q8(
            self.weights.output,
            self.cur_q8.as_ptr(),
            Some(self.h_trunk_buf.as_f32()),
            self.logits_d.as_mut_f32(),
            n_embd,
            hp.n_vocab,
            total,
        )?;
        Ok(())
    }

    fn verify_tree_solo_eager(&mut self, slot: usize, pos0: usize, total: usize) -> Result<()> {
        let hp = &self.weights.hp;
        let s = self.stream as *mut c_void;
        let n_embd = hp.n_embd;
        let hc = hp.hc_mult;
        let h = hp.ssm_n_group;
        let d_k = hp.ssm_d_state;
        let d_v = hp.ssm_d_inner / h;
        let r = hp.ssm_householder;
        let c_q = h * d_k;
        let c_k = r * h * d_k;
        let c_v = r * h * d_v;
        let q_dim = hp.n_head * hp.head_dim;

        ck(
            unsafe {
                (self.tkn.embed)(
                    self.weights.tok_embd.qtype as c_int,
                    self.weights.tok_embd.ptr,
                    self.tok_d.as_i32(),
                    self.cur.as_mut_f32(),
                    total as c_int,
                    n_embd as c_int,
                    s,
                )
            },
            "tkn_embed tree",
        )?;
        ck(
            unsafe {
                (self.tkn.hc_repeat)(
                    self.cur.as_f32(),
                    self.streams.as_mut_f32(),
                    total as c_int,
                    hc as c_int,
                    n_embd as c_int,
                    s,
                )
            },
            "tkn_hc_repeat tree",
        )?;

        for il in 0..hp.n_layer {
            let l = &self.weights.layers[il];
            let need_cur_f32 = matches!(l.mixer, MixerWeights::Mqa { .. });
            ck(
                unsafe {
                    (self.tkn.hc_read_norm_q8)(
                        self.streams.as_f32(),
                        l.hc_attn_read.as_f32(),
                        l.attn_norm.as_f32(),
                        if need_cur_f32 {
                            self.cur.as_mut_f32()
                        } else {
                            ptr::null_mut()
                        },
                        self.cur_q8.as_mut_ptr(),
                        total as c_int,
                        hc as c_int,
                        n_embd as c_int,
                        hp.rms_eps,
                        s,
                    )
                },
                "tkn_hc_read_norm_q8 tree attn",
            )?;
            if let FfnWeights::Moe(ref moe) = l.ffn {
                ck(
                    unsafe {
                        (self.tkn.hc_read_norm_q8)(
                            self.streams.as_f32(),
                            moe.hc_moe_read.as_f32(),
                            moe.pre_exp_norm.as_f32(),
                            self.shortcut.as_mut_f32(),
                            self.shortcut_q8.as_mut_ptr(),
                            total as c_int,
                            hc as c_int,
                            n_embd as c_int,
                            hp.rms_eps,
                            s,
                        )
                    },
                    "tkn_hc_read_norm_q8 tree moe_shortcut",
                )?;
            }

            let st_idx = self.layer_to_state_idx[il];
            match l.mixer {
                MixerWeights::Gdp {
                    wq,
                    wk,
                    wv,
                    wo,
                    wg,
                    conv1d,
                    alpha,
                    beta,
                    ssm_a,
                    dt_b,
                    ssm_norm,
                } => {
                    self.linear_q8(
                        wq,
                        self.cur_q8.as_ptr(),
                        None,
                        self.q_raw.as_mut_f32(),
                        n_embd,
                        c_q,
                        total,
                    )?;
                    self.linear_q8(
                        wk,
                        self.cur_q8.as_ptr(),
                        None,
                        self.k_raw.as_mut_f32(),
                        n_embd,
                        c_k,
                        total,
                    )?;
                    self.linear_q8(
                        wv,
                        self.cur_q8.as_ptr(),
                        None,
                        self.v_raw.as_mut_f32(),
                        n_embd,
                        c_v,
                        total,
                    )?;
                    self.linear_q8(
                        alpha,
                        self.cur_q8.as_ptr(),
                        None,
                        self.alpha_raw.as_mut_f32(),
                        n_embd,
                        h,
                        total,
                    )?;
                    self.linear_q8(
                        beta,
                        self.cur_q8.as_ptr(),
                        None,
                        self.beta_raw.as_mut_f32(),
                        n_embd,
                        r * h,
                        total,
                    )?;
                    self.linear_q8(
                        wg,
                        self.cur_q8.as_ptr(),
                        None,
                        self.gate_raw.as_mut_f32(),
                        n_embd,
                        hp.ssm_d_inner,
                        total,
                    )?;

                    let gs = &self.sessions[slot].gdp[st_idx];
                    ck(
                        unsafe {
                            (self.tkn.gdp_conv_silu_tree_snaps)(
                                self.q_raw.as_f32(),
                                self.k_raw.as_f32(),
                                self.v_raw.as_f32(),
                                gs.conv_state.as_f32(),
                                self.verify_conv_snaps[st_idx].as_mut_f32(),
                                conv1d.as_f32(),
                                self.tree_parent_d.as_i32(),
                                self.q_mix.as_mut_f32(),
                                self.k_mix.as_mut_f32(),
                                self.v_mix.as_mut_f32(),
                                total as c_int,
                                c_q as c_int,
                                c_k as c_int,
                                c_v as c_int,
                                s,
                            )
                        },
                        "tkn_gdp_conv_silu_tree_snaps",
                    )?;
                    ck(
                        unsafe {
                            (self.tkn.gdp_step_tree_snaps)(
                                self.q_mix.as_f32(),
                                self.k_mix.as_f32(),
                                self.v_mix.as_f32(),
                                self.alpha_raw.as_f32(),
                                self.beta_raw.as_f32(),
                                ssm_a.as_f32(),
                                dt_b.as_f32(),
                                gs.ssm_state.as_f32(),
                                self.verify_ssm_snaps[st_idx].as_mut_f32(),
                                self.tree_parent_d.as_i32(),
                                self.gdp_out.as_mut_f32(),
                                total as c_int,
                                h as c_int,
                                d_k as c_int,
                                d_v as c_int,
                                r as c_int,
                                1e-6f32,
                                hp.ssm_decay_min,
                                s,
                            )
                        },
                        "tkn_gdp_step_tree_snaps",
                    )?;
                    ck(
                        unsafe {
                            (self.tkn.gdp_gate_norm_q8)(
                                self.gdp_out.as_f32(),
                                self.gate_raw.as_f32(),
                                ssm_norm.as_f32(),
                                self.act_q8.as_mut_ptr(),
                                total as c_int,
                                h as c_int,
                                d_v as c_int,
                                hp.rms_eps,
                                s,
                            )
                        },
                        "tkn_gdp_gate_norm_q8 tree",
                    )?;
                    self.linear_q8(
                        wo,
                        self.act_q8.as_ptr(),
                        None,
                        self.upd.as_mut_f32(),
                        hp.ssm_d_inner,
                        n_embd,
                        total,
                    )?;
                }
                MixerWeights::Mqa {
                    wq,
                    wk,
                    wv,
                    wo,
                    idx_q_norm,
                    idx_q_norm_b,
                    idx_k_norm,
                    idx_k_norm_b,
                    idx_q_b,
                    idx_k,
                    idx_proj,
                } => {
                    self.linear_q8(
                        wq,
                        self.cur_q8.as_ptr(),
                        Some(self.cur.as_f32()),
                        self.mqa_q.as_mut_f32(),
                        n_embd,
                        q_dim,
                        total,
                    )?;
                    self.linear_q8(
                        wk,
                        self.cur_q8.as_ptr(),
                        Some(self.cur.as_f32()),
                        self.mqa_k.as_mut_f32(),
                        n_embd,
                        hp.head_dim,
                        total,
                    )?;
                    self.linear_q8(
                        wv,
                        self.cur_q8.as_ptr(),
                        Some(self.cur.as_f32()),
                        self.mqa_v.as_mut_f32(),
                        n_embd,
                        hp.head_dim,
                        total,
                    )?;
                    self.linear_q8(
                        idx_k,
                        self.cur_q8.as_ptr(),
                        Some(self.cur.as_f32()),
                        self.idx_k_buf.as_mut_f32(),
                        n_embd,
                        hp.idx_dim,
                        total,
                    )?;

                    let n_kv = pos0 + total;
                    let need_sparse = n_kv > hp.idx_topk;
                    if need_sparse {
                        ck(
                            unsafe {
                                (self.tkn.layer_norm)(
                                    self.cur.as_f32(),
                                    idx_q_norm.as_f32(),
                                    idx_q_norm_b.as_f32(),
                                    self.upd.as_mut_f32(),
                                    total as c_int,
                                    n_embd as c_int,
                                    hp.norm_eps,
                                    s,
                                )
                            },
                            "tkn_layer_norm tree idx_q",
                        )?;
                        self.linear(
                            idx_q_b,
                            self.upd.as_f32(),
                            self.idx_q_buf.as_mut_f32(),
                            n_embd,
                            hp.idx_heads * hp.idx_dim,
                            total,
                        )?;
                        self.linear(
                            idx_proj,
                            self.cur.as_f32(),
                            self.idx_w_buf.as_mut_f32(),
                            n_embd,
                            hp.idx_heads,
                            total,
                        )?;
                    }

                    let attn_scale = 1.0f32 / (hp.head_dim as f32).sqrt();
                    let w_scale = 1.0f32 / ((hp.idx_heads * hp.idx_dim) as f32).sqrt();
                    let ms = &self.sessions[slot].mqa[st_idx];
                    ck(
                        unsafe {
                            (self.tkn.kv_store_fmt)(
                                self.mqa_k.as_f32(),
                                self.mqa_v.as_f32(),
                                ms.k_cache.as_mut_ptr(),
                                ms.v_cache.as_mut_ptr(),
                                pos0 as c_int,
                                total as c_int,
                                1,
                                hp.head_dim as c_int,
                                self.kvf(),
                                s,
                            )
                        },
                        "tkn_kv_store_fmt tree",
                    )?;
                    ck(
                        unsafe {
                            (self.tkn.idx_store_f16)(
                                self.idx_k_buf.as_f32(),
                                idx_k_norm.as_f32(),
                                idx_k_norm_b.as_f32(),
                                hp.norm_eps,
                                ms.k_idx_cache.as_mut_ptr(),
                                pos0 as c_int,
                                total as c_int,
                                hp.idx_dim as c_int,
                                s,
                            )
                        },
                        "tkn_idx_store_f16 tree",
                    )?;
                    let mask_ptr = self.tree_mask_d.as_ptr() as *const u32;
                    if !need_sparse {
                        ck(
                            unsafe {
                                (self.tkn.mqa_attn_tree_fmt)(
                                    self.mqa_q.as_f32(),
                                    ms.k_cache.as_ptr(),
                                    ms.v_cache.as_ptr(),
                                    ptr::null(),
                                    0,
                                    mask_ptr,
                                    self.mqa_out.as_mut_f32(),
                                    pos0 as c_int,
                                    total as c_int,
                                    hp.n_head as c_int,
                                    1,
                                    hp.head_dim as c_int,
                                    attn_scale,
                                    self.kvf(),
                                    s,
                                )
                            },
                            "tkn_mqa_attn_tree_fmt dense",
                        )?;
                    } else {
                        ck(
                            unsafe {
                                (self.tkn.idx_scores)(
                                    self.idx_q_buf.as_f32(),
                                    ms.k_idx_cache.as_ptr(),
                                    self.idx_w_buf.as_f32(),
                                    self.idx_scores.as_mut_f32(),
                                    pos0 as c_int,
                                    total as c_int,
                                    hp.idx_heads as c_int,
                                    hp.idx_dim as c_int,
                                    w_scale,
                                    s,
                                )
                            },
                            "tkn_idx_scores tree",
                        )?;
                        ck(
                            unsafe {
                                (self.tkn.idx_scores_tree_mask)(
                                    self.idx_scores.as_mut_f32(),
                                    pos0 as c_int,
                                    total as c_int,
                                    n_kv as c_int,
                                    mask_ptr,
                                    s,
                                )
                            },
                            "tkn_idx_scores_tree_mask",
                        )?;
                        ck(
                            unsafe {
                                (self.tkn.idx_topk)(
                                    self.idx_scores.as_f32(),
                                    self.idx_topk.as_mut_i32(),
                                    pos0 as c_int,
                                    total as c_int,
                                    n_kv as c_int,
                                    hp.idx_topk as c_int,
                                    s,
                                )
                            },
                            "tkn_idx_topk tree",
                        )?;
                        ck(
                            unsafe {
                                (self.tkn.mqa_attn_tree_fmt)(
                                    self.mqa_q.as_f32(),
                                    ms.k_cache.as_ptr(),
                                    ms.v_cache.as_ptr(),
                                    self.idx_topk.as_i32(),
                                    hp.idx_topk as c_int,
                                    mask_ptr,
                                    self.mqa_out.as_mut_f32(),
                                    pos0 as c_int,
                                    total as c_int,
                                    hp.n_head as c_int,
                                    1,
                                    hp.head_dim as c_int,
                                    attn_scale,
                                    self.kvf(),
                                    s,
                                )
                            },
                            "tkn_mqa_attn_tree_fmt sparse",
                        )?;
                    }
                    self.linear(
                        wo,
                        self.mqa_out.as_f32(),
                        self.upd.as_mut_f32(),
                        q_dim,
                        n_embd,
                        total,
                    )?;
                }
            }

            self.finish_attn_and_run_ffn(il, total)?;
            self.tap_dflash_layer(il, total, false)?;
        }

        ck(
            unsafe {
                (self.tkn.hc_read_norm_q8)(
                    self.streams.as_f32(),
                    self.weights.hc_head_read.as_f32(),
                    self.weights.output_norm.as_f32(),
                    self.h_trunk_buf.as_mut_f32(),
                    self.cur_q8.as_mut_ptr(),
                    total as c_int,
                    hc as c_int,
                    n_embd as c_int,
                    hp.rms_eps,
                    s,
                )
            },
            "tkn_hc_read_norm_q8 tree head",
        )?;
        self.linear_q8(
            self.weights.output,
            self.cur_q8.as_ptr(),
            Some(self.h_trunk_buf.as_f32()),
            self.logits_d.as_mut_f32(),
            n_embd,
            hp.n_vocab,
            total,
        )?;
        Ok(())
    }

    /// Commit the winning accepted path from a solo [`verify_tree_solo`] pass.
    pub fn commit_verify_tree(
        &mut self,
        slot: usize,
        tree: &SpecTree,
        outcome: &TreeOutcome,
    ) -> Result<()> {
        if tree.is_chain() {
            return self.commit_verify_batch_ex(
                &[slot],
                &[&tree.tokens],
                &[outcome.accepted + 1],
                false,
            );
        }
        let k = outcome.path_nodes.len().max(1);
        let last_node = *outcome.path_nodes.last().unwrap_or(&0);
        let pos0 = self.sessions[slot].pos;
        let hp = &self.weights.hp;
        let h = hp.ssm_n_group;
        let d_k = hp.ssm_d_state;
        let d_v = hp.ssm_d_inner / h;
        let conv_bytes = self.conv_c * 3 * 4;
        let ssm_bytes = h * d_v * d_k * 4;
        let s = self.stream as *mut c_void;

        // 1. Commit winning leaf GDP conv + SSM snapshot for all 32 GDP layers.
        for l in 0..self.n_gdp {
            let conv_src = unsafe {
                (self.verify_conv_snaps[l].as_ptr() as *const u8).add(last_node * conv_bytes)
            };
            let ssm_src = unsafe {
                (self.verify_ssm_snaps[l].as_ptr() as *const u8).add(last_node * ssm_bytes)
            };
            ckh(
                unsafe {
                    hip_sys::hipMemcpyAsync(
                        self.sessions[slot].gdp[l].conv_state.as_mut_ptr(),
                        conv_src as *const c_void,
                        conv_bytes,
                        hip_sys::hipMemcpyKind::hipMemcpyDeviceToDevice,
                        self.stream,
                    )
                },
                "tree commit gdp conv",
            )?;
            ckh(
                unsafe {
                    hip_sys::hipMemcpyAsync(
                        self.sessions[slot].gdp[l].ssm_state.as_mut_ptr(),
                        ssm_src as *const c_void,
                        ssm_bytes,
                        hip_sys::hipMemcpyKind::hipMemcpyDeviceToDevice,
                        self.stream,
                    )
                },
                "tree commit gdp ssm",
            )?;
        }

        // 2. If winning path is non-contiguous in topological order, compact MQA KV caches
        //    and DFlash2 verify tap buffers in place before advancing `pos` and injecting.
        let need_compact = outcome
            .path_nodes
            .iter()
            .enumerate()
            .any(|(i, &nid)| nid != i);
        if need_compact && k > 1 {
            let path_i32: Vec<i32> = outcome.path_nodes.iter().map(|&x| x as i32).collect();
            ckh(
                unsafe {
                    hip_sys::hipMemcpyAsync(
                        self.tree_path_d.as_mut_ptr(),
                        path_i32.as_ptr() as *const c_void,
                        k * 4,
                        hip_sys::hipMemcpyKind::hipMemcpyHostToDevice,
                        self.stream,
                    )
                },
                "hipMemcpyAsync tree path",
            )?;
            let kvf = self.kvf();
            for l in 0..self.n_mqa {
                let ms = &self.sessions[slot].mqa[l];
                ck(
                    unsafe {
                        (self.tkn.mqa_compact_kv)(
                            ms.k_cache.as_mut_ptr(),
                            ms.v_cache.as_mut_ptr(),
                            ms.k_idx_cache.as_mut_ptr(),
                            pos0 as c_int,
                            self.tree_path_d.as_i32(),
                            k as c_int,
                            1,
                            hp.head_dim as c_int,
                            hp.idx_dim as c_int,
                            kvf,
                            s,
                        )
                    },
                    "tkn_mqa_compact_kv",
                )?;
            }
            if let Some(ref df) = self.dflash {
                for t in 0..crate::dflash::DFLASH_TAPS {
                    ck(
                        unsafe {
                            (self.tkn.gather_f32_rows)(
                                df.ver_tap_buf(t),
                                self.tree_path_d.as_i32(),
                                k as c_int,
                                hp.n_embd as c_int,
                                s,
                            )
                        },
                        "tkn_gather_f32_rows dflash ver_tap",
                    )?;
                }
            }
        }

        // 3. Advance session state and inject winning path into DFlash2 KV ring.
        self.sessions[slot].pos = pos0 + k;
        self.sessions[slot]
            .live_tokens
            .extend_from_slice(&outcome.path_tokens[..k]);
        if let Some(ref mut df) = self.dflash {
            df.observe_tokens(slot, &outcome.path_tokens[..k]);
            if df.slot_pos(slot) == pos0 {
                df.inject_verify(slot, pos0, k, self.stream)?;
            }
        }
        if self.mtp.is_some() {
            self.sessions[slot].mtp_kv_start = pos0 + k;
        }
        Ok(())
    }

    /// Commits `k_commits[bi]` (`1..=windows[bi].len()`) verified tokens for each slot `slots[bi]`:
    /// - Rolls back GDP recurrent state to `verify_{conv,ssm}_snaps` whenever `k_commit < window.len()`.
    /// - Advances `session.pos` and `session.live_tokens`.
    /// - Runs 1-layer MTP catch-up on accepted draft tokens (`1..k_commit`) so MTP KV stays 100% exact.
    /// - Updates each slot's `mtp_pending_h` to `h_trunk[k_commit - 1]`.
    pub fn commit_verify_batch(
        &mut self,
        slots: &[usize],
        windows: &[&[i32]],
        k_commits: &[usize],
    ) -> Result<()> {
        self.commit_verify_batch_ex(slots, windows, k_commits, true)
    }

    /// Commits verified tokens with explicit `mtp_pos0_ready`:
    /// - `true` when `mtp_draft_batch` ran (MTP KV row `pos0` is already populated; catch up `1..k`).
    /// - `false` when `SuffixDrafter` skipped `mtp_draft_batch` (catch up all `0..k` into MTP KV!).
    pub fn commit_verify_batch_ex(
        &mut self,
        slots: &[usize],
        windows: &[&[i32]],
        k_commits: &[usize],
        mtp_pos0_ready: bool,
    ) -> Result<()> {
        let hp = &self.weights.hp;
        let n_embd = hp.n_embd;
        let row_bytes = n_embd * 4;
        let h = hp.ssm_n_group;
        let d_k = hp.ssm_d_state;
        let d_v = hp.ssm_d_inner / h;
        let conv_bytes = self.conv_c * 3 * 4;
        let ssm_bytes = h * d_v * d_k * 4;

        let mut catchup_toks: Vec<i32> = Vec::new();
        let mut catchup_segs: Vec<(usize, usize, usize)> = Vec::new();
        let mut catchup_h_off = 0usize;

        let mut row_off = 0usize;
        for (bi, &si) in slots.iter().enumerate() {
            let wlen = windows[bi].len();
            let k = k_commits[bi].clamp(1, wlen);
            let pos0 = self.sessions[si].pos;

            // Exact GDP rollback when any draft was rejected (k < wlen)
            if k < wlen {
                let snap_row = row_off + (k - 1);
                for l in 0..self.n_gdp {
                    let conv_src = unsafe {
                        (self.verify_conv_snaps[l].as_ptr() as *const u8).add(snap_row * conv_bytes)
                    };
                    let ssm_src = unsafe {
                        (self.verify_ssm_snaps[l].as_ptr() as *const u8).add(snap_row * ssm_bytes)
                    };
                    ckh(
                        unsafe {
                            hip_sys::hipMemcpyAsync(
                                self.sessions[si].gdp[l].conv_state.as_mut_ptr(),
                                conv_src as *const c_void,
                                conv_bytes,
                                hip_sys::hipMemcpyKind::hipMemcpyDeviceToDevice,
                                self.stream,
                            )
                        },
                        "gdp rollback conv",
                    )?;
                    ckh(
                        unsafe {
                            hip_sys::hipMemcpyAsync(
                                self.sessions[si].gdp[l].ssm_state.as_mut_ptr(),
                                ssm_src as *const c_void,
                                ssm_bytes,
                                hip_sys::hipMemcpyKind::hipMemcpyDeviceToDevice,
                                self.stream,
                            )
                        },
                        "gdp rollback ssm",
                    )?;
                }
            }

            // Advance trunk session state
            self.sessions[si].pos = pos0 + k;
            self.sessions[si]
                .live_tokens
                .extend_from_slice(&windows[bi][..k]);
            let mut dflash_injected = false;
            if let Some(ref mut df) = self.dflash {
                df.observe_tokens(si, &windows[bi][..k]);
                if slots.len() == 1 && df.slot_pos(si) == pos0 {
                    df.inject_verify(si, pos0, k, self.stream)?;
                    dflash_injected = true;
                }
            }

            // Queue MTP catch-up BEFORE overwriting mtp_pending_h when mtp_pos0_ready == false!
            // On solo DFlash2 rounds (dflash_injected && !mtp_pos0_ready), skip blk.40 MTP catch-up
            // and advance mtp_kv_start so MTP stays cleanly aligned if a second batch slot joins later.
            if self.mtp.is_some() {
                if dflash_injected && !mtp_pos0_ready {
                    self.sessions[si].mtp_kv_start = pos0 + k;
                } else {
                    let mtp_pos0 = pos0.saturating_sub(self.sessions[si].mtp_kv_start);
                    if mtp_pos0_ready {
                        let n_acc = k - 1;
                        if n_acc > 0 {
                            catchup_toks.extend_from_slice(&windows[bi][1..k]);
                            catchup_segs.push((si, mtp_pos0 + 1, n_acc));
                            ckh(
                                unsafe {
                                    hip_sys::hipMemcpyAsync(
                                        self.mtp_h_in.as_mut_f32().add(catchup_h_off * n_embd)
                                            as *mut c_void,
                                        self.h_trunk_buf.as_f32().add(row_off * n_embd)
                                            as *const c_void,
                                        n_acc * row_bytes,
                                        hip_sys::hipMemcpyKind::hipMemcpyDeviceToDevice,
                                        self.stream,
                                    )
                                },
                                "mtp catchup h_in",
                            )?;
                            catchup_h_off += n_acc;
                        }
                    } else {
                        // SuffixDrafter skipped draft step 0: catch up ALL k tokens (mtp_pos0..mtp_pos0+k-1)!
                        catchup_toks.extend_from_slice(&windows[bi][..k]);
                        catchup_segs.push((si, mtp_pos0, k));
                        ckh(
                            unsafe {
                                hip_sys::hipMemcpyAsync(
                                    self.mtp_h_in.as_mut_f32().add(catchup_h_off * n_embd)
                                        as *mut c_void,
                                    self.sessions[si].mtp_pending_h.as_ptr(),
                                    row_bytes,
                                    hip_sys::hipMemcpyKind::hipMemcpyDeviceToDevice,
                                    self.stream,
                                )
                            },
                            "mtp suffix catchup h_in[0]",
                        )?;
                        if k > 1 {
                            ckh(
                                unsafe {
                                    hip_sys::hipMemcpyAsync(
                                        self.mtp_h_in.as_mut_f32().add((catchup_h_off + 1) * n_embd)
                                            as *mut c_void,
                                        self.h_trunk_buf.as_f32().add(row_off * n_embd)
                                            as *const c_void,
                                        (k - 1) * row_bytes,
                                        hip_sys::hipMemcpyKind::hipMemcpyDeviceToDevice,
                                        self.stream,
                                    )
                                },
                                "mtp suffix catchup h_in[1..k]",
                            )?;
                        }
                        catchup_h_off += k;
                    }
                }
            }

            // Update pending_h = h_trunk[row_off + k - 1]
            let h_last = unsafe { self.h_trunk_buf.as_f32().add((row_off + k - 1) * n_embd) };
            ckh(
                unsafe {
                    hip_sys::hipMemcpyAsync(
                        self.sessions[si].mtp_pending_h.as_mut_ptr(),
                        h_last as *const c_void,
                        row_bytes,
                        hip_sys::hipMemcpyKind::hipMemcpyDeviceToDevice,
                        self.stream,
                    )
                },
                "mtp commit pending_h",
            )?;
            row_off += wlen;
        }

        // Run packed 1-layer MTP catch-up across all slots that accepted >= 1 draft token!
        if !catchup_toks.is_empty() && self.mtp.is_some() {
            ckh(
                unsafe {
                    hip_sys::hipMemcpyAsync(
                        self.tok_d.as_mut_ptr(),
                        catchup_toks.as_ptr() as *const c_void,
                        catchup_toks.len() * 4,
                        hip_sys::hipMemcpyKind::hipMemcpyHostToDevice,
                        self.stream,
                    )
                },
                "mtp catchup tokens",
            )?;
            self.run_mtp_segments(&catchup_segs, None, None, self.mtp_h_in.as_f32(), false)?;
        }
        Ok(())
    }

    /// Runs ONE packed multi-slot decode step across `B = slots.len()` (`1..=MAX_BATCH_SLOTS`)
    /// independent sessions simultaneously, growing KV on demand and computing `B` logit rows.
    pub fn decode_batch(&mut self, slots: &[usize], tokens: &[i32]) -> Result<()> {
        let b = slots.len();
        if b == 0 {
            return Ok(());
        }
        if b != tokens.len() || b > MAX_BATCH_SLOTS {
            return Err(CoreError::InvalidArgument {
                reason: format!(
                    "nemochonk: decode_batch invalid shape slots={} tokens={}",
                    slots.len(),
                    tokens.len()
                ),
            });
        }
        let mut requests = Vec::with_capacity(slots.len());
        for &si in slots {
            if si >= self.sessions.len() {
                return Err(CoreError::InvalidArgument {
                    reason: format!("nemochonk: slot {si} out of range"),
                });
            }
            requests.push((si, self.sessions[si].pos + 1));
        }
        self.ensure_kv_capacities(&requests)?;

        // Graphed fast path for B = 1..=8 packed decode (both dense AND sparse DSA via pos_d!).
        if self.graphs_allowed() {
            let hp = &self.weights.hp;
            if hp.head_dim == 256 && is_q8_1_weight_qtype(self.weights.output.qtype) {
                let pos_before: Vec<usize> =
                    slots.iter().map(|&si| self.sessions[si].pos).collect();
                let wins: Vec<&[i32]> = (0..b).map(|bi| &tokens[bi..bi + 1]).collect();
                self.launch_or_capture_batch_graph(slots, &wins, &pos_before, 2)?;
                for (bi, &si) in slots.iter().enumerate() {
                    let sess = &mut self.sessions[si];
                    sess.pos += 1;
                    sess.live_tokens.push(tokens[bi]);
                }
                if self.mtp.is_some() {
                    let n_embd = self.weights.hp.n_embd;
                    let row_bytes = n_embd * 4;
                    if b == 1 {
                        for (bi, &si) in slots.iter().enumerate() {
                            ckh(
                                unsafe {
                                    hip_sys::hipMemcpyAsync(
                                        self.mtp_h_in.as_mut_f32().add(bi * n_embd) as *mut c_void,
                                        self.sessions[si].mtp_pending_h.as_ptr(),
                                        row_bytes,
                                        hip_sys::hipMemcpyKind::hipMemcpyDeviceToDevice,
                                        self.stream,
                                    )
                                },
                                "mtp batch graph h_in",
                            )?;
                            ckh(
                                unsafe {
                                    hip_sys::hipMemcpyAsync(
                                        self.sessions[si].mtp_pending_h.as_mut_ptr(),
                                        self.h_trunk_buf.as_f32().add(bi * n_embd) as *const c_void,
                                        row_bytes,
                                        hip_sys::hipMemcpyKind::hipMemcpyDeviceToDevice,
                                        self.stream,
                                    )
                                },
                                "mtp batch graph pending_h",
                            )?;
                        }
                        let segs: Vec<(usize, usize, usize)> = slots
                            .iter()
                            .enumerate()
                            .map(|(bi, &si)| {
                                (
                                    si,
                                    pos_before[bi].saturating_sub(self.sessions[si].mtp_kv_start),
                                    1,
                                )
                            })
                            .collect();
                        self.run_mtp_segments(&segs, None, None, self.mtp_h_in.as_f32(), false)?;
                    } else {
                        // At B >= 3, plain decode_batch skips 1-layer MTP catch-up (~1.5 GB/step saved!)
                        // and advances mtp_kv_start so MTP restarts cleanly at relative pos 0 if B drops.
                        for (bi, &si) in slots.iter().enumerate() {
                            ckh(
                                unsafe {
                                    hip_sys::hipMemcpyAsync(
                                        self.sessions[si].mtp_pending_h.as_mut_ptr(),
                                        self.h_trunk_buf.as_f32().add(bi * n_embd) as *const c_void,
                                        row_bytes,
                                        hip_sys::hipMemcpyKind::hipMemcpyDeviceToDevice,
                                        self.stream,
                                    )
                                },
                                "mtp batch graph pending_h skip",
                            )?;
                            self.sessions[si].mtp_kv_start = self.sessions[si].pos;
                        }
                    }
                }
                return Ok(());
            }
        }

        let hp = &self.weights.hp;
        let s = self.stream as *mut c_void;
        let n_embd = hp.n_embd;
        let hc = hp.hc_mult;
        let h = hp.ssm_n_group;
        let d_k = hp.ssm_d_state;
        let d_v = hp.ssm_d_inner / h;
        let r = hp.ssm_householder;
        let c_q = h * d_k;
        let c_k = r * h * d_k;
        let c_v = r * h * d_v;
        let q_dim = hp.n_head * hp.head_dim;

        let n_gdp = self.n_gdp;
        let mut conv_ptrs_h: Vec<*mut f32> = Vec::with_capacity(n_gdp * b);
        let mut ssm_ptrs_h: Vec<*mut f32> = Vec::with_capacity(n_gdp * b);
        for g_idx in 0..n_gdp {
            for &si in slots {
                conv_ptrs_h.push(self.sessions[si].gdp[g_idx].conv_state.as_mut_f32());
                ssm_ptrs_h.push(self.sessions[si].gdp[g_idx].ssm_state.as_mut_f32());
            }
        }
        let ptr_sz = std::mem::size_of::<*mut f32>();
        if !conv_ptrs_h.is_empty() {
            ckh(
                unsafe {
                    hip_sys::hipMemcpyAsync(
                        self.gdp_conv_ptrs_d.as_mut_ptr(),
                        conv_ptrs_h.as_ptr() as *const c_void,
                        conv_ptrs_h.len() * ptr_sz,
                        hip_sys::hipMemcpyKind::hipMemcpyHostToDevice,
                        self.stream,
                    )
                },
                "hipMemcpyAsync conv_ptrs",
            )?;
            ckh(
                unsafe {
                    hip_sys::hipMemcpyAsync(
                        self.gdp_ssm_ptrs_d.as_mut_ptr(),
                        ssm_ptrs_h.as_ptr() as *const c_void,
                        ssm_ptrs_h.len() * ptr_sz,
                        hip_sys::hipMemcpyKind::hipMemcpyHostToDevice,
                        self.stream,
                    )
                },
                "hipMemcpyAsync ssm_ptrs",
            )?;
        }

        ckh(
            unsafe {
                hip_sys::hipMemcpyAsync(
                    self.tok_d.as_mut_ptr(),
                    tokens.as_ptr() as *const c_void,
                    b * 4,
                    hip_sys::hipMemcpyKind::hipMemcpyHostToDevice,
                    self.stream,
                )
            },
            "hipMemcpyAsync batch tokens",
        )?;
        ck(
            unsafe {
                (self.tkn.embed)(
                    self.weights.tok_embd.qtype as c_int,
                    self.weights.tok_embd.ptr,
                    self.tok_d.as_i32(),
                    self.cur.as_mut_f32(),
                    b as c_int,
                    n_embd as c_int,
                    s,
                )
            },
            "tkn_embed batch",
        )?;
        ck(
            unsafe {
                (self.tkn.hc_repeat)(
                    self.cur.as_f32(),
                    self.streams.as_mut_f32(),
                    b as c_int,
                    hc as c_int,
                    n_embd as c_int,
                    s,
                )
            },
            "tkn_hc_repeat batch",
        )?;

        for il in 0..hp.n_layer {
            let l = &self.weights.layers[il];
            let need_cur_f32 = matches!(l.mixer, MixerWeights::Mqa { .. });
            ck(
                unsafe {
                    (self.tkn.hc_read_norm_q8)(
                        self.streams.as_f32(),
                        l.hc_attn_read.as_f32(),
                        l.attn_norm.as_f32(),
                        if need_cur_f32 {
                            self.cur.as_mut_f32()
                        } else {
                            ptr::null_mut()
                        },
                        self.cur_q8.as_mut_ptr(),
                        b as c_int,
                        hc as c_int,
                        n_embd as c_int,
                        hp.rms_eps,
                        s,
                    )
                },
                "tkn_hc_read_norm_q8 batch attn",
            )?;
            if let FfnWeights::Moe(ref moe) = l.ffn {
                ck(
                    unsafe {
                        (self.tkn.hc_read_norm_q8)(
                            self.streams.as_f32(),
                            moe.hc_moe_read.as_f32(),
                            moe.pre_exp_norm.as_f32(),
                            self.shortcut.as_mut_f32(),
                            self.shortcut_q8.as_mut_ptr(),
                            b as c_int,
                            hc as c_int,
                            n_embd as c_int,
                            hp.rms_eps,
                            s,
                        )
                    },
                    "tkn_hc_read_norm_q8 batch moe_shortcut",
                )?;
            }

            let st_idx = self.layer_to_state_idx[il];
            match l.mixer {
                MixerWeights::Gdp {
                    wq,
                    wk,
                    wv,
                    wo,
                    wg,
                    conv1d,
                    alpha,
                    beta,
                    ssm_a,
                    dt_b,
                    ssm_norm,
                } => {
                    self.linear_q8(
                        wq,
                        self.cur_q8.as_ptr(),
                        None,
                        self.q_raw.as_mut_f32(),
                        n_embd,
                        c_q,
                        b,
                    )?;
                    self.linear_q8(
                        wk,
                        self.cur_q8.as_ptr(),
                        None,
                        self.k_raw.as_mut_f32(),
                        n_embd,
                        c_k,
                        b,
                    )?;
                    self.linear_q8(
                        wv,
                        self.cur_q8.as_ptr(),
                        None,
                        self.v_raw.as_mut_f32(),
                        n_embd,
                        c_v,
                        b,
                    )?;
                    self.linear_q8(
                        alpha,
                        self.cur_q8.as_ptr(),
                        None,
                        self.alpha_raw.as_mut_f32(),
                        n_embd,
                        h,
                        b,
                    )?;
                    self.linear_q8(
                        beta,
                        self.cur_q8.as_ptr(),
                        None,
                        self.beta_raw.as_mut_f32(),
                        n_embd,
                        r * h,
                        b,
                    )?;
                    self.linear_q8(
                        wg,
                        self.cur_q8.as_ptr(),
                        None,
                        self.gate_raw.as_mut_f32(),
                        n_embd,
                        hp.ssm_d_inner,
                        b,
                    )?;

                    let conv_ptrs = unsafe {
                        (self.gdp_conv_ptrs_d.as_ptr() as *const *mut f32).add(st_idx * b)
                    };
                    let ssm_ptrs = unsafe {
                        (self.gdp_ssm_ptrs_d.as_ptr() as *const *mut f32).add(st_idx * b)
                    };
                    ck(
                        unsafe {
                            (self.tkn.gdp_conv_silu_batch)(
                                self.q_raw.as_f32(),
                                self.k_raw.as_f32(),
                                self.v_raw.as_f32(),
                                conv_ptrs,
                                conv1d.as_f32(),
                                self.q_mix.as_mut_f32(),
                                self.k_mix.as_mut_f32(),
                                self.v_mix.as_mut_f32(),
                                b as c_int,
                                c_q as c_int,
                                c_k as c_int,
                                c_v as c_int,
                                s,
                            )
                        },
                        "tkn_gdp_conv_silu_batch",
                    )?;
                    ck(
                        unsafe {
                            (self.tkn.gdp_step_batch)(
                                self.q_mix.as_f32(),
                                self.k_mix.as_f32(),
                                self.v_mix.as_f32(),
                                self.alpha_raw.as_f32(),
                                self.beta_raw.as_f32(),
                                ssm_a.as_f32(),
                                dt_b.as_f32(),
                                ssm_ptrs,
                                self.gdp_out.as_mut_f32(),
                                b as c_int,
                                h as c_int,
                                d_k as c_int,
                                d_v as c_int,
                                r as c_int,
                                1e-6f32,
                                hp.ssm_decay_min,
                                s,
                            )
                        },
                        "tkn_gdp_step_batch",
                    )?;
                    ck(
                        unsafe {
                            (self.tkn.gdp_gate_norm_q8)(
                                self.gdp_out.as_f32(),
                                self.gate_raw.as_f32(),
                                ssm_norm.as_f32(),
                                self.act_q8.as_mut_ptr(),
                                b as c_int,
                                h as c_int,
                                d_v as c_int,
                                hp.rms_eps,
                                s,
                            )
                        },
                        "tkn_gdp_gate_norm_q8 batch",
                    )?;
                    self.linear_q8(
                        wo,
                        self.act_q8.as_ptr(),
                        None,
                        self.upd.as_mut_f32(),
                        hp.ssm_d_inner,
                        n_embd,
                        b,
                    )?;
                }
                MixerWeights::Mqa {
                    wq,
                    wk,
                    wv,
                    wo,
                    idx_q_norm,
                    idx_q_norm_b,
                    idx_k_norm,
                    idx_k_norm_b,
                    idx_q_b,
                    idx_k,
                    idx_proj,
                } => {
                    self.linear_q8(
                        wq,
                        self.cur_q8.as_ptr(),
                        Some(self.cur.as_f32()),
                        self.mqa_q.as_mut_f32(),
                        n_embd,
                        q_dim,
                        b,
                    )?;
                    self.linear_q8(
                        wk,
                        self.cur_q8.as_ptr(),
                        Some(self.cur.as_f32()),
                        self.mqa_k.as_mut_f32(),
                        n_embd,
                        hp.head_dim,
                        b,
                    )?;
                    self.linear_q8(
                        wv,
                        self.cur_q8.as_ptr(),
                        Some(self.cur.as_f32()),
                        self.mqa_v.as_mut_f32(),
                        n_embd,
                        hp.head_dim,
                        b,
                    )?;
                    self.linear_q8(
                        idx_k,
                        self.cur_q8.as_ptr(),
                        Some(self.cur.as_f32()),
                        self.idx_k_buf.as_mut_f32(),
                        n_embd,
                        hp.idx_dim,
                        b,
                    )?;

                    let need_any_sparse = slots
                        .iter()
                        .any(|&si| self.sessions[si].pos + 1 > hp.idx_topk);
                    if need_any_sparse {
                        ck(
                            unsafe {
                                (self.tkn.layer_norm)(
                                    self.cur.as_f32(),
                                    idx_q_norm.as_f32(),
                                    idx_q_norm_b.as_f32(),
                                    self.upd.as_mut_f32(),
                                    b as c_int,
                                    n_embd as c_int,
                                    hp.norm_eps,
                                    s,
                                )
                            },
                            "tkn_layer_norm batch idx_q",
                        )?;
                        self.linear(
                            idx_q_b,
                            self.upd.as_f32(),
                            self.idx_q_buf.as_mut_f32(),
                            n_embd,
                            hp.idx_heads * hp.idx_dim,
                            b,
                        )?;
                        self.linear(
                            idx_proj,
                            self.cur.as_f32(),
                            self.idx_w_buf.as_mut_f32(),
                            n_embd,
                            hp.idx_heads,
                            b,
                        )?;
                    }

                    let attn_scale = 1.0f32 / (hp.head_dim as f32).sqrt();
                    let w_scale = 1.0f32 / ((hp.idx_heads * hp.idx_dim) as f32).sqrt();
                    for (bi, &si) in slots.iter().enumerate() {
                        let ms = &self.sessions[si].mqa[st_idx];
                        let pos0 = self.sessions[si].pos;
                        ck(
                            unsafe {
                                (self.tkn.kv_store_fmt)(
                                    self.mqa_k.as_f32().add(bi * hp.head_dim),
                                    self.mqa_v.as_f32().add(bi * hp.head_dim),
                                    ms.k_cache.as_mut_ptr(),
                                    ms.v_cache.as_mut_ptr(),
                                    pos0 as c_int,
                                    1,
                                    1,
                                    hp.head_dim as c_int,
                                    self.kvf(),
                                    s,
                                )
                            },
                            "tkn_kv_store_f16 batch",
                        )?;
                        ck(
                            unsafe {
                                (self.tkn.idx_store_f16)(
                                    self.idx_k_buf.as_f32().add(bi * hp.idx_dim),
                                    idx_k_norm.as_f32(),
                                    idx_k_norm_b.as_f32(),
                                    hp.norm_eps,
                                    ms.k_idx_cache.as_mut_ptr(),
                                    pos0 as c_int,
                                    1,
                                    hp.idx_dim as c_int,
                                    s,
                                )
                            },
                            "tkn_idx_store_f16 batch",
                        )?;
                        let n_kv = pos0 + 1;
                        if n_kv <= hp.idx_topk {
                            ck(
                                unsafe {
                                    (self.tkn.mqa_attn_fmt)(
                                        self.mqa_q.as_f32().add(bi * q_dim),
                                        ms.k_cache.as_ptr(),
                                        ms.v_cache.as_ptr(),
                                        ptr::null(),
                                        0,
                                        self.mqa_out.as_mut_f32().add(bi * q_dim),
                                        pos0 as c_int,
                                        1,
                                        hp.n_head as c_int,
                                        1,
                                        hp.head_dim as c_int,
                                        attn_scale,
                                        self.kvf(),
                                        s,
                                    )
                                },
                                "tkn_mqa_attn batch dense",
                            )?;
                        } else {
                            ck(
                                unsafe {
                                    (self.tkn.idx_scores)(
                                        self.idx_q_buf.as_f32().add(bi * hp.idx_heads * hp.idx_dim),
                                        ms.k_idx_cache.as_ptr(),
                                        self.idx_w_buf.as_f32().add(bi * hp.idx_heads),
                                        self.idx_scores.as_mut_f32(),
                                        pos0 as c_int,
                                        1,
                                        hp.idx_heads as c_int,
                                        hp.idx_dim as c_int,
                                        w_scale,
                                        s,
                                    )
                                },
                                "tkn_idx_scores batch",
                            )?;
                            ck(
                                unsafe {
                                    (self.tkn.idx_topk)(
                                        self.idx_scores.as_f32(),
                                        self.idx_topk.as_mut_i32(),
                                        pos0 as c_int,
                                        1,
                                        n_kv as c_int,
                                        hp.idx_topk as c_int,
                                        s,
                                    )
                                },
                                "tkn_idx_topk batch",
                            )?;
                            ck(
                                unsafe {
                                    (self.tkn.mqa_attn_fmt)(
                                        self.mqa_q.as_f32().add(bi * q_dim),
                                        ms.k_cache.as_ptr(),
                                        ms.v_cache.as_ptr(),
                                        self.idx_topk.as_i32(),
                                        hp.idx_topk as c_int,
                                        self.mqa_out.as_mut_f32().add(bi * q_dim),
                                        pos0 as c_int,
                                        1,
                                        hp.n_head as c_int,
                                        1,
                                        hp.head_dim as c_int,
                                        attn_scale,
                                        self.kvf(),
                                        s,
                                    )
                                },
                                "tkn_mqa_attn batch sparse",
                            )?;
                        }
                    }
                    self.linear(
                        wo,
                        self.mqa_out.as_f32(),
                        self.upd.as_mut_f32(),
                        q_dim,
                        n_embd,
                        b,
                    )?;
                }
            }

            self.finish_attn_and_run_ffn(il, b)?;
        }

        let pos_before: Vec<usize> = slots.iter().map(|&si| self.sessions[si].pos).collect();
        for (bi, &si) in slots.iter().enumerate() {
            let sess = &mut self.sessions[si];
            sess.pos += 1;
            sess.live_tokens.push(tokens[bi]);
        }

        let h_dst = if self.mtp.is_some() {
            self.h_trunk_buf.as_mut_f32()
        } else {
            ptr::null_mut()
        };
        ck(
            unsafe {
                (self.tkn.hc_read_norm_q8)(
                    self.streams.as_f32(),
                    self.weights.hc_head_read.as_f32(),
                    self.weights.output_norm.as_f32(),
                    h_dst,
                    self.cur_q8.as_mut_ptr(),
                    b as c_int,
                    hc as c_int,
                    n_embd as c_int,
                    hp.rms_eps,
                    s,
                )
            },
            "tkn_hc_read_norm_q8 batch head",
        )?;

        if self.mtp.is_some() {
            let row_bytes = n_embd * 4;
            if b == 1 {
                for (bi, &si) in slots.iter().enumerate() {
                    ckh(
                        unsafe {
                            hip_sys::hipMemcpyAsync(
                                self.mtp_h_in.as_mut_f32().add(bi * n_embd) as *mut c_void,
                                self.sessions[si].mtp_pending_h.as_ptr(),
                                row_bytes,
                                hip_sys::hipMemcpyKind::hipMemcpyDeviceToDevice,
                                self.stream,
                            )
                        },
                        "mtp batch step h_in",
                    )?;
                    ckh(
                        unsafe {
                            hip_sys::hipMemcpyAsync(
                                self.sessions[si].mtp_pending_h.as_mut_ptr(),
                                self.h_trunk_buf.as_f32().add(bi * n_embd) as *const c_void,
                                row_bytes,
                                hip_sys::hipMemcpyKind::hipMemcpyDeviceToDevice,
                                self.stream,
                            )
                        },
                        "mtp batch step pending_h",
                    )?;
                }
                let segs: Vec<(usize, usize, usize)> = slots
                    .iter()
                    .enumerate()
                    .map(|(bi, &si)| {
                        (
                            si,
                            pos_before[bi].saturating_sub(self.sessions[si].mtp_kv_start),
                            1,
                        )
                    })
                    .collect();
                self.run_mtp_segments(&segs, None, None, self.mtp_h_in.as_f32(), false)?;
            } else {
                for (bi, &si) in slots.iter().enumerate() {
                    ckh(
                        unsafe {
                            hip_sys::hipMemcpyAsync(
                                self.sessions[si].mtp_pending_h.as_mut_ptr(),
                                self.h_trunk_buf.as_f32().add(bi * n_embd) as *const c_void,
                                row_bytes,
                                hip_sys::hipMemcpyKind::hipMemcpyDeviceToDevice,
                                self.stream,
                            )
                        },
                        "mtp batch step pending_h skip",
                    )?;
                    self.sessions[si].mtp_kv_start = self.sessions[si].pos;
                }
            }
        }

        if self.mtp.is_some() {
            self.linear(
                self.weights.output,
                self.h_trunk_buf.as_f32(),
                self.logits_d.as_mut_f32(),
                n_embd,
                hp.n_vocab,
                b,
            )?;
        } else {
            self.linear_q8(
                self.weights.output,
                self.cur_q8.as_ptr(),
                None,
                self.logits_d.as_mut_f32(),
                n_embd,
                hp.n_vocab,
                b,
            )?;
        }
        Ok(())
    }

    pub fn prefill_with_engine<F>(&mut self, tokens: &[i32], mut on_chunk: F) -> Result<bool>
    where
        F: FnMut(&mut Self, usize, usize) -> bool,
    {
        if tokens.is_empty() {
            return Ok(true);
        }
        let sess = self.active_session;
        let total = tokens.len();
        let mut off = 0usize;
        let mut next_ladder =
            ((self.sessions[sess].pos / SNAP_LADDER_TOKENS) + 1) * SNAP_LADDER_TOKENS;
        let mtp_window = self.opts.mtp_window;
        // If a long prompt ends with `[/INST][THINK][/THINK]` ([4, 34, 35], `enable_thinking=false`),
        // split before the last 2 tokens and snapshot right at `[/INST]` so follow-up turns
        // (`c_warm`) reuse 100% of the prompt prefix instead of falling back to the 2K ladder.
        let pre_think_split = if total >= 512
            && tokens.len() >= 3
            && tokens[total - 3] == 4
            && tokens[total - 2] == 34
            && tokens[total - 1] == 35
        {
            Some(total - 2)
        } else {
            None
        };
        while off < total {
            let mut n = (total - off).min(self.max_chunk);
            if let Some(split_at) = pre_think_split {
                if off < split_at && off + n > split_at {
                    n = split_at - off;
                }
            }
            let remaining_after = total - (off + n);
            let is_last = remaining_after == 0;
            let skip_mtp = !is_last && mtp_window > 0 && remaining_after >= mtp_window;
            let npu_lease = self
                .npu
                .as_ref()
                .and_then(|npu| npu.begin_chunk_lease(&self.tkn, n));
            let rollback = if npu_lease.is_some() && self.dflash.is_none() {
                Some(self.save_prefill_chunk_rollback(sess)?)
            } else {
                None
            };
            let run_res = self
                .forward_chunk_ex(&tokens[off..off + n], is_last, skip_mtp)
                .and_then(|()| {
                    ckh(
                        unsafe { hip_sys::hipStreamSynchronize(self.stream) },
                        "hipStreamSynchronize prefill",
                    )
                });
            let npu_rc = self
                .npu
                .as_ref()
                .map(|npu| npu.end_chunk_lease(&self.tkn, npu_lease))
                .unwrap_or(0);
            run_res?;
            if npu_rc != 0 {
                if let Some(rb) = rollback {
                    eprintln!(
                        "talus-nemochonk-npu: async prefill chunk failed rc={npu_rc} (off={off}, n={n}); replaying chunk on GPU"
                    );
                    self.restore_prefill_chunk_rollback(sess, &rb)?;
                    self.forward_chunk_ex(&tokens[off..off + n], is_last, skip_mtp)?;
                    ckh(
                        unsafe { hip_sys::hipStreamSynchronize(self.stream) },
                        "hipStreamSynchronize prefill gpu replay",
                    )?;
                } else {
                    return Err(CoreError::KernelError {
                        code: -99,
                        message: format!(
                            "npu async prefill chunk failed rc={npu_rc} off={off} n={n}"
                        ),
                    });
                }
            }
            off += n;
            if pre_think_split == Some(off) {
                let _ = self.save_gdp_snapshot(sess);
            } else if !is_last && self.sessions[sess].pos >= next_ladder {
                let _ = self.save_gdp_snapshot(sess);
                next_ladder =
                    ((self.sessions[sess].pos / SNAP_LADDER_TOKENS) + 1) * SNAP_LADDER_TOKENS;
            }
            if !on_chunk(self, off, total) {
                return Ok(false);
            }
        }
        Ok(true)
    }

    pub fn prefill<F>(&mut self, tokens: &[i32], mut on_chunk: F) -> Result<bool>
    where
        F: FnMut(usize, usize) -> bool,
    {
        self.prefill_with_engine(tokens, |_, done, total| on_chunk(done, total))
    }

    pub fn step(&mut self, token: i32) -> Result<()> {
        self.forward_chunk(&[token], true)
    }

    pub fn greedy_argmax(&mut self) -> Result<i32> {
        Ok(self.greedy_argmax_batch(1)?[0])
    }

    pub fn greedy_argmax_batch(&mut self, rows: usize) -> Result<Vec<i32>> {
        let n_vocab = self.weights.hp.n_vocab as c_int;
        ck(
            unsafe {
                (self.tkn.argmax_rows)(
                    self.logits_d.as_f32(),
                    n_vocab,
                    rows as c_int,
                    n_vocab,
                    self.argmax_d.as_mut_i32(),
                    self.stream as *mut c_void,
                )
            },
            "tkn_argmax_rows",
        )?;
        let mut toks = vec![0i32; rows];
        ckh(
            unsafe {
                hip_sys::hipMemcpyAsync(
                    toks.as_mut_ptr() as *mut c_void,
                    self.argmax_d.as_ptr(),
                    rows * 4,
                    hip_sys::hipMemcpyKind::hipMemcpyDeviceToHost,
                    self.stream,
                )
            },
            "hipMemcpyAsync argmax",
        )?;
        ckh(
            unsafe { hip_sys::hipStreamSynchronize(self.stream) },
            "hipStreamSynchronize argmax",
        )?;
        if toks.iter().any(|&t| t < 0) {
            return Err(CoreError::KernelError {
                code: -99,
                message: "nonfinite logits".to_string(),
            });
        }
        Ok(toks)
    }

    /// Runs a single prefill chunk on `session` (synchronizing the stream and taking periodic
    /// ladder GDP snapshots), used by chunk-interleaved `BPREFILL`.
    pub fn prefill_one_chunk(
        &mut self,
        session: usize,
        tokens: &[i32],
        compute_logits: bool,
    ) -> Result<()> {
        self.prefill_one_chunk_ex(session, tokens, compute_logits, false)
    }

    #[inline]
    fn prof_begin(&self, t: usize) {
        if t >= 64 {
            if let Some(ref p) = self.pf_prof {
                p.borrow_mut().begin(self.stream);
            }
        }
    }

    #[inline]
    fn prof_mark(&self, bucket: usize) {
        if let Some(ref p) = self.pf_prof {
            p.borrow_mut().mark(bucket, self.stream);
        }
    }

    #[inline]
    fn prof_host_npu(&self, which: usize, dt_ms: f64) {
        if let Some(ref p) = self.pf_prof {
            let mut b = p.borrow_mut();
            if b.active {
                match which {
                    0 => b.host_npu_sub_ms += dt_ms,
                    1 => b.host_npu_wait_ms += dt_ms,
                    _ => b.host_npu_dec_ms += dt_ms,
                }
            }
        }
    }

    #[inline]
    fn prof_finish(&self, t: usize, pos0: usize) {
        if let Some(ref p) = self.pf_prof {
            p.borrow_mut().finish(t, pos0, self.stream);
        }
    }

    fn check_finite(&self, ptr: *const f32, n: usize, tag: i32) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        // Per-layer tags (1000..8999) are opt-in via TALUS_NEMOCHONK_CHECK_FINITE_LAYERS=1;
        // end-of-chunk `streams` (9000) and `logits` (9001) are always checked unconditionally!
        if (1000..9000).contains(&tag) && !self.check_finite_layers {
            return Ok(());
        }
        ck(
            unsafe {
                (self.tkn.check_finite_f32)(
                    ptr,
                    n as c_int,
                    self.nan_flag_d.as_mut_i32(),
                    tag as c_int,
                    self.stream as *mut c_void,
                )
            },
            "tkn_check_finite_f32",
        )?;
        self.prof_mark(PF_B_CHK_FIN);
        Ok(())
    }

    fn describe_nan_tag(&self, tag: i32) -> String {
        if tag == 1 {
            return "embed".to_string();
        }
        if tag == 9000 {
            return "hc_read_norm".to_string();
        }
        if tag == 9001 {
            return "logits".to_string();
        }
        if tag >= 1000 {
            let il = ((tag - 1000) / 10) as usize;
            let op = (tag - 1000) % 10;
            let kind = if il < self.weights.layers.len() {
                match self.weights.layers[il].mixer {
                    MixerWeights::Gdp { .. } => "gdp",
                    MixerWeights::Mqa { .. } => "mqa",
                }
            } else {
                "?"
            };
            let op_name = match op {
                1 => "npu_wv",
                2 => "npu_wg",
                3 => "npu_mqa_q",
                4 => "npu_shexp",
                5 => "mixer",
                6 => "ffn",
                7 => "moe_routed",
                _ => "?",
            };
            return format!("L{il}({kind}).{op_name}");
        }
        format!("tag_{tag}")
    }

    /// Like `prefill_one_chunk`, with explicit `skip_mtp` for `--mtp-window` early-chunk skipping.
    pub fn prefill_one_chunk_ex(
        &mut self,
        session: usize,
        tokens: &[i32],
        compute_logits: bool,
        skip_mtp: bool,
    ) -> Result<()> {
        let mut disabled = talus_sched::LayerYieldPlanner::new(0.0);
        let _ = self.prefill_one_chunk_ex_yield(
            session,
            tokens,
            compute_logits,
            skip_mtp,
            &mut disabled,
            false,
            0.0,
            &mut |_, _| Ok((0.0, false)),
        )?;
        Ok(())
    }

    /// Like [`Self::prefill_one_chunk_ex`], with time-adaptive intra-chunk layer yielding driven
    /// by [`talus_sched::LayerYieldPlanner`].
    #[allow(clippy::too_many_arguments)]
    pub fn prefill_one_chunk_ex_yield(
        &mut self,
        session: usize,
        tokens: &[i32],
        compute_logits: bool,
        skip_mtp: bool,
        yield_planner: &mut talus_sched::LayerYieldPlanner,
        has_active_decoders: bool,
        decode_share: f64,
        on_yield: &mut dyn FnMut(&mut NemochonkEngine, &NemoYieldGpuTimer) -> Result<(f64, bool)>,
    ) -> Result<NemoPrefillOutcome> {
        if tokens.is_empty() {
            return Ok(NemoPrefillOutcome {
                yields: 0,
                unyielded_tail_ms: None,
            });
        }
        let prev_active = self.active_session;
        self.active_session = session;
        let pos0 = self.sessions[session].pos;
        let prev_bucket = pos0 / SNAP_LADDER_TOKENS;
        let npu_lease = self
            .npu
            .as_ref()
            .and_then(|npu| npu.begin_chunk_lease(&self.tkn, tokens.len()));
        let rollback = if npu_lease.is_some() && self.dflash.is_none() {
            match self.save_prefill_chunk_rollback(session) {
                Ok(rb) => Some(rb),
                Err(e) => {
                    if let Some(ref npu) = self.npu {
                        let _ = npu.end_chunk_lease(&self.tkn, npu_lease);
                    }
                    self.active_session = prev_active;
                    return Err(e);
                }
            }
        } else {
            None
        };
        let run_res = self
            .forward_chunk_ex_yield(
                tokens,
                compute_logits,
                skip_mtp,
                yield_planner,
                has_active_decoders,
                decode_share,
                &mut *on_yield,
            )
            .and_then(|outcome| {
                ckh(
                    unsafe { hip_sys::hipStreamSynchronize(self.stream) },
                    "hipStreamSynchronize prefill_one_chunk",
                )?;
                Ok(outcome)
            });
        let npu_rc = self
            .npu
            .as_ref()
            .map(|npu| npu.end_chunk_lease(&self.tkn, npu_lease))
            .unwrap_or(0);
        let res = run_res.and_then(|mut outcome| {
            if npu_rc != 0 {
                if let Some(rb) = rollback {
                    eprintln!(
                        "talus-nemochonk-npu: async prefill chunk failed rc={npu_rc} (pos0={pos0}, t={}); replaying chunk on GPU",
                        tokens.len()
                    );
                    self.restore_prefill_chunk_rollback(session, &rb)?;
                    let replay = self.forward_chunk_ex_yield(
                        tokens,
                        compute_logits,
                        skip_mtp,
                        yield_planner,
                        has_active_decoders,
                        decode_share,
                        &mut *on_yield,
                    )?;
                    ckh(
                        unsafe { hip_sys::hipStreamSynchronize(self.stream) },
                        "hipStreamSynchronize prefill_one_chunk gpu replay",
                    )?;
                    outcome.yields += replay.yields;
                    outcome.unyielded_tail_ms = replay.unyielded_tail_ms;
                } else {
                    return Err(CoreError::KernelError {
                        code: -99,
                        message: format!(
                            "npu async prefill chunk failed rc={npu_rc} pos0={pos0} t={}",
                            tokens.len()
                        ),
                    });
                }
            }
            let mut nan_out = [0i32; 2];
            ckh(
                unsafe {
                    hip_sys::hipMemcpy(
                        nan_out.as_mut_ptr() as *mut c_void,
                        self.nan_flag_d.as_ptr(),
                        8,
                        hip_sys::hipMemcpyKind::hipMemcpyDeviceToHost,
                    )
                },
                "hipMemcpy nan_flag",
            )?;
            if nan_out[0] != 0 {
                let stage = self.describe_nan_tag(nan_out[0]);
                return Err(CoreError::KernelError {
                    code: -99,
                    message: format!(
                        "nonfinite prefill chunk pos0={pos0} t={} stage={stage} elem={}",
                        tokens.len(),
                        nan_out[1]
                    ),
                });
            }
            Ok(outcome)
        });
        if res.is_ok() && !compute_logits {
            let cur_bucket = self.sessions[session].pos / SNAP_LADDER_TOKENS;
            if cur_bucket > prev_bucket {
                let _ = self.save_gdp_snapshot(session);
            }
        }
        self.active_session = prev_active;
        res
    }

    pub fn host_logits(&mut self) -> Result<&[f32]> {
        self.host_logits_row(0)
    }

    pub fn host_logits_row(&mut self, row: usize) -> Result<&[f32]> {
        self.host_logits_range(row, 1)
    }

    /// Copies `count` contiguous rows starting at `row0` of `logits_d` from GPU to host.
    pub fn host_logits_range(&mut self, row0: usize, count: usize) -> Result<&[f32]> {
        let n_vocab = self.weights.hp.n_vocab;
        let n_bytes = count * n_vocab * 4;
        let src = unsafe { (self.logits_d.as_ptr() as *const f32).add(row0 * n_vocab) };
        let dst = &mut self.logits_h[row0 * n_vocab..(row0 + count) * n_vocab];
        ckh(
            unsafe {
                hip_sys::hipMemcpyAsync(
                    dst.as_mut_ptr() as *mut c_void,
                    src as *const c_void,
                    n_bytes,
                    hip_sys::hipMemcpyKind::hipMemcpyDeviceToHost,
                    self.stream,
                )
            },
            "hipMemcpyAsync logits",
        )?;
        ckh(
            unsafe { hip_sys::hipStreamSynchronize(self.stream) },
            "hipStreamSynchronize logits",
        )?;
        Ok(&self.logits_h[row0 * n_vocab..(row0 + count) * n_vocab])
    }

    /// Extracts exact top-128 `(id, logit)` pairs + full-vocab `(max_v, sum_exp)` on GPU for
    /// rows `row0..row0+count` (`~1 KiB/row` D2H instead of `512 KiB/row` full logits).
    #[allow(clippy::type_complexity)]
    fn gpu_topk128_rows(
        &self,
        row0: usize,
        count: usize,
        inv_temp: f32,
    ) -> Result<(Vec<i32>, Vec<f32>, Vec<f32>, Vec<f32>)> {
        const K: usize = 128;
        let n_vocab = self.weights.hp.n_vocab;
        let src = unsafe { self.logits_d.as_f32().add(row0 * n_vocab) };
        ck(
            unsafe {
                (self.tkn.topk_logits_rows)(
                    src,
                    n_vocab as c_int,
                    count as c_int,
                    n_vocab as c_int,
                    K as c_int,
                    inv_temp,
                    self.topk_ids_d.as_mut_i32(),
                    self.topk_vals_d.as_mut_f32(),
                    self.topk_max_d.as_mut_f32(),
                    self.topk_sum_d.as_mut_f32(),
                    self.stream as *mut c_void,
                )
            },
            "tkn_topk_logits_rows",
        )?;
        let mut ids = vec![0i32; count * K];
        let mut vals = vec![0.0f32; count * K];
        let mut maxes = vec![0.0f32; count];
        let mut sums = vec![0.0f32; count];
        ckh(
            unsafe {
                hip_sys::hipMemcpyAsync(
                    ids.as_mut_ptr() as *mut c_void,
                    self.topk_ids_d.as_ptr(),
                    ids.len() * 4,
                    hip_sys::hipMemcpyKind::hipMemcpyDeviceToHost,
                    self.stream,
                )
            },
            "hipMemcpyAsync topk ids",
        )?;
        ckh(
            unsafe {
                hip_sys::hipMemcpyAsync(
                    vals.as_mut_ptr() as *mut c_void,
                    self.topk_vals_d.as_ptr(),
                    vals.len() * 4,
                    hip_sys::hipMemcpyKind::hipMemcpyDeviceToHost,
                    self.stream,
                )
            },
            "hipMemcpyAsync topk vals",
        )?;
        ckh(
            unsafe {
                hip_sys::hipMemcpyAsync(
                    maxes.as_mut_ptr() as *mut c_void,
                    self.topk_max_d.as_ptr(),
                    maxes.len() * 4,
                    hip_sys::hipMemcpyKind::hipMemcpyDeviceToHost,
                    self.stream,
                )
            },
            "hipMemcpyAsync topk max",
        )?;
        ckh(
            unsafe {
                hip_sys::hipMemcpyAsync(
                    sums.as_mut_ptr() as *mut c_void,
                    self.topk_sum_d.as_ptr(),
                    sums.len() * 4,
                    hip_sys::hipMemcpyKind::hipMemcpyDeviceToHost,
                    self.stream,
                )
            },
            "hipMemcpyAsync topk sum",
        )?;
        ckh(
            unsafe { hip_sys::hipStreamSynchronize(self.stream) },
            "hipStreamSynchronize topk",
        )?;
        Ok((ids, vals, maxes, sums))
    }

    /// Builds the exact filtered sparse probability distribution from GPU top-128 candidates,
    /// returning `None` if the active probability mass spills past rank 128 (triggering full-logit fallback).
    fn dist_from_topk128(
        ids: &[i32],
        vals: &[f32],
        row_max: f32,
        row_sum_exp: f32,
        samp: &SampCfg,
        out_ids: &mut Vec<i32>,
        out_p: &mut Vec<f64>,
    ) -> bool {
        const K: usize = 128;
        out_ids.clear();
        out_p.clear();
        if ids.is_empty() || !row_max.is_finite() {
            return false;
        }
        let inv_t = 1.0 / (samp.temp as f64);
        let k_limit = if samp.top_k > 0 && (samp.top_k as usize) <= K {
            samp.top_k as usize
        } else {
            K
        };
        let mut w = [0.0f64; K];
        let mut sum_k = 0.0f64;
        for j in 0..k_limit {
            if ids[j] < 0 {
                break;
            }
            let e = (((vals[j] - row_max) as f64) * inv_t).exp();
            w[j] = e;
            sum_k += e;
        }
        let exact_topk = samp.top_k > 0 && (samp.top_k as usize) <= K;
        let exact_minp = samp.min_p > 0.0 && w[k_limit.saturating_sub(1)] < (samp.min_p as f64);
        let exact_topp = samp.top_p > 0.0
            && samp.top_p < 1.0
            && row_sum_exp > 0.0
            && sum_k >= (samp.top_p as f64) * (row_sum_exp as f64);
        if !exact_topk && !exact_minp && !exact_topp {
            return false;
        }

        // Apply min_p relative to max_p (w[0] == 1.0)
        let min_p = (samp.min_p as f64).max(0.0);
        let mut kept = 0usize;
        let mut z = 0.0f64;
        for j in 0..k_limit {
            if ids[j] < 0 {
                break;
            }
            if j > 0 && min_p > 0.0 && w[j] < min_p {
                break;
            }
            out_ids.push(ids[j]);
            out_p.push(w[j]);
            z += w[j];
            kept += 1;
        }
        if kept == 0 || z <= 0.0 {
            out_ids.clear();
            out_p.clear();
            out_ids.push(ids[0].max(0));
            out_p.push(1.0);
            return true;
        }

        // Apply top_p nucleus truncation
        if samp.top_p > 0.0 && samp.top_p < 1.0 {
            let cut = (samp.top_p as f64) * z;
            let mut cum = 0.0f64;
            let mut n_nuc = 0usize;
            for &pj in out_p.iter() {
                cum += pj;
                n_nuc += 1;
                if cum >= cut {
                    break;
                }
            }
            out_ids.truncate(n_nuc.max(1));
            out_p.truncate(n_nuc.max(1));
            z = out_p.iter().sum();
        }

        let inv_z = if z > 0.0 { 1.0 / z } else { 1.0 };
        for pj in out_p.iter_mut() {
            *pj *= inv_z;
        }
        true
    }

    fn draw_sparse(ids: &[i32], p: &[f64], tot: f64, rng: &mut Mt19937_64) -> i32 {
        let mut r = rng.uniform_01() * tot;
        for (&id, &pj) in ids.iter().zip(p.iter()) {
            r -= pj;
            if r <= 0.0 {
                return id;
            }
        }
        *ids.last().unwrap_or(&0)
    }

    /// Fast GPU-accelerated temperature/top-k/top-p/min-p sampling for row `row` (zero full-vocab D2H).
    /// Falls back cleanly to full host logits when penalties are active or mass spills past top-128.
    pub fn sample_row_gpu(
        &mut self,
        row: usize,
        samp: &SampCfg,
        hist: &[i32],
        rng: &mut Mt19937_64,
    ) -> Result<i32> {
        if samp.is_greedy() && !samp.has_penalties(hist) {
            return if row == 0 {
                self.greedy_argmax()
            } else {
                let v = self.greedy_argmax_batch(row + 1)?;
                Ok(v[row])
            };
        }
        if !samp.has_penalties(hist) && samp.temp > 0.0 {
            let (ids, vals, maxes, sums) = self.gpu_topk128_rows(row, 1, 1.0 / samp.temp)?;
            if !maxes[0].is_finite() || !sums[0].is_finite() || sums[0] <= 0.0 {
                return Err(CoreError::KernelError {
                    code: -99,
                    message: format!("nonfinite logits (max={}, sum={})", maxes[0], sums[0]),
                });
            }
            let mut c_ids = Vec::with_capacity(128);
            let mut c_p = Vec::with_capacity(128);
            if Self::dist_from_topk128(&ids, &vals, maxes[0], sums[0], samp, &mut c_ids, &mut c_p) {
                return Ok(Self::draw_sparse(&c_ids, &c_p, 1.0, rng));
            }
        }
        let logits = self.host_logits_row(row)?;
        if !logits.iter().any(|v| v.is_finite()) || logits.iter().any(|v| v.is_nan()) {
            return Err(CoreError::KernelError {
                code: -99,
                message: "nonfinite logits".to_string(),
            });
        }
        Ok(sample_from_logits(logits, samp, hist, rng))
    }

    /// Fast GPU-accelerated speculative verification (`decide_sampled`) for rows `row0..row0+drafts.len()+1`.
    /// Transfers only `~1 KiB/row` instead of `512 KiB/row`; falls back to full logits if penalties are
    /// active or any row's distribution spills past top-128.
    pub fn decide_sampled_gpu(
        &mut self,
        row0: usize,
        drafts: &[i32],
        samp: &SampCfg,
        hist: &mut Vec<i32>,
        rng: &mut Mt19937_64,
    ) -> Result<(usize, i32)> {
        self.decide_sampled_gpu_with_q(row0, drafts, None, samp, hist, rng)
    }

    /// Fast GPU-accelerated speculative verification with optional full proposal distribution `q_draft(step, tok)`.
    ///
    /// Delegates row-level rejection sampling to [`talus_spec::sampling::decide_sparse_row`] so
    /// GPU top-128 verification and host `decide_sampled` fallback obey identical exactness rules.
    #[allow(clippy::too_many_arguments)]
    pub fn decide_sampled_gpu_with_q(
        &mut self,
        row0: usize,
        drafts: &[i32],
        q_draft: Option<&dyn Fn(usize, i32) -> f64>,
        samp: &SampCfg,
        hist: &mut Vec<i32>,
        rng: &mut Mt19937_64,
    ) -> Result<(usize, i32)> {
        const K: usize = 128;
        let nd = drafts.len();
        let wlen = nd + 1;
        if !samp.has_penalties(hist) && samp.temp > 0.0 {
            let (ids, vals, maxes, sums) = self.gpu_topk128_rows(row0, wlen, 1.0 / samp.temp)?;
            if maxes.iter().any(|v| !v.is_finite())
                || sums.iter().any(|v| !v.is_finite() || *v <= 0.0)
            {
                return Err(CoreError::KernelError {
                    code: -99,
                    message: "nonfinite logits".to_string(),
                });
            }
            // Pre-build all rows' sparse distributions; if any spills past top-128, fall back cleanly
            // BEFORE consuming any RNG draws so host fallback stays exact!
            let mut row_ids: Vec<Vec<i32>> = Vec::with_capacity(wlen);
            let mut row_p: Vec<Vec<f64>> = Vec::with_capacity(wlen);
            let mut all_exact = true;
            for r in 0..wlen {
                let mut ci = Vec::with_capacity(64);
                let mut cp = Vec::with_capacity(64);
                if !Self::dist_from_topk128(
                    &ids[r * K..(r + 1) * K],
                    &vals[r * K..(r + 1) * K],
                    maxes[r],
                    sums[r],
                    samp,
                    &mut ci,
                    &mut cp,
                ) {
                    all_exact = false;
                    break;
                }
                row_ids.push(ci);
                row_p.push(cp);
            }
            if all_exact {
                let mut acc = 0usize;
                for i in 0..nd {
                    let draft_tok = drafts[i];
                    let ci = &row_ids[i];
                    let cp = &mut row_p[i];
                    let q_row = q_draft.map(|f| move |tok: i32| f(i, tok));
                    let q_ref: Option<&dyn Fn(i32) -> f64> =
                        q_row.as_ref().map(|f| f as &dyn Fn(i32) -> f64);
                    match decide_sparse_row(ci, cp, draft_tok, q_ref, rng) {
                        SpecRowDecision::Accept => {
                            acc += 1;
                            hist.push(draft_tok);
                        }
                        SpecRowDecision::Reject(b_tok) => {
                            hist.push(b_tok);
                            return Ok((acc, b_tok));
                        }
                    }
                }
                // All drafts accepted: sample bonus from final row
                let b_tok = Self::draw_sparse(&row_ids[nd], &row_p[nd], 1.0, rng);
                hist.push(b_tok);
                return Ok((acc, b_tok));
            }
        }
        let n_vocab = self.weights.hp.n_vocab as i32;
        let logits = self.host_logits_range(row0, wlen)?;
        if logits.iter().any(|v| v.is_nan()) {
            return Err(CoreError::KernelError {
                code: -99,
                message: "nonfinite logits".to_string(),
            });
        }
        let mut acc = 0usize;
        let b_tok = decide_sampled(
            logits, n_vocab, drafts, nd, samp, hist, rng, &mut acc, q_draft,
        );
        Ok((acc, b_tok))
    }

    /// Greedy Tree-DFlash2 verification over `logits_d[0..tree.len()]`.
    pub fn decide_tree_greedy_gpu(&mut self, tree: &SpecTree) -> Result<TreeOutcome> {
        let argmaxes = self.greedy_argmax_batch(tree.len())?;
        Ok(decide_tree_greedy(tree, &argmaxes))
    }

    /// Exact GPU-accelerated multi-branch speculative rejection sampling over a [`SpecTree`].
    ///
    /// Uses `gpu_topk128_rows` + [`talus_spec::decide_tree_sampled`] when penalties are inactive
    /// and every node's distribution fits in top-128; otherwise falls back cleanly to exact
    /// path-wise host `make_dist_sparse` (preserving exact repetition/frequency/presence penalties).
    pub fn decide_tree_sampled_gpu(
        &mut self,
        tree: &SpecTree,
        samp: &SampCfg,
        hist: &mut Vec<i32>,
        rng: &mut Mt19937_64,
    ) -> Result<TreeOutcome> {
        const K: usize = 128;
        let n = tree.len();
        if !samp.has_penalties(hist) && samp.temp > 0.0 {
            let (ids, vals, maxes, sums) = self.gpu_topk128_rows(0, n, 1.0 / samp.temp)?;
            if maxes.iter().any(|v| !v.is_finite())
                || sums.iter().any(|v| !v.is_finite() || *v <= 0.0)
            {
                return Err(CoreError::KernelError {
                    code: -99,
                    message: "nonfinite logits".to_string(),
                });
            }
            let mut row_ids: Vec<Vec<i32>> = Vec::with_capacity(n);
            let mut row_p: Vec<Vec<f64>> = Vec::with_capacity(n);
            let mut all_exact = true;
            for r in 0..n {
                let mut ci = Vec::with_capacity(64);
                let mut cp = Vec::with_capacity(64);
                if !Self::dist_from_topk128(
                    &ids[r * K..(r + 1) * K],
                    &vals[r * K..(r + 1) * K],
                    maxes[r],
                    sums[r],
                    samp,
                    &mut ci,
                    &mut cp,
                ) {
                    all_exact = false;
                    break;
                }
                row_ids.push(ci);
                row_p.push(cp);
            }
            if all_exact {
                let outcome = decide_tree_sampled(tree, &row_ids, &row_p, rng);
                for &tok in outcome.path_tokens.iter().skip(1) {
                    hist.push(tok);
                }
                hist.push(outcome.bonus_token);
                return Ok(outcome);
            }
        }

        // Exact host fallback (handles penalties + distributions spilling past top-128).
        let n_vocab = self.weights.hp.n_vocab as i32;
        let nv = self.weights.hp.n_vocab;
        let logits = self.host_logits_range(0, n)?;
        if logits.iter().any(|v| v.is_nan()) {
            return Err(CoreError::KernelError {
                code: -99,
                message: "nonfinite logits".to_string(),
            });
        }
        let mut path_nodes = vec![0usize];
        let mut path_tokens = vec![tree.tokens[0]];
        let mut cur = 0usize;
        let mut ci = Vec::new();
        let mut cp = Vec::new();
        loop {
            let row = &logits[cur * nv..(cur + 1) * nv];
            make_dist_sparse(row, n_vocab, samp, hist, &mut ci, &mut cp);
            let mut rem_sum: f64 = cp.iter().sum();
            let cur_i32 = cur as i32;
            let mut accepted_child: Option<usize> = None;
            for c in (cur + 1)..n {
                if tree.parent[c] != cur_i32 {
                    continue;
                }
                if rem_sum <= 0.0 {
                    break;
                }
                let c_tok = tree.tokens[c];
                let mut p_c = 0.0f64;
                let mut pos_c: Option<usize> = None;
                for (k, &id) in ci.iter().enumerate() {
                    if id == c_tok {
                        p_c = cp[k];
                        pos_c = Some(k);
                        break;
                    }
                }
                if p_c <= 0.0 {
                    continue;
                }
                if p_c >= rem_sum || rng.uniform_01() * rem_sum < p_c {
                    accepted_child = Some(c);
                    break;
                }
                if let Some(k) = pos_c {
                    cp[k] = 0.0;
                }
                rem_sum = (rem_sum - p_c).max(0.0);
            }
            if let Some(next_node) = accepted_child {
                let tok = tree.tokens[next_node];
                path_nodes.push(next_node);
                path_tokens.push(tok);
                hist.push(tok);
                cur = next_node;
            } else {
                let bonus = if rem_sum > 0.0 {
                    Self::draw_sparse(&ci, &cp, rem_sum, rng)
                } else {
                    make_dist_sparse(row, n_vocab, samp, hist, &mut ci, &mut cp);
                    Self::draw_sparse(&ci, &cp, 1.0, rng)
                };
                hist.push(bonus);
                let accepted = path_nodes.len() - 1;
                return Ok(TreeOutcome {
                    path_nodes,
                    path_tokens,
                    bonus_token: bonus,
                    accepted,
                });
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{check_shared_kv_capacity_plan, kv_format_name, kv_row_bytes};

    #[test]
    fn shared_batch_plan_checks_every_replacement() {
        // Session 0 replaces 100 rows with 128, then session 1 adds 64: 128 -> 156 -> 220.
        let replacements = [(0, 100, 128), (1, 0, 64)];
        assert_eq!(
            check_shared_kv_capacity_plan(128, &replacements, 220).unwrap(),
            220
        );
        let err = check_shared_kv_capacity_plan(128, &replacements, 219).unwrap_err();
        assert!(matches!(
            err,
            talus_core_api::CoreError::InvalidArgument { ref reason }
                if reason.starts_with("KV pool full")
        ));
    }

    #[test]
    fn kv_row_bytes_matches_kernel_layouts() {
        // head_dim = 256 (the only geometry the quantized kernels accept). Mirrors
        // KV_INT8_ROW_BYTES / KV_Q4_ROW_BYTES and the F16 path in nemochonk_attn.cu.
        assert_eq!(kv_row_bytes(0, false, 256), 512); // fp16 K
        assert_eq!(kv_row_bytes(0, true, 256), 512); // fp16 V
        assert_eq!(kv_row_bytes(1, false, 256), 264); // int8: 4 fp16 scales + 256 codes
        assert_eq!(kv_row_bytes(1, true, 256), 264);
        assert_eq!(kv_row_bytes(2, false, 256), 144); // q4_0: 8 ggml blocks x 18 B
        assert_eq!(kv_row_bytes(2, true, 256), 144);
        assert_eq!(kv_row_bytes(3, false, 256), 264); // k8v4: int8 K
        assert_eq!(kv_row_bytes(3, true, 256), 144); // k8v4: rotated q4_0 V
    }

    #[test]
    fn kv_format_name_round_trips_cli_values() {
        assert_eq!(kv_format_name(0), "fp16");
        assert_eq!(kv_format_name(1), "int8");
        assert_eq!(kv_format_name(2), "q4_0");
        assert_eq!(kv_format_name(3), "k8v4");
        assert_eq!(kv_format_name(9), "fp16"); // unknown falls back like the kernels' default arm
    }
}
