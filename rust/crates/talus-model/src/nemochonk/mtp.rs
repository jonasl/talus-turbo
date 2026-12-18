//! NemoChonk native MTP (Multi-Token Prediction) 1-layer MoE speculative draft head loader.
//!
//! Loads the 27 `blk.<n_layer>.*` tensors from either a standalone MTP GGUF
//! (`mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE.gguf`) or a combined trunk+MTP GGUF,
//! sharing `token_embd.weight` and `output.weight` with the trunk to save ~1.65 GiB VRAM.

use std::collections::HashMap;
use std::ffi::c_void;
use std::fs::File;
use std::os::unix::io::AsRawFd;
use std::path::Path;

use talus_core_api::{CoreError, Result};
use talus_gguf::{GgufModel, TensorEntry, TensorLocation};

use super::ffi::{hipStream_t, DevBuf, Tkn};
use super::weights::{DevTensor, NemochonkHparams, TrunkQuant};

const ALIGN: usize = 4096;

fn align_up(v: usize, align: usize) -> usize {
    (v + align - 1) & !(align - 1)
}

/// Device-resident weights for the single NemoChonk MTP block (`blk.40.*`).
pub struct NemochonkMtpWeights {
    pub block_idx: usize,
    pub n_ff_exp: usize,
    // NextN projection & norms
    pub enorm: DevTensor,
    pub hnorm: DevTensor,
    pub eh_proj: DevTensor,
    pub shared_head_norm: DevTensor,
    // NoPE MQA + DSA indexer
    pub attn_norm: DevTensor,
    pub wq: DevTensor,
    pub wk: DevTensor,
    pub wv: DevTensor,
    pub wo: DevTensor,
    pub idx_q_norm: DevTensor,
    pub idx_q_norm_b: DevTensor,
    pub idx_k_norm: DevTensor,
    pub idx_k_norm_b: DevTensor,
    pub idx_q_b: DevTensor,
    pub idx_k: DevTensor,
    pub idx_proj: DevTensor,
    // Latent MoE + shared expert (standard residual, optional pre_exp_norm shortcut)
    pub ffn_norm: DevTensor,
    pub pre_exp_norm: Option<DevTensor>,
    pub gate_inp: DevTensor,
    pub exp_probs_b: DevTensor,
    pub latent_down: DevTensor,
    pub latent_up: DevTensor,
    pub routed_norm: DevTensor,
    pub up_exps: DevTensor,
    pub down_exps: DevTensor,
    pub up_shexp: DevTensor,
    pub down_shexp: DevTensor,
    _arena: DevBuf,
    pub total_bytes: usize,
}

const REQUIRED_MTP_SUFFIXES: &[&str] = &[
    "nextn.enorm.weight",
    "nextn.hnorm.weight",
    "nextn.eh_proj.weight",
    "nextn.shared_head_norm.weight",
    "attn_norm.weight",
    "attn_q.weight",
    "attn_k.weight",
    "attn_v.weight",
    "attn_output.weight",
    "indexer.q_norm.weight",
    "indexer.q_norm.bias",
    "indexer.k_norm.weight",
    "indexer.k_norm.bias",
    "indexer.attn_q_b.weight",
    "indexer.attn_k.weight",
    "indexer.proj.weight",
    "ffn_norm.weight",
    "ffn_gate_inp.weight",
    "exp_probs_b.bias",
    "ffn_latent_down.weight",
    "ffn_latent_up.weight",
    "ffn_routed_norm.weight",
    "ffn_up_exps.weight",
    "ffn_down_exps.weight",
    "ffn_up_shexp.weight",
    "ffn_down_shexp.weight",
];

/// Validates that `path` contains a NemoChonk MTP block and returns `(block_idx, n_ff_exp, bytes)`.
pub fn validate_mtp_gguf(
    path: &Path,
    trunk_hp: &NemochonkHparams,
) -> Result<(usize, usize, usize)> {
    let g = GgufModel::open(path)?;
    let hp = NemochonkHparams::from_gguf(&g)?;
    if hp.n_layer_nextn == 0 {
        return Err(CoreError::InvalidArgument {
            reason: format!(
                "nemochonk mtp: {} has nextn_predict_layers=0",
                path.display()
            ),
        });
    }
    if hp.n_embd != trunk_hp.n_embd
        || hp.n_vocab != trunk_hp.n_vocab
        || hp.n_head != trunk_hp.n_head
        || hp.head_dim != trunk_hp.head_dim
        || hp.n_expert != trunk_hp.n_expert
        || hp.moe_latent_size != trunk_hp.moe_latent_size
    {
        return Err(CoreError::InvalidArgument {
            reason: format!(
                "nemochonk mtp: {} geometry does not match trunk",
                path.display()
            ),
        });
    }
    let block_idx = hp.n_layer;
    let n_ff_exp = match hp.ffns[block_idx] {
        super::weights::FfnKind::Moe { n_ff_exp } => n_ff_exp,
        _ => {
            return Err(CoreError::InvalidArgument {
                reason: format!("nemochonk mtp: blk.{block_idx} is not an MoE block"),
            });
        }
    };
    let mut total = 0usize;
    for suf in REQUIRED_MTP_SUFFIXES {
        let name = format!("blk.{block_idx}.{suf}");
        let (e, _) = g
            .find_tensor(&name)
            .ok_or_else(|| CoreError::InvalidArgument {
                reason: format!("nemochonk mtp: missing tensor {name}"),
            })?;
        total += align_up(e.byte_size as usize, ALIGN);
    }
    if let Some((e, _)) = g.find_tensor(&format!("blk.{block_idx}.ffn_pre_exp_norm.weight")) {
        total += align_up(e.byte_size as usize, ALIGN);
    }
    Ok((block_idx, n_ff_exp, total))
}

impl NemochonkMtpWeights {
    pub fn load(
        path: &Path,
        trunk_hp: &NemochonkHparams,
        trunk_quant: TrunkQuant,
        tkn: &Tkn,
        stream: hipStream_t,
    ) -> Result<Self> {
        let (block_idx, n_ff_exp, _raw_aligned) = validate_mtp_gguf(path, trunk_hp)?;
        let g = GgufModel::open(path)?;

        let mut names: Vec<String> = REQUIRED_MTP_SUFFIXES
            .iter()
            .map(|s| format!("blk.{block_idx}.{s}"))
            .collect();
        let pre_exp_name = format!("blk.{block_idx}.ffn_pre_exp_norm.weight");
        let has_pre_exp = g.find_tensor(&pre_exp_name).is_some();
        if has_pre_exp {
            names.push(pre_exp_name.clone());
        }

        let mut entries: Vec<(String, TensorEntry, TensorLocation, u32)> =
            Vec::with_capacity(names.len());
        let mut total_aligned = 0usize;
        let mut any_requant = false;
        let mut saved_bytes = 0usize;
        for name in names {
            let (e, loc) = g
                .find_tensor(&name)
                .ok_or_else(|| CoreError::InvalidArgument {
                    reason: format!("nemochonk mtp: missing tensor {name}"),
                })?;
            let (t_qt, t_bytes) = trunk_quant.target_bytes(&name, e);
            if t_qt != e.qtype as u32 {
                any_requant = true;
                saved_bytes += (e.byte_size as usize).saturating_sub(t_bytes);
            }
            total_aligned += align_up(t_bytes, ALIGN);
            entries.push((name, e.clone(), loc, t_qt));
        }

        let arena = DevBuf::alloc(total_aligned)?;
        let base_ptr = arena.as_mut_ptr() as *mut u8;

        let shards = g.shards();
        let mut files: Vec<File> = Vec::with_capacity(shards.len());
        let mut data_offsets: Vec<u64> = Vec::with_capacity(shards.len());
        for shard in shards {
            let sp = shard.path().ok_or_else(|| CoreError::InvalidArgument {
                reason: "nemochonk mtp: shard has no path".into(),
            })?;
            files.push(File::open(sp).map_err(|e| CoreError::InvalidArgument {
                reason: format!("nemochonk mtp: open {}: {e}", sp.display()),
            })?);
            data_offsets.push(shard.data_start());
        }

        const CHUNK: usize = 64 * 1024 * 1024;
        let mut stage = vec![0u8; CHUNK];
        let dev_stage = if any_requant {
            Some(DevBuf::alloc(CHUNK)?)
        } else {
            None
        };
        let mut map: HashMap<String, DevTensor> = HashMap::with_capacity(entries.len());
        let mut cur_off = 0usize;

        for (name, e, loc, t_qt) in &entries {
            cur_off = align_up(cur_off, ALIGN);
            let bytes = e.byte_size as usize;
            let dst = unsafe { base_ptr.add(cur_off) };
            let file = &files[loc.shard_idx];
            let start_pos = data_offsets[loc.shard_idx] + loc.offset;
            let req_ctx = dev_stage.as_ref().map(|ds| (ds, tkn, stream));
            let (qtype, final_bytes) = super::weights::upload_tensor_maybe_requant(
                file, start_pos, name, e, *t_qt, dst, &mut stage, req_ctx,
            )?;
            #[cfg(target_os = "linux")]
            unsafe {
                unsafe extern "C" {
                    fn posix_fadvise(fd: i32, offset: i64, len: i64, advice: i32) -> i32;
                }
                const POSIX_FADV_DONTNEED: i32 = 4;
                let _ = posix_fadvise(
                    file.as_raw_fd(),
                    start_pos as i64,
                    bytes as i64,
                    POSIX_FADV_DONTNEED,
                );
            }
            map.insert(
                name.clone(),
                DevTensor {
                    ptr: dst as *const c_void,
                    qtype,
                    bytes: final_bytes,
                },
            );
            cur_off += final_bytes;
        }
        if any_requant {
            eprintln!(
                "talus-nemochonk: mtp trunk_quant={trunk_quant:?} saved {:.1} MiB ({:.1} MiB total)",
                saved_bytes as f64 / (1024.0 * 1024.0),
                total_aligned as f64 / (1024.0 * 1024.0),
            );
        }

        let bget = |s: &str| -> DevTensor {
            *map.get(&format!("blk.{block_idx}.{s}"))
                .expect("validated MTP tensor")
        };

        Ok(Self {
            block_idx,
            n_ff_exp,
            enorm: bget("nextn.enorm.weight"),
            hnorm: bget("nextn.hnorm.weight"),
            eh_proj: bget("nextn.eh_proj.weight"),
            shared_head_norm: bget("nextn.shared_head_norm.weight"),
            attn_norm: bget("attn_norm.weight"),
            wq: bget("attn_q.weight"),
            wk: bget("attn_k.weight"),
            wv: bget("attn_v.weight"),
            wo: bget("attn_output.weight"),
            idx_q_norm: bget("indexer.q_norm.weight"),
            idx_q_norm_b: bget("indexer.q_norm.bias"),
            idx_k_norm: bget("indexer.k_norm.weight"),
            idx_k_norm_b: bget("indexer.k_norm.bias"),
            idx_q_b: bget("indexer.attn_q_b.weight"),
            idx_k: bget("indexer.attn_k.weight"),
            idx_proj: bget("indexer.proj.weight"),
            ffn_norm: bget("ffn_norm.weight"),
            pre_exp_norm: has_pre_exp.then(|| bget("ffn_pre_exp_norm.weight")),
            gate_inp: bget("ffn_gate_inp.weight"),
            exp_probs_b: bget("exp_probs_b.bias"),
            latent_down: bget("ffn_latent_down.weight"),
            latent_up: bget("ffn_latent_up.weight"),
            routed_norm: bget("ffn_routed_norm.weight"),
            up_exps: bget("ffn_up_exps.weight"),
            down_exps: bget("ffn_down_exps.weight"),
            up_shexp: bget("ffn_up_shexp.weight"),
            down_shexp: bget("ffn_down_shexp.weight"),
            _arena: arena,
            total_bytes: total_aligned,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nemochonk::weights::validate_trunk_gguf;

    #[test]
    fn real_nemochonk_mtp_gguf_validates_when_present() {
        let trunk = Path::new("/home/jlo/hf/loom-fun/NemoChonk-Nano-95B-A7B-Preview-GGUF/NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE.gguf");
        let mtp = Path::new("/home/jlo/hf/loom-fun/NemoChonk-Nano-95B-A7B-Preview-GGUF/mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE.gguf");
        if !trunk.exists() || !mtp.exists() {
            return;
        }
        let (hp, _) = validate_trunk_gguf(trunk).expect("trunk");
        let (blk, n_ff_exp, bytes) = validate_mtp_gguf(mtp, &hp).expect("mtp");
        assert_eq!(blk, 40);
        assert_eq!(n_ff_exp, 4096);
        // 27 MTP block tensors (skipping duplicate tok_embd & output) ~1.67 GiB
        assert!(bytes > 1_500_000_000 && bytes < 2_000_000_000);
    }
}
