//! Unified GPU KV-cache buffer owner (`GpuKvBuffers`) and host-RAM snapshot (`ParkedKvBuffers`)
//! parameterized by [`KvGeometry`].
//!
//! Shared across pure-Rust engines so SWA ring allocation, lazy doubling of global KV + split
//! scale buffers (including asymmetric K/V row sizes such as `rht_k4v2`), D2D growth, D2H park,
//! H2D restore, and exact byte accounting live in one place instead of per-engine copies.

use std::ffi::c_void;

use hip_sys::{
    hipError_t, hipMemcpy, hipMemcpyAsync, hipMemcpyDeviceToDevice, hipMemcpyDeviceToHost,
    hipMemcpyHostToDevice, hipStreamSynchronize, hipStream_t,
};
use talus_core_api::{CoreError, KvFormat, Result};
use talus_hip::DevBuf;

fn hip_err(err: hipError_t, op: &str) -> Result<()> {
    if err.is_success() {
        Ok(())
    } else {
        Err(CoreError::HipError {
            code: err.code(),
            message: format!("kv_cache HIP {op} failed: {}", hip_sys::error_string(err)),
        })
    }
}

/// Geometry and quantization format of one engine's per-session KV cache.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KvGeometry {
    /// Number of sliding-window (SWA) attention layers/visits (always stored in FP16 rings).
    pub n_swa: usize,
    /// Number of full-context (global) attention layers/visits (stored in [`Self::format`]).
    pub n_global: usize,
    /// Number of KV heads per layer.
    pub n_kv: usize,
    /// Head dimension (e.g. 128 or 256).
    pub head_dim: usize,
    /// Physical ring capacity in tokens for SWA layers.
    pub swa_ring: usize,
    /// Quantization format for global layers.
    pub format: KvFormat,
}

impl KvGeometry {
    /// Total elements per token across KV heads (`n_kv * head_dim`).
    #[inline]
    pub const fn kv_dim(self) -> usize {
        self.n_kv * self.head_dim
    }

    /// Number of 64-element scale groups per token across KV heads.
    #[inline]
    pub const fn n_scale_groups(self) -> usize {
        self.n_kv * (self.head_dim / 64)
    }

    /// Bytes per SWA ring buffer (`swa_ring * kv_dim * 2`, FP16).
    #[inline]
    pub const fn swa_ring_bytes(self) -> usize {
        self.swa_ring * self.kv_dim() * 2
    }

    /// Payload bytes per token row for global K (`is_v = false`) or V (`is_v = true`).
    #[inline]
    pub const fn global_row_bytes(self, is_v: bool) -> usize {
        self.format.split_row_bytes(self.kv_dim(), is_v)
    }

    /// Scale bytes per token row for global K or V (FP16 scale per 64 elements).
    #[inline]
    pub const fn global_scale_row_bytes(self) -> usize {
        if self.format.has_split_scales() {
            self.n_scale_groups() * 2
        } else {
            0
        }
    }
}

/// Host-RAM snapshot of a session's GPU KV buffers (SWA rings + populated global rows + scales).
#[derive(Debug, Clone, Default)]
pub struct ParkedKvBuffers {
    pub k_swa: Vec<Vec<u8>>,
    pub v_swa: Vec<Vec<u8>>,
    pub k_glob: Vec<Vec<u8>>,
    pub v_glob: Vec<Vec<u8>>,
    pub ks_glob: Vec<Vec<u8>>,
    pub vs_glob: Vec<Vec<u8>>,
}

impl ParkedKvBuffers {
    /// Total host-RAM bytes held by this parked KV snapshot.
    pub fn bytes(&self) -> usize {
        let sum = |v: &[Vec<u8>]| -> usize { v.iter().map(Vec::len).sum() };
        sum(&self.k_swa)
            + sum(&self.v_swa)
            + sum(&self.k_glob)
            + sum(&self.v_glob)
            + sum(&self.ks_glob)
            + sum(&self.vs_glob)
    }
}

/// Reusable per-session GPU KV buffer owner (SWA FP16 rings + lazily-growing global K/V + scales).
pub struct GpuKvBuffers {
    pub k_swa: Vec<DevBuf>,
    pub v_swa: Vec<DevBuf>,
    pub k_glob: Vec<DevBuf>,
    pub v_glob: Vec<DevBuf>,
    pub ks_glob: Vec<DevBuf>,
    pub vs_glob: Vec<DevBuf>,
    pub global_cap: usize,
    pub swa_ring: usize,
    pub allocated: bool,
    pub kv_bytes: usize,
}

impl GpuKvBuffers {
    /// Construct an empty (zero-VRAM) KV buffer set; buffers allocate lazily on first use.
    pub fn empty(swa_ring: usize) -> Self {
        Self {
            k_swa: Vec::new(),
            v_swa: Vec::new(),
            k_glob: Vec::new(),
            v_glob: Vec::new(),
            ks_glob: Vec::new(),
            vs_glob: Vec::new(),
            global_cap: 0,
            swa_ring,
            allocated: false,
            kv_bytes: 0,
        }
    }

    /// Allocate SWA rings and initial global buffers if not yet allocated.
    /// Returns `Ok(true)` if freshly allocated (so callers can invalidate captured HIP graphs).
    pub fn alloc_base_exact(
        &mut self,
        geom: KvGeometry,
        init_global_cap: usize,
        stream: hipStream_t,
    ) -> Result<bool> {
        if self.allocated {
            return Ok(false);
        }
        let swa_bytes = geom.swa_ring_bytes();
        let mut bytes = 0usize;
        self.k_swa.clear();
        self.v_swa.clear();
        for _ in 0..geom.n_swa {
            let kb = DevBuf::alloc_zeroed(swa_bytes)?;
            let vb = DevBuf::alloc_zeroed(swa_bytes)?;
            bytes += kb.bytes() + vb.bytes();
            self.k_swa.push(kb);
            self.v_swa.push(vb);
        }
        self.swa_ring = geom.swa_ring;
        self.kv_bytes = bytes;
        self.global_cap = 0;
        self.allocated = true;
        if init_global_cap > 0 {
            let _ = self.resize_global_cap(geom, init_global_cap, 0, stream)?;
        }
        Ok(true)
    }

    /// Resize global K/V (+ split scale) buffers to **exactly** `new_cap` rows, copying
    /// `0..copy_rows` via D2D `hipMemcpyAsync`. Failure-atomic: old buffers remain untouched if
    /// allocation fails.
    ///
    /// Growth sizing policy lives in `talus_mem::kv::plan_kv_growth` — never inside this buffer
    /// owner.
    pub fn resize_global_cap(
        &mut self,
        geom: KvGeometry,
        new_cap: usize,
        copy_rows: usize,
        stream: hipStream_t,
    ) -> Result<bool> {
        if new_cap == self.global_cap {
            return Ok(false);
        }
        if new_cap == 0 {
            let _ = self.release();
            return Ok(true);
        }
        let k_row_b = geom.global_row_bytes(false);
        let v_row_b = geom.global_row_bytes(true);
        let s_row_b = geom.global_scale_row_bytes();
        let has_scales = geom.format.has_split_scales();
        let copy_n = copy_rows.min(self.global_cap).min(new_cap);

        let mut new_k = Vec::with_capacity(geom.n_global);
        let mut new_v = Vec::with_capacity(geom.n_global);
        let mut new_ks = Vec::new();
        let mut new_vs = Vec::new();

        for g in 0..geom.n_global {
            let kb = DevBuf::alloc(new_cap * k_row_b)?;
            let vb = DevBuf::alloc(new_cap * v_row_b)?;
            if copy_n > 0 && g < self.k_glob.len() {
                unsafe {
                    hip_err(
                        hipMemcpyAsync(
                            kb.as_mut_ptr(),
                            self.k_glob[g].as_ptr(),
                            copy_n * k_row_b,
                            hipMemcpyDeviceToDevice,
                            stream,
                        ),
                        "resize k_glob",
                    )?;
                    hip_err(
                        hipMemcpyAsync(
                            vb.as_mut_ptr(),
                            self.v_glob[g].as_ptr(),
                            copy_n * v_row_b,
                            hipMemcpyDeviceToDevice,
                            stream,
                        ),
                        "resize v_glob",
                    )?;
                }
            }
            new_k.push(kb);
            new_v.push(vb);

            if has_scales {
                let ksb = DevBuf::alloc(new_cap * s_row_b)?;
                let vsb = DevBuf::alloc(new_cap * s_row_b)?;
                if copy_n > 0 && g < self.ks_glob.len() {
                    let copy_sb = copy_n * s_row_b;
                    unsafe {
                        hip_err(
                            hipMemcpyAsync(
                                ksb.as_mut_ptr(),
                                self.ks_glob[g].as_ptr(),
                                copy_sb,
                                hipMemcpyDeviceToDevice,
                                stream,
                            ),
                            "resize ks_glob",
                        )?;
                        hip_err(
                            hipMemcpyAsync(
                                vsb.as_mut_ptr(),
                                self.vs_glob[g].as_ptr(),
                                copy_sb,
                                hipMemcpyDeviceToDevice,
                                stream,
                            ),
                            "resize vs_glob",
                        )?;
                    }
                }
                new_ks.push(ksb);
                new_vs.push(vsb);
            }
        }
        if copy_n > 0 {
            unsafe {
                hip_err(hipStreamSynchronize(stream), "sync resize kv")?;
            }
        }
        let old_glob_b: usize = self.k_glob.iter().map(DevBuf::bytes).sum::<usize>()
            + self.v_glob.iter().map(DevBuf::bytes).sum::<usize>()
            + self.ks_glob.iter().map(DevBuf::bytes).sum::<usize>()
            + self.vs_glob.iter().map(DevBuf::bytes).sum::<usize>();
        let new_glob_b: usize = new_k.iter().map(DevBuf::bytes).sum::<usize>()
            + new_v.iter().map(DevBuf::bytes).sum::<usize>()
            + new_ks.iter().map(DevBuf::bytes).sum::<usize>()
            + new_vs.iter().map(DevBuf::bytes).sum::<usize>();
        self.kv_bytes = self.kv_bytes.saturating_sub(old_glob_b) + new_glob_b;
        self.k_glob = new_k;
        self.v_glob = new_v;
        self.ks_glob = new_ks;
        self.vs_glob = new_vs;
        self.global_cap = new_cap;
        Ok(true)
    }

    /// Allocate SWA rings and initial global buffers if not yet allocated.
    /// Returns `Ok(true)` if freshly allocated (so callers can invalidate captured HIP graphs).
    pub fn alloc_base(
        &mut self,
        geom: KvGeometry,
        init_global: usize,
        initial_rows: usize,
    ) -> Result<bool> {
        let cap = talus_mem::plan_kv_growth(
            talus_mem::KvGrowthPolicy {
                initial_rows,
                ..talus_mem::KvGrowthPolicy::default()
            },
            0,
            init_global.max(initial_rows),
            usize::MAX,
            256,
        );
        self.alloc_base_exact(geom, cap, std::ptr::null_mut())
    }

    /// Grow global K/V (+ split scale) buffers to at least `need` rows using the unified
    /// [`talus_mem::plan_kv_growth`] rule.
    pub fn ensure_global_cap(
        &mut self,
        geom: KvGeometry,
        need: usize,
        initial_rows: usize,
        stream: hipStream_t,
    ) -> Result<bool> {
        if need <= self.global_cap {
            return Ok(false);
        }
        let new_cap = talus_mem::plan_kv_growth(
            talus_mem::KvGrowthPolicy {
                initial_rows,
                ..talus_mem::KvGrowthPolicy::default()
            },
            self.global_cap,
            need,
            usize::MAX,
            256,
        );
        self.resize_global_cap(geom, new_cap, self.global_cap, stream)
    }

    /// Snapshot live GPU KV buffers (`n_seen` populated tokens) to host RAM.
    pub fn snapshot_host(&self, geom: KvGeometry, n_seen: usize) -> Result<ParkedKvBuffers> {
        let d2h = |buf: &DevBuf, bytes: usize| -> Result<Vec<u8>> {
            let mut v = vec![0u8; bytes];
            if bytes > 0 {
                unsafe {
                    hip_err(
                        hipMemcpy(
                            v.as_mut_ptr() as *mut c_void,
                            buf.as_ptr(),
                            bytes,
                            hipMemcpyDeviceToHost,
                        ),
                        "snapshot kv d2h",
                    )?;
                }
            }
            Ok(v)
        };
        let glob_kb = n_seen * geom.global_row_bytes(false);
        let glob_vb = n_seen * geom.global_row_bytes(true);
        let glob_sb = n_seen * geom.global_scale_row_bytes();
        let swa_rows = n_seen.min(self.swa_ring);
        let swa_b = swa_rows * geom.kv_dim() * 2;

        let mut k_swa = Vec::with_capacity(self.k_swa.len());
        let mut v_swa = Vec::with_capacity(self.v_swa.len());
        for (kb, vb) in self.k_swa.iter().zip(self.v_swa.iter()) {
            k_swa.push(d2h(kb, swa_b)?);
            v_swa.push(d2h(vb, swa_b)?);
        }
        let mut k_glob = Vec::with_capacity(self.k_glob.len());
        let mut v_glob = Vec::with_capacity(self.v_glob.len());
        for (kb, vb) in self.k_glob.iter().zip(self.v_glob.iter()) {
            k_glob.push(d2h(kb, glob_kb)?);
            v_glob.push(d2h(vb, glob_vb)?);
        }
        let mut ks_glob = Vec::with_capacity(self.ks_glob.len());
        let mut vs_glob = Vec::with_capacity(self.vs_glob.len());
        for (ksb, vsb) in self.ks_glob.iter().zip(self.vs_glob.iter()) {
            ks_glob.push(d2h(ksb, glob_sb)?);
            vs_glob.push(d2h(vsb, glob_sb)?);
        }
        Ok(ParkedKvBuffers {
            k_swa,
            v_swa,
            k_glob,
            v_glob,
            ks_glob,
            vs_glob,
        })
    }

    /// Upload a parked host-RAM [`ParkedKvBuffers`] snapshot back into these GPU buffers.
    pub fn restore_host(&self, parked: &ParkedKvBuffers, stream: hipStream_t) -> Result<()> {
        let h2d = |dst: &DevBuf, src: &[u8]| -> Result<()> {
            if !src.is_empty() {
                unsafe {
                    hip_err(
                        hipMemcpyAsync(
                            dst.as_mut_ptr(),
                            src.as_ptr() as *const c_void,
                            src.len(),
                            hipMemcpyHostToDevice,
                            stream,
                        ),
                        "restore kv h2d",
                    )?;
                }
            }
            Ok(())
        };
        for (dst, src) in self.k_swa.iter().zip(parked.k_swa.iter()) {
            h2d(dst, src)?;
        }
        for (dst, src) in self.v_swa.iter().zip(parked.v_swa.iter()) {
            h2d(dst, src)?;
        }
        for (dst, src) in self.k_glob.iter().zip(parked.k_glob.iter()) {
            h2d(dst, src)?;
        }
        for (dst, src) in self.v_glob.iter().zip(parked.v_glob.iter()) {
            h2d(dst, src)?;
        }
        for (dst, src) in self.ks_glob.iter().zip(parked.ks_glob.iter()) {
            h2d(dst, src)?;
        }
        for (dst, src) in self.vs_glob.iter().zip(parked.vs_glob.iter()) {
            h2d(dst, src)?;
        }
        Ok(())
    }

    /// Free all GPU KV buffers back to the OS, returning exact freed bytes.
    pub fn release(&mut self) -> usize {
        let freed = self.kv_bytes;
        self.k_swa.clear();
        self.v_swa.clear();
        self.k_glob.clear();
        self.v_glob.clear();
        self.ks_glob.clear();
        self.vs_glob.clear();
        self.global_cap = 0;
        self.allocated = false;
        self.kv_bytes = 0;
        freed
    }
}

#[cfg(test)]
mod tests {
    use super::{KvGeometry, ParkedKvBuffers};
    use talus_core_api::KvFormat;

    #[test]
    fn kv_geometry_matches_neutrino2_and_asymmetric_rht() {
        let geom = KvGeometry {
            n_swa: 40,
            n_global: 8,
            n_kv: 8,
            head_dim: 128,
            swa_ring: 1024,
            format: KvFormat::RhtK4V2,
        };
        assert_eq!(geom.kv_dim(), 1024);
        assert_eq!(geom.n_scale_groups(), 16);
        assert_eq!(geom.swa_ring_bytes(), 1024 * 1024 * 2);
        assert_eq!(geom.global_row_bytes(false), 512);
        assert_eq!(geom.global_row_bytes(true), 256);
        assert_eq!(geom.global_scale_row_bytes(), 32);

        let parked = ParkedKvBuffers {
            k_swa: vec![vec![0; 16]],
            v_swa: vec![vec![0; 16]],
            k_glob: vec![vec![0; 512]],
            v_glob: vec![vec![0; 256]],
            ks_glob: vec![vec![0; 32]],
            vs_glob: vec![vec![0; 32]],
        };
        assert_eq!(parked.bytes(), 16 + 16 + 512 + 256 + 32 + 32);
    }
}
