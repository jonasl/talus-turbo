# XDNA2 NPU Hybrid GPU+NPU Execution (`aie2p`)

AMD Strix Halo APUs combine a `gfx1151` (RDNA 3.5) GPU and an XDNA2 (`aie2p` / `/dev/accel/accel0`) NPU sharing unified LPDDR5X memory. This document describes:

1. The **implemented** NPU runtime, HIP staging kernels, and `qwen4exp` (Flash-Next) hybrid GPU+NPU prefill offload (inspired by [talus-public#9](https://github.com/nsbradley88/talus-public/issues/9) / [`ZakFong/f-gufo`](https://github.com/ZakFong/f-gufo)).
2. **Future work and optimization proposals** for extending XDNA2 NPU offload to boost both **output (decode/speculative)** and **input (prefill)** rates across additional Talus model engines.

All NPU paths are **opt-in** (gated by `TALUS_NPU_DIR` or `TALUS_NPU_XCLBIN`/`TALUS_NPU_INSTS`). When unset, Talus executes purely on GPU with identical default numerical behavior.

---

## Status Summary

| Component / Model | Status | Notes |
|---|---|---|
| Core XRT `dlopen` runtime & zero-copy BOs (`src/npu/npu_gemm.*`) | Implemented | `libxrt_coreutil.so.2` pimpl ABI; `hipHostMallocMapped` + `1u << 25` (`AMDXDNA_BO_SHARE`); multi-kernel registration (`RegisterKernel`/`SubmitKernel`); idle-gated 2s keepalive (`2s`–`5s` idle window) + automatic `hw_context`/device recovery after transient XRT errors/timeouts |
| HIP `v8bfp16ebs8` staging & SwiGLU kernels (`src/npu/npu_stage.cu`) | Implemented | Positive saturation bump fix, stride-3 `uint32_t` LDS packing + coalesced `uint4` global stores, indexed activation gather (`talus_npu_encode_activations_f16_indexed`), `tile_n`-parameterized (`128` / `80`) `_tn` weight encoders (`_ggml_tn`, `_ggml_pair_tn`), `_decode_output_tn`, and `_swiglu_packed_tn` |
| Multi-`M` `mlir-aie` `v1.4.5` AIE2p kernels (`tools/npu/talus_npu_aie2p.xclbin`, `tools/npu/talus_npu_vit_aie2p.xclbin`) | Implemented | 32 LLM CUs in `talus_npu_aie2p.xclbin` (`{64..4096}x2560x1024`, `{128..4096}x2560x1280` `n_tile=80`, `{256..4096}x640x2560` `n_tile=80`, `{512..4096}x6144x1024`, `{64,512..4096}x5120x1024`, `{64,512..4096}x2048x1024`) + 10 ViT CUs in `talus_npu_vit_aie2p.xclbin` (`{256..4096}x{1152,4352}x1024`), respecting the 32-CU XDNA2 `hw_context` limit + reproducible build (`build_xclbin.sh`, `mm_bfp_atb.cc`, `n32_core_atb.py`) |
| `qwen4exp` (Flash-Next & `q4_lite`) hybrid prefill (`src/npu/prefill_npu.*`) | Implemented | Rust (`prefill.rs`) and C++ (`prefill.cpp`) prompt paths; multi-`M` `PlanGroups` & GPU-tail hybrid dispatch across `K=2560` (Flash-Next, where NPU offload is beneficial) and `K=2048` (`q4_lite` Qwen4-35B-A3B, where GPU-only prefill is recommended unless the GPU is contended — see below); GDN `qkv` + `z`, QSA `q`, dense `N=1280` / packed-`1024` MoE `shexp` + opt-in overlapped `K=640` `ffn_down_shexp` (`TALUS_NPU_SHEXP_DOWN`), opt-in LRU-bounded hot routed MoE expert NPU offload (`TALUS_NPU_HOT_MOE`, `TALUS_NPU_WEIGHT_CACHE_MIB`), opt-in `OutProj` (`K=6144`, Flash-Next only); per-bucket auto-tuning; compatible with `--vision` and `--batch` slots |
| Concurrent `--batch` decode + prefill overlap (`src/program/generate.cpp`) | Implemented | Zero-copy slot-resident `BPREFILL` with SJF preemption; persistent `OverlapWorker` runs GPU `batch_step()` decode on `ver.cs()` concurrently with `sp.run` GPU+NPU prefill; token-adaptive prefill yield points (`TALUS_PREFILL_YIELD_TOKENS`) plus chunk-boundary yields (`tk_qwen4exp_p2_chunk_yield`, granting a decode window after `cs` drain and unparking during CPU-side PLE gather/chunk setup) |
| Rust kernel bindings & shared prefill (`rust/crates/talus-kernels/src/npu.rs`, `rust/crates/talus-model/src/npu_prefill.rs`) | Implemented | Full multi-kernel `NpuContext` (`register_kernel`/`find_kernel`/`submit_kernel`), `f32_to_bf16`/`f32_to_f16`, `encode_weights_ggml`, and `NpuPrefill` shared hybrid prefill helper |
| Parity & throughput harness (`tests/hip/npu_bench.cpp`) | Implemented | Built as `talus-npu-bench` (verifies staging, indexed gather, `tile_n=80` packed SwiGLU/weights, `EncodeActivationsBF16`, and NPU hardware parity) |
| `gemma4` (Gemma-4-26B-A4B) engine NPU prefill | Out of scope (v1) | Hidden is `K=2816`, which matches none of the shipped `K∈{2560, 6144, 5120, 2048}` `mlir-aie` kernels; v1 runs the whole engine on the GPU. Offloading it means new AIE2p kernel widths, not a dispatch change |
| DFlash2 / MTP & wide/batch verify `M=64` offload | Implemented (opt-in) | `StartSmallProj`/`FinishSmallProj` (`SmallNpuOps`) + `start_small_proj` drive `M=64` kernels for `qwen4exp` batch MTP (`TALUS_NPU_SPEC=1`), `qwen4exp` wide uncaptured verification (`TALUS_NPU_VERIFY_SPEC=1`), and `qwen35` DFlash2 (`TALUS_NPU_DFLASH=1`) |
| Vision Tower (`src/vision/`) offload & overlap | Implemented | Async GPU `VisionWorker` + periodic-yielding HIP stream (`STRATA_VIT_YIELD_LAYERS=4`, optional `STRATA_VIT_LOW_PRIO=1`) in `engine.rs`/`vit_gpu.cu`, plus opt-in lazy NPU offload (`TALUS_NPU_VISION=1`) for `K=1152`/`4304` (`4352` padded) ViT projections via `g_vit_npu_ops` (`talus_npu_vit_aie2p.xclbin` under `PrefillNpu`) |
| Background/parked NPU prefill during GPU-only decode phases | Partial | Chunk-boundary `OverlapWorker` unpark overlaps CPU PLE gather/setup with decode; `BYIELD`-parked NPU-only prefill remains future work |
| `M = 64` & ViT-width `.xclbin` kernels | Implemented | `K=2560, N=1024` (`M=64..4096`), `K=2560, N=1280` (`M=128..4096`), `K=640, N=2560` (`M=256..4096`), ViT `K=1152/4352` (`M=256..4096`), `K=5120/2048` (`M=64,512..4096`), and `K=6144` (`M=512..4096`) kernels are shipped |
| `qwen35` & `glm` Rust engine NPU prefill (`rust/crates/talus-model/src/qwen35/engine.rs`, `glm/prefill.rs`) | Implemented | `NpuPrefill` wired into `qwen35` (`K=5120`/`2048`/`6144` for `wq`, `wqkv`, `wgate`, `ffn_gate`/`ffn_up`, `sh_gate`/`sh_up`, opt-in `wo`/`ssm_out`) and `glm` (`K=2048` for `KDA` `wq`/`wk`/`wv`, `DSA` `wq_a`, `ffn` `gate`/`up`) |
| Hot MoE expert offload (`prefill.rs`, `PrefillNpu::RunHotMoe`) | Implemented (opt-in) | Reads `cnt`/`off` from `fused::group` (`m.gu`), offloads top-`H` resident experts (`>= TALUS_NPU_HOT_MOE_MIN_ROWS`) on NPU (`GEMM_M_2560_1280` -> `swiglu_packed_tn` -> `GEMM_M_640_2560`) in parallel with GPU `w16_kernel`/`fused_experts` when `TALUS_NPU_HOT_MOE=1` |

---

## When to Use NPU Offloading (and When Not To)

XDNA2 NPU offloading is **not universally faster** than pure `gfx1151` GPU execution on Strix Halo. Because the GPU, NPU, CPU cores, and unified LPDDR5X memory controller all share a single APU package power envelope (PPT/STAPM) and memory fabric, offloading a GEMM to the NPU only wins when the GPU compute time it displaces exceeds the sum of:

1. **Staging & synchronization overhead**: HIP activation packing (`f16`/`bf16` -> `v8bfp16ebs8` on `stage_stream`), XRT `hw_context` submission, completion wait (`hipStreamWaitValue32` / host callback), and `v8bfp16ebs8 -> f32` output decoding.
2. **GPU occupancy loss**: Splitting a projection's columns between GPU and NPU shrinks the GPU's remaining `N` width, which can reduce GPU wave saturation on narrower layers.
3. **Shared APU power & fabric contention**: Sustained NPU activity draws SoC power and LPDDR5X fabric bandwidth out of the shared package budget, lowering `gfx1151` shader clocks and slowing concurrent GPU kernels (`qsa proj`, routed MoE, or concurrent decode).

### Recommendation Matrix

| Workload / Model | Default Recommendation | Why |
|---|---|---|
| **Qwen3.8-Flash-Next (`flash_next`, `n_embd=2560`, 48L, 512 experts)** | **Enable NPU prefill** (`TALUS_NPU_DIR=./tools/npu`) | Wide projections (`qkv=10240`, `z=6144`, `q=12288`) and heavy 512-expert MoE layers create wide GPU compute shadows that hide NPU staging and XRT latency, especially for `ffn_gate_shexp + ffn_up_shexp` (`N=1280`) and long-context prefill. |
| **Qwen4-35B-A3B (`q4_lite`, `n_embd=2048`, 40L, 256 experts)** on a dedicated GPU | **GPU-only prefill** (unset `TALUS_NPU_DIR`) | Narrower projections (`qkv=8192`, `z=4096`, `q=8192`, `shexp=512`) and fast `gfx1151` WMMA kernels (`kernel_bk64`/`kernel_bk64q8` down to `N=512, T=16`, `strata_pf_bf16_dot1`, `moe16_write_norm_rs`, `moe_w16`) run so fast on GPU that NPU staging, column-splitting, and APU power sharing cause a net regression on both short and long prompts (matching `gufo`'s GPU-only design for Qwen4-35B-A3B). |
| **Native Vision Tower (`--vision`)** | **GPU FP16** (`TALUS_NPU_VISION=0`) | GPU FP16 (`hpa16`) is substantially faster on ViT, avoids 27-layer `v8bfp16ebs8` error compounding, and avoids APU power-budget throttling of concurrent text decode. |
| **Multi-instance co-tenancy** (multiple servers sharing `/dev/accel/accel0`) | **GPU-only on secondary instances** | `amdxdna` time-slices hardware contexts across processes on `/dev/accel/accel0`; competing contexts add high dispatch jitter and tail-latency spikes on NPU-dependent prefills. |
| **Contended GPU workloads** (long prefill + active interactive decode overlap, or shared GPU workstation) | **Evaluate opt-in NPU offload** | When `gfx1151` CUs are saturated by concurrent decode windows (`OverlapWorker` + `TALUS_PREFILL_YIELD_LAYERS`) or external GPU workloads (rendering, vision, video, diffusion, or another LLM), the NPU provides an independent compute engine on unified memory that continues advancing prefill GEMMs while the GPU serves latency-sensitive work. |

### Why GPU-Only Prefill Wins on `Qwen4-35B-A3B` (`q4_lite`)

Five architectural factors separate `q4_lite` from `flash_next` on Strix Halo:

1. **Smaller GPU shadow per layer**: Compared to `flash_next`, `q4_lite` cuts trunk width (`2560 -> 2048`), layer count (`48 -> 40`), attention/GDN projection widths (`10240/6144/12288 -> 8192/4096/8192`), routed experts (`512 top-10 n_ff=640 -> 256 top-8 n_ff=512`), and shared-expert width (`640 -> 512`). The remaining GPU phase behind which NPU slices must hide is roughly half as long.
2. **Closed GPU kernel gaps**: Once `q4_lite` gained `BK=64` FP16/Q8_0 WMMA for `N >= 512` and `T >= 16` (`strata_pf_gemm_q8_ld` / `strata_pf_gemm_f16_ld`), dedicated `N=1` BF16 dot product (`strata_pf_bf16_dot1`) for the shared-expert scalar gate, fused `moe16_write_norm_rs`, and `STRATA_PF_W16_MIN=1` for medium/small-`T` MoE, the GPU eliminates the slow fallback paths that NPU offload used to mask.
3. **APU power-envelope coupling (power stealing)**: Even when `TALUS_NPU_SHEXP=1` reduces the isolated `router+shared` GPU timer on long `q4_lite` prefills, concurrent NPU execution pulls power and fabric bandwidth from the shared SoC budget, slowing GPU `qsa proj` and `gemm gate/up` enough to erase (or invert) the gain. Enabling `qkv`/`z`/`q` slices (`TALUS_NPU_QKV_SLICES=1`, `TALUS_NPU_Z_SLICES=1`, `TALUS_NPU_Q_SLICES=2`) on `q4_lite` is a direct net slowdown on both `gdn` and `qsa proj` because splitting already-narrow matrices hurts GPU occupancy while adding staging and barriers.
4. **Short- and medium-prompt overhead**: `K=2048` ships `{64, 512, 1024, 2048, 4096}` kernels (no `128`/`256` shapes). Short chat/code prompts and warm-cache continuations are latency-bound and run fastest directly on GPU `kernel_bk64q8` without `v8bfp16ebs8` staging.
5. **Co-resident `/dev/accel/accel0` contention**: Running a second NPU-enabled server alongside an already-active XDNA2 context causes severe NPU prefill slowdowns and variance, whereas pure GPU execution remains predictable.

### Scenarios Where NPU Offloading Remains Valuable

We keep the XDNA2 NPU infrastructure in the codebase because it provides real leverage outside dedicated single-model `q4_lite` serving:

1. **Larger models with wide projections (`flash_next`, `qwen35` `K=5120`, large MoE trunks)**: Models where per-layer GPU time is large enough that NPU projections complete strictly inside the GPU shadow without reducing GPU CU occupancy.
2. **Concurrent decode + long-prefill overlap (`OverlapWorker` + `TALUS_PREFILL_YIELD_LAYERS`)**: When a long prompt prefills while interactive decode streams are active, yielding the GPU to `batch_step()` immediately after submitting a layer's Q/QKV projection to the NPU lets the NPU make forward progress on prefill while the GPU services decode tokens, reducing overlapped ITL spikes.
3. **Externally contended GPU hosts**: On workstations where `gfx1151` is simultaneously occupied by non-LLM workloads (desktop/3D rendering, image/video generation, vision encoding, or a co-resident GPU-bound model), the NPU is an otherwise-idle matrix engine sharing the same LPDDR5X memory.
4. **Decode-time auxiliary tasks**: Interactive decode is memory-bandwidth-bound and leaves the NPU idle, making XDNA2 well suited for background embedding, reranking, or future `BYIELD`-parked prefill work without competing for GPU compute queues.
5. **Tuned `shexp`-only fallback on dedicated `q4_lite` overlap hosts**: If an operator explicitly enables NPU on a dedicated single-instance `q4_lite` host (no competing `/dev/accel/accel0` user) specifically to free GPU cycles during heavy long-context overlap, disable the narrow attention/GDN slices (`TALUS_NPU_QKV_SLICES=0`, `TALUS_NPU_Z_SLICES=0`, `TALUS_NPU_Q_SLICES=0`, `TALUS_NPU_VISION=0`, `TALUS_NPU_SPEC=0`) and keep only `TALUS_NPU_SHEXP=1`, verifying end-to-end ITL and TTFT against the pure-GPU baseline on the target workload.

---

## Prerequisites

### System Firmware (AMD PI `1.0.0.2c` or Newer)

On AMD Strix Halo platforms running earlier system firmware, dynamic fabric clock scaling (`pp_dpm_fclk` in `auto` DPM mode) during concurrent GPU (`gfx1151`) and XDNA2 NPU (`aie2p`) execution can trigger NPU firmware hangs and XRT command timeouts.

AMD resolved this fabric clock interaction at the firmware level in **AMD PI version `1.0.0.2c`**. For NPU prefill to run stably without manual fabric clock workarounds, **the host must run BIOS/system firmware incorporating AMD PI version `1.0.0.2c` (or newer)**, downloaded and installed from the system manufacturer.

*(Legacy workaround for un-updated hosts: on firmware older than AMD PI `1.0.0.2c`, `sudo ./tools/npu/fabric-clock.sh hold` can pin `pp_dpm_fclk` to its highest level while `TALUS_NPU_REQUIRE_HELD_FCLK=1` enforces the check, at the cost of higher idle power and heat until released with `release`.)*

### Hardware, Driver, and NPU Artifacts

- **Hardware**: AMD Strix Halo APU (`gfx1151` GPU + XDNA2 `aie2p` NPU) with unified memory.
- **Linux kernel & userspace**:
  - `amdxdna` kernel driver exposing `/dev/accel/accel0`.
  - XRT runtime library `libxrt_coreutil.so.2` + `libxrt_driver_xdna.so.2` installed on the host. No XRT development headers or `mlir-aie` toolchain are required at build time (`libxrt_coreutil.so.2` is loaded via `dlopen`).
  - **Locked memory limit (`RLIMIT_MEMLOCK` / `ulimit -l`)**: XRT's `amdxdna` driver maps a 64 MiB `dev_heap` buffer with `MAP_LOCKED`, in addition to the pinned `hipHostMallocMapped` BOs allocated for NPU activations, weights, and outputs. The process's locked-memory limit (`ulimit -l`) must be large enough to hold both (otherwise `xrt::hw_context` creation or BO allocation fails with `mmap(..., flags=8209) failed (err=-11): Resource temporarily unavailable`). Configure `memlock` to `unlimited` (or at least 2 GiB, depending on slice and group counts) for your user or the `render` group in `/etc/security/limits.d/` (and re-login; for systemd services, set `LimitMEMLOCK=infinity`).
- **NPU kernel binaries** (bundled in `tools/npu/`):
  - Multi-`M` / multi-`K` / multi-`N` `mlir-aie` `v1.4.5` ATB kernels (32 LLM CUs in `tools/npu/talus_npu_aie2p.xclbin` + 10 ViT CUs in `tools/npu/talus_npu_vit_aie2p.xclbin` to respect the 32-CU XDNA2 `hw_context` limit):
    - `K=2560, N=1024`: `GEMM_{64,128,256,512,1024,2048,4096}_2560_1024`
    - `K=2560, N=1280` (`n_tile=80`): `GEMM_{128,256,512,1024,2048,4096}_2560_1280`
    - `K=640, N=2560` (`n_tile=80`): `GEMM_{256,512,1024,2048,4096}_640_2560`
    - ViT (`talus_npu_vit_aie2p.xclbin`) `K=1152, N=1024`: `GEMM_{256,512,1024,2048,4096}_1152_1024`
    - ViT (`talus_npu_vit_aie2p.xclbin`) `K=4352, N=1024`: `GEMM_{256,512,1024,2048,4096}_4352_1024`
    - `K=6144, N=1024`: `GEMM_{512,1024,2048,4096}_6144_1024`
    - `K=5120, N=1024`: `GEMM_{64,512,1024,2048,4096}_5120_1024`
    - `K=2048, N=1024`: `GEMM_{64,512,1024,2048,4096}_2048_1024`
    - Instruction stream files: `tools/npu/insts_{M}x{K}x{N}.bin`
    - Reproducible build sources: `tools/npu/mm_bfp_atb.cc`, `tools/npu/n32_core_atb.py`, `tools/npu/build_xclbin.sh`
  - Legacy single-shape fallback (from [`ZakFong/f-gufo`](https://github.com/ZakFong/f-gufo/tree/fork-enhancements/tools/npu), alongside `mm_bfp_mixed.cc` and `n32_core_placed.py`):
    - `tools/npu/final_4096x2560x1024_128x64x128.xclbin`
    - `tools/npu/insts_4096x2560x1024_128x64x128.txt`
  - Point `TALUS_NPU_DIR=./tools/npu` (auto-selects `talus_npu_aie2p.xclbin` when present, or set `TALUS_NPU_XCLBIN` and `TALUS_NPU_INSTS` directly).

---

## Enabling & Configuration

### Quick Start

```bash
# 1. Build Talus (includes NPU runtime + talus-npu-bench when HIP is enabled)
./build.sh
cmake --build build --target talus-npu-bench -j"$(nproc)"

# 2. Run the standalone parity/benchmark check
TALUS_NPU_DIR=./tools/npu ./build/talus-npu-bench --require-npu

# 3. Enable during qwen4exp, qwen35, or glm prefill
TALUS_NPU_DIR=./tools/npu ./build/talus-cli ...
```

### Environment Variables

| Variable | Default | Description |
|---|---|---|
| `TALUS_NPU_DIR` | unset (off) | Directory containing `talus_npu_aie2p.xclbin` + `insts_*x2560x1024.bin` (or legacy `final_4096x2560x1024_128x64x128.xclbin` + `.txt`; `GUFO_NPU_DIR` accepted as alias) |
| `TALUS_NPU_XCLBIN` | `<dir>/talus_npu_aie2p.xclbin` | Explicit path to `.xclbin` |
| `TALUS_NPU_INSTS` | `<dir>/insts_4096x2560x1024.bin` | Explicit path to instruction stream file |
| `TALUS_NPU_KERNEL_NAME` | `GEMM_4096_2560_1024` (multi-`M`) / `MLIR_AIE` (legacy) | Override primary kernel name inside the `.xclbin` |
| `TALUS_NPU_MIN_T` | `512` | Minimum chunk token count `t_n` eligible for NPU offload (clamped `>= 64`) |
| `TALUS_NPU_MAX_GROUPS` | `4` | Maximum NPU groups per chunk (`1..4`, up to `16384` tokens) |
| `TALUS_NPU_QKV_SLICES` | `-1` (defaults to `1`) | Fixed number of `1024`-col slices (`0..10`, auto-tunes `0..3` when `TALUS_NPU_AUTO_TUNE=1`) offloaded for GDN `attn_qkv` |
| `TALUS_NPU_Z_SLICES` | `-1` (defaults to `1`) | Fixed number of `1024`-col slices (`0..6`, auto-tunes `0..3` when `TALUS_NPU_AUTO_TUNE=1`) offloaded for GDN `attn_gate` (`z`) |
| `TALUS_NPU_Q_SLICES` | `-1` (defaults to `2`) | Fixed number of `1024`-col slices (`0..12`, auto-tunes `0..6` when `TALUS_NPU_AUTO_TUNE=1`) offloaded for QSA `attn_q` / `qwen35` `wq` / `glm` `wq_a` |
| `TALUS_NPU_FFN_SLICES` | `-1` (auto) | Fixed number of `1024`-col slices offloaded for `qwen35` dense `ffn_gate`/`ffn_up` and `glm` `ffn` `gate`/`up` |
| `TALUS_NPU_OUT_SLICES` | `0` | Opt-in `1024`-col slices (`0..2`) for `K=6144` `ssm_out`/`attn_output` when `K=6144` kernels are present (kept `0` by default: `NpuGemm`/`PrefillNpu` dynamic event pools handle `>256` submits cleanly, while GPU `gemm_native` outpaces `K=6144` NPU slices on `8K`–`14K` prompts) |
| `TALUS_NPU_ACT_F16` | `0` | `0` = BF16 activation staging (`talus_npu_encode_activations_bf16`) in `NpuPrefill`, `1` = FP16 (`talus_npu_encode_activations_f16`) |
| `TALUS_NPU_SHEXP` | `1` | `1` = offload MoE `ffn_gate_shexp` + `ffn_up_shexp` with fused SwiGLU, `0` = GPU |
| `TALUS_NPU_SHEXP_N1280` | `1` | `1` = pack `ffn_gate_shexp` + `ffn_up_shexp` into the single `N=1280` (`n_tile=80`) kernel (halves `shexp` static weight BOs and speeds 2K/cold prefill), `0` = legacy two `N=1024` slices |
| `TALUS_NPU_SHEXP_DOWN` | `0` (opt-in) | `1` = overlap `ffn_down_shexp` (`K=640` -> `N=2560`) on NPU behind routed MoE when `K=640` kernels are loaded; `0` (default) = GPU `native_proj` (faster on `gfx1151`) |
| `TALUS_NPU_HOT_MOE` | `0` (opt-in) | `1` = offload top-`H` hot resident routed MoE experts (`cnt >= TALUS_NPU_HOT_MOE_MIN_ROWS`) onto NPU (`N=1280` + `K=640`) concurrently with GPU `w16_kernel`/`fused_experts`; `0` (default) = GPU `moe_fused_iq` (avoids per-layer `upring_d2h_sync` and NPU round-trip overhead in solo prefill) |
| `TALUS_NPU_HOT_MOE_MIN_ROWS` | `192` | Minimum routed token count for an expert to be offloaded onto NPU (clamped `>= 64`) |
| `TALUS_NPU_HOT_MOE_MAX` | `12` | Maximum hot routed experts offloaded per MoE layer (`1..64`) |
| `TALUS_NPU_WEIGHT_CACHE_MIB` | `2048` | LRU pinned-BO memory budget (MiB) for dynamic Hot-MoE and ViT NPU weight caches (minimum `128`) |
| `TALUS_NPU_VISION` | `0` (opt-in) | `1` = offload ViT (`K=1152`/`4304`) projections onto NPU via `g_vit_npu_ops` (`talus_npu_vit_aie2p.xclbin`) to spare GPU CUs during concurrent decode; `0` (default) = GPU FP16 (`hpa16` is faster and avoids 27-layer `bfp16ebs8` error compounding) |
| `TALUS_NPU_AUTO_TUNE` | `0` | Opt-in (`1`) dynamic adjustment of `qkv_slices`, `z_slices`, and `q_slices` per token-length bucket based on `host_wait_us_total` (off by default for deterministic greedy outputs and zero cold-start slice drift) |
| `TALUS_NPU_ISOLATE` | `0` | `0` = zero-copy `hipHostMallocMapped` shared BO, `1` = private XRT BO + `CopyPool` |
| `TALUS_NPU_KEEPALIVE` | `1` | Idle-gated 2s heartbeat (fires for 5s after last NPU submit to avoid `D3hot` wakeups between chunks without stealing decode bandwidth) and background recovery trigger (`TryRecover`) when unhealthy; `0` = off |
| `TALUS_NPU_HW_WAIT` | `1` | Use `hipStreamWaitValue32` on coherent mapped completion counter when supported (`0` forces `hipLaunchHostFunc` fallback) |
| `TALUS_NPU_TIMEOUT_MS` | `8000` | Per-run XRT wait timeout in milliseconds |
| `TALUS_NPU_MAX_RECOVERIES` | `8` | Maximum consecutive automatic NPU recovery attempts (`hw_context` reset, then `device` reopen + BO re-wrap) after transient XRT command timeouts/errors (`state=8` `ERT_CMD_STATE_TIMEOUT`, `state=5` `ERT_CMD_STATE_ERROR`, `state=6` `ERT_CMD_STATE_ABORT`) before permanently falling back to GPU; `0` = disable recovery (reset on any completed run) |
| `TALUS_NPU_REQUIRE_HELD_FCLK` | `0` | `1` = require held `pp_dpm_fclk` (`manual` top level) before NPU init (legacy pre-`1.0.0.2c` safety guard) |
| `TALUS_NPU_REQUIRED` | `0` | `1` = fail prompt instead of falling back to GPU if NPU initialization fails |
| `TALUS_NPU_STATS` | unset | Print periodic NPU timing breakdown (`encode`, `launch`, `wait`, `copy`, `stream blocked`) |
| `TALUS_NPU_TRACE` | unset | File path for timestamped NPU lifecycle trace lines |
| `TALUS_PREFILL_YIELD_LAYERS` | `0` | Prefill yield cadence for `OverlapWorker` (`src/program/generate.cpp`, `LayerYieldGuard`): `0` = token-adaptive (`K = TALUS_PREFILL_YIELD_TOKENS / t_n` per yield), `>0` = a fixed K layers per yield, `<0` = off. The hook (`tk_qwen4exp_p2_layer_yield`) fires in `prefill.rs` right after `StartGdnQkv` / `StartQsaQ` submit for chunks with `t_n >= 1024`, so the decode window a yield runs overlaps the NPU's work on that layer |
| `TALUS_PREFILL_YIELD_TOKENS` | `16384` | Tokens per prefill yield quantum at the adaptive cadence (`K = 2` at `T = 8192`, `4` at `4096`, `8` at `2048`); each yield then lets `OverlapWorker` run as many `batch_step()` decode windows as `STRATA_BATCH_DECODE_SHARE` of the elapsed prefill quantum buys (at least one). Dropping the budget to `8192` (`K = 1` at `T = 8192`) measurably compresses the overlapped ITL p95 (`264 → 169 ms`) but pays roughly nine percent of XL prompt wall time to the doubled yield-sync frequency, so the default keeps the TTFT band |
| `TALUS_NPU_SPEC` | `1` | Uncaptured `M=64` NPU offload in `qwen4exp` `MtpDrafter::draft_slots_batch` via `SmallNpuOps` when NPU is enabled (`0` disables — recommended on `q4_lite` when using widened captured batch MTP graphs via `TALUS_BATCH_MAX_T`; bypassed automatically when `TALUS_Q4_DFLASH` is set; `TALUS_NPU_SPEC_MIN_T` default `2`, `TALUS_NPU_SPEC_Q_SLICES` default `4`, `TALUS_NPU_SPEC_HEAD_SLICES` default `4`) |
| `TALUS_NPU_VERIFY_SPEC` | `0` | Opt-in (`1`) uncaptured `M=64` NPU split in `qwen4exp` `RustVerifier` / `WindowRecorder` (`TALUS_NPU_VERIFY_MIN_T` default `32`, `TALUS_NPU_VERIFY_QKV_SLICES` default `2`/`4`, `TALUS_NPU_VERIFY_Q_SLICES` default `2`/`4`, `TALUS_NPU_VERIFY_HEAD_SLICES` default `8`; kept `0` by default since zero-doorbell captured GPU graphs remain faster at `T <= 32`) |
| `TALUS_NPU_DFLASH` | `0` | Opt-in (`1`) `M=64` NPU offload in `qwen35` `DFlash::draft` / `inject_rows` (`TALUS_NPU_DFLASH_HEAD_SLICES` default `4`, `TALUS_NPU_DFLASH_INJECT_SLICES` default `2`) |

---

## Implemented Architecture (`qwen4exp` Hybrid Prefill)

### 1. XRT Runtime & Memory Sharing (`src/npu/npu_gemm.{hpp,cpp}`, `src/npu/talus_npu.cpp`, `include/talus_npu.h`)

- **XRT C++ ABI loader**: Opens `libxrt_coreutil.so.2` via `dlopen` and resolves mangled C++ pimpl symbols for `xrt::device`, `xrt::xclbin`, `xrt::hw_context`, `xrt::kernel`, `xrt::bo`, `xrt::run`, and `xrt::uuid` (sret).
- **Zero-copy GPU/NPU buffers**: `NpuGemm::NewBuffer` allocates pinned mapped host memory (`hipHostMalloc(..., hipHostMallocMapped)`) and registers it with XRT using `xrt::bo::flags = 1u << 25` (`AMDXDNA_BO_SHARE`), allowing both HIP kernels and the NPU to access the same physical pages without host copies. (`TALUS_NPU_ISOLATE=1` uses `1u << 31` private XRT BOs + multi-threaded `CopyPool` for debugging.)
- **Multi-kernel registration & per-kernel `xrt::run` pools**: `RegisterKernel` / `FindKernel` / `SubmitKernel` load all 21 `M x K x N` kernels (`GEMM_{4096,2048,1024,512,256,128,64}_2560_1024`, `GEMM_{4096,2048,1024,512}_6144_1024`, `GEMM_{4096,2048,1024,512,64}_5120_1024`, and `GEMM_{4096,2048,1024,512,64}_2048_1024`) onto a single shared `xrt::hw_context`. Each `KernelSlot` pre-allocates `16` reusable `xrt::run` handles with fixed arguments (`opcode=3`, instruction BO, word count) and pipelines up to `kMaxInFlight = 4` concurrent slices on the worker thread.
- **Async stream coordination, keepalive, & automatic error recovery**: Activation encoding runs on a dedicated non-blocking `stage_stream` ordered after `cs` via `hipEventRecord` + `hipStreamWaitEvent` (without blocking `cs`). Completion on `cs` uses either `hipStreamWaitValue32` (`TALUS_NPU_HW_WAIT=1`) or `hipLaunchHostFunc`. The keepalive thread (`TALUS_NPU_KEEPALIVE=1`) fires `Heartbeat()` when idle between `2s` and `5s` after the last NPU submit, keeping the NPU warm across chunk boundaries while letting it drop into `D3hot` during decode-heavy or idle periods. If an XRT command fails or times out (`ERT_CMD_STATE_TIMEOUT` `state=8`, `ERT_CMD_STATE_ERROR` `state=5`, `ERT_CMD_STATE_ABORT` `state=6`), `NpuGemm` temporarily marks the context unhealthy so in-flight/subsequent chunks fall back cleanly to GPU, then `TryRecover()` (`talus_npu_try_recover`) runs after an exponential cooldown (`1s..16s`, up to `TALUS_NPU_MAX_RECOVERIES` consecutive failures) to abort abandoned runs, reset `xrt::hw_context` + reload kernels (falling back to full `xrt::device` reopen while keeping pinned `hipHostMallocMapped` buffer pointers and cached encoded weights intact), and validate via a heartbeat probe before re-enabling NPU offload. Both `PrefillNpu` (`Available()`/`EndChunk()`) and `NpuPrefill` (`start_proj_with_plan`) invoke `try_recover()` when idle/unhealthy, and `PrefillNpu::Finish*` checks `talus_npu_healthy` so a failed inference run is caught before decoding unwritten C tiles.

### 2. HIP `v8bfp16ebs8` Staging & Epilogue Kernels (`src/npu/npu_stage.cu`)

- **Positive saturation fix (`NpuEncodeGroup`)**: For values in `[1.984375, 2.0) * 2^(e-127)`, checks whether incrementing the shared 8-element block exponent by `+1` lowers L2 reconstruction error over the group rather than saturating to `+127/64`.
- **Flexible weight encoding**: `PrefillNpu::EnsureWeightSlice` and `talus_npu_encode_weights_ggml` lazily encode and cache weight slices on first layer encounter from `Q8_0` (`talus_npu_encode_weights_q8`), `F16` (`talus_npu_encode_weights_f16`), `BF16` (`talus_npu_encode_weights_bf16`), or any other GGML quantization (`Q4_K`, `Q5_K`, `Q6_K`, `IQ3_S`, `IQ2_S`, `IQ4_XS`, `IQ4_NL`, etc.) via `strata::kernels::dequant_f16`.
- **Packed gate/up & fused SwiGLU**: `talus_npu_encode_weights_q8_pair` + `talus_npu_swiglu_packed` support packing two `<= 512`-col matrices into one `1024`-col NPU slice; `talus_npu_swiglu` fuses two NPU C tile streams directly into FP16 output without writing FP32 intermediates.
- **Direct FP16/BF16 staging, small-`M` `tile_rows_c`, & accumulation**: `talus_npu_f32_to_bf16` / `talus_npu_f32_to_f16` convert FP32 activations on `stage_stream`, and both `talus_npu_encode_activations_f16` and `talus_npu_encode_activations_bf16` support arbitrary row stride `ldx` (for `OutProj` inputs), `k_offset`/`k_valid`, and zero-pad rows `>= valid_tokens` safely across `M = 64, 128, 256, 512, 1024, 2048, 4096` tiles. Output consumers (`talus_npu_decode_output`, `talus_npu_swiglu`, `talus_npu_swiglu_packed`, and `gdn_out_norm_npu_kernel` in `src/prefill/kernels.cu`) parameterize `tile_rows_c = min(tokens, 512)` so `M = 64`, `128`, and `256` tiles decode without out-of-bounds C-tile strides, skip trailing padded rows, and support `accumulate` (`0` overwrite / `1` accumulate).

### 3. `qwen4exp` (Flash-Next) Prompt Integration (`src/npu/prefill_npu.{hpp,cpp}`, `src/program/qwen4exp_p2.cpp`, `rust/crates/talus-model/src/qwen4exp/prefill.rs`, `src/prefill/prefill.cpp`)

Both the Rust (`TALUS_FN_RUST=1`) and C++ (`TALUS_FN_RUST=0`) prompt paths integrate `PrefillNpu` at the same model seams (`n_embd = 2560`):

- **Multi-`M` tile planning & GPU-tail hybrid dispatch (`PlanGroups`)**: When `talus_npu_aie2p.xclbin` is loaded, `PlanGroups` selects from `M = 4096, 2048, 1024, 512, 256, 128, 64` per group for `K=2560` (`4096, 2048, 1024, 512, 64` for `K=5120`/`2048`, and `4096, 2048, 1024, 512` for `K=6144`, up to `TALUS_NPU_MAX_GROUPS = 4`) to minimize padding overhead. On the Rust `prefill.rs` path (`npu_rows_out`), trailing remainders smaller than `min(TALUS_NPU_MIN_T, kGpuTailThreshold)` are dispatched to the GPU (`gemm_native` / `native_proj`); persistent `PleWorker` and `IssuerWorker` threads plus cached expert-stream templates (`TmplExpert`, `res_snapshot`, `cached_seq`) avoid per-chunk thread spawns and 24K-entry rebuilds.
- **Per-bucket slice tuning (`TALUS_NPU_AUTO_TUNE=1`)**: `PrefillNpu` defaults to fixed steady-state slices (`qkv=1`, `z=1`, `q=2`, `out=0`) for deterministic greedy outputs and zero cold-start drift; when `TALUS_NPU_AUTO_TUNE=1` is set, it tracks `host_wait_us_total` independently across three token-length buckets (`< 1536`, `1536..3583`, `>= 3584`) and dynamically adjusts `qkv_slices`, `z_slices`, `q_slices`, and (when `K=6144` kernels are loaded) `out_slices`.

1. **GDN layers (36 of 48 layers) — `attn_qkv.weight` (width `10240`) + `attn_gate.weight` (`z`, width `6144`)**:
   - **Phase 1 (`StartGdnQkv` / `FinishGdnQkv`)**: Trailing `qkv_slices` (`1024` cols each) of `attn_qkv` are submitted to NPU (`C` pool slots `6..15`) while GPU computes the remaining `qkv_gpu_cols` columns of `attn_qkv`, `ssm_alpha`, `ssm_beta`, and `gdn_gates` (plus any `< 384`-token tail on Rust). Before `gdn_conv`, `FinishGdnQkv` waits for NPU and decodes the trailing `qkv` columns into `m.qkv`.
   - **Phase 2 (`StartGdnZ` / `gdn_recurrence_npu`)**: Trailing `z_slices` (`1024` cols each) of `attn_gate` are submitted to NPU (`C` pool slots `0..5`, disjoint from `qkv` slots) — reusing the already-encoded `a_bufs` activations from `StartGdnQkv` without re-encoding `m.mixed_h` — while GPU computes any remaining `z_gpu_cols` columns of `z`, `gdn_conv`, and the GDN recurrence kernel. (When `qkv_slices == 0`, `StartGdnZ` starts before full GPU `attn_qkv`.)
   - `gdn_recurrence_npu` (`src/prefill/kernels.cu`, `include/strata/prefill/kernels.hpp`) runs the recurrence first, waits for NPU via `before_epilogue`, and executes `gdn_out_norm_npu_kernel`, which reads NPU `z` columns directly from `z_streams` (`v8bfp16ebs8` C tiles) without decoding `z` into FP32 DRAM.
2. **QSA layers (12 of 48 layers) — `attn_q.weight` (`qf`, width `12288`)**:
   - Trailing `q_slices` (`1024` cols each) of `attn_q` are submitted to NPU while GPU computes `attn_k`, `attn_v`, GPU `attn_q` columns, indexer projections, RoPE, KV staging/append, and top-K block selection.
   - Before `split_q`, `FinishQsaQ` waits for NPU and runs `talus_npu_decode_output` into the trailing columns of `m.Qf`.
3. **Attention / GDN output projections (`StartOutProj` / `FinishOutProj`, opt-in via `TALUS_NPU_OUT_SLICES`)**:
   - `GEMM_{512,1024,2048,4096}_6144_1024` kernels (`K = 6144` -> `2560`, `ssm_out.weight` and `attn_output.weight`) are shipped in `tools/npu/talus_npu_aie2p.xclbin` and registered automatically by `PrefillNpu`; `TALUS_NPU_OUT_SLICES` remains `0` (opt-in) by default.
   - *Async chunk event-pool sizing*: on `qwen4exp` `8K` (`2`-group) chunks across `48` layers, `StartGdnQkv`/`StartQsaQ` + `StartMoeShexp` issue `192` `NpuGemm::SubmitKernel` calls, while adding `StartOutProj` raises async chunk submits to `288 > 256` before the chunk-end `stream_sync(cs)`. `NpuGemm` now recycles completed events via `AcquireEvent`/`ReleaseEvent` (growing `event_pool` on demand), and `PrefillNpu::Impl::NextReadyEvent` queries `hipEventQuery` and expands `ready_evs` when all slots are busy so `>256` async submits never overwrite in-flight `stage_stream` events.
4. **MoE layers (all 48 layers) — `ffn_gate_shexp.weight` + `ffn_up_shexp.weight` (width `640`)**:
   - Submitted to NPU (`2` slices per group) before GPU routed expert execution, overlapping shared-expert up/gate projections with all `512` routed experts (`fused_experts` or `moe_grouped`).
   - After routed experts finish, `FinishMoeShexp` waits for NPU and runs `talus_npu_swiglu` directly into FP16 `m.sh_h` before `ffn_down_shexp` and `moe_combine` / `moe_write_norm_rs`.
- **Cooperative prefill yield & NPU-hidden decode windows (`tk_qwen4exp_p2_layer_yield`, `LayerYieldGuard`/`OverlapWorker::yield_point` in `src/program/generate.cpp`)**: the Rust prompt path calls the hook from `prefill.rs` at the GDN `StartGdnQkv` and QSA `StartQsaQ` sites (chunks with `t_n >= 1024`) — after the mixer Q-projection is submitted to the NPU and before its GPU-tail GEMMs are queued — so when the listener drains `cs` and lets `OverlapWorker` run `batch_step()` decode windows, the NPU computes this layer's projections concurrently and the windows are hidden behind NPU work. The listener picks its layer cadence from the chunk's token count (`K = TALUS_PREFILL_YIELD_TOKENS / t_n`, default budget `16384` → `K = 2` at `T = 8192`, `4` at `4096`, `8` at `2048`, so a yield lands every ~120–250 ms instead of one fixed `K` per chunk size), and each yield grants the decode worker as many windows as `STRATA_BATCH_DECODE_SHARE` of the elapsed prefill quantum buys (one window at least, and the first yield of a run measures no quantum yet so it takes one; `share <= 0.0` returns immediately without draining `cs`). Once `yield_point` engages on a chunk (`yield_engaged`), `OverlapWorker`'s background loop defers to `LayerYieldGuard` (falling back only after a `300 ms` gap without a yield) instead of double-charging decode windows between yield points, and un-yielded background loops throttle with `share < 1.0` (`rem_ms = min(500, dt_ms * (1 - share) / share)`) so the default `STRATA_BATCH_DECODE_SHARE=0.5` enforces a 50/50 duty cycle rather than running unthrottled; `--adaptive-decode-share` (`talus-server/src/engine.rs`) also steps `decode_share` down to `queued_decode_share` (`min(base, 0.2)`) when a slot has been prefilling for `>= 3s` (`has_long_prefill`). The hook is scoped (`LayerYieldGuard` around `sp.run`, off with `TALUS_PREFILL_YIELD_LAYERS < 0`); solo and non-overlapped prompts pay a null branch. Gate measurement (`Overlap dec + 16K XL`, `15,083` fresh tokens, quiet gate): overlapped max ITL `563 → 296 ms`, p95 `264 ms`, decode `19.3` vs solo `39.6` tok/s, XL TTFT `13.85` s (the promised `13–14` s band; Upstream `16.2` s); the residual `~280 ms` max gap appeared identically on every stream at the `8192`-token chunk boundary — the leading reading being that no yield point exists between a chunk's last one and the next chunk's first — which is the remaining tail (Future Work B.4).

### 4. Native Vision Tower & `--batch` Slot Compatibility

- **Multimodal vision prompts (`--vision`, `TALUS_VISION_MM`)**:
  - On the Rust serve loop (`TALUS_FN_RUST_VISION=1` or `--batch` Rust loop), `VisionWorker` offloads `@raw`/`@px` decoding and `VitGpu` execution onto a dedicated thread with a periodic-yielding HIP stream (`hipStreamNonBlocking`, yielding every `STRATA_VIT_YIELD_LAYERS=4` layers by default; low-priority stream opt-in via `STRATA_VIT_LOW_PRIO=1`), and `NativeEncoder` encodes directly into `Arc<MappedRows>` (`hipHostMallocMapped`) via `tk_vision_encode_raw_dev` / `tk_vision_encode_dev` (`VisionRowCache` + `DevicePictures`).
  - On the legacy C++ `--batch` fallback (`src/program/generate.cpp`), `BGENI ... @raw` frames are decoded by `StdinReader` and encoded by `tk_vision_encode_raw` into `PictureRows::HostTable` (`sp.embd_rows`).
  - Once `embed_chunk_rows` merges image embeddings into `m.emb` and `gr_broadcast` / `gr16_broadcast` populates `R`, every chunk with `t_n >= TALUS_NPU_MIN_T` receives NPU offload transparently across both text and image tokens.
- **Multi-slot batching (`--batch`, `BGEN`/`BGENI`/`BPREFILL`/`BYIELD`/`BSTOP`)**:
  - `BPREFILL` (`src/program/generate.cpp`, `rust/crates/talus-server/src/batch.rs`) runs zero-copy slot-resident prefill directly into the target slot's session with Shortest-Job-First (SJF) preemption, while a persistent `OverlapWorker` (`std::condition_variable`-driven, `OnDevice(0)` attached once) concurrently runs GPU `batch_step()` decode windows on `ver.cs()` (high-priority HIP verify stream) alongside `sp.run` GPU+NPU prefill across `slot_prefill_step`, `BPREFILL`, and eligible single-GPU `read_part` runs. The worker hands the GPU over at token-adaptive prefill yield points (`TALUS_PREFILL_YIELD_TOKENS`) placed with the mixer Q-projection still on the NPU, so the decode windows run while the NPU computes and the decode share decides how many windows each yield buys.
  - Legacy C++ `read_part` / `BGENI` paths interleave `batch_step()` decode windows (`STRATA_BATCH_DECODE_SHARE`) and honor `BYIELD` mid-read preemption.
  - Because `PrefillNpu` completes and synchronizes all NPU slices within each `sp.run` chunk (with an `op_inflight` drain guard in `Start*` and `EndChunk()` for cancelled/aborted segments), NPU offload composes safely across `BPREFILL` SJF preemptions, `BYIELD` yields, `BGEN` slot admissions, and `parallel_solo` handoffs.

### 5. `qwen35` & `glm` Rust Engine Integration (`rust/crates/talus-model/src/npu_prefill.rs`)

`NpuPrefill` wraps `talus_kernels::npu::NpuContext` in a process-wide singleton (`TALUS_NPU_DIR` opt-in, `TALUS_NPU_REQUIRED=1` strict mode) supporting multi-`M` `PlanGroups` across `K = 2048, 2560, 5120, 6144`, BF16 (`TALUS_NPU_ACT_F16=0` default) and FP16 (`TALUS_NPU_ACT_F16=1`) activation staging on `stage_stream`, explicit `reuse_act` A-buffer reuse for projections sharing the same input, and cached GGML weight slices via `talus_npu_encode_weights_ggml`:

- **`qwen35` (`rust/crates/talus-model/src/qwen35/engine.rs`)**: For `T >= TALUS_NPU_MIN_T`, splits trailing `1024`-col slices onto NPU while GPU computes leading columns via `dense_mmq_gemm_cols` / `mm_cols` (`talus_w16_gemm`, `talus_pf_i8gemm`, `tk_prefill_moe_mmq_l`, or `tk_prefill_gemm`) across attention `wq` (overlapped with `wk`/`wv`) and opt-in `wo` (`K=6144`), GDN `wqkv` and `wgate` (`z` overlapped with `gdn_seq_warp`) and opt-in `ssm_out` (`K=6144`), dense FFN `ffn_gate`/`ffn_up` (`TALUS_NPU_FFN_SLICES`), and MoE shared experts `sh_gate`/`sh_up` (overlapped with routed MoE). When `TALUS_NPU_DFLASH=1`, `DFlash` (`rust/crates/talus-model/src/qwen35/graphs.rs`) skips DFlash HIP graph capture and uses `start_small_proj`/`finish_proj` (`M=64`) to split trailing `shared_head` and `tap_proj` columns concurrently with `sel_hidden` and leading GPU columns.
- **`glm` (`rust/crates/talus-model/src/glm/{engine.rs,prefill.rs}`)**: For `t >= TALUS_NPU_MIN_T`, splits trailing `1024`-col slices onto `K=2048` NPU kernels while GPU runs leading columns via `prefill_dense_q_cols` (`tk_prefill_mmq`) across KDA `wq`/`wk`/`wv` (sharing one activation encode in `proj_multi_npu` across `kda_block` and `kda_e4`), DSA `wq_a`, and FFN `gate`/`up` (`dense_ffn`).

### 6. Opt-In `M = 64` Small-Batch Speculative & Verify Offload (`SmallNpuOps`, `StartSmallProj`)

`PrefillNpu::StartSmallProj`/`FinishSmallProj` (`src/npu/prefill_npu.cpp`, mirrored by `NpuPrefill::start_small_proj` in `npu_prefill.rs`) dispatch `1..=512`-row projections directly to the smallest registered NPU kernel (`M = 64` for `1..=64` rows across `K = 2560, 5120, 2048`) independently of `TALUS_NPU_MIN_T`, while `SmallNpuOps` (`include/strata/core/small_npu_ops.hpp`) bridges `strata_engine` (`mtp.cpp`, `verify.cpp`) to `strata_prefill` without circular library dependencies:

- **Batch MTP drafting (`TALUS_NPU_SPEC=1`)**: `MtpDrafter::draft_slots_batch` (`src/core/mtp.cpp`, delegated from `cb_mtp_draft_slots_batch` in `qwen4exp/verify_mtp.rs` when `n_slots >= TALUS_NPU_SPEC_MIN_T`) runs uncaptured batch steps and splits trailing `1024`-col slices of `self_attn.q_proj` (`TALUS_NPU_SPEC_Q_SLICES`) and `dhead_`/`head_` (`TALUS_NPU_SPEC_HEAD_SLICES`) onto the NPU concurrently with leading GPU `native_mmvq` (copied into strided outputs via `cudaMemcpy2DAsync`). Validated on `qwen4exp` with `TALUS_NPU_SPEC_MIN_T=2` across multi-slot `A=4` and overlap workloads (`--kv int8` and `--kv k8v4`); the gate's default stayed `2`: a gate of `8` was tried alongside the canonical-form batch windows (slot groups sorted by slot ID via `batch_window_canonicalize`, one captured graph set per active set whatever order the scheduler packed it, their QSA attention batched into a single multi-slot launch pair — `qsa_decode_attn_batch_slots`, `tests/hip/qsa_attn_slots_parity_test.cpp` bit-exact against the per-row launches), but a same-box A/B on the `qwen4-35b` batch windows — which average a few rows, under a full eight-row window — measured the `>= 2` NPU split faster end to end than the eager dispatch a gate of `8` forces there.  Raise it only for workloads whose windows actually reach `>= 8` rows, and re-run that A/B there first.
- **Wide uncaptured verify (`TALUS_NPU_VERIFY_SPEC=1`)**: `RustVerifier::run` and `WindowRecorder` (`qwen4exp/verify_mtp.rs`, `qwen4exp/decode.rs`) execute eager uncaptured NPU-split windows natively in Rust (`record_direct_npu`) when `T >= TALUS_NPU_VERIFY_MIN_T` (default `32`, `<= 512`) and `ar_on` holds, avoiding the C++ `Verifier::run` fallback while overlapping NPU `attn_qkv` behind `gdn_ab_multi` + `z` and NPU `attn_q` behind `K`/`V`/RoPE/`kv_append`/indexer (`qkv_slices`/`q_slices` default `2` for `T < 128`, `4` for `T >= 128`, `head_slices` default `8`), plus `Verifier::run_slot_rows` in `src/core/verify.cpp`. Remains `0` by default: live `T=32` copy-verify benchmarks confirmed that leaving zero-doorbell HIP graph capture for eager launches + `M=64` NPU dispatch trails the captured GPU graph (`QKV=2,Q=2`, `QKV=1,Q=1`, and `HEAD=8`-only all trailed captured `exec_[32]`).
- **DFlash2 lookahead (`TALUS_NPU_DFLASH=1`)**: `DFlash::draft` and `DFlash::inject_rows` (`rust/crates/talus-model/src/qwen35/graphs.rs`) offload trailing `shared_head` and `tap_proj` slices onto `M = 64` NPU kernels concurrently with GPU `sel_hidden` and leading columns.

---

## Future Work & High-Leverage Uses of the XDNA2 NPU in Talus

To keep both `gfx1151` (GPU) and `aie2p` (NPU) utilized across both **output (decode/speculative)** and **input (prefill)** workloads — including native vision and multi-slot batched serving — the following extensions remain unimplemented and target Talus's remaining bottlenecks.

### A. Boosting Output (Decode & Speculative Decoding) Rates

Interactive `T=1` decode on Strix Halo is memory-bandwidth bound, leaving GPU compute underutilized while the NPU sits idle. The NPU's ~4 MB local AIE2p SRAM and matrix throughput help decode whenever tokens are **batched/verified together** or **speculative work overlaps GPU verification**:

1. **DFlash2 / MTP Multi-Token Block Drafting & Lookahead (`qwen35`, `mimo`, `qwen4exp`)**:
   - `M = 64` `mlir-aie` kernels (`M = 64`, `K = 2560 / 5120 / 2048`, `N = 1024`) and opt-in uncaptured NPU offload are now implemented for `qwen4exp` (`TALUS_NPU_SPEC=1`) and `qwen35` DFlash2 (`TALUS_NPU_DFLASH=1`). Remaining work: benchmark `TALUS_NPU_SPEC=1` / `TALUS_NPU_DFLASH=1` crossover thresholds against XRT submission latency, and extend small-`M` offload to `mimo` DFlash.
2. **Batched Slot Verification & Multi-Slot `slot_mtp` Drafting (`--batch`, `--batch-mtp`)**:
   - Under concurrent multi-request serving in `talus-server` (`rust/crates/talus-server/src/batch.rs`), `batch_step()` (`src/program/generate.cpp`) packs `B` active slots (`ver.run_slot_rows`) into a single verification batch (`MtpDrafter::draft_slots_batch` already batches active `slot_mtp` drafts in a single captured GPU pass, over a canonical slot-order window so one graph set serves an active set).
   - Opt-in `TALUS_NPU_VERIFY_SPEC=1` now executes natively in Rust `RustVerifier` / `WindowRecorder` with `TALUS_NPU_VERIFY_MIN_T=32` and overlapped GDN `ab`+`z` / QSA `K,V,indexer` execution; remaining work is benchmarking the patched `T=32` Rust NPU path against the captured HIP graph, eliminating `mm_gpu_leading` `hipMemcpy2DAsync` extra copies (direct `ldc`-strided MMVQ), and evaluating wide `B * K >= 16..64` batch `run_slot_rows` splits on live multi-slot workloads.
3. **Zero-Stall Background Auxiliary Tasks During Decode**:
   - Between interactive decode steps (or during streaming), the NPU can asynchronously process **dense embedding/reranking models** (`M = 256..4096`) or **async session-save / context summarization prefill** for a queued request without taking GPU CUs away from the active decode stream.

### B. Boosting Input (Prefill) Rates with Vision & Batching

1. **Native Vision Tower (ViT) NPU Offload (`src/vision/vit_gpu.cu`, `src/vision/vit_npu_ops.h`, `PrefillNpu::VitGemm`)**:
   - *Implemented* — Zero-copy `MappedRows` handoff (`tk_vision_encode_raw_dev`, `Arc<MappedRows>`), fused 16-bit epilogues, async `VisionWorker` overlap, and opt-in `TALUS_NPU_VISION=1` lazy NPU offload (`K=1152` and `K=4352`, `M=256..4096`) via `g_vit_npu_ops` (`talus_npu_vit_aie2p.xclbin` under `PrefillNpu`, never preempting active LLM prefill; default `0` keeps GPU FP16 for speed and precision).
2. **Background/Parked NPU Prefill During GPU-Only Decode Phases**:
   - While `OverlapWorker` overlaps GPU `batch_step()` decode with active `slot_prefill_step`, `BPREFILL`, and eligible single-GPU `read_part` runs, `BYIELD`-parked or queued requests do not yet advance NPU-only prefill projections asynchronously when no `sp.run` prefill is active. (The active-prefill half is landed: yield windows are issued with the layer's Q-projection submitted to the NPU, and chunk-boundary yields unpark `OverlapWorker` during CPU-side PLE gather / chunk setup.)
3. **Hot MoE Experts & Zero-Waste `N=1280` / `K=640` Shexp (`qwen4exp`)**:
   - *Implemented* — `StartMoeShexp`/`FinishMoeShexp` pack `ffn_gate_shexp` + `ffn_up_shexp` (`640+640`) into the zero-waste `n_tile=80` `GEMM_{128..4096}_2560_1280` kernel (`TALUS_NPU_SHEXP_N1280=1` default, `=0` uses two `N=1024` slices), with opt-in `ffn_down_shexp` (`GEMM_{256..4096}_640_2560`, `TALUS_NPU_SHEXP_DOWN=1`, default `0`). On `fused_l` MoE layers (`TALUS_NPU_HOT_MOE=1`, default `0`), `prefill.rs` reads `cnt`/`off` from `fused::group` (`m.gu`), masks up to `TALUS_NPU_HOT_MOE_MAX` hot resident experts (`cnt >= TALUS_NPU_HOT_MOE_MIN_ROWS`) out of GPU `w16_kernel`/`fused_experts` (`nullptr` blob pointers), and executes `gate+up` (`N=1280`) -> `swiglu_packed_tn` -> `down` (`K=640, N=2560`) in micro-batches of 4 on `stage_stream` + NPU concurrently with GPU execution.
4. **Yield at the XL Prefill Chunk Boundary (`LayerYieldGuard::chunk_cb`, `OverlapWorker`)**:
   - *Implemented (pending quiet-gate end-to-end verification)* — `prefill.rs` invokes `tk_qwen4exp_p2_chunk_yield(0, t_n)` right after `stream_sync(cs)` + `end_chunk()` (granting an immediate decode window for the final two layers) and `tk_qwen4exp_p2_chunk_yield(1, t_n)` after `on_chunk` (unparking `OverlapWorker` so `batch_step()` runs concurrently during CPU-side PLE gather and chunk setup until layer 0's `layer_yield` re-engages `yield_engaged`).
   - Acceptance target — overlapped max ITL `<= 220 ms` with p95 `<= 200 ms`, XL TTFT within two percent of the `13.85` s
     baseline, overlapped decode ratio at least forty-five percent of solo (the `/tmp/opencode/probe4.py` quiet-gate
     shape; `:8081` is co-resident production — probe only inside its self-gated gaps), greedy-exact output unchanged.

### C. Runtime & Kernel Optimizations

- **Event-pool & `ready_evs` sizing / reclamation (`NpuGemm`, `PrefillNpu`)**: *Implemented* — `NpuGemm` (`src/npu/npu_gemm.cpp`) acquires/releases events via `free_events` (`AcquireEvent`/`ReleaseEvent`), and `PrefillNpu::Impl::NextReadyEvent` (`src/npu/prefill_npu.cpp`) checks `hipEventQuery` and expands `ready_evs` when all slots are pending so `>256` async chunk submits (`TALUS_NPU_OUT_SLICES=1..2`) execute cleanly without stalling; live `pp8k`/`overlap_xl` checks showed GPU `gemm_native` slightly ahead of `K=6144` NPU slices, so `TALUS_NPU_OUT_SLICES` remains `0` by default.
- **K8V4 `STRATA_HIP_WMMA` prompt attention (`src/kernels/cuda/qsa_prompt_attn.cu`)**: *Implemented* — `prompt_attn_wmma_pipe_kernel<..., K8V4=true>` now supports `--kv k8v4` (`pools.v_q4 != nullptr`) on `gfx11` (`pipe >= 1`), loading `block_q4_0` V scales and packed nibbles per 32-dim block alongside INT8 K so `--kv k8v4` retains `STRATA_HIP_WMMA=1` matrix-core prompt attention.
- **Additional `mlir-aie` shapes & LDS-packed staging (`src/npu/npu_stage.cu`, `tools/npu/talus_npu_aie2p.xclbin`, `tools/npu/talus_npu_vit_aie2p.xclbin`)**: *Implemented* — `talus_npu_aie2p.xclbin` ships 32 LLM CUs including `n_tile=80` `K=2560, N=1280` and `K=640, N=2560`, and `talus_npu_vit_aie2p.xclbin` ships 10 ViT `K=1152/4352` CUs; `npu_stage.cu` stages `v8bfp16ebs8` groups in stride-3 `uint32_t` LDS slots and writes coalesced `uint4` global stores.
- **LRU-bounded NPU weight arena (`PrefillNpu::Impl::lru_weight_cache`)**: *Implemented* — Dynamic Hot-MoE and ViT NPU weight BOs are bounded by `TALUS_NPU_WEIGHT_CACHE_MIB` (default `2048` MiB) with `free_bo_by_size` recycling so pinned BO memory stays capped under co-tenancy.
