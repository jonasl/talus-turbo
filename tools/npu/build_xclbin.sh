#!/usr/bin/env bash
set -euo pipefail

# Build tools/npu/talus_npu_aie2p.xclbin and per-shape insts_*.bin using mlir-aie + Peano.
# Usage: MLIR_AIE_VENV=/home/jlo/.venv/mlir-aie ./tools/npu/build_xclbin.sh

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV="${MLIR_AIE_VENV:-/home/jlo/.venv/mlir-aie}"
if [[ ! -x "${VENV}/bin/aiecc" ]]; then
  echo "error: aiecc not found at ${VENV}/bin/aiecc (set MLIR_AIE_VENV)" >&2
  exit 1
fi

PEANO_DIR="$("${VENV}/bin/python" -c 'import llvm_aie, pathlib; print(pathlib.Path(llvm_aie.__file__).resolve().parent)' 2>/dev/null || echo "${VENV}/lib/python3.12/site-packages/llvm-aie")"
if [[ ! -d "${PEANO_DIR}/bin" ]]; then
  echo "error: llvm-aie bin not found at ${PEANO_DIR}/bin" >&2
  exit 1
fi
MLIR_AIE_INC="$("${VENV}/bin/python" -c 'import aie, pathlib; print(pathlib.Path(aie.__file__).resolve().parents[2] / "include")')"
export PATH="${VENV}/bin:${PEANO_DIR}/bin:${PATH}"

WORKDIR="/tmp/opencode/npu_xclbin_build"
rm -rf "${WORKDIR}"
mkdir -p "${WORKDIR}"
cd "${WORKDIR}"

# Primary LLM xclbin (max 32 CUs per XDNA2 hw_context firmware limit).
LLM_SHAPES=(
  "4096 2560 1024 128 128 4 0x901"
  "2048 2560 1024 128 128 4 0x902"
  "1024 2560 1024 128 128 4 0x903"
  "512  2560 1024 128 128 4 0x904"
  "256  2560 1024 64  128 4 0x905"
  "128  2560 1024 32  128 2 0x906"
  "64   2560 1024 16  128 1 0x907"
  "4096 6144 1024 128 128 4 0x911"
  "2048 6144 1024 128 128 4 0x912"
  "1024 6144 1024 128 128 4 0x913"
  "512  6144 1024 128 128 4 0x914"
  "4096 5120 1024 128 128 4 0x921"
  "2048 5120 1024 128 128 4 0x922"
  "1024 5120 1024 128 128 4 0x923"
  "512  5120 1024 128 128 4 0x924"
  "64   5120 1024 16  128 1 0x925"
  "4096 2048 1024 128 128 4 0x931"
  "2048 2048 1024 128 128 4 0x932"
  "1024 2048 1024 128 128 4 0x933"
  "512  2048 1024 128 128 4 0x934"
  "64   2048 1024 16  128 1 0x935"
  # Rank 9: Dense N=1280 (n_tile=80, num_col_tile=2) for packed Shexp (640+640) & Hot-MoE gate+up
  "4096 2560 1280 128 80  4 0x941"
  "2048 2560 1280 128 80  4 0x942"
  "1024 2560 1280 128 80  4 0x943"
  "512  2560 1280 128 80  4 0x944"
  "256  2560 1280 64  80  4 0x945"
  "128  2560 1280 32  80  2 0x946"
  # Rank 9: K=640, N=2560 (n_tile=80, num_col_tile=4) for Shexp down & Hot-MoE down
  "4096 640  2560 128 80  4 0x951"
  "2048 640  2560 128 80  4 0x952"
  "1024 640  2560 128 80  4 0x953"
  "512  640  2560 128 80  4 0x954"
  "256  640  2560 64  80  4 0x955"
)

# Secondary ViT xclbin (10 CUs): K=1152 (QKV, O, MLP up) & K=4352 (MLP down, 4304 padded to 68*64)
VIT_SHAPES=(
  "4096 1152 1024 128 128 4 0x961"
  "2048 1152 1024 128 128 4 0x962"
  "1024 1152 1024 128 128 4 0x963"
  "512  1152 1024 128 128 4 0x964"
  "256  1152 1024 64  128 4 0x965"
  "4096 4352 1024 128 128 4 0x971"
  "2048 4352 1024 128 128 4 0x972"
  "1024 4352 1024 128 128 4 0x973"
  "512  4352 1024 128 128 4 0x974"
  "256  4352 1024 64  128 4 0x975"
)

build_xclbin() {
  local tag="$1"
  local out_xclbin="$2"
  shift 2
  local -a shapes=("$@")
  local cur_xclbin=""
  for idx in "${!shapes[@]}"; do
    read -r M K N MT NT RHO KID <<< "${shapes[$idx]}"
    local kname="GEMM_${M}_${K}_${N}"
    local obj_file="${WORKDIR}/mm_bfp_${M}x${K}x${N}_${MT}x64x${NT}_r${RHO}.o"
    local inst_out="${SCRIPT_DIR}/insts_${M}x${K}x${N}.bin"
    local tmp_xcl="${WORKDIR}/${tag}_step_${idx}.xclbin"
    local mlir_file="${WORKDIR}/${kname}.mlir"
    local prj_dir="${WORKDIR}/${kname}.prj"

    echo "=== [${tag}:${idx}] Building ${kname} (${MT}x64x${NT} rho=${RHO}, kernel_id=${KID}) ==="
    "${PEANO_DIR}/bin/clang++" -O2 -std=c++20 --target=aie2p-none-unknown-elf \
      -D__AIE_API_AIE_ADF_HPP__ -DNDEBUG \
      -Wno-parentheses -Wno-attributes -Wno-macro-redefined -Wno-empty-body \
      -ffunction-sections -fdata-sections -fstack-size-section \
      -I"${MLIR_AIE_INC}" -I"${MLIR_AIE_INC}/aie_kernels" \
      -DK_PROBLEMSIZE="${K}" -DM_TILE="${MT}" -DN_TILE="${NT}" -DRHO="${RHO}" \
      -c "${SCRIPT_DIR}/mm_bfp_atb.cc" -o "${obj_file}"

    "${VENV}/bin/python" "${SCRIPT_DIR}/n32_core_atb.py" \
      --dev npu2 -M "${M}" -K "${K}" -N "${N}" -m "${MT}" -k 64 -n "${NT}" --rho "${RHO}" \
      --emit-mlir > "${mlir_file}"

    local -a xcl_in_args=()
    if [[ -n "${cur_xclbin}" ]]; then
      xcl_in_args=(--xclbin-input="${cur_xclbin}")
    fi

    "${VENV}/bin/aiecc" \
      --peano="${PEANO_DIR}" \
      --dynamic-objFifos \
      --tmpdir="${prj_dir}" \
      --get-xclbin --get-npu-insts \
      "${xcl_in_args[@]}" \
      --xclbin-name="${tmp_xcl}" \
      --xclbin-kernel-name="${kname}" \
      --xclbin-instance-name="${kname}" \
      --xclbin-kernel-id="${KID}" \
      --npu-insts-name="${inst_out}" \
      "${mlir_file}"

    cur_xclbin="${tmp_xcl}"
  done
  cp "${cur_xclbin}" "${out_xclbin}"
}

build_xclbin "llm" "${SCRIPT_DIR}/talus_npu_aie2p.xclbin" "${LLM_SHAPES[@]}"
build_xclbin "vit" "${SCRIPT_DIR}/talus_npu_vit_aie2p.xclbin" "${VIT_SHAPES[@]}"
ls -lh "${SCRIPT_DIR}/talus_npu_aie2p.xclbin" "${SCRIPT_DIR}/talus_npu_vit_aie2p.xclbin" "${SCRIPT_DIR}"/insts_*x*x*.bin
