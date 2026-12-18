#!/usr/bin/env bash
set -euo pipefail

# Build tools/npu/talus_npu_nemochonk_aie2p.xclbin and per-shape insts_*.bin using mlir-aie + Peano.
# Usage: MLIR_AIE_VENV=/home/jlo/.venv/mlir-aie ./tools/npu/build_nemochonk_xclbin.sh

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

WORKDIR="/tmp/opencode/npu_nemochonk_xclbin_build"
rm -rf "${WORKDIR}"
mkdir -p "${WORKDIR}"
cd "${WORKDIR}"

# NemoChonk (Mistral 5 Nano) prefill GEMM shapes (8 CUs, well under 32-CU firmware limit):
#   K=3072, N=1024 -> up_shexp (4 slices), wg (2 slices), wk (9 slices), ffn_up (12 slices)
#   K=4096, N=1024 -> down_shexp (3 slices), ffn_down (3 K-chunks x 3 slices)
NEMOCHONK_SHAPES=(
  "2048 3072 1024 128 128 4 0x981"
  "1024 3072 1024 128 128 4 0x982"
  "512  3072 1024 128 128 4 0x983"
  "256  3072 1024 64  128 4 0x984"
  "2048 4096 1024 128 128 4 0x991"
  "1024 4096 1024 128 128 4 0x992"
  "512  4096 1024 128 128 4 0x993"
  "256  4096 1024 64  128 4 0x994"
)

cur_xclbin=""
for idx in "${!NEMOCHONK_SHAPES[@]}"; do
  read -r M K N MT NT RHO KID <<< "${NEMOCHONK_SHAPES[$idx]}"
  kname="GEMM_${M}_${K}_${N}"
  obj_file="${WORKDIR}/mm_bfp_${M}x${K}x${N}_${MT}x64x${NT}_r${RHO}.o"
  inst_out="${SCRIPT_DIR}/insts_${M}x${K}x${N}.bin"
  tmp_xcl="${WORKDIR}/nemochonk_step_${idx}.xclbin"
  mlir_file="${WORKDIR}/${kname}.mlir"
  prj_dir="${WORKDIR}/${kname}.prj"

  echo "=== [nemochonk:${idx}] Building ${kname} (${MT}x64x${NT} rho=${RHO}, kernel_id=${KID}) ==="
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

  xcl_in_args=()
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

cp "${cur_xclbin}" "${SCRIPT_DIR}/talus_npu_nemochonk_aie2p.xclbin"
rm -rf "${WORKDIR}"
ls -lh "${SCRIPT_DIR}/talus_npu_nemochonk_aie2p.xclbin" "${SCRIPT_DIR}"/insts_*x3072x1024.bin "${SCRIPT_DIR}"/insts_*x4096x1024.bin
