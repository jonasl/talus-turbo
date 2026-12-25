#!/usr/bin/env bash
set -euo pipefail

# Build tools/npu/talus_npu_neutrino_aie2p.xclbin and per-shape insts_*.bin using mlir-aie + Peano.
# Usage: MLIR_AIE_VENV=/home/jlo/.venv/mlir-aie ./tools/npu/build_neutrino_xclbin.sh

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

WORKDIR="/tmp/opencode/npu_neutrino_xclbin_build"
rm -rf "${WORKDIR}"
mkdir -p "${WORKDIR}"
cd "${WORKDIR}"

# Neutrino-2 / Inkling-2 prefill GEMM shapes (15 CUs, well under 32-CU XDNA2 firmware limit):
#   K=2304, N=1024 -> Attention Q/OG/K/V (M=256..2048) & MoE gate+up (M=64..512)
#   K=3072, N=1024 -> Attention O (M=256..2048)
#   K=1152, N=1024 -> MoE down (M=64..512)
NEUTRINO_SHAPES=(
  "2048 2304 1024 128 128 4 0x9a1"
  "1024 2304 1024 128 128 4 0x9a2"
  "512  2304 1024 128 128 4 0x9a3"
  "256  2304 1024 64  128 4 0x9a4"
  "128  2304 1024 32  128 2 0x9a5"
  "64   2304 1024 16  128 1 0x9a6"
  "2048 3072 1024 128 128 4 0x9b1"
  "1024 3072 1024 128 128 4 0x9b2"
  "512  3072 1024 128 128 4 0x9b3"
  "256  3072 1024 64  128 4 0x9b4"
  "1024 1152 1024 128 128 4 0x9c1"
  "512  1152 1024 128 128 4 0x9c2"
  "256  1152 1024 64  128 4 0x9c3"
  "128  1152 1024 32  128 2 0x9c4"
  "64   1152 1024 16  128 1 0x9c5"
)

cur_xclbin=""
for idx in "${!NEUTRINO_SHAPES[@]}"; do
  read -r M K N MT NT RHO KID <<< "${NEUTRINO_SHAPES[$idx]}"
  kname="GEMM_${M}_${K}_${N}"
  obj_file="${WORKDIR}/mm_bfp_${M}x${K}x${N}_${MT}x64x${NT}_r${RHO}.o"
  inst_out="${SCRIPT_DIR}/insts_${M}x${K}x${N}.bin"
  tmp_xcl="${WORKDIR}/neutrino_step_${idx}.xclbin"
  mlir_file="${WORKDIR}/${kname}.mlir"
  prj_dir="${WORKDIR}/${kname}.prj"

  echo "=== [neutrino:${idx}] Building ${kname} (${MT}x64x${NT} rho=${RHO}, kernel_id=${KID}) ==="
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

cp "${cur_xclbin}" "${SCRIPT_DIR}/talus_npu_neutrino_aie2p.xclbin"
rm -rf "${WORKDIR}"
ls -lh "${SCRIPT_DIR}/talus_npu_neutrino_aie2p.xclbin" "${SCRIPT_DIR}"/insts_*x2304x1024.bin "${SCRIPT_DIR}"/insts_*x3072x1024.bin "${SCRIPT_DIR}"/insts_*x1152x1024.bin
