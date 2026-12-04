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
MLIR_AIE_INC="$("${VENV}/bin/python" -c 'import aie, pathlib; print(pathlib.Path(aie.__file__).resolve().parents[2] / "include")')"
export PATH="${VENV}/bin:${PEANO_DIR}/bin:${PATH}"

WORKDIR="/tmp/opencode/npu_xclbin_build"
rm -rf "${WORKDIR}"
mkdir -p "${WORKDIR}"
cd "${WORKDIR}"

# Format: "M K N m_tile n_tile rho kernel_id"
SHAPES=(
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
)

CUR_XCLBIN=""
for idx in "${!SHAPES[@]}"; do
  read -r M K N MT NT RHO KID <<< "${SHAPES[$idx]}"
  KNAME="GEMM_${M}_${K}_${N}"
  OBJ_FILE="${WORKDIR}/mm_bfp_${M}x${K}x${N}_${MT}x64x${NT}_r${RHO}.o"
  INST_OUT="${SCRIPT_DIR}/insts_${M}x${K}x${N}.bin"
  TMP_XCL="${WORKDIR}/step_${idx}.xclbin"
  MLIR_FILE="${WORKDIR}/${KNAME}.mlir"
  PRJ_DIR="${WORKDIR}/${KNAME}.prj"

  echo "=== [${idx}] Building ${KNAME} (${MT}x64x${NT} rho=${RHO}, kernel_id=${KID}) ==="
  "${PEANO_DIR}/bin/clang++" -O2 -std=c++20 --target=aie2p-none-unknown-elf \
    -D__AIE_API_AIE_ADF_HPP__ -DNDEBUG \
    -Wno-parentheses -Wno-attributes -Wno-macro-redefined -Wno-empty-body \
    -ffunction-sections -fdata-sections -fstack-size-section \
    -I"${MLIR_AIE_INC}" -I"${MLIR_AIE_INC}/aie_kernels" \
    -DK_PROBLEMSIZE="${K}" -DM_TILE="${MT}" -DN_TILE="${NT}" -DRHO="${RHO}" \
    -c "${SCRIPT_DIR}/mm_bfp_atb.cc" -o "${OBJ_FILE}"

  "${VENV}/bin/python" "${SCRIPT_DIR}/n32_core_atb.py" \
    --dev npu2 -M "${M}" -K "${K}" -N "${N}" -m "${MT}" -k 64 -n "${NT}" --rho "${RHO}" \
    --emit-mlir > "${MLIR_FILE}"

  XCL_IN_ARGS=()
  if [[ -n "${CUR_XCLBIN}" ]]; then
    XCL_IN_ARGS=(--xclbin-input="${CUR_XCLBIN}")
  fi

  "${VENV}/bin/aiecc" \
    --peano="${PEANO_DIR}" \
    --dynamic-objFifos \
    --tmpdir="${PRJ_DIR}" \
    --get-xclbin --get-npu-insts \
    "${XCL_IN_ARGS[@]}" \
    --xclbin-name="${TMP_XCL}" \
    --xclbin-kernel-name="${KNAME}" \
    --xclbin-instance-name="${KNAME}" \
    --xclbin-kernel-id="${KID}" \
    --npu-insts-name="${INST_OUT}" \
    "${MLIR_FILE}"

  CUR_XCLBIN="${TMP_XCL}"
done

cp "${CUR_XCLBIN}" "${SCRIPT_DIR}/talus_npu_aie2p.xclbin"
ls -lh "${SCRIPT_DIR}/talus_npu_aie2p.xclbin" "${SCRIPT_DIR}"/insts_*x*x*.bin
