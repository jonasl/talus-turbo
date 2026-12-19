#!/bin/bash
# Build Talus for gfx1151 with a ROCm SDK into build/, build-q4lite/, and build-nemochonk/ in parallel (MMQ K-quants on: Laguna/qwen35 prefill).
#   ROCM_SDK=<sdk root>   default ~/rocm/install (pinned release SDK: ROCm 10.2.0 / TheRock gfx1151 _rocm_sdk_devel)
#   BUILD=<dir>           explicit single-geometry build dir (default: parallel flash_next -> build/ + q4_lite -> build-q4lite/ + nemochonk -> build-nemochonk/)
#   STRATA_GEOMETRY=<g>   explicit geometry (flash_next | q4_lite | nemochonk)
#   BUILD_Q4LITE=0        skip q4_lite (build-q4lite/)
#   BUILD_NEMOCHONK=0     skip nemochonk (build-nemochonk/)
#   TARGETS="..."  Q4LITE_TARGETS="talus_kernels"  NEMOCHONK_TARGETS="talus_kernels_nemochonk nemochonk_kernels_test"  JOBS=N
set -eo pipefail
cd "$(dirname "$0")"

# Default invocation (neither BUILD nor STRATA_GEOMETRY explicitly set):
# run enabled geometries in parallel (flash_next + q4_lite + nemochonk), splitting JOBS across them.
if [ -z "${BUILD:-}" ] && [ -z "${STRATA_GEOMETRY:-}" ] && { [ "${BUILD_Q4LITE:-1}" != 0 ] || [ "${BUILD_NEMOCHONK:-1}" != 0 ]; }; then
  N_BUILD=1
  [ "${BUILD_Q4LITE:-1}" != 0 ] && N_BUILD=$(( N_BUILD + 1 ))
  [ "${BUILD_NEMOCHONK:-1}" != 0 ] && N_BUILD=$(( N_BUILD + 1 ))
  TOTAL_JOBS=${JOBS:-12}
  J_EACH=$(( (TOTAL_JOBS + N_BUILD - 1) / N_BUILD ))
  [ "$J_EACH" -lt 1 ] && J_EACH=1
  # Build truly shared quant/MMVQ/BF16/dequant leaf library once, then link both shared and q4_lite against it.
  if [ "${BUILD_COMMON:-1}" != 0 ]; then
    echo "build.sh: building shared common kernel library (build-common/libtalus_common.so, -j$TOTAL_JOBS)"
    ( set -eo pipefail
      BUILD=build-common STRATA_GEOMETRY=common BUILD_Q4LITE=0 BUILD_NEMOCHONK=0 TARGETS=talus_common JOBS="$TOTAL_JOBS" ./build.sh "$@" 2>&1 \
        | sed -u 's/^/[common]     /'
    )
    mkdir -p build build-q4lite
    install -m 0755 build-common/libtalus_common.so build/libtalus_common.so
    if [ "${BUILD_Q4LITE:-1}" != 0 ]; then
      install -m 0755 build-common/libtalus_common.so build-q4lite/libtalus_common.so
    fi
    COMMON_LIB_ARG="-DTALUS_COMMON_LIB=$(pwd -P)/build-common/libtalus_common.so"
  else
    COMMON_LIB_ARG=""
  fi
  DESC="shared (build/, -j$J_EACH)"
  [ "${BUILD_Q4LITE:-1}" != 0 ] && DESC="$DESC + q4_lite (build-q4lite/, -j$J_EACH)"
  [ "${BUILD_NEMOCHONK:-1}" != 0 ] && DESC="$DESC + nemochonk (build-nemochonk/, -j$J_EACH)"
  echo "build.sh: parallel build: $DESC"
  PID_FN=""
  PID_Q4=""
  PID_NC=""
  trap 'kill ${PID_FN:-} ${PID_Q4:-} ${PID_NC:-} 2>/dev/null || true' INT TERM
  ( set -eo pipefail
    BUILD=build STRATA_GEOMETRY=flash_next BUILD_Q4LITE=0 BUILD_NEMOCHONK=0 CMAKE_EXTRA="${CMAKE_EXTRA:-} $COMMON_LIB_ARG" JOBS="$J_EACH" ./build.sh "$@" 2>&1 \
      | sed -u 's/^/[shared]     /'
  ) &
  PID_FN=$!
  if [ "${BUILD_Q4LITE:-1}" != 0 ]; then
    ( set -eo pipefail
      BUILD=build-q4lite STRATA_GEOMETRY=q4_lite BUILD_Q4LITE=0 BUILD_NEMOCHONK=0 TARGETS="${Q4LITE_TARGETS:-talus_kernels}" CMAKE_EXTRA="${CMAKE_EXTRA:-} $COMMON_LIB_ARG" JOBS="$J_EACH" ./build.sh "$@" 2>&1 \
        | sed -u 's/^/[q4_lite]    /'
    ) &
    PID_Q4=$!
  fi
  if [ "${BUILD_NEMOCHONK:-1}" != 0 ]; then
    ( set -eo pipefail
      BUILD=build-nemochonk STRATA_GEOMETRY=nemochonk BUILD_Q4LITE=0 BUILD_NEMOCHONK=0 TARGETS="${NEMOCHONK_TARGETS:-talus_kernels_nemochonk nemochonk_kernels_test}" JOBS="$J_EACH" ./build.sh "$@" 2>&1 \
        | sed -u 's/^/[nemochonk]  /'
    ) &
    PID_NC=$!
  fi
  RC_FN=0; wait "$PID_FN" || RC_FN=$?
  RC_Q4=0; [ -n "$PID_Q4" ] && { wait "$PID_Q4" || RC_Q4=$?; }
  RC_NC=0; [ -n "$PID_NC" ] && { wait "$PID_NC" || RC_NC=$?; }
  trap - INT TERM
  mkdir -p build
  if [ "$RC_FN" != 0 ] || [ "$RC_Q4" != 0 ] || [ "$RC_NC" != 0 ]; then
    RC=$RC_FN
    [ "$RC" = 0 ] && RC=$RC_Q4
    [ "$RC" = 0 ] && RC=$RC_NC
    echo "build.sh: FAILED rc=$RC" > build/build-repo.result
    echo "build.sh: parallel build FAILED (shared=$RC_FN, q4_lite=$RC_Q4, nemochonk=$RC_NC)" >&2
    exit "$RC"
  fi
  echo "build.sh: OK" > build/build-repo.result
  OUT="build/libtalus_kernels.so"
  [ "${BUILD_Q4LITE:-1}" != 0 ] && OUT="$OUT + build-q4lite/libtalus_kernels_q4lite.so"
  [ "${BUILD_NEMOCHONK:-1}" != 0 ] && OUT="$OUT + build-nemochonk/libtalus_kernels_nemochonk.so"
  echo "build.sh: parallel build OK ($OUT)"
  exit 0
fi

SDK=${ROCM_SDK:-$HOME/rocm/install}
BUILD=${BUILD:-build}
# Result file (rust-port, 2026-11-09): "build.sh: OK" or "build.sh: FAILED rc=N" in $BUILD/build-repo.result, written on
# EVERY exit of this script, so a caller that hides the exit status (`./build.sh; true`, `./build.sh | tail` without
# pipefail, a wrapper) can still be checked: ops/remote-build.sh fails the call on a FAILED line written during it.
mkdir -p "$BUILD"; RESULT="$(cd "$BUILD" && pwd -P)/build-repo.result"; rm -f "$RESULT"
trap 'rc=$?; if [ $rc = 0 ]; then echo "build.sh: OK" > "$RESULT"; else echo "build.sh: FAILED rc=$rc" > "$RESULT"; fi' EXIT
# the device libraries: $SDK/amdgcn/bitcode in the wheels' layout, $SDK/lib/llvm/amdgcn/bitcode in an install tree
BC=$SDK/amdgcn/bitcode
[ -d "$BC" ] || BC=$SDK/lib/llvm/amdgcn/bitcode
CXX_HIP=$SDK/lib/llvm/bin/clang++
[ -x "$CXX_HIP" ] || CXX_HIP=$SDK/llvm/bin/clang++
[ -r "$SDK/include/hip/hip_runtime.h" ] || { echo "build.sh: $SDK/include/hip/hip_runtime.h not found (ROCM_SDK must be the SDK root)" >&2; exit 1; }
export ROCM_PATH=$SDK HIP_PATH=$SDK HIP_PLATFORM=amd
export PATH=$SDK/bin:$SDK/lib/llvm/bin:$PATH
export LD_LIBRARY_PATH=$SDK/lib:$SDK/lib/rocm_sysdeps/lib:$SDK/lib/llvm/lib:${LD_LIBRARY_PATH:-}
# A system ROCm's headers (Fedora's rocm-hip-devel: older ones in /usr/include/hip) shadow the SDK's: clang adds
# --rocm-path's include dir with -idirafter, i.e. AFTER /usr/include (talus-public#2). Then -isystem $SDK/include puts
# the SDK's first. Only when such headers exist: the flag changes every TU's CUID (a hash of the command line), so the
# library's symbol names; without a system ROCm the command line and the library stay byte-identical.
HIPFLAGS="--rocm-path=$SDK --rocm-device-lib-path=$BC"
for d in /usr/include/hip /usr/local/include/hip; do
  if [ -e "$d" ]; then
    echo "build.sh: $d (a system ROCm) found: the SDK's headers go first (-isystem $SDK/include)"
    HIPFLAGS="$HIPFLAGS -isystem $SDK/include"; break
  fi
done
# An existing cache that spells the compiler's path differently (a venv's lib64 -> lib link, `talus update`) makes CMake
# delete the cache and configure again WITHOUT the options below: no HIP, "unknown target talus_kernels". Start fresh.
if [ -f "$BUILD/CMakeCache.txt" ]; then
  OLD_HIP=$(sed -n 's/^CMAKE_HIP_COMPILER:[A-Z]*=//p' "$BUILD/CMakeCache.txt" | head -n 1)
  if [ -n "$OLD_HIP" ] && [ "$OLD_HIP" != "$CXX_HIP" ]; then
    echo "build.sh: the HIP compiler path changed ($OLD_HIP -> $CXX_HIP): configuring from scratch"
    rm -rf "$BUILD/CMakeCache.txt" "$BUILD/CMakeFiles"
  fi
fi
GEO_FLAG=""
if [ "${STRATA_GEOMETRY:-}" = "common" ]; then
  cmake -S . -B "$BUILD" -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DSTRATA_ENABLE_HIP=ON -DSTRATA_ENABLE_CUDA=OFF -DTALUS_BUILD_COMMON=ON \
    -DCMAKE_HIP_ARCHITECTURES=gfx1151 -DGPU_TARGETS=gfx1151 -DAMDGPU_TARGETS=gfx1151 \
    -DCMAKE_HIP_COMPILER=$CXX_HIP -DCMAKE_HIP_COMPILER_ROCM_ROOT=$SDK \
    "-DCMAKE_PREFIX_PATH=$SDK;$SDK/lib/rocm_sysdeps;$SDK/lib/llvm" \
    "-DCMAKE_HIP_FLAGS=$HIPFLAGS" ${CMAKE_EXTRA:-}
  cmake --build "$BUILD" --target talus_common -j ${JOBS:-12} 2>&1 | { grep -v "^\[" || [ $? -eq 1 ]; }
  exit 0
fi
if [ "${STRATA_GEOMETRY:-}" = "nemochonk" ]; then
  cmake -S . -B "$BUILD" -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DTALUS_BUILD_NEMOCHONK=ON \
    -DCMAKE_HIP_ARCHITECTURES=gfx1151 -DGPU_TARGETS=gfx1151 -DAMDGPU_TARGETS=gfx1151 \
    -DCMAKE_HIP_COMPILER=$CXX_HIP -DCMAKE_HIP_COMPILER_ROCM_ROOT=$SDK \
    "-DCMAKE_PREFIX_PATH=$SDK;$SDK/lib/rocm_sysdeps;$SDK/lib/llvm" \
    "-DCMAKE_HIP_FLAGS=$HIPFLAGS" ${CMAKE_EXTRA:-}
  cmake --build "$BUILD" --target ${TARGETS:-talus_kernels_nemochonk nemochonk_kernels_test} \
    -j ${JOBS:-12} 2>&1 | { grep -v "^\[" || [ $? -eq 1 ]; }
  exit 0
fi
if [ -n "${STRATA_GEOMETRY:-}" ] && [ "$STRATA_GEOMETRY" != "flash_next" ]; then
  GEO_FLAG="-DSTRATA_GEOMETRY=$STRATA_GEOMETRY"
fi
cmake -S . -B "$BUILD" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_HIP=ON -DSTRATA_ENABLE_CUDA=OFF -DSTRATA_PREFILL_MMQ=ON -DSTRATA_MMQ_KQUANTS=ON \
  -DCMAKE_HIP_ARCHITECTURES=gfx1151 -DGPU_TARGETS=gfx1151 -DAMDGPU_TARGETS=gfx1151 \
  -DCMAKE_HIP_COMPILER=$CXX_HIP -DCMAKE_HIP_COMPILER_ROCM_ROOT=$SDK \
  "-DCMAKE_PREFIX_PATH=$SDK;$SDK/lib/rocm_sysdeps;$SDK/lib/llvm" \
  "-DCMAKE_HIP_FLAGS=$HIPFLAGS" ${GEO_FLAG} ${CMAKE_EXTRA:-}
# Content check (tools/src-manifest.sh): a source edited since the last build is rebuilt even when an object looks newer
# than it by mtime (an object compiled on a build VM from content edited meanwhile on the dev host came back with the later mtime).
if [ "${STALE_CHECK:-1}" != 0 ]; then
  tools/src-manifest.sh refresh "$BUILD"
  tools/src-manifest.sh snap "$BUILD"
else
  rm -f "$BUILD/src-manifest" "$BUILD/src-manifest.new"   # not checked: the next checked build starts from "unknown"
fi
cmake --build "$BUILD" --target ${TARGETS:-talus_kernels talus_glm talus_gemma4 talus-pf-bench talus-attn-bench hip_laguna_mmvq_check} \
  -j ${JOBS:-12} 2>&1 | { grep -v "^\[" || [ $? -eq 1 ]; }

# Stale-build guard: every requested target's output must be newer than each source file it depends on (the direct
# inputs ninja knows plus the headers in its objects' depfiles). Catches a build that "succeeded" while leaving an old
# libtalus_kernels.so behind (e.g. the target was not built, or a failure got swallowed), and a source whose content
# changed while the build ran (tools/src-manifest.sh verify). STALE_CHECK=0 skips it.
if [ "${STALE_CHECK:-1}" != 0 ]; then
  SRC=$(pwd -P)
  for t in ${TARGETS:-talus_kernels talus_glm talus_gemma4 talus-pf-bench talus-attn-bench hip_laguna_mmvq_check}; do
    q=$(ninja -C "$BUILD" -t query "$t")
    if printf '%s\n' "$q" | sed -n 2p | grep -q 'input: phony'; then out=$(printf '%s\n' "$q" | sed -n 3p | tr -d ' '); else out=$t; fi
    [ -f "$BUILD/$out" ] || { echo "build.sh: STALE CHECK FAILED: $t -> $BUILD/$out does not exist" >&2; exit 1; }
    ins=$(ninja -C "$BUILD" -t inputs "$t")
    newer=$( { printf '%s\n' "$ins"; ninja -C "$BUILD" -t deps $(printf '%s\n' "$ins" | grep '\.o$') 2>/dev/null \
               | grep '^    ' ; } | sed 's/^ *//' | grep "^$SRC/" | sort -u \
             | while read -r f; do if [ "$f" -nt "$BUILD/$out" ]; then echo "$f"; fi; done | head -5 || true)
    [ -z "$newer" ] || { echo "build.sh: STALE CHECK FAILED: $BUILD/$out is older than:" >&2; echo "$newer" >&2; exit 1; }
  done
  tools/src-manifest.sh verify "$BUILD" >&2 || { echo "build.sh: STALE CHECK FAILED: a source changed during the build (run it again)" >&2; exit 1; }
  tools/src-manifest.sh record "$BUILD"   # only a verified build vouches for its sources
  echo "build.sh: stale check OK (${TARGETS:-default targets})"
fi
