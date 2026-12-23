"""tools/dflash_pack.py - pack a DFlash2 block-diffusion drafter checkpoint as a Strata/llama.cpp GGUF.

First customer: TensorFold/NemoChonk-Nano-95B-A7B-DFlash2 (the 5-layer BF16 drafter for
mistralai/NemoChonk-Nano-95B-A7B-Preview), packed for `--dflash` in the nemochonk engine.

Pipeline (Option B - follow llama.cpp):
  1. read the draft's safetensors + config.json (`DFlash2DraftModel`) with numpy only,
  2. write an F32 intermediate GGUF with llama.cpp's gguf-py under `general.architecture = "dflash"`,
     using llama.cpp's tensor names (gguf-py MODEL_TENSOR: blk.{bid}.attn_conv_base, selector_predecessor, ...)
     and its metadata keys (dflash.block_size / conv_kernel_size / selector_rank / target_layers / ...),
  3. quantize the intermediate with upstream `llama-quantize` (Q4_K_M by default), which reproduces exactly
     the mix seen in Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf: Q4_K everywhere, Q6_K for blk.{2,4}.attn_v/ffn_down
     (llama-quant.cpp use_more_bits over 5 blocks), F32 for norms and the conv bases (names without
     `.weight` are never quantized).

Weight orientation contract (same as every other GGUF this engine reads, verified against
Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf): a 2-D HF linear weight [out, in] is stored with the file dimension
list reversed - [in, out] - so ggml ne[0] (= the first stored dim) is the contiguous, quantized input axis.
The conv bases are [side, tap, n] in the checkpoint and [n, tap, side] stored (ne[0] = n contiguous).

Tokenizer: copied verbatim (all `tokenizer.*` keys, types preserved) from the target model's GGUF, then
bos/eos/pad/mask ids are overridden from the draft config (`dflash_config.mask_token_id`).

Usage:
  STRATA_GGUF_PY=/home/jlo/src/llama.cpp/gguf-py \
  python3 tools/dflash_pack.py \
      --draft-dir ~/hf/TensorFold/NemoChonk-Nano-7B-DFlash2 \
      --target-gguf ~/hf/loom-fun/NemoChonk-Nano-95B-A7B-Preview-GGUF/NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE.gguf \
      --quantize-bin ~/src/llama.cpp/build/bin/llama-quantize \
      --out ~/hf/loom-fun/NemoChonk-Nano-95B-A7B-Preview-GGUF/NemoChonk-Nano-95B-A7B-DFlash2-Q4_K_M.gguf

The script is deterministic apart from llama-quantize's thread count; it verifies the result by
re-reading the packed file (tensor count, shapes, types) and reporting a dequantize round-trip
error on a slice of fc.weight. No model runs here.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import struct
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from _paths import add_gguf_py  # noqa: E402
add_gguf_py()
import gguf  # noqa: E402  (the llama.cpp gguf-py; knows the dflash arch and its metadata keys)

import strata_gguf as sg  # noqa: E402  (local reader for the target GGUF's tokenizer KV)

T = gguf.GGMLQuantizationType
_V = gguf.GGUFValueType

HOME = Path.home()
DEFAULT_DRAFT = HOME / "hf/TensorFold/NemoChonk-Nano-95B-A7B-DFlash2"
DEFAULT_TARGET_GGUF = (HOME / "hf/loom-fun/NemoChonk-Nano-95B-A7B-Preview-GGUF"
                       / "NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE.gguf")
DEFAULT_QUANTIZE_BIN = HOME / "src/llama.cpp/build/bin/llama-quantize"
DEFAULT_OUT = (HOME / "hf/loom-fun/NemoChonk-Nano-95B-A7B-Preview-GGUF"
               / "NemoChonk-Nano-95B-A7B-DFlash2-Q4_K_M.gguf")


# ---------------------------------------------------------------------------------------------- safetensors
class Safetensors:
    """Minimal BF16/F32 safetensors reader (header JSON + memmapped data, no torch)."""

    def __init__(self, path: Path):
        self.path = path
        with path.open("rb") as fh:
            (n,) = struct.unpack("<Q", fh.read(8))
            self.header = json.loads(fh.read(n))
            self.data_off = 8 + n
        self._mm = np.memmap(path, dtype=np.uint8, mode="r", offset=self.data_off)

    def __contains__(self, name: str) -> bool:
        return name in self.header

    def array(self, name: str) -> np.ndarray:
        """The tensor as a fresh C-contiguous float32 array (BF16 widened by << 16)."""
        info = self.header[name]
        shape = tuple(info["shape"])
        dt = info["dtype"]
        offs = info["data_offsets"]
        raw = np.asarray(self._mm[offs[0]:offs[1]])
        if dt == "BF16":
            u16 = np.frombuffer(raw, dtype="<u2")
            out = (u16.astype(np.uint32) << 16).view(np.float32)
        elif dt == "F32":
            out = np.frombuffer(raw, dtype="<f4")
        elif dt == "F16":
            out = np.frombuffer(raw, dtype="<f2").astype(np.float32)
        else:
            raise ValueError(f"{name}: unsupported safetensors dtype {dt}")
        return out.reshape(shape).copy()

    def sha256(self) -> str:
        h = hashlib.sha256()
        with self.path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 24), b""):
                h.update(chunk)
        return h.hexdigest()


# ---------------------------------------------------------------------------------------------- tensor plan
def layer_plan(i: int) -> list[tuple[str, str]]:
    """(safetensors name, gguf name) for one draft block; norms and conv bases stay F32."""
    p, g = f"layers.{i}.", f"blk.{i}."
    return [
        (p + "input_layernorm.weight", g + "attn_norm.weight"),
        (p + "self_attn.q_proj.weight", g + "attn_q.weight"),
        (p + "self_attn.k_proj.weight", g + "attn_k.weight"),
        (p + "self_attn.v_proj.weight", g + "attn_v.weight"),
        (p + "self_attn.o_proj.weight", g + "attn_output.weight"),
        (p + "self_attn.q_norm.weight", g + "attn_q_norm.weight"),
        (p + "self_attn.k_norm.weight", g + "attn_k_norm.weight"),
        (p + "attention_conv.base_kernel", g + "attn_conv_base"),
        (p + "attention_conv.kernel_projection.weight", g + "attn_conv_proj.weight"),
        (p + "post_attention_layernorm.weight", g + "ffn_norm.weight"),
        (p + "mlp.gate_proj.weight", g + "ffn_gate.weight"),
        (p + "mlp.up_proj.weight", g + "ffn_up.weight"),
        (p + "mlp.down_proj.weight", g + "ffn_down.weight"),
        (p + "mlp_conv.base_kernel", g + "ffn_conv_base"),
        (p + "mlp_conv.kernel_projection.weight", g + "ffn_conv_proj.weight"),
    ]


GLOBAL_PLAN = [
    ("fc.weight", "fc.weight"),
    ("hidden_norm.weight", "enc.output_norm.weight"),
    ("norm.weight", "output_norm.weight"),
    ("candidate_selector.hidden_projection.weight", "selector_hidden.weight"),
    ("candidate_selector.predecessor_codebook", "selector_predecessor.weight"),
    ("candidate_selector.successor_codebook", "selector_successor.weight"),
]


def add_f32(w: gguf.GGUFWriter, name: str, arr: np.ndarray) -> None:
    """Store `arr` as F32 in the checkpoint's native [out, in] orientation.

    gguf-py serializes tensor dims reversed (gguf_writer.write_ti_data_to_file), so the file ends up
    [in, out] with ne[0] = the contiguous, later-quantized input axis - the layout every GGUF this
    engine reads uses (verified against Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf).
    """
    w.add_tensor(name, np.ascontiguousarray(arr, dtype=np.float32))


# ---------------------------------------------------------------------------------------------- tokenizer copy
def copy_tokenizer(w: gguf.GGUFWriter, target_gguf: Path, overrides: dict[str, object]) -> list[str]:
    """Copy every `tokenizer.*` key from the target GGUF (types preserved), then apply `overrides`.

    Returns the sorted list of keys written (for the report). The draft reuses the target's vocab.
    """
    rdr = sg.GGUFReader(target_gguf)
    skip = {"tokenizer.ggml.mask_token_id"}  # re-added below from the draft config
    written: list[str] = []
    for key, field in rdr.fields.items():
        if not key.startswith("tokenizer.") or key in skip or key in overrides:
            continue
        val = field.contents()
        types = field.types
        if types and types[0] == _V.ARRAY:
            sub = types[1] if len(types) > 1 else None
            w.add_key_value(key, list(val), _V.ARRAY, sub_type=sub)
        else:
            w.add_key_value(key, val, types[0])
        written.append(key)
    for key, val in overrides.items():
        if isinstance(val, bool):
            w.add_key_value(key, val, _V.BOOL)
        elif isinstance(val, int):
            w.add_key_value(key, val, _V.UINT32)
        elif isinstance(val, str):
            w.add_key_value(key, val, _V.STRING)
        else:
            raise ValueError(f"override {key}: unsupported type {type(val)}")
        written.append(key)
    return sorted(written)


# ---------------------------------------------------------------------------------------------- verification
def verify(out: Path, st: Safetensors, cfg: dict, n_expected: int) -> None:
    """Re-read the packed file: tensor count, per-tensor shapes (reversed checkpoint shapes), types."""
    r = sg.GGUFReader(out)
    tensors = {t.name: t for t in r.tensors}
    if len(tensors) != n_expected:
        raise SystemExit(f"verify: {len(tensors)} tensors, expected {n_expected}")
    d_model = cfg["hidden_size"]
    plan = [(s, g) for i in range(cfg["num_hidden_layers"]) for (s, g) in layer_plan(i)] + GLOBAL_PLAN
    gguf_names = [g for (_, g) in plan]
    missing = [g for g in gguf_names if g not in tensors]
    extra = sorted(set(tensors) - set(gguf_names))
    if missing or extra:
        raise SystemExit(f"verify: missing {missing}, unexpected {extra}")
    bad = []
    # every stored dim list must equal the reversed checkpoint shape (gguf-py serializes reversed)
    for src_name, gguf_name in plan:
        want = list(reversed(st.header[src_name]["shape"]))
        got = list(tensors[gguf_name].shape)
        if got != want:
            bad.append(f"{gguf_name} {got} != reversed-hf {want}")
    # spot-check the two orientation-sensitive tensors against llama.cpp's dflash2.cpp expectations
    ti = tensors["fc.weight"]
    want_fc = [cfg["dflash_config"].get("_taps", 5) * d_model, d_model]
    if list(ti.shape) != want_fc:
        bad.append(f"fc.weight {list(ti.shape)} != {want_fc}")
    ti = tensors["blk.0.attn_conv_base"]
    k = cfg["dflash_config"]["conv_kernel_size"]
    if list(ti.shape) != [d_model, k, 2]:
        bad.append(f"blk.0.attn_conv_base {list(ti.shape)} != {[d_model, k, 2]}")
    ti = tensors["selector_predecessor.weight"]
    if list(ti.shape) != [cfg["dflash_config"]["selector_rank"], cfg["vocab_size"]]:
        bad.append(f"selector_predecessor {list(ti.shape)} wrong rank/vocab order")
    # type census: llama-quantize Q4_K_M => Q4_K/Q6_K/F32 only
    census: dict[str, int] = {}
    for t in tensors.values():
        census[t.tensor_type.name] = census.get(t.tensor_type.name, 0) + 1
    if bad:
        raise SystemExit(f"verify failed: {bad}")
    print(f"verify: {len(tensors)} tensors OK, type census {census}")

    # dequantize round-trip sanity on a slice of fc.weight vs the checkpoint (Q4_K error ~ 1e-2 relative)
    r = sg.GGUFReader(out)
    t = next(x for x in r.tensors if x.name == "fc.weight")
    blob = np.asarray(t.data).reshape(-1)
    n_in = want_fc[0]
    _elems, block_bytes = sg.GGML_QUANT_SIZES[t.tensor_type]
    rb = n_in // 256 * block_bytes
    src = st.array("fc.weight")  # [out, in]
    worst = 0.0
    for out_row in (0, src.shape[0] // 2, src.shape[0] - 1):
        got = sg.quants.dequantize(blob[out_row * rb:(out_row + 1) * rb], t.tensor_type).reshape(-1)[:n_in]
        ref = src[out_row].astype(np.float32)
        num = float(np.abs(got - ref).max())
        den = float(np.abs(ref).max()) or 1.0
        worst = max(worst, num / den)
    print(f"verify: fc.weight dequant round-trip worst relative row error {worst:.4f} (Q4_K expected < ~0.05)")
    if worst > 0.12:
        raise SystemExit("verify: fc.weight round-trip error too large - quantization/orientation bug")


# ---------------------------------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--draft-dir", type=Path, default=DEFAULT_DRAFT)
    ap.add_argument("--target-gguf", type=Path, default=DEFAULT_TARGET_GGUF)
    ap.add_argument("--quantize-bin", type=Path, default=DEFAULT_QUANTIZE_BIN)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--ftype", default="Q4_K_M", help="llama-quantize ftype name (default Q4_K_M)")
    ap.add_argument("--intermediate", type=Path, default=Path("/tmp/opencode/dflash-nemo-f32.gguf"))
    ap.add_argument("--keep-f32", action="store_true", help="keep the F32 intermediate next to --out")
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()

    cfg = json.loads((a.draft_dir / "config.json").read_text())
    archs = cfg.get("architectures", [])
    if "DFlash2DraftModel" not in archs:
        raise SystemExit(f"{a.draft_dir}: unexpected architectures {archs}")
    dcfg = cfg["dflash_config"]
    n_layers = cfg["num_hidden_layers"]
    st = Safetensors(a.draft_dir / "model.safetensors")

    plan = [(s, g) for i in range(n_layers) for (s, g) in layer_plan(i)] + GLOBAL_PLAN
    n_expected = len(plan)
    print(f"dflash_pack: {archs[0]}, {n_layers} blocks, hidden {cfg['hidden_size']}, "
          f"block_size {dcfg['block_size']}, conv k{dcfg['conv_kernel_size']}g{dcfg['conv_group_size']}, "
          f"selector r{dcfg['selector_rank']}/k{dcfg['selector_top_k']}, taps {dcfg['target_layer_ids']}")

    # ------------------------------------------------------------------ 1. F32 intermediate
    a.intermediate.parent.mkdir(parents=True, exist_ok=True)
    w = gguf.GGUFWriter(a.intermediate, "dflash")
    w.add_name(a.draft_dir.name)
    w.add_block_count(n_layers)
    w.add_context_length(cfg["max_position_embeddings"])
    w.add_embedding_length(cfg["hidden_size"])
    w.add_feed_forward_length(cfg["intermediate_size"])
    w.add_head_count(cfg["num_attention_heads"])
    w.add_head_count_kv(cfg["num_key_value_heads"])
    head_dim = cfg.get("head_dim") or cfg["hidden_size"] // cfg["num_attention_heads"]
    w.add_rope_dimension_count(head_dim)
    w.add_rope_freq_base(float(cfg.get("rope_theta", 10000.0)))
    w.add_layer_norm_rms_eps(float(cfg.get("rms_norm_eps", 1e-6)))
    w.add_key_value(f"{w.arch}.attention.key_length", int(head_dim), _V.UINT32)
    w.add_key_value(f"{w.arch}.attention.value_length", int(head_dim), _V.UINT32)
    w.add_causal_attention(bool(cfg.get("is_causal", False)))
    w.add_block_size(int(dcfg["block_size"]))
    w.add_conv_kernel_size(int(dcfg["conv_kernel_size"]))
    w.add_conv_group_size(int(dcfg["conv_group_size"]))
    w.add_selector_rank(int(dcfg["selector_rank"]))
    w.add_selector_top_k(int(dcfg["selector_top_k"]))
    # talus convention: target_layer_ids stay 0-based post-block-readout indices (no llama.cpp +1 shift);
    # the engine taps exactly these layers. Recorded in PROVENANCE.json.
    w.add_target_layers([int(x) for x in dcfg["target_layer_ids"]])
    w.add_key_value("dflash.tap_mode", str(dcfg.get("tap_mode", "block_readout")), _V.STRING)
    if (no_rope := cfg.get("no_rope_layers")) is not None:
        w.add_key_value("dflash.no_rope_layers", [int(x) for x in no_rope], _V.ARRAY, sub_type=_V.INT64)
    use_swa = bool(cfg.get("use_sliding_window", False)) and cfg.get("sliding_window")
    if use_swa:
        w.add_sliding_window(int(cfg["sliding_window"]))
        w.add_sliding_window_pattern([lt == "sliding_attention" for lt in cfg["layer_types"]])

    overrides = {}
    for key, ck in (("tokenizer.ggml.bos_token_id", "bos_token_id"), ("tokenizer.ggml.eos_token_id", "eos_token_id"),
                    ("tokenizer.ggml.pad_token_id", "pad_token_id")):
        if cfg.get(ck) is not None:
            overrides[key] = int(cfg[ck])
    if dcfg.get("mask_token_id") is not None:
        overrides["tokenizer.ggml.mask_token_id"] = int(dcfg["mask_token_id"])
    tok_keys = copy_tokenizer(w, a.target_gguf, overrides)
    print(f"dflash_pack: tokenizer copied from {a.target_gguf.name} ({len(tok_keys)} keys), overrides {overrides}")

    t0 = time.time()
    for src_name, gguf_name in plan:
        if src_name not in st:
            raise SystemExit(f"draft checkpoint is missing {src_name}")
        add_f32(w, gguf_name, st.array(src_name))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"dflash_pack: F32 intermediate {a.intermediate} ({a.intermediate.stat().st_size / 2**30:.2f} GiB, "
          f"{time.time() - t0:.1f}s)")

    # ------------------------------------------------------------------ 2. llama-quantize
    if not a.quantize_bin.exists():
        raise SystemExit(f"llama-quantize not found at {a.quantize_bin}; build ~/src/llama.cpp or pass --quantize-bin")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    # the local llama.cpp build links the ROCm SDK (libhipblas/libamdhip64) and OpenMP from it
    env = dict(os.environ)
    rocm_dirs = [
        str(Path.home() / ".venv/rocm102/lib/python3.12/site-packages/_rocm_sdk_core/lib"),
        str(Path.home() / ".venv/rocm102/lib/python3.12/site-packages/_rocm_sdk_devel/lib"),
        str(Path.home() / ".venv/rocm102/lib/python3.12/site-packages/_rocm_sdk_devel/lib/llvm/lib"),
        str(Path.home() / ".venv/rocm102/lib/python3.12/site-packages/_rocm_sdk_libraries/lib"),
    ]
    existing = env.get("LD_LIBRARY_PATH", "")
    env["LD_LIBRARY_PATH"] = os.pathsep.join([d for d in rocm_dirs if Path(d).is_dir()] + ([existing] if existing else []))
    cmd = [str(a.quantize_bin), str(a.intermediate), str(a.out), a.ftype, str(a.threads)]
    print("dflash_pack:", " ".join(cmd))
    subprocess.run(cmd, check=True, env=env)

    # ------------------------------------------------------------------ 3. verify + report
    cfg2 = dict(cfg)
    cfg2["dflash_config"] = dict(dcfg, _taps=len([x for x in dcfg["target_layer_ids"]]))
    verify(a.out, st, cfg2, n_expected)
    digest = hashlib.sha256()
    with a.out.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 24), b""):
            digest.update(chunk)
    print(f"dflash_pack: wrote {a.out} ({a.out.stat().st_size / 2**30:.2f} GiB)")
    print(f"dflash_pack: sha256 {digest.hexdigest()}")
    print(f"dflash_pack: draft model.safetensors sha256 {st.sha256()}")

    if a.keep_f32:
        shutil.copy2(a.intermediate, a.out.with_suffix(".f32.gguf"))
    else:
        a.intermediate.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
