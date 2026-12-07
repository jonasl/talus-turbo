# Engine bring-up journal

A working log for agents adding a **new model family** to Talus. It is written
by the person doing a bring-up, for the next one. It records what actually
worked, in what order, and the traps that cost hours. The four completed
bring-ups (qwen4exp, mimo, qwen35moe, gemma4) all followed roughly the arc
below; every one of them also hit at least three of the pitfalls.

This is NOT `ARCHITECTURE.md` (that describes the settled design) and NOT
`METHODOLOGY.md` (that describes benchmark doctrine). When a note here
outlives its incident, promote it into one of those.

## The arc that works

1. **Audit the tensors before writing a line of code.** Dump every GGUF
   tensor's name, qtype, and shape to a file (`tools/gguf_reader.py`) and read
   the whole listing. Geometry constants (head_dim per layer class, expert
   counts, vocab, tied embeddings, per-layer scalars) come off this dump, not
   from the HF config — the quantizer and the exporter both lie sometimes, the
   file does not. The dump is also the spec you keep re-reading when a loader
   assertion fires at 2 a.m.
2. **Reverse-engineer the number conventions from the file, not the paper.**
   Which norms have gains, which are weightless, whether `+1` is baked into a
   norm gain, whether per-layer output scales are folded or live, whether the
   LM head is tied and how the softcap is placed — all of these are *observed*
   properties of a checkpoint. Load slices as f32 and measure (see
   [[Measure, don't infer]]). An assumed convention is the most expensive bug
   class in a bring-up: every downstream number is subtly wrong and nothing
   crashes.
3. **Fork the nearest engine, don't compose one.** The engine crates are
   deliberately similar (weights.rs / engine.rs / serve.rs / mtp.rs). Forking
   keeps the serve protocol and lifecycle correct by construction; you spend
   the saved time on the forward pass. Divergences (new kernels) come later,
   once a reference implementation on the host proves what the kernel must
   compute.
4. **Host-oracle first, kernels second.** Implement every novel numeric path
   twice: once in the device kernel, once as a dead-simple host loop behind an
   env flag (`TALUS_<ARCH>_HOST_ATTN=1`). Parity between them is the bring-up's
   spine. Until parity, the *oracle* is the engine; after parity, the kernel is.
   Never debug a kernel against expected outputs; debug oracle-vs-kernel — the
   oracle is boring enough to be right.
5. **Prove numerics bottom-up with checkpoints, not top-down with loss.**
   A `dbg_probe(tag, dev_ptr, n)` that syncs and reports `nan-count/maxabs` at
   each stage boundary catches everything, because NaN is loud. Finiteness
   first, magnitudes second, exactness third: a stage whose maxabs is 100× its
   reference is wrong in exactly the way logits-with-softcap hide.
6. **Microtest kernels standalone as soon as they exist.** A ~60-line python
   ctypes script against `libtalus_kernels.so` (synthetic blocks in, dot out)
   iterates in seconds instead of minutes per engine run and has no model to
   blame. Every kernel in gemma4 got one; every "impossible" engine bug
   dissolved at this level.

## Forensics patterns that paid

- **Measure, don't infer.** Slice the GGUF tensor file at computed byte
  offsets (`tools/gguf_reader.py` knows block geometries), reinterpret as f16/f32,
  and print mean/max/NaN-bit-pattern counts. Three conventions were *decided*
  this way for gemma4: (a) q_norm gains contain +1 baked (mean ≈ 1.02 — a bare
  gain vector would be ≈ 0; the guard "fires only if mean < 0.2"), (b) the Q5_1
  down-expert blocks are canonical 24 B, verified by scanning file bytes for
  NaN half-patterns at stride 24 vs 26 — zero hits at 24, ~496k at 26, (c) the
  layer_output_scale vectors ship raw (γ-folded ones would land ~1, raw ones
  measured ~0.07, matching an active-scaling schedule).
- **Determinism before parity.** Two identical runs must produce bit-identical
  logits (fp32 atomics in MoE accumulation can silently make a run-to-run
  differ). Diff two same-config dumps before interpreting any oracle-vs-kernel
  delta; a "structural" bug at cos=0.95 can be routing jitter at
  cos=0.999 + luck.
- **Harness bugs are bugs too.** A parity microtest that fails has three
  suspects — kernel, reference, and harness. The Q5_1 kernel looked wrong for
  hours while the python harness built Q8_1 activation blocks as
  `d+qs+pad`; the *kernel* was right and the "missing quarter of the dot"
  signature is exactly what that harness error produces. Suspect the harness
  with equal vigor: its inputs are the only part not production-reviewed.
- **Bisect with env, not with commits.** `TALUS_<ARCH>_DOWN_Q=8` (force a
  qtype), `ZERO_X` (zero an input), per-layer checkpoint probes — a binary
  search through subsystems via env flags found the gemma4 NaN source in
  ~30 min after a night of reading code didn't.
- **The "exactly half" and "all-NaN" signatures are diagnostic.** All-NaN from
  a quant path = reading fp8/int8 bytes through fp16 (d,min) halves (NaN
  nibbles in the high half). Exactly-half coverage = a word-stride bug
  (stride-2 indexing of stride-1 data). Exactly-1-ulp drift on int dots = the
  scale/offset convention, not the packing.
- **Recon-from-own-inputs separates compute from chaos.** When a stage's
  oracle cos is bad, rebuild it in python from the engine's *own* dumped
  inputs and ids with fp32 weights: cos≈1 means the kernel is faithful to
  what it was given, and the divergence lives upstream (or in routing
  reshuffle, which a cross-reconstruction on the oracle's *own* top-k settles
  in one table). This session turned a "down-GEMM defect" hunt into a
  two-cause commit list with that single instrument.

## Pitfalls (each one cost time; each is a sentence)

1. **Q8_1 GGML block is `d(f16) + pad(f16) + qs(32×i8)`** — the padding sits
   between scale and codes; there is no trailing pad. (Q8_0 has none because
   2+32=34... the pad exists to keep 32-byte code alignment; do not "clean it
   up" in python.)
2. **Q5_1 is 24 B = `d,m halves + qh[4] + qs[16]`** (ggml enum **7**, which is
   also the `native_mmvq` dispatch case), and `qs` is a **nibble PLANE, not
   consecutive pairs**: byte `j` carries element `j`'s low nibble and element
   `j+16`'s high nibble.  Pair-consecutive decoding — the Q4-family template
   default — misroutes every product (down-experts sat at cos 0.69 until the
   plane was restored; the pip `gguf` python class is bit-for-bit the file).
   Its fp5 bit-plane (`qh`) is element-indexed (bit *e* = fifth bit of element
   *e*), so the `(qh >> 4W) & 0x11111111` shortcut picks elements `W, W+8,
   W+16, W+24`, not four consecutive ones (it *looks* like it works; it misses
   20/32 products).
3. **`tk_*` entry points have non-obvious input residency contracts** — e.g.
   `tk_embed_q8_0` wants a *device* token-id array (upload into a scratch
   `tok` buffer first), and `tk_mmvq_ids`' `x_per_id` indexes activation
   *columns* by `ids[k]`, so a synthetic test passing `ids=[1]` with one x
   column reads past the buffer and "works" (garbage) on some shapes, halves
   on others.
4. **Scratch-region arithmetic is a memory-corruption minefield.** The gemma4
   O-proj needs Q8_1 quantized rows of width up to `16·512=8192`; writing them
   into the base scratch region overran the residual stream (NaN that
   *migrated* — appeared in layers 1+ after layer 0 was probed clean). Wide
   tensors get a dedicated scratch offset computed from the *other* residents'
   sizes, not `base + guess`.
5. **A weightless final RMSNorm cancels a global gain** — the running
   `layer_output_scale` product γ needs no application at the head *because*
   every consumer is behind an un-gained RMSNorm. Applying it there corrupted
   logits by γ (tiny) while every intermediate probe stayed clean: "γ cancels
   by construction" must be checked at every consumer, one norm at a time.
6. **Softcap saturating ties reorder argmax.** At ±100k raw logits with
   `tanh` cap 30, every large positive logit lands on *exactly* +30.0 — the
   argmax then returns the lowest tied *index*, i.e. token id 1, which looked
   like "the model only emits EOS". Check the raw scale before the sampler.
7. **Engine probe code is itself code** — debug probes slicing
   `stream[..4096]` crashed the bring-up at t=1 (length 2816). Bound probes by
   `t*h`.
8. **`export FOO=bar ./build.sh` is not a prefix assignment** — bash parses
   `export FOO=x command` as "export a variable named `command`". Put the
   assignment on its own, or `FOO=x ./build.sh`.
9. **build.sh can exit 1 with no `error:` line** (grep the full log, not
   `error:`, and check object-file mtimes before believing a kernel edit
   landed).
10. **The host oracle must share the kernel's side effects.** A prefill kernel
    that *also* stores K/V (rope epilogue) makes the oracle path silently skip
    the store — oracle-vs-kernel deltas then live in cache state, not in the
    attention math, and they appear only from token 2 onward (or, if the
    oracle reads back what a *previous* layer's kernel stored, from layer 2
    onward: the t=1 gemma4 delta). An oracle should call the same store
    kernels; if it can't, probe the cache rows in both modes.
11. **`(*mut c_void)::add` is BYTE arithmetic.** A device-handle struct whose
    `off()` helper walks elements invites a raw `.dev.add(i)` next to it; on an
    int32 array that shifts every consumer by `4i` bytes — a "six ids off"
    expert selection that leaves token 0 perfect and every other token
    *plausible garbage*, surviving an entire bisection because every per-token
    dump was read back through the same wrong offset in the tooling. Grep raw
    `.dev.add(` on typed buffers before believing a multi-token numeric pass.
12. **Fine-grained MoE routing is a chaotic system; per-layer cos decay is not
    a compute defect.** Once expert arithmetic is proven (recon-from-own-
    logits), the remaining h2 decay is top-8 reshuffling of near-tied logits
    under the quantized-stream drift each layer adds — legitimate quant-model
    behavior.  The acceptance question is end-to-end: does the engine's final
    logit argmax match the oracle's, step by step.
13. **Stage-dump geometry is part of the dump's contract.** STREAM rows are
    *post-layer* (prefill tables offset by L−1 to name them block_in); decode
    forwards write a different block count than prefill's (t==1 gate);
    LOGITS_DUMP fires before the `/EMBD_SCALE` undo and therefore reads
    EMBD_SCALE-hot.  Re-derive a dump's layout from the call site before interpreting a
    table from it — every confident wrong conclusion this session came from a
    correct number read with the wrong map.
14. **Submodule-hook oracles inherit the architecture's naming lies.**  In the
    gemma4 HF graph `post_attention_layernorm`/`post_feedforward_layernorm_{1,2}`
    are *not* the residual-add contributions: the block identity
    `F_L == F_{L−1} + A_L + H1_L + H2_L` fails to close at every layer and
    sign (`‖F_L − F_{L−1} − A − H1 − H2‖ ≈ ‖A + H1 + H2‖` — the captured
    "contributions" are off-path tensors of larger norm than the stream).
    Submodule-level "golden stage vectors" must be validated against the
    block-delta closure (`‖F_L − F_prev − Σ captured‖ ≈ 0`) *before* serving
    as reference; the golden-reference pattern's muscle comes from capturing
    block OUTPUTS and differencing them, never from trusting module names.
15. **GGUF meta shapes are transposed relative to `dequantize` output.**
    `token_embd.weight` reports its meta shape as (dim, vocab) while
    `dequantize()` already returns the vocab-major (vocab, dim) array;
    re-shaping "by the meta shape" and transposing fabricates a cos≈0.02
    embedding-garbage verdict for every token.  Cross-check orientation
    against a known HF row before believing any dequantized-table claim.
16. **Host-dereferenced device memory needs sync brackets on xnack parts.**
    `TALUS_GEMMA4_HOST_ATTN` computed correct FP32 attention yet its every
    measurement was fiction: at t=1 the GPU and oracle streams diverged at
    cos 0.12–0.61 across every layer until two `hipDeviceSynchronize` calls
    bracketed the oracle's pool reads and its h2d publish — then bit-exact.
    `hipMemcpy` to the null stream is in-order for *kernels*, but the host's
    own reads of device-written buffers (and the debug echo of `o` as zeros
    minutes before the o-projection consumed real values) can hit stale
    caches.  Any read-side oracle over device buffers must sync in *and* out.

## gemma4 quick facts (this tree)

- Geometry: 30 layers, hidden 2816, 16 Q-heads; SWA layers head_dim 256 /
  8 KV / window 1024 (ring capacity == window); global layers (every 6th,
  5..29) head_dim 512 / 2 KV and **V ≡ K** (normed, rope'd, shared). top-8 of
  128 experts, ffn_expert 704, vocab 262144 (token_embd rows authoritative),
  tied head + tanh softcap 30, embedding pre-scale √2816 folded into Q8_0
  deltas (divide logits by it host-side before sampling).
- UD-Q4_K_XL quantizes the 60 FFN expert tensors *only* (types Q4_K/Q5_K/
  Q6_K family); attention, embeddings, and output ride the file as F16
  (embeddings re-quantized engine-side to q8_0-prescaled; MMvQ activations
  are q8_1-blocked per `native_quantize_q8_1_kernel`).  A Q8_K_XL twin
  file exists alongside.
- Memory discipline: the box co-hosts production qwen4 (~65 GiB) whose
  watchdog `_exit(3)`s below ~8 GiB MemAvailable — any ≥40 GiB allocation
  (HF oracles, Q8 loads) must self-gate on MemAvailable ≥ 66 GiB first.
- p-RoPE, no cos/sin tables: engine uploads ω vectors only (global base 1e6 →
  64 of 256 pairs nonzero; SWA base 1e4 → fully populated). ω=0 ⇒ identity, so
  one kernel handles both layer classes; rotation via
  `tk_gemma4_head_norm_rope` (laguna's `tk_head_norm_rope` is hardwired 128).
- Kernels: `tk_gemma4_attn_{decode,prefill}` (FP32, templated NH ∈ {1,2} for
  the 512-dim two-half case), `tk_gemma4_head_norm_rope`; Q5_1 ids path in
  `native_mmvq` (dispatch case 7, `tk_qtype_block_size` → 32).
- Bring-up envs (strip before commit): `TALUS_GEMMA4_{HOST_ATTN, DEBUG,
  DETECT_DEBUG, PROBE_SYNC, PROBE_HEX, ZERO_X, DOWN_Q, LOGITS_DUMP}`.

## The golden-reference pattern

Parity against YOUR OWN oracle proves the kernel matches YOUR understanding.
The checkpoint's reference implementation is the only judge of the
UNDERSTANDING. The move that broke the gemma4 logit mystery for good: run the
HF checkpoint (safetensors + transformers modeling code) on CPU torch, hook
every block, dump last-token hidden states to `.npz`, compare per-layer cos
against env-var engine dumps.  It located the divergence at layer 0
immediately after two sessions of engine-internal parity had said "everything
is fine".  The reference script is ~60 lines (`AutoModelForCausalLM` +
`register_forward_hook` + `np.savez`); a 26B-A4B MoE runs 5 CPU tokens in
minutes.  Read the actual `forward()` in site-packages before guessing about
scale factors, softcaps, or which norms have gains — it is the documentation
the export tool cannot falsify.

Pitfalls hit doing this:
- **Zero-copy device slices race the async kernels.** On a unified-memory APU
  a debug dump like `f32s(dev_buf, n)` (a host slice over device memory)
  reads whenever the queue drains, NOT when your code line executes.  Layer-0
  attention output dumped as exact zeros while the real kernel consumed the
  correct data — "the aux is zero, the stream is fine, the logits are fine"
  was three days of confusion traceable to one unsynchronised slice.  Every
  debug-dump site needs `hipDeviceSynchronize()` before it reads, and every
  debug-file write needs `rm -f` before the run (append-mode + reuse across
  runs produced 92-million-element dumps and prefill/decode rows compared
  against the wrong golden — both passes dump at t=1, 60 rows where 30 are
  meaningful).
- forward hooks can receive EMPTY positional tuples (callers pass everything
  as kwargs) — capture what you need from `out`, or reconstruct inputs with
  a manual micro-forward from safetensors.
- the default attention interface may be flash-attn, which returns
  `attn_weights=None`; pass `attn_implementation='eager'` when the weight
  tensor itself is the lie detector (t=1 with N>1 weights ⇒ cache
  contamination in the reference, not in the engine).
- ForConditionalGeneration may forward the text tower more than once per
  call, silently overwriting hook captures; run the forward twice and assert
  logit identity before trusting any golden vector.
- numpy has no bfloat16: read BF16 as uint16 and `<< 16` into float32.

## The convention-audit checklist (gemma4 session 3 climax)

When the reference implementation exists, do not port YOUR architecture
template and then hunt for the differences one dump at a time.  Sit down
with the modeling file and the checkpoint tensor index open side by side and
enumerate EVERY op class the reference forward performs, before writing or
accepting a single kernel.  For gemma4 the audit that should have happened on
day one found four convention violations in one sitting, all invisible to
kernel-vs-oracle parity:

1. **Learned scalars are not 1.0.** `layer_scalar` (GGUF
   `layer_output_scale`) is per-layer residual damping trained to 0.07-0.56.
   The engine "deferred" it into a running gamma product because RMSNorms are
   scale-invariant — but the residual stream is a MIXTURE: the coefficient
   for h_j inside layer L must be prod(s_k, k=j..L), while the deferral gave
   prod(s_k, k&lt;j).  Stream norms exploded ~1e3 vs the reference's ~1e2, and
   logits lost ~3 orders of magnitude.  Apply per-layer scalars directly (an
   aliased axpy is an in-place multiply); the deferral micro-optimization
   buys one kernel launch per layer and costs a session.
2. **Norm classes have per-site constructors.** `router.norm` is
   `RMSNorm(with_scale=False)` — weightless — while the adjacent
   `pre_feedforward_layernorm_2` sharing its input HAS a gain.  Feeding one
   normed tensor to both was wrong; the GGUF carries no tensor for the
   weightless one (see previous section).
3. **Hidden constants are temperature.** The router multiplies logits by
   `hidden^-0.5` BEFORE softmax.  Folded-away weights made routing ~53x too
   hot — top-8 renormalized weights collapsed onto one expert.  The
   per-element `router.scale` (mean 32!) folded fine and hid the missing
   global factor next door.
4. **Dual-branch FFNs need every norm in the combiner.** The block is
   dense-MLP and MoE in parallel with FOUR norms (post_ffw_1 on the dense
   leg, pre/post_ffw_2 on the routed leg, post_ffw on the sum).  The
   exporter preserved all seven per-layer norms; porting a laguna-shaped
   two-norm block would have silently dropped five.

After the fixes the t=1 logits went from max +0.005 to ±500 with the top-5
ids clustering inside the reference's neighborhood — the difference between
"a model" and "noise shaped like a model".

## Journal entries

### 2026-12-06 (night, latest) — gemma4: the hunt for the remaining sources; the engine quantises activations at *seven* sites and the probe touched two — the fix is a seven-lane knob, not a two-lane one

- **The inventory** (read off `engine.rs`, every `self.quantize(...)` site,
  each feeding a `project(...)` → `tk_mmvq`/`tk_prefill_mmq` lane, so all
  seven are live, not dead code):
  1. attention QKV input — `rms_norm(attn_norm)` → q8_1 → `attn_q`/`attn_k`/`attn_v` (line ~842)
  2. O-projection input — attention output → q8_1 → `attn_output` (~987)
  3. shared dense FFN gate/up input — `rms_norm(ffn_norm)` → q8_1 → `sh_gate`/`sh_up` (~1113)
  4. shared dense FFN down input — silu-mul intermediate → q8_1 → `sh_down` (~1124)
  5. routed expert gate_up input (~1232) — *the probe covered this*
  6. routed expert down input (~1279) — *the probe covered this*
  7. LM-head input — final row → `output_norm` → q8_1 → tied `token_embd` (~777)
- **The probe covered 2 of 7.**  The five it missed (1–4, 7) are the *broad*
  surface: the dense FFN and attention run on **every** token at **every**
  layer (the routed experts are sparse — top-8 of 128), so their per-block
  quant error compounds through the residual stream across all layers for
  every token.  That is exactly the signature the adjudication left open —
  expert-only flips 5/22 argmaxes and stays positive on the collapse rows,
  while the engine flips 17/22 and crashes those rows to *negative* cosine.
  Broad compounding, not the sparse expert path, is the missing mass.
- **The router is NOT a source**: it runs the FP32 matvec family (`tk_mmvq`
  has no F32 path), exact given the same hidden state — so routing flips are
  downstream of the hidden-state error, not an independent arithmetic term.
  (Confirmed in both the engine comment and the HF `Gemma4TextRouter`, whose
  `proj` is an `nn.Linear` the engine does *not* quantise.)
- **Fix implication**: the bf16-activation MMvQ knob is a **seven-lane**
  change, not a two-lane one.  Landing it only on the expert lanes (sites
  5/6) would leave the broad per-layer lanes (1–4) and the head (7) quantised
  — the adjudication says that is the minority of the salad.
- **The remaining-source test** (next): an all-sites oracle probe — the same
  q8_1 quantisation at all seven sites.  Seam: the moe.py `_batched_linear`/
  `_grouped_linear` patch already covers the expert lanes (5/6); the
  attention/dense/head lanes (1/2/3/4/7) are `nn.Linear` projections in
  `modeling_gemma4.py` (`Gemma4TextAttention.q/k/v/o_proj`,
  `Gemma4TextMLP.gate/up/down_proj`, tied head) — wrap those instances, and
  **exclude the router's `proj`** (the one `nn.Linear` the engine leaves
  exact).  If all-sites flips ~17/22 and drives the collapse rows negative
  like the engine, activation quantisation at the full site set is *the*
  mechanism and the seven-lane bf16 knob is the complete fix.
- **A second, weight-level candidate stays on the list**: the engine
  requantises the F16 embedding table to q8_0 at load (12-05 entry) while the
  oracle's embeddings are exact — a systematic per-token input difference the
  all-sites *activation* probe would not reproduce.  If all-sites comes back
  still-partial, the embedding lane is the next hunt.

### 2026-12-06 (night, late) — gemma4: expert-activation quantisation is *a* mechanism but not *the* mechanism; the oracle flips 5/22 argmaxes where the engine flips 17/22

- **The probe**: single-variable oracle run — the clean bf16 oracle
  (exact weights, exact activations) plus engine-style q8_1 activation
  quantisation injected at exactly the engine's two expert quant points
  (`gate_up` input; silu-mul intermediate → `down` input), via a
  monkey-patch on the transformers moe integration's `_batched_linear` /
  `_grouped_linear` — the module-global seam both expert-dispatch paths
  share (verified the patch propagates into `grouped_mm`'s globals, and
  that the module is real, not a lazy proxy).  A smoke-forward seam
  counter guards the false-clean: 60 seam calls on the smoke forward,
  120 total across the run — quantisation demonstrably touched every
  expert layer.  Allpos logits dumped (`hf_q81acts_f32.f32`,
  22 × 262144, f32), gate passed at 61.5 GiB, MemAvailable held ~60 GiB
  throughout (mmap weights: the load barely moved memory).
- **The signature is specific, not noise**: on the clean rows
  cos(q81, base) stays ≈0.999 — quantisation is inert there; on the
  engine's collapse rows (11, 13, 14 — where cos(engine, base) goes to
  −0.27 / −0.26 / −0.67) q81 drops to 0.81 / 0.65 / 0.89 and flips
  argmax on 11 and 13 — row 13 flips `' The' → '\n'`, exactly the token
  the engine collapses to.  4 of its 5 argmax flips coincide with the
  engine's.  Activation quantisation lands *specifically* on the rows
  the engine breaks.
- **But it is partial**: the engine flips argmax on **17/22** positions
  (q81: 5/22), and its collapse rows crash to *negative* cosine while
  q81 stays positive throughout.  Expert-MMvQ activation quantisation
  alone does not reproduce the full salad.
- **Verdict**: activation quantisation is a real, specific mechanism on
  the causal path — the bf16-activation MMvQ fix direction is validated
  — but the engine carries arithmetic error beyond expert-MMvQ
  activation quantisation.  Next: implement the knob, measure the
  residual, and hunt the remaining sources in parallel (the engine's
  quant-site inventory may simply be wider than the two expert points —
  attention/LM-head MMvQ lanes, the load-time embedding q8_0
  requantize, the router).
- **Method notes that paid**: (a) right-size memory gates by measuring,
  not by the old worst case — the oracle is memory-light (22-token
  prompt + mmap weights), so the gate went 56 → 30 GiB, ~3× clear of the
  qwen4 floor and below the observed MemAvailable dip low; the old gate
  would have blocked on dip volatility alone.  (b) MemAvailable swings
  (40.6 → 60.4 GiB between consecutive reads) are reclaimable page-cache
  volatility, not allocations — sample ×5 over 10 s before sizing a gate.
  (c) The seam counter is the false-clean guard: a quant-probe that
  silently runs on a path never touching the patched globals reports
  "mechanism exonerated" from zero coverage.

### 2026-12-06 (night) — gemma4: the Q8_K_XL file is no cure; "Q8_K_XL" is BF16; and three instruments were caught lying

- **The acceptance A/B landed flat**: serving the "Q8_K_XL" companion file
  through the engine reproduces the salad (`The difference between the
  systemd-tims-!{}}`) where the HF q4-patch oracle generates verbatim
  clean.  Raising checkpoint precision buys nothing until the engine's
  own arithmetic closes its gap — the phase-1 blocker is confirmed to
  be activation-precision in the MMvQ projections, exactly as the
  host-attn parity sweep (bit-exact after pitfall 16's sync brackets,
  attribution deltas within ±0.01 on every row) had exonerated
  attention.
- **The "Q8_K_XL" file carries block 29 as BF16**, not Q8_K: all eight
  type-tagged tensors are exactly 2 B/elem, statistically clean under
  BF16 read-out (std ≈ 0.03).  GGML wire 30 is *contested* between
  BF16 (classical) and Q8_K (llama.cpp-current); a file-level "resolve
  by geometry" retag mis-fires on such mixed exports (a genuine
  Q8_K-shaped carrier flipped the whole file's honest BF16s), so the
  resolution went per-tensor into the gemma4 loader instead: BF16 rows
  requantize host-side to Q8_0 — the format every MMvQ lane already
  runs and the file's own projections ride in.
- **Pitfall 17 — build.sh hides ninja failures behind exit 0**: two
  "successful" rebuilds of `libtalus_kernels.so` carried a dead
  subcommand and relinked stale objects; the tell was a
  `strings libtalus_kernels.so | grep -c <new-literal>` of zero.
  Grep the log for `error:` (English locale), never trust the tail.
- **Pitfall 18 — cargo can report `Finished` while skipping your
  crate**; the counter-test is `Compiling` line counts after an
  explicit `touch`.  The stale-binary demon has now claimed a full
  evening three separate times (pitfall 4's progeny).
- **Pitfall 19 — zero-copy upload is a *pointer***: on the unified
  APU the registered mapping makes file bytes device-readable at their
  host virtual address, so any host-side *conversion* at the upload
  boundary that leaves a heap cow in the slice gets its cow pointer
  handed to the kernels as device memory — an "illegal memory access"
  whose faulting VA decodes to your own allocation.  Converted tensors
  must force the copy arm.
- Kernel-side for the eventual real Q8_K file: `tk_ggml_type()` now
  translates TK-enum→GGML at every strata::kernels boundary (they
  diverge from 10 up — TK's Q8_K/Q2_K share 10/15 the other way), and
  the ids-lane gate admits Q8_K onto the `IqTraits<10>` arm.  Untested
  in anger: no actual Q8_K-coded checkpoint exists on this box yet.

### 2026-12-05 (evening) — gemma4: the q4patch run killed production qwen4; quant-map audit says the residual is engine arithmetic, and the host-attn debug path is itself broken

- **The incident**: `/tmp/opencode/hf_q4patch.py` (49 GiB bf16 model +
  expert dequant transients) drove MemAvailable under the qwen4 server's
  ~8 GiB watchdog threshold at 12:10:25; production `_exit(3)`'d.  The
  discipline adopted in its place: every oracle-scale load is
  self-gating — the successor script sleeps until MemAvailable ≥ 66 GiB
  before allocating anything (codified in AGENTS.md).
- **Quant map of UD-Q4_K_XL** (metadata audit, 658 tensors): only the 60
  FFN expert tensors are quantized (types 7/12/13); attention, embeddings,
  and the output projection ride the file as F16/F32.  The engine
  re-quantizes the F16 embedding table to q8_0-prescaled on load, and
  feeds every MMvQ a q8_1-quantized activation vector (`Q81Block`,
  `native_quantize_q8_1_kernel`, amax/127 per block).
- **Therefore the residual gap is arithmetic, not weights.**  Against
  the q4-patched HF oracle the engine sits at logit cos 0.96–0.97 on all
  quiet chat-prompt rows (6–10, 16–18, 22) — while the patch's own
  deviation from bf16 there is only ~0.01.  Order-of-magnitude
  attribution: per-projection activation-quant noise sub-percent × ~240
  projections through a residual stream reproduces the observed
  several-percent logit shift; that is the salad's engine-side share,
  and its fix is a
  precision knob (bf16 activations into MMvQ), a bandwidth dial on the
  APU's hottest path.
- **The `TALUS_GEMMA4_HOST_ATTN` debug path was fiction — and repaired.**
  It diverged from its own GPU kernel on single-token prefills (cos
  0.12–0.61, every layer), where softmax over one key is the constant one
  and only operand selection could differ.  The indictment was not the
  oracle's arithmetic but xnack host reads: bracketing its pool reads and
  h2d publish with device syncs made GPU and oracle bit-exact (pitfall
  16).  Generalizes the session's lesson: a bring-up *parity* path is a
  second implementation and needs its own parity proof before it may
  serve as an instrument — and the instrument's numbers (this session's
  host-attn attribution table) inherit every invisible race.
- Acceptance enqueued (gated, unattended): q4-patched HF **greedy
  generation** on both served prompts — coherent q4 greedy ⇒ the salad
  is the engine's numerics to win; q4 greedy salad ⇒ the checkpoint
  owns it and the fix is a better file.  Q8_K_XL ladder held for the
  same memory window.

### 2026-12-05 — gemma4: the decode "drift" is prefill-phase; oracle self-noise floors settle chaos-vs-defect, and two token-class rows collapse outright

- Yesterday's two "serving follow-ups" both dissolved under retest on a
  correctly rebuilt `talus-server` (the **stale-binary trap struck a third
  time** — `cargo build --release -p talus-server` needs the release binary
  relinked, and every endpoint probe in the closing minutes of the MoE
  session ran a `talus-model` from before the expert-id fix.  Fresh
  binary: the served prompt is **bit-identical to the HF template
  dialect** (`TALUS_DUMP_PROMPT=1` wire dump, zero positional diffs
  against the oracle's own 22-token render) and the greedy answer on the
  oracle prompt is a coherent `'The moon.'` — argmax-identical to HF for
  the first two steps, splitting from `' orbits'` at the oracle's own
  ~4-unit margin.
- The logit-scale scare was a **dump artifact**: `LOGITS_DUMP` writes
  before the `/EMBD_SCALE` undo loop, so dumps read by exactly
  `EMBD_SCALE` hotter than the sampler ever sees.  Dump-vs-dump
  comparisons must apply the inverse or the softcap-tie theory conjures
  itself a defect.
- **The oracle's submodule hooks lie** (new pitfall): gemma4's HF graph
  does not add `post_attention_layernorm`/`post_feedforward_layernorm_*`
  outputs to the residual — the block closure `F_L − F_{L−1} − A − H1 − H2`
  fails at every layer, so every H1/H2-based "collapse" in the decode
  ladders was comparing engine contributions to off-path tensors.  The
  trustworthy instruments are block-output ladders (`stream post-L` vs
  `F_L`) and logits, not submodule names.
- **Oracle self-noise floor measured**: the same bf16 oracle recomputed
  at 27 vs 41-token padding width agrees at cos 0.987–0.9999 on every
  sys-prompt row (argmax flips only at p₁≈0.24/0.77 rows).  This is the
  instrument that kills "quant chaos" hand-waving: the engine's
  pure-PREFILL logit cos against the oracle sits at 0.91–0.97 across
  sys-prompt rows 18–27 — decades past the oracle's own noise — so the
  long-prompt salad is a **prefill-phase numerics gap**, not decode-path
  drift, and not chaos.  (The 18-token wire prompt's 0.978 was the first
  data point of the curve, not a clean baseline.)
- Two sys-prompt rows (positions 22–23, the `107`/`100` turn-marker
  class) collapse to cos 0.63/0.69 where the oracle is razor-sharp
  (p₁=1.0, margins 17.9): the engine ranks the oracle's winner at 806th.
  `TALUS_GEMMA4_HOST_ATTN=1` restores the oracle's argmax at row 23 but
  only lifts cos 0.69→0.70 — the GPU attention contributes the argmax
  flip; the residual ~0.3 distributional gap lives elsewhere.  Chat-
  prompt scans at the same token class are in flight to separate token
  identity from absolute position.
- Embedding table re-verified innocent (cos 0.9999 for the marker
  tokens); note the GGUF reader trap: `token_embd.weight`'s *meta* shape
  is (dim, vocab) but `dequantize` output is already (vocab, dim) —
  transposing "by the meta shape" silently fabricates an embedding
  collapse (cos≈0.02 on every token).
- **The discriminator ran** (2026-12-05): the HF bf16 model with every MoE
  expert projection replaced by its GGUF Q4 dequant (60/60 tensors patched,
  `hf_q4patch.py`) is *dramatically* closer to the bf16 oracle (cos ≥0.99 on
  most rows) yet its row-wise argmax flips to **the engine's** answer on
  exactly the collapsed rows (13/14) and agrees with the engine's shape
  there (cos 0.76/0.62 where the bf16 oracle reads −0.26/−0.67).  The MoE
  quantisation alone reproduces the collapse — the salad is substantially
  *the checkpoint's own* q4 behaviour, not engine arithmetic; the engine's
  residual gap to the q4-patched oracle (0.47–0.97 vs 0.99) is the genuine
  engine-side remainder, concentrated on the `107`/`100` marker class where
  even the q4-patched oracle diverges from itself — pointing at the
  entangled/embedding-vision pathway the patch did not cover.
- Tooling now canonical: `orc_width.py` (oracle row sharpness p₁),
  oracle self-noise probe (run same ids at two pad widths),
  `hf_greedy_sys.py` (oracle's own greedy tail on served prompts — the
  served systemd prompt's oracle continuation is a perfectly coherent
  `'While cron is a simple, widely-used tool…'`, so the checkpoint is
  not self-degenerating and the engine's `-`/`{`/`}}` tail is its own).

### 2026-12-05 (earlier, superseded by the entry above) — gemma4: the endpoint salad was a stale binary; the "DECODE-phase drift" this entry suspected turned out to be prefill-phase

- Yesterday's two "serving follow-ups" both dissolved under retest on a
  correctly rebuilt `talus-server`: (the **stale-binary trap struck a third
  time** — `cargo build --release -p talus-cli` does NOT relink
  `talus-server`, so every endpoint probe in the closing minutes of the
  MoE session ran a `talus-model` from before the expert-id fix.  Fresh
  binary: the served prompt is **bit-identical to the HF template
  dialect** (`TALUS_DUMP_PROMPT=1` wire dump, zero positional diffs
  against the oracle's own 22-token render) and the greedy answer on the
  oracle prompt is a coherent `'The moon.'` — argmax-identical to HF for
  the first two steps, splitting from `' orbits'` at the oracle's own
  ~4-unit margin.
- The logit-scale scare was a **dump artifact**: `LOGITS_DUMP` writes
  before the `/EMBD_SCALE` undo loop, so dumps read by exactly
  `EMBD_SCALE` hotter than the sampler ever sees.  Dump-vs-dump
  comparisons must apply the inverse or the softcap-tie theory conjures
  itself a defect.
- What IS real: teacher-forced per-step comparison on the served systemd
  prompt (oracle capture `hf_layers39.py`, engine stage dumps,
  decode forwards drift **immediately** — the post-layer-0 stream at the
  second decode step is at cos 0.80 vs the oracle and never recovers above ~0.95;
  attention contributions at L3 run visibly under-magnitude from step 1
  (104.7 against 107.4).  Prefill is 0.999-clean at every stage; the DECODE
  path (KV-append into window rings, position handling, or the t==1
  attention kernel) carries the salad's remaining body.  The decode
  three-stage ladder, the contribution-vs-F-diff comparison, and the
  per-position oracle npz all exist and run in seconds — the bisection is
  pre-built, only its verdict is missing.
- Tooling pitfall logged below: the STREAM dump rows are **post-layer**,
  not block_in (the prefill-era tables silently offset by L−1) — reading
  row 0 of a decode forward as block_in produces confident nonsense.

### 2026-12-04 — gemma4: the Q5_1 nibble plane and a byte-arithmetic pointer cure the MoE path; the engine now picks the oracle's own next token

- The expert-FFN hunt closed with TWO root causes, both now fixed, and a
  third "defect" that turned out to be physics:
  (a) **attention alias (D1)** — decode's null-`v_pool` sentinel doubled as
      the prefill "share K" signal; prefill gained an explicit `pool_rows`
      argument through the whole ABI (`.cu`/`.cpp`/`.h`/`lib.rs`/call-site)
      and attn_exit row 0 went from cos −0.158 to 1.0000.
  (b) **Q5_1 nibble plane (D3)** — `SmallTraits<Q51Block, 4>::load` decoded
      the 16-byte code array as consecutive pairs (the Q4-family template);
      the file stores a *plane* (byte `j` = element `j` low nibble | element
      `j+16` high nibble, pip-`gguf`-verified).  Down-experts moved from
      0.69-0.80 to 0.9999 against fp32-weight reconstruction.
  (c) **`DevBuf.dev.add()` byte arithmetic** — `*mut c_void::add` is byte
      arithmetic, so the per-token expert-id slice `ids.dev.add(tt * K)`
      shifted six bytes per token: token 0 perfect, tokens 1+ read *other
      experts' activations*.  Fixed to `cast::<i32>().add()`.  The tell
      should have been immediate: a numerics pass where ONLY tt=0 matches
      is an offset bug, never precision (pitfall 11).
- After all three: the MoE stage is **0.9999-faithful to its own inputs at
  every layer** (`h2_verdict.py`: recon from engine logits + fp32 expert
  weights), the router remains bit-exact, and residual per-layer h2 decay
  vs the HF oracle is top-8 routing reshuffle under quantized-stream drift
  — the quant model's own chaos, mirrored one-for-one when HF's fp32 oracle
  weights are driven through the *engine's* chosen experts (pitfall 12).
- The acceptance instrument that matters: **end-to-end final-logit argmax
  vs oracle, per decode step**.  Prefill on the 18-token wire prompt lands
  the oracle's argmax exactly, and teacher-forced decode tracks it: four of
  six steps argmax-identical, logit cos 0.91-0.99 throughout, and the two
  divergences sit *inside* the bf16 oracle's own top-2 margin (1.5 and 11
  raw units — oracle-precision near-ties, not context corruption; the
  oracle re-matches at the next step on the engine's own continuation).
  The decode path is exonerated of context-feeding defects.
- Instrument inventory now canonical (all env-gated, zero-cost off):
  `TALUS_GEMMA4_{STREAM,ATTN_EXIT,H1,H2,ROUTE,EIN,ACT,EO,GUQ,EMBD,LOGITS}_DUMP`
  plus `..._HOST_ATTN` — the whole three-stage MoE bisection table
  (`/tmp/opencode/cmp_stages.py`) reruns from these dumps in seconds.
- Serving-side state at commit time: standalone chat on the oracle's own
  template prompt generates `'The moon.'` — steps 1-2 argmax-identical to
  the HF oracle (cos 0.95+), step 3 splits between `'.'` and `' orbits'`
  *inside* the oracle's own 3.8-unit margin: a legitimate short-answer
  branch, not salad.  Two endpoint-only follow-ups are logged, neither
  numerics-of-the-forward-pass: (a) the served prompt bytes differ from the
  HF template dialect (same request opens `<div_`), and (b) the engine's
  raw logits run far above the oracle's scale (1274 against 23.8 at the
  argmax) which, given the
  softcap-tie pitfall above, is the prime suspect for the sampler-side
  confetti; the thinking channel additionally confettis and belongs to the
  same thought-budget-dialect round.
- Gate: `./rust/ci.sh` green except the two standing talus-hip device
  tests; `check_claims` back at the 700-claim baseline; fmt clean.

### 2026-12-04 — gemma4: the sentencepiece byte table cures the prompt salad; HF speaks cleanly on our wire while the engine still does not — and the box cannot host torch next to qwen4

- **The byte table was the whole prompt story (headline).** After the
  special-token fix the wire still carried lone `Ġ` (245237) space pieces and
  split `system`+`d`: the HF `tokenizers` oracle encodes
  `Explain systemd timers briefly.` as six pieces
  (`Explain`, ` system`, `d`, ` timers`, ` briefly`, `.`) where talus emitted
  ten. Gemma-4's BPE world is *not* GPT-2 byte-mapped: its merges and vocab
  pieces are sentencepiece-style — the space is `▁` (U+2581), newlines are raw
  `\n` (id 107) — while GPT-2-shaped byte pieces also exist in the vocabulary
  as byte-fallback decoys. A wrong byte table therefore does not error; it
  re-segments the entire prompt one distribution off training, and the decoy
  band (ids 236746+) is exactly the salad the model then generates from.
  talus-text now (a) recognizes `pre_tokenizer: Split(" ")` with
  `MergedWithPrevious` as the `gemma` dialect, (b) selects
  `bytes_to_unicode_sentencepiece()` — identity byte map except 32→U+2581 —
  for any `pre` starting with `gemma`, and (c) reads BPE merge ranks straight
  from `tokenizer.json`'s `[first, second]` pair array: gemma-4's very first
  merges stitch whitespace runs (`(\n×30, \n)` and kin), whose embedded
  newlines shred across lines of a `merges.txt` sidecar and skew every rank
  after. The live tokenizer directory now encodes to oracle ids exactly, and
  the wire prompt for the systemd probe collapsed 22→18 ids.
- **Fork proven: engine ≠ weights.** With the corrected 18-id prompt, the HF
  bf16 oracle (`gemma4_greedy.py`, per-step top-5) writes textbook prose —
  `**Systemd timers** are a modern alternative to traditional **cron jobs**.
  They are used to schedule tasks (usually by triggering a specific
  \`.service\` file) at specific times or intervals.` — while the engine emits
  `ing than-to-to-to…` (a `-to` byte loop). Engine step-0 argmax is 522 `ing`
  against HF's 1018 `**` with a 6.5-nat gap: not numeric drift, a wrong
  distribution. Every earlier "greedy-salad is the checkpoint's property"
  verdict was taken on confetti prompts where *both* engines ate identically —
  that parity proved nothing. Next phase: numerics bisection against the
  captured oracle trace, one layer at a time (`TALUS_GEMMA4_*_DUMP` hooks).
- **Co-residency postmortem (cost: this very session).** The 125 GiB box
  carries qwen4 production (:8081, ~58–63 GiB resident) as a permanent
  co-tenant; a gemma4 instance adds ~17.8 GiB unreclaimable pins; the bf16
  HF oracle needs ~52 GiB. Running torch while the gemma4 server was up drove
  MemAvailable under qwen4's `talus-mem` pressure `hard_exit` floor (~8 GiB),
  and the guard `_exit(3)`'d the production engine — the engine *hosting this
  agent session*, whose supervisor tried three restarts in ten minutes and
  went on strike. Recovery is `POST /load` to the :8081 talus-server, which
  survives its engine (verified by inference probe, not just `/health`).
  Rules: torch oracle runs happen with the gemma4 server down; never all
  three at once; the resuscitated production answers `content: null` with the
  reply in `reasoning_content` — that is the new production binary's own
  thinking-default, not this branch.
- **Cargo no-op trap.** Two consecutive `cargo build --release` runs finished
  in ~16 s with zero `Compiling` lines after edits, and both server restarts
  served byte-identical wires — the fix had never shipped. A `touch` of the
  edited source produced the five expected `Compiling` lines and the wire
  changed. `nm`-symbol checks on release binaries mislead (a small `pub fn`
  cold-branch is inlined out of the final link; check the `.rlib` under
  `target/release/deps` instead). Gate: after touching a dependency's source,
  verify `Compiling` lines or `touch` before believing a behavior test.


### 2026-12-03 — gemma4: thinking plumbing end-to-end, the confetti-prompt root cause, and the day the oracle confessed to salad too

- **The confetti root cause (headline).** Since bring-up the server encoded
  chat-template output with *no special-token knowledge at all*: talus-text's
  `Tokenizer::from_dir` learns specials from the extracted-sidecar formats
  (`token_type.json`, `added_tokens_decoder`), while a stock HF drop carries
  its control tokens in `tokenizer.json`'s `added_tokens` array — a file the
  loader opened, parsed, and never consulted for that key. Every request
  therefore shipped the template's `<|turn>`/`<turn|>` markers to the engine
  as character confetti (`236820 '<'` plus fragments), and every reply was
  salad the golden sessions had excused as "argmax near-misses". Fixed by
  mapping `added_tokens` entries flagged `special` to USER_DEFINED (type 4:
  matched under both encode modes, kept by decode — the same treatment the
  GGUF path gives Qwen's `think` family). The wire prompt tail now reads
  `[100, 45518, 247723, 101]` — the literal `<|channel>thought\n<channel|>`
  ghost pre-fill arriving as single ids as the checkpoint intends. Folding
  alone trimmed ~12 tokens per prompt.
- **The oracle confesses.** With a correctly-rendered prompt the open
  question was engine-versus-weights for the numeric-garbage replies. HF
  bf16 greedy (`/tmp/opencode/gemma4_greedy.py`; 51.6 GiB of genuine bf16
  confirmed against the shard index) streams the *same* garbage band
  (`-of-to1-…`) on the same fixed prompt. The old "HF-degenerate-class
  parity" verdict thus retroactively explains itself: the checkpoint is a
  greedy-salad kind under this template, and the engine was never the defect.
  Do not chase salad in this tree; chase divergence only.
- **Thinking non-compliance is the checkpoint's, and it is symmetric.** The
  `98` toggle (`<|think|>` in the system turn) is confirmed wire-visible when
  `chat_template_kwargs.enable_thinking` rides the request — the render path
  was fine all along. Yet neither talus nor HF opens a thought channel within
  64 greedy tokens, not even with "careful reasoner" system conditioning. The
  plumbing below is done and tested; thinking *quality* waits on a better
  checkpoint or quant.
- **The plumbing, in shipping order.** Run-config keys `think_open`,
  `think_close`, `thinking_tagged` (defaults preserve Qwen's `<think>`
  behaviour byte-for-byte, so production is untouched);
  `OutputParser::with_think_dialect`, where a tagged armed stream emits as
  content and arms reasoning only on *encountering* the open marker — so a
  thinking-off generation is clean `content` without the client-side
  `enable_thinking:false` workaround MODELS.md used to prescribe. Client
  fields `reasoning_budget_tokens` (alias `max_thinking_tokens`) populate
  `SamplingParams` and travel as the GEN key `max_thinking_tokens=`; the
  server's once-per-run "this server does not implement it" warning retired
  with them. Engine side, `ThinkTracker` watches the *output* id stream and,
  once `budget` body tokens are spent inside `<|channel>thought`, forces
  `<channel|>` (id 101) in place of the next sample: the `thought` label
  token is free, `N=0` reproduces the off-state pre-closed channel, a natural
  close wins first, a reopen re-arms, `-1` never fires. Six unit tests for
  the tracker, four for the splitter dialect (including markers split across
  feed boundaries).
- Budget enforcement lives engine-side because the server's stop matching is
  text-side and never sees a token — remember this when the next protocol
  feature wants token-level semantics.
- **Memory discipline, learned via OOM.** The dbg wire-tap instance pins
  15.8 GiB of zero-copy weights — unreclaimable by design — while production
  qwen4's own host-streamed pins leave the 125 GiB box with roughly 35 GiB of
  headroom. My restart dance leaked instances: a `setsid`-detached server
  survived pkills aimed at the relay pattern, pins stacked, and the kernel
  chose victims — among them the tmux session hosting this agent. The dbg
  restart recipe is now: kill by pidfile, pkilled relay second, then *verify*
  the port stopped listening before starting the next instance; one instance
  at a time, kill it when done. (The "phantom deaths" seen at checkpoints
  earlier this session were the same killer collecting the leftovers.)
- Gates: ci.sh red only on the two known talus-hip device-memory tests;
  claims at 700; fmt clean.

### 2026-12-02 — gemma4: APU weight residency, the two-GiB server

- Platform facts, measured (probe at `/tmp/opencode/mmap_read.cu`, built
  `hipcc -x hip --offload-arch=gfx1151`): on this Strix, "device memory" is
  GTT-mapped system RAM — `mem_info_vram_total` is a 0.5 GiB BAR while
  `mem_info_gtt_total` tracks box RAM, and the sysfs nodes report *bytes*,
  not KiB; the APU is `card1`. A plain `mmap` pointer **faults** inside a
  kernel (`HSA_STATUS_ERROR_MEMORY_FAULT`), but the same pointer after
  `hipHostRegister(MAPPED | PORTABLE)` reads fine, and registering sixteen
  GiB of file-backed pages charged the driver's GTT counter by ~1.5 GiB.
  Pinned pages are not charged pages: the file's pages *become* the device's.
- The classic load path therefore double-charges: 1013 per-tensor
  `hipMalloc` + copy bills GTT pages for the copy *and* leaves the file's
  pages behind in the page cache. That arithmetic (~thirty GiB per engine,
  not fifteen) plus a long-running co-tenant is what OOM-killed production;
  the engine never *used* sixty-seven GiB, it *charged* it.
- Fix: `Gemma4Model::load` registers the GGUF mapping once and
  `upload_tensor` hands back the file-slice pointer instead of a copy
  (`TALUS_GEMMA4_COPY_WEIGHTS=1` restores the copy path for A/B). Weight
  footprint drops from ~thirty GiB to ~eighteen; the serving process shows
  0.24 GiB RSS because the weights are no longer *in* it. `Drop`
  unregisters and prints the released GiB — which also makes the RAII
  lifetime field count as read.
- Rust edges hit: `*mut u8` does not coerce to `*mut c_void` at the FFI
  boundary (cast at the call, the `as` form is house idiom); moving a
  RAII-lifetime field out of a struct literal *before* a later field's
  borrow of it is E0505 — declare such fields last, which also gets drop
  order right (munmap after the fields aliasing it); a held-only-for-
  lifetime field trips `dead_code` unless something reads it.
- Live, orthogonal: the server's thinking splitter is still Qwen's
  `<think>` dialect and eats gemma4 answers into `reasoning_content`.
  Memory work unblocked the engine; nothing renders clean until the
  splitter learns the `<|channel>thought`…`<channel|>` dialect.

### 2026-12-02 — gemma4: talus-server smoke, the stdio wire tap

- `talus-server` integration needs no engine allow-list: the server
  spawns `--serve` as a stdio subprocess from `exe`+`args` in the run
  config and the CLI self-detects the arch from the GGUF. Three real
  integration bugs surfaced in the first end-to-end curl, none visible
  in engine-level tests:
  1. `tk_prefill_mmq` refuses row counts off its 256-row panel grid;
     chat prompts are never 256-multiples, so *every* server prefill
     died with `invalid dimensions` while the CLI probe (n ≤ 8, matvec
     path) was clean. Ragged counts now route to the exact matvec.
  2. The server's tokenizer loader is SentencePiece-style: it demands
     `vocab.json`+`merges.txt`, which fast-tokenizer repos don't ship.
     Synthesize both from `tokenizer.json` next to the checkpoint.
  3. The server's thinking splitter is armed by default and parks
     marker-less answers in `reasoning_content`; non-thinking models
     need `enable_thinking: false` per request (client-side; config
     docs updated).
- When a stdio engine "returns nothing" through the server but is
  healthy standalone, wire-tap the pipe: a 25-line python relay as
  `exe` logs both directions with timestamps (`/tmp/opencode/serve_
  relay.py`). The engine↔server conversation is the ground truth; the
  server log and the response envelope both lied about where the
  failure was. Don't hand-build relay tooling twice, though: the
  `pkill -f <pattern>` used to clean the relay killed its own wrapper
  shell twice because the pattern text was in that shell's argv —
  bracket the last character (`serve_rela[y]`).

### 2026-12-02 — gemma4: golden parity, the dump-race, and the text-quality verdict

- The HF golden reference at t=1 (§ The golden-reference pattern) plus the
  convention audit (§ checklist) closed the four real bugs: deferred-γ
  residual mixture (must apply `layer_scalar` per layer, directly), two
  weightless norms missing (v_norm on value rows — global layers now carry
  a real V pool; router input norm separate from the gained FFN-2 norm),
  and the router `scalar_root_size` fold (it is a softmax temperature:
  1/√2816, fold with `scale` column-wise at load).
- The single worst forensics tax of the whole bring-up: `f32s()` debug
  dumps are zero-copy host slices over APU unified device memory. Every
  dump taken without a preceding `hipDeviceSynchronize()` races the async
  kernels and manufactures phantom bugs — a layer-0 aux "cos 0.24" that
  was pure race, and a real-seeming 0.2% logits delta that hid the actual
  ranking picture. Post-sync truth at t=1: stream cos 0.97→0.91→…→0.95,
  logits cos 0.962. A parity harness that dumps device memory must sync
  first; treat unsynchronized dumps as evidence of nothing.
- Q8_0 `tk_mmvq` was exonerated by a ctypes unit harness against the
  kernel's own bit-layout (`/tmp/opencode/mmvq_q8_probe3.py`, all widths
  1024–8192 OK) after a week of suspicion; the "wrong" o-proj numbers were
  the racing dumps. The probe is the reusable pattern for settling kernel
  vs. caller disputes without a Rust rebuild per hypothesis.
- Text-quality adjudication: **accept v1**. HF bf16 greedy from the same
  prompts is itself degenerate without a chat template (`hi` loops
  2202-forever at a 1.4-raw-logit margin; the France prompt self-rolls
  into ```/"I'm sorry" loops). With measured logits RMS-noise ~2.4 raw
  (cos 0.962 × RMS 12.4), argmax parity is only adjudicable at margins
  ≳5; both systems sit inside the same knife-edge distribution and share
  attractor families (`is`, `a`, digits, punctuation). Token-by-token
  divergence between a bf16 and a Q4 run is not a bug report here.
  If quality ever needs a stronger oracle, verify per-step top-5
  *containment* against HF step logs — containment survives noise where
  argmax does not.
- All `TALUS_GEMMA4_*` scaffolding stripped except the three canonical
  oracle dump hooks (`..._STREAM_DUMP`/`_LOGITS_DUMP`/`_AUX_DUMP`) and
  `..._HOST_ATTN`; stripped binary re-generates bit-identical output.

### 2026-12-01 — gemma4 bring-up, through "first finite logits"

- The arc above IS the path taken; it took ~3 sessions of a person-hour-plus
  each, mostly in the forensics patterns section.
- Q4_K gate-up experts + Q5_1 down experts *mixed per projection* is a real
  thing this checkpoint does — the ids path needed Q5_1 support end-to-end
  (`tk_qtype_block_size`, `tk_is_supported_ids_qtype`, dispatch, CMakeLists)
  in ONE build: a kernel shipped without its C-ABI whitelist fails with a
  cryptic `unsupported qtype` at first forward, hours after the relevant edit.
- The serve-protocol fork is nearly free: gemma4/serve.rs is laguna's with
  geometry renamed. The CLI `--tokens` probe loop must NOT inherit
  `laguna::DEFAULT_EOS_IDS` blindly — token 1 is EOS in laguna and an
  ordinary (and popular, see softcap ties above) vocabulary entry here.
- Standing TODOs live in the engine crate's module docs; the bring-up's own
  bookkeeping lives in `/tmp/opencode/gemma4-park-notes.md` (ephemeral) — this
  file is the part worth keeping.
### 2026-12-06 — gemma4 salad hunt: all-sites activation probe is STILL partial; the weight axis is the open candidate

- **All-sites activation adjudication (ran, decisive):** probe patched the moe expert seam
  (`_batched_linear`) AND every `nn.Linear` projection (router excluded by 128-dim shape —
  30/30 skips confirmed) with engine-style q8_1 activation quant; smoke showed all three
  seams live (moe 60 | lin 206 | rskip 30), dump `hf_q81allsites_f32.f32` 22×262144, memory
  held ~60 GiB. Comparator `cmp_q81allsites.py`:
  - expert-only (earlier): 5/22 flips, mean cos 0.9561
  - **all-sites: 6/22 flips, mean cos 0.9659** — adding attention + dense-FFN act quant
    bought ~nothing over expert-only.
  - engine: 17/22 flips, collapse rows 11/13/14 at cos -0.27/-0.26/-0.67 vs base; under
    all-sites those same rows sit at +0.88/+0.93/+0.92.
  - Verdict: activation quantisation — even at the full live site set — does NOT reproduce
    the engine collapse. The 7-site bf16 knob is therefore NOT the complete fix; the mass
    lives elsewhere.
- **The weight axis (NEW, untested by any oracle probe):** the engine's export
  `gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf` (658 tensors) quantises EVERY weight matrix:
  - Q8_0: `attn_q/k/v/o.weight` (×30/30/25/30), `ffn_gate/up/down.weight` (×30 each — the
    shared dense FFN), `token_embd.weight` (×1, deltas pre-scaled by sqrt(2816) at load via
    `upload_prescaled_q8`).
  - Q4_K `ffn_gate_up_exps.weight` ×29 + Q5_K ×1; Q5_1 `ffn_down_exps.weight` ×29 + Q8_0 ×1
    (the mixed-per-projection expert thing from the 12-01 entry, now with its full counts).
  - F32-exact: all norms/scales, `ffn_gate_inp.weight` (router input — consistent with the
    router-not-a-source finding), rope_freqs, output_norm.
  - Every oracle probe to date ran CLEAN weights; this axis was never adjudicated. Q8_0 on
    every matrix compounds across every token at every layer — the same broad-surface shape
    the activation hunt was missing. `gguf.quants._type_traits` already implements
    Q8_0/Q4_K/Q5_1/Q5_K dequant, so a full-weight injection probe is buildable without new
    kernel code.
- **Next move:** weight-quant injection probe — dequantise the engine's file weights
  (all 658, per-type), inject into the oracle forward in place of the exact weights
  (activations exact), compare vs `hf_allpos.f32` + `cc_*.f32`. If ~17/22 flips + negative
  collapse rows ⇒ the weight axis is THE mechanism (and the fix is weight-format-level, not
  the 7-site activation knob). If partial ⇒ add the 7-site act quant on top (full engine
  simulation) and re-adjudicate the split.### 2026-12-06 — gemma4 salad hunt: weight-axis probe stage 1 (Q8_0 matrices) is ALSO partial; experts (the 4–5-bit bulk) gated on memory

- **Weight-quant injection probe (`hf_wquant.py`) — built and ran.** Dequantises the engine
  export's weights with `gguf.quants.dequantize` (Q8_0/Q4_K/Q5_1/Q5_K all implemented),
  injects them into the oracle forward in place of the exact weights (activations exact),
  with per-tensor cosine verification (worst 0.9999 — every mapping/orientation verified),
  norm-ratio logging (attn/ffn ≈1.0 → no hidden scale folding; embd ratio 1.0002 → the
  file's deltas are unscaled and the oracle table is unscaled too, so the renormalisation
  neutralises the sqrt(2816) load-time fold correctly), and family liveness guards.
- **Mapping ground truth (discovered via `hf_wdisc.py`, two failed launches first):** the
  oracle carries TWO model bodies — 27 small (1152-dim, vision-side) layers walk FIRST,
  then the 30 full text layers (2816 geometry, `experts`-bearing). The probe must filter
  the walk to `experts`-bearing layers; text-layer geometry matches the engine's export
  per-layer exactly, including the SWA doubling at layers 5/11/17/23/29 (q 8192, k 1024,
  no v_proj). Replaced: 115 attn + 90 ffn + 1 embd (115 = 120 − 5 SWA layers without v).
- **Stage `q8` verdict (Q8_0 matrices: attn qkv/o + dense FFN + embd, ~2.3B params):**
  **PARTIAL — 5/22 flips, mean cos 0.9555** (dump `hf_wquant_f32.f32`, comparator
  `cmp_wquant.py`). Row 13 degrades to +0.61 and flips, but the engine's collapse rows 11
  and 14 stay healthy (+0.87 / —) and non-negative. The Q8_0 weight matrices alone are
  NOT the mechanism either.
- **Running tally (each axis alone ≈ 5–6/22; engine 17/22 with negative collapses):**
  - expert-only act quant: 5/22, 0.9561
  - all-sites act quant: 6/22, 0.9659
  - Q8_0 weights: 5/22, 0.9555
  - K-quant experts (Q4_K/Q5_1, 22.8B params, 4–5-bit — the coarsest quantisation and
    90% of the model): **untested** — stage `full`.
- **Stage `full` is memory-gated, not forgotten:** it allocates ~50 GB (the experts'
  bf16 replacements) ≥ the 40 GiB threshold ⇒ must wait-gate on MemAvailable ≥ 66 GiB.
  MemAvailable is steady ~57.6–59.6 GiB; the sleeper (`hf_wquant.py full`, pid in
  `hf_wquant.pid`) sleeps 60s-looping until the gate passes, 6h deadline, exits clean
  before allocating otherwise. When it fires it produces the full-engine-simulation dump
  and the comparator run settles whether weight+act quantisation TOGETHER reproduce the
  engine (⇒ the fix is quantisation-format-level) or not (⇒ something outside
  quantisation remains).### 2026-12-06 — gemma4 salad hunt: FULL weight injection is ALSO partial; the 5 flips are a strict subset of the engine's 17; compound-quant hypothesis launched

- **Stage `full` ran** (memory window: MemAvailable cleared 66 GiB; the gated
  sleeper fired and completed): all 658 export tensors dequantised and
  injected — 115 attn + 90 ffn + **60 expts** + 1 embd, worst cosine 0.9975,
  norm ratios ≈1.0. Activations stayed exact.
- **Verdict: PARTIAL — 5/22 flips, mean cos 0.9510** (dump
  `hf_wquant_f32.f32` overwritten by this stage; comparator `cmp_wquant.py`).
  The engine's collapse rows stay healthy under it: row 11 +0.80, row 13
  +0.54, row 14 +0.91 (engine: −0.27 / −0.26 / −0.67).
- **The decisive pattern:** the 5 rows the full weight injection flips are a
  **STRICT SUBSET** of the engine's 17 flipped rows (both = 5/22 = all).
  Weight quantisation pushes the same direction as the engine, just weaker —
  it is a real contributor, not a wrong-direction artifact.
- **Updated tally (each axis alone ≈ 5–6/22; engine 17/22 with negative
  collapses):**
  - expert-only act quant: 5/22, 0.9561
  - all-sites act quant: 6/22, 0.9659
  - Q8_0 weights: 5/22, 0.9555
  - FULL weights (incl. K-quant experts): 5/22, 0.9510, flips ⊂ engine's
  - engine: 17/22, negative collapses
- **Compound-quant hypothesis (new leading candidate):** neither axis alone
  reproduces the collapse ⇒ the mechanism is likely COMPOUNDING error —
  weight quant perturbs the hidden states, then the 7-site act quant on the
  PERTURBED states diverges far more than on clean ones (the act-quant-only
  probe measured quantisation on clean states, which is the easy case).
- **`hf_wact.py` launched** (pid 2519580, gated at 66 GiB — passed at 68034
  MiB): full engine simulation = weight injection + q8_1 act seams (moe
  expert seams + every nn.Linear input except the FP32 router), smoke-forward
  seam liveness guard, family liveness + orientation guards. Dump
  `hf_wact_f32.f32`. Verdict logic: ~17/22 + negative collapses ⇒ compound
  quantisation is THE mechanism (fix is quantisation-format-level); still
  partial ⇒ something outside quantisation remains (kernel arithmetic,
  KV-cache, sampling).

### 2026-12-06 — gemma4 salad hunt: FULL engine-sim (weights + ALL act sites) is ALSO partial; compound-quant hypothesis FALSIFIED; pivot to engine-internal-state

- **`hf_wact.py` ran to completion** (memory window cleared; dump
  `hf_wact_f32.f32`, comparator `cmp_wact.py` re-run to confirm): clean weights
  dequantised + injected, then q8_1 act seams at ALL engine sites (attn qkv/o +
  dense ffn gate/up/down + moe experts; FP32 router excluded — the engine runs
  it exact). Worst per-tensor cosine 0.9975, norm ratios ≈1.0.
- **Verdict: PARTIAL — 5/22 flips, mean cos 0.9500** (expert-only was 5/22,
  0.9561). The engine's three negative-collapse rows stay HEALTHY under the
  full sim: row 11 +0.90, row 13 +0.68, row 14 +0.88 (engine: −0.27 / −0.26 /
  −0.67). The 5 rows the full sim flips are again a STRICT SUBSET of the
  engine's 17.
- **Compound-quant hypothesis FALSIFIED.** Weight quant + act quant TOGETHER
  push the same direction as the engine but far weaker, and never drive the
  collapse rows negative. Quantisation (any axis, any combination) is NOT the
  mechanism. Every quantisation probe to date sits at ≈5–6/22 while the engine
  is 17/22 with negative collapses — the gap is structural, not a
  quantisation-noise accumulation.
- **Running tally (final for this axis):**
  - expert-only act quant: 5/22, 0.9561
  - all-sites act quant (act only): 6/22, 0.9659
  - Q8_0 weights: 5/22, 0.9555
  - FULL weights (incl. K-quant experts): 5/22, 0.9510, flips ⊂ engine's 17
  - FULL weights + ALL act sites: 5/22, 0.9500, flips ⊂ engine's 17
  - engine: 17/22, negative collapses  ← the target
- **Strategy pivot:** further oracle-side simulation is exhausted — the oracle
  can't reproduce the engine because the defect is in the ENGINE's own
  kernel/pipeline, not in any numerics the oracle can imitate. Next: direct
  engine-vs-oracle INTERNAL-STATE comparison via the engine's built-in dump
  hooks (`TALUS_GEMMA4_DEBUG=1` + `STREAM_DUMP` / `ATTN_EXIT_DUMP` /
  `LOGITS_DUMP` / `ACT_DUMP` / `ROUTE_DUMP`), re-run on a COLLAPSING prefix
  (the 17/22 rows, not the mild 18-id prompt the stale `eng_stream.f32` came
  from). `cmp_layers.py` on the stale dump already shows the signature: layer
  0 clean (cos 0.997/0.9997), layer 1 FIRST break, divergence growing
  monotonically to layer 28 — a pool/store desync, not a per-layer arithmetic
  drift.
- **Prime suspects (engine.rs `attn_layer`, 823–1012):** global-layer V-staging
  where V = raw K output (weightless-normed raw-K-as-V every 6th layer); the
  prefill causal mask passed as `null_mut`; fused RoPE position handling. The
  layer-0-clean/layer-1-break shape points at the KV store/read path between
  layer 0 and layer 1.
- **Next move:** regenerate engine internal dumps on a collapsing prefix with
  the dump hooks on; layer-by-layer cos vs the oracle to find the first
  divergence; discriminate KV-store-vs-read. Verdict logic: ~17/22 flips +
  negative collapse rows reproduced in the internal-state diff ⇒ mechanism
  found.
