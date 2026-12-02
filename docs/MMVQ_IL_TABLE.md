# MMVQ interleaved rows tables

Fork F4's interleaved multi-column path (`native_mmvq_il`, `STRATA_MMVQ_IL`) computes 2..4 columns of a
mat-vec from a copy of the q8_1 activations where one 16-byte load reads a position of every column. Its
kernels can take 1, 2 or 4 rows a warp; **rows a warp is a pure speed choice — every choice is bitwise the
same output** (the table's founding contract, `native_mmvq.cu`'s F4 block). `r = 0` is not "default", it is
*decline*: the call falls through to `native_mmvq`'s own kernels, which is also how the parity harness proves
a fall-through is exact.

The choice lives in per-architecture tables, `kIlRowsShared` plus `kIlArch` overrides keyed by compute
capability (`il_cc()`), each `IlRows` a `{r[3][5]}` grid: row = columns (2, 3, 4), column = `n_out` class
(`<2048, <4096, <8192, <12288, else`). `STRATA_MMVQ_IL_ROWS` forces one value over the table.

## Re-measuring a card

```
./build/mmvq_il_parity                 # bitwise gate: IL vs native_mmvq on the engine's shapes, exit 3 = skip
./build/mmvq_il_parity --bench         # times rows {0,1,2,4,8} per type and shape, prints a kIlRows candidate
```

The bitwise gate turns the harness's own `STRATA_MMVQ_W32=0` unless `MMVQ_IL_PARITY_W32` is set: on this card
`native_mmvq` routes some types through the wave32 tiles, whose sums differ from the multi kernels' in the
last bits (the `rd-fnrec` note in `native_mmvq.cu`). Against the w32 routing the gate is an *observation*, not
a contract — that is exactly what decides the IL-on-HIP default (see below). Weights and activations are
synthetic; the parity is in the read layout and the reduction order, which no model's bytes change.

A new card seeds `kIlRowsShared`'s shape into its own table, runs `--bench` on an otherwise idle machine
(timings are launch-quiet ratios), and commits the printed rows with the run's card named in the comment —
the Pascal and sm_86 comments show the expected wording. The small-percentage rule the older comments cite:
keep a non-default `r` only where it wins by clearly more than the run-to-run noise.

## gfx1151 (Strix Halo, wave32)

`il_cc()` reports the pseudo compute capability **1151** on the gfx11 wmma family (the same
`gfx_arch_is_gfx11_wmma` detection the wave32 kernels use), and the IL kernels are compiled under HIP. The
whole path stays **opt-in** there (`STRATA_MMVQ_IL_HIP=1`, default off) until an in-engine run says otherwise:
the wave32 kernels' multi-column sums already differ from the interleaved ones in the last bits — the gate's
own w32-on observation of that is the record — so replacing the w32 routing for the verify and draft graphs
is a numerics decision, not a free performance one.

`kIlRows_1151` is **seeded** from `kIlRowsShared`'s pattern (2 rows a warp across the board, IQ4_XS keeping
the shared table's larger-shape preferences), not measured. A `mmvq_il_parity --bench` on a quiet card,
checked against the seeded table for the served shapes, is the standing follow-up; until then every seeded
row is "expected fine, not known best". The harness's first run on the card: 77 comparisons, 0 mismatches,
IL's own kernels for all four table types at 2..4 columns.

`STRATA_Q8P_SELFTEST=1` belongs to this file's subject only by adjacency: it is the packed-Q8 path's
load-time bitwise self-check, not an IL knob.
