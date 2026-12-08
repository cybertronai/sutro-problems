# Sparse Parity — 40% target at 53,998 weighted reads

## Independent verification — 2026-12-07

Reviewed PR #151 at `e78c5e2c1b8fb5a2b42829095bce8be0012644c6`. The unchanged IR independently costs
**53,998 weighted reads**, including final outputs.
Trusted scalar and vector evaluators agree; the generator reproduced the exact IR
twice with suite/scoring access disabled, and all six weight predicates passed
262,144 triples each. All submitted fixed-suite results were reproduced.
The three additional reviewer suites recovered **1,108/2,048, 1,208/2,048, 1,044/2,048**, respectively;
their keys were fixed before evaluation and all outcomes are retained.

All 16 historical public suites and four author held-out suites were also replayed. The table qualifies the published 40% development target; it does not claim universal recovery. The generator shares the odd-weight anchor projection and six circuit utility implementations with [PR #150](https://github.com/cybertronai/sutro-problems/pull/150) by [@cyanseek](https://github.com/cyanseek); the retained lineage comparison documents that shared structure without inferring private development history. All four authored regression functions passed by direct plain-assert invocation; pytest was unavailable. A prior interpreter-path error and the corrected run are retained. The two author outcomes without retained random suite keys remain historical claims; they were not independently replayed.

This measures the repository's static read-cost model, not physical energy or GPU
runtime. [Independent reports and logs](reviewer-20261207/pr151/README.md).

## Original author report

- **Author:** [@Mizar-107](https://github.com/Mizar-107)
- **Date:** 2026-12-04
- **Problem:** MASK32 sparse parity, 40% recovery target (`n=32, k=5, m=18`)
- **Cost:** **53,998** weighted reads (`9,264` IR lines, `9,262` body ops, `594` inputs, `32` outputs, max address `596`)
- **IR:** [`projected_static40_53998.ir`](projected_static40_53998.ir) (`sha256: a9fbc4479defe5f5b45588cd070b4853949bf26e77b3f36dd13ef7b08336f270`, LF endings)
- **Generator / auditor:** [`projected_static40_53998.py`](projected_static40_53998.py)
- **Audit data:** [`projected_static40_53998_audit.json`](projected_static40_53998_audit.json)

## Result

This circuit lowers the 40% target cost from **141,218** (`packedfrontier40_mask32.ir`) to **53,998** weighted reads — **87,220 fewer reads (−61.76%, 2.62× lower)**. It gets higher recovery than `packedfrontier40_mask32.ir` on `mask-dev` and on all 16 official frontier suites (by `+1.71` to `+11.62` pp per draw). There is no tuned state subset, no column-order search, no random seed, and no per-suite tuning.

The same 53,998 IR also clears the 20% target below the current 20% record (`86,753`, `packedstatic20_mask32.ir`, −37.76%); this PR updates only the 40% table in `sparse-parity/README.md` to keep the change scoped to one band.

| Evaluation set | Instances | `packedfrontier40` (141,218) | `projected_static40` (53,998) |
| --- | ---: | ---: | ---: |
| Development (`mask-dev`) | 1,024 | 415 / 1,024 (40.53%) | **520 / 1,024 (50.78%)** |
| 16 official frontier suites (mean) | 32,768 | 15,730 / 32,768 (48.00%) | **18,339 / 32,768 (55.97%)** |
| 16 official frontier suites (min / max) | 2,048 each | 44.58% / 51.95% | **51.12% / 60.06%** |
| 4 held-out suites (mean, min / max) | 8,192 | — | **4,976 / 8,192 (60.74%, 60.21% / 61.38%)** |
| 2 fresh `suite_key=None` draws | 4,096 | — | **1,113 / 2,048 (54.35%), 1,234 / 2,048 (60.25%)** |

All 16 official frontier suite SHA-256 hashes match `packed_frontier_audit.json` identically.

## Construction

1. **Odd-parity projection (`32 → 31` columns).** A weight-5 mask has odd parity, so `w_31 = 1 XOR parity(w_0..w_30)`. XORing packed column 31 into columns `0..30` and `y` leaves an 18×31 system with 13 free coordinates and turns each exact pivot-weight check into an adjacent pair `{target-1, target}`.
2. **Uncorrupted 18-column static partial RREF.** Eliminating only columns `0..17` (in reverse inner-loop order `j = 31..col+1` so column `col+1` is consumed right away on the next pass) removes all free-column rank tracking and routing. Each pivot row fits in one byte (`bank | row_mask`). When a column among `0..17` fails to pivot, its `row_mask` is zero, so unpack outputs `0` for that coordinate instead of reading leftover matrix bits. When the secret has `0` on the unpivoted column(s) (`27/32 = 84.4%` for a single unpivoted column in rank-17 draws of the 18×18 static submatrix), the true free-column mask still passes the weight test, though a later rank-deficient state can occasionally match and overwrite `best_b`/`best_a`. On `mask-dev`, `286 / 296` such rank-17 cases and `54 / 61` rank-16 cases recover exact masks (overall `520` exact, `450` all-zero, and `54` wrong nonzero outputs; wrong nonzero outputs score 0 under exact-match grading).
3. **Interleaved Horner packing and register staging.** Six-bit column chunks pack via Horner doubling (`v = b_5; v += v; v += b_4; ...`), avoiding power-of-two multiplier constants and keeping the accumulator in one hot cell. Columns `1..30` and `y` pack on demand during pass `col = 0` and immediately XOR with anchor column 31. On passes `col = 1..17`, multi-read column cells copy into short-lived temporaries before their `select` and `xor` reads. Low-frequency constants (`63`, `64`, `128`, `1..14`) use zero-read-cost `set` ops instead of holding long-lived cells.
4. **Base-anchored 1-flip cap-2 walk.** The walk checks all 92 masks of weight `<= 2` on the 13 static free columns (`1` weight-0, `13` weight-1, `78` weight-2). Computing `vb = base XOR basis[b]` once per outer index `b = 0..12` and `vab = vb XOR basis[a]` for `0 <= a < b` visits all 91 nonzero states with 91 basis-vector XORs (one per state). The bit-clearing weight predicates use only constants `0` and `1`, and are checked exhaustively on all `64^3 = 262,144` chunk triples.
5. **Single-phase weighted-interval peeling allocation.** Under the concave read cost `ceil(sqrt(a))`, packing high-read short-lived values into the smallest addresses beats linear scan. After backward dead-code elimination on the full SSA trace, the allocator peels maximum-read independent interval chains with exact `O(N log N)` weighted interval scheduling, finishes the remaining intervals with linear scan, removes self-copies, and applies exact rearrangement-inequality frequency renumbering. In the emitted 9,264-line IR (`18,193` reads across addresses `1..596`, with every address read at least once), `88.5%` of reads (`16,105 / 18,193`) hit addresses `1..16`, for an average of `2.968` weighted reads per read.

## Reproduce and verify

Verified on upstream `main` commit `2e7514d` (`mask_sparse_parity.py` SHA-256 `b033d43118bfe2efa1ad7641665c548d7c83efea42f266cab17e966d785f2019`, Python `3.12.16`, NumPy `2.5.5`).

```bash
# Regenerate the IR byte-for-byte and check dev score
python3 sparse-parity/submissions/projected_static40_53998.py --no-audit

# Run the full 20-suite audit (+ 2 fresh suite_key=None draws)
python3 sparse-parity/submissions/projected_static40_53998.py --audit /tmp/projected_static40_audit.json

# Run the regression suite
python3 -m pytest -q sparse-parity/test_projected_static40_53998.py
```
