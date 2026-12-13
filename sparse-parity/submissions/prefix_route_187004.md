# MASK32 at 187,004 weighted reads

The [program](prefix_route_187004.ir) recovers 1,024 of 1,024 development masks. It saves 69,730 weighted reads (27.16%) against the [256,734 submission](fixed_weight_256734.md). The static v3 cost includes 158 for the output reads. The program has 43,298 lines including declarations.

## Construction

The weight-five projection and bounded walk follow the mathematical ideas in [#150](https://github.com/cybertronai/sutro-problems/pull/150). The [generator](prefix_route_187004.py) is an independent implementation. It uses only the Python standard library and takes no data or previous IR as input. OpenAI Codex assisted with the implementation, testing and write-up.

Eliminate coordinate 31 by odd parity. Pack the projected coefficients and labels into three six-bit banks. Process columns in order. A column with a set bit in an unused row becomes a pivot. XOR the column minus its chosen unit bit into every later column containing that bit, including the labels. This invertible row operation leaves earlier unit columns and free columns unchanged. Only a one-byte pivot tag must survive until decoding. Its lower six bits hold a one-hot row and the upper bits identify the bank. A zero tag denotes a free coordinate.

### Routing without moving indices

Let `P[i]` count pivot columns strictly before position `i`. Free column `j` (zero-based among the free columns) starts at `j + p` where `p` is the number of pivots preceding it. At stride `s` it has already moved to `j + floor(p/s)*s`. Set `q = floor(p/(2*s))*2*s` and `i = j + q`. To find the column for destination `i`, choose between positions `i` and `i+s` using bit `s` of `P[i+s]`.

If the original position is below `i+s`, that prefix count is between `q` and `q+s-1`. Otherwise it is between `q+s` and `q+2*s-1`. The bit therefore gives the correct choice using only the initial prefix counts. Five stages with strides 1, 2, 4, 8 and 16 place the first 13 free columns in order. Each stage visits destinations from low to high, so both sources still contain the previous stage's values.

### Matching and allocation

Scan all 2,380 subsets of at most five free coordinates in reverse filtered Gray order. Cache the seven most frequent multi-coordinate differences. For a subset of weight `w`, the three pivot banks must have total weight `4-w` or `5-w`. For example, when `w=3`, a carry-save sum gives two bitmaps `s,d` with total weight `popcount(s) + 2*popcount(d)`. Either `d` is zero and `s` has one or two bits, or `d` is one-hot and `s` is zero. Keep a matched low coefficient byte plus one per group, then reconstruct the pivot values once.

A backward interval dynamic program assigns one physical address at a time, starting at address 1. Each pass maximizes the reads on a chain of non-overlapping live ranges and breaks ties by occupied length. A destination may reuse an operand's cell at its last read. The compiler drops unreachable values before layout.

## Measurements and limitation

| Suite | Exact matches | Weighted reads |
| --- | ---: | ---: |
| `mask-dev` | 1,024 / 1,024 | 187,004 |
| `panels-32-a-117` | 2,048 / 2,048 | 187,004 |
| `panels-32-b-942` | 2,048 / 2,048 | 187,004 |
| One fresh random draw | 2,048 / 2,048 | 187,004 |

The fixed keys were chosen in advance. The control scored 256,734 and recovered all three fixed suites. Layout selection used static cost. The submitted IR was frozen before testing it on the two additional fixed suites and the fresh draw. An independent integer interpreter agreed with the upstream vector evaluator on all output cells and cost. The six weight predicates each passed all 262,144 bank triples. The [audit](prefix_route_187004.audit.json) records SHA-256 digests of LF files and C-order little-endian int16 arrays. The null key denotes a single non-replayable draw.

For projected rank 18, the 13 free coordinates span all solutions and every weight-five solution is visited. At lower rank later free coordinates are fixed to zero. A reproducible miss uses an all-zero 18 by 32 matrix with an identity in the first 17 rows and columns, ones in column 30 at rows 5 through 12, and an all-ones last row. Take labels from support `[0,1,2,3,30]`. Omitting column 30 would require twelve ones. Including it forces the four other positions. The projected rank is 17 and the circuit omits column 30, returning 32 zeros. The scalar evaluator confirmed this case.

## Reproduction

From `sparse-parity/` with Python 3.10+ and NumPy, run

```sh
python3 -B -S submissions/prefix_route_187004.py > regenerated.ir
cmp regenerated.ir submissions/prefix_route_187004.ir
python3 -B - <<'PY'
from hashlib import sha256
from pathlib import Path
import json
import mask_sparse_parity as mp

base = Path("submissions")
audit = json.loads((base / "prefix_route_187004.audit.json").read_text())
ir = (base / "prefix_route_187004.ir").read_text()
assert sha256(ir.encode()).hexdigest() == audit["sha256"]["prefix_route_187004.ir"]
for row in audit["suites"]:
    if row["suite_key"] is None:
        continue
    opts = {k: row[k] for k in ("suite_key", "n_secrets", "repetitions")}
    x, y, _ = mp.mask_suite(**opts)
    for a, name in [(x, "inputs_sha256"), (y, "targets_sha256")]:
        assert sha256(a.astype("<i2").tobytes()).hexdigest() == row[name]
    r = mp.evaluate_mask(ir, **opts)
    assert r.cost == 187004 and r.n_instances == row["total"]
    assert round(r.recovery * r.n_instances) == row["correct"]
    print(row["suite_key"], r)
PY
```

## Independent verification, December 12

The submitted program and generator passed the [reviewer checks](reviewer-20261212/pr161/verification.json).
See the [additional recovery results and replay instructions](reviewer-20261212/README.md)
for the three new suites and the scope of the development record.
