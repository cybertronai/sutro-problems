# MASK32 fixed-weight scan at 256,734 weighted reads

## Independent verification — 2026-12-07

Reviewed PR #150 at `62782cc2062c71f2d96947209101488cda63991d`. The unchanged IR independently costs
**256,734 weighted reads**, including final outputs.
Trusted scalar and vector evaluators agree; the generator reproduced the exact IR
twice with suite/scoring access disabled, and all six weight predicates passed
262,144 triples each. All submitted fixed-suite results were reproduced.
The three additional reviewer suites recovered **2,048/2,048, 2,048/2,048, 2,048/2,048**, respectively;
their keys were fixed before evaluation and all outcomes are retained.

The 100% target is recovery on the published development suite. The disclosed full-row-rank input with projected rank 17 was reproduced: this candidate emits zero while the older 382,794 circuit recovers the unique mask. This record does not claim universal recovery.

This measures the repository's static read-cost model, not physical energy or GPU
runtime. [Independent reports and logs](reviewer-20261207/pr150/README.md).

## Original author report

The circuit recovers 1,024/1,024 development masks at a static cost of
256,734. Against the 382,794 record this saves 126,060 weighted reads
(32.93%) per instance. Both costs include the 32 final output reads.

| Quantity | Packed scan at 382,794 | Fixed-weight scan |
| --- | ---: | ---: |
| Free coordinates scanned | 14 | 13 |
| Coefficient masks of weight at most five | 3,473 | 2,380 |
| IR lines, including declarations | 58,530 | 34,922 |
| Operand and final output reads | 114,838 | 69,819 |
| Sum of address-weighted reads | 382,794 | 256,734 |

## Recovering the anchor bit

Let `x = (z, a)`, where `a` is coordinate 31. All arithmetic in the
projection is over GF(2). Since the secret has weight five,
`a = 1 XOR parity(z)`. For each of the first 31 columns form
`A[:, j] = X[:, j] XOR X[:, 31]`, and form `b = y XOR X[:, 31]`.
A solution of `Az = b` yields a weight-five solution of `Xx = y`
exactly when `z` has weight four or five. The recovered anchor is one
for weight four and zero for weight five.

The generator packs 18 rows in three six-bit banks, reduces the projected
system and tags each free column by its ordinal among the free columns.
Five fixed switch stages move the first 13 free columns to lanes 0 through
12. For a free coefficient mask of weight `w`, the pivot assignment is the
reduced right-hand side XOR the selected free columns. Its three-bank
weight must be `4-w` or `5-w`. Eliminating the anchor reduces the number of
candidate masks before address allocation.

The walk uses the repository's bounded-weight reflected Gray order. It
caches the four most frequent multi-bit differences and records one winner
per group sharing the high coefficient bits. Each pivot's bank and row mask
fit in one byte. The physical layout uses the existing two-phase allocator
with `walk_order_bias=15.0`, as in the 382,794 submission. Weighted reads
attributable to `select` fall from 120,150 to 54,982 and those attributable
to `xor` fall from 125,275 to 86,055. These are v3 static-model counts.

## Coverage and a reproducible miss

On a consistent, uniquely identifiable instance with `rank(A) = 18`,
there are exactly 13 free coordinates. A weight-four or weight-five
solution has at most five nonzero free coordinates, so the walk visits
it and the pivot test accepts it. If `rank(A) < 18`, the circuit fixes any
free coordinates after the first 13 to zero. It still recovers the unique
secret exactly when those omitted coordinates are zero. If the scan finds
no match, it emits 32 zeros.

Full row rank of the original `X` allows projected rank 17. For an explicit
example, start with a zero `18 x 32` matrix, using zero-based indices. Put
an identity in `X[:17, :17]`, ones in `X[4:11, 30]`, and ones in the
entire last row. Generate labels from support `[0, 1, 2, 3, 30]`. This
weight-five solution is unique. Setting bit 30 to zero would require 11
ones in the first 17 coordinates. Setting it to one already forces all
five positions. Here `rank(X) = 18`, `rank(A) = 17`, and the omitted
free coordinate is 30. The submitted circuit emits zero and the 382,794
circuit recovers the mask. The scalar and vector evaluators agree.

The suite builder rejects ambiguous instances. On a consistent ambiguous
input the scan keeps the last match visited, if any. For the zero matrix
and zero labels it returns the valid support `[0, 1, 2, 12, 31]`. Both
constructed cases are recorded separately from the scored suites.

## Fixed-suite audit

| Suite | Secrets × repetitions | Packed scan at 382,794 | Fixed-weight scan |
| --- | ---: | ---: | ---: |
| Development (`mask-dev`) | 128 × 8 | 1,024/1,024 | 1,024/1,024 |
| Public suite A from [#106](https://github.com/cybertronai/sutro-problems/pull/106) | 256 × 8 | 2,047/2,048 | 2,048/2,048 |
| Held-out key `layout-m32-fixed-weight-20261202-v1` | 256 × 8 | 2,048/2,048 | 2,048/2,048 |

All counts require an exact match on all 32 cells. Selection among layout
variants used static read cost. The IR and held-out key were fixed before
the held-out run. The public suite's known miss at index 748 is included
in the comparison. Its support is `[1, 3, 12, 26, 31]` and both matrix ranks
are 17. The three scores characterize the listed samples. A fresh draw
can contain a unique secret with a nonzero omitted coordinate.

The audit lists the full keys, integer counts, zero-based miss indices
and SHA-256 digests. The two array hashes per suite use C-order
little-endian int16. For the ordered case digest, encode the 594 inputs
and 32 target bits of each instance as consecutive uint8 values, hash
each instance, then hash the concatenation of the 32-byte digests in
suite order. [Audit JSON](fixed_weight_256734.audit.json)

## Reproduce

From `sparse-parity/`, run the following with Python 3 and NumPy. The
generator takes only an output path. It regenerates the frozen IR using
the two repository modules, including in a clean directory with suite
generation and scoring functions disabled. Both IRs below use LF.

```sh
python3 submissions/fixed_weight_256734.py regenerated.ir
cmp regenerated.ir submissions/fixed_weight_256734.ir
```

The following checks both IRs, the suite and case digests, the official
scores, and the individual miss positions against the audit.

```python
from hashlib import sha256
import json
from pathlib import Path

import mask_sparse_parity as mp

sub = Path("submissions")
audit = json.loads((sub / "fixed_weight_256734.audit.json").read_text())
files = {"fixed_weight_256734": "fixed_weight_256734.ir",
         "packedscan_382794": "packedscan_beat382794_mask32.ir"}
for suite in audit["suites"]:
    args = dict(suite_key=suite["key"], n_secrets=suite["n_secrets"],
                repetitions=suite["repetitions"])
    inputs, masks, _ = mp.mask_suite(**args)
    for field, array in (("inputs", inputs), ("masks", masks)):
        data = array.astype("<i2", copy=False).tobytes()
        assert sha256(data).hexdigest() == suite[field + "_sha256_int16_le"]
    ordered = sha256()
    for row, target in zip(inputs, masks):
        case = row.astype("u1").tobytes() + target.astype("u1").tobytes()
        ordered.update(sha256(case).digest())
    assert ordered.hexdigest() == suite["ordered_case_digests_sha256"]
    for name, filename in files.items():
        ir = (sub / filename).read_bytes().replace(b"\r\n", b"\n")
        model = audit["models"][name]
        assert sha256(ir).hexdigest() == model["ir_sha256_lf"]
        program = ir.decode("ascii")
        result = mp.evaluate_mask(program, **args)
        assert result.cost == model["weighted_reads"]
        assert result.n_instances == suite["instances"]
        hits = round(result.recovery * result.n_instances)
        assert hits == suite["models"][name]["successes"]
        simulate, _, _ = mp._compile_vector(program, mp.OP_CAP)
        misses = (simulate(inputs) != masks).any(axis=1).nonzero()[0].tolist()
        assert misses == suite["models"][name]["miss_indices_zero_based"]
        print(suite["key"], name, result.cost, hits, result.n_instances)
```
