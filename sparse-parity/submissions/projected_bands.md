# MASK32 recovery with a bounded queue of free columns

## Scores

All entries were scored on the same unique-solution instances with the repository evaluator. Costs count static v3 weighted reads, including final output accesses.

| Target | Previous → proposed weighted reads | Reduction | Dev / 1,024 | A / 2,048 | B / 2,048 | Smallest observed margin |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 20% | 86,753 → **41,493** | 52.17% | 273 (26.66%) | 580 (28.32%) | 656 (32.03%) | +6.66 pp |
| 60% | 149,665 → **79,849** | 46.65% | 746 (72.85%) | 1,553 (75.83%) | 1,557 (76.03%) | +12.85 pp |
| 80% | 182,744 → **105,209** | 42.43% | 910 (88.87%) | 1,874 (91.50%) | 1,841 (89.89%) | +8.87 pp |

The dedicated 20% circuit uses 41,493 reads, 23.16% below the 53,998-read 40% entry. The comparison uses b0nce’s packed static 20%, Mizar-107’s projected static 40% and npow’s packed frontier 60% and 80%, replayed on these exact inputs.

| Prior entry | Weighted reads | Dev / 1,024 | A / 2,048 | B / 2,048 |
| --- | ---: | ---: | ---: | ---: |
| 20% | 86,753 | 266 | 415 | 408 |
| 40% | 53,998 | 520 | 1,143 | 1,179 |
| 60% | 149,665 | 623 | 1,311 | 1,342 |
| 80% | 182,744 | 855 | 1,738 | 1,688 |

The development suite is `mask-dev` (128 secrets × 8). A and B are `cyanseek-mask32-panel-20261211-a` and `cyanseek-mask32-panel-20261211-b` (256 secrets × 8 each). The two keys were fixed before selection, and the three IRs were frozen before evaluating either holdout. There are 5,120 distinct input matrices with labels. Eight trials share each sampled secret within a suite. Margins in the table describe these suites. Recovery on fresh keys varies.

| Target | Enabled columns | Pivot panel | Free columns kept from panel | Max free weight | Max tail weight | IR lines | Highest address |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 20% | 26 | 16 | 0 | 2 | 2 | 7,103 | 594 |
| 60% | 31 | 20 | 2 | 3 | 2 | 13,649 | 597 |
| 80% | 31 | 21 | 3 | 3 | 3 | 18,252 | 597 |

Each IR takes 594 inputs and emits 32 distinct output addresses. The audit found zero wrong nonzero outputs and zero coverage-oracle disagreements for all three proposed entries on all three suites. IR SHA-256 digests use LF line endings and include the trailing newline.

| Target | IR SHA-256 |
| --- | --- |
| 20% | `afbe4dacb4342089de6cb85b999d494bf2713e299e3a43915dad7ccfa9f18930` |
| 60% | `3dc6169ba211490f8084a24e40f588d00c0694af19c29e2b0dbb45efe3d063b9` |
| 80% | `43c0c6193869f164bb085945710f5a11555c7db902e07cbed13f9dfc84a17f76` |

## What the circuit searches

For a weight-five mask, coordinate 31 equals one XOR the parity of the other coordinates. XOR column 31 into every remaining column and the label vector. A projected solution of weight four or five extends to exactly one weight-five mask.

The generator restricts the enabled coordinates to a prefix and attempts pivots on its first `panel` columns. All 18 equations are retained. A failed pivot is a free coordinate whose reduced column is already zero on every unused row. Subsequent pivots use only those rows, so they cannot change that column. The 60% and 80% circuits keep the last two and three such columns respectively in a fixed-size queue. Each slot holds three six-bit cells. Fix older free coordinates to zero. The remaining enabled columns form the static tail.

The generator enumerates subsets of the queue and tail under two caps, one for total weight and one for tail weight. The 20% circuit tries 56 subsets of its ten tail columns. The 60% circuit tries 213 subsets of 13 free columns, excluding the 165 triples that lie entirely in the tail. The 80% circuit includes those triples and tries 378 subsets. Splitting the free coordinates into two banks lets subsets share intermediate XORs and lets a match retain compact tags.

For a subset of weight `w`, XOR its reduced columns into the reduced label vector. The residual must vanish on every unused row. The values on pivot rows then give the unique pivot coefficients for this subset. Accept if their combined weight with `w` is four or five. Decode the queue by traversing the panel backwards, consuming one queue bit at each failed pivot. Restore coordinate 31 by parity. If all subsets fail, return the all-zero mask.

On a benchmark instance with a unique weight-five solution, this gives an exact coverage test. The circuit recovers the mask if and only if all excluded coordinates have coefficient zero and its free-coordinate subset meets both weight caps. This holds at any panel rank. It also explains a miss on a legal instance, for example when the secret uses a disabled coordinate. The checker independently classifies each secret by finding dependent columns in the original projected matrix with an integer XOR basis. It compares the oracle prediction to all 32 IR output cells on every instance.

The odd-weight projection follows [cyanseek's 100% submission](https://github.com/cybertronai/sutro-problems/pull/150). The generator imports the IR builder, Horner packing, paired weight predicates and interval-peeling allocator from [Mizar-107's 40% submission](https://github.com/cybertronai/sutro-problems/pull/151), and adapts its reverse-order column update. Its bounded queue, two search caps and explicit residual test determine which masks this family can recover.

## Reproduction

From `sparse-parity/`, with Python 3 and NumPy installed, run

```sh
for band in 20 60 80; do
    python3 submissions/projected_bands.py "$band" "regenerated-$band.ir" &&
    cmp "regenerated-$band.ir" "submissions/projected_bands${band}_mask32.ir" || exit 1
done
python3 submissions/projected_bands_audit.py
```

The audit calls the repository's `evaluate_mask`, checks static cost with both compilers and recounts charged reads including the output cells. It also exercises two constructed unique solutions and an inconsistent system with both interpreters. The [machine-readable audit](projected_bands.audit.json) includes suite keys, input and target hashes, IR hashes, and one exact-recovery bit per case (least-significant bit first within each byte).

## Independent verification, December 12

The submitted program and generator passed the [reviewer checks](reviewer-20261212/pr155/verification.json).
See the [additional recovery results and replay instructions](reviewer-20261212/README.md)
for the three new suites and the scope of the development record.
