# MASK32 40% with grouped pivots

The grouped-pivot circuit costs **45,147 weighted reads** including outputs, down 8,851 (16.39%) from the 53,998-read 40% entry. It uses 7,606 lines of v3 IR, 594 inputs and 32 outputs. The highest address is 599.

| Suite key | #151 exact | Grouped exact | Recovery | Margin over 40% |
| --- | ---: | ---: | ---: | ---: |
| `mask-dev` | 520/1,024 | 492/1,024 | 48.05% | +8.05 pp |
| `cyanseek-mask32-syndrome40-20261212-a` | 1,040/2,048 | 967/2,048 | 47.22% | +7.22 pp |
| `cyanseek-mask32-syndrome40-20261212-b` | 1,249/2,048 | 1,179/2,048 | 57.57% | +17.57 pp |

The holdout keys were fixed before selection. I selected on `mask-dev`, then froze the IR before running either holdout. Each suite uses eight instances per secret (128 development secrets, 256 per holdout). The three suites have 5,120 distinct inputs. The smallest observed margin is 7.22 percentage points. Fresh suites can give different recovery rates.

## Elimination and coverage

The first 11 projected columns try pivots in fixed groups of six rows (4, 4, 3 attempts respectively). The final 8 pivot attempts search all 18 rows. This removes two bank selections per trailing column update during the local phase. All three banks still receive each row operation.

Each local group first reduces its own columns. The circuit applies that entire group of operations to a trailing column in one visit, keeping the intermediate values in short-lived cells. The scan keeps the last candidate that passes a weight filter and checks the unused equations once during decoding. A later inconsistent candidate can displace an earlier valid one, in which case the circuit emits zero.

The projection follows [cyanseek's #150](https://github.com/cybertronai/sutro-problems/pull/150). The generator uses [Mizar-107's #151](https://github.com/cybertronai/sutro-problems/pull/151) IR builder, input packing, paired weight predicates and interval allocator. It uses the unused-row check from [cyanseek's #155](https://github.com/cybertronai/sutro-problems/pull/155). All generator dependencies are on `main`.

For an odd-weight mask, coordinate 31 is one XOR the parity of the other 31 coordinates. XOR the anchor column into the other columns and the labels. A projected solution must have weight four or five.

A successful pivot reduces its column to a unit vector by adding its pivot row to selected other rows. Future pivots preserve this unit vector because they use unclaimed rows. When a local pivot fails, fix that coefficient to zero. The column may still be nonzero in the other two banks, so this restriction can exclude a valid secret.

Enumerate the 79 subsets of at most two of the 12 tail coordinates. For each subset, XOR its reduced columns into the reduced right-hand side. Keep its two tail indices packed into a single byte if the residual weight plus subset size equals four or five. The scan starts with the empty subset, then visits each singleton followed by pairs with that singleton as the larger index. Each new match overwrites the previous tag.

For the retained tag, require zero residual on every unused row. The pivot rows now force all remaining coefficients. Since the weight filter has already passed, restoring the anchor yields a weight-five solution to every original equation. On the benchmark's unique-solution inputs, every nonzero output therefore equals the secret. Skipped pivots, the tail cap and the last-match rule limit recovery.

The auditor tracks combinations of original columns using forward elimination on 18-bit integer signatures. It separately encodes the remaining syndrome and the pivot coefficients to predict whether the final candidate will pass. All 32 output cells agree with the prediction on each of 5,120 inputs. The three constructed cases exercise a covered mask, an excluded unique mask and inconsistent labels.

The [audit](syndrome40.audit.json) records SHA-256 digests of each suite's inputs and targets, exact-match bitmaps (least significant bit first), and the static read trace. The scalar compiler, vector compiler and a separate sum over operand and final-output addresses agree on cost. Two fresh Python processes with suite generation and scoring disabled produced byte-identical IR.

## Reproduction

From the repository root, with Python and NumPy installed, run

```sh
cd sparse-parity
python3 submissions/syndrome40.py regenerated40.ir
cmp regenerated40.ir submissions/syndrome40.ir
python3 submissions/syndrome40_audit.py
```

IR SHA-256 (LF, including the final newline) is `dcdcf422df3eb4917d5e3a26285c6cbf3797c10df16fdb573f5a66a669bb0f50`.

## Independent verification, December 12

The submitted program and generator passed the [reviewer checks](reviewer-20261212/pr156/verification.json).
See the [additional recovery results and replay instructions](reviewer-20261212/README.md)
for the three new suites and the scope of the development record.
