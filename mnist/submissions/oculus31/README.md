# Oculus 31 for MNIST-medium

On the 5% error task this learner gets **105,615 / 110,000** correct across
eleven independent fits, or **96.01% ± 0.25 pp** (sample SD). It takes
**0.080 mJ and 870 ms** in the serialized spatial model for one complete
training and prediction run. The [PCA-QDA entry](../medium-pca-qda-20260915/README.md)
takes 186,854,673,900 hops and 2,047,716,289 cycles with the same scorer.
Oculus uses 56.96% fewer hops and 57.66% fewer cycles. These are model
costs. The accuracy samples differ between entries.

Contributor is the PR author. OpenAI Codex assisted with design, implementation,
execution, verification and writing. A100 energy and time are both —.
There was no W&B run.

## What fits near the processor

The center of a 9×9 digit carries a useful signal even without learning a
projection. Read all 81 pixels. Keep three centered pixels on rows 1 and 7
and five on each of rows 2 through 6, using zero-based indices. Transform each
retained value independently with

```text
x / (x + 0.02) + (1.5 x) / (x + 0.25) + 3 x
```

The first two terms make faint strokes more visible. Keeping 31 features
lets all ten triangular matrices, class means and frequently used temporaries
stay on the compute tile. Store the 310,000 transformed training words while
waiting for the labels. Read each cached row once and use a one-hot mask to
accumulate class counts, sums and packed second moments. All classes execute
on every row.

For each class with count n, subtract the outer product of its mean from its
second moment and add (0.05 trace / 31 + 0.0001) to each diagonal. Factor the
matrix in place as LDLᵀ. Score a query by solving Lz = x − mean, then summing
zᵢ² / Dᵢ plus the log determinant minus 2 log(n). Pick the smallest score with
strict comparisons in digit order. Empty classes use a safe denominator and
a large penalty. Range reduction and the odd series for twice the inverse
hyperbolic tangent through degree 13 implement the logarithm. All arithmetic
is separately rounded FP32. Selection copies a raw word. There are no stored
model parameters, fitted projections or image-dependent constants in the
program. Every run begins from scratch. The learner is deterministic.

## Data and selection

The source is the original 60,000-example MNIST training split. Development
used the first 20,000 rows of a PCG64 permutation seeded with 831074. The first
half trained the classifier and the second half evaluated development choices.
I compared cosine features (best 93.76%), covariance-based subspaces (up to
96.01%) and central windows (up to 96.15%). The chosen smaller window reached
96.12% with the grid arithmetic. The next 20,000 rows in that permutation,
disjoint from development, gave **9,631 / 10,000** on a separate holdout.
Neither figure enters the qualifying mean.

The eleven qualifying datasets use the repository's
`medium-error-targets-v1` split. For each seed use the first child of
NumPy SeedSequence, a PCG64 permutation, rows 0–9,999 for training and
10,000–19,999 for testing. Convert to FP32, divide by 255, use the upstream
9×9 area resize and clip to [0,1]. Draws are independent samples of the same
60,000 rows, so examples can recur across draws and overlap development.
No train and test indices overlap within a draw. No parameters transfer.
The implementation and seeds were frozen locally before the holdout and
qualification runs. All prediction vectors were generated and hashed before
scoring. This was a local freeze without a public timestamp or blind server.

| Seed | Correct out of 10,000 |
| ---: | ---: |
| 6184901 | 9612 |
| 6184902 | 9619 |
| 6184903 | 9620 |
| 6184904 | 9546 |
| 6184905 | 9575 |
| 6184906 | 9633 |
| 6184907 | 9601 |
| 6184908 | 9625 |
| 6184909 | 9597 |
| 6184910 | 9605 |
| 6184911 | 9582 |

The [results](results.json) include all eleven draws and exceed the exact
104,500 threshold by 1,115. The [manifest](predictions.json) records source
digests, indices, resized input and prediction hashes. Only training pixels,
training labels and query pixels enter the VM. The separate scoring step
uses the upstream evaluator and checks its counts against NumPy.

## Spatial accounting

The unchanged [shared scorer](../grid-mlp-scoring-20260912/README.md) prices the
[pitch-128 spatial computer](https://github.com/cybertronai/simplified-dally-model/blob/01a0bd5e0d2564825b0f53dd766f763c82dbc7c0/models/spatial-computer/README.md)
with ISA v4. The calculation includes setup, all pixel reads, encoding,
caching, model fitting, inference and output. Sampling and resizing prepare
the specified input. The schedule is independent of data values.

| Quantity per draw | Value |
| --- | ---: |
| Word-node hops and energy in fJ | 80,426,436,178 |
| Cycles at 1 ns each | 866,980,002 |
| Peak scratch including staging | 1,262,928 bytes |
| Memory tiles and maximum words on one tile | 266 and 12,288 |
| Instruction-issuing processors and concurrent instructions | 250 and 1 |
| Host time for static scoring | 2.2 s |

Compute runs on P(125,0). Allocate nearest tiles first and nearest legal cells
within each tile. Reserve one stage word per bottom port. Stripe the 1,630,000
input words and 10,000 output words in order across 250 ports. Each port takes
6,520 words in and 40 out. Images are row-major FP32 and labels are raw 32-bit
integers. Each access completes before the next. Requests travel horizontally
then vertically, with read data returning along the same path.

The [static score](grid.json) includes address validation, initialization
checks, placement, access histograms, tape costs and program hashing in the
scoring time. Generation, file I/O and numerical execution are outside it.
The separate VM counts executed address visits on seed 6184901.
[Independent accounting](independent-cost.json) prices each access using
twice the local distance plus 256 per mesh link. It adds port staging and
128 hops per tape operation. All six cost components match exactly.

## Reproduce

Use the repository at `c20dbcb7a7bb92850f6934361c5f30a85ebf0a64` with this
directory added, or a checkout containing the same tools. The run used an
x86-64 CPU, Python 3.12.0, NumPy 2.5.5 and GCC 13.2.0. From this directory
set RAW to a folder containing the original training image and label gzip
files identified in [data.py](../../code/data.py). The driver validates both
checksums. Use a new output directory. The generated files include data
tapes and stay local.

```sh
python grid.py ../grid-mlp-scoring-20260912 out
python lower.py out/program.json out/run.bin
g++ -O3 -std=c++20 -ffp-contract=off -fno-fast-math replay.cpp -o out/replay
python check.py controls ../../code "$RAW" out out/replay
python check.py predict ../../code "$RAW" out out/replay
python check.py score ../../code "$RAW" out out/replay
```

On Windows use the executable name `out/replay.exe`. The VM consumes the
actual lowered program. A separate dense NumPy implementation agrees on all
120,000 labels including the extra holdout. [Controls](controls.json)
check a rotation of training labels, an otherwise empty set of classes with
only digit 7 present, and a balanced all-zero tie. Each gives the expected
outcome on all 10,000 queries. These controls are excluded from the score.
