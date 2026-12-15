# Strip kernel for MNIST-medium, 3% error

The two-pass learner passed the 3% band on **107,119 of 110,000** predictions
(97.38% ± 0.12 percentage points). A second set of 11 fresh fits passed on
107,121. The [shared spatial scorer](../grid-mlp-scoring-20260912/score.py)
charges **9,166,005,337,540 word-node hops** per complete fit and prediction.
The PR author used OpenAI Codex for algorithm development, implementation,
testing and writing. All evidence here is from local CPU runs.

| Complete run | Grid energy (mJ) | Grid time (ms) | Peak scratch (bytes) | A100 energy (mJ) | A100 time (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| [512-filter CG pair](../medium-cg-pair-20260916/grid/README.md) | 1,500 | 1.2 × 10⁷ | 1,264,557,504 | 65,000 | 260 |
| Strip kernel | 9.2 | 1.2 × 10⁵ | 2,451,512 | — | — |

Relative to the CG pair's published 1,533,903,647,390,828 hops and
12,423,113,281,675 cycles, this uses 99.40% fewer hops and 99.05% fewer cycles.
The pair also reaches the stricter 2% band. Strip kernel reaches only 3% among
those two targets. No A100 runs, NVML readings or W&B runs were made here.

## A block of 40 queries fits beside one support vector

Keep the central 7 × 7 pixels of a 9 × 9 image in scan order. Transform each
intensity using `g(x) = 2x + x/(x + 0.08)`. For transformed vectors u and v use

    k(u,v) = [2 dot(u,v) / (dot(u,u) + dot(v,v) + 0.00001)]^12

The program computes powers 2, 4, 6 and 12 by multiplication. It stores the
training features, squared norms and ten initially zero coefficients per
training example. Each of two passes visits the training tape order in
consecutive blocks of 40. The scores for a block are

    score[i,c] = sum_j k(x_i, x_j) * alpha[j,c]

First compute **all** scores of that block. For its rows only, apply

    alpha[i,c] += 0.85 * ((one_hot(y_i)[c] - score[i,c]) - 0.06 * alpha[i,c])

Thus the next block sees the new coefficients. At test time the same summation
feeds a first-maximum classifier. Each support row contributes to every query.
Only 40 kernel values are live at once. Recomputing similarities avoids a
10,000 × 10,000 Gram array. The implementation never branches on the data,
never uses test labels for learning and carries no parameters between draws.
No class templates, fitted constants or learner RNG are needed.

## Accuracy and controls

[Freeze](freeze.json) records the learner, program digest, code and source
SHA-256s, seeds and split digests. This was a local freeze before opening the
holdout, without a public timestamp or external randomness beacon. The holdout
and both series were fixed in advance. No draw was removed or used to tune the
model. Every prediction in a series was generated before scoring that series.

| Draw | [Qualifying seed](qualifying.json) | Correct / 10,000 | [Fresh seed](fresh.json) | Correct / 10,000 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 7153001 | 9752 | 8153001 | 9726 |
| 2 | 7153002 | 9746 | 8153002 | 9723 |
| 3 | 7153003 | 9749 | 8153003 | 9720 |
| 4 | 7153004 | 9738 | 8153004 | 9748 |
| 5 | 7153005 | 9745 | 8153005 | 9718 |
| 6 | 7153006 | 9727 | 8153006 | 9749 |
| 7 | 7153007 | 9753 | 8153007 | 9766 |
| 8 | 7153008 | 9732 | 8153008 | 9725 |
| 9 | 7153009 | 9717 | 8153009 | 9754 |
| 10 | 7153010 | 9730 | 8153010 | 9740 |
| 11 | 7153011 | 9730 | 8153011 | 9752 |
| Total | | 107,119 | | 107,121 |

The exact pass threshold is 106,700. The qualifying and fresh means are
97.380909% and 97.382727%, with sample standard deviations 0.117512 and
0.164990 pp (ddof 1). The 22 draws come from the same 60,000 source images.
[Overlap counts](overlap.json) show zero train-test overlap within each draw
and 1,566–1,744 shared test rows between distinct draws. They also document
overlap with development and holdout. These are repeated fits on an existing
corpus. Only the [single-use holdout](holdout.json), 9,729/10,000, was made
fully disjoint from the development rows.

Use the original MNIST training images and labels. With the repository's
`medium-error-targets-v1` procedure, child zero of NumPy SeedSequence feeds
PCG64. Each permutation supplies rows 0–9,999 for training and 10,000–19,999
for testing. Use the repository's FP32 division by 255, box-area resize and
clip to [0,1]. Host data selection and resizing define the input tapes and
are excluded from grid costs. Pixel hashes can depend on the BLAS platform.
The evidence includes separate row ID, image, label, input, coefficient and
prediction digests. Prediction digests cover raw little-endian uint32 labels.

### Development choices and failures

Development used the first 20,000 rows of a separate PCG64(391215)
permutation. The holdout used the next 20,000. Each split used the first half
to fit. Development labels informed representation, exponent and pass count.

* A 31-pixel Gaussian baseline got 9,629 correct. Routing 1,012 low-margin
  cases to a rectified finite-difference discriminant reduced this to 9,557.
  Block covariance did not improve it. Quadratic and pooled convolutional
  ridge features reached at most 9,673 in the development comparisons.
* A raw central-pixel similarity kernel with 48 conjugate-gradient iterations
  reached 9,749. Sequential residual training prompted the block test.
  With 40-row updates a stronger two-knee contrast on 31 pixels and power 12
  fell from 9,715 at two passes to 9,212 at four. The 49-feature map above
  gave 9,737, 9,775, 9,773 and 9,777 for one through four passes. Two passes
  cost substantially less than four. [Controls](controls.json) reproduced
  9,775 and dropped to 816 when shuffling only training labels with PCG64(413).

## Spatial cost

[grid.py](grid.py) emits a full affine ISA v4 program for
[pitch 128](https://github.com/cybertronai/simplified-dally-model/blob/01a0bd5e0d2564825b0f53dd766f763c82dbc7c0/models/spatial-computer/README.md).
The [unmodified shared scorer](../grid-mlp-scoring-20260912/score.py)
validated its initialization and placement in 3.5 s on the host. See
[exact score](grid.json) and [phase audit](audit.json). One compute processor
at (125,0) executes the globally serialized schedule with 250 issuing
processors including the tape ports. Scratch spans 286 tiles, up to 12,288
words per tile, with 612,628 program words and 250 port words. Placement
uses nearest tiles, then nearest legal cells, reserving a stage on each bottom
tile. The inner strip, scores and transposed queries reside near the compute
processor. Each support component is copied locally before reuse across the strip.

| Phase | Logical instructions | Word-node hops | Cycles |
| --- | ---: | ---: | ---: |
| Initialization | 612,638 | 748,810,076 | 3,781,104 |
| Training including ingestion | 25,706,890,000 | 6,106,320,622,464 | 79,034,625,407 |
| Prediction including output | 12,854,660,000 | 3,058,935,905,000 | 39,565,177,460 |
| Total | 38,562,162,638 | 9,166,005,337,540 | 118,603,583,971 |

The tape supplies 810,000 training image words, 10,000 labels and 810,000
test image words, then receives 10,000 predictions. Images are row-major FP32
and labels are raw uint32. All input pixels are read. Staging adds 1,640,000
copies. Each access is blocking, including remote traffic and stage transfers.
The model assigns 1 fJ per word-node hop and 1 ns per cycle. Costs include
all setup, encoding, training and prediction on those tapes. Arithmetic rounds
to FP32 at each step with no fused multiply-add or reordered reductions.

[audit.py](audit.py) independently enumerates distinct operand addresses and
their multiplicities, reconstructs cell radii, tile rings and port costs,
and checks every component and the instruction and memory totals.
The spatial scorer does not compute accuracy. [emit.py](emit.py) translates
the scored program to C++ for numerical replay. [reference.cpp](reference.cpp)
materializes similarities for a whole block on the host and computes votes
in a separate traversal. Every coefficient and every prediction matched
byte for byte on all 23 post-freeze fits. Host audit outputs and the reference
implementation are verification tools outside the modeled grid computation.

## Reproduction

From the repository root, use a little-endian x86-64 CPU, Python 3.12,
NumPy 2.5.5 and a C++20 compiler. The original run used Windows and
GCC 13.2.0. No GPU is required. Put the two original MNIST training gzip
files named in [freeze.json](freeze.json) in the directory given by RAW.
The driver checks their MD5s using the repository source manifest.
Use a new output directory. The following commands use a POSIX shell.

```sh
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
SUB=mnist/submissions/strip-kernel
SHARED=mnist/submissions/grid-mlp-scoring-20260912
OUT=strip-replay
RAW=mnist/data/raw
python -B "$SUB/grid.py" "$SHARED" "$OUT"
python -B "$SUB/audit.py" "$OUT"
python -B "$SUB/emit.py" "$SHARED" "$OUT"
g++ -std=c++20 -O3 -march=native -ffp-contract=off -fno-fast-math "$OUT/replay.cpp" -o "$OUT/replay"
g++ -std=c++20 -O3 -march=native -ffp-contract=off -fno-fast-math "$SUB/reference.cpp" -o "$OUT/ref"
run_strip_check() {
    python -B "$SUB/eval_runs.py" "$1" mnist "$RAW" "$OUT" "$OUT/replay" "$OUT/ref"
}
run_strip_check controls
run_strip_check freeze
for group in holdout qualifying fresh
do
    run_strip_check "predict-$group"
    run_strip_check "score-$group"
done
```

The driver invokes the repository evaluator with `--tier medium --error-target 3`
for each draw and checks its count directly. Compare the new JSON reports
with the files here. Check source and image digests before interpreting any
difference in output hashes. The two local implementations use the same input
tapes, so their byte comparison is enforced even when host preprocessing varies.
