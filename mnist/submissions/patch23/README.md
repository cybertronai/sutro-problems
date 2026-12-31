# Patch 23 on MNIST-medium

ZeeLin Gopt developed the classifier, trace generator and verification code using OpenAI Codex.
This is a local result on the [spatial computer](https://github.com/cybertronai/simplified-dally-model/blob/5803d89ff799126e5203c451fd436a4ab62f38d4/models/spatial-computer/README.md)
with [ISA v4](https://github.com/cybertronai/simplified-dally-model/blob/5803d89ff799126e5203c451fd436a4ab62f38d4/instruction-sets/v4/README.md).

| Mean accuracy ± sample SD | Grid energy | Grid time | A100 energy | A100 time |
|---|---|---|---|---|
| 95.69% ± 0.18 pp | 0.049 mJ | 480 ms | — | — |

The primary target was 8% error. With **105,259 correct out of 110,000**, mean error is
4.31%. The same result satisfies the 5%, 8% and 12% bounds. A100 measurements and W&B
runs are unavailable. The grid values cover training and inference for one complete draw.
[results.json](results.json) retains the exact counters, source and array hashes, environment
and all 11 independent fits.

## Data and development

The [benchmark revision](https://github.com/cybertronai/sutro-problems/tree/166268348f366cdeaa23b0c71f4a1004f6ada3b9/mnist)
defines the `medium-error-targets-v1` profile. Each draw independently permutes the
60,000 official training records. The first 10,000 train the classifier. The next
10,000 form a disjoint evaluation set. The official loader checks the IDX data, and
the runner uses the official permutation and area-resize functions with float32
division by 255 and clipping to [0,1]. Only the 9×9 images and training labels enter
the program. Test labels go to the public accuracy evaluator after both replays agree.

Development used **only the training portion** of reference seed 20260910. We compared
features on an internal 8,000/2,000 split and checked the final approach on five folds
of that training portion. We froze the procedure and all 11 evaluation seeds before
scoring any evaluation draw. The seeds come from
`np.random.SeedSequence(20261230).generate_state(11)`. Independent sampling from the
same public pool permits overlap between draws and with development. The last two
columns count source indices shared with the reference training portion. No model
weights, moments, transforms fitted to data or predictions transfer between draws.
The learner is deterministic and has no random seed.

| Seed | Correct / 10,000 | Train overlap | Evaluation overlap |
|---:|---:|---:|---:|
| 3998477591 | 9,588 | 1,638 | 1,629 |
| 234120107 | 9,572 | 1,626 | 1,684 |
| 402507367 | 9,587 | 1,685 | 1,661 |
| 1535691196 | 9,545 | 1,647 | 1,679 |
| 3084694120 | 9,555 | 1,687 | 1,662 |
| 1312580067 | 9,597 | 1,664 | 1,710 |
| 2068597798 | 9,581 | 1,675 | 1,706 |
| 1556837007 | 9,558 | 1,616 | 1,653 |
| 2351975188 | 9,549 | 1,664 | 1,685 |
| 458420173 | 9,575 | 1,683 | 1,654 |
| 4250865381 | 9,552 | 1,695 | 1,692 |

## Classifier

The central 7×7 patch supplies first and second spatial moments. We estimate a
translation, horizontal shear and two scale adjustments. For each of the central
5×5 pixels we combine first differences with a curvature term proportional to
absolute displacement. After brightness normalization we keep 23 values, dropping
the top-left and bottom-right corners. The same fixed mapping processes every image.

For every class we accumulate its count, first moments and upper-triangular second
moments. All ten update paths run on every training record with explicit equality
masks. The fit uses population covariance, diagonal regularization of 0.005 and an
in-place symmetric sweep to obtain the negative inverse. The class score combines
the negative quadratic distance with a damped log determinant penalty. For each
pivot `p`, the contribution approximates `-0.7 log(32p)` using the odd series
through degree nine in `(32p-1)/(32p+1)`. This uses ordinary v4 operations. The
extra log scale is shared by every class. Ties favor the smaller digit.

## Trace and placement

[patch23.py](patch23.py) builds the instruction blocks and computes their access
counts. All words, including digit labels and Boolean values, use binary32. Constants
come from integer `set` instructions and explicit divisions. Each arithmetic operation
rounds separately. `eq` and `gt` denote the corresponding v4 `cmp` predicates.
Every source, including both arms of a `select`, is read in order before its
destination is written.

The input is 10,000 records of 81 row-major pixels followed by one label, then
10,000 records of 81 row-major pixels. The output is 10,000 digit words in order.
Both streams independently use global word index modulo 250 with no packing.
Each bottom processor receives its own words into local staging position
`(u,v)=(64,31)`. All 81 pixels are read. For each selected pixel and training
label, the receiving processor immediately issues a copy into tile (124,0).
That processor performs all arithmetic and issues copies to the output staging
positions before their owners execute `send`.

All 250 bottom processors participate. Peak reserved scratch is 16,876 bytes,
including one staging word per tile and 3,969 additional words in the central
tile. Its fixed layout assigns higher access counts to nearer legal positions,
breaking ties by logical address and then lexicographic coordinates. Every
processor and scratch position uses the model's pitch of 128 and central exclusion.
The complete coordinate map and block instructions are serialized as `program.i32`
in native byte order for the independent checker.

The schedule is globally serial. Setup runs once. Each training record executes
its tape operations, shape and learn blocks. Fit runs once. Each evaluation record
executes its input, shape, vote and output operations. Only one instruction is in
flight, including transfers. A local access at distance `d` costs `2d` fJ and
one cycle. Each bottom tape access costs another 64 fJ and one cycle in addition
to its staging access. Each remote copy originates at the source. Its destination
write across `L` horizontal links costs `256L + 2d` fJ and `L+2` cycles, while
the source read incurs its own local cost. This includes the address and data
traffic. The two implementations agree on all eight accounting categories below.

| Execution component | Word-node hops (fJ) | Cycles (ns) |
|---|---:|---:|
| Setup | 343,972 | 3,072 |
| Shape, both phases | 3,829,520,000 | 46,720,000 |
| Learn | 15,153,100,000 | 188,280,000 |
| Fit | 41,829,998 | 420,520 |
| Vote | 13,411,720,000 | 180,630,000 |
| Training input and copies | 8,173,860,000 | 34,388,000 |
| Evaluation input and copies | 8,011,180,000 | 33,713,040 |
| Output and copies | 162,660,000 | 674,960 |
| **Total** | **48,784,213,970** | **484,829,592** |

The score includes the entire fixed computation after dataset preparation. The
official 9×9 dataset construction, host program generation, compilation, scoring
and accuracy evaluation are outside the modeled computation. Host template
generation took 0.073 s and computing the theoretical score took 0.20 s. Scalar
trace verification averaged 0.57 s per draw. These measurements used an arm64
Mac with Darwin 27.0.0, Python 3.11.12, NumPy 1.26.4 and Apple Clang 21.0.0.

## Reproduction

Use the benchmark revision above, Python 3.11, NumPy 1.26.4 and a C11 compiler.
From this submission directory run the following commands in a fresh workspace.
The two public training archives are the only data required.

```sh
mkdir -p raw
for file in train-images-idx3-ubyte.gz train-labels-idx1-ubyte.gz
do
    curl -fL "https://ossci-datasets.s3.amazonaws.com/mnist/$file" -o "raw/$file"
done
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python3 -B patch23_run.py --raw raw --out run
```

[patch23_run.py](patch23_run.py) checks the official generator and evaluator hashes.
Pass `--code /path/to/mnist/code` to use a separate checkout of the pinned files.
The vectorized interpreter keeps sample order in each binary32 accumulation.
[patch23_replay.c](patch23_replay.c) separately executes every scalar instruction
including all tape words, checks initialized reads and legal scratch positions,
and counts its own transfers and cycles. Each draw requires exact prediction
agreement, exact phase costs and a successful official accuracy evaluation.
The output directory contains each prediction file, official score, draw receipt
and a complete `results.json`. Timing varies by host. Platform-specific float32
resize differences can change pixel hashes, so compare the per-draw input hashes
when investigating a discrepancy.
