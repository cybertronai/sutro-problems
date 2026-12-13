# D4 · Shared gradient metrics and two tangent students

## Independent A100 verification, December 12

**15.342 ms per call** across three passing sandboxed Modal A100-80GB runs
(median). Energy above idle was **1,366.623 mJ per call** (median).
The previous D4 record, [#142](../hybrid-walk-220-d4-20261101/README.md), took 22.070 ms.
These medians come from separate groups of machines and random draws.

| Run | MNIST correct / 110,000 | Labels above cutoff | Holdout accuracy | Ranked ms | mJ above idle |
| --- | ---: | ---: | --- | ---: | ---: |
| [1](evidence/reviewer-20261212/run-1.json) | 107,651 | +181 | fashion 88.23% | 14.564 | 1,493.571 |
| [2](evidence/reviewer-20261212/run-2.json) | 107,676 | +206 | kmnist 97.00% | 15.342 | 1,301.184 |
| [3](evidence/reviewer-20261212/run-3.json) | 107,649 | +179 | kmnist 96.62% | 15.426 | 1,366.623 |

PR #157 ran unchanged at `108498d104cbd29ec4c971864b9f1a679bcd237e` under Torch 2.12.
Each run used 11 MNIST and four holdout calls in fresh workers. All three
original runs are included. We checked the saved calls and energy windows
against the canonical scorer and independently recomputed the results.
The author’s single RTX scorer run passed. The RTX measurements are separate from the A100 ranking.

[Verification and replay instructions](evidence/reviewer-20261212/README.md)

## Original author report

[@cyanseek](https://github.com/cyanseek) · [submission.py](submission.py) · entry point `metric_d4`
· 18,292 bytes · SHA-256 `bd8f5bfbfc001e17976faa16f2ba18e7b83d0791173e93cf5b5434f922c18ab9`

This is an author submission for independent Modal A100 review. All measurements
below are on one RTX 5070 Ti in WSL2 (PyTorch 2.11.0+cu128, Triton 3.6.0).
The local worker ran without the root sandbox. A100 time and energy are unknown.

## Results

The [unmodified scorer](../../mnist.py) at `08773c852efafa0834afd02088fb28de86a18c94`
passed the first local run, with [all 15 calls](evidence/local-score.json) in
fresh processes. MNIST had **107,686 / 110,000** correct (2.104% error),
216 labels above the D4 cutoff. Individual errors ranged from 1.90% to 2.29%.
Fashion-MNIST had 88.54% accuracy. Including the scorer's clock floor, the
two times were 9.481 and 9.261 ms, giving a local score of **9.481 ms**.

Here is a separate head-to-head comparison against the exact
[#142 source](../hybrid-walk-220-d4-20261101/submission.py). These are CUDA
event times for full refits. Each row uses the first prediction for error
and the median of five refits for time.

| Fresh draw | #142 error | This error | #142 ms | This ms |
|---|---:|---:|---:|---:|
| 1 | 2.11% | 2.24% | 14.584 | 7.376 |
| 2 | 1.80% | 1.83% | 14.322 | 7.463 |
| 3 | 2.21% | 2.13% | 14.120 | 7.262 |
| 4 | 2.11% | 2.12% | 14.790 | 7.663 |
| 5 | 2.01% | 2.17% | 14.861 | 7.789 |

Across all 25 timings per method the medians were **14.596 vs 7.537 ms**
(1.937×) and means were 14.537 vs 7.527 ms. The five first predictions
had pooled errors of 2.048% vs 2.098%. This trades 25 additional errors
over 50,000 predictions for lower latency on this device. The five draws
are independent randomized releases from the same underlying MNIST pool.
No claim of passing on every split is intended. During tuning on a separate,
reused development split the final method averaged 2.196% error over 11 draws,
with three above 2.30% and a maximum of 2.49%.

[compare.py](compare.py) runs both learners in one process, each with its
own graph. Both use cuSOLVER for graph capture, warm up on Fashion-MNIST,
alternate order and flush L2 before each call. Each `mnist.draw` makes a
new pool split, sample, whitening, rotation and label permutation. The
[results](evidence/paired/result.json) include input and prediction hashes,
all errors and timings. Timing repeats reuse those five inputs.

The [initial freeze](evidence/paired/initial-freeze.json) preceded the
[five seeds](evidence/paired/initial-seeds.json). The comparison script
stopped at the first prediction hash due to a missing NumPy import, before
writing a result. Adding `import numpy as np` to that script was the only
change. The complete run used the same five seeds in order and both frozen
learner files unchanged. [audit.py](audit.py) checks both harness hashes,
the source hashes, seeds, aggregates and the scorer verdict.

## Method

The goal is to get two useful neighbourhood metrics from work already
done to predict the labels. This lets the learner use two 128-wide students
and 130 updates, down from three students and 220 updates in #142.

1. Fit a Fisher transform `W` with 60 directions and an extra log-radius
   coordinate. Keep 3,296 hard examples and 160 weighted centroids. Form
   the 3,456² weighted RBF matrix once in 64² Triton tiles (22.8 MiB FP16).
   Reuse it for five preconditioned CG iterations with extrapolation and for
   the first metric. Flash attention evaluates the query scores.
2. For the first 2,048 hard rows, estimate per-class kernel gradients by
   `K @ (a * z) - z * (K @ a)` on the first 60 coordinates. These rows have
   unit weight. Undo the column square-root weights in the coefficients
   before multiplying by the stored matrix. The diagonal ridge cancels
   because self-displacement is zero. Map the gradients back through `W`
   and accumulate their outer products in `G`. This is a metric approximation
   that omits derivatives of normalization and log radius. Use `G` for
   local correction of the 384 least confident teacher predictions.
3. Use class-wise approximate neighbours for tangent jitter. Select the
   eight largest 16-row block maxima per example, then combine pairs into
   four directions. Fit the two centered-ReLU students with 1,536 labelled
   and 512 pseudo-labelled rows per step, affine row walks, split-four
   gradients and a zero-initialized head.
4. During readout, reuse each student's activations on 1,536 unlabelled
   rows. For class probabilities `p` draw `a = sqrt(p) * normal()`.
   The vector `a - p * sum(a)` has covariance `diag(p) - p pᵀ`. Pull one
   such vector per row back through both hidden layers and `W`. Sum the
   outer products into `H`, then use `G + H * trace(G) / trace(H)`
   with a small isotropic term for the last neighbourhood search.
5. Mix 90% student and 10% teacher probabilities. Correct the 448 lowest
   margins. Both corrections use 64 neighbours for each of three candidate
   classes, including confident pseudo-labels. Append a column of ones
   to the padded neighbour offsets, regularize the feature block by 4,
   and use the last Cholesky pivot `l` of the Gram matrix. The Schur
   complement gives the regularized centered distance `1/l² - 1/64`.
   A single batched factorization covers all query/class pairs.

The only inputs are `train_x`, `train_y` and `test_x`. The CUDA graph
captures initialization, training and inference. It keeps allocated buffers
but overwrites inputs, targets, tangents, weights and optimizer state on
every replay. No training result is reused. The source review flags are
465 numeric literals and file size. The constants specify kernels, shapes,
indexing and hyperparameters. There are no stored observations or trained
parameters.

## Reproduction

From `mnist-a100/` with LF checkouts, verify the included evidence on CPU.
The optional comparison uses an unused output directory. Omit its final
argument to sample new draws. Floating-point outputs and timings can vary.

```bash
d=submissions/metric-d4-20261212
python "$d/audit.py" "$d/submission.py" "$d/evidence/paired" "$d/evidence/local-score.json"
python "$d/compare.py" "$d/submission.py" /tmp/metric-pair "$d/evidence/paired/seeds.json"
python mnist.py "$d/submission.py:metric_d4" --difficulty 4 --no-energy --json /tmp/metric-local.json
```

For the independent reviewer, the official command with energy is

```bash
python run_modal.py submissions/metric-d4-20261212/submission.py:metric_d4 --difficulty 4 --runs 3 --json /tmp/metric-modal
```

## Lineage

- Directly adapted from @spartanhaden's [#142](https://github.com/cybertronai/sutro-problems/pull/142)
  Fisher teacher, tangent learners, class-wise neighbours, training loop
  and row walk, including the earlier RFM/HKNN and #121/#130/#138 work.
  @sjbaebae's [#140](https://github.com/cybertronai/sutro-problems/pull/140)
  contributed the one-teacher width-128 design and split-four gradient update.
- @sigkillme0 [#125](https://github.com/cybertronai/sutro-problems/pull/125)
  for Fisher features, compression, preconditioning and extrapolation,
  @islamborghini for RFM and kernel PCG, @likelytobelaura for tangent jitter,
  and modded-nanogpt for zero-head initialization.
- @Mizar-107 [#152](https://github.com/cybertronai/sutro-problems/pull/152)
  and [#153](https://github.com/cybertronai/sutro-problems/pull/153)
  for the Woodbury and tensor-core local geometry approach, building on
  #136, #137 and @brunosag's #148. This implementation uses PyTorch and
  Triton and deliberately stores the small training matrix for gradient reuse.
  The local classifier follows Vincent & Bengio (2002), *K-Local Hyperplane
  and Convex Distance Nearest Neighbor Algorithms*.
