# D5 · A channel-major Ladder with two neighbourhood sizes

## Independent A100 verification, December 12

**117.942 ms per call** across three passing sandboxed Modal A100-80GB runs
(median). Energy above idle was **17,046.349 mJ per call** (median).
The previous D5 record, [#143](../wd-ladder-w480-s240-d5-20261025/README.md), took 226.862 ms.
These medians come from separate groups of machines and random draws.

| Run | MNIST correct / 110,000 | Labels above cutoff | Holdout accuracy | Ranked ms | mJ above idle |
| --- | ---: | ---: | --- | ---: | ---: |
| [1](evidence/reviewer-20261212/run-1.json) | 108,184 | +274 | fashion 88.94% | 118.002 | 18,753.622 |
| [2](evidence/reviewer-20261212/run-2.json) | 108,265 | +355 | kmnist 97.61% | 117.872 | 17,034.048 |
| [3](evidence/reviewer-20261212/run-3.json) | 108,172 | +262 | kmnist 97.54% | 117.942 | 17,046.349 |

PR #158 ran unchanged at `ec7690bcef051432167a0d93ac776a6ecebd63f8` under Torch 2.12.
Each run used 11 MNIST and four holdout calls in fresh workers. All three
original runs are included. We checked the saved calls and energy windows
against the canonical scorer and independently recomputed the results.
One of the author’s three RTX scorer runs failed a timing check. All three local outcomes remain below. The RTX measurements are separate from the A100 ranking.

[Verification and replay instructions](evidence/reviewer-20261212/README.md)

## Original author report

[Source](submission.py) by [@cyanseek](https://github.com/cyanseek). The entry point is `metric_d5`.
The source is 18,613 bytes, SHA-256
`401dd4e02a750ee9967ee4bba04ecc914a6bab0f44983f4c89a2449df9b17ad5`.

**Author measurements on one RTX 5070 Ti.** Five fresh paired draws passed the
1.90% error band individually. The unmodified scorer accepted **two of three**
local runs. All three met the D5 accuracy requirement. One failed a timing
check on Fashion-MNIST. Independent sandboxed Modal A100 verification and
energy measurement are pending.

## Same-device comparison

The reference is [#143](../wd-ladder-w480-s240-d5-20261025/README.md),
including its original `ladder_kernel` entry point. Both files were
[frozen](evidence/paired/freeze.json) before generating the five
[seeds](evidence/paired/seeds.json). Each `mnist.draw` uses its own pool split,
training statistics, rotation and label permutation. Rows can recur across
splits. The methods never receive test labels.

| Draw | #143 error | This error | #143 ms | This ms |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 1.64% | 1.68% | 189.964 | 109.826 |
| 2 | 1.68% | 1.59% | 191.773 | 110.218 |
| 3 | 1.74% | 1.72% | 192.109 | 110.186 |
| 4 | 1.71% | 1.55% | 182.053 | 104.699 |
| 5 | 1.72% | 1.74% | 192.652 | 109.936 |

The [paired driver](compare.py) warms both methods on Fashion-MNIST,
alternates order, clears L2 with a 256 MiB write, and times five complete
refits per method per draw with CUDA events. The table reports median times
within draws and first-prediction errors. All five prediction hashes agree
within each method and draw. Over all 25 timings per method the medians
are **191.773 ms and 109.512 ms**, a ratio of **1.751×** or **42.89%**
less time. The five first predictions give 849 and 828 errors in 50,000
queries respectively. This is a small in-process diagnostic. It cannot
establish a speed ratio on an A100. [All timings and hashes](evidence/paired/result.json)

### Replay on the same five inputs

I ran the documented [paired replay](evidence/paired-replay/result.json)
in a new process after the initial submission. All five input hashes and
all 25 candidate prediction hashes matched the initial run. The reference
was repeatable within each process but its prediction hashes changed across
processes on all five inputs (replay errors 1.87%, 1.63%, 1.63%, 1.77% and
1.73%). The cause is unknown. Medians in this replay were 190.575 ms for
the reference and 109.971 ms for the candidate (1.733×). Neither the
learner nor the paired driver changed. This replay adds no fresh draws.

## Fresh worker runs

WSL2, RTX 5070 Ti, PyTorch 2.11.0+cu128, Triton 3.6.0, local user without
the root sandbox, energy disabled. Each invocation of the stock CLI uses
the same `evaluate` and `judge` path as `mnist.score(..., difficulty=5)`.
Each run draws a new pool split and times 11 MNIST and four foreign calls
in 15 separate worker processes. The D5 cutoff is 107,910 correct labels
in 110,000. The stock scorer does not save replay seeds.

| Run | Correct | MNIST error | Margin in labels | Worst MNIST draw | Foreign accuracy | Ranked ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [1](evidence/local-1.json) | 108,112 | 1.7164% | +202 | 1.89% | Fashion 89.14% | DQ |
| [2](evidence/local-2.json) | 108,116 | 1.7127% | +206 | 1.89% | KMNIST 97.5175% | 113.477 |
| [3](evidence/local-3.json) | 108,101 | 1.7264% | +191 | 1.88% | KMNIST 97.4250% | 114.932 |

Run 1, call 5 on Fashion, reported 104.442207 ms in CUDA events versus
99.815107 ms on the parent clock (98.082622 ms after protocol overhead).
The event interval exceeded the entire parent interval by 4.627100 ms,
above the allowed 1 ms. The cause is unresolved. The scorer assigned no
ranked time. All three attempts are retained with no replacement.
These timings include the scorer's clock floor when applicable.

I also ran [the unchanged reference through the CLI](evidence/incumbent-local.json)
once on this host to check the timing discrepancy. It passed the accuracy
checks (108,215/110,000 MNIST, 35,565/40,000 Fashion) and also received
a timing DQ. On its 11th call (MNIST), the event interval was 190.902817 ms
versus 177.125209 ms for the entire parent interval. This shows the symptom
on both implementations. I cannot attribute it to a particular cause.
The reference's CLI run supplies no valid ranked time for a comparison.
The timing ratio above uses only the same-input comparison.

In a [separate one-shot check of the public Python API](evidence/api-once.json),
`mnist.score(..., difficulty=5, energy=False)` returned **111.826 ms**
(108,081/110,000 MNIST, 1.7445% error, Fashion accuracy 89.11%).
This additional call is outside the fixed group of three CLI runs. It
does not replace the timing DQ. The public API exposes a scalar and a
printed summary, so the log has timings but no individual correct counts.

## Method

1. **Learn the metric.** Fit Gaussian kernel ridge twice on 3,072 and
   10,000 labelled rows with 8 and 10 preconditioned CG steps. A 192-anchor
   Woodbury correction supplements the diagonal preconditioner. Form each
   square training kernel in 64×64 tiles and reuse its first 1,024 rows to
   compute derivative moments for a recursive feature machine. To score
   queries, fold the key norm into one extra coordinate, use FlashAttention,
   then restore the RBF sum with the returned log normalizer and query norm.
   There is no full query-by-training kernel in this prediction step.
2. **Train one Ladder.** Use 512–512–256 hidden channels, 64 padded inputs
   and 16 padded logits. Each step processes 1,024 labelled rows with
   same-class tangent jitter and 2,048 denoising rows from the full release.
   The first half also uses the teacher's soft targets. Later batches give
   extra weight to low-margin queries. For the supervised rows, each
   group samples 32 indices from a rotating window of 512 using a mixture
   of uniform mass and recent losses. An integer timestamp selects the
   last loss when an index recurs.
3. **Keep training buffers channel-major.** Each Triton program normalizes
   a channel over a contiguous block of 512 examples. The hand-written
   reverse pass combines decoder and lateral derivatives. Weight-gradient
   products on a side stream can overlap the propagated gradients and
   rejoin before each optimizer update. Run 220 updates in five-step
   graph blocks with BF16 activations, FP32 optimizer state and a lookahead
   first moment. Only the eight weight matrices have decoupled weight decay.
4. **Resolve uncertain queries.** Start from 80% Ladder and 20% teacher
   probabilities. On the lowest-margin 640 rows, test the top three labels
   by decoding each in turn. Combine alignment and reconstruction error.
   Use the labels and high-margin predictions to build class buckets.
   Fit local affine models both in the input metric and in the last hidden
   preactivation space. Average the four log-distance scores after scaling
   by the median top-two gap. Scale their contribution by the spread of the
   three reconstructions. Mix the corrected probabilities back at 75%.

### Two regularized fits from one factorization

For one query and class, sort 48 neighbours by decreasing cosine similarity.
Let the rows of `D` be the normalized neighbour vectors minus the normalized
query vector. For a prefix of length `m`, minimize

```text
||D_mᵀ b||² + λ ||b − 1/m||²    subject to 1ᵀ b = 1,    λ = 0.085.
```

Here `1` denotes the all-ones vector. Expanding the penalty on the affine
constraint gives a quadratic form with matrix `A_m = D_m D_mᵀ + λI`, minus
`λ/m`. The minimizing coefficients are proportional to `A_m⁻¹ 1`, so the
minimum is `1 / (1ᵀ A_m⁻¹ 1) − λ/m`. Factor `A_48 = L Lᵀ` once and solve
`L v = 1`. The leading block of a Cholesky factor is the factor of the
leading principal submatrix. Forward substitution thus gives the answer
for both `m = 20` and `48` as `1 / sum(v[:m]²) − λ/m`. No second
factorization, inverse, or backward solve is needed.

### State and review flags

Each call overwrites input storage, fits the teacher, resets the model,
losses and optimizer moments, and generates all noise and sampling sequences
with a per-call generator seeded at 11. The cached graphs and storage serve
only to replay the computation. The output is cloned. There is no file I/O,
external model or carried prediction in the learner. The two automatic
review flags concern 564 numeric literals and the file size. The literals
include layer shapes, schedule constants, tile indexing and the analytic
initialization of the 17 decoder coefficients per channel. No offline
weights are embedded.

## Lineage

- Ladder networks by Rasmus et al. and @SethTS's Triton implementation.
  The immediate reference is @spartanhaden's weight-decayed [#143](https://github.com/cybertronai/sutro-problems/pull/143)
  on @sjbaebae's [#140](https://github.com/cybertronai/sutro-problems/pull/140).
  The compressed source header groups the earlier Ladder contributions.
  Specifically, #135 is @sjbaebae's width change. #129 and #139 are
  @spartanhaden's fused combinator, label conditioning and hidden-space
  readout. See also @sigkillme0's #127 for top-down targets and
  @islamborghini's #124 for batch and step tuning.
- @likelytobelaura's tangent perturbations, @spartanhaden's kernel teaching
  and row sampling, @islamborghini and @sigkillme0's preconditioned kernel
  work, and the HazyResearch/ThunderKittens lineage credited by #143.
- Vincent and Bengio's K-local hyperplane method, @Mizar-107's [#152](https://github.com/cybertronai/sutro-problems/pull/152)
  and [#153](https://github.com/cybertronai/sutro-problems/pull/153) for
  Flash-RBF and batched local fits. The gradient reuse and class bucketing
  also draw on my D4 implementation in [#157](https://github.com/cybertronai/sutro-problems/pull/157).
  This file uses PyTorch and Triton, with the training kernel materialized.

## Reproduction

From `mnist-a100/`, the first command checks the saved records without a GPU.
The paired replay needs the original data files and a compatible GPU stack.
Omit the last argument to `compare.py` for a new group. Use an empty
directory for each comparison. Fresh scorer draws are independent of the
paired seeds.

```bash
d=submissions/metric-d5-20261212
python "$d/audit.py"
python "$d/compare.py" "$d/submission.py" /tmp/d5-pair "$d/evidence/paired/seeds.json"
python mnist.py "$d/submission.py:metric_d5" --difficulty 5 --no-energy --json /tmp/d5-local.json
python mnist.py submissions/wd-ladder-w480-s240-d5-20261025/submission.py:ladder_kernel --difficulty 5 --no-energy --json /tmp/d5-reference.json
python -c 'import mnist; print(mnist.score("submissions/metric-d5-20261212/submission.py:metric_d5", difficulty=5, energy=False))'
```

A reviewer with a configured Modal account can run the three independent A100 checks as follows.

```bash
python run_modal.py submissions/metric-d5-20261212/submission.py:metric_d5 --difficulty 5 --runs 3 --json /tmp/d5-modal
```
