# Parzen window in a QDA-Fisher metric: difficulty 1

## Independent verification — 2026-12-07

Reviewed PR #148 at `1b5889aecc0fba076cad8bfc21c28346450fbfb0`. The deployment source remains
unchanged: **20,134 bytes**, SHA-256
`cd9db78eeb580c8d83e9eb1831cc11fd5634cc99799f2cc4e38b3941d1d6a75f`. The independent source review covers the embedded native
kernels, memory bounds, graph ownership, and exact regeneration from the readable
source. The scorer and official Modal runner remain unchanged.

The first fixed three-run group passed **3/3 score and 3/3 energy checks** on
Modal A100-80GB under Torch 2.12.0, with sandboxing enabled. Each run contains 11
fresh MNIST draws and four foreign-data calls; all 45 timed calls and all energy
windows are retained. There was no recipe tuning or replacement of failed runs.

| Run | MNIST correct | Gate margin (labels) | Ranked ms | mJ above idle |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 105,066/110,000 | +1,006 | 0.580884 | 50.776 |
| 2 | 105,084/110,000 | +1,024 | 0.603229 | 35.455 |
| 3 | 105,160/110,000 | +1,100 | 1.529215 | 36.343 |

The official median is **0.603229 ms** and **36.343 mJ per call above idle**.
The previously accepted reviewer median was 1.627842 ms, so this is
2.70× faster on the recorded official medians and establishes the
D1 time record. The previous result was measured in a separate
review group; this is not a new paired hardware comparison. Scorer-clock floors
and device variation remain part of these outcomes; no slow run was discarded.

The author's Colab A100-40GB/Torch 2.12.0 results below remain a separate evidence
set. The reviewer reconstructed their three saved runs and comparator, but the
author's additional 24-split accuracy claims have no raw per-split archive here
and do not add independent qualification runs.

[Raw runs, canonical reconstruction, source/author audits, measurement plan and
stopped-app provenance](evidence/reviewer-20261207/README.md).

## Original author report

Entrant: [@brunosag](https://github.com/brunosag).

I ran the unchanged scorer (`mnist-a100/1.2.0`, `python mnist.py submission.py:parzen_d1 --difficulty 1`) three times, sandboxed, on a Colab A100-SXM4-40GB under torch 2.12.0, the Modal image's version. All three runs passed. I have no Modal account, so these are not `run_modal.py` runs; they are the same scorer file on another A100.

- **Median ranked time:** 0.405 ms. The method's own CUDA-event time is 0.404 ms per call.
- **Median energy above idle:** 33.3 mJ per call.

| Run | GPU | MNIST error | Margin (labels) | Worst draw | Hold-out | Event ms | Ranked ms | mJ above idle |
| ---: | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| 1 | A100-SXM4-40GB | 4.46% | +1,034 | 4.73% | fashion 85.60% | 0.403 | **0.458** | 36.8 |
| 2 | A100-SXM4-40GB | 4.63% | +852 | 4.84% | fashion 85.51% | 0.404 | **0.405** | 33.3 |
| 3 | A100-SXM4-40GB | 4.47% | +1,025 | 4.69% | fashion 85.30% | 0.404 | **0.404** | 31.8 |

On the same VM, one run of the current record ([`nystrom-fisher-d1-20261012`](../nystrom-fisher-d1-20261012/), unchanged) ranked **1.566 ms**, with an event time of 1.498 ms ([log](evidence/colab-a100/record-d1.json)). Against the record's reviewer median of 1.628 ms and 60.2 mJ, this entry is **4.0× faster** and uses **1.8× less energy** per call.

`submission.py` is 20,134 bytes, with SHA-256 `cd9db78eeb580c8d83e9eb1831cc11fd5634cc99799f2cc4e38b3941d1d6a75f`. That hash matches `source_sha256` in every record, and the file passes `check_source`. `evidence/colab-a100/manifest.json` lists the hash of every file.

## Method

The learner is closed-form: one pass of statistics, a learned metric, then a kernel vote. There is no backprop and no iteration over the training set.

1. **Radial scaling.** $x \mapsto x\,\lVert x\rVert^{-0.6}\, 60^{0.3}$.
2. **LDA + QDA Fisher metric.** This step reuses the D3 record's metric statistics and constants (from @sigkillme0's #125, as rebuilt by @spartanhaden):
   - class Gaussians shrunk toward an LDA target, $\Sigma'_c = 0.7\,\Sigma_c + 0.3\,N$;
   - the Fisher information $F$ of their tempered posterior, over 2,048 training rows;
   - $F^{3/4}$ from two coupled Newton–Schulz square roots of four steps each, trace-normalised with a 2% blend toward $I$.

   The metric is $U = 0.004\,I + 0.996\,F^{3/4}$ at full rank. The D3 learner uses $0.004\,I + 0.8\,F^{3/4} + 0.196\,B$, with its LDA metric $B$ and a rank-48 cut. This entry uses neither $B$ nor the cut.
3. **Parzen readout.** Every training row is a key, described by two things:
   - its direction $x_k/Q_k$, where $Q_k = \sqrt{x_k^\top U x_k}$;
   - its log-radius $\ell_k$.

   A test row scores each class $c$ as

   $$s_c(q) = \sum_{k:\,y_k=c} \exp\!\Big(2g\,\bar P s^2\,\frac{x_q^\top U x_k}{Q_q Q_k} - g\,\kappa\,(\ell_k - \ell_q)^2\Big), \qquad g = 0.4,$$

   and the prediction is $\arg\max_c s_c$. This is a Gaussian window on the $U$-sphere times a Gaussian window on the log-radius. Here $\bar P$ is the mean $Q^2$ over training rows, $s$ comes from their log-radius spread, and $\kappa = \bar P s^2/4$.

Error on 24 fixed draws per dataset, measured in process on the A100:
- **MNIST:** 4.52% mean, 4.92% on the worst draw. The current record scores 4.92% and 5.47% on the same draws.
- **KMNIST:** 5.21% mean.
- **Fashion:** 14.26% mean.

## Speed

The whole call is one CUDA graph: two cuBLAS GEMMs and nine CUDA kernels (ten launches). NVRTC compiles the kernels in memory. There is no Triton, and nothing is written to disk.

Kernel times below come from the PyTorch profiler, one eager pass on the A100. Replayed as a graph, the whole call takes about 0.404 ms by the scorer's CUDA events.

| Stage | Kernel | µs |
| --- | --- | ---: |
| Scaling, class slots | `prep`: one warp per row; 8 sub-counters per class keep atomics uncontended | 17 |
| Class moments | `gram`: TF32 `mma.sync` over each class segment, raw class sums alongside | 14 |
| LDA target, class precisions | `small1`: one block per class; blocked Gauss–Jordan, 16-pivot panels inverted by one warp in registers | 54 |
| Fisher information | cuBLAS $J = X P$, `fisher` (tempered posterior), then `gram` over 128 row segments | 43 |
| $F^{3/4}$ | `small2`: one block of fp16 `mma.sync` on bank-conflict-free swizzled tiles | 19 |
| Features | cuBLAS $W = XU$, `feat1`, `feat2` | 30 |
| Parzen vote | `parzen` + `vote` | 187 |

The `parzen` kernel follows FlashAttention, adapted to a 10-class readout:
- $QK^\top$ runs on fp16 tensor cores with an online row maximum.
- The labels themselves are the value side. One-hot B fragments are built in registers from 16-bit labels with `__vcmpeq2`, so only 16 class columns go through the second product, not a 64-wide value matrix.
- Exponentials use packed half2 `ex2`.
- Keys are split 16 ways across the grid. `vote` undoes each split's offset, then takes the argmax.

A call whose inputs are the tensors the graph was captured on only replays the graph.

## The warm-up and the scorer's clock

Before each timed call, the scorer writes the draw into a fresh file-backed buffer, and that write falls inside its own clock. On this VM the write sometimes took about 2.6 ms instead of about 1 ms. A single slow call lifts a group's scorer's-clock mean above the method's event time, so the ranked time becomes the floored one.

The table counts calls whose scorer's clock ran more than 1 ms over their event time. The rows for earlier versions of this method come from development runs on the same VM:

| Source | Warm-up | Slow calls |
| --- | ---: | ---: |
| This method, kernels compiled one after another | about 2.3 s | 12 of 75, every run floored |
| This method, kernels compiled in parallel threads | 0.8–0.9 s | 4 of 90 |
| The submitted file: in parallel, NVRTC's disk cache off | 0.8–0.9 s | 1 of 45 |
| The current record | about 0.8 s | 3 of 60 |

The submitted file is built around this:
- Slow writes were most common after a long warm-up, so the nine kernels compile in parallel threads, one NVRTC program each.
- The two 10 × 10 inversions use a rolled loop, which keeps `small1`'s compile short. The hot 16-pivot panels keep the unrolled register version.
- NVRTC 13 keeps its own on-disk compile cache, writing two files per kernel. `--no-cache` turns it off, so the warm-up writes nothing.
- There is no Triton. While I was developing on Colab, a Triton compile in the warm-up made the timed write slow (2.6–2.8 ms instead of about 1 ms).

Some slow calls remain with every method, the record included.

## Files

- `submission.py`: the method, 20,134 bytes. Its CUDA strings are minified to fit the size limit, which is why the scorer prints a high-entropy review flag; they are code.
- `readable.py`: the same method before minifying, with comments. `python minify.py readable.py submission.py` regenerates `submission.py` byte for byte.
- `evidence/colab-a100/`: the three runs, the same-VM record run and a manifest.

## Credits

- **Metric:** @sigkillme0's LDA + QDA Fisher-information metric (#125), and @spartanhaden's Fisher-HKNN D3 record, whose learner math and constants are reused here. Both build on @islamborghini's kernel-PCG line.
- **Methods:** Parzen windows (Rosenblatt 1956; Parzen 1962); FlashAttention's online softmax (Dao et al. 2022); coupled Newton–Schulz iterations for matrix square roots (Higham 2008).
- Developed with Claude.

## Reproduce

From `mnist-a100/`:

```sh
python mnist.py submissions/parzen-fisher-d1-20261201/submission.py:parzen_d1 --difficulty 1
python run_modal.py submissions/parzen-fisher-d1-20261201/submission.py:parzen_d1 --difficulty 1 --runs 3
```
