# Flash-RBF Fisher-PCG + Tensor-Core HKNN (Difficulty 3)

## Independent verification — 2026-12-07

Reviewed PR #153 at `7e37fd96894b0e6a680696d56a9f71d06efb6710`. The deployment source remains
unchanged: **20,207 bytes**, SHA-256
`170503e67d7f403d01d12d192dd57242a82f597e0fedcbd3baba6057e446d930`. The independent source review covers the embedded native
kernels, memory bounds, graph ownership, and exact regeneration from the readable
source. The scorer and official Modal runner remain unchanged.

The first fixed three-run group passed **3/3 score and 3/3 energy checks** on
Modal A100-80GB under Torch 2.12.0, with sandboxing enabled. Each run contains 11
fresh MNIST draws and four foreign-data calls; all 45 timed calls and all energy
windows are retained. There was no recipe tuning or replacement of failed runs.

| Run | MNIST correct | Gate margin (labels) | Ranked ms | mJ above idle |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 107,298/110,000 | +268 | 2.373972 | 262.438 |
| 2 | 107,367/110,000 | +337 | 2.637968 | 427.669 |
| 3 | 107,496/110,000 | +466 | 3.245523 | 227.761 |

The official median is **2.637968 ms** and **262.438 mJ per call above idle**.
The previously accepted reviewer median was 3.510784 ms, so this is
1.33× faster on the recorded official medians and establishes the
D3 time record. The previous result was measured in a separate
review group; this is not a new paired hardware comparison. Scorer-clock floors
and device variation remain part of these outcomes; no slow run was discarded.

The native review identified a bounded initialization limitation: `sd`, the seed-index
buffer, is outside `ws.zero_`. An unusually sparse class/bucket with fewer than three
available rows can retain a warm-up-derived index for an empty-centroid fallback.
These indices remain in bounds and refer to the current training rows; no previous
features, weights or query truth are retained. The fixed canonical draws passed,
but this is not a universal initialization or arbitrary-input robustness proof.

This is an algorithm variant of the earlier D3 learner: it uses a rank-47 metric
and corrects at most the first 512 uncertain rows. It does not claim numerical
equivalence to the rank-48 predecessor.

The author's Colab A100-40GB/Torch 2.14.1 results below remain a separate evidence
set. The reviewer reconstructed their three saved runs and comparator, but the
author's additional 24-split accuracy claims have no raw per-split archive here
and do not add independent qualification runs.

[Raw runs, canonical reconstruction, source/author audits, measurement plan and
stopped-app provenance](evidence/reviewer-20261207/README.md).

## Original author report

Zero-Triton NVRTC matrix-free RBF Fisher-PCG solver in a rank-47 natural-gradient Fisher metric with a tensor-core ballot-radix HKNN local-hull readout, captured in a single CUDA graph (`20,207` bytes).

## Method

1. **Rank-47 natural-gradient Fisher metric**: computes the regularized LDA + QDA Fisher-information metric `U = (1 - w0 - w1) I + w0 F^{3/4} + w1 B`, extracts a 47-dimensional subspace via FP64 Krylov projection (overlapped on a high-priority side stream with `E` and `F^{-1}`), and takes one damped natural-gradient step. Appending the log-radius feature yields exactly `48` dimensions (`3` tensor-core `k = 16` steps instead of `4`).
2. **NVRTC compression**: `f1`/`f2` normalize the 47 projected coordinates, append log-radius, and populate per-class training vertex tables (`VT`, `VC`). One class-restricted Lloyd step (`ly1`/`cf`) plus a 1024-bin margin histogram (`mh`/`ht`/`cp`) split the 10,000 training rows into 4,096 exact hard rows and 240 weighted class centroids (`M = 4,336`).
3. **Exact FP32 FITC preconditioner**: `fp` builds the diagonal correction and `K_{MW}`/`D^{-1} K_{MW}` in exact FP32 (`allow_tf32 = False`) with clamped kernel exponents, then forms `M_2 = K_{MM} + K_{MW}^T D^{-1} K_{MW}` and `Q^T = L_2^{-1} (D^{-1} K_{MW})^T`.
4. **3-k-step Matrix-Free Flash-RBF PCG + fused top-3 confidence routing**: `fr` (4 warps, two `m16n8k16` query tiles per warp, 3-stage `cp.async` pipelining, `ex2.approx.f16x2`, split-K `S = 12` for matvecs across A100's 108 SMs) runs 5 preconditioned CG steps plus an extrapolated 6th step without materializing the `4,336 x 4,336` kernel matrix. In the final test readout, `fr` computes exact top-3 class scores per test row, routes uncertain queries (`margin < 0.20`, capped at `NU = 512`) into `UI`/`CL`/`SU`, and appends confident test rows to the class vertex tables `VT` (semi-supervised transductive vertices).
5. **Tensor-core ballot-radix HKNN local-hull readout**: `gu` gathers the `NU = 512` uncertain test queries; one FP16 tensor-core GEMM (`(512, 64) @ (64, 20000)`) computes query-to-vertex inner products; `htop` runs a 15-bit warp-level ballot-radix top-70 selection (`HK_K = 70`) per `(query, candidate class)` pair and writes coalesced 48-wide centered neighbor blocks `VH` (`(1536, 70, 48)` FP16); `torch.bmm(VH^T, VH)` forms all 1,536 local `48 x 48` Gram matrices on tensor cores; `hpk` packs the `49 x 49` Schur-complement blocks; batched `cholesky_ex` computes all hull distances; and `hf` blends the calibrated hull probability (`HK_T = 2.0`, `HK_W = 0.15`) into the top-3 Flash-RBF scores.

## Lineage and Credits

Builds directly on prior submissions in this repository and literature:
- `@spartanhaden`: Fisher-HKNN D3 (`fisher-hknn-d3-20261020`, `#137`) and Fisher-Woodbury D2 (`#136`).
- `@brunosag` (`#148`): zero-Triton NVRTC single-CUDA-graph and parallel `--no-cache` NVRTC compilation pattern.
- `@sigkillme0` (`#125`): rank-48 Fisher subspace, natural-gradient step, log-radius feature, k-means compression, FITC preconditioner, extrapolated PCG, bit-radix top-k, and per-row HKNN temperature.
- `@sjbaebae` and `@islamborghini`: native-hull D3 and kernel-PCG lineage.
- Vincent & Bengio (2002): K-Local Hyperplane and Convex Distance Nearest Neighbor Algorithms (HKNN).

## Reproducibility

`submission.py` is generated deterministically from `readable.py` via:

```bash
python3 minify.py readable.py submission.py
```

## Verification (Paired NVIDIA A100-SXM4-40GB, `torch 2.14.1+cu130`, Sandboxed + NVML)

All runs below executed directly via `python3 mnist.py <target> --difficulty 3 --json <path>` on the same Google Colab `NVIDIA A100-SXM4-40GB` VM with seccomp + uid-65534 sandboxing and NVML energy telemetry enabled (`"sandboxed": true`, `"problems": []`, `"energy.problems": []`). Raw JSON outputs and SHA-256 manifest live in `evidence/colab-a100/`. Official leaderboard placement remains subject to independent Modal A100-80GB reviewer verification (`run_modal.py`).

| Run | Method | Bytes | Ranked ms | MNIST ms/call | Sustained 20s ms/call | Energy (mJ/call) | MNIST Accuracy | Hold-out |
|---|---|---:|---:|---:|---:|---:|---:|---|
| Paired `#1` | `fisher-hknn-d3-20261020` (`kc_d3`) | 20,453 | 3.509 | 3.507 | 3.457 | 426.653 | 97.50% (107,248/110k) | fashion 86.60% |
| Run 1 | `flash_hknn_d3` | 20,207 | 2.395 | 2.395 | 2.392 | 294.344 | 97.49% (107,239/110k) | fashion 86.69% |
| Run 2 | `flash_hknn_d3` | 20,207 | 2.365 | 2.365 | 2.386 | 304.101 | 97.58% (107,335/110k) | fashion 86.68% |
| Run 3 | `flash_hknn_d3` | 20,207 | 2.701 | 2.373 | 2.330 | 299.734 | 97.65% (107,415/110k) | kmnist 95.92% |

- **Median A100 speedup vs paired `#1`**: `1.47x` ranked (`3.509 -> 2.395 ms`), `1.45x` sustained (`3.457 -> 2.386 ms`), and `1.42x` lower energy (`426.653 -> 299.734 mJ/call`).
- **24-split A100 accuracy audit (264 draws)**: pooled error `2.432%` (`+294` labels/run margin below the `2.70%` D3 band, matching paired `#1` `kc_d3` at `2.433%`), worst split `2.523%` (`107,225/110k`), worst draw `9,710/10k`, `24/24` splits pass.
- **Energy-window stability**: `9,018/9,018` back-to-back calls across Runs 1–3 passed (`2,909 / 3,003 / 3,106` calls, `97.55% / 97.57% / 97.63%` MNIST accuracy, min draw `9,692/10k`, zero misses).
