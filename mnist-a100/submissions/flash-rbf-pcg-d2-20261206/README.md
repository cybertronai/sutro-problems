# Flash-RBF Fisher-PCG (Difficulty 2)

## Independent verification — 2026-12-07

Reviewed PR #152 at `6a9ae7543f531525fe0cb680c0b9510ae15d4f73`. The deployment source remains
unchanged: **20,282 bytes**, SHA-256
`610c7f11ded401052c7095746979a55b40ac37127a5fa9704e762c61e094a6e1`. The independent source review covers the embedded native
kernels, memory bounds, graph ownership, and exact regeneration from the readable
source. The scorer and official Modal runner remain unchanged.

The first fixed three-run group passed **3/3 score and 3/3 energy checks** on
Modal A100-80GB under Torch 2.12.0, with sandboxing enabled. Each run contains 11
fresh MNIST draws and four foreign-data calls; all 45 timed calls and all energy
windows are retained. There was no recipe tuning or replacement of failed runs.

| Run | MNIST correct | Gate margin (labels) | Ranked ms | mJ above idle |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 106,446/110,000 | +186 | 2.496963 | 86.345 |
| 2 | 106,559/110,000 | +299 | 2.296311 | 88.992 |
| 3 | 106,564/110,000 | +304 | 1.511905 | 85.355 |

The official median is **2.296311 ms** and **86.345 mJ per call above idle**.
The previously accepted reviewer median was 2.924269 ms, so this is
1.27× faster on the recorded official medians and establishes the
D2 time record. The previous result was measured in a separate
review group; this is not a new paired hardware comparison. Scorer-clock floors
and device variation remain part of these outcomes; no slow run was discarded.

The native review identified a bounded initialization limitation: `sd`, the seed-index
buffer, is outside `ws.zero_`. An unusually sparse class/bucket with fewer than three
available rows can retain a warm-up-derived index for an empty-centroid fallback.
These indices remain in bounds and refer to the current training rows; no previous
features, weights or query truth are retained. The fixed canonical draws passed,
but this is not a universal initialization or arbitrary-input robustness proof.

The author's Colab A100-40GB/Torch 2.14.1 results below remain a separate evidence
set. The reviewer reconstructed their three saved runs and comparator, but the
author's additional 24-split accuracy claims have no raw per-split archive here
and do not add independent qualification runs.

[Raw runs, canonical reconstruction, source/author audits, measurement plan and
stopped-app provenance](evidence/reviewer-20261207/README.md).

## Original author report

Zero-Triton NVRTC matrix-free RBF Fisher-PCG solver in a closed-form learned metric, captured in a single CUDA graph (`20,282` bytes).

## Method

1. **NVRTC Fisher metric**: fused `prep`, TF32 tensor-core `gram`, block-partitioned Gauss-Jordan `small1`, and `fisher` kernels compute the regularized LDA + QDA Fisher-information metric `U = (1 - w0 - w1) I + w0 F^{3/4} + w1 B` and Cholesky projection `L` (with Newton-Schulz matrix square roots in PyTorch).
2. **NVRTC compression**: `f1`/`f2` normalize the 60 projected coordinates and append the log-radius feature; one class-restricted Lloyd step (`ly1`/`cf`) plus a 1024-bin margin histogram (`mh`/`ht`/`cp`) split the 10,000 training rows into 4,096 exact hard rows and 240 weighted class centroids (`M = 4,336`).
3. **Exact FP32 FITC preconditioner**: `fp` builds the diagonal correction and `K_{MW}`/`D^{-1} K_{MW}` in exact FP32 (`allow_tf32 = False`) with clamped kernel exponents, then forms `M_2 = K_{MM} + K_{MW}^T D^{-1} K_{MW}` and `Q^T = L_2^{-1} (D^{-1} K_{MW})^T`.
4. **Matrix-free Flash-RBF PCG + fused argmax readout**: eliminates materializing the `4,336 x 4,336` kernel matrix `K_m` in HBM. A custom NVRTC tensor-core kernel (`fr`: 4 warps, two `m16n8k16` query tiles per warp, 3-stage `cp.async` pipelining, `ex2.approx.f16x2` RBF weights, split-K `S = 12` for matvecs across A100's 108 SMs) runs 5 preconditioned CG iterations plus an extrapolated 6th step directly against dynamic FP16-rescaled vectors, then fuses the `10,000 x 4,336` test kernel product and argmax into one final pass.

## Lineage and Credits

Builds directly on prior submissions in this repository:
- `@spartanhaden`: Fisher-Woodbury D2 architecture (`fisher-woodbury-d2-20261020`, `#136`) and Fisher-PCG D2/D3 lineage.
- `@brunosag` (`#148`): zero-Triton NVRTC D1 Parzen architecture (`prep`, `gram`, `small1`, `fisher`, single CUDA graph, and parallel `--no-cache` NVRTC compilation).
- `@sigkillme0` (`#125`): LDA + QDA Fisher-information metric, log-radius feature, class-restricted k-means compression, FITC preconditioner, and extrapolated PCG step.
- `@sjbaebae` and `@islamborghini`: kernel-PCG D2/D3 lineage.

## Reproducibility

`submission.py` is generated deterministically from `readable.py` via:

```bash
python3 minify.py readable.py submission.py
```

## Verification (Paired NVIDIA A100-SXM4-40GB, `torch 2.14.1+cu130`, Sandboxed + NVML)

All runs below executed directly via `python3 mnist.py <target> --difficulty 2 --json <path>` on the same Google Colab `NVIDIA A100-SXM4-40GB` VM with seccomp + uid-65534 sandboxing and NVML energy telemetry enabled (`"sandboxed": true`, `"problems": []`, `"energy.problems": []`). Raw JSON outputs and SHA-256 manifest live in `evidence/colab-a100/`. Official leaderboard placement remains subject to independent Modal A100-80GB reviewer verification (`run_modal.py`).

| Run | Method | Bytes | Ranked ms | MNIST ms/call | Sustained 20s ms/call | Energy (mJ/call) | MNIST Accuracy | Hold-out |
|---|---|---:|---:|---:|---:|---:|---:|---|
| Paired `#1` | `fisher-woodbury-d2-20261020` (`kc_d2`) | 17,238 | 2.864 | 2.864 | 2.424 | 331.792 | 96.88% (106,573/110k) | fashion 86.90% |
| Run 1 | `flash_pcg_d2` | 20,282 | 1.433 | 1.433 | 1.371 | 187.904 | 96.82% (106,500/110k) | fashion 87.15% |
| Run 2 | `flash_pcg_d2` | 20,282 | 1.434 | 1.434 | 1.382 | 185.716 | 96.93% (106,628/110k) | kmnist 95.36% |
| Run 3 | `flash_pcg_d2` | 20,282 | 1.405 | 1.405 | 1.371 | 193.672 | 96.95% (106,650/110k) | fashion 86.76% |

- **Median A100 speedup vs paired `#1`**: `2.00x` ranked (`2.864 -> 1.433 ms`), `1.77x` sustained (`2.424 -> 1.371 ms`), and `1.77x` lower energy (`331.792 -> 187.904 mJ/call`).
- **24-split A100 accuracy audit (264 draws)**: pooled error `3.114%` (`+315` labels/run margin below the `3.40%` D2 band), worst split `3.215%` (`106,463/110k`), worst draw `9,629/10k`, `24/24` splits pass.
- **Energy-window stability**: `10,551/10,551` back-to-back calls across Runs 1–3 passed (`3,447 / 3,585 / 3,519` calls, `96.72% / 96.86% / 96.95%` MNIST accuracy, min draw `9,634/10k`, zero misses).
