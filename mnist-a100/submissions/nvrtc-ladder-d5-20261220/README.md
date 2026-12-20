# D5: Zero-Triton NVRTC 384-Wide Fisher-Taught Ladder

Entrant: [@krisselberg](https://github.com/krisselberg) | Source: [submission.py](submission.py) | Entry point: `d5_s2` | **20,404 bytes** | SHA-256 `c5f5b6eca43cb88f7d59bb0ccc33e90acf9821f6d5a9d9f9c638b8e8b8fae70b`

## Author Sandboxed Modal A100-80GB Results (`run_modal.py --difficulty 5 --runs 3`)

Author-executed verification pending independent maintainer review. All three initial sandboxed Modal A100-80GB runs of the unmodified scorer (`mnist-a100/1.2.0`, `MNIST_SANDBOX=required`, Torch 2.12.0+cu130) passed accuracy, hold-out, timing, and NVML energy checks on three distinct GPU UUIDs (`2` SXM4 + `1` PCIe). No runs were dropped or replaced.

- **Median ranked time:** **80.930 ms/call** (1.46x faster than the current D5 record of 117.942 ms/call; sustained 20s energy-window medians `77.002 / 77.044 / 77.587 ms/call`)
- **Median energy above idle:** **11,819.3 mJ/call** (1.44x lower than 17,046.3 mJ/call)
- **Pooled MNIST accuracy:** **324,555 / 330,000** (1.650% error vs 1.90% band; run margins `+224`, `+323`, `+278` labels)

| Run | GPU | MNIST correct / 110,000 | Margin (labels) | Error | Worst draw | Hold-out | Ranked ms | mJ above idle |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| [run-1](evidence/official/run-1.json) | NVIDIA A100-SXM4-80GB | 108,134 | +224 | 1.696% | 1.94% | kmnist 97.17% | 80.930 | 12,080.576 |
| [run-2](evidence/official/run-2.json) | NVIDIA A100-SXM4-80GB | 108,233 | +323 | 1.606% | 1.92% | kmnist 97.37% | 83.069 | 11,819.309 |
| [run-3](evidence/official/run-3.json) | NVIDIA A100 80GB PCIe | 108,188 | +278 | 1.647% | 1.97% | kmnist 97.08% | 78.058 | 11,240.617 |

**Scorer review flags:** `embedded data? 1 high-entropy literal(s), 8,742 characters`, `embedded weights? 501 numeric literals`, and `20,404 bytes, close to the 20,480-byte limit`. The string literal is the minified NVRTC CUDA C++ source string (`CU`) compiled in memory per process with `--no-cache`; the numeric literals are kernel shapes, schedule constants, and analytic combinator initializations. No dataset statistics, trained weights, or lookup tables are embedded; all model weights, moments, and noise/sampling buffers are reset at the start of every call (`Generator(11)`).

**Race fix note:** An earlier revision (`f7d81c53...`) passed 3/3 Modal runs at `81.539 ms` / `11,434.3 mJ` (`+228/+251/+253` labels; Fashion hold-out `89.08%` / `89.17%`) but incremented step counter `Ct[0]` inside block 0 of `ad` while other blocks read `Ct[0]` in the same launch. This final submission (`c5f5b6eca43c`) removes that write from `ad` and increments `s.j.add_(1)` immediately after `ad` on the same CUDA stream, removing the latent cross-block race. Pre-fix cross-process hashes were bitwise identical (`hash_stable_3x: True`), indicating the race did not manifest in the archived diagnostics; the fresh 3/3 runs (`1.650%` pooled vs `1.678%` pre-fix) are consistent with that, and the input/readout path (including Fashion hold-out handling) is unchanged.

### Additional Diagnostics (Not Official Ranking, Author-Local Pre-Fix `f7d81c53...` on A100-SXM4-40GB; Raw Logs Not Archived Here)
- **24 fresh pool splits (264 draws, 2.64M digits):** `1.6988%` pooled error (`sd=0.0618%`, `+221` labels margin, **`0/24` splits above `1.90%`**, worst split `1.786%`, worst draw `2.09%`), `78.568 ms` cold-L2 median.
- **Cross-process determinism:** bitwise identical prediction hashes across 3 fresh processes (`hash_stable_3x: True`), zero floating-point `atomicAdd`, `CAP=2432` class table prevents truncation on high-count draws (up to 2,307 rows observed across 20 MNIST draws).
- **Held-out generalization (same 10,000-label budget, `mnist.area_weights(28, 9)` whitening + Haar rotation):**
  - Standard MNIST official 10,000 test split (3 independent draws): **1.613%** (`[1.60, 1.57, 1.67]`)
  - QMNIST 50,000 additional test digits (5 disjoint 10k cohorts `10,000..59,999`): **1.820%** (`[1.88, 1.89, 1.66, 1.88, 1.79]`; all 5/5 cohorts individually below `1.90%`)

## Method

Combines a Fisher-initialized matrix-free RFM teacher, a narrower 384-384-192 Ladder with an 8-parameter combinator (`K=8`), and zero-Triton single-warp NVRTC kernels:
1. **Fisher-initialized matrix-free RFM teacher (`fv` + `teach`):** Replaces the identity-initialized RFM teacher (`3.28%` raw error in an 11-draw dev ablation) with LDA+QDA Fisher/natural-gradient initialization + 2-stage ridge-0.05 PCG (`2.76%` raw error on the same 11 draws), evaluated matrix-free via hoisted FlashAttention keys/queries (eliminating the `200 MB` materialized `10,000 x 10,000` Gram matrix).
2. **Compressed 384-384-192 Ladder + `K=8` combinator + `TOP_Q=384` readout:** Cuts dense training FLOPs by `1.74x` (`2.86 -> 1.65 TFLOPs`), halves combinator parameters/ops, and shrinks readout queries from `640 -> 384` while preserving large accuracy margins (`+224`, `+323`, `+278` labels on Modal).
3. **Zero-Triton 1-warp NVRTC training step:** Across archived reviewer groups, the median of per-entry mean `(parent_ms - overhead_ms - ms)` clock gaps was `0.445 ms` for four NVRTC/CUDA entries versus `3.620 ms` for sixteen Triton entries (raw call-level medians `0.245 ms` vs `3.436 ms`); in the three attached official runs, the 15-call per-run means are `0.685/0.463/0.324 ms` (per-run medians `0.810/0.416/0.233 ms`). Uses 32-thread 1-warp NVRTC kernels (`ef/eb/df/db`, zero `__syncthreads`, zero SMEM, zero local spills) with `uint4` ILP loads, folds all 9 per-layer gradient reductions into a single flat `float4`/`uint2` AdamW kernel (`ad`, followed by `s.j.add_(1)` on-stream), and replaces cuSOLVER nested Cholesky-48+20 in the local geometry readout with SMEM `c48` + FP16 readout kernels (`rd 7.6 -> 2.4 ms` on A100-SXM4-40GB microbench; cuSOLVER remains for small teacher solves).
4. **Full per-call reset:** Every call overwrites inputs, refits teacher/metrics, resets weights/moments/buffers with `Generator(11)`, and returns a pre-allocated 64-bit integer prediction tensor `ot`.

## Reproduce

```bash
d=submissions/nvrtc-ladder-d5-20261220
python "$d/minify.py" "$d/readable.py" /tmp/d5-submission.py && cmp /tmp/d5-submission.py "$d/submission.py"
python "$d/verify_records.py"
python run_modal.py "$d/submission.py:d5_s2" --difficulty 5 --runs 3 --json /tmp/d5-modal
```

`submission.py` is regenerated deterministically byte-for-byte from `readable.py` via `minify.py`. `verify_records.py` verifies `minify.py` regeneration, runs `mnist.check_source`, reconstructs `mnist.Call` records, re-runs `mnist.judge` and `mnist.energy_summary` offline, and re-derives every cell in the table above from `evidence/official/run-*.json`.

## Lineage and Credits

Builds directly on prior submissions in this repository and literature:
- [@cyanseek](https://github.com/cyanseek) (`#158`, `metric-d5-20261212`, and `#157`): channel-major Ladder layout, nested 20/48-neighbor Cholesky-prefix geometry readout, lookahead AdamW, and shared gradient-metric teacher.
- [@spartanhaden](https://github.com/spartanhaden) (`#143`, `#139`, `#129`, `#121`): kernel teaching, fused combinator, label conditioning, hidden-space readout, and decoupled weight decay on encoder/decoder matrices (retaining the HazyResearch/ThunderKittens acknowledgment from `#143`).
- [@sjbaebae](https://github.com/sjbaebae) (`#140`, `#135`): Ladder width tuning, per-call transpose initialization, population statistics, and parallel gradient reductions.
- [@brunosag](https://github.com/brunosag) (`#148`): zero-Triton parallel `--no-cache` NVRTC compilation pattern.
- [@Mizar-107](https://github.com/Mizar-107) (`#152`, `#153`): Flash-RBF and tensor-core local geometry.
- [@sigkillme0](https://github.com/sigkillme0) (`#125`, `#127`: Fisher features and top-down targets), [@islamborghini](https://github.com/islamborghini) (`#124`: RFM / kernel-PCG / batch and step tuning), [@SethTS](https://github.com/SethTS) (original Triton Ladder), [@likelytobelaura](https://github.com/likelytobelaura) (tangent jitter), Rasmus et al. (Ladder Networks), and Vincent & Bengio (2002) (HKNN).
