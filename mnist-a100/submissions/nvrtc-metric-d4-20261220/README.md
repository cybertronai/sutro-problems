# D4: Zero-Triton NVRTC Metric-Student Learner

Entrant: [@krisselberg](https://github.com/krisselberg) | Source: [submission.py](submission.py) | Entry point: `mega_d4` | **20,444 bytes** | SHA-256 `4f142af7faf27818ce80342204265493c7501a3c17e816fce782031864edd348`

## Author Sandboxed Modal A100-80GB Results (`run_modal.py --difficulty 4 --runs 3`)

Author-executed verification pending independent maintainer review. All three initial sandboxed Modal A100-80GB runs of the unmodified scorer (`mnist-a100/1.2.0`, `MNIST_SANDBOX=required`, Torch 2.12.0+cu130) passed accuracy, hold-out, timing, and NVML energy checks on three distinct `NVIDIA A100 80GB PCIe` GPU UUIDs. No runs were dropped or replaced.

- **Median ranked time:** **9.142 ms/call** (1.68x faster than the current D4 record of 15.342 ms/call; hardware note: all three runs landed on `A100 80GB PCIe`, whereas the reference record ran on `A100-SXM4-80GB`)
- **Median energy above idle:** **848.8 mJ/call** (1.61x lower than 1,366.6 mJ/call)
- **Pooled MNIST accuracy:** **322,763 / 330,000** (2.193% error vs 2.30% band; run margins `+156`, `+139`, `+58` labels)

| Run | GPU | MNIST correct / 110,000 | Margin (labels) | Error | Worst draw | Hold-out | Ranked ms | mJ above idle |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| [run-1](evidence/official/run-1.json) | NVIDIA A100 80GB PCIe | 107,626 | +156 | 2.158% | 2.44% | kmnist 96.61% | 9.142 | 863.754 |
| [run-2](evidence/official/run-2.json) | NVIDIA A100 80GB PCIe | 107,609 | +139 | 2.174% | 2.40% | kmnist 96.77% | 9.132 | 848.789 |
| [run-3](evidence/official/run-3.json) | NVIDIA A100 80GB PCIe | 107,528 | +58 | 2.247% | 2.41% | fashion 88.50% | 9.465 | 832.518 |

**Scorer review flags:** `embedded data? 3 high-entropy literal(s), 11,530 characters` and `20,444 bytes, close to the 20,480-byte limit`. The three string literals are the minified NVRTC CUDA C++ source strings (`HD`, `CF`, `CM`) compiled in memory per process with `--no-cache`. No dataset statistics, trained weights, or lookup tables are embedded; all mutable model buffers are overwritten and student weights/moments are reset per call with fixed deterministic initialization.

**Hardware and revision provenance:** Fresh-process CUDA-event medians were `8.541/8.584/8.629 ms`, and continuous 20 s energy-window medians were `8.481/8.527/8.510 ms` on the same boards (`1,579-1,674` calls per 20 s). On the immediately preceding revision (`1e20756f...`, before moving `of[10]` in `tp` to warp-private registers and moving `qr<2e4` in `nr` to guard only the store), three all-`A100-SXM4-80GB` Modal runs passed 3/3 at `11.151 ms` / `1,024.1 mJ` (`+156/+171/+166` labels, with 20 s energy-window medians `8.473/8.476/8.492 ms`, consistent with fresh-process clock ramping).

### Additional Diagnostics (Not Official Ranking, Author-Local Pre-Fix `a3e1d542...` on A100-SXM4-40GB; Raw Logs Not Archived Here)
- **24 fresh pool splits (264 draws, 2.64M digits):** `2.1587%` pooled error (`1/24` splits above `2.30%`, worst split `2.326%`, worst draw `2.58%`), `8.584 ms` cold-L2 median at 1410 MHz.
- **Cross-process determinism:** bitwise identical prediction hashes across 3 fresh processes (`hash_stable_3x: True`); subsequent fixes in `4f142af7faf2` additionally closed overflow-row `nb` reuse (`nb.copy_(AR(20000))`), removed the intra-warp shared-memory `of[10]` race in `tp`, and removed the early return before full-mask shuffles in `nr`.
- **Held-out generalization (same 10,000-label budget, `mnist.area_weights(28, 9)` whitening + Haar rotation):**
  - Standard MNIST official 10,000 test split (3 independent draws): **2.103%** (`[2.18, 2.12, 2.01]`)
  - QMNIST 50,000 additional test digits (5 disjoint 10k cohorts `10,000..59,999`): **2.276%** (`[2.44, 2.20, 2.11, 2.41, 2.22]`)

## Method

Preserves @cyanseek's shared-gradient-metric + two width-128 tangent-student learner (`#157`) while removing Triton entirely and replacing the hot kernels with parallel `--no-cache` NVRTC kernels inside a single CUDA graph:
1. **Zero-Triton runtime:** Across archived `mnist-a100` reviewer groups, the median of per-entry mean `(parent_ms - overhead_ms - ms)` clock gaps was `0.445 ms` for four NVRTC/CUDA entries versus `3.620 ms` for sixteen Triton entries (raw call-level medians `0.245 ms` vs `3.436 ms`); in the three attached official runs here, the 15-call per-run means are `0.704/0.509/0.608 ms` (per-run medians `0.479/0.282/0.327 ms`).
2. **Fused NVRTC primitives (zero floating-point `atomicAdd`):** `rk` (`cp.async` FP16 RBF tile), `nr` (register-only tensor-core top-8 neighbor search, `5.58x` vs PyTorch on A100-SXM4-40GB microbench, preceded by `nb` self-neighbor reset, full-warp shuffle convergence), `tc` (shared-memory integer-atomic histogram; integer atomics only, order-independent) + `tp` (warp-ballot 10-class table with per-lane register `of[10]` and 2,176 bounds clamp), `c64` (SMEM Cholesky-64 replacing cuSOLVER in the local affine readout, `1.72x` on A100-SXM4-40GB microbench; cuSOLVER remains for small teacher solves), and `mg` (64-block persistent 8-warp BF16 `mma.sync` student step with `155 KiB` SMEM, overlapped `cp.async` weight loads, deterministic partial reduction, and 1-pass `uint2` AdamW; requires `>= 64` SMs, satisfied on A100's 108 SMs).
3. **Full per-call reset:** Every call overwrites input buffers (the CUDA graph binds call-1's input tensor pointers and copies into them if subsequent calls pass different pointers, which is zero-copy under `mnist.py`'s reused worker tensors), refits teacher/metrics, resets weights/moments/neighbor buffers using deterministic initialization and fixed seeded probes (`Generator(99)`), and returns a pre-allocated 64-bit integer prediction tensor `o`.

## Reproduce

```bash
d=submissions/nvrtc-metric-d4-20261220
python "$d/minify.py" "$d/readable.py" /tmp/d4-submission.py && cmp /tmp/d4-submission.py "$d/submission.py"
python "$d/verify_records.py"
python run_modal.py "$d/submission.py:mega_d4" --difficulty 4 --runs 3 --json /tmp/d4-modal
```

`submission.py` is regenerated deterministically byte-for-byte from `readable.py` via `minify.py`. `verify_records.py` verifies `minify.py` regeneration, runs `mnist.check_source`, reconstructs `mnist.Call` records, re-runs `mnist.judge` and `mnist.energy_summary` offline, and re-derives every cell in the table above from `evidence/official/run-*.json`.

## Lineage and Credits

Builds directly on prior submissions in this repository and literature:
- [@cyanseek](https://github.com/cyanseek) (`#157`, `metric-d4-20261212`): shared gradient-outer-product teacher/student metrics, two width-128 centered-ReLU tangent students (130 steps), and Schur-complement local affine readout.
- [@spartanhaden](https://github.com/spartanhaden) (`#142`, `#138`, `#137`, `#136`, `#130`, `#121`): Fisher-PCG teacher, row walks, class-wise neighbors, and RFM/HKNN hybrid lineage.
- [@sjbaebae](https://github.com/sjbaebae) (`#140`): width-128 single-teacher design and split-four gradient updates.
- [@brunosag](https://github.com/brunosag) (`#148`): zero-Triton parallel `--no-cache` NVRTC single-CUDA-graph compilation pattern.
- [@Mizar-107](https://github.com/Mizar-107) (`#152`, `#153`): Flash-RBF and tensor-core local-hull geometry.
- [@sigkillme0](https://github.com/sigkillme0) (`#125`), [@islamborghini](https://github.com/islamborghini), [@likelytobelaura](https://github.com/likelytobelaura), modded-nanogpt (zero-init head), and Vincent & Bengio (2002) (HKNN).
