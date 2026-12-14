# MNIST-medium spatial grid review, December 13, 2026

Both entries passed on the authors’ draws and again on 11 new paired draws.
Each accuracy is the mean ± sample standard deviation over 11 fresh fits.
The submission tables retain the authors’ draws. The paired results below
are a separate check.

| Submission | Target error | Author draws, reproduced | New paired draws | Word-node hops per fit and prediction |
| --- | --- | ---: | ---: | ---: |
| [Cosine Fold 36](../cosine-fold36/README.md) by [lyjlcbhtq](https://github.com/cybertronai/sutro-problems/pull/163) | 8%, 12% | 102,122 / 110,000 (92.84% ± 0.28 pp) | 101,957 / 110,000 (92.69% ± 0.29 pp) | 101,734,046,132 |
| [Oculus 31](../oculus31/README.md) by [xgbtxy](https://github.com/cybertronai/sutro-problems/pull/164) | 5% | 105,615 / 110,000 (96.01% ± 0.25 pp) | 105,462 / 110,000 (95.87% ± 0.16 pp) | 80,426,436,178 |

Repricing [PCA-QDA](../medium-pca-qda-20260915/grid/grid-score.json) and Oculus 31
with the same [scorer](../grid-mlp-scoring-20260912/score.py) gives 56.96% fewer
hops and 57.66% fewer cycles for Oculus 31. These are serialized pitch-128
model costs. Neither new entry reports A100 measurements.

## Replay checks

- [Cosine Fold 36](cosine-fold36.json) matched all 110,000 predictions, raw
  source hashes, row IDs and labels. The resized FP32 images differed from the
  Windows hashes on all 11 draws. Changing the local BLAS kernel also changed
  image hashes. The exact Windows input tapes remain unverified. The bytecode
  counts, dynamic hub accesses, port traffic and feature cache reproduced the
  reported cost.
- [Oculus 31](oculus31.json) matched all 110,000 predictions and the separate
  9,631 / 10,000 holdout. The default macOS resize gave different pixel hashes.
  Accumulating the area filter in index order with FP32 rounding after each
  multiply-add reproduced all archived pixel hashes and predictions. The
  executed address trace matched all six grid cost components. The author
  reports freezing the learner locally before qualification.

For the [paired draws](paired.json), the two bytecode hashes and draw index
determine each seed. Both learners saw the same 10,000 training and 10,000
test images per draw. The training and test sets are disjoint within each draw.
All draws reuse the public MNIST pool, so examples can recur. Each fit ran
in a new process. The reviewer scored predictions after all fits completed.

## Reproduce

Follow both submission READMEs. From `mnist/submissions/oculus31` run
`python ../reviewer-20261213/verify_oculus.py "$RAW" out` for the exact
Oculus input check. Use an absolute path for `RAW` containing the two
official MNIST training gzip archives.

For the paired run, from the repository root with the default build paths,
use an empty temporary directory. The review used macOS x86-64, Apple Clang 21,
Python 3.13.11 and NumPy 2.5.4 with Accelerate.

```sh
work=$(mktemp -d)
cp mnist/submissions/cosine-fold36/work/cf36 mnist/submissions/cosine-fold36/work/cf36.bin "$work/"
cp mnist/submissions/oculus31/out/replay mnist/submissions/oculus31/out/run.bin "$work/"
python mnist/submissions/reviewer-20261213/paired.py . "$RAW" "$work"
```
