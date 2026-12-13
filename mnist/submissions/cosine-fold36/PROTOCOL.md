# Cosine Fold 36 · frozen procedure

This is the decision record for @lyjlcbhtq's **MNIST-medium** grid run.
Benchmark revision `c20dbcb7a7bb92850f6934361c5f30a85ebf0a64`.
[Pitch 128, ISA v4](https://github.com/cybertronai/simplified-dally-model/tree/5803d89ff799126e5203c451fd436a4ab62f38d4/models/spatial-computer).
No MNIST image, label or draw result was loaded for this experiment before
writing this protocol. Publish the learner before evaluating these draws.
Keep all attempts, including failures. No hyperparameter search on test labels.

## What counts

Primary question: can a single spatial program solve the **8%** band while
doing all learning from a cold start? Also report the **5%** stretch goal,
**12%** fallback and the two harder bands. Compare exact counts to the five
published inclusive limits, using all 110,000 predictions and the sample SD
of the eleven percentages. Only claim grid costs. No A100 or W&B run.

For draw i = 0 through 10, use the first eight bytes of SHA-256 of the ASCII
string `cosine-fold36/lyjlcbhtq/medium-v1/` followed by the unpadded base-10
i, interpreted as an unsigned big-endian integer. Use the official
`medium-error-targets-v1` generator (child 0 permutation of the 60k
training split, disjoint first and second 10k rows). Use the official
float32 divide-by-255, 9×9 area resize and clip. No learner RNG, carried
state, external features, extra examples or advance knowledge of classes
present. Freeze predictions and checksums for all eleven draws before
scoring any. Independently re-evaluate predictions with the upstream scorer.

## Learner

* Project each 9×9 image along rows then columns onto frequencies 0–5
  of the orthonormal DCT-II. Use symmetry about pixel 4. Quantize each
  basis coefficient to the nearest multiple of 1/32768. Multiply the
  resulting 36 coordinates by 16 / (6 + sum of the original 81 pixels).
  No learned projection. Retain the training features only until consumed.
* For each label, update all ten classes with a binary gate. If g is the
  gate and n the new count, a = g/max(1,n). With the old-mean residual v,
  add a v to the mean and (g − a) v vᵀ to the lower scatter triangle M.
* For each class use (31/32) M/max(1,n) + (1/32) sum(M)/10000 + I/256.
  Factor in place by unpivoted LDLᵀ. Score by the squared Mahalanobis
  distance plus sum log(256 Dᵢ) − 2 log(max(1,n)). Disqualify absent
  classes, break ties by lowest digit. The common log shift drops out.
* Use binary32, no fused operations. For log, reduce by powers of two in
  fixed steps 8,4,2,1. Approximate log of the remainder u by the odd series
  through degree 13 in (u−1)/(u+1), plus exponent × 11629080/16777216.

## Grid

Serialize at P(124,0), bottom-row word striping across 250 columns, one
float32 word per pixel, label and output, in the order training pixels,
training labels, test pixels. Each label is a digit exactly representable
as a float32. Charge setup, all input/output, remote transfers and both
branches of selects. Cache training features in the 30 neighboring tiles.
Place the most frequently accessed hub cells nearest its processor using
static instruction counts only. The footprint and cost must be independent
of data values. Report exact counts and the time to compute them.
