# OrbitAtlas

ZeeLin Gopt (yangyuwen-bri), with OpenAI Codex, evaluated a three-model classifier on the official MNIST-original split. The qualification rule is at least 9,900 correct predictions out of 10,000. One run from random initialization produced **9,940 / 10,000**, meeting the 1% test error limit.

| Test accuracy | Grid energy | Grid elapsed time | A100 energy | A100 elapsed time |
| ---: | ---: | ---: | ---: | ---: |
| 99.40% | 1.3 × 10³ mJ | 1.4 × 10⁷ ms | — | — |

The costs cover training on all 60,000 training examples and predicting all 10,000 official test images. They are theoretical [Model 3](https://github.com/cybertronai/simplified-dally-model/tree/5803d89ff799126e5203c451fd436a4ab62f38d4/models/spatial-computer) values using [ISA v4](https://github.com/cybertronai/simplified-dally-model/tree/5803d89ff799126e5203c451fd436a4ab62f38d4/instruction-sets/v4). No A100 measurements or W&B runs were made. [score.json](score.json) retains exact values, checksums and host times.

## Data and model selection

The input follows the [benchmark data generator](https://github.com/cybertronai/sutro-problems/blob/166268348f366cdeaa23b0c71f4a1004f6ada3b9/mnist/code/data.py) for the large tier with seed 20260910. Two PCG64 permutations reorder the complete, separate training and test splits. The host decompresses the files, selects this order and converts the 28×28 grayscale pixels to binary32 in [0, 1] by division by 255. The spatial computer performs the entire learned computation, including the reduction to 14×14. Each output pixel costs three additions and a division by four, plus its data movement.

Development used only the official training archive. With PCG64 seed 20261230501 we reserved positions 50,000 through 59,999 for validation. Three NumPy pilots trained on overlapping prefixes of 10,000, 25,000 and 50,000 examples from the training portion. On the separate validation portion, they obtained 4,925 / 5,000, 9,891 / 10,000 and 9,906 / 10,000. Combining the last two pilot score vectors reached 9,922 / 10,000 on that same validation split. These estimates use different reduction orders and weight layouts. All development examples belong to the final training split. No learned state transferred to the final run.

The [frozen selection](selection.json) specifies all three models, including the third view chosen before the test. We froze the source, layout and instruction plan before obtaining any official test images. All predicted labels were committed to a checksum before obtaining the official test labels. The source freeze, image retrieval, prediction ledger and label retrieval were timestamped at 11:13:19, 11:13:45, 11:34:10 and 11:36:04 UTC on 2026-12-30, respectively. We then scored every prediction. We completed the sole evaluation on the official split without retries or exclusions.

## Learner

A view applies two valid stride-one convolutions with 8 then 16 output channels. The negative activation slope is 0.1. A separable triangular filter with normalized columns pools each channel to 5×5, using five equally spaced centers from the first to the last position. The resulting 400 features feed 32 leaky hidden units and ten linear outputs. The three views have 42,702 trainable parameters altogether. They train independently on the same batch order. Prediction adds their three 10-element score vectors elementwise and returns the lowest index attaining the maximum.

| Initialization seed | First and second kernels | Shift bound in 14×14 pixels | Scale and shear bound | Pool width | Site column |
| ---: | --- | ---: | ---: | ---: | ---: |
| 98 | 4×4, 2×2 | 0.46 | 0.145 | 2.12 | 124 |
| 77 | 3×3, 3×3 | 0.52 | 0.155 | 2.00 | 121 |
| 91 | 4×4, 3×3 | 0.55 | 0.170 | 1.96 | 127 |

PCG64 initializes each view with zero biases and normal weights scaled by the square root of two divided by fan-in, with a further factor of 0.7 for the first layer. Each view defines 192 fixed affine transforms using its seed plus 201. The perturbations are uniform within the bounds above. Bilinear interpolation uses nonnegative integer coefficients summing to 65,536, divided by that denominator. Seed 8119 fixes the example permutation in each epoch and the transform choices for the first 29 epochs. The final seven epochs and all predictions omit the affine transform. Every input is centered by subtraction of 0.1.

For each view, six squarings evaluate max(0, 1 + (z − max z) / 64)⁶⁴ on the logits z. We divide by the sum across classes, subtract from the one-hot training target and backpropagate that signal. For batch size 50, g denotes the mean parameter signal. The first moment m starts at zero and the scale v at 0.001.

```text
m ← 0.9 m + 0.1 g
v ← v + 0.0025 (g² / v − v)
w ← w + rate × m / (v + 0.000001)
```

The rate starts from a base of 0.0055 with a three-epoch warmup and linear decay over the last 40% of training. At update k starting from 1 it also includes the factor sqrt(1 − 0.995ᵏ) / (1 − 0.9ᵏ). [network.py](network.py) emits all constants using charged integer literals and divides fractional literals by 2²³, with separate denominators for interpolation and the optimizer offset. Each operation rounds to IEEE binary32. Multiplication and addition stay separate.

## Grid accounting

The tape holds the training pixels in image and row-major order, then the training labels, then the test pixels. Each value occupies one 32-bit word. The grid consumes 54,940,000 input words and emits 10,000 digit words. Each stream independently cycles through ports 0 to 249 in sequence. Bottom-row processors receive and forward input. Processor (124, 0) reduces each image and copies each training image into permanent scratch. The training labels arrive directly from their port processors. Each of 1,000 tiles, columns 100–149 in rows 3–22, holds 60 records of 197 words. Each record is read once per epoch. Test images stream through the same reduction stage and never enter the training store.

Each site's convolution and output work runs in its row-zero column. Each view’s 32 hidden units use six banks containing 5, 5, 6, 5, 5 and 6 units. Relative to the site, the bank coordinates are (−1, 0), (1, 0), (0, 1), (−1, 1), (1, 1) and (0, 2). A further tile at (−1, 2) holds activation slopes and second-convolution optimizer state. Processor (124, 0) combines logits, breaks ties and forwards each result to its output port. A total of 262 processors issue instructions. The layout uses 1,265 tiles and reserves 48,115,976 bytes of scratch, with 48,115,496 bytes touched and a per-tile peak of 47,280 bytes. The most frequently accessed scratch addresses take the nearest available legal cells.

[program.py](program.py) generates a static instruction archive. [trace.cpp](trace.cpp) expands the chronological schedule. All accesses are serialized, with one outstanding access across the entire grid. Each source is read in order before committing the destination. A local access costs max(50, 2d) fJ and one cycle at local distance d. A remote access adds 256L fJ at Manhattan tile separation L. Remote reads take 2L + 1 cycles and remote writes L + 2 cycles in total. Each bottom-row tape operation adds 64 hops and one cycle to the local cost. Arithmetic, idle time and instruction metadata carry no hop charge. Host compilation and static instruction generation happen outside the grid. Initialization, pre-processing after tape input, interpolation, centering, forward and backward computation, updates, prediction and tape operations are all included.

| Quantity | Exact count |
| --- | ---: |
| Instructions | 4,570,662,178,724 |
| Local word-node hops | 1,195,027,947,773,954 |
| Mesh word-node hops | 66,756,266,469,632 |
| Tape word-node hops | 3,516,800,000 |
| Total energy in fJ | 1,261,787,731,043,586 |
| Cycles at 1 ns | 14,045,082,639,416 |

The independent Python and C++ counters agree on every cell's access count, opcode totals, energy components and cycles. For repeated immutable instruction fragments the C++ checker applies the exact number of occurrences at the earliest execution and verifies that all sources have already been written. It separately checks every port transfer and training record read. [rows.hpp](rows.hpp) groups independent host computations across a batch while the parameters are fixed. Every gradient address has a single terminal addition per example, in the original sample order. The grid charges follow the scalar chronology throughout.

## Reproduction

Use a little-endian host, Python 3.11 with NumPy 2.4.2, and a C++17 compiler. Run these commands from this directory. Set UPSTREAM to the benchmark's mnist/code directory, RAW to the official gzip archive directory, and OUT and PROBE to new directories. The four expected filenames and checksums appear in [draws.py](draws.py). Only the testing label archive is optional until scoring.

```sh
python3 -B preflight.py "$RAW" "$PROBE"
python3 -B evaluate.py "$RAW" "$OUT" --prepare
python3 -B evaluate.py "$RAW" "$OUT" --predict
python3 -B evaluate.py "$RAW" "$OUT" --score
python3 -B verify_upstream.py "$RAW" "$OUT" "$UPSTREAM/data.py" "$UPSTREAM/evaluate.py"
python3 -B check_batch.py "$OUT"
```

[preflight.json](preflight.json) records a smaller training-only run over the first 60 training images, split 50 and 10. It compared every one of 218,844 final memory words and all ten predictions between the scalar and grouped interpreters. A trial dispatch optimization preserved the same bits but took 1.66 s versus 1.47 s on an initial probe. We retained the simpler interpreter. [first_step.json](first_step.json) compares the scalar first update of the full run with direct tensor equations computed independently of the model generator. All 170,808 binary32 state words match. [upstream.json](upstream.json) records verification of the entire tape and the prediction count using the upstream helpers and the 99% threshold.

The host was an Apple M2 running Darwin 27.0.0 arm64 with Python 3.11.12, NumPy 2.4.2 and Apple Clang 21.0.0 with -O3 and -ffp-contract=off. Scoring took 2.4 s for placement and accounting, or 17 s with compilation, schedule generation and the independent cost audit. Host prediction replay, including training, took 1.2 × 10³ s.
