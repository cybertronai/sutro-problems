# OrbitStack

OrbitStack meets the MNIST-medium 2% error target. The exact count is **107,971 / 110,000**, against a minimum of 107,800. The unrounded fraction determines qualification. The costs cover training from scratch and prediction on one full draw.

| Mean accuracy ± sample SD | Grid energy | Grid time | A100 energy | A100 time |
| --- | ---: | ---: | ---: | ---: |
| 98.15545% ± 0.17061 pp | 86 mJ | 1.1 × 10⁶ ms | — | — |

| Dataset seed | Correct | Total | Prior development images in training | Prior development images in test |
| ---: | ---: | ---: | ---: | ---: |
| 20261230401 | 9,812 | 10,000 | 1,372 | 1,367 |
| 20261230402 | 9,799 | 10,000 | 1,368 | 1,374 |
| 20261230403 | 9,821 | 10,000 | 1,341 | 1,332 |
| 20261230404 | 9,803 | 10,000 | 1,343 | 1,362 |
| 20261230405 | 9,815 | 10,000 | 1,376 | 1,347 |
| 20261230406 | 9,834 | 10,000 | 1,373 | 1,403 |
| 20261230407 | 9,779 | 10,000 | 1,321 | 1,378 |
| 20261230408 | 9,814 | 10,000 | 1,384 | 1,284 |
| 20261230409 | 9,830 | 10,000 | 1,392 | 1,354 |
| 20261230410 | 9,834 | 10,000 | 1,322 | 1,394 |
| 20261230411 | 9,830 | 10,000 | 1,285 | 1,369 |

## Experimental design

ZeeLin Gopt (yangyuwen-bri) developed OrbitStack with OpenAI Codex. We targeted the MNIST-medium 2% error band on the [pitch-128 spatial computer](https://github.com/cybertronai/simplified-dally-model/tree/5803d89ff799126e5203c451fd436a4ab62f38d4/models/spatial-computer) and [ISA v4](https://github.com/cybertronai/simplified-dally-model/tree/5803d89ff799126e5203c451fd436a4ab62f38d4/instruction-sets/v4). This extends our earlier [OrbitNet](https://github.com/cybertronai/sutro-problems/pull/171) generator, interpreter and costing code with a second convolution, five independent sets of parameters, distinct augmentations, joint prediction and a batched host interpreter.

We fixed the model, data seeds, source hashes, grid placement and schedule in [selection.json](selection.json) before starting formal runs. The original [SHA256SUMS](SHA256SUMS) records the eight files in that freeze. The formal schedule uses 11 new dataset seeds from 20261230401 through 20261230411. Each seed selects a fresh uniform permutation of the 60,000 MNIST training images. The first 10,000 form the training set and the next 10,000 form the test set. All indices are distinct within a draw. Every learner starts from its prescribed random initialization, with no transfer of state. Every draw contributes 10,000 predictions to the accuracy calculation. We retained all draws and checked every prediction digest before looking up their test labels for scoring.

The development pool of 8,119 images was the complement of the union of all test sets in our earlier 3% study. Each of three development splits used 5,600 training and 2,519 held-out images. Preliminary tests covered single and double convolutions, different widths, augmentations and combinations. The fixed configuration running actual grid instructions achieved 2,465, 2,469 and 2,468 correct. We retained no developed parameters. The formal draws sample from all 60,000 images without exclusion. Across those fresh draws, 7,033 development images recur among the 51,908 distinct test images, for 14,964 of 110,000 test positions. Images can recur across independent draws and the development pool. The per-draw overlap counts are disclosed below and checked by [verify_upstream.py](verify_upstream.py).

## Learner

The [benchmark data helper](https://github.com/cybertronai/sutro-problems/blob/166268348f366cdeaa23b0c71f4a1004f6ada3b9/mnist/code/data.py) defines the input scaling and area reduction from 28×28 to 9×9. Dataset creation happens on the host. Grid operations start at the tape boundary and cover all training and prediction, including initialization, interpolation, centering, backpropagation, parameter updates, comparisons and output.

Each of five networks has eight first-layer and sixteen second-layer filters. Both convolutions have unit stride and valid boundaries. Activation slopes are one above zero and 0.1 otherwise. After the second activation, separable normalized triangular pooling gives 4×4 values per channel. A 24-unit leaky hidden layer maps the resulting 256 components to ten linear outputs. Each network trains on its own normalized scores. At prediction, the grid sums all five logits for each digit. The lowest index wins ties. The models hold 36,522 trainable parameters in total.

| Weight seed | Kernel sizes | Affine shift | Shear and scale | Pool radius | Central column |
| ---: | --- | ---: | ---: | ---: | ---: |
| 91 | 3×3, 2×2 | 0.26 | 0.110 | 1.72 | 124 |
| 64 | 4×4, 2×2 | 0.32 | 0.160 | 1.65 | 121 |
| 77 | 3×3, 3×3 | 0.28 | 0.115 | 1.55 | 127 |
| 133 | 4×4, 2×2 | 0.30 | 0.135 | 1.41 | 118 |
| 84 | 3×3, 3×3 | 0.32 | 0.165 | 1.56 | 130 |

Weight initializers use PCG64, standard deviation √(2 / fan-in), an extra factor of 0.7 for the first layer and zero biases. Each view fixes 192 affine transformations using its weight seed plus 201. Uniform perturbations are bounded by the table values. The translation unit is a 9×9 pixel. Each sample uses four bilinear coefficients summing to 65,536. PCG64 seed 8119 fixes the training order for all 36 epochs and the transform indices for the first 29 epochs. The last seven epochs and inference use the original 9×9 input. All inputs are centered by subtracting 0.1.

For score z, each view computes max(0, 1 + (z − max z) / 64)⁶⁴ with six squarings and divides by the sum over digits. Its teaching signal is the one-hot label minus this normalized vector. For batch-mean signal g, the optimizer updates a signed first moment m, positive scale v and parameter w.

```text
m ← 0.9 m + 0.1 g
v ← v + 0.0025 (g² / v − v)
w ← w + rate × m / (v + 0.000001)
```

Batches contain 50 examples. The initial m is zero and v is 0.001. The base learning rate is 0.0075 with a three-epoch warmup, linear decay over the last 40% and a fixed per-step correction. [network.py](network.py) sets fractional constants using charged integer literals and division by 2²³, with separate divisors for interpolation and the optimizer offset. The grid uses 32-bit IEEE binary floating point, separate multiplication and addition, and no contraction.

## Placement and cost

The input ribbon contains 810,000 training pixels, 10,000 training labels and 810,000 test pixels, each a single word. The output ribbon carries 10,000 predicted digits. Both use column k mod 250 for word k. All tape accesses occur in row 0. Eighty storage tiles in columns 120–129 and rows 2–9 each cache 125 complete 82-word examples. Each training example is copied to P(124,0) on each epoch. Test images stream into that processor's input buffer.

Each view computes convolution, pooling, classification and loss in row 0 of its assigned column. Its three blocks of eight hidden units reside one tile left, right and above. Remote operands and copies, including access to the central image and label, are charged. P(124,0) combines the logits and routes the answer to the correct output column. The plan uses 255 issuing processors and 335 tiles with allocated scratch. It reserves 3,952,428 scratch bytes, of which 3,951,988 are accessed, with at most 41,000 bytes reserved on any one tile. The hottest words occupy the nearest legal locations, with ties resolved by address and coordinates.

[program.py](program.py) produces a static v4 archive. [trace.cpp](trace.cpp) expands its chronological schedule. The grid serializes all instructions, completing each source access in list order and then the destination. This leaves one pending access at a time across the grid. Local access takes one cycle. At tile separation L greater than zero, a remote read takes 2L + 1 cycles and a remote write L + 2. Each remote access adds 256L to the owner's local cost. Each local access costs max(50, 2d) fJ for local distance d. Each tape transfer adds 64 vertical hops and one cycle. No hardware parallelism is claimed. The Python and C++ counters agree on each address count, opcode count, energy component and complete cycle total.

| Quantity | Exact count per draw |
| --- | ---: |
| Instructions | 356,895,844,823 |
| Local word-node hops | 84,262,987,526,300 |
| Mesh word-node hops | 1,283,003,051,776 |
| Tape word-node hops | 104,960,000 |
| Total energy in fJ | 85,546,095,538,076 |
| Grid cycles at 1 ns | 1,064,351,065,433 |

The host uses [rows.hpp](rows.hpp) to evaluate independent examples grouped by batch when the parameters are fixed. It checks that each gradient is written once per example and can only be updated by a terminal addition. These additions preserve the original example order. The scalar grid schedule and charges are identical for all draws. On a development run of 50 training and 10 validation examples for 36 epochs, the scalar and batched interpreters returned identical 172,207-word final memories and identical predictions.

## Reproduction and checks

Use a little-endian machine, Python 3.11, NumPy 2.4.2 and a C++17 compiler. From this directory, set RAW to the location of the two official training archives and UPSTREAM to the pinned benchmark's mnist/code directory. Set OUT to a new output directory.

```sh
python3 -B evaluate.py "$RAW" "$OUT" --prepare
for draw in 1 2 3 4 5 6 7 8 9 10 11
do
  python3 -B evaluate.py "$RAW" "$OUT" --draw "$draw" || exit 1
done
python3 -B summarize.py "$RAW" "$OUT"
python3 -B verify_upstream.py "$RAW" "$OUT" "$UPSTREAM/data.py" "$UPSTREAM/evaluate.py"
python3 -B check_batch.py "$OUT"
```

The frozen [evaluate.py](evaluate.py) completed every draw. Its initial --score invocation archived the prediction ledger and reached the reporting stage, where a duplicate dataset_seeds keyword in the output dictionary raised a TypeError. The commands above use [summarize.py](summarize.py) for the final step. This separate reporter verifies the original ledger and takes dataset_seeds once from the checked bill. The frozen learner, schedule, 11 tapes, predictions and scoring criterion were unchanged. There were no repeated or excluded draws. [score.json](score.json) includes all seeds, tape hashes, prediction hashes, execution runtimes and exact grid totals. [upstream.json](upstream.json) confirms all eleven input tapes, overlaps and scores using the upstream helper functions. [first_steps.json](first_steps.json) records a separate check of the first training update. For each draw, [check_batch.py](check_batch.py) reconstructs the first batch with direct tensor equations that do not import the generator. The independent tensors and scalar instructions agree bit-for-bit on all 146,088 state words, covering every parameter, first moment, adaptive scale and cleared gradient.

The host was an Apple M2 running Darwin 27.0.0 arm64 with Python 3.11.12, NumPy 2.4.2 and Apple Clang 21.0.0 using -O3 and -ffp-contract=off. The host took 0.48 s for placement and scoring, or 4.4 s including compilation, trace generation and the independent cost audit. The sum of host replay times for all eleven datasets was 1142.3 s. Grid costs are theoretical. We made no A100 measurements and used no W&B runs.
