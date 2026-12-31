# OrbitNet

ZeeLin Gopt (yangyuwen-bri) developed OrbitNet with OpenAI Codex. It targets the MNIST-medium 3% mean error band on the [pitch-128 spatial computer](https://github.com/cybertronai/simplified-dally-model/tree/5803d89ff799126e5203c451fd436a4ab62f38d4/models/spatial-computer) using [ISA v4](https://github.com/cybertronai/simplified-dally-model/tree/5803d89ff799126e5203c451fd436a4ab62f38d4/instruction-sets/v4). Model quantities below cover a new training run and all predictions on a single draw.

| Correct / total | Mean accuracy ± sample SD | Grid energy | Grid time | A100 energy | A100 time |
| --- | --- | --- | --- | --- | --- |
| 107,276 / 110,000 | 97.52% ± 0.14 pp | 5.3 mJ | 6.8 × 10⁴ ms | — | — |

The qualification rule requires 106,700 correct predictions before rounding. [score.json](score.json) retains exact values, checksums, per-draw results and host timings. Grid energy and time are theoretical. No A100 measurement or W&B run was made.

## Data and selection

The [benchmark revision](https://github.com/cybertronai/sutro-problems/tree/166268348f366cdeaa23b0c71f4a1004f6ada3b9/mnist) specifies profile `medium-error-targets-v1`. For each of eleven seeds from 20261230301 through 20261230311, PCG64 uses the first child of `SeedSequence(seed).spawn(2)` to permute the original 60,000 training rows. Indices 0–9,999 train the model and 10,000–19,999 test it. We reproduce the profile's binary32 normalization, area pooling to 9×9 and endpoint clipping.

Before fitting, we reserved the union of the planned test indices. The 8,119 examples outside that union formed the development pool. In three development runs, 5,600 examples trained the network and 2,519 measured its accuracy. Between 1,592 and 1,680 development examples occur in each formal training set. Zero occur in any formal test set. Across independently drawn datasets 44,495 rows appear in both roles on different draws. Within every draw the training and test sets are disjoint. Each draw starts with the same fixed initialization and no learned state. The score script looks up test labels after all eleven predictions have been written.

[selection.json](selection.json) gives the frozen sources, schedule, development splits and selection record. [overlap.json](overlap.json) contains the counts by draw. The development search considered random convolution features, ridge regression, kernels and trainable networks. The scalar v4 implementation achieved 2,440, 2,448 and 2,444 correct out of 2,519 on the development splits. The first frozen schedule completed all eleven formal draws. Every draw is included.

## Learning procedure

OrbitNet learns 16 shared 4×4 filters with a 6×6 valid output per channel. A leaky activation and a separable, normalized triangular pooling operator reduce each channel to 4×4. The resulting 256 values feed a 24-unit leaky hidden layer and ten linear outputs. The larger score wins, with the lowest digit breaking ties.

Weights start from a Gaussian with standard deviation √(2 / fan-in), multiplied by 0.7 in the convolution. Biases start at zero. There are 6,690 trainable scalars. PCG64 seed 44 initializes the weights. Seed 44001 fixes the permutation and transform choices for all 24 epochs. Seed 44002 defines 192 affine transforms. Each of the first 20 epochs selects a transform independently per example. Bilinear interpolation uses four nonnegative integer coefficients summing to 65,536. The final four epochs and prediction use unwarped pixels. Every input is centered by subtracting approximately 0.1.

The activation's negative slope is approximately 0.08. For logits z, the update normalizes the vector max(0, 1 + (z − max z) / 64)⁶⁴ using six squarings and a sum. The teaching signal is one-hot label minus the normalized vector. Parameter derivatives use batches of 50, without momentum from prior draws. For mean gradient g, first moment m and positive adaptive scale v, the update is

```text
m ← 0.9 m + 0.1 g
v ← v + 0.0025 (g² / v − v)
w ← w + rate × m / (v + 0.000001)
```

Here m starts at zero and v at approximately 0.001. The base rate 0.011 warms up over three epochs, decays linearly during the final 40% and includes a predetermined bias correction per batch. Schedule constants are fixed before reading any data. Fractional constants use charged integer literals followed by division by 2²³, or a direct reciprocal for the small denominator offset. Pixel augmentation uses its own divisor of 65,536. Every arithmetic operation rounds to IEEE binary32 with contraction disabled. The host compiles fixed initializers, addresses and instruction schedules. The grid executes all data-dependent interpolation, learning and inference, including every parameter initialization, normalization, copy, comparison, gradient reset and final output.

## Placement and schedule

Input is one word per item in this order, 810,000 training pixels, 10,000 training labels and 810,000 test pixels. Output is 10,000 predicted labels. All labels are exact integer values in binary32 words. Both tapes use default word striping across 250 ports, k mod 250. All tape transfers use row 0. Training examples occupy 80 storage tiles in columns 120 through 129 and rows 2 through 9, with 125 complete 82-word examples per tile. Each example is copied to the central processor for each epoch. Test pixels stream through the bottom ports into the central input buffer.

The central tile P(124,0) handles the convolution, pooling, output and error computation. Three hidden blocks with eight units each reside at P(123,0), P(125,0) and P(124,1). All hidden inputs, outputs and partial derivatives crossing tiles incur mesh traffic. There are 251 issuing processors, 331 tiles with scratch space, 3,402,548 reserved scratch bytes and at most 41,000 scratch bytes on a tile. Placement is fixed and injective. Within each tile, higher-access addresses occupy the closest legal cells with ties resolved by address and then coordinates.

[network.py](network.py) builds straight-line v4 fragments. [program.py](program.py) fixes placement and the schedule archive. [trace.cpp](trace.cpp) expands that archive in chronological order. All dynamic instructions are globally serialized. Sources complete in listed order before the destination, with one access pending at a time across the entire grid. Each new instruction starts upon completion of the previous instruction, leaving no competing tape or mesh traffic. A local access takes one cycle. At mesh distance L > 0, a read costs 2L + 1 cycles and a write L + 2 cycles. A bottom tape access takes two cycles. The schedule deliberately sacrifices elapsed time for a simple auditable bill.

| Charge | Word-node hops |
| --- | ---: |
| Local scratch, including tape operands | 5,178,379,823,606 |
| Remote requests, responses and writes | 170,123,886,592 |
| Vertical path for bottom ports | 104,960,000 |
| Total | 5,348,608,670,198 |

Each of 44,195,133,228 reads and 23,021,458,639 writes incurs max(50, 2d) local hops for local Manhattan distance d. The 407,760,000 remote reads and 13,636,720 remote writes additionally cost 256L each. Every `select` reads all three operands. The 1,630,000 receives and 10,000 sends each add 64 vertical hops. Total energy is 5,348,608,670,198 fJ. The 23,021,468,639 instructions take 68,441,935,019 cycles at 1 ns per cycle. All eleven runs use identical traces, placements and theoretical costs.

## Reproduction

Use a little-endian host with Python 3.11, NumPy 2.4.2 and a C++17 compiler. From this directory, set RAW to the directory with the two official training IDX gzip files and UPSTREAM to the pinned benchmark's mnist/code directory. Set OUT to a new output directory.

```sh
python3 -B evaluate.py "$RAW" "$OUT"
python3 -B verify_upstream.py "$RAW" "$OUT" "$UPSTREAM/data.py" "$UPSTREAM/evaluate.py"
python3 -B check_batch.py "$OUT"
```

[verify_upstream.py](verify_upstream.py) checks the draw schedule, source hashes, all tape bytes, per-draw counts and the unrounded threshold using the upstream helpers. [upstream.json](upstream.json) records those checks. [check_batch.py](check_batch.py) records [state hashes](first_steps.json) and evaluates the first update independently with direct tensor equations and compares all 26,760 state words for each draw bit for bit. During development the independent check reversed two sampled coefficients for one affine coordinate. Correcting the check resolved the discrepancy on all three development splits. The frozen learning code was unchanged. The Python counter and the C++ bill independently agree on every per-address access count, opcode count, mesh charge and cycle total. The C++ audit checks placement and reads before writes. Repeated straight-line fragments are charged by exact schedule multiplicity. The scalar interpreter executes each instruction individually.

The host was an Apple M2, Darwin 27.0.0 arm64, Python 3.11.12, NumPy 2.4.2 and Apple Clang 21.0.0. The host took 0.26 s to compute placement and score the fixed trace. Including compilation, trace generation and the independent wire audit took 1.6 s. Host setup, building the trace, running the two counters and all eleven scalar replays took 770 s in total. Host array preparation implements the benchmark's dataset generation and is excluded from the grid score. The grid begins with the resulting 9×9 pixels and training labels. Full host timings, including all scalar replays, are retained in the score file.
