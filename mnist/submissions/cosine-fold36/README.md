# Cosine Fold 36

A spatial-computer result for **MNIST-medium, 8% error target**. The program
learns and predicts on all 20,000 images in a draw, including the cost of
receiving every input, storing features until labels arrive, fitting the
model and sending every prediction.

| Quantity | Result per draw |
| --- | ---: |
| Accuracy across 11 fresh fits | **92.84% ± 0.28 pp** |
| Pitch-128 grid energy | **0.10 mJ** |
| Pitch-128 grid elapsed time | **1.0 × 10³ ms** |
| Host time to score | 0.27 s |
| Peak allocated scratch | 1,470,492 bytes |
| A100 energy / runtime | — / — |
| W&B | — |

The cost is a theoretical grid score. There was no GPU run or NVML
measurement. A globally serialized schedule makes this a reproducible
baseline. It leaves the machine's parallelism unused.

**Contributor** · [@lyjlcbhtq](https://github.com/lyjlcbhtq). OpenAI Codex
handled design, implementation, experiments and writing for the participant.

## Accuracy and integrity

[The procedure and seed rule](PROTOCOL.md) were
[committed](https://github.com/lyjlcbhtq/sutro-problems/commit/d40238004754c1d8ba0ee44e6e169cec693c202e)
before data access for this experiment. The
[interpreter and learner](https://github.com/lyjlcbhtq/sutro-problems/commit/0c4e3a0644564c20ec30eb3894700d3c96d97435)
were published before fetching MNIST. The
[eleven prediction archives](https://github.com/lyjlcbhtq/sutro-problems/commit/89b42c7c58ea27b828573a8051703b540723f784)
were committed and verified on GitHub before computing any test score.
The datasets are public. These commits document the procedure and order.
No external blind evaluation was performed.

The exact count is **102,122 / 110,000**. This clears the 8% band by
922 correct predictions. It also clears 12% and misses the 5% stretch
goal by 2,378. It misses 2% and 3%. The exact mean is
92.83818181818182% with sample SD 0.28024340070082665 pp (ddof = 1).
All draws are included. No failed or discarded benchmark trials.

| Draw | Dataset seed (decimal) | Correct | Prediction SHA-256 prefix |
| ---: | ---: | ---: | --- |
| 00 | 1686067542687646627 | 9,329 / 10,000 | [`c427bac8ec29`](results/draw-00.npz) |
| 01 | 1130670847559288782 | 9,303 / 10,000 | [`17dbc14c8337`](results/draw-01.npz) |
| 02 | 17044871376206659640 | 9,285 / 10,000 | [`733f29bb4a05`](results/draw-02.npz) |
| 03 | 14572842242526215490 | 9,290 / 10,000 | [`7ab7a984d9df`](results/draw-03.npz) |
| 04 | 11835956880858711797 | 9,272 / 10,000 | [`22115cdc976f`](results/draw-04.npz) |
| 05 | 8264825409930598302 | 9,261 / 10,000 | [`0e9cbb59f42b`](results/draw-05.npz) |
| 06 | 2522557100203874753 | 9,291 / 10,000 | [`c2b119300909`](results/draw-06.npz) |
| 07 | 1999632634840600940 | 9,262 / 10,000 | [`8c1f7845eeaf`](results/draw-07.npz) |
| 08 | 6320745552694046476 | 9,284 / 10,000 | [`e285de015654`](results/draw-08.npz) |
| 09 | 5876944522926528947 | 9,228 / 10,000 | [`bee240d0d70d`](results/draw-09.npz) |
| 10 | 9808604826234424331 | 9,317 / 10,000 | [`ffbebfa62910`](results/draw-10.npz) |

Use [manifest.json](results/manifest.json) for full SHA-256s of the source
archives, row IDs, inputs, executable, bytecode and predictions.
[accuracy.json](results/accuracy.json) includes the held-out label hashes
and exact thresholds. The fourth column shows the hash of the little-endian int64 vector. Each file has a single `predictions` key.

The pinned [benchmark](https://github.com/cybertronai/sutro-problems/tree/c20dbcb7a7bb92850f6934361c5f30a85ebf0a64/mnist)
uses `medium-error-targets-v1`. Draws are independently sampled and can
overlap one another. Within a draw, child zero of the official PCG64
permutation supplies disjoint slices 0:10000 and 10000:20000 of the
60,000 training images. Divide by 255, area average and clip via the
upstream float32 code. Dataset preparation is outside the grid score.
The host reads the shared label archive and selects only training indices
when writing the tape. Each fit starts in a new process with the same
fixed code and no learned state. The learner has no seed. It never reads
held-out labels, file names identifying examples, or model weights.

## Why fold the image?

Labels arrive after all training pixels. Instead of parking 810,000
pixel words or revisiting examples, the hub stores 360,000 projected
words. A fixed, separable DCT-II keeps frequencies 0 through 5 along
each axis. Pairing reflected samples lets even and odd frequencies
reuse sums and differences. DC reuses the row sums for contrast
normalization. Every basis entry is a statically generated integer
divided by 32,768. The tape-to-feature path, including materializing
constants, runs on the grid.

For every label, a binary gate updates ten class counts, means and lower
scatter triangles. With gate g, new count n and old-mean residual v,
the mean increment is a v and the scatter increment is (g − a) v vᵀ,
where a = g / max(1,n). Inactive classes pay for all instructions.
The covariance combines 31/32 of the class population covariance,
1/32 of pooled within-class scatter divided by 10,000, and I/256.

An in-place LDLᵀ factorization permits scoring by forward substitution
without forming an inverse. For t = L⁻¹(z − μ), minimize
Σ(tᵢ²/Dᵢ + log(256 Dᵢ)) − 2 log(max(1,n)).
The factor 256 shifts all scores equally. Empty classes are masked and
ties favor the lower digit. The [generator](program.py) implements log
with four fixed range-reduction steps and an odd series through degree
13. There are no transcendental, square-root or fused instructions in the
trace. Each arithmetic result rounds to IEEE binary32. Comparisons produce
0 or 1. All input pixels, input labels and output digits occupy one
binary32 word apiece. The submission files convert integer-valued outputs
to the benchmark's int64 format after the tape.

## Placement and serial trace

[Model 3, pitch 128](https://github.com/cybertronai/simplified-dally-model/tree/5803d89ff799126e5203c451fd436a4ab62f38d4/models/spatial-computer)
and [ISA v4](https://github.com/cybertronai/simplified-dally-model/tree/5803d89ff799126e5203c451fd436a4ab62f38d4/instruction-sets/v4).
The [interpreter](cf36.c) executes the same blocks that [grid.py](grid.py)
scores. All loop counts and operand addresses are independent of data.
No value moves via scheduling metadata.

- All 250 active processors are on row 0. On tile i, global address
  12,288 i + s maps to the zero-based s-th legal (d,u,v) in lexicographic
  order, where d = |u − 64| + |v − 63|. Exclude the central 64×64 square.
  Slot 0 is reserved for local tape transfer on every tile.
- On P(124,0), the 7,373 other words occupy slots 1 through 7,373 in
  descending static frequency, then ascending generated ID. Count both
  inputs to a repeated-source operation and all three inputs to select.
  The hub uses 29,496 bytes including slot 0.
- Training feature j of row r goes on tile
  `124 + (1 if r % 2 else -1) * (1 + (r % 30) // 2)` at slot
  `1 + (r // 30) * 36 + j`. Each such address is used for one write
  then one read. The busiest allocation is 48,100 bytes of 49,152.
  The peak counts all 250 transfer slots, all features and all hub
  temporaries even when their lifetimes do not coincide.
- Tape order is train images in C order, train labels, then test images.
  Global input word k enters at port k mod 250. The owning tile executes
  recv to slot 0 then copy from that slot to the hub destination. For
  output digit k the hub copies the winner into slot 0 on tile k mod 250,
  which executes send. Input and output counters begin independently at 0.

Complete every operation before starting the next. For each instruction,
finish all source reads in operand order before writing. Honor delivery
of remote writes. Execute setup once, then receive 81 pixels, project
and copy 36 features out per training row. For each label receive one
word, retrieve the corresponding features and execute learn. Both feature
copies issue at the hub. Execute fit once. Receive 81 pixels, project,
classify and transfer the result to output for each test row. This
global order induces each processor's trace and precludes contention.
For remote traffic the only path is horizontal to the owner, reversed
for a read reply.

## Accounting

Per [exact counts](results/grid.json), 309,371,802 instructions make
613,333,186 physical reads and 309,361,802 writes. Within each local
access a word travels d hops in each direction. All d ≥ 32, so the
50 fJ floor never binds. A remote access adds two 128-node words per
link. Its full latency is 2L + 1 cycles for a read or L + 2 for a
write. Each bottom tape instruction adds one 64-node link and one cycle
to its local access. Host code generation, interpreter bookkeeping and
storage beyond the modeled ports are excluded.

| Traffic | Word-node hops |
| --- | ---: |
| 918,694,988 hub accesses excluding slot 0 | 73,599,564,772 |
| Local slot 0 transfers | 209,920,000 |
| Local feature storage | 105,962,960 |
| Bottom links (1,630,000 in, 10,000 out) | 104,960,000 |
| Mesh for input and output copies | 26,240,000,000 |
| Mesh for feature copies | 1,473,638,400 |
| **Total** | **101,734,046,132** |

At 1 fJ per word-node hop the total equals 101,734,046,132 fJ.
Starting with 922,694,988 local cycles, add 1,640,000 bottom-link
cycles, 102,500,000 input/output mesh link distances, 1,993,440 extra
cycles for the second packet of nonlocal writes and 3 × 2,878,200
feature link distances. This yields **1,037,463,028 cycles** at 1 ns.

The first full draw additionally increments an independent counter for
each executed hub operand. Its physical-slot vector matches the static
score byte for byte by SHA-256. The synthetic check covers empty classes,
blank inputs, tie order and a second implementation using dense float64
bases, exact logs and linear solves (0 disagreements in 10,000 synthetic
predictions here). The benchmark score always uses the v4 interpreter.

## Reproduction

From this submission directory in a checkout of the benchmark, install
NumPy 1.26.4 for Python 3.12. Use a little-endian host. To verify just
the submitted predictions, run the first command. It fetches only the
official training label archive. Rebuilding the experiment also fetches
training images and verifies upstream MD5 values. Choose a new results
directory for each run.

```sh
python run.py assess work/raw results
mkdir -p work
cc -std=c17 -O3 -ffp-contract=off -fno-fast-math cf36.c -o work/cf36
python verify.py work work/cf36
python grid.py work
python run.py predict work/raw work/fresh work work/cf36
python run.py assess work/raw work/fresh
```

The host ran on an Intel Core i7-13700H with Windows 11 x64 build 26300,
CPython 3.12.10, NumPy 1.26.4 with BLAS threads set to one. The tested
compiler was MSVC 19.50.35728, using the equivalent command below with
an existing work directory. Pass `work/cf36.exe` to the Python commands.
The POSIX build command is supplied for portability and was not used
for these measurements.

```bat
cl /nologo /O2 /W4 /WX /fp:strict /std:c17 /utf-8 /D_CRT_SECURE_NO_WARNINGS cf36.c /Fework\cf36.exe
```

The 0.27 s host metric covers generation, initialization checks, placement,
bytecode writing, checksums and grid cost derivation, excluding final
JSON serialization. The separate C interpreter time is logged per draw.
Compare the array and bytecode hashes across runs. Executables, ZIP
containers and timings can depend on the toolchain. The upstream
`mnist.code.evaluate` CLI independently reproduced all eleven counts on
regenerated arrays.
