# Selecting competing windows and their storage

A proposed window can be too expensive at its current tier assignment, yet become useful when it shares storage decisions with the rest of the schedule. The [frontier solver](src/parity/marginal/frontier.rs) chooses compatible windows and all assignments on a small pair of tiers at once. The [order solver](ORDER.md) also synthesizes the instruction order.

Run the examples from the repository root after following the [build instructions](README.md#build-and-run). The historical program IDs need the restored archive. The seed examples work with the bundled file.

## One window can justify different operands

```bash
r=matmul/compounding16/fragment/target/release/sutro-fragment
common=(
  --kind frontier --parent seed --width 6 --cap 8 --slack 1 --weight 15
  --extra 2 --seed 1635401 --span 0 --delay 1 --fork --late
  --joint-bound --boundary-copies --pool-outputs --sum-relays 1 --varied --ties
)
for at in 594 2750
do
  for bases in 2 10
  do
    "$r" "${common[@]}" --first 1 --last 4 --beam 131072 \
      --at "$at" --mask 8 --bases "$bases"
  done
done
```

All four runs had zero beam clips. Both starts tie at 62,036 when selecting the schedule with fixed readers (`--bases 2`). Accounting for alternative readers during selection (`--bases 10`) saves one point at each start. The respective outputs are `c2f8ac6846bb830f` and `ec20c7192324d395`. Both selected schedules would have cost 62,038 after optimizing the two tiers with the original readers.

At another start, one copy can be omitted. This time both readers and the proposal source stay fixed. Only the transfer policy changes.

```bash
for bases in 1 17
do
  "$r" "${common[@]}" --first 2 --last 3 --beam 131072 \
    --at 715 --mask 0 --bases "$bases"
done
```

This changes 62,036 to **62,035** (`0f98a912ca0da8a4`). The chosen schedule with fixed copies costs 62,037. Neither proposal search clipped the beam.

## Multiple alternatives

Choose one or more proposal sources with the low three bits of `--bases`. The higher bits change how the solver prices those proposals.

| Bit | Effect |
| ---: | --- |
| 1 | Original trace with marginal tier prices |
| 2 | Generate alternatives with both tiers valued at the cheaper rate |
| 4 | Generate alternatives with both valued at the dearer rate |
| 8 | Include the operand flexibility from `--mask` during selection |
| 16 | Allow transfers between instructions and elision of a copy that retires its source |
| 32 | Rebuild paired copies, including multiple carriers, **after** selection |
| 64 | Choose compatible windows and all internal paired copies together |
| 128 | As for 64, on all of tiers 1 and 2 and the higher proposal tier, at least 3 and at most 4 |

Bits 64 and 128 each require at least one proposal source and exclude bits 8, 16, 32 and each other. In `--mask`, bit 4 allows arithmetic operand exchanges. Bit 8 permits arithmetic exchanges and raw alias choices. Bits 1 and 2 set assignment tie preferences. A reader pass can still follow selection when `--bases` omits bit 8. The dynamic program reports its price in `counts.frontier_cost` before any such extra pass.

```bash
for bases in 7 15 31
do
  "$r" "${common[@]}" --first 2 --last 3 --beam 180 \
    --stride 11 --mask 8 --bases "$bases"
done
```

The stride generates 372 starts. The table shows selected rows. Replace the tier pair as indicated.

| Tiers | Bases | Selected windows | Nonfirst proposals | Final score | Child SHA-256 prefix |
| --- | ---: | ---: | ---: | ---: | --- |
| 2 and 3 | 7 | 265 | 20 | 62,020 | `0d54980b8a928be6` |
| 2 and 3 | 15 | 265 | 20 | 62,020 | `0d54980b8a928be6` |
| 2 and 3 | 31 | 266 | 23 | **62,019** | `30c9c7a7db9f88db` |
| 1 and 4 | 7 | 89 | 3 | 62,033 | `aab6ae508abd0e59` |
| 1 and 4 | 15 | 109 | 3 | 62,031 | `b1b38fdd6f93f38a` |

For comparison, `--kind marginal --batch` with the same starts and tier pair 2 and 3 scored 62,032. This comparison also changes the candidate set and search work. On `ace7498f`, the 7 and 15 settings tied at 61,574. Reader flexibility during selection raised the retained count from 62 to 73 on tiers 1 and 4.

A result can depend on beam width. At `--first 1 --last 2 --at 1243 --mask 0` with beam 180 both `--bases 49` and `--bases 65` found `08636266213e90e1` at 62,035. The selection prices were 62,036 and 62,035 respectively. Bases 1 and 33 both tied at 62,036. All four settings clipped five layers. With beam 131072 the search clipped none and all four tied. The dynamic program is exact for its input set and selected constraints. The capped proposal stream can differ even when no beam layer clips.

## What the frontier stores

Each original instruction is an edge between successive cuts. Each candidate adds an edge that skips the covered interval. A path therefore selects nonoverlapping alternatives. For every cut, store a canonical list of live values and the lowest price for every feasible subset occupying the cheaper tier. The others occupy the dearer tier. The [merged proposals](src/parity/marginal/frontier/pools.rs) regain their boundary tiers before selection. The solver prices every read, including final outputs, and can accept a different intermediate occupancy for a cheaper suffix.

The [reader solver](src/parity/marginal/frontier/readers.rs) can exchange which same-label value retires at a prescribed read. An earlier raw read can use an equivalent live alias. The [relay solver](src/parity/marginal/frontier/relay.rs) allows transfers at each cut. When one address is vacant, any feasible destination assignment can be reached by moving differing values in a suitable order. Each such value costs one source read. With two full tiers a first transfer is impossible. The fast price update uses temporary masks, and reconstruction orders the real transfers to respect capacity at every step.

The base assignment and relay engines support pairs with at most ten slots total. The [joint copy solver](src/parity/marginal/frontier/forks/compose.rs) also requires that collapsing internal copy edges preserve the partition of live boundary names. Its output reports how many incompatible alternatives were skipped. The [unit tests](src/parity/marginal/frontier.rs) compare selection to enumerated subsets and transfer closure to explicit paths. Emission checks physical storage and the exact polynomial before a candidate can enter the archive.


## One or several carriers

The [fork solver](src/parity/marginal/frontier/forks.rs) erases copies internal to the selected tiers. Each connected component then has one lifetime. At a cut, each live component has a set of physical tiers holding it. A raw component can occupy multiple tiers simultaneously. An arithmetic value always has a single carrier. Shortest paths over legal transfers allow scratch copies with no intervening multiplication or addition. Each new copy costs the source tier. An additional raw carrier can expire after its final read. Storage capacity applies to every intermediate step. Reconstruction checks the optimum against the emitted physical schedule.

```bash
"$r" --parent seed --kind forks --first 1 --last 3 --mask 1 --ties
for k in 0 1
do
  "$r" --parent seed --kind forks3 --last 4 --mask "$k" --ties
done
"$r" --parent seed --kind slots --first 3 --last 4 --left-slot 1 \
  --right-slot 6 --lanes 1 --mask 1 --ties
```

The pair solver accepts tier 1 with any higher tier through 31, or 2 with 3 or 4. The [triple solver](src/parity/marginal/frontier/forks/triple.rs) includes tiers 1 and 2 and either 3 or 4. The [physical slot solver](src/parity/marginal/frontier/forks/triple/slots.rs) uses all of 1 and 2 and certain addresses of two other tiers. Slot numbers start at zero. `--lanes 2` takes two consecutive addresses on the left. In these three modes, mask 1 allows concurrent raw carriers while mask 0 permits moving only a single copy. A constrained answer can cost more than the starting program. Read `counts.score` for the constrained result. The ordinary score keeps the starting bill if no admissible child survives.

| Start | Tiers | One carrier | Concurrent raw carriers | Copies removed → rebuilt | Child with concurrent raw carriers |
| --- | --- | ---: | ---: | --- | --- |
| Seed | 1, 2, 3 | 62,300 | 62,036 | 431 → 329 | `9e308177cc14caa7` |
| Seed | 1, 2, 4 | 62,679 | **62,032** | 777 → 677 | `4bf7084f7ae9e59a` |
| `7347543d` | 1, 2, 3 | 61,883 | 61,572 | 465 → 384 | `ffb9c52a15903745` |
| `7347543d` | 1, 2, 4 | 62,498 | 61,572 | 852 → 763 | `7783043d5f5d70f6` |

The physical slot example reaches 62,034 (`4590067a44d3f43d`) or 62,033 with two left lanes (`4911075bffa56610`). All 35 one-lane pairs and all 28 two-lane choices tie on `7347543d`. The [order tests](ORDER.md#additional-storage) extend the comparison to dynamic borrowing and mobile reductions.

## Choosing prices for heuristic search

[Cut prices](PARITY.md#cut-prices-and-borrowed-slots) guide proposal generation. Their total variation can be large even with zero duality gap. The `Prices` constructors in [marginal.rs](src/parity/marginal.rs) offer several choices. `smooth_span` starts with a ramp spanning the initial height range and bounds each adjacent change by the tier difference. `smooth_min` compares the original field and five bounded ramps with initial rises of 0, 1, 1.25, 1.5 and 2 times that span. It minimizes gap, then total variation, then peak. `smooth_circulation` uses the migration solver's [minimum-cost circulation](src/parity/marginal/circulation.rs) to minimize variation while preserving complementary prices when possible. Always inspect the gap. These heuristics affect which alternatives the beam proposes. Complete placement and replay still determine the bill.

The table reports total variation on `7347543d`. For each `Prices` result, add the final entries of `low` and `high`. All listed gaps were zero.

| Tiers | Original | Span ramp | Best of six | Circulation |
| --- | ---: | ---: | ---: | ---: |
| 1 and 2 | 820,942 | 3,177 | 2,920 | 2,121 |
| 2 and 3 | 344,103 | 1,410 | 545 | 424 |
| 3 and 4 | 143,720 | 1,121 | 1,121 | 323 |
| 4 and 5 | 21,536 | 593 | 146 | 48 |
| 5 and 6 | 30,508 | 1,389 | 1,389 | 46 |

The corresponding CLI flags are no extra flag, `--smooth`, `--smooth-min` and `--circulation`. The [walk masks](EXTENSIONS.md) also select these methods. A matched walk study on the same input tried seeds `1727007 + 7*i` for `0 <= i < 64` in each of four arms. The parameter below is the original pricing mask. The other masks were `1792464537832943624`, `2945386042439790600` and `5251229051653484552`. All 256 endpoints tied at 61,572.

```bash
matmul/compounding16/fragment/target/release/ring --parent 7347543d \
  --jobs 1 --walk 32 --late --fork --through --varied --joint-bound \
  --boundary-copies --sample 6 --sum-relays 1 --pool-outputs --chain-repairs \
  --polish 10 --delay 1 --width 6 --beam 170 --seed 1727007 \
  --mask 639543033226096648 --targets 115 --flow 6 --focus 263 --span 0 \
  --alias-slots 8 --check
```
