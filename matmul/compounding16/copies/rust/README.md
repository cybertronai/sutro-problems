# Rust copy-tree and product-order search

`copy-search` changes the time and storage tier of input copies and products in a Sutro 16×16 program. Releasing nearby values can make a change possible when every cheap slot appears occupied. The optional second pass resynthesizes short windows around the old and new operation positions.

## Build and run

These commands start in the repository root. The default build uses Rust for the search, allocation, validation and archive interface. The optional `repair` feature also links the windows crate's C++20 search kernel. This requires a C++20 compiler and `ar`. Each command below uses one search worker.

```sh
d=matmul/compounding16
manifest="$d/copies/rust/Cargo.toml"
export CARGO_TARGET_DIR="$PWD/$d/work/copies/rust/target"
cargo build --manifest-path "$manifest" --release --features repair
cargo test --manifest-path "$manifest" --workspace --release --all-features
bin="$CARGO_TARGET_DIR/release/copy-search"

# Offline smoke test on the supplied 62,036 seed
"$bin" --file "$d/seeds/best_62036.ir" --direction end --count 128

# Start on a live leader, reselect from tied leaders every six passes
"$bin" --seed 4503 --direction earlier,end,later --width 6 --count 1200 \
    --limit 14 --neutral .96 --blockers 1 --kind short --vary --repair 31 \
    --patches 105 --budget 88000 --rounds 90 --seconds 145 --restart 6 \
    --diverse --submit --brief --out "$d/work/copies/rust/example"
```

The online command uses the shared archive. A new archive can be initialized with the main project's startup instructions. Use `--parent SHA_PREFIX` to choose an existing program. With `--file path` the solver runs offline and skips archive access. Use `--out dir` for JSON settings, accepted moves and candidate IR files. Every submitted sweep and every improved repair has its own verified score and parent. A repair can be the parent for the next sweep. Time limits are checked between complete sweeps. Omit `--submit` for a dry run.

The `--brief` option publishes progress and a completion summary for the shared `rust_copies` lane. When several workers run together, use it on one worker only.

## Reproduce the measured speedups

Both comparisons replay stored programs on one CPU per run. Runs alternate between the old and new search. The timed interval includes reading the IR from an in-memory string, generating solutions, scoring and emitting. The measurements exclude process startup, file access and archive submission. The Rust timer includes its in-process semantic check. These are elapsed times on a shared machine and depend on the input. Optional window resynthesis is excluded.

| Replay | Python median | Rust median | Speedup | Result |
| --- | ---: | ---: | ---: | ---: |
| 512 inputs, folded captures | 535.49 ms | 19.80 ms | 27.04× | 61,817 → 61,793 |
| Ten tree sweeps, 5,120 input visits | 23.846 s | 1.464 s | 16.29× | 61,817 → 61,792 |
| 1,110 shifts near the end of a product's life | 2.405 s | 0.717 s | 3.35× | 61,742 → 61,741 |
| 2,300 later product placements | 4.018 s | 1.527 s | 2.63× | 61,741 → 61,740 |

The fold comparison uses seven repeats per implementation. The baseline uses Python with NumPy. Both implementations select 42 out of 98 feasible edits, yielding the same SHA-256. Rust visits 34,823 trial trees. See [fold-benchmark.json](fold-benchmark.json).

The ten-sweep comparison uses three repeated chains per implementation. It replays the original order of candidate retimings and all random tie draws. The score and SHA-256 after every sweep match the frozen chain. Each pass reuses the previous program, beginning with the same 61,817 parent as the fold experiment. See [trees-benchmark.json](trees-benchmark.json).

The product-shift baseline uses Python with the native C++ relay solver. Each case uses three repeats per implementation. The sums of per-case median times are 6.423 s and 2.244 s, or **2.86× faster**. Both implementations test 3,410 shifts, 4,497 product tiers, 33,477 input routes and 12,493 conflict nodes. Both final IR files match the archived SHA-256 values byte for byte. See [benchmark.json](benchmark.json).

A [second run](benchmark-repeat.json) after adding the arithmetic placement solvers reproduced the same output digests and search counts. It measured 2.94× for the two shifts combined, 28.86× for folded captures and 16.92× for ten tree sweeps.

For comparison with the historical implementation, use a Python environment with NumPy, HiGHS and OR-Tools. The following offline checks use the frozen result files and do not submit candidates. Build `relay.so` once if it is absent. Avoid replacing a library in use.

```sh
test -e "$d/work/relay.so" || g++ -std=c++20 -O3 -march=native -fPIC -shared \
    "$d/relay.cpp" -o "$d/work/relay.so"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -Bm matmul.compounding16.copies.replay --timings "$bin" --fold-timings "$bin" --trees-timings "$bin"
```

To replay the same cases in Rust with access to the named parents in a live archive, run the following. Alternatively, substitute `--file "$d/work/copies/rust/fixture-SHA_PREFIX.ir"` for the corresponding `--parent` option after the offline checks above.

```sh
"$bin" --parent 646e27ac62532157 --direction fold --seed 2201 --neutral 1 \
    --pref 0 --expect af743f0317c009be
"$bin" --parent 646e27ac62532157 --direction legacy --seed 2201 --neutral 1 \
    --rounds 10 --restart 0 --cycle
"$bin" --parent 46e8798a99b698e9 --expect bef9738a4bf56e21
"$bin" --parent bef9738a4bf56e21 --seed 2819334 --direction later --neutral 1 \
    --pref -1 --mode 1 --count 2300 --limit 5 --trials 1 --expect 3554a3bbd8968696
```

## Search choices

| Option | Effect |
| --- | --- |
| `--direction raw` | Release one input's entire tree and regenerate its copies against the exact capacity left by all other values. |
| `--direction fold` | Reconnect a capture through an earlier alias, bypass its former parent, then assign feasible tiers to every surviving copy. |
| `--direction legacy` | Reproduce the original redirects, splits, retimings, long-gap connections and donor-tree transfers. `--cycle` cycles the tie preference between more copies, random and fewer copies. |
| `--direction trees` | Add folded captures to the legacy edits. `bridge`, `graft` and `local` select individual groups of edits. |
| `--direction support` | Fit candidate trees jointly with the lifetimes of nearby products and additions. The number of extra lives is given by `--blockers`, with a minimum of one. |
| `--direction chain` | Move a value to a cheaper tier, find a single value that can vacate every contested gap, and continue until the path reaches a free slot or closes a cycle. Each tier appears at most once. |
| `--direction forest` | Release several blockers and place each in turn, temporarily reserving each choice. This also allows one long life to replace several shorter ones in a tier. |
| `--direction earlier,later,both,end` | Cycle through earlier shifts, later shifts, either direction and moving a product just before its consumer. |
| `--direction gather` | Move a product just before or after another use of either input, within `--width` operation positions of the original product. |
| `--direction tight,stretch,slide` | Place a product and its consuming addition next to each other, shift them together, or move only the addition. |
| `--direction share,swap,trade` | Exchange two products sharing an input, two general products, or a product and an unrelated addition. |
| `--direction update,shared-update` | Exchange two products together with their consuming additions. The second choice preserves the physical reads of a common input. |
| `--blockers N --kind short` | Let up to eight nearby arithmetic values of at most eight ticks change tiers. Other kinds select all arithmetic terms, inputs, a random mixture or values around occupied slots. |
| `--resolver cbs` | Plan paths independently. Split an overloaded slot into branches that forbid one participant from using the slot. |
| `--resolver color` | Jointly assign all released arithmetic lifetimes using an exact branch-and-bound search over their allowed tiers. Replan this group whenever a conflict excludes one assignment. The enclosing tree search is still bounded. |
| `--resolver pin` | In addition to grouped arithmetic placement, try temporarily reserving compatible input trees and assigning all arithmetic terms in the remaining space. Accept the first plan that meets the requested cost. |
| `--kind band` | Select arithmetic values with lifetimes of at most eight operations near either endpoint of the product shift. The radius is `--width`, capped at 24. |
| `--resolver serial` | Plan actors in random order and reserve each result for the next actor. Retry up to `--trials` times. |
| `--resolver blend` | Try serial reservations first, then conflict splitting upon failure. |
| `--resolution N` | Divide each scheduling tick into N subintervals for routing copies. A value from 1 through 16 allows multiple transfers between fixed arithmetic events. Larger values increase memory and search time. |
| `--neutral P` | Permit a tie with probability P for a proposed change. |
| `--spend N` | Let limited perturbations temporarily cost up to N extra points per sweep. |
| `--repair W` | Run bounded resynthesis in W-operation intervals beside changed positions. `--patches` limits intervals and `--budget` limits effort per interval. |
| `--repair-every N` | Combine N successive mutations before searching windows around the last mutation. Keep the restart period at least N to preserve the chain. |
| `--control` | Repeat the repair search on the original program, matching windows by nearby arithmetic operations. |
| `--flow 5,6,1` | Reassign values among tiers 5 and 6 after the sweep and optional repair. Each improvement is verified and submitted as a separate child. The three arguments are the first tier, last tier and maximum tier separation. |
| `--focus rise` | Sample more starts and prefer windows where product and addition fees increased. Each copy's fee is charged once to a descendant product. Other options rank by absolute change, fees, available cheap slots or a combination. The default `uniform` samples around changed positions. |
| `--focus rent --prices KEY` | Project a reference trace's rents by arithmetic rank. Favor endpoints of intervals whose current fees plus projected rents exceed the cheapest tier under those prices. The alternative `vacant` favors newly available capacity at high-rent times. Both are heuristics. For offline use, supply a `.rents` path whose corresponding `.ir` contains the reference trace. |
| `--focus match --examples KEY@START,...` | Match archived window examples using operation counts, tiers, reads, lifetime lengths and reduction sizes. START is the first SSA identifier in the example, with 512 as the first operation. All examples use the requested repair width. |
| `--focus density` | Use the windows solver's density ranking, favoring arithmetic, costly additions, and products rereading a potentially cheaper staged input. |

For `chain` and `forest`, the maximum path length is `--blockers` plus two values. The maximum tier jump is `--width` and the search budget per starting value is `--limit`. The branch order and caps influence the result. In `forest` mode `--kind chain` requires a neutral change to involve at least three lifetimes. The ordinary `--flow` check can then optimize selected tier pairs. Only strict improvements in that check produce a distinct submission.

For example, the following recipe uses a neutral branching exchange, a tree search and a shared product update before each window search.

```sh
"$bin" --seed 5302 --direction forest,trees,shared-update --repair-every 3 \
    --width 7 --count 1900 --blockers 3 --kind short --limit 14 --neutral .98 \
    --repair 35 --patches 110 --budget 88000 --flow 1,23,4 --rounds 90 \
    --restart 6 --diverse --vary --submit
```

### Moving several arithmetic values at once

The `color` and `pin` solvers release a group of short arithmetic lifetimes as well as the shifted product and both of its input trees. Each term can occupy any single tier that has room during the entire lifetime and satisfies its fee limit. The limit is the old read cost plus `--loss`, which defaults to two points. The assignment search chooses the interval with the fewest options first. It prunes a branch when even the sum of each interval's cheapest remaining tier would exceed the budget or tie an existing solution. A unit test compares this calculation with all 243 assignments in 96 small weighted instances.

The [four-blocker comparison](color-controls.json) repeats each configuration on parents scoring 62,036, 61,703 and 61,685 with seeds 5711, 8123 and 9337. All nine runs per configuration use a 1,360-proposal cap. The narrow filter often fails to find four eligible short lives concurrently. The broader filter includes nearby terms, giving the search many more opportunities. Accepted moves include ties. All strict savings were on the 62,036 seed. The elapsed times are from one run on a shared machine.

| Neighbor selection | Solver | Tested | Accepted | Total points saved | Seconds |
| --- | --- | ---: | ---: | ---: | ---: |
| Narrow | Grouped | 42 | 6 | 0 | 0.076 |
| Broad | Independent | 8,845 | 3,486 | 69 | 4.981 |
| Broad | Grouped | 8,843 | 3,605 | 66 | 4.522 |

After extracting fixtures with the native verifier below, the following offline command replays one grouped trial. The other configurations use `--kind short` or `--resolver cbs`, with all other arguments unchanged.

```sh
"$bin" --file "$d/work/copies/rust/fixtures/548283085d62e89d.ir" --seed 5711 \
    --direction end --width 7 --count 1360 --blockers 4 --kind band --neutral .98 \
    --resolver color --limit 14 --mode 2 --expect 8ec84859452cad98
```

## Storage and solver scope

The shared `sutro-copy-search` library stores six bit planes per tier and 64 gaps per word. A summary bitmap skips fully available words. A time-expanded search tracks a frontier of replicas with successively later expiration. It considers transfers at reads and expiration events. The live-replica limit, transfer limit, branching budget, sampling of shifts and window limits all restrict coverage.

The [solver crate](solver) has no third-party dependencies. For a single input, temporarily remove its old reservations from a `Room` and pass its 1 to 16 strictly increasing read ticks to `Engine::solve`. Pass the current cost as the budget to allow neutral plans, or subtract one to demand an improvement. The engine is reusable. The caller must reinstate either the returned cells or the original cells after each attempt.

```rust
use sutro_copy_search::{Cell, Engine, Room};

let mut room = Room::new(4, 20);
let mut engine = Engine::new(20);
room.change(Cell { z: 1, a: 0, b: 4 }, false);
let reads = [3, 5, 8, 11, 14, 16];
let plan = engine.solve(&room, &reads, 20, 4, 4, 0, 381, &[]).unwrap();
assert_eq!(plan.cost, 9);
room.book(&plan.cells, false);
```

For whole-program mutation the [moves crate](moves) exports `sweep(program, &config)`. It returns a new program, accepted events and nearby SSA indices in `stats.anchors`. The wrapper checks the resulting program with `Program::verify` before submitting it.

Each physical read has a tier fee. Tier z has capacity 2z − 1. Reservations use half-open lifetimes and allow a write to replace its last consumed source. Newly inserted copies occupy ordered subevents within a gap. Rounding both sides outward when testing capacity is conservative. Reconstructing the exact operation order, renumbering SSA values, recoloring and rescoring check the final candidate. All accepted results are upper bounds for the minimization problem. The method provides no proof of global optimality.

## Matched repairs

Eight selected trials accepted equal-cost changes first. The first three then searched 31-operation windows and the others searched 35-operation windows. For each window, the control finds the arithmetic operation closest to the window center in the modified program, follows its exact identity back to the original program, and preserves its offset where possible. Both trials use the same search settings and number of intervals. This checks whether the same bounded search also saves a point on the unmodified schedule.

| Parent score | Neutral shifts | Original program after repair | Shifted program after repair | Shifted result |
| ---: | ---: | ---: | ---: | --- |
| 61,726 | 271 | 61,726 | 61,725 | `d08d202630d20411` |
| 61,725 | 279 | 61,724 | 61,724 | `6010aad060c014d3` |
| 61,723 | 131 | 61,723 | 61,722 | `ee9bd9c8f33716d9` |
| 61,719 | 609 | 61,719 | 61,718 | `926da3d2f456396a` |
| 61,715 | 357 | 61,714 | 61,714 | `cb1a790422446aa2` |
| 61,703 | 490 | 61,702 | 61,702 | `a056b94679defec5` |
| 61,697 | 499 | 61,697 | 61,696 | `13a45238a7503cfa` |
| 61,688 | 8 | 61,687 | 61,687 | `1c5af40bda60ebfe` |

Three of the first five and one of the later three selected runs found a saving only after the changes. The other four found equal savings in the controls, archived as `99d5ed0d382064ef`, `c356b1e21163a379`, `935f0576e90108cb` and `526db28040a681a2`. Selection of known winners makes this unsuitable as an unbiased estimate of the success rate. The search caps and different operation orders can change which candidate the window search reaches.

The [replay arguments](repair-cases.json) include every seed, parent and expected child. Run this command against the frozen results with a binary built using `--features repair`.

```sh
python3 -BSm matmul.compounding16.copies.replay --repairs "$bin"
```

## Choosing windows from archive examples

The `match` selector samples up to eight times the requested number of starts near changed operations. It represents each window by counts of operation types per quarter, operand tiers, result tiers, read counts, lifetime lengths and reduction sizes. It alternates between five examples, using the sum of absolute feature differences with small random perturbations. It initially avoids starts closer than a third of a window to another choice. The `uniform` selector shuffles changed positions and picks a random offset for each.

One [selected case](selected-match.json) moved 471 products on a 61,686 parent without changing the score. A 35-operation repair on SSA identifiers [10834, 10869) then saved one point, yielding 61,685. An earlier winner was five operations away. Rerunning the same product moves with uniform starts saved nothing. Neither selector found a saving on the original schedule when intervals were translated back by arithmetic identity. This case was chosen after observing its outcome.

The [paired comparison](ranking-controls.json) instead uses the fixed [cohort](../../lab/cohort.json) of 25 programs and three new seeds per program. Each trial runs one common mutation and two searches of up to 105 windows of width 35, with a budget of 84,000 per window. The order of the two searches alternates between trials. All five examples are fixed, with at most two per 256-operation block. These traces share ancestry and some examples postdate the tested programs. The comparison is retrospective.

| Selector | Searches | Saved points across trials | Trials with a saving | Better score within a pair | Better total across a parent's three seeds |
| --- | ---: | ---: | ---: | ---: | ---: |
| Uniform | 7,875 | 126 | 32 | 16 | 6 |
| Examples | 7,875 | 120 | 30 | 10 | 4 |

The selectors tied in 49 pairs and on 15 parent totals. They shared 1,035 window starts. The totals by seed were 40, 42 and 44 with uniform starts and 45, 39 and 36 with examples. The newest 13 parents yielded no saving for either selector. The common mutation saved 471 points summed across the 75 trials. The table counts only additional window savings after that mutation. Uniform starts remain the default.

The native `copy-controls` binary checks every scored IR body in the paired comparison against the frozen archive and extracts local copies for offline replay. It requires the `xz` executable. The separate `--replay-colors` command regenerates all 27 coloring trials and checks hashes, scores and search counts. To rerun a single paired trial, add `--only 74` to the command using both `--out "$results"` and `--fixtures "$fixtures"`. Use a fresh replay directory for a new run. The merge requires all 75 trials.

```sh
panel="$d/copies/rust/ranking-controls.json"
controls="$CARGO_TARGET_DIR/release/copy-controls"
fixtures="$d/work/copies/rust/fixtures"
results="$d/work/copies/rust/replay-panel"
"$controls" --out "$fixtures" --verify "$panel"
"$controls" --fixtures "$fixtures" --replay-colors "$d/copies/rust/color-controls.json"
"$controls" --out "$results" --fixtures "$fixtures"
"$controls" --out "$results" --merge "$results/recomputed.json"
```

To repeat the selected comparison offline after extracting the fixtures, run the following.

```sh
examples="$fixtures/27c2fd953fbac09c.ir@8227,$fixtures/a037d129f4d5f6ec.ir@9078"
examples="$examples,$fixtures/dc345e15c2825056.ir@10829,$fixtures/d15d29d4d0689f71.ir@10951"
examples="$examples,$fixtures/76a8bf72753fa0ca.ir@2396"
set -- --file "$fixtures/490451358445a124.ir" --seed 9109 --direction end \
    --width 7 --count 1360 --blockers 1 --kind short --neutral .98 --trials 2 \
    --limit 14 --mode 0 --pref -1 --resolver cbs --repair 35 --patches 105 \
    --budget 84000 --policy 0,1,55,1,18,0,0,0,0,0,0,0,0,9,6,9,1,2,2 \
    --flow 1,23,4 --expect ac5d46ff72c97ccf --control
"$bin" "$@" --focus match --examples "$examples" --expect-repair 548283085d62e89d
"$bin" "$@" --focus uniform
```
