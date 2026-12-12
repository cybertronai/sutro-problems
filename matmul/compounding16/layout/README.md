# Changing the product layout

The [standalone replay](PHYSICAL.md) reduces the bundled program from **62,036 to 61,928**. On the main branch, [joint product labels](LABELS.md) and a later migration repair produced a second verified program at **61,565**. The first 61,565 program came from a separate search.

The other experiments cover [irregular product exchanges](WEAVE.md), [interval scheduling and disjoint edits](STRIP.md), and [how reduction choices affect the result](REDUCTIONS.md).

The Rust search moves complete dot products between rows or columns, or changes the contraction index independently in six rectangles. It can also compose equal-cost layout changes with storage rotations and local arithmetic repairs. Every candidate sent to the shared archive passes the archive's independent checks.

A selected walk from **61,659 to 61,658** changed which products occupied 4,000 positions in aggregate over 15 stages. A position can be counted in several stages. The reduction of one point came from the fragment repair in stage eight. The strip changes and tier rotations were cost-neutral through that stage.

At the endpoint **552 of the 4,096 multiplication positions** had different product identities from the parent, and the program contained 27 fewer copies. Reads for copies cost 74 points less, additions 3 less and outputs 2 less. Multiplication reads cost 78 more. The net saving was one point.

## Build and replay

Generate the 61,928 program directly from the bundled seed with the following commands at the repository root. This works without restoring the archive.

```bash
dir=matmul/compounding16/layout
output=matmul/compounding16/work/layout
mkdir -p "$output"
cargo run --manifest-path "$dir/Cargo.toml" --locked --release --bin seed_path -- \
  --physical > "$output/seed_61928.ir"
sha256sum "$output/seed_61928.ir"
```

The expected SHA-256 begins with `81b527171a64492e`. The [Rust replay](src/strip/seed.rs) starts with the original input program, reschedules the [first 44 intervals](seed_path.json) and then performs the [selected input and output changes](physical_path.json). It verifies scores and full program digests at each of 30 stages. It writes the resulting program to standard output and reports the stages on standard error. Omit `--physical` to stop after the original 15 stages at 61,991, digest `8bb39c74fe11429c`.

Seven runs of the compiled release executable with `--physical` took 1.02 to 1.10 seconds on the development machine, with a median of 1.03 seconds. Each reproduced the same 26 digests and identical output bytes. These timings cover replay of the selected plans only. The final program has 4,096 multiplications, 3,840 additions and 2,552 copies.

From the repository root, build the executable and run the standalone tests.

```bash
export CARGO_BUILD_JOBS=3 CMAKE_BUILD_PARALLEL_LEVEL=3
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
dir=matmul/compounding16/layout
bin="$dir/target/release/sutro-layout"
cargo build --release --locked --all-features --manifest-path "$dir/Cargo.toml"
cargo test --release --locked --all-features --manifest-path "$dir/Cargo.toml" -- --test-threads=1
"$bin" --help
```

The default build includes the paired, intersection, bridge and reduction searches. The `repair` feature adds the [Rust fragment solver](../fragment) and [native window solver](../windows/rust). The `reprice` feature adds the six-tile integer model with HiGHS. Building all features requires CMake and a C++ toolchain.

A new work directory automatically gets the bundled 62,036 seed on the first search. To try the paired search on that seed, use a temporary work directory for this command.

```bash
SUTRO16_WORK="$PWD/matmul/compounding16/work/layout/demo" \
  "$bin" --duplex --parent f975e0d3ef376c5a --axis row --pair 2,3 \
    --expect ff9ba485a34a734c
```

The other saved cases use historical parents. To reproduce them in a separate directory, choose a new path and run the shared [restore command](../restore.py).

```bash
export SUTRO16_WORK="$PWD/matmul/compounding16/work/layout/restore"
python3 -m matmul.compounding16.restore --out "$SUTRO16_WORK" --jobs 3
"$bin" --parent 377aa83a9b8cefa3 --burst 5 --rounds 15 --fragment 12 \
  --windows 104 --extra 3 --rotate 14 --seed 361390 --expect 39bcc6dc4b85c75b
cargo test --release --locked --all-features --manifest-path "$dir/Cargo.toml" \
  --test replay recorded_cases -- --ignored --nocapture
```

The 25 [recorded cases](records.json) contain command arguments, parent digests, search counters and full child digests for the 21 individual witnesses. All 21, including the controls, passed the official scorer and the independent symbolic checker during the experiment. The [replay tests](tests/replay.rs) verify these fields, the scores at each stage of the selected walk and the aggregate results of four complete surveys. They do not submit any candidates. The shared [price certificates](../packing/proofs) supply the reference prices for the tile cases.

Separate replay tests cover [68 exchange examples and 129 sweeps](WEAVE.md#reproduce-the-experiments) and [123 short interval cases and 126 longer scans](STRIP.md#replaying-the-saved-trials). The longer scans can take hours. The interval examples took 56 seconds in a release build on the development machine.

Additional tests exercise [66 physical scheduling searches](PHYSICAL.md#reproducing-the-searches) and [15 SAT examples plus 312 joint product relabelings](LABELS.md#replay). The SAT search uses the Z3 executable.

The main `sutro-layout` executable prints JSON lines and ends with a summary. Omit `--parent` to start at the current archive leader. Pass `--submit` to submit strict improvements to lane `rust_layout`. Add `--keep N` to submit up to N equal-cost alternatives. Within a run, `--chain` changes the parent only after a strict improvement. A walk can retain intermediate ties in memory without submitting them.

## Frozen comparison

All three arms used the same parent `377aa83a9b8cefa3`, the same 180 seeds and the same rotation and repair parameters. Trial `i` used seed `359911 + 17i`. Trial 87 is the selected walk above. No arm changed the parent between trials.

| Pair action before each repair pass | Trials | Strict gains | Best cost |
| --- | ---: | ---: | ---: |
| Five pairs with free output masks | 180 | 1 | 61,658 |
| Five pairs with output labels fixed | 180 | 0 | 61,659 |
| Omit pair planning | 180 | 0 | 61,659 |

Stopping the selected walk after stage eight already yields 61,658, digest `376ccb2641ee866c`. The accepted fragment spans instructions [9925, 9958) in its immediate input using zero-based indices. Starting from the original parent and trying only that stage's seed, 820149, stays at 61,659. Removing either the tier rotations or the fragment search from the 15-stage run also stays at 61,659.

This comparison followed discovery of the successful seed. One selected gain gives little evidence about performance on other parents or unseen seeds. The three arms use the same search settings, though their different routes and costs lead to different window choices. On the independent construction, two selected steps from 61,815 to 61,813 also worked with either control.

[cohort.json](cohort.json) stores the three commands, strict gains, trial counts and a digest over the ordered `seed score products sha` lines. To repeat the entire comparison, use the same database as above. A serial replay took 1,004 seconds on the development machine. The command below runs the three arms in parallel.

```bash
cargo test --release --locked --all-features --manifest-path "$dir/Cargo.toml" \
  --test replay full_cohort -- --ignored --test-threads=3
```

## Structural searches

### Paired outputs

Choose two rows, or two columns, inside a band. Bit `j` of a mask swaps both entire dot products on opposite line `j`. A row swap changes the left inputs for 16 multiplications per dot and preserves the right inputs. A column swap does the converse. The output list follows the relabeling. A complementary mask merely reverses the two raw names, so fixing bit 15 leaves 32,768 masks.

The paired example above on the 62,036 seed chooses decimal mask 7710. Rows 2 and 3 exchange columns 1 through 4 and 9 through 12. This moves 256 products at the same score.

For each of 16 contraction indices, [duplex.rs](src/duplex.rs) gathers the two input trees in trace order. A state retains the available logical values in each storage tier. Copies of the same symbol at the same tier are interchangeable. At each event the search can read the cheapest available copy, skip or redirect a copy, or retire an alias. When the reserved space shrinks, the search enumerates the feasible survivors. Each raw pair can also exchange its initial tier assignments.

Only lines visited once constrain the remaining orientation choices. A memoized minimum over the remaining events ignores completed mask bits. A forward pass retains the full mask, rejects prefixes inconsistent with preceding contraction indices, and uses the remaining cost bound to discard expensive paths. The 16 subproblems must agree on one mask. The default budget reserves each pair's original occupancy independently at each contraction index. This search does not cover arbitrary rescheduling or exchanges of address capacity between unrelated trees.

`--slots 1` offers extra copy events immediately before affected operations. `--slots 2` also inserts opportunities after them. `--extra Z` allows use of idle capacity through tier Z. Several subproblems can then claim the same slot. Full physical assignment catches those conflicts and the paired search keeps the parent. `--control` fixes the output mask at zero while retaining alias optimization.

### Intersections

In `--cross` mode, two intersecting strips can change both axes of their common four dots. If one column's two physical dots now have the same row, the column assignment has to split them. The heuristic tests a first side that can pay for itself before attempting the second side. It can miss combinations that require a temporary increase.

### Input trees

[bridges.rs](src/bridges.rs) fixes a mask and solves each of 16 pairs of input trees using [copy search](../copies/rust/solver). When two independently cheap plans collide, branches forbid one tree or the other from using the contested slot. The node cap and shuffled processing order make this a bounded search. Levels 0, 1 and 2 use identity, band and single-line masks. Levels 3 through 6 use intervals, pairs of lines, a band with one bit toggled and arbitrary subsets within a band. On one independent parent an identity mask alone reduced 61,876 to 61,875.

### Reduction timing

[phase.rs](src/phase.rs) uses a beam over two complete reductions. It can choose which dot gets each product of a given contraction index and where to add same-dot terms. A promising change is extended to additional lines, repriced with the required input routes and assembled into a full trace. The control keeps contraction assignments fixed. On the bundled seed it saved two points by rescheduling reductions for rows 3 and 4 on lines 7 and 8.

### Six tiles

The [integer model](src/tiles.rs) uses row groups of sizes 5, 5 and 6 across two panels of width 8. The second panel visits the groups in reverse order. A logical left input crosses two tiles and a right input crosses three. Three pair matchings and two triple matchings must agree with the contraction permutation of every tile. The first tile fixes the naming symmetry. The model can redirect reads across tile boundaries and choose new tiers for the affected lifetimes. Capacity constraints apply between consecutive lifetime events. Certificate prices rank the candidate routes and tiers. The emitted program's actual read cost decides acceptance.

The following example allows four contraction labels to move. Three of the six tiles choose different nonidentity permutations.

```bash
"$bin" --tiles --parent 97ed4d974927c0d1 --labels 2,4,6,9 --horizon 24 \
  --cutoff 500 --neutral --seconds 20 --expect 9ad02058d8548eb9
```

Use `--horizon N` to let a copy made well before a later arithmetic use remain with an earlier tile. `--neutral` breaks ties in favor of moving labels. `--support N` allows alternative tiers for additional intervals. The finite route and tier menus restrict the scope of any optimality claim. A time limit can also stop HiGHS early. The recorded cases reached integer optimality for their restricted models. Exact replay used Rust 1.97.1 and the locked dependencies on 64-bit Linux. Solver tie-breaking, toolchain changes or a timeout on another machine may affect the exact digest.

### Repeated changes

[burst.rs](src/burst.rs) shuffles the 91 in-band pairs and applies up to `--burst N` moves in sequence. It optionally changes storage with `--rotate N` or `--flow N`, then prioritizes windows near changed product identities, charges or input definitions. `--fragment W` measures width in products. Without it, `--width W` measures width in instructions. The window counter counts distinct proposed intervals, including rejected extractions. With `--fragment`, `--neutral` also accepts equal-cost patches that change the product order. The recorded comparison used strict fragment repairs. Round seeds advance by 65,537.

## Other observed cases

| Search | Parent prefix | Observation |
| --- | --- | --- |
| Paired survey | `31cbaf4526b97ca5` | 91 pairs, 232 equal-cost masks including identities, 21 selected nonzero masks, no gain |
| Intersections | `f4b0b30c4e58090a` | 3,920 directed patterns, no complete proposal at or below 61,667 |
| Eight labels | `4b1a65748cd803f1` | 640 product labels and 128 crossing reads changed at 61,676 |
| Four labels | `97ed4d974927c0d1` | Three distinct nonidentity permutations changed 296 products and 78 crossing reads at 61,875 |
| One panel exchange | `bc0576ecf0ba3230` | 61,885 to 61,884 with either the panel exchange or fixed labels |

Two additional surveys used parent `4c95432a3a360752` at 61,651. The extended paired search tried 91 pairs with extra copy opportunities. It selected 16 nonzero masks and rejected one placement conflict. The reduction search checked 1,456 dot pairs. Seven proposals could lower the reduction charge alone. None produced a complete improvement once accounting for input routes and storage.

These cases show what the search can change and which changes retained their value under controls. They do not establish global optimality.
