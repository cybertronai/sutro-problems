# Price-guided graph changes for 16×16 multiplication

This Rust worker searches for compatible changes to a program and its storage tiers. A candidate may change instructions hundreds of positions apart. Every accepted program goes back through the shared archive's symbolic checker. The worker expects classical multiplication with single-use arithmetic results, copies only of inputs, and a highest tier of 39 or less.

## Reproduce the results

Start in the repository root. Building the HiGHS dependency requires a C++ compiler, CMake and libclang. The solver runs one thread per process.

```sh
d=matmul/compounding16
manifest="$d/priced/Cargo.toml"
export CARGO_TARGET_DIR="$PWD/$d/work/priced/target"
export CARGO_BUILD_JOBS=3 CMAKE_BUILD_PARALLEL_LEVEL=3
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
cargo build --manifest-path "$manifest" --release --locked
cargo test --manifest-path "$manifest" --release --locked -- --test-threads=1
bin="$CARGO_TARGET_DIR/release/sutro-priced"

# Short offline run on the supplied 62,036 seed
"$bin" --file "$d/seeds/best_62036.ir" --stop 101 --cuts 12 --shift

# Frozen source programs and price certificates, without submission
python3 -BSm matmul.compounding16.priced.replay "$bin"
python3 -BSm matmul.compounding16.priced.replay "$bin" --only focus-final fork-source --trails
python3 -BSm matmul.compounding16.priced.replay "$bin" --benchmark 7
python3 -BSm matmul.compounding16.priced.audit
```

[Replay settings](replay.json) pin the full input, output and certificate digests, search options, one-based instruction range and seed. The Python driver extracts the required programs from `results/programs.xz` and recomputes the exact allocation bounds for the 13 [price tables](../packing/proofs/). It runs Rust offline, checks the exact output digest, and verifies the emitted program with the shared symbolic checker. A different HiGHS version or platform can select another solution on a tie. Use `--live` to read source bodies from the local archive or `--programs PATH` for another exported snapshot.

The default replay exercises one pass in each of 34 cases. The two chain replays follow all 28 changed intermediates in trial 124 and the first 35 changes in trial 199, checking each digest. Steps 11 and 16 of trial 124 exhausted the time budget without changing the parent. The replay keeps those parents in place and gives the other passes a generous budget so the experiment does not depend on reproducing a wall-clock timeout.

## What worked

Each line compares a frozen parent against its own child. Program names are SHA-256 prefixes. Matrix indices in this section start at zero.

| Parent | Score change | Child | Change |
| --- | ---: | --- | --- |
| `3a95f1e164fcb8dc` | 61,681 → 61,680 | `503c08d00175cb06` | Rotate two live terms and advance an addition |
| `503c08d00175cb06` | 61,680 → 61,679 | `c68dff7c74d1e7c8` | Bypass one input copy used by a distant relay |
| `c68dff7c74d1e7c8` | 61,679 → 61,678 | `67388411fb40e68b` | Swap contracted labels 4 and 6 on two tiles |
| `67388411fb40e68b` | 61,678 → 61,677 | `0b5a449769a85ac2` | Two compatible swaps, 4 with 10 and 5 with 8 |
| `67388411fb40e68b` | 61,678 → 61,677 | `91dc269b69c8cdb4` | An alternative cycle 11 → 4 → 5 → 11 |
| `31cbaf4526b97ca5` | 61,671 → 61,670 | `b6a2b811cbc3fbb3` | Reroute reductions for six outputs with 19 outside tier switches |
| `2be2daf7c9a7ebd1` | 61,662 → 61,661 | `e9f77536bbf72bf4` | Choose 79 simultaneous edits and 11 explicit tier switches |
| `72efc2fa3b4cd289` | 61,651 → 61,650 | `9af2fe2e57ede0bf` | Graft one branch and switch two tiers after two neutral forks |

The early rotation and copy removal were independent discoveries on the same frozen 61,681 parent. Applying them in the reverse order through `afc486d4f8315036` produces the identical 61,679 text. The tile changes relabeled products in rows 5–9, columns 0–7 and rows 0–4, columns 8–15. The first swap changed 160 products, the pair changed 320, and the cycle changed 240. All three kept the sequence of opcodes unchanged. The cycle on the alternate 61,677 branch became an ancestor of subsequent records.

The six-output flow model moved a merge in output (13, 14) about 95 instructions earlier. That result suggested a simpler move, called a graft in the code. Remove a branch from one addition and insert it before another read of the same output. The displaced terms may have disjoint lifetimes. One such move reproduced the one-point saving on the same parent with a different assignment, `196ce39d84ace180`.

### A controlled test of carrying over neutral changes

Trial 124 started at `2ba7b610fc68a8cb` with score 61,662. After 27 changes that preserved the score and two unchanged passes, the final pass saved one point. The table repeats just the graft search in range `[10006,10406)` with seed 35055 and the same original price table. Each input scored 61,662.

| Starting state | Input | Best verified output |
| --- | --- | ---: |
| Original | `2ba7b610fc68a8cb` | 61,662 |
| Immediately before the last neutral pass | `0d16d9756559b8fd` | 61,662 |
| Immediately after it | `2be2daf7c9a7ebd1` | 61,661 |

The final graft used two explicit tier switches and produced `a3b93fcd7394f341`. The original broader search with its preference for neutral edits also tied on the first input. These controls describe the chosen search, with no assertion that a better search would have missed the same improvement on earlier parents.

[Seven alternating timing pairs](benchmark.json) on the last input produced the same digest with the LP rounding heuristic and the direct integer model. Median time was **67.35 ms versus 5.178 s**, or **76.88×** on this case. Both paths use Rust and HiGHS. The ratio measures the solver choice. The timed interval includes parsing the current program and prices, proposal generation, model construction, optimization, physical emission and Rust replay. Process startup, file and archive access, and Python validation run outside that interval. The machine was shared.

### A second control across workers

The fragment worker reached 61,651. The forks worker made two successive changes that preserved the score. Trial `a4-039` applied a graft to the second fork, saving one point in 0.71 s. Its LP became integral after five rounds of adding violated capacity constraints. The optional integer refinement never ran on this pass.

Trials 193–198 repeated the search with the same prices from the fragment program and a longer solver budget. Both columns use `--moves yq`, seed 34562 and the whole program. Only the cutoff for the estimated change in rent-adjusted cost differs. The cells show verified scores.

| Input | `--limit -1.51` | `--limit -0.51` |
| --- | ---: | ---: |
| Fragment program `4c95432a3a360752` | 61,651 | 61,651 |
| First fork `313c26d4d74f094a` | 61,651 | 61,650 |
| Second fork `72efc2fa3b4cd289` | 61,650 | 61,650 |

The narrower menu reproduced `9af2fe2e57ede0bf` exactly. The wider menu found distinct grafts on the first and second forks, giving `4920d2a72520ed50` and `fef88773bf72557a`. One neutral step sufficed with that menu. This comparison tests a specific search and price table.

The workers then reversed roles. Trial 199 made a chain of score-preserving changes starting at `9af2fe2e57ede0bf`. The forks worker continued from its 35th child, `f19209f934adfc6c`, to reach `63d7fdcffd03e711` at 61,649. The `fork-source` replay ends at the 61,650 handoff.

### What transferred prices changed

The same fixed graph `ccef0c5417fabfa4` at 61,658 reached 61,657 with five tier changes using either its own prices or prices transferred from `a894f501312e669e`. Both runs produced `35286e8f8eb1ae8a`. A separate full allocation run had already found that score. The fixed-graph certificate independently establishes the lower bound.

In another retrospective test, the 61,656 program `10b377339735fe8f` offered 190,068 graft variants. Its own prices left 424 candidates after filtering and the final score tied. Prices from a later program `806771d75d54aca2` left 2,884 candidates. Two compatible grafts and seven tier switches yielded `7e7f186e9a33bea2` at 61,655. An earlier price table from `a894f501312e669e` left 2,753 candidates and tied. All three runs used identical graph, menu and solver settings. This test demonstrates sensitivity to the reference and uses hindsight.

## Search model

For each value, let `[a,b)` be its lifetime, `w` its total reads and `z` its tier. A last read can share its physical slot with a write at that instruction. Cost is `w*z` and capacity is `2*z-1` slots. At a proposed tier the solver ranks a lifetime with

```text
w*z + prefix_rent[z,b] - prefix_rent[z,a]
```

The prefix sums come from the capacity prices in an allocation certificate. Across changed traces the solver aligns gaps by the rank of the preceding non-copy instruction. Each old gap gets four subintervals for inserting or repositioning instructions. Equal rent splitting is the default. `--phase 0` through `--phase 3` put the whole charge at one subinterval. This preserves the prices of unchanged old lifetimes.

* [Graph changes](src/trace.rs) retire affected intervals and create replacements. Each substitution claims its rewritten operands and instruction slots. Conflicting edits cannot both be selected.
* [Grafts](src/offers.rs) move a branch of the reduction tree into another addition. The `q` generator can change a distant merge. The `y` generator specifically tries earlier merges of a term previously used at the root.
* [The joint LP](src/model.rs) starts at the parent's occupancy. It charges signed changes in actual read cost and links optional tier switches to each live interval. A replacement has a default tier, so the switch count need not equal the number of different physical addresses. Large unpriced capacity rows can be deferred with `--cuts`. Every omitted row is checked against the solution and violations are added before reconstruction.
* [The reduction model](src/model/inventory.rs) lets every product send one value. An active addition receives two and sends one. Each output delivers one value to exit. Strictly increasing times and single consumption give valid binary trees for integral flows. The event and tier menus restrict the search.
* [Tile permutations](src/panels.rs) route the same contracted label to both operands and preserve all sixteen labels in each output. Additional modes try arbitrary cell subsets or independent permutations of three labels across six tiles.
* [Donor fragments](src/donor.rs) replace compatible sections of a program. The default matches live partial sums exactly. `--aggregate` matches the set of formed products and counts of partials for each output, allowing a different partition of those terms. `--align` tries to keep a longest common subsequence of operations at the old times.

The filters, transferred rents, floating-point optimization and rounding only guide candidate generation. The Rust worker recomputes every changed program, verifies the classical multiplication identities, assigns physical addresses, emits IR and scores it again. The archive checks every submission independently. Allocation certificates concern fixed operation order and read dependencies. No global optimum over programs follows from these experiments.

## Live experiments

```sh
# Start from an existing archive with the specified source program.
# Omit --submit for a dry run. Choose a new output directory per experiment.
"$bin" --parent 31cbaf4526b97ca5 --inventory 6 --width 2 --size 3 \
    --distance 18 --first 5393 --stop 6193 --seed 34834 --shift \
    --cuts 30 --rounding 18 --seconds 60 --expect b6a2b811cbc3fbb3 \
    --out "$d/work/priced/inventory-example" --submit --brief

"$bin" --help
```

The CLI uses `--parent` to freeze a live input and `--reference` to select the source of the prices. Without an explicit parent it reads the current best once. Use `--file`, `--reference-file`, `--donor-file` and `--cert` for offline inputs. The output directory receives one JSON log and the changed IR files. `--brief` updates the shared lane and should be used by one worker per lane. Each pass advances the seed by 17. `--chain` carries a result into the following pass.

[CLI summary](usage.txt) lists the available generators. `--limit` filters an edit by estimated change in rent-adjusted cost. `--slack` and `--choices` control tier menus, and `--radius` restricts switches of existing lifetimes. `--shift` transfers positive capacity rents into the objective with explicit slack variables, adding a constant over feasible solutions. LP rounding repeatedly disables the lowest sixth of fractional choices. `--focus` rewards graph edits on ties while retaining a small penalty on tier switches. `--neutral` rewards both. `--seconds` is a soft solver budget checked between solves.

If a separated LP offers at least one point and rounding misses it, `--polish` tries a restricted integer solve for up to two extra seconds. It keeps variables that took a positive value in a separated LP and alternative tier switches on those lifetimes. Failure of this smaller model does not exclude other improvements.

[Trial ledger](trials.jsonl) records the settings and archive receipts for the price worker, including neutral, unchanged and incomplete passes. Each row gives the starting parent and reference, search arguments, best returned score, total solver-worker seconds and ordered receipt numbers. The improvement entries give zero-based step, digest prefix, score and archive status. The `relaxation_incomplete` count flags 257 passes whose final solve was fractional, still needed capacity cuts, or lacked a feasible primal solution. It overlaps the other counts. Full history depends on the evolving live archive. Use the smaller digest-pinned replay suite for offline checks.

[Audit](audit.py) cross-checks receipts against the [checkpoint ledger](../receipts.py) beginning with `results/ledger.json.gz`, including parent order, scores, statuses and elapsed worker time. It also checks the links from the replay suite to the original trials and recomputes the benchmark medians and ratio. Pass `--live` to check against the local archive instead. This checks recorded outcomes. The replay above constructs fresh programs and verifies their arithmetic.

## Trial outcomes

The 758 trial settings produced 3,171 submissions and one solver error before submission. Of the 87 improvements over their immediate parents, seven established a new shared record, 71 added a different program and nine rediscovered a known program. Many trials start from the same parent or follow a neutral chain. The counts measure individual outcomes and cannot be summed as cumulative savings.

| Trials | Submitted passes | Improved | Equal score, changed text | Unchanged |
| --- | ---: | ---: | ---: | ---: |
| `t` individual experiments and chains | 2,616 | 26 | 663 | 1,927 |
| `a1` fixed graph, transferred prices | 165 | 32 | 0 | 133 |
| `a2` grafts and tier changes | 102 | 26 | 0 | 76 |
| `a3` wider graft search | 76 | 0 | 0 | 76 |
| `a4` branch and root grafts | 212 | 3 | 0 | 209 |
| Total | 3,171 | 87 | 663 | 2,421 |

The four scans used different sets of nearby archived parents. Their improvement rates do not isolate the effect of any one option. The `a4` scan produced the 61,650 record. Trial `a4-198` encountered a HiGHS solve error after presolve reconstructed an infeasible solution. It has no archive receipt. The optional refinement now retries the original constraints with presolve off. Trial 202 allowed more time on that parent, retried the 111-variable problem, and kept the verified 61,653 parent. The `presolve-retry` replay checks that outcome.

The ledger includes unsuccessful approaches. Trial 21 retained 7,875 long-distance relay candidates without improving its parent. Bounded reordering of short blocks and local repair of individual changes also gave no improvement in trials 30–45. Among submitted passes the `polish` field records 145 attempts at restricted integer refinement. The solver reported 139 infeasible subproblems and six time limits. None improved the score. These outcomes are scoped to those search settings.
