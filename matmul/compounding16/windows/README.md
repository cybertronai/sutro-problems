# Resynthesizing 16×16 multiplication windows

The search accepts a classical matrix product with 512 inputs, 4,096 products, 3,840 additions, 256 outputs, copies of inputs and single-use arithmetic results. Lower read cost is better. The archive verifies the entire physical program after combining changes.

## Native Rust experiments

Run these commands at the repository root with Cargo, Rust 2024 edition and a C++20 compiler. The Rust executable selects programs, proposes edits, calls the existing C++ resynthesis queue in process, packs changes, assigns addresses and verifies the complete program. A submission to the shared archive also runs the repository's independent interpreters for previously unseen programs.

```sh
manifest=matmul/compounding16/windows/rust/Cargo.toml
cargo build --release --manifest-path "$manifest"
cargo test --release --manifest-path "$manifest" -- --test-threads=1
b=matmul/compounding16/windows/rust/target/release
w=matmul/compounding16/work/windows
SUTRO_WINDOW_ORIGINAL_BOUND=1 "$b/sutro-windows" sweep --output "$w/first"
"$b/sutro-windows" chain --width 18 --seed 23204 --limit 2 --distance 15 \
    --budget 19500 --stride 4 --extra 1 --uphill-only --kind input --jitter 3 \
    --repair 25/44000/220 --output "$w/chain"
"$b/sutro-windows" campaign --rounds 4 --seed 7188 --output "$w/campaign"
"$b/sutro-windows" spread --walk --width 18 --budget 24000 --stride 3 \
    --seed 82431 --rounds 4 --repair 24/37000/350,33/84000/222 --output "$w/spread"
"$b/sutro-windows" spread --kind order --walk --width 17 --siblings 2 \
    --budget 20500 --stride 4 --seed 84625 --rounds 3 --flow 5/6/1 \
    --repair 24/37000/185,33/84000/100 --output "$w/branches"
"$b/sutro-windows" copies --pair --count 128 --width 24 --seed 80001 \
    --budget 29000 --toll 0 --probes 2 --output "$w/copies"
```

These commands read the supplied 62,036 seed. Pass `--parent FILE` for another IR, `--parent best` for the latest leader or `--parent SHA_PREFIX` for a registered program. The last two choices use the local archive. Add `--submit` for a live run. With submission enabled the default parent becomes the current leader. `--diverse` samples the leading 32 programs in one quarter of rounds when using the current leader. JSON lines go to standard output. `--output` also saves the emitted IR files and appends to `steps.jsonl`. Each candidate carries its SHA-256 digest and read score. `--jobs` defaults to four workers.

The first sweep finds 199 improving intervals among 10,490 starts and packs 41 disjoint changes for 61,995. The expected SHA-256 begins with `af27abbae1f81604`. The library also exposes `sutro_windows::repair` for targeted searches after another optimization changes the trace. For example, the input-copy lane combined a Rust product relocation pass with 31-operation window repairs to reach 61,725 (`d08d202630d20411`).

### Matched timing comparison

Run `"$b/window-bench"` after building both binaries. The harness compiles the historical C++ worker and uses the previous Python wrapper only as an offline baseline. Each pair uses the same seed, four workers, starts, policy, budget and acceptance criteria. Execution order alternates in an ABBA pattern and discards the first round in each process. The harness checks the child digest, score and all solver counters. The following wall times include parsing, search, assembly and local scoring, excluding archive submission and independent replay.

| Starts | Width | Queue budget | Measured rounds per driver | Python mean | Rust mean | Python / Rust |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 12 | 6,000 | 10 | 73.97 ms | 6.75 ms | 10.96× |
| 512 | 18 | 19,500 | 8 | 189.36 ms | 106.34 ms | 1.78× |
| 128 | 31 | 68,000 | 4 | 434.39 ms | 339.82 ms | 1.28× |

The original samples and digests are in `rust/benchmark.jsonl`. A shared machine and three workloads limit generalization. The C++ queue consumes more of the time on wide searches, where driver overhead matters less. One 45-operation Rust sweep of 2,111 starts used 114,074,545 expansions in 55.54 seconds and improved 61,727 to 61,726 at [9161, 9206), producing `b1291fdde8398fb9`.

A second run after the later changes reproduced every configuration, digest, score and solver counter in the first run. Its measurements are in `rust/benchmark-repeat.jsonl`.

| Width | Python mean | Rust mean | Python / Rust |
| ---: | ---: | ---: | ---: |
| 12 | 81.09 ms | 8.96 ms | 9.05× |
| 18 | 223.11 ms | 133.91 ms | 1.67× |
| 31 | 467.41 ms | 374.57 ms | 1.25× |

The `--siblings N` option lets several branches choose different combinations of edits from one initial search. Each branch has its own objective and tie-breaking stream. The driver runs all follow-up repairs on that branch's actual program. `--recompute` repeats the initial search independently for each branch. The JSON rows report zero new starts and `reused=true` when a branch uses existing offers.

Run `"$b/window-bench" --siblings` to compare these variants directly in Rust, without the archive. Four branches from the same 61,722 program produced identical digests, scores, parent links and patch lists. Four measured rounds per mode produced 16 complete programs each. Recomputing took 14.39 seconds and 43,904 searched intervals. Sharing took 10.05 seconds and 12,464 searched intervals, or 1.43× the program throughput. The matched sample in `rust/siblings.json` uses the same interleaving and warm-up rule as the earlier comparison.

Optional `--flow FIRST/LAST/WIDTH` applies the shared Rust interval circulation solver to each completed child. The solver tries pairwise tier changes between FIRST and LAST, up to WIDTH tiers apart. For example, `5/6/1` tries the tier 5 and 6 pair. A further improvement is emitted and submitted as a separate child. The original window candidate remains available for replay.

### Replaying record changes

`rust/records.json` contains each recorded Rust window improvement with its starting parent, plan, branch, random seeds, intermediate program hashes and strict intervals. Run `"$b/window-records"` to regenerate the listed changes from the frozen checkpoint. Passing scores restricts the replay to those records. The optional `--live` flag reads parents from the local database. Replay runs offline and checks each regenerated hash, symbolic score, strict interval list, number of edits and solver seed.

```sh
"$b/window-records" 61721 61720 61719
"$b/window-records" --neighbors 61690 61689 61688
```

In the second command the initial spread changes the prices of some product operands. The driver aligns products by matrix coordinates, samples pairs of affected tiers and tries equal-cost interval placements using the shared Rust flow solver. `--rotate N` permits up to N cycles per selected pair. Live runs archive the new placements separately. The following strict repair samples windows around both the displaced products and the changed lifetime endpoints.

The `--neighbors` control tests the successful start and up to 24 earlier and later starts on each intermediate program using the same repair policy, seed and state cap.

| Target | Seed | Winning interval | Original hits | After spread | After rotation |
| ---: | ---: | --- | ---: | ---: | ---: |
| 61,690 | 84747 | [1758, 1782) | 0 / 49 | 0 / 49 | 2 / 49 |
| 61,689 | 84748 | [1663, 1689) | 8 / 49 | 7 / 49 | 7 / 49 |
| 61,688 | 84755 | [1641, 1667) | 0 / 49 | 1 / 49 | 1 / 49 |

These are three selected records in one short region of the trace. Only the first region had hits exclusively after rotation. In the second, the original trace already had other successful starts. The third change was available immediately after the spread pass. Some searches reached the state cap, and inserting copies can change the operations at a numeric position.

For further targeted experiments, `--focus 1520-1900,2020-2900` keeps initial windows whose center lies in one of the inclusive ranges. `--follow 24/37000/100,33/84000/36` adds strict searches around recently successful windows. Each triple gives a width, per-start budget and radius in instructions. The driver maps earlier positions into the changed program by arithmetic operation counts.

A retrospective extension of seed 84747 added `--follow 26/48000/145,24/37000/145,33/84000/80` after the 24-operation repair. It found eight hits in 291 starts on 61,690. The packed repair at [1641, 1667) reached 61,689 with digest `a47988128ab6412a`. Later passes on that child found no additional improvement in 686 starts, of which 104 reached the cap. This tests the follow-up mechanism on a region already known to yield another improvement.

### Costlier intermediate programs

`chain` keeps edits that change a tier charged at a distant operation. `--extra 1 --uphill-only` permits selected windows to spend an additional unit. `--limit` caps the number of such changes. A repair list specifies width, queue budget and maximum sampled starts in each subsequent strict-improvement pass. The command above demonstrates this on the seed. To regenerate the two measured paths from the frozen archive and check their exact IR against independent interpreters, run the following command after the Rust build.

```sh
python3 -BSm matmul.compounding16.windows.uphill
```

| Seed | Parent | Costlier child | First repair | Second repair |
| --- | --- | --- | --- | --- |
| 23204 | 61,734 `5bd0deef` | 61,736 `b5acea55` | 61,733 `47f41ae6` | |
| 23313 | 61,732 `285039c6` | 61,735 `fe663f38` | 61,732 `52eaca05` | 61,731 `64d8e7aa` |

The first path spends one unit each at [3616, 3634) and [3988, 4006). Repairs at [3602, 3627), [3973, 3998) and [4093, 4118) save three. The changed program yielded 28 strict hits among 118 sampled 25-operation windows. On the original 61,734 parent, the same repair policy, random seed and 44,000-state budget found none across all 710 starts from 3560 through 4269. Of those, 63 hit the budget. This region and both paths were selected after observation. This shows one useful escape from a bounded search. It does not establish a success probability or an optimality bound.

Later one-point perturbations of 61,681, `3a95f1e164fcb8dc`, illustrate a limitation. Seeds 85108–85159 tested 182 branches at widths 18 and 16. All reached 61,682 before repair. The flow solver recovered the lost point in three branches, and a 24- or 26-operation repair recovered it in the other 179. The resulting 182 ties had 174 distinct digests. The final 31- or 33-operation pass found no gain in 6,094 starts. There were 2,522 local improvements during the earlier repair phase, all spent recovering the original cost.

### Neutral changes and targeted repairs

`spread` gives strict savings priority, then ranks equal-cost windows by how far the product identities move. A weighted interval schedule selects disjoint candidates. The driver colors and verifies the combined program, then samples strict repairs around the changed operations. `--walk` continues from the lowest-cost verified child of the previous round, switching to a better live leader when using `--parent best`. To try costlier changes use `--extra 1 --uphill-only --limit 3`. This still accepts strict improvements, skips ties and permits up to three windows each costing one additional point.

| `--kind` | Selection objective |
| --- | --- |
| `both` | Product displacement with extra weight on changes across pairs of inner indices |
| `order` | Number of displaced products and total displacement |
| `pairs` | Crossings between pairs of inner indices |
| `boundary` | Repricing values across window boundaries |
| `fees` | Changes in the two input prices paid by each product |
| `edges` | Changes in adjacent product identities |
| `remote` | Number of affected distant lifetime endpoints, with extra weight for the requested flow tiers |
| `dense` | The same initial packing as `order`, then prioritize repeated operands and expensive sums in repairs |
| `cluster` | Shorter gaps across the window boundary between products sharing either raw input |

With `--kind dense`, the repair pass samples up to six times the requested number of starts. Each window gets one point per arithmetic operation and two points per sum that reads both operands above tier one. For each distinct multiplication operand read $n$ times at tier $t$, add $\max(0,(t-1)n-t)$. This estimates the benefit of staging a replica at tier one while ignoring competing uses of that slot. Add uniform integer jitter from zero to the window width and take the highest priorities, avoiding starts closer than one sixth of the width where possible.

```sh
"$b/window-records" --density 61721 61720 61719 61716 61712 61711 61709 61708 \
    61706 61703 61701 61699 61697 61690 61689 61688
"$b/sutro-windows" spread --kind dense --walk --width 16 --budget 17000 \
    --stride 4 --seed 85000 --rounds 2 --repair 24/37000/185,33/84000/100 \
    --flow 3/8/2 --rotate 12 --output "$w/dense"
"$b/sutro-windows" sweep --kind dense --width 37 --budget 110000 --extra -1 \
    --count 450 --seed 85160 --policy 0,1,55,2,20,0,0,0,0,0,0,0,0,7,6,6,1,2,2
```

The first command compares the priority before jitter against every start of the same width on each immediate parent. It counts strict follow-up repairs only and assigns half weight to ties. Among these 16 earlier successful repairs, 15 were above the median and eight above the 90th percentile. We designed the score after inspecting these examples. The comparison measures how it ranks those examples and cannot establish improvement on new runs.

Two live `dense` runs from 61,682 used seeds 85000–85047. The first combined 16-operation changes with 24- and 33-operation repairs. The second combined 18-operation changes with 26-operation repairs. Together they searched 138,206 intervals and verified 95 complete programs in 130.74 seconds without a strict gain.

In a direct `sweep` the `dense` objective ranks all permitted starts and takes up to `--count`. It can be combined with a restricted focus range, stride or paired index filter.

The `cluster` option compares the distance to the previous and next use of every matrix input affected by the window. It measures distance in product positions so that copies do not distort the comparison. The packing objective counts only decreases in the two gaps crossing the boundary, with gaps clipped to 16. After packing, the repair sampler targets the actual endpoints of shortened gaps, including changes inside the edits. Seeds 85048–85107 yielded 116 verified programs across 172,850 starts in 120.05 seconds with no improvement on 61,682.

Run `"$b/window-control"` with the system `xz` utility to regenerate three paths from the frozen 61,722 parent. The replay uses the same Rust search executable without archive writes. It checks all ten SHA-256 digests, symbolic scores, address assignments and the two matched controls below. The underlying seed and commands are in `rust/src/bin/window-control.rs`.

* Seed 81193 used 138 neutral 17-operation changes with distant lifetime endpoints. The 24-operation phase found no improvement. One 33-operation repair at [2799, 2832) then reached 61,721, `7f53d51a863646eb`.
* Seeds 82431–82434 produced four neutral 18-operation passes, changing 2,072, 1,960, 1,983 and 2,082 of the 4,096 product positions. Only 4, 6, 2 and 4 positions changed their pair of inner indices. A 24-operation repair at [2573, 2597) reached 61,720, `f9cb7a0912f99a0e`.
* Seed 82791 moved 1,915 product positions through 414 neutral 16-operation changes. A repair at [8310, 8334) reached 61,719, `028a34075c1f9ba8`.

For each of the first two paths an additional direct comparison used identical numeric start ranges on the original and changed programs. This tests contiguous regions around the observed gains. The comparison uses all starts in each region and can choose a different winning repair from the sampled run.

| Parent and neutral arm | Starts inclusive | Width and budget | Strict hits | Starts reaching cap | Expanded states |
| --- | --- | --- | ---: | ---: | ---: |
| 61,722 original | 2650–2980 | 33 / 84,000 | 0 | 114 | 9,522,646 |
| 61,722 after 138 changes | 2650–2980 | 33 / 84,000 | 6 | 110 | 9,936,953 |
| 61,721 original | 2420–2730 | 24 / 37,000 | 0 | 14 | 2,712,621 |
| 61,721 after four passes | 2420–2730 | 24 / 37,000 | 17 | 21 | 2,152,189 |

Both regions and seeds were chosen after finding improvements. Copies may be added or removed, so a numeric start can cover different products across arms. Overlapping successful starts usually represent the same opportunity. Each changed arm saved just one point when the hits were packed.

### Repair policy probe

Run `"$b/window-probe"` to compare 32 search policies on the nine archived parents in `rust/probes.json`. The inputs are from the frozen checkpoint, and `--live` can instead use the local archive. Each case tests the original successful start and 12 nearby starts. All 117 starts are internal searches. The probe does not assemble or submit whole programs. The recorded measurements are in `rust/probe-lines.jsonl`.

| Policy | Original starts recovered | Successful starts overall | Expanded states |
| --- | ---: | ---: | ---: |
| Standard repair | 9 / 9 | 31 / 117 | 2,076,246 |
| Prune scratch copies that cannot save directly | 9 / 9 | 36 / 117 | 2,086,775 |
| Stage a copy just before use | 9 / 9 | 34 / 117 | 2,265,604 |
| Depth cap 64, moving band 12, eager mode 4 | 1 / 9 | 9 / 117 | 109,139 |

These are retrospective probes of selected wins. The offsets overlap and the original policy was used to find the examples. Subsequent live searches on evolving parents also illustrate the trade-off. One fast capped run searched 157,472 intervals in 29.32 seconds without a win. The following full-depth run used the direct-savings scratch filter and found a 33-operation repair at [9877, 9910) for 61,704 → 61,703, `abce78c9f4d47d6d`. That run covered 38,260 intervals in 51.48 seconds.

Run `"$b/window-probe" --guides` to test 24 additional configurations, including the same baseline, on exactly the same examples. The results are in `rust/guide-lines.jsonl`. Adding the tier-one contention estimate to scratch filter 2 recovered all nine known starts and reached 38 hits in 117 starts, with 2,013,289 expansions. The estimate disables incremental updates. Its worker took 5.98 seconds during the probe, compared with 3.20 seconds for the baseline. The additional hits came from overlapping nearby starts. The parent-derived queue estimate alone did not change the baseline expansion or hit counts on this sample.

Four direct `dense` sweeps from 61,681, seeds 85160–85163, tested 1,770 starts at widths 37, 44, 32 and 49 in that order. All used scratch filter 2. Widths 44 and 49 also used the tier-one contention estimate. No search found a strict gain after 74,801,209 total expansions in 52.24 seconds. Of these starts, 1,124 hit a state cap, including 229 of the 235 widest windows.

On the same score, subsequent runs used seeds 85164–85185. Two searches around changes of paired inner indices considered 80 starts at width 72 and 120 starts at width 58. They reached the state cap at 60 and 90 starts, respectively, and the 72-operation run skipped 14 unsupported intervals. A further 47,945 starts combined equal-cost perturbations with targeted repairs using the contention estimate. The 53 verified candidates all tied at 61,681.

### Input-copy changes

`copies` stages a copy before a consecutive run of users or folds an existing copy into its source and reprices the surviving definition. `--pair` looks for another value releasing a slot during the conflicting lifetime. Each pair has different source symbols and distinct target tiers. The driver prices the combined reads, computes the overfull cuts on the changed trace and searches windows containing every conflict. `--toll` bounds the cost increase before repair. The default `--extra -1` requires a strict improvement overall. An uncolored intermediate assignment is an internal solver state. Only complete, colored and verified children go to the archive.

`--kind partial` instead exchanges consumers of overlapping partial sums for one output. Both summands are already available at the earlier read. Reversing their retirement order can change which tier is occupied near a later repair. The paired variant can move an additional value to free an overlapping slot.

## Historical controls

Read-only replay uses Python's standard library and the repository's two interpreters. The original control driver is retained for reproducing the historical measurements.

```sh
python3 -BSm matmul.compounding16.windows.replay
python3 -BSm unittest matmul.compounding16.windows.test_windows -v

w=matmul/compounding16/work/windows
mkdir -p "$w"
g++ -std=c++20 -DSUTRO_WIDE -O3 -march=native matmul/compounding16/windows/search.cpp -o "$w/search"
python3 -Bm matmul.compounding16.windows.control --output "$w/repeat"
```

The control run recomputes 24 full passes across six trajectories. Its compressed IR bundle allows replay without a running archive.

## Paired control at 61,943

The direct arm uses `420b22e41015e`. The second starts from a single equal-cost rewrite of that parent, `08e33c7b4e9f2`. A 12-operation sweep selected 510 disjoint zero-delta windows. The resulting program contains 68 additional copies. Its read fees changed as follows.

| Read | Direct | After the rewrite |
| --- | ---: | ---: |
| Copy | 20,246 | 20,346 |
| Multiply | 18,465 | 18,271 |
| Add | 19,060 | 19,154 |
| Output | 4,172 | 4,172 |
| Total | 61,943 | 61,943 |

Both arms tested every start at widths 16, 19, 23 and 25, in order, allowing 25,000 queued states per interval. They used four workers, scratch through tier 3, the original lower estimate and no search jitter. A pass selected only strictly improving changes. Ties used the same seed in each pair.

| Seed | Direct final | Rewritten final | Direct expansions | Rewritten expansions |
| --- | ---: | ---: | ---: | ---: |
| 731 | 61,940 | 61,936 | 141,104,754 | 133,070,895 |
| 732 | 61,940 | 61,936 | 141,111,069 | 133,067,822 |
| 733 | 61,940 | 61,936 | 141,118,803 | 133,069,742 |

Each direct run scored 61,943 → 61,942 → 61,940 → 61,940 after those four passes. Each rewritten run scored 61,943 → 61,942 → 61,940 → 61,936. Across three seeds the combined reductions were 9 and 21 respectively. The rewritten arm tested 126,918 intervals versus 126,099 and expanded 399,208,459 states versus 423,334,626. Measured wall time summed to 106.94 and 112.54 seconds respectively on a shared host. The initial equal-cost rewrite took another 0.44 seconds outside the matched runs.

These are three tie-breaking seeds on **one selected pair**. One arm was already known to yield 61,936 when the comparison was designed. The comparison measures this particular branch and gives no general win rate for neutral rewrites. The longer parent receives more starts under an all-start policy. Both `paired.json` and `control_programs.json.gz` are included. Replay checks all 15 distinct IR programs, the bundle checksum, score trajectories, pass sizes and aggregate counters. Recompute the control to measure solver work independently.

## Search model

The native process handles half-open windows indexed by SSA definitions starting at 512. Values that span a window keep their tiers and consume slots throughout. Crossing writes keep the original symbolic value and tier. Arithmetic trees are cut at the two boundaries. Within each tree, the queue can choose any ordering of its products and any pairing of partial sums.

A state tracks pending multiplication and copy masks, a mobile replica per input and the sorted live partial tiers of each tree. A read releases a dying value before assigning the destination. The input model can discard transient copies, choose cheaper surviving aliases and create scratch copies. The fixed-copy variant preserves each input read identity and allows the original copies to move subject to their dependencies.

The queue retains the cheapest history reaching each state. Its lower estimate considers input staging, tier-one conflicts between multiplication operands, and partial-sum read costs. Optional ordering heuristics and the per-window budget trade search coverage for time. A budget stops the next expansion after a threshold, so the final expansion can insert several extra states. The first accepted complete local reconstruction per start is available for packing.

The Rust driver chooses a maximum-saving subset of disjoint intervals, optionally adds equal or higher-cost disjoint variants, removes unused copies and assigns physical addresses within the chosen tiers. It verifies the complete program before archive submission. A failed search gives no proof of local or global optimality.

## Wider searches

The leading trajectory mixed these windows with changes from the other research lanes. Three examples from different parents show where larger interventions helped.

| Parent | Search | Verified child | Changed SSA interval |
| --- | --- | --- | --- |
| 61,753, `e0477600707f` | 72 instructions near changes of paired inner indices, 700,000 states | 61,752, `88163cc82c82` | [4443, 4515) |
| 61,740, `3554a3bbd896` | 44 instructions with shared slots for outgoing copies and partial sums | 61,739, `7e9fc747aff6` | [662, 706) |
| 61,738, `b7958d922bf5` | 23 instructions with shared slots at both boundaries | 61,737, `fa8442f419de` | [988, 1011) |

The last change eliminated one copy and changed the read fees by −1 for copies, −3 for products and +3 for additions. Final reads were unchanged. More starts rarely guaranteed more progress. The 72-instruction sweep found just one strict improvement in about 25 seconds. Later sweeps on different parents exhausted many of their budgets and sometimes found none.

In an exploratory probe, 15 previously successful 33-operation windows and 77 evenly spaced controls were rerun with a smaller budget of 75,000 states. An eager finish rule with no cap on unfinished outputs recovered 12 of the 15. Limiting the search to one or two active output groups recovered only one. These starts were selected using earlier results. Their hit rate cannot estimate performance on unselected windows.

### Boundary pricing

By default, the value and tier on each side are preserved. Optional matching changes the assignments. The solver computes when each free slot will be needed by the exterior again. Longer-lived partials receive the first choice among feasible slots. The test for enough later slots uses nested deadline sets. Incoming slots use the analogous release times in reverse. Each new price includes every read charged before or after the interval. Copies with many later reads use separate unit-weight matching layers to estimate the remaining bill. The final copy pays for all of its uses in one assigned tier.

Disjoint instruction intervals can still compete for the same exterior capacity. Call `pack::compatible` after `pack::select` in Rust, or `assemble_compatible` after `select` in the historical Python interface. This checks the combined assignment, retrying smaller batches in descending order of savings if necessary. A change that fails even in isolation raises an error. On the included seed, the two ranges [604, 624) and [624, 644) from the regression test are separately feasible but exceed tier 1 together. The fallback keeps the cheaper program at 62,035.

The search assumes 31 tiers at most, one mobile input replica per symbol in flexible mode, up to 128 distinct incoming assignments, and at most 64 raw symbols and 64 arithmetic leaves per interval with `-DSUTRO_WIDE`. Unsupported intervals are counted separately. The optional spanning-value experiment first changes one tier across both boundaries, then tries to repair capacity in the interior.

### Historical command equivalents

These offline examples use the included seed and leave the archive unchanged. The reverse binary starts from required output values. It undoes additions and products, activating operands at the last forward read. Mode 6 may remove interior copies or introduce scratch obligations.

```sh
g++ -std=c++20 -DSUTRO_WIDE -O3 -march=native matmul/compounding16/windows/reverse.cpp -o "$w/reverse"
python3 -Bm matmul.compounding16.windows.search --output "$w/backward" --exe "$w/reverse" \
    --width 19 --budget 21000 --seed 1200 --extra 0 --neutral 220 --stride 4 --offset 1 \
    --policy 0,1,55,1,14,0,0,0,0,6 --label "Build backwards from the outputs"
"$b/sutro-windows" sweep --output "$w/paired-cut" \
    --width 72 --budget 700000 --seed 1183 --extra -1 --stride 7 --offset 4 \
    --policy 0,1,55,1,19,0,0,0,0,0,0,0,0,6,6 --paired-radius 21
"$b/sutro-windows" sweep --output "$w/shared" \
    --width 23 --budget 51000 --seed 1213 --extra -1 --stride 2 \
    --policy 0,1,55,1,17,0,0,0,0,0,0,0,0,8,6,8,2,2,2
"$b/sutro-windows" chain --output "$w/compound" --seed 23201 \
    --width 17 --budget 19500 --stride 4 --distance 30 --limit 42
```

The compound driver first keeps rewrites that change the tier of a value used or defined far from the edited instructions. It maps those remote endpoints into the new program using the number of arithmetic operations encountered and searches again around them. This mapping is approximate when copies move. Each accepted step receives a separate IR file and complete replay.

The comma-separated `--policy` fields are positional. Supply at least the first four, then omit trailing zeroes.

| Position | Meaning |
| --- | --- |
| 1–4 | Cap active outputs, finish eligible sums eagerly, queue weight in thousandths, staging filter. A zero disables each option. Staging 1 prunes some low-value scratch copies. |
| 5–8 | Moving band for products and copies, expansion cap per depth, weight for a parent-derived cost estimate, experimental pressure estimate. |
| 9 | Bit flags for broadcasting a right input, pairing a left input with a copy, streaming a group and limiting products to a pair of inner indices. |
| 10 | Input graph. Zero is flexible, 1 preserves original reads and copy tiers, 2 also encourages early high-tier copies. Modes 3–9 fix subsets of the original graph. Reverse modes 0–1 keep all tiers, 2–5 free some interior tiers, and 6 uses a flexible copy graph. |
| 11–13 | Editable flank size around a fixed middle, maximum number of moved operations from each flank, optional redistribution of terms among partials for the same final output. |
| 14–16 | Highest outgoing tier to rematch, queue and estimate optimizations, highest incoming tier to rematch. Speed 6 combines bucket priorities and incremental estimates. |
| 17–19 | Additional vacant slots allowed per tier, outgoing replicas, incoming replicas. Replica mode 2 includes all eligible replicas. |
| 20–21 | Maximum tier movement for a value spanning both boundaries and permitted increase in its exterior read cost. |
| 22–23 | Require a different boundary price before accepting a neutral or costlier window. Mode 1 selects input replicas, 2 selects arithmetic values and 3 permits either. The last field sets the minimum distance to an exterior use or definition. Strict savings remain eligible. |
