# Sutro 16×16 arithmetic scheduling

The scheduler explores changes to the execution order, addition trees, and input copies. Each candidate is a physical-address program. The objective is the sum of read costs, including the 256 final reads. Lower is better.

## Run the Rust worker

Run these commands from the repository root. The group search, assembly, verification, archive access and experiment loop run in Rust. Four optional native C++20 workers handle larger window searches. The `repair` feature also links the windows crate's C++ solver for in-process follow-up searches.

```sh
d=matmul/compounding16
s="$d/schedule"
w="${SUTRO16_WORK:-$d/work}/schedule"
mkdir -p "$w"
export CARGO_TARGET_DIR="$PWD/$d/work/schedule/target"
cargo build --manifest-path "$s/rust/Cargo.toml" --release --features repair
bin="$CARGO_TARGET_DIR/release/sutro-schedule16"
for name in deadlines bridges pressure hybrid
do
    g++ -std=c++20 -O3 -march=native -Wall -Wextra "$s/$name.cpp" -o "$w/$name" || exit 1
done

# Three controls on the included seed. No running archive is needed.
"$bin" --replay smoke seed

# A single pure Rust experiment using the same parameters as the 61,694 run.
"$bin" shifted "$d/seeds/best_62036.ir" --engine cluster --orders 0 \
    --joint 22 --choices 4 --timing 1 --sample 3600 --span 60 --arity 2 \
    --guard 1 --maxloss 0 --routes 1 --width 3 --neutral 260 --visits 9 \
    --relay 2 --seed 573169 --motion 7 --loan 1
```

The first positional argument is a new run name. The second can be an IR file, a program hash prefix from a live or restored archive, or `best`. Each command writes `command.json`, `runs.jsonl` and any resulting programs to `$w/rust/NAME/`. Repeated commands need fresh names. A default build without `--features repair` supports pure Rust group search, the external workers, and the seven `core` controls. Run `"$bin" --help` for option names.

With an archive, the following command tracks the current leaders. Each sweep uses one worker. The time limit is checked between sweeps. The seed advances by 119 per sweep unless set with `--seed-step`. The current candidate becomes the next parent under `--chain`, with `--refresh 3` selecting the latest record every third sweep.

```sh
"$bin" pairs best --engine cluster --orders 0 --joint 22 --choices 4 \
    --timing 1 --sample 3600 --span 60 --arity 2 --guard 1 --maxloss 0 \
    --routes 1 --widths 2,3,4,5 --neutral 260 --visits 9 --relay 2 \
    --motion 7 --loan 1 --seed 571622 --repair 24 --repair-limit 116 \
    --repair-focus 1 --repair-budget 29000 --flow 1 --chain --refresh 3 \
    --repeat 24 --seconds 115 --archive
```

`--archive` submits every complete changed sweep and each successful follow-up as a separate child. The shared archive verifies the result before promotion. Local trials without this flag still check exact term sets, recolor the trace, parse the resulting physical IR again and check its read bill. The JSON `score` is the group or window result. `final_score` includes the optional tier rotations, resynthesis and flow passes when present.

The following search produced 61,683 from 61,684. It starts at the same archive parent and uses `--first-step 22` to reproduce the original seed sequence, width rotation and repair history. Seven sweeps preserved the objective. Sweep 29 saved one point. Omit `--first-step` for a new search starting at sweep zero.

```sh
"$bin" shifted_chain 7768f539b5ab0860 --engine cluster --orders 0 \
    --joint 22 --choices 4 --timing 1 --sample 1400 --span 60 --arity 2 \
    --guard 1 --maxloss 0 --routes 1 --widths 2,3,4,5 --first-step 22 \
    --repeat 8 --neutral 260 --visits 9 --chain --relay 2 --motion 7 \
    --loan 1 --repair-limit 130 --repair-budget 29000 --flow 1 \
    --seed 37115 --repair 24 --repair-focus 1 --pref 0 --walk 5 \
    --stage 17 --history 3
```

## Reproduce the measured results

[controls.json](controls.json) contains the arguments, parent hashes, expected child hashes and measurements. With the archived parent programs available, use `"$bin" --replay check all` for all eight controls. Use `core` for the first seven or a comma-separated selection such as `"$bin" --replay example cluster,shift`. These commands skip submission. To use a frozen result archive, first restore it into a new directory with the project's `restore` command, then export `SUTRO16_WORK` pointing there before building the native workers.

| Control | Before → after | Proposals | Child SHA-256 prefix |
| --- | ---: | ---: | --- |
| `benchShort` | 62,036 → 62,036 | 269 | `aaf13bdd5514bcf0` |
| `matchD` | 62,036 → 62,012 | 2,095 | `aa7d54f172533db6` |
| `match745` | 61,747 → 61,745 | 6,910 | `0aaff9e13b07e894` |
| `splitSeed` | 62,036 → 62,007 | 767 | `08cf04c6d0e4c264` |
| `hybrid` | 61,718 → 61,717 | 930 | `a0fd621b5bb22f1f` |
| `cluster` | 61,695 → 61,694 | 3,600 | `43582175c26b9458` |
| `shift` | 61,684 → 61,683 | 1,400 | `f99502e85dbe2068` |
| `chain` | 61,684 → 61,683 | 11,200 | `d977feeb70b8067e` |

The rows use different parents. They are selected examples from the archive and do not estimate the success rate. In the 61,717 case both 30-operation endpoints used flexible copy trees. Values 10759 and 10765 took tiers 3 and 4. In the 61,694 case the Rust scheduler accepted 260 ties and one improvement in 1.21 seconds. The improvement paired outputs 126 and 158 at shared input 462. Input read cost fell by one while the two reductions retained their total charge. Across that sweep, 522 reduction rebuilds covered 220 distinct outputs. The historical archive note counted rebuilds, including revisits.

`shift` starts with the seventh tied result of `chain`. Proposal 745 changed the relative placement of two products for outputs 189 and 221 sharing input 301. It saved one input-read point across the two reductions. The standalone Rust sweep took 0.75 seconds, accepted 260 ties plus that improvement, and covered 225 distinct outputs. The full `chain` control checks the bytes of all 24 programs from eight group sweeps, eight tier rotations and eight resynthesis passes. Its final rotation and resynthesis retained the same 61,683 bill.

The strict events of `cluster` and `shift` each moved one product across exactly one old addition of its own output. In each case that addition occupied tier 1. In `cluster` the input bill for entry 462 dropped from 77 to 76. In `shift` entry 210 dropped from 81 to 80, while the shared entry 301 retained its charge. These measurements include all reads along the input's copy tree and use zero-based input and output numbers. They compare the local programs immediately before and after each strict event. Other tied events can redistribute costs within a sweep.

The shared archive recorded five improvements from this scheduling work. The first, `155483f67c2cb328`, changed two exterior tiers around a 35-operation region and reduced 61,825 to 61,824. The others correspond to `match745`, `hybrid`, `cluster` and `shift` above. The first two records used the historical driver. The other three used Rust. Other researchers supplied intermediate parents between these results.

### Throughput controls

The matched driver comparison checks request bytes, native output bytes, final IR and score. It times program parsing, verification, request generation, native result handling, interval selection, assembly, recoloring and physical replay. It excludes process startup, archive access, and running the search kernel. Each row uses the same captured search result for both implementations. The estimated whole sweep speedup adds the same measured kernel time to each median. Machine load and the chosen search budget affect these times.

| Control | Repeats | Python median | Rust median | Driver speedup | Kernel | Estimated whole sweep |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `benchShort` | 25 | 56.33 ms | 2.07 ms | 27.17× | 9.25 ms | 5.79× |
| `matchD` | 15 | 62.51 ms | 2.14 ms | 29.21× | 1,647.59 ms | 1.037× |
| `match745` | 15 | 55.06 ms | 2.02 ms | 27.31× | 10,070.18 ms | 1.005× |

Two later repetitions under concurrent search load illustrate the variation. The short control showed 16.79× and 31.22× for the driver, corresponding to estimated whole sweeps of 4.26× and 6.39×. The two long controls stayed within 1.005× to 1.045× for estimated whole sweeps. The pure Rust group solver uses a different search procedure, so these ratios apply only to the driver comparisons.

The large cases spend most of their time in the native kernel. To repeat the Python side after `--replay check all`, use the historical analysis environment with NumPy, HiGHS and OR-Tools. The comparison reads captured packets and launches no search.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -Bm matmul.compounding16.schedule.compare_driver \
    check-benchShort check-matchD check-match745
cargo test --manifest-path "$s/rust/Cargo.toml" --release --features repair
g++ -std=c++20 -O3 -march=native -Wall -Wextra "$s/matching_test.cpp" -o "$w/matching_test"
"$w/matching_test"
python -Bm unittest matmul.compounding16.schedule.test_schedule
```

The matching test compares the native solver's assignment bound to exhaustive residual assignment costs for 84,920 cases. The Rust suite includes exhaustive tiny reduction problems, physical replay of retimed products, conflict resolution, scoring and locating regions after a cost increase. The historical tests use the default work directory.

## How the searches differ

### Complete output reductions

`--engine cluster` selects two to four products that share an A or B entry. It changes their positions and plans every addition of the affected outputs. The input planner can redirect an operand to an existing alias, or regenerate the affected input trees through the Rust [copy solver](../copies/rust/README.md). Inserted products use open gaps between old operations. The renderer removes obsolete arithmetic and dead copies, remaps temporary identifiers, assigns addresses and verifies exact terms.

| Option | Role |
| --- | --- |
| `--arity 2..4 --axes 1..3` | Group size and eligible shared inputs. Bit 1 selects A and bit 2 selects B. |
| `--span S --min-gap D` | Filter original groups by time separation. A zero span removes the upper limit. |
| `--pair-gap G --inner-parity P` | Select pairs whose output rows or columns differ by G. P selects odd (1) or even (2) inner indices. Zero disables either filter. |
| `--relay 0,1,2` | Reuse existing aliases, rebuild changed suppliers, or also rebuild the common input. Moving a demand outside a permutation also rebuilds the shared input. |
| `--twins 1..17` | Exchange the same outputs at two inner indices. Values 1–15 XOR the inner index, 16 chooses a nearby partner and 17 samples a partner. Use motion 0 and a nonzero relay. |
| `--rectangle 1,2` | Use three corners or all four cells of a two-row, two-column block with a common inner index. Use relay 2 and arity 3 or 4. Mode 2 replans even unchanged suppliers. |
| `--motion 0..4` | Rotate product slots, move one or all products into vacated additions, or mix the old product and addition positions. |
| `--motion 5..10` | Move products independently, shift the whole group, move one toward a peer, pack around one anchor with optional shuffling, or move into a nearby gap around the peer. |
| `--motion 11..17` | Move away from a peer, toward the midpoint, near the other input's next use, before the consumer, around rotated slots, by one random offset, or toward each other. |
| `--motion 18..20 --shift-min N` | Enumerate moves of either product toward its peer, away, or in both directions. Each crosses N through width minus one old operations. Use a width from 1 to 64 and `--sample 0` for the full initial menu. Accepted changes can alter later proposals. |
| `--crossing 1..7` | Only try moves across a tier-1 addition, any addition, additions in tiers 1–2, a copy, a product, a tier-1 addition of the same output, or a tier-1 addition of a different output. Requires motion 5 or higher. |
| `--loan 0..3` | Temporarily release none of the arithmetic, the chosen products, a local band, or the complete reductions while planning inputs. |
| `--orders N` | Number of sequential attempts using the gap solver. Zero selects the joint beam directly when enabled. |
| `--joint N --choices M` | Joint beam width and number of tier alternatives per event. The previous tier also remains eligible. |
| `--chase 1..3` | If a cheaper input assignment initially fails to improve the score, retry five addition timings. Level 2 also tries both orders of the three-term gap solver for a pair. Level 3 adds up to ten conflict splits. Use serial input planning with `--relay 1` or `2`. |
| `--coupled N --conflict 0..3` | Bound the search over competing tree and reduction reservations. Branch on the first, last or median contested slot. Mode 3 prioritizes conflicts among inputs. |
| `--neutral N --visits V --spend B` | Maximum ties, visits per output and temporary score increase summed across a sweep. |
| `--distance N` | Minimum total change in the selected products' ranks among all multiplications. |
| `--repair W1,W2,... --flow D` | Resynthesize selected regions at the listed widths, then seek cheaper assignments between pairs of tiers at most D apart. |

The gap solver in [gaps.rs](rust/src/gaps.rs) allows at most three simultaneously live terms of an output. With positions of the 16 products fixed, it considers zero, one or two merges between successive products. For two merges, the last feasible cut for the old terms and the earliest cut sustaining the new result determine the interval that the intermediate and surviving term must cover. Bitsets test many legal cut pairs together. Random tiny cases compare the resulting minimum to exhaustive enumeration.

The [joint beam](rust/src/cluster/joint.rs) allows up to six live terms per output. It enumerates merges and placements for a proposed event order. Timing 1 clips the old additions to the new product gaps, 8 retains their delays relative to the preceding products, and 10 prefers cuts that keep the old tiers available. Other timing rules include early, late and randomized additions. Independent tree plans can conflict. The coupled search then branches on a forbidden input reservation or a smaller combined arithmetic occupancy at that cut. A capped search can miss solutions.

An input saving alone is a weak predictor of success. In four series starting at `3a95f1e164fcb8dc` (61,681), 161 sweeps sampled 406,000 product groups. The driver retried 8,240 cheaper input plans with `--chase`. None reduced the full read bill after rebuilding the reductions. These are sampled proposals with revisits and evolving parents.

Repair focus 0 follows moved terms and their copy and addition consumers. Modes 1–4 favor per-operation cost increases, local net increases, increased input charges, or changed signatures. Modes 5–7 prioritize product displacement, movements across pairs of inner indices, or changed order with increased input costs. The cost accounting charges each copy to a descendant multiplication once. Each arithmetic result pays its single read at birth.

### Following neutral changes

The Rust driver can run four optional passes after a group or external-window result. The order is `--walk`, `--stage`, `--repair` and `--flow`. Window passes require the `repair` feature. For an external worker choose a nonzero repair focus. Keep `--chain` enabled to carry the final result through successive sweeps. With `--history H`, the cost comparison resets every H sweeps and whenever the driver refreshes from the archive.

* `--walk N` optimizes a sampled list of tier pairs and applies up to N cost-preserving cycle rotations per pair.
* `--stage 17,19` runs two local resynthesis passes. Each retains improvements first and ranks disjoint ties by the change in the cumulative read-cost curve. It samples both schedules at equal fractions of progress so an extra copy need not align with an old operation. Defaults are 360 windows per pass, 8,000 search expansions per window, and 128 additional edits. Set `--stage-limit`, `--stage-budget` and `--stage-keep` to change them.
* `--stage-spend B` allows up to B extra points across the staging passes, one per local rewrite. The next repairs reserve up to a third of their trials for the affected arithmetic sites, including products that incurred extra cost under `--spend`. The driver identifies a product by output and inner index, so inserting or deleting copies preserves its identity. Each rewrite still undergoes whole-program verification. Costs can remain above the initial score. In 92 sweeps from 61,682 with one or two staging points allowed, 90 returned to the starting cost, two remained one point higher, and none improved it.
* `--repair 24,29` retains strict savings from two larger windows. The per-pass window and expansion limits use `--repair-limit` and `--repair-budget`. The two window policies can be changed independently via `--stage-policy` and `--repair-policy` using the [windows worker's settings](../windows/README.md). The placeholder `SPAN` becomes width minus two, capped at 18. `--stage-jitter` perturbs queue ordering during staging.
* `--flow D` improves the resulting interval assignment by optimizing tier pairs separated by at most D. This is a local search over pairs. A fixed sequence can have cheaper global assignments.

The final perturbation experiment started each sweep at `3a95f1e164fcb8dc` (61,681) and allowed one extra point on a paired product move. Across 156 sweeps, the repair passes and later product moves recovered the point in 142 cases. The other 14 finished one point worse. None beat the parent. This limits the evidence for using temporary cost increases with these repair widths.

### Native window solvers

| Engine | Candidate family |
| --- | --- |
| `deadlines` | Reorder bounded windows, reassociate additions, rematch exterior slots, redirect input reads and optionally add scratch copies. |
| `bridges` | Exchange tiers of long-lived values, retime definitions at one end and final reads at the other. The unchanged interior must fit. |
| `pressure` | Change tiers or transfer consecutive input reads with `--route`. Identify one to three overloaded regions for repair. |
| `hybrid` | Choose independently at each end between the deadline solver and the [window solver](../windows/README.md) with flexible copy trees. |

For the hybrid engine, `--mutable` bits 1, 2 and 4 enable flexible trees in each successive region. Bit 8 skips the fixed solver where supported. Bits 64 and 128 permit incoming and outgoing tier matching, 256 includes weighted input copies, and 512 permits spare slots. Bit 1024 confines rematching to the adjacent exterior intervals owned by each region. It protects connecting values and accounts for the changed capacity on either side. The Rust packer charges every changed lifetime to its candidate when selecting disjoint modifications.

The historical Python models in this directory retain earlier experiments on transpositions, balanced update blocks and interval allocation. The active experiment driver is Rust. Solver budgets, tier caps, candidate sampling, beam widths and input transfer restrictions limit coverage. A verified score gives an achievable upper bound on the minimization objective. No global optimum follows from these searches.
