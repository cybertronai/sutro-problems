# Compounding search for Sutro 16×16

This directory contains a scored matrix multiplication program, the search that produced it, and a read-only progress dashboard. The measure is the Sutro weighted read count. Smaller is better.

- [Best frozen program](results/leader.ir) · [score, SHA-256 and chronological records](results/summary.json) · [experiment report](RESULTS.md)
- [Recovered 62,036 program](seeds/best_62036.ir) · [provenance](seeds/best_62036.json)
- [Rust experiment driver](lab/src/main.rs) · [verification and storage](rust/src/archive.rs) · [dashboard](web/index.html)

- [Physical layout experiments](layout/PHYSICAL.md) · [input labels](layout/LABELS.md) · [transfer repairs](migration/rent/PREFETCH.md) · [fragment searches](fragment/REPAY.md)

## Verify the result

Run commands from the repository root. The first command needs only the repository and Python 3 with its standard library. The second command builds the independent Rust checker for input copies and checks the restricted lower bound with exact arithmetic. Neither needs a database.

```sh
make -C matmul/compounding16 score
make -C matmul/compounding16 proof
```

`score` calls the pinned [Sutro scorer](../matmul.py), a second symbolic implementation and the lifetime checker. It checks hashes, operation counts and the four categories of read costs. The two programs are evaluated symbolically on arbitrary inputs. Keep Python assertions enabled. The proof constrains a specific class of changes to the given program. **There is no claim of a globally optimal 16×16 algorithm.**

## Run the Rust experiments

The tested machine runs 64-bit Linux. The build used Rust 1.97.1, Cargo, a C++17 compiler, system SQLite with development headers, CMake and Python 3.12. XZ speeds up checkpoint decoding. Cargo lockfiles pin each package. On a populated cache, `CARGO_NET_OFFLINE=true` also works.

```sh
D=matmul/compounding16
make -C "$D" build replay-copies JOBS=3
make -C "$D" solvers JOBS=3
```

The first target builds the archive utilities, cost map, search driver and replay tools. The second builds the packing and exact order solvers, including native HiGHS and CaDiCaL dependencies. The central expansion loop, search operators, threading, scoring checks, hashing, duplicate detection and SQLite writer run in Rust. Some window searches call the existing native C++ solver via a Rust interface. A persistent Python pipe runs the unchanged external correctness checks on every new program. Python is also used for serving the UI, auditing saved experiments and reproducing early historical runs.

### Begin with the saved archive

Pick a **new destination directory**. Restore verifies the saved programs, reconstructs the recorded joins, and writes a fresh SQLite database. This step takes considerably longer than scoring the leader.

```sh
D=matmul/compounding16
export SUTRO16_WORK="$PWD/$D/work/restored"
python3 -BSm matmul.compounding16.restore --out "$SUTRO16_WORK" --jobs 3 --current-studies
python3 -BSm matmul.compounding16.archive top --count 5
```

Restoring with `--current-studies` includes all checks in `make verify` in the same pass. Omit the flag for an older checkpoint that predates some study inputs.

The default archive is `matmul/compounding16/work`. Keep `SUTRO16_WORK` consistent between the search and dashboard processes. The full database stays local. The portable checkpoint retains all evaluation receipts and program metadata. Its executable subset includes all records, ancestors, recombination donors, controls and chosen study cases. Restoration includes only receipts whose programs are present, so its counts can differ from the live database. The header flags a restored archive.

The [ledger codec](receipts.py) splits large tables into parts of up to 100,000 rows. File names begin with `ledger.json.gz`, followed by `ledger-001.json.gz` and subsequent numbers. It encodes foreign keys as positions in the full program table. Keep all parts, the body archives and `summary.json` together. Restore checks their hashes and decompresses them automatically.

### Replay the storage repair

Use the repository root and the restored archive above. This uses the saved provisional schedules so the result can be checked without rerunning the large price search. The `.relaxed.json` files describe a storage conflict. They cannot be scored as programs.

```bash
D=matmul/compounding16
P="$D/packing/target/release"
R="$D/migration/rent/target/release/prefetch"
F="$D/packing/starts/92dbbedb.relaxed.json"
"$P/serialize" --study "$F" 92dbbedb a39f74d9 ac510274 --check "$D/packing/conflict.json"
"$R" --parent 92dbbedb --seed 10521541 --relaxed "$F" --resolve 12 \
  --expect ac5102741b7156772436aa791b391171d1dbc5301ef63b82c1cf095c92019c83
"$R" --parent 92dbbedb --seed 10521541 --relaxed "$F" --resolve 12 --fixed
"$R" --parent 92dbbedb --seed 10521541 --relaxed "$F" --resolve 12 --fixed --wired
"$R" --parent 11cd415d --seed 10521541 --relaxed "$D/packing/starts/11cd415d.relaxed.json" \
  --resolve 12 --expect d7005d4fb0cac7b9f2dd89e69baec1a6030664c41fc9dd5ef5c872c959827684
```

Add `--debt 1` to either fixed-order control to allow a tie at 61,567. Without it, an unresolved control has `solved=false`. The cost field then refers to the original input. The [interactive version](http://100.120.137.42:8766/#evidence/conflict) compares both successful repairs with the original and the infeasible intermediate.

The slower search can also be replayed. The [initial prices](packing/starts/7347543d-16.partial) came from round 16 of a two-copy run. They are only a starting point. The proof uses the final prices. Integer recovery depends on the solver and time budget.

```bash
D=matmul/compounding16
P="$D/packing/target/release"
tmp=$(mktemp -d)
mkdir -p "$tmp/first" "$tmp/second" "$tmp/scratch"
common=(--all-cuts --jobs 1 --relays sums --trees --tight --rounds 320
        --save-every 8 --many-inputs all --stabilize 0.00005 --mip 4 --dive 120 --seconds 10100)
"$P/rent" 7347543d "${common[@]}" --out "$tmp/first" --center "$D/packing/starts/7347543d-16.partial"
SUTRO16_PRECURSORS="$tmp/scratch" "$D/lab/target/release/sutro-lab" \
  --parent c54cd216 --hold --seed 3491370613 --rounds 1 --jobs 1 \
  --arm bounded_sum_shelf_repair --moves 306 --repair 1 --starts 80 --flow 2 --loss 0 --focus capture
gzip -dc "$D/packing/transfers/49a2492ad87bc1d8a57447814747afeda40c3863d4b230d743ef98c45aa693a8.json.gz" >"$tmp/start.json"
"$P/reprice" "$tmp/start.json" 92dbbedb "$tmp/hint.json" --products
"$P/rent" 92dbbedb "${common[@]}" --out "$tmp/second" --center "$tmp/hint.json"

# Replay the independent 61,660 to 61,644 step from round 32 prices.
mkdir -p "$tmp/independent"
"$P/rent" ee0fead7 "${common[@]}" --out "$tmp/independent" --center "$D/packing/starts/ee0fead7-32.partial"
"$D/lab/target/release/sutro-lab" --parent 4ffd7dec --hold --seed 4124164385 \
  --rounds 1 --jobs 1 --arm bounded_sum_shelf_repair --moves 306 --repair 1 \
  --starts 80 --flow 2 --loss 0 --focus capture
"$D/lab/target/release/sutro-lab" --parent 3225a4c2 --hold --seed 3141832065 \
  --rounds 1 --jobs 1 --arm bounded_sum_shelf_repair --moves 306 --repair 1 \
  --starts 80 --flow 2 --loss 0 --focus capture
"$D/lab/target/release/sutro-lab" --parent 5fc01158 --hold --seed 3412835561 \
  --rounds 1 --jobs 1 --arm bounded_sum_shelf_repair --moves 306 --repair 1 \
  --starts 80 --flow 2 --loss 0 --focus capture
```

The second price solve can exit with a serialization failure after writing the provisional schedule in `"$tmp/second"`. Only a physically valid repair can enter the archive. For a direct check of either price file use `"$P/relay-bound" --jobs 1 "$tmp/start.json" "$D/packing/starts/92dbbedb.relay.json"`. A value below the input program's score is a lower bound for that order. Check it against a real program before claiming an improvement.

### Check the tier 7 conflict

A provisional 61,564 assignment exceeds the capacity of tier 7. The following replay exhausts the allowed orders near the conflict, then tries a single change of tier. The repaired program scores **61,565**. The temporary directory holds the proposal and the verified repair for inspection.

```bash
cd matmul/compounding16
set -euo pipefail
tmp=$(mktemp -d)
P=packing/target/release
migration/rent/target/release/prefetch --parent ac510274 --seed 10791065 \
  --permit 4 migration/rent/fixtures/ac510274.json.gz --floor 3 --ceiling 22 \
  --project 3 --slack 0 --outer 16 --broad 16 --resolve 4 --trials 6 \
  --nodes 30 --stride 1 --mode 4194304 --provisional "$tmp/ac510274.relaxed.json"
"$P/reorder" ac510274 "$tmp/ac510274.relaxed.json" "$tmp/bridge.ir" --bridge
test "$(sha256sum "$tmp/bridge.ir" | cut -d' ' -f1)" = 9873165885e4dc3d5d91301773a5cbc336d5db95b46603ed06ed23769a5bee2f
```

### Reproduce the Rust product timing test

After building the solvers and restoring the archive, run the current Rust implementation on the same input and prices as the [timed trials](packing/twist-speed.json). The search tests 122,880 changes of a single read and uses three threads. The digest check covers all pair costs and the per-output assignments. Wall time varies with machine load.

```sh
D=matmul/compounding16
P="$D/packing/target/release"
tmp=$(mktemp -d)
gzip -dc "$D/packing/transfers/923063af7ee7262c52a1d2e0214b3605b800f0d1c6cfeb753c624dc48e08466a.json.gz" >"$tmp/prices.json"
"$P/twist" ac510274 "$tmp/prices.json" 3 --all-copies >"$tmp/report.json"
echo "22b065bd57ccbbce8c9afc978be70b9480af9af145ef9da3bfc76209669776cc  $tmp/report.json" | sha256sum -c -
```

### Test swaps between different outputs

```sh
D=matmul/compounding16
make -C "$D" swap-study JOBS=2
"$D/packing/target/release/exchange" --pair ac510274 5a360c5e 4545 4546
```

The [frozen study](packing/slots.json) checks the highest-ranked swap against the complete instruction order of the verified child. The two positions passed to `exchange` still count input copies but exclude partial-sum transfers. Their positions in arithmetic alone are 3,440 and 3,441, counting from 1. Use `calendar PRICES.json scan JOBS WIDTH` to test other spans and redirect the result to JSON. The list of pairs in `exchanges` is suitable for the joint solver's `--twists` option. Limit it to a few choices for a short run. An [example on the dashboard](http://100.120.137.42:8766/#evidence/swaps) shows how the estimates compare with the weighted read count.

### Replay the bounds for swaps up to 16 positions apart

After building the solvers and restoring the archive, run `make -C matmul/compounding16 adjacent-study JOBS=3`. This reconstructs the legal orders, computes integer lower bounds and compares every row against the [saved reports](packing/adjacent/). The check covers all adjacent pairs in `ac510274`. Run `make -C matmul/compounding16 wide-study JOBS=4` to cover all 126,840 pairs at distances 1 through 16. The files with suffix `4` cover distances 2 through 4 and those with `16` cover distances 5 through 16. No linear program runs in either audit.

Each report gives counts and a list of the initially cheaper pairs. In `bounds` each entry has a rank for an adjacent pair or a pair of ranks for the longer swaps, followed by four integer amounts in units of 1 / 7,207,200. Arithmetic ranks count from one. The amounts are the starting bound, the best after placing the two moved instructions, the best after including their neighbors and the final bound after repricing. A row is complete once the bound is strictly greater than 61,564 × 7,207,200. Each witness lists the tier, virtual time and signed change in the capacity charge. All resulting prices must be nonnegative.

To run a new search and then check the resulting prices on their own, use the following commands. `tune` accepts a JSON file specifying arithmetic ranks, the number of nearby slots in which prices can change and the number of tiers. Optional `extra` times are relative to the price file. The optional `scope` setting can extend the search to other dates for the same inputs, sums or both.

```sh
D=matmul/compounding16
P="$D/packing/target/release"
tmp=$(mktemp -d)
gzip -dc "$D/packing/transfers/923063af7ee7262c52a1d2e0214b3605b800f0d1c6cfeb753c624dc48e08466a.json.gz" >"$tmp/prices.json"
echo '{"ranks":[538,539],"radius":1,"tiers":6}' >"$tmp/case.json"
"$P/calendar" "$tmp/prices.json" "tune:$tmp/case.json" 2 24 >"$tmp/result.json"
"$P/calendar" "$tmp/prices.json" "witness:$tmp/result.json" 2
"$P/calendar" "$tmp/prices.json" "batch:$D/packing/adjacent/benchmark.json" 1 55 >"$tmp/batch.jsonl"
"$P/calendar" "$tmp/prices.json" "repeat:$D/packing/adjacent/benchmark.json" 1 55 >"$tmp/repeat.jsonl"
```

Compare these single-worker runs with the [recorded timings and checksums](packing/adjacent/timing.json). Each of the six runs produced the same SHA-256 digest after `jq -cS 'del(.seconds)'` on its JSON lines. The last two commands use the same search settings. `batch` shares the 768 starting schedules and computes a price floor for each block of positions. `repeat` prices every pair separately. Compare the output after removing `.seconds` and sorting by `.case.ranks`. The search reuses a stored solution only if it still attains a proved lower bound or the complete schedule and its prices are unchanged.

### Reproduce the consecutive block test

`make -C matmul/compounding16 triple-study JOBS=4` regenerates every bound in the [rotation report](packing/rotations/local3.report.json) and checks the [six orders for each block](packing/rotations/orders3.json). Run `wide-study` as well for the arithmetic swaps used in that table. The checks use the restored program and exact prices. They do not depend on getting the same floating-point solution on different machines.

For a new search, set `D`, `P` and `tmp` as in the previous example. Use a width of 3, 4 or 5. The Rust scan enumerates permutations of each consecutive block, skips moves covered by a shorter block or a single swap, merges identical labels and rejects early additions. Each entry under `negative` gives the original positions in their new order, followed by the lower bound in ticks.

```sh
"$P/calendar" "$tmp/prices.json" windows 3 3 >"$tmp/windows.json"
jq '. as $q | {permutations:[.negative[] | select(.[1]<=($q.score-1)*$q.unit) | .[0]][:24],radius:2,tiers:7,span:152,reuse:true}' "$tmp/windows.json" >"$tmp/choices.json"
"$P/calendar" "$tmp/prices.json" "batch:$tmp/choices.json" 2 45 >"$tmp/tries.jsonl"
head -n 1 "$tmp/tries.jsonl" >"$tmp/first.json"
"$P/calendar" "$tmp/prices.json" "witness:$tmp/first.json" 2
```

With `reuse:true` a new set of prices may work for several permutations of the same block. The solver reevaluates every changed request at those prices. The optional field `shared` identifies where the prices came from. A single trial accepts `sources` for the list of original positions in destination order or `ranks` for a directed cycle. In a cycle the first instruction moves to the second rank and the last moves to the first. The formats are mutually exclusive.

For the [comparison of price sharing](packing/rotations/timing.json), run the following after setting the same paths. The original measurements used logical CPU 10 with one worker. Omit `taskset -c 10` on a machine without that CPU.

```sh
for reuse in false true
do
  jq -c --argjson reuse "$reuse" '.reuse=$reuse' "$D/packing/rotations/benchmark.json" >"$tmp/input.json"
  time taskset -c 10 "$P/calendar" "$tmp/prices.json" "batch:$tmp/input.json" 1 45 >"$tmp/$reuse.jsonl"
  jq -cS '[.case,.base,.solved]' "$tmp/$reuse.jsonl" | sha256sum
  while read -r line
  do
    printf '%s\n' "$line" >"$tmp/check.json"
    "$P/calendar" "$tmp/prices.json" "witness:$tmp/check.json" 1
  done <"$tmp/$reuse.jsonl" >"$tmp/$reuse.verified"
done
```

### Test groups of swaps and rotations

Run the following after restoring the archive. The first command deliberately makes the 61,565 program one point more expensive in six different ways. Each of the six recovery runs gets only the altered program, a price table and a choice of moves. The controls run outside the archive. The other commands test 16 groups of rotations using one Rust worker and show the progress on the dashboard.

```sh
D=matmul/compounding16
make -C "$D" swap-control rotation-control JOBS=2
P="$D/packing/target/release"
tmp=$(mktemp -d)
gzip -dc "$D/packing/transfers/923063af7ee7262c52a1d2e0214b3605b800f0d1c6cfeb753c624dc48e08466a.json.gz" >"$tmp/prices.json"
export SUTRO16_LIVE=1
"$P/calendar" "$tmp/prices.json" rotate 2 4 >"$tmp/rotate.json"
"$P/neighborhoods" "$tmp/rotate.json" "$tmp/prices.json" "$tmp/trials" \
    100 16 1 4 2 1 --screen --seed-swaps >"$tmp/results.jsonl"
```

Use `make -C "$D" rotation-study JOBS=3` to repeat both full scans. This checks every group and each separately tested first choice in the archived receipts. It recomputes which rotations can coexist with that choice. It does not repeat the floating-point optimizations.

The six numbers are first group (zero-based), number of groups, worker count, group width, extra positions to either side and HiGHS simplex strategy. A fresh directory stores the selected slots, solver log and per-round receipts for each group. Add `--submit` for explicitly scored archival runs. Use `--separate "$tmp/results.jsonl"` with a different output directory to split cases that hit a limit or appeared to save at least one full point without a physical assignment. The initial group lists come from `neighborhoods plan SCAN WIDTH`. A group is determined by the first arithmetic position. A rotation moves each instruction to the next listed position, wrapping the last one back to the first.

To repeat the [timing check](packing/rotation-speed.json), use the same Rust, compiler flags and price file. The recorded runs pinned one logical CPU. The following commands need `jq` and compare every round after removing timing fields.

```sh
jq -scS 'map(del(.seconds))' "$tmp/results.jsonl" | sha256sum
jq -cS '.rounds|map(del(.elapsed))' "$tmp"/trials/01*/report.json | sha256sum
```

For the additional [swaps five to sixteen positions apart](packing/far16.jsonl), restrict the price scan to the new candidates before checking the receipts.

```sh
"$P/calendar" "$tmp/prices.json" scan 3 16 >"$tmp/wide.json"
jq -c '.negative|=map(select(.[4][1]-.[4][0]>4))|.exchanges=[.negative[][1]]' \
   "$tmp/wide.json" >"$tmp/far16.json"
"$P/neighborhoods" check "$tmp/far16.json" "$D/packing/far16.jsonl" 16
```

### Try a search

For many runs on the build machine, build the Rust driver for its CPU. The following uses a separate build directory and includes the replay and timing tools.

```sh
D=matmul/compounding16
RUSTFLAGS="-C target-cpu=native" cargo build --release --locked \
  --manifest-path "$D/lab/Cargo.toml" --target-dir "$D/work/cargo-native" --bins
"$D/work/cargo-native/release/sutro-lab" --arm turns_plain --band 1 \
  --rounds 100 --jobs 3 --moves 320 --starts 71 --repair 1 \
  --focus capture --seed 4723991 --flow 2 --loss 0 --submit --lane rust_turns_plain
```

This command uses a verified archive as described above. Use the ordinary build for the following example.

```sh
D=matmul/compounding16
"$D/lab/target/release/sutro-lab" --arm revisit_wide --band 1 \
    --rounds 100 --jobs 3 --moves 420 --starts 84 --repair 1 \
    --focus shared --seed 2806774 --flow 1 --loss 0 --submit --lane rust_revisit_wide
```

Without `--submit`, the driver checks the output and prints JSON Lines without adding trials. `--band 1` lets the parent selector reuse a program one point above the leader. `--parent HASH --hold` fixes the parent. `--root HASH` confines selection to a single lineage and excludes multi-parent joins. `--cohort FILE` cycles through a list of hashes. `--jobs` controls native workers, independent of how many research agents proposed the operators. A round is one expansion and can include several scored descendants.

For a separate search starting with just the recovered program, point `SUTRO16_WORK` at a fresh directory, run `python3 -BSm matmul.compounding16.archive init` and run the driver. This is a warm start. The independent geometry experiments instead construct a program directly from dimensions in [blueprint.rs](lab/src/blueprint.rs).

To compare product windows in a group of archived programs, run the [corpus search](lab/src/bin/corpus.rs). The example ranks ten-product windows across 100 tied programs. The search solves each selected case using the actual parent program. It only uses structural hashes to decide which cases to try.

```sh
D=matmul/compounding16
"$D/lab/target/release/corpus" --amount 100 --width 10 --rank shape \
    --seed 1293257 --beam 240 --alias 4 --limit 12000 --jobs 2
```

Pass `--save FILE` to save the ordered parent hashes, then `--parents @FILE` for an identical cohort. A shorter replay can use `--parents HASH --first 3897 --last 3907` with zero-based product offsets. Add `--submit` to save successful edits. With the saved parents available, run `bash "$D/lab/corpus/replay.sh"` to replay the five scans and compare every counter except timing. The script accepts any subset of `full10 extra11 head12 tail12 wide14` and uses `jq` for JSON comparisons.

### Inspect progress

```sh
python3 -BSm matmul.compounding16.server --bind tailscale --port 8766
```

Use `http://<tailscale-ip>:8766/` from a device with access to this machine. For work on one computer, use `--bind 127.0.0.1`. The server checks its Tailscale IPv4 address and refuses wildcard binds. It exposes the research data, including program bodies, to clients that can reach the port. There is no separate application login. It accepts read-only requests and provides no command or submission endpoint. The running service for this campaign uses a transient user unit. Restart it after a reboot using the command above.

| View | What it shows |
| --- | --- |
| `/#overview` | Current score, arriving trials, search directions and costs among tied programs |
| `/#path` | Every parent on the selected trajectory and how each cost category changed |
| `/#matrix` | A 16×16 read-cost map with per-product charges and differences |
| `/#layouts` | Independent geometries and matched follow-up searches |
| `/#evidence/earlyEdits` | One-point changes with instructions and costs before and after each edit |
| `/#evidence/turns` | Checks at different stages, grouped by starting program and seed |
| `/#evidence/factors` | Eight combinations of line, alias and price choices |
| `/#evidence/coverage` | Bounds for allowing pairs of instructions to move |
| `/#evidence/layers` | The 61,576 repair at different steps and beam limits |
| `/#evidence/regions` | Matched searches with different target regions |
| `/#evidence/conflict` | Step through a proposed transfer and its physical repairs |
| `/#evidence/swaps` | Inspect the results of changing two instructions |
| `/#evidence/adjacent` | Inspect all six groups of swaps up to 16 positions apart |
| `/#evidence/orders` | Compare every ordering in a block and see the price search progress |
| `/#evidence/rotations` | Track three-instruction rotations as each group is priced and split |
| `/#evidence/transfers` | Restricted lower bounds and program downloads |
| `/#evidence/permutations` | Explore exchanges of contraction indices in each output |
| `/#evidence/parents` | Parent selection, repeated joins and minimum copy counts |
| `/ir/best.ir` | Current leader, which can move ahead of the checkpoint |

The original scorer charges a read of address `a` by `ceil(sqrt(a))`. The cost map distributes a shared copy across its downstream multiplications. It distributes partial-sum and output charges among the terms they contain. [The attribution code](rust/src/attribution.rs) uses exact integer ticks and checks all category totals. Allocation prices in the evidence panels come from a different calculation, a relaxation of capacity constraints.

## Reproduce the evidence

```sh
D=matmul/compounding16
make -C "$D" test
make -C "$D" native-tests JOBS=3
make -C "$D" verify JOBS=3
```

If you already restored this checkpoint with `--current-studies`, you can skip the last command. It checks the ledger and all **retained** program bodies, independently rebuilds multi-parent joins, and verifies the recovered and leader proofs. The compact snapshot format is described in [snapshot.rs](rust/src/bin/snapshot.rs) and has an independent [standard-library decoder](snapshot.py). To save new work in a separate folder, run `python3 -BSm matmul.compounding16.freeze --out "$SUTRO16_WORK/checkpoint"`. Add `--full` to include every distinct body.

With the restored archive selected, the next commands reproduce the search decisions and compare output hashes. The Rust replay tools call the same external checkers as live workers.

```sh
D=matmul/compounding16
LAB="$D/lab/target/release"
"$LAB/confirm"
"$LAB/confirm" lab/turns-pilot.json
"$LAB/after-edit" --check
"$LAB/exemplars" --check
"$LAB/repairs"
"$LAB/layers" --check
"$LAB/priority" "$D/lab/regions.jsonl" --check --jobs 3
"$LAB/priority" "$D/lab/regions-fresh.jsonl" --check --jobs 3
"$LAB/priority" "$D/lab/rescan.jsonl" --check --jobs 3
"$LAB/priority" "$D/lab/turns.jsonl" --check --jobs 3
"$LAB/priority" "$D/lab/ends.jsonl" --check --jobs 3
"$LAB/priority" "$D/lab/factors.jsonl" --check --jobs 3
"$LAB/priority" "$D/lab/ramps.jsonl" --check --jobs 3
"$LAB/confirm" --lineage lab/fresh-level.json
"$LAB/confirm" --lineage lab/fresh-rank.json
for score in 61572 61573 61574 61576 61584 61586; do
  file="$D/lab/panels/$score"
  "$LAB/diversity" --check "$file.json"
  if test -f "$file.jsonl"; then
    "$LAB/diversity" --replay "$file.json" "$file.jsonl"
  fi
done
"$LAB/displacement" --check
"$LAB/priority" "$D/lab/priority-fresh.jsonl" --check --jobs 3
"$LAB/blueprint" --check "$D/lab/blueprints.jsonl" --jobs 3
for split in 7 8; do
  "$LAB/confirm" --lineage $(printf "lab/trajectory-${split}%s.json " A B C D E F G H I J K L)
done
make -C "$D" studies JOBS=3
```

For the [product permutation check](RESULTS.md#changing-which-product-occupies-each-slot), run `python3 -BSm matmul.compounding16.twist_study --both --jobs 3` from the repository root after building the solvers. This checks both one-read matrices in both directions. The default `studies` target replays the reverse calculations and checks the archived forward result. Both commands also rerun the [two-read certificate](RESULTS.md#two-changed-reads-per-input) with freshly derived single prices and the Rust demand checker. Add `--paired` to repeat the exhaustive forward check of all 13,824,000 pairs, which can take 20 minutes or longer. Set `SUTRO16_LIVE=1` on a solver to show progress of long pair checks on the dashboard for the same workspace.

To regenerate the large pair table and verify the split independently, run these commands from this directory. The table directory must be new.

```bash
P=packing/target/release
C=packing/paired
SUTRO16_LIVE=1 "$P/backcheck" 3 --pair-table "$SUTRO16_WORK/paired" "$C"/734*.relay.json
"$P/twins" "$SUTRO16_WORK/paired" --check "$C/charge.json"
"$P/twins" "$SUTRO16_WORK/paired" --limit 512
```

Replace `"$C"/734*.relay.json` with `packing/twists/734*.relay.json` and choose a different table directory to reproduce the 37 initial proposals with the last command. The charge file is specific to the final prices.

The [full permutation check](RESULTS.md#all-16-reads-per-input) covers all 16 reads of each input and the intermediate three-read experiment. Run `python3 -BSm matmul.compounding16.twist_study --wide --both --jobs 3` from the repository root. Omit `--both` for the faster reverse verifier. The `--wide` flag is independent of the exhaustive pair-table flag `--paired`. The two larger runs can take tens of minutes.

To run just the unrestricted input calculation directly, use the following commands from this directory. The working archive must contain the 61,572 program. Both final results must report 512 rows, no clipped search, no negatives and zero total change. These commands recompute the inputs. The command above also checks the transfer bound on the rest of the program.

```bash
P=packing/target/release
C=packing/permute/16
tmp=$(mktemp -d)
cp "$C/charge.json" "$tmp/"
"$P/backcheck" 3 --singles "$tmp/singles.json" "$C"/734*.relay.json
"$P/leases" "$C"/734*.relay.json "$tmp" demand all 16 15000000 > "$tmp/reverse.json"
"$P/leases" "$C"/734*.relay.json "$tmp" full-dates all 16 19000000 > "$tmp/forward.json"
jq -c '[.rows|length] + [.clipped,.negative,.change]' "$tmp"/{reverse,forward}.json
```

A separate search builds real programs by exchanging a pair of inner indices at many outputs while preserving the original storage capacity for each pair of input trees. From this directory use `cargo build --manifest-path layout/Cargo.toml --release --locked --bin inner` and `layout/target/release/inner 7347543d --different --flow 2`. Change the program to `c10b8388` or `b402cb13` for the other two experiments. The 120 JSON lines include a row and column mask for each proposal. Add `--submit` to store verified variants in the selected workspace.

To reproduce the copy-count calculation from this directory, point `SUTRO16_WORK` at a restored archive containing the program and run `packing/target/release/lex-bound packing/compact/*.compact.json`. The independent check is `python3 -BSm matmul.compounding16.lexproof matmul/compounding16/packing/compact/*.compact.json` from the repository root. To propose fresh prices, use `packing/target/release/rent c10b8388 --compact --warm --tight --stabilize 0.01 --seconds 1200 --jobs 1 --out "$SUTRO16_WORK/compact"` after running `packing/target/release/rent c10b8388 --all-cuts --out "$SUTRO16_WORK/certs"`. The search writes a separate `.compact.json` file. Only validated integer bounds justify copy limits.

To repeat the [shared-boundary scan](rust/census.json), use `rust/target/release/stitch census 61572 0 180886 16000` from this directory with `SUTRO16_WORK` set to the full live archive. The arguments select the minimum score, extra points allowed, final program sequence number and maximum donor count. Use `rust/target/release/stitch census 61572 4 180886 40000 --chain` to include [costlier donors and multiple handoffs](rust/chains.json). The first list digest must match [the panel](lab/panels/61572.json). The portable snapshot retains selected donors only. Use a smaller count for a quick check.

For [handoffs across equivalent states](rust/symmetry.json), run `rust/target/release/stitch census 61572 4 215279 65536 --chain --symmetry i`. Use `j` for columns, `k` for the contracted index, and `none` for changes to partial sums, completed outputs and unused input allocations alone. Use `61833 3 885 9` as the four arguments for the eight-donor positive control. This mode verifies any proposed improvement and leaves the archive unchanged.

To repeat the [tier 1 and 2 experiment](rust/pool2.json), run `rust/target/release/stitch pool 61572 4 180886 40000 2 --chain` against the same archive. The last number chooses the second tier. Omit `--chain` to allow a single switch. Use the same command with `3` for the [tier 1 and 3 experiment](rust/pool3.json). Run these scans separately because each holds the shared-state index in memory. All are read-only unless `--submit` is given. A small [positive control](rust/positive.json) runs on the portable archive with `rust/target/release/stitch pool 61833 3 885 9 2 --chain`. Check for winner `1b7a84573477a9f3` at 61,831 and `combined` equal to 61,833 for the single-switch optimum.

The [archive sampler](lab/src/bin/diversity.rs) measures how much of the archive the first 32 chosen parents cover. The `--check` command reproduces the selected programs' counts from the portable archive. On the full research archive, use `"$LAB/diversity" --full "$D/lab/panels/61572.json"` to repeat selection over every eligible program. To print a new sample without changing the archive, use `"$LAB/diversity" 61572 180886 32 273191204`. The inputs are cost, last eligible program sequence number, list size and seed. The `--submit FILE` mode runs the matched expansions and writes new receipts to the chosen archive.

To compare two driver binaries, use `"$LAB/speed" 4 12 /path/to/first/sutro-lab /path/to/second/sutro-lab`. To exercise the beam solver directly, run `"$LAB/differential" 2048 | sha256sum` and compare against `checks.reference` in [native.json](lab/native.json) on the same architecture and toolchain. The latter requires all eight starting programs.

The solver studies verify saved evidence instead of depending on rerunning time-limited optimizations. A result from a solver is counted only after reconstructing the instruction stream and scoring it. The exact negative results additionally depend on the implemented mathematical model and on the stated restrictions. See [the report](RESULTS.md) for what each experiment tested.

## Where the approach comes from

[CompoundingKernel, sections 3.1–3.4](https://arxiv.org/abs/2611.19230) describes a controller that consults a persistent archive and asks parallel children to expand selected programs or start new ones. The archive retains correct attempts even when they lose. Here the controller and eight contributing research agents worked in waves. Each direction became a repeatable native operator. The workers read the latest archive between trials. They can propose a new root, change one parent, or combine verified pieces from several parents.

This adaptation uses exact local energy scores, specific warm starts and independent control branches. The live UI reads a transactionally consistent view of the same archive. The paper's measured GPU throughput and benchmark claims do not transfer to this problem. Search speed and the energy score of a program are separate measurements.
