# Rebuilding complete input trees and output reductions

The selected Rust path starts from the bundled **62,036** seed and reaches **61,928** in 30 stages. It runs without a database. The result has 4,096 multiplications, 3,840 additions and 2,553 copies. Product reads cost 18,586, addition reads 19,023, copy reads 20,152 and final reads 4,167. The independent verifier reproduced the sum and the program digest.

From `matmul/compounding16`, run the following.

```bash
mkdir -p work/layout
cargo run --release --locked --manifest-path layout/Cargo.toml --bin seed_path -- \
  --physical > work/layout/seed_61928.ir
sha256sum work/layout/seed_61928.ir
```

The expected SHA-256 is `81b527171a64492e7b50fcb837c16e684838bfbecc5d5ef542d678db2773fe4e`. The [replay](src/strip/seed.rs) uses the [original intervals](seed_path.json) and the [later decisions](physical_path.json). It recomputes the optimization on each selected input, output or interval. It checks every stage's digest as well as each of the 33 intermediate input rewrites.

Seven consecutive release runs took **1.28 seconds** each at the median on the development machine, ranging from 1.02 to 1.35 seconds. This measures a new process replaying the selected decisions and writing the complete program. Compilation and the original searches are excluded. The [timing test](tests/physical.rs) checks the digest and all 30 stage reports on every run.

```bash
cargo test --release --locked --manifest-path layout/Cargo.toml --test physical \
  physical_seed_timing -- --ignored --nocapture --test-threads=1
```

## Where the savings came from

| Optimization | Cases accepted | Cost after the stage | Saving |
| --- | ---: | ---: | ---: |
| [Initial interval search](REDUCTIONS.md) | 44 intervals in 15 stages | 61,991 | 45 |
| Rebuild individual inputs | 32 inputs | 61,959 | 32 |
| Two scans with wider intervals | 6 rotations | 61,953 | 6 |
| Rebuild input 67 | 1 input | 61,952 | 1 |
| Three more interval scans | 14 intervals | 61,937 | 15 |
| Rebuild one output and one input together | 3 pairs | 61,934 | 3 |
| Rebuild two outputs together | 1 pair | 61,933 | 1 |
| Reschedule all products and additions of two outputs | 2 pairs | 61,930 | 3 |
| Reschedule two outputs and change one supplier | 1 pair | 61,929 | 1 |
| Reschedule two outputs and rebuild one input | 1 pair | 61,928 | 1 |

The first input scan inspected 512 names. Replacing just one name and reverting before the next test exposed 42 one-point gains. Installing strict gains immediately and repeating to a fixed point earned 32 of them. Ascending order, alternating direction and shuffle seed 235 all saved 32 points. On the original 62,036 program the same three orders saved 37 points each. Isolated discounts can compete for storage.

The combined searches supplied the last nine points. The controls show when changing the product order helped.

* At 61,937, output 83 alone and input 275 alone both tied. Their two independently cheapest schedules conflicted. Resolving the conflict produced 61,936. The same parent had four promising input and output pairs with verified strict gains. Two wanted input 163. After taking output 161 with input 163, the proposal for output 163 with that input stopped improving. Output 166 with input 173 supplied the third point.
* At 61,934, neither input routing alone nor rebuilding output 56, 57 or 72 individually helped. Of all 32,640 unordered output pairs, only (56, 72) and (57, 72) saved a point. The replay uses the first. Repeating the full pair scan with fixed products at 61,933 found no further gain.
* At 61,933, allowing the products of outputs 40 and 41 to move by nine slots did nothing. Ten slots saved two points. Final reads got four points cheaper and addition reads two points dearer. For outputs 111 and 143 on the resulting program, one slot did nothing and two slots saved a point in additions. The replay uses twelve-slot windows for both pairs.
* With a window of 40 slots, four of 2,388 pairs whose products came within 36 original slots improved 61,933. At 61,930 the same search found no improvement among 2,390 pairs, and none of the 512 individual inputs could save a point.
* Changing one supplier while retiming outputs 23 and 39 saved a point. Product 992 moved to the gap immediately after instruction 982. There it could read value 1,490 in tier one instead of value 1,493 in tier two. A nine-slot window missed this opportunity, while ten slots sufficed. This was the only strict gain among 2,146 proposals with a 16-slot window and product separation up to four.
* At 61,929, retiming outputs 133 and 149 alone found no strict gain. Neither did rebuilding input 261 alone. Combining them saved a point with seeds 57, 62 and 64. The default tie choice and seed 56 failed to improve. The selected schedule cuts the input's cost from 61 to 60. It uses one extra copy. Total copy charges rise one point, and product reads cost two points less.

These are results of selected searches on a particular seed. The costs reached by separate methods on the shared leaderboard are lower.

## Searching in actual free space

The [calendar](src/physical/calendar.rs) computes occupancy at the cut after each operation. Tier `z` has `2z - 1` addresses. Removing the selected values gives back their full live intervals. Exterior values retain their tiers and their reads. Each recovered program is checked for its matrix polynomial, cost and physical address assignment.

### One input

The [backward search](src/physical/backward.rs) removes all the copies of one input. It can change the initial tier, every supplier and all transfer dates. A suffix asks for a set of tiers containing the value. Overlapping copies at one tier can share a definition. Each carrier of an irredundant tree must have a distinct future read below it. There are sixteen reads, which gives the default width of sixteen.

At a product, use the cheapest surviving carrier or introduce one cheaper copy that expires on this read. At a transfer gap, retain a subset of the required tiers and produce the rest from the cheapest predecessor. If that source costs `x` and there are `n` new destinations, three choices suffice.

| Transfer route | Cost |
| --- | ---: |
| Use the source for every copy | `n x` |
| Branch through the cheapest destination of tier `d` | `x + (n - 1) d` |
| Branch through an available temporary of tier `h` | `x + n h` |

The first transfer must use an incumbent. The other transfers can share the cheapest reached tier. A temporary has to fit in the gap and can retire on the last transfer. This adapts the [arbitrary fanout recurrence](../packing/src/unlimited.rs) to free slots in an actual program. At equal or lower cost, a suffix requiring fewer tiers dominates a superset. A forward pass bounds the cost of reaching the surviving carriers and serving prior reads. The [witness builder](src/physical/witness.rs) inserts the chosen transfers, checks each charge and reconnects all consumers.

### One output, optionally with one input

An output's intermediate values are all read exactly once. Charge each tier at birth. A [forward dynamic program](src/physical/reduction.rs) tracks counts of pending terms in each tier. It can perform any sequence of additions in every instruction gap. An addition takes two live terms, releases their slots, and writes the result in an available tier. Processing states in descending order of the number of terms covers every sequence at a gap. The final result may use any tier with a free slot through the last read.

[Product movement](src/physical/dot.rs) inserts one multiplication after a different number of original instructions and updates its suppliers' last reads. `--switch D` permits replacing either supplier by a compatible alias up to D tiers dearer. The original alias must still have another use. The other fifteen products retain their positions. All fifteen addition dates and pairings are free.

With `--joint B`, the [joint solver](src/physical/joint.rs) also removes one input tree. It first solves the two components against the same free space. If their occupancy conflicts, either the input must avoid that slot or the output must leave it available. Branch on the two restrictions, up to B branches per proposal. Even when the stocks on both sides of a gap agree, transient operations can collide. The solver inserts the chosen additions, then recomputes the input tree on the finer calendar. The counters `clipped` and `split` track branch exhaustion and transient failures.

### Two outputs

The [paired solver](src/physical/paired.rs) releases both sets of terms. Each state retains two separate multisets and charges their combined occupancy to the same calendar. A product increases one term count. An addition decreases one count. The iteration over pairs of counts allows additions of the two outputs to interleave.

The first final result can keep any low tier with enough capacity to the end. Among tiers above the intermediate limit, the cheapest surviving tier suffices. If the second result also wants it, the more expensive one available earlier is still available later. Once one result is final, the other accounts for that occupied slot.

The default limits are four terms per output, seven total and tiers one through eight for intermediate terms. A gap with more than 16,000 states ends the proposal. Set `--cap 0` to remove that state limit. `--swap` exchanges product positions. `--insert` moves one product into an old addition slot of the other output. The supplier search considers aliases whose original lifetimes meet the affected interval. Intermediate partial-sum copies are removed and no new ones are inserted.

The [retiming variant](src/physical/paired/retime.rs) gives each product a window of up to `--retime D` slots in either direction. A product can run once both original suppliers exist. The search tracks a 16-bit set of issued products per output. A supplier stays live until all its chosen products and its last exterior use have executed. If both outputs use an alias, its slot becomes available only once. The program can issue several products and additions in the same gap. Each one advances the operation count, so visiting counts in ascending order covers all interleavings within a gap.

Retiming supports up to eight intermediate tiers. Above that limit, the first final result only considers the cheapest tier surviving the fixed instructions. An unissued product can block this tier, and the search can miss solutions that use a dearer high tier instead.

By default the products retain their original suppliers. With `--switch D`, the solver also tries changing one supplier at a time. The old alias needs another reader. The alternative must already exist by the original product date, reach the start of the possible read window and cost at most D extra points. Setting D to zero allows cheaper or equally priced reads.

With `--input R`, retiming also considers equal-cost schedules and then rebuilds all sixteen reads of R. A nonzero `--seed` selects among tied actions by hashing their time, output side and operands. This changes which schedule reaches the input search. The combined result must strictly improve to be accepted.

## Controls at 61,565

At `ac510274`, a one-carrier limit failed to match the old cost on 510 of 512 inputs. Width two failed on 295 and width three on 14. Both width four and the unrestricted width sixteen matched all 512 with zero strict gains. Width sixteen also matched all inputs on `d7005d4f`.

| Search | Parent | Physical proposals | Strict gains |
| --- | --- | ---: | ---: |
| Single product shift by at most 12 slots with alias changes | `ac510274` | 61,901 | 0 |
| Same | `d7005d4f` | 61,909 | 0 |
| Shift by at most 6 slots and rebuild one input | `ac510274` | 63,874 | 0 |
| All output pairs with fixed product positions | `ac510274` | 32,640 | 0 |
| Same | `d7005d4f` | 32,640 | 0 |
| Exchange products up to 8 slots apart | `ac510274` | 9,381 | 0 |
| Insert into an addition slot up to 12 slots away | `ac510274` | 22,244 | 0 |
| Retime all products by up to 40 slots for pairs within 36 slots | `ac510274` | 3,575 | 0 |
| Same | `d7005d4f` | 3,578 | 0 |
| Retime by up to 16 slots and allow a supplier change, pairs within 4 slots | `ac510274` | 2,019 | 0 |
| Same | `d7005d4f` | 2,016 | 0 |

Counts use the `inspected` field after rejecting impossible supplier lifetimes. Single-product shifts, exchanges and insertions allow four extra tiers per changed read. The joint input scan used 22 branches per proposal. It exhausted that limit on 3,464 proposals and encountered 64 transient failures. Retiming allowed 60,000 states per gap and zero extra tiers per changed read. No two-output scan in this table hit its state limit. All retain the stated restrictions on terms, tiers and dates. These searches give no global optimality guarantee.

## Reproducing the searches

[Restore the shared archive](README.md#build-and-replay) before using historical parent IDs. From `matmul/compounding16`, the following commands reproduce representative controls and accepted steps without submitting.

```bash
cargo build --release --locked --manifest-path layout/Cargo.toml --bin physical
bin=layout/target/release/physical
"$bin" --parent seed --order 0
"$bin" --parent 8bb39c74 --order 0 --expect 5b7a6c2d
"$bin" --parent ac1377a1 --dot 83
"$bin" --parent ac1377a1 --input 275
"$bin" --parent ac1377a1 --dot 83 --input 275 --joint 0
"$bin" --parent ac1377a1 --dot 83 --input 275 --joint 18 --expect 05f3bef0
"$bin" --parent 07bb423f --pair 56,72 --expect 7fa0479c
"$bin" --parent 7fa0479c --pair 40,41 --retime 12 --cap 45000 --expect 180987da
"$bin" --parent 180987da --pair 111,143 --retime 12 --cap 45000 --expect 4cfa7dbd
"$bin" --parent 4cfa7dbd --pair 23,39 --retime 40 --cap 60000 --switch 0 --expect 99e5ab05
"$bin" --parent 99e5ab05 --pair 133,149 --retime 40 --cap 60000 \
  --input 261 --seed 57 --expect 81b52717
"$bin" --parent ac510274 --pair all --radius 8 --swap --switch 4
"$bin" --parent ac510274 --pair all --radius 36 --retime 40 --cap 60000
```

The [manifest](physical_runs.json) records 96 commands. The [integration tests](tests/physical.rs) remove elapsed time, compare a SHA-256 digest of the complete result and check the parent, score and best child. The five interval searches and fourteen longer input and output surveys take much longer than the 77 examples.

```bash
cargo test --release --locked --manifest-path layout/Cargo.toml --test physical \
  -- --ignored --nocapture --test-threads=1
```

The ordinary library tests need no archive. They compare [input trees and one-output schedules](src/physical/tests.rs) with direct forward enumeration on 100,000 and 2,500 small calendars respectively. Another [1,200 calendars](src/physical/paired/tests.rs) check the coupled output algorithm against explicit two-output schedules.

The [retiming tests](src/physical/paired/retime/tests.rs) recount occupied supplier slots directly on 8,000 sampled cuts and compare zero-width windows with the fixed-date solver on 48 output pairs.
