# Choosing which terms to add

The [interval scheduler](STRIP.md) reaches **61,991** on the bundled 62,036 seed. The first 35 points come from the earlier interval experiments. This page explains the next ten. The same methods have not reduced the **61,572** comparison score.

## Moving a partial sum past the end of an interval

Consider the seed at value numbers 3511 through 3534. At the end, two terms of C[5,7] remain for the addition at 3535. The first contains inner indices 2 through 15. The second is the product for index 0. Both are read once. The interval can instead send index 3 alone to the first slot and all the other contributions to the second slot. Their total is unchanged.

With the old addition graph the minimum in this interval is 62,036. None of the six possible exchanges between **local** additions improves it. Rebuilding an output gives 28 plans, including 22 that change the terms passed to later instructions. Six plans improve the score, all in this last group. The following commands run from the repository root and need only the bundled seed.

```bash
dir=matmul/compounding16/layout
bin="$dir/target/release/strip"
cargo build --manifest-path "$dir/Cargo.toml" --locked --release --bin strip
set -- --parent seed --window 3511,3534 --lag 24 --levels 15 --keep 0 --beam 0 --budget 0
"$bin" "$@"
"$bin" "$@" --regroup
"$bin" "$@" --forest 6 --forest-cap 0 --exports --start 1 --count 1 --expect 50da3bfece3d41dd
"$bin" "$@" --pool --expect 3cae7e831ebff06b
```

The [forest enumerator](src/strip/forest.rs) collects local products and incoming partial sums for one output. Each source term has a disjoint set of inner indices. It builds every binary forest by forming unions in increasing mask order. This visits independent branches once, since a union is larger than either child. It assigns the resulting roots to the original outgoing slots, preserving each slot's tier. An incoming term can remain live as a root only at its existing tier. The reported `joins` list names changed additions and both operands. An `exits` pair maps an old outgoing value to its replacement, in the parent's numbering.

* `--forest N` permits 2 through N terms per output, with N at most eight. It skips groups with local sum copies or shared arithmetic terms. It omits unchanged plans.
* `--forest-cap K` keeps up to K plans per output per interval. The default is 256. Zero removes the cap. `--exports` requires a changed partition of terms among the outgoing slots.
* `--two-outputs` combines two distinct outputs. `--same-axis` requires that the outputs share a row or column. When `--exports` is set, both plans must satisfy it.

## Scheduling all reductions together

With `--pool`, the [dynamic program](src/strip/pool.rs) chooses both terms of each addition when it issues. It tracks a sorted multiset of live tiers for each output. All terms for one output are disjoint, so two terms in the same tier are interchangeable. An addition takes any two available terms and returns a single term. At exit the surviving tiers must exactly match the old outgoing slots. A new term above the temporary tier limit can go directly to a required exit and must stay there. Groups with local sum copies or shared arithmetic values keep their original dependencies.

Each incoming and newly produced term has one consumer, inside or outside the interval. This allows charging a newly produced term its tier cost at birth. For a lower bound, match live tiers to outgoing slots. Pay the minimum remaining cost of producing the unmatched exits. Every pending addition needs an operand costing at least two because tier one holds just one value. Each unmatched live term above tier one can cover one such requirement. The remaining requirements cost at least one extra point apiece. The solver combines this with the [conflict bound](STRIP.md#what-is-optimized) for the other temporaries.

The solver reconstructs the actual operand identities from the chosen tiers. It checks the resulting matrix products, capacity and score. Tests compare all orders against explicit combinations of forests in small intervals. Other tests compare the exit bound to brute force and check the bound after changes to input suppliers.

### Including earlier terms

Some terms pass through both ends of an interval without a read. With `--pool --carry N`, the scheduler can use up to N such terms in local additions. The term must have a single consumer and its output must have a local addition. Lower tiers come first, with ties broken by the original value number. With `--stride`, the scan visits only intervals with at least one such term.

Each selected term adds one incoming value and one outgoing slot in its original tier. The solver can leave the term in place. If it consumes that term, the old reader gets a different term of the same output at the same tier. With `--require-carry`, every selected term must be consumed. The solver marks these inputs so that an unconsumed one can never match an outgoing slot.

On the bundled seed, term 3128 costs eight and passes through [3528,3529]. The addition at 3529 can consume it in place of product 3528. The sum then goes to tier eight and the product goes to tier one. This costs seven extra points. The lower bound of 62,043 already rules out a cheaper way to force this change. The following commands show the unforced plan, the failed six-point allowance and the best forced plan.

```bash
set -- --parent seed --window 3528,3529 --lag 2 --levels 15 --keep 0 --beam 0 --pool --carry 1
"$bin" "$@" --budget 0 --expect 8d425cb959d4e052
"$bin" "$@" --budget 6 --require-carry
"$bin" "$@" --budget 7 --require-carry --expect b5971e42d7f73248
```

## A case where both outputs help

Use the [restored archive](README.md#build-and-replay) for the remaining examples. On `95e3c88d` in [10168,10195], the best two-output proposal changes C[0,8] and C[1,8]. For C[0,8], it combines inner indices 6 and 9 before leaving the interval and passes index 8 separately. For C[1,8], it exchanges the two slots carrying indices 8 and 9. These slots have different tiers and their consumers occur later.

| Choices | Graphs tested | Best score |
| --- | ---: | ---: |
| Fixed graph | 1 | 62,001 |
| Exchange two terms between local additions | 6 | 62,001 |
| Rebuild one output with up to five terms | 12 | 62,000 |
| Rebuild two outputs with up to five terms each | 53 | 61,999 |
| Choose operands at issue time for all eligible outputs | One dynamic search | 61,999 |

The lag covers all orders and the beam limits are disabled for this comparison. The table concerns temporary tiers through 15 with the crossing tiers fixed. Only one of the 53 two-output proposals reaches 61,999. It is the fourth proposal in the scan.

```bash
set -- --parent 95e3c88db217c6e9 --window 10168,10195 --lag 28 \
  --levels 15 --keep 0 --beam 0 --budget 0
"$bin" "$@" --forest 5 --forest-cap 0 --two-outputs --start 3 --count 1 --expect 7ae93b3cbce3063f
"$bin" "$@" --pool --expect 230d2e0a1238320e
```

## Replaying the ten points

The first scan used a smaller lag than the comparison above and reached 62,000. The fifth command revisits its interval and obtains the other point. The commands below reproduce the seven successive recorded programs using the restored parents. Each packed scan uses a subset of the original intervals that includes all its selected changes.

```bash
set -- --levels 15 --budget -1
"$bin" "$@" --parent 95e3c88db217c6e9 --window 10168,10195 --lag 9 --keep 0 --beam 0 \
  --forest 4 --forest-cap 12 --two-outputs --same-axis --pack --expect 1bca2db5dbc4b74d
"$bin" "$@" --parent 1bca2db5dbc4b74d --window 1079,1112 --stride 2485 --lag 10 \
  --keep 0 --beam 0 --forest 5 --forest-cap 24 --two-outputs --pack --expect d64f0d0bd3d2a4fe
"$bin" "$@" --parent d64f0d0bd3d2a4fe --window 10578,10625 --lag 11 --keep 0 --beam 0 \
  --forest 6 --forest-cap 0 --exports --pack --expect 0a1cfd0896082eac
"$bin" "$@" --parent 0a1cfd0896082eac --window 1289,1322 --stride 406 --lag 10 \
  --keep 48 --beam 9000 --pool --pack --expect 7f769baf8217b912
"$bin" "$@" --parent 7f769baf8217b912 --window 10168,10195 --lag 28 \
  --keep 0 --beam 0 --pool --expect 75677fbe9868fe43
"$bin" "$@" --parent 75677fbe9868fe43 --window 3697,3737 --stride 5040 --count 2 \
  --lag 11 --keep 48 --beam 9000 --pool --pack --expect 7a3b134ad235f5f9
"$bin" "$@" --parent 7a3b134ad235f5f9 --window 3688,3711 --lag 7 --keep 32 --beam 5000 \
  --take 3533,3700,3706 --pool --expect 8bb39c74fe11429c
```

| Start | Proposals or intervals | Improvements | Selected | Score |
| --- | ---: | ---: | ---: | ---: |
| `95e3c88d`, two outputs on one axis | 54,539 | 1 | 1 | 62,000 |
| `1bca2db5`, two outputs | 223,313 | 6 | 2 | 61,998 |
| `d64f0d0b`, changed outgoing terms in one interval | 165 | 1 | 1 | 61,997 |
| `0a1cfd08`, all-output search | 1,496 | 2 | 2 | 61,995 |
| `7f769baf`, revisit one interval | 1 | 1 | 1 | 61,994 |
| `75677fbe`, 41-instruction intervals | 1,495 | 3 | 2 | 61,992 |
| `7a3b134a`, a new input copy and all reductions | 27,727 | 2 | 1 | 61,991 |

The fourth scan uses 34-instruction intervals every seven instructions. The beam clipped at least one layer in 1,265 intervals. Replaying only the two winning intervals with both beam limits removed gives the same cost and a different schedule (`450aea5e`). The winning intervals are [1289,1322] and [1695,1728]. Each needs more than a change to one output in the explicit forest comparisons with lag 10. Before the dynamic search, repeating the capped two-output search gave zero improvements in 223,687 proposals. Removing the cap and permitting six source terms gives 40 wins among 636 proposals in the first interval and 24 among 1,086 in the second.

The sixth scan changes which terms feed eight additions in [3697,3737] and four in [8737,8777]. All outgoing slots retain their original labels. The beam clipped some layers in 1,372 intervals, including both selected intervals. Each of the two still saves one point at lag 11 with the beam limits removed. Using the same scan on `7347543d` gave zero improvements in 1,502 intervals, with clipping in 1,408.

### A copy that pays for itself after changing two additions

The seventh scan uses 24-instruction intervals every eight instructions, allowing two or three product reads to share a new copy. In [3688,3711], the products numbered 3700 and 3703 are the contributions with inner indices one and zero to C[5,2]. Swapping their roles in the two additions lets the solver compute index zero first. It then copies A[5,1] from tier four to tier one for products 3700 and 3706. The new copy costs four and the multiplication reads save six. Addition reads cost one more, leaving a net saving of one.

This interval has 18 choices for a new copy. With the old reduction graph, none saves a point. With all reductions free, exactly one does. The four commands here allow all orders and remove both beam limits. Only the last improves on 61,992. The same cost can be attained by allowing the explicit exchange of terms 3700 and 3703 alongside that copy.

```bash
set -- --parent 7a3b134ad235f5f9 --window 3688,3711 --lag 25 --levels 15 --keep 0 --beam 0 --budget 0
"$bin" "$@"
"$bin" "$@" --pool
"$bin" "$@" --take 3533,3700,3706
"$bin" "$@" --take 3533,3700,3706 --pool --expect 8bb39c74fe11429c
```

Across all 27,727 proposals the original lag and beam limits clipped layers in 14,755. Holding the reduction graph fixed gave zero gains with clipping in one proposal. On the bundled seed the same two searches saved eight and three points respectively. Both gave zero gains on `7347543d` in 28,595 proposals and on `c10b8388` in 29,219.

## Controls at 61,572

These scans use the same arguments on each parent. Counts in the first three rows are individual plans. Counts in the last two rows are intervals. In both all-output scans the beam clipped some layers. The [manifest](strip_runs.json) records the exact arguments, counting rules and program digests for [replay](STRIP.md#replaying-the-saved-trials).

| Scan | Seed at 62,036 | `7347543d` | `c10b8388` |
| --- | ---: | ---: | ---: |
| One output, up to six terms, 41 instructions | 942 of 61,596 | 0 of 76,308 | 0 of 70,376 |
| Two outputs, each changing its exits, 34 instructions | 6 of 131 | 0 of 1,681 | 0 of 1,164 |
| Two outputs on one axis, 28 instructions | 149 of 56,315 | 0 of 57,124 | 0 of 57,415 |
| All outputs, 28 instructions | 12 of 1,310 | 0 of 1,316 | 0 of 1,302 |
| All outputs, 34 instructions | 30 of 1,496 | 0 of 1,503 | 0 of 1,487 |

Combining a single-output forest with a change to one raw read also gave no improvement in 973,193 proposals on `7347543d` and 964,142 on `c10b8388`. Rebuilding one input tree with deletions and one output forest found no shorter tie in 942,734 proposals on `c10b8388`. The two [short deletion examples](STRIP.md#two-14-instruction-examples) on `d9534bcb` still work under the dynamic solver.

### Can forcing a spanning term keep the score?

On `7347543d`, forcing term 10292 into [11025,11027] costs nothing. The addition at 11027 uses 10292 and the later reader gets term 10610 instead. Both are tier-eight partial sums of C[2,9]. The order and all tiers stay the same.

```bash
set -- --levels 15 --keep 0 --beam 0 --pool --carry 1 --require-carry
"$bin" "$@" --parent 7347543d579d091c --window 11025,11027 --lag 3 --budget 8 \
  --expect eb2c8ae27f9d4638
set -- "$@" --window 512,535 --stride 1 --lag 7 --budget 0 --seed 26396504 --pack
"$bin" "$@" --parent 7347543d579d091c --expect 4147a934cf69bc7f
"$bin" "$@" --parent c10b838882e0826a --expect 3a5b5ccfa6765c34
```

In the last two commands the eligible intervals are 24 instructions wide. None improves the score. The beam limits are disabled and lag seven restricts the ordering. The zero-seed controls had identical counts of feasible and selected intervals.

| Parent | Eligible | Equal cost | Selected | Product positions changed |
| --- | ---: | ---: | ---: | ---: |
| Bundled seed | 1,414 | 6 | 6 | 23 |
| `7a3b134a` | 1,431 | 10 | 8 | 23 |
| `7347543d` | 2,114 | 89 | 34 | 16 |
| `c10b8388` | 2,260 | 83 | 34 | 22 |

Allowing all orders in the same 24-instruction intervals on the last two parents increases the tie counts to 91 and 84. Each assembled schedule uses 35 intervals and changes 83 and 81 product positions respectively. The global beam limit of 350,000 never binds in either run. Neither improves the score.

With 16-instruction intervals, all orders permitted and the same requirement, these two parents give 92 ties among 1,868 intervals and 95 among 1,993. For three-instruction intervals the solver finds 54 ties among 1,223 and 66 among 1,344. The starting lower bound is at least the parent score in all 2,567 of these smallest cases.

Both assembled programs at 61,572 and both of their parents underwent the same [48 follow-up walks](STRIP.md#equal-cost-alternatives-and-follow-up-walks) with 17 repair steps each and no prior retiming stages. All 192 trials tied.

Allowing optional use of up to eight spanning terms gave 19 strict improvements in 247 eligible 34-instruction intervals on the seed. None of the ten selected changes actually used the extra terms. With the same settings there were no strict gains at 61,992 or on either of the 61,572 parents. These scans used a beam and lag ten.
