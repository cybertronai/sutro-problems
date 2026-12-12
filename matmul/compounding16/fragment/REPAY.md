# When a more expensive intermediate schedule helps

On the bundled 62,036 program a change costing one point makes a seven-product repair worth two. Every proper subset either exceeds capacity or fails to improve the starting score with the same window. On a later schedule, a cost-neutral exchange of four values makes a previously unsuccessful repair work. A separate experiment on long-lived copies recovers **61,565** from 61,567. The latter two examples reproduce gains first found by other workers in this experiment.

## Replay

From the repository root, build the Rust binaries together. The bundled cases need the shared Python checker and its dependencies. The other cases also need the [restored archive](README.md#build-and-run).

```bash
here=matmul/compounding16/fragment
bin="$here/target/release"
cargo build --manifest-path "$here/Cargo.toml" --bins --release --locked
"$bin/charge-replay" --bundled
"$bin/charge-replay" --list
"$bin/charge-replay" --case neutral-cycle
"$bin/charge-replay" --full
```

[The driver](src/bin/charge-replay.rs) reads the [recorded commands and results](repay.json), runs its sibling executables with `--check` and compares parent and child SHA-256 values, scores and selected counters. It never submits candidates. The default runs 26 short cases, including 13 on the bundled seed. `--full` adds seven samples and takes several minutes. Use `--case NAME` to run any one of them.

A case digest hashes the sequence of child SHA-256 strings, one per line including the last newline. A dash records that the order solver found no feasible schedule. Its score is `null` and there is no candidate to verify. The keys in `checks` are JSON pointers summed over trials, or prefixed by a zero-based row number as in `0:/child` for direct comparison. The input file digest can differ from a fresh emission of the same assignment because the latter colors physical addresses again.

All indices below are zero-based. An instruction interval [a, b) includes a and excludes b. SSA value numbers 0 through 511 are inputs. Instruction j produces value 512 + j. A product rank counts multiplications only.

## Spend one, recover two

```bash
"$bin/force" --parent seed --tiers 1,2 --target 9957 --debt 1 \
    --window 3686,3693 --seed 2127448 --beam 4000 --audit
```

At instruction 9445 a copy of A[4,11] has two readers. Moving it from tier 1 to tier 2 adds two points. The next instruction forms the term for C[4,14] at k = 11. Moving its result in the other direction saves one point on the add at 9447. This frees tier 1 just in time for [9447,9461) to load B[10,15] there. A[4,11] stays live until B[11,15] can use the same tier 1 slot.

| Changes before the window | Before local repair | Best retained cost |
| --- | ---: | ---: |
| Neither | 62,036 | 62,036 |
| Copy alone | 62,038 | 62,036 |
| Product alone | Tier 1 full | Infeasible |
| Both | 62,037 | **62,035** |

The independently checked child is `a9b3fa94121f6dd1`. No layer exceeded the beam width in any of the three feasible replays. The solver still uses the [ordinary extraction and routing limits](README.md#how-the-search-works). The control fixes every other exterior assignment. [The regression test](src/parity/search/charge/tests.rs) checks the intermediate charge, each proper subset and the final bytes.

This small case was narrowed after a 64-seed search. The `paid-sample` replay first searches for a successful two-tier exchange on each seed. It then repeats the selected repair on every feasible subset, preserving both the trial seed and the local draw with `--window-seed`. All 64 searches returned a strict improvement through a one-point increase. **55 of those 64 windows also improved the unmodified parent**. Of the remaining nine, seven required both changes in these matched trials. These controls condition on a successful repair. Its selected window has an advantage over a fresh random proposal.

### How the exchange is selected

[The residual graph](src/parity/search/charge/force/graph.rs) has one vertex per distinct lifetime endpoint on two chosen tiers. A move from the cheaper to the dearer tier gives a forward arc weighted by the price difference times the number of reads. The reverse move gives a backward arc with the opposite weight. Vacancies permit zero-cost arcs between neighboring cuts. A feasible dual with zero gap makes every reduced cost nonnegative. Pairs for which the solver cannot establish this are counted in `unresolved` and skipped.

Forcing one arc and finding the shortest return path gives the minimum extra charge for changing that value under fixed lifetimes on those tiers. Ties favor fewer changed values, then a seeded path. `--branch K` retries with each of up to K companion values excluded individually. [The search](src/parity/search/charge/force.rs) ranks opportunities to share an input, probes windows, and selects compatible gains by weighted interval scheduling. `--audit` enumerates all subsets of a specified exchange of up to 16 values and reruns the same fixed window.

## Resolve a capacity conflict across several regions

```bash
"$bin/repay" --parent seed --seed 2050210 --pair 717 --variant 0 \
    --overdraw 4 --radius 14 --contacts 4 --tries 1 --flex 11 --gain 0 \
    --attempts 2 --width 13 --length 512 --beam 176 --rounds 0 \
    --balance 6 --layers 1 --shift 1 --detail --check-all
```

[The line search](src/parity/search/charge.rs) projects selected changes onto [parity-compatible exchanges](PARITY.md). It can use the [second exchange](src/parity/search/charge/repair/balance.rs) to free a needed slot. This starts with a provisional graph. Only a complete feasible schedule can proceed to ordinary local search or emission.

Here the first pair is 717, exchanging inner indices 12 and 13. It overfills tier 3 at cut 1982. Pair 103 exchanges rows 6 and 7, clearing that cut. The [order solver](ORDER.md) then changes the order and the tier 1 and 2 assignments together in three ranges [1891,1935), [1951,1989) and [4755,4801). These coordinates omit copies internal to the selected tiers. The result is **62,035**, SHA-256 prefix `61881c7cbec512c4`. No ordinary window search follows because `--rounds 0` is set.

Matched controls on this seed tie the parent when reducing the displacement bound from four to any of zero through three, omitting projection, omitting the second exchange, testing only one candidate or setting `--flex 0`. Changing a search option may change which candidate is tried. For a useful counterexample, changing the seed to 2050056 and the pair to 89 also gives 62,035. A second pair releases six cuts in that run, yet a simpler run without the capacity stage also saves one. Across the 36 searches in `coupled-sample`, eleven improved the seed and the best reached 62,034.

In `repay`, `--overdraw D` sets the displacement limit. `--balance` caps the number of complementary pairs and `--layers` limits the number of additional exchanges. Its `--shift` bits 1, 2, 4 and 8 allow relocating a conflict, require a different axis, allow an unpaired fallback or favor direct savings. The `--flex` bits 1, 2, 4 and 8 enable interchangeable terms, alternate raw sources, temporary input copies and a movement preference on ties.

## Reprice first, then move a product

On `c54cd216` at 61,568, `original-recovery` found a one-point gain after sampling seven tier pairs and composing three line exchanges. The winning window is far from those exchanges. Replaying a smaller change revealed that a single cycle suffices.

```bash
"$bin/force" --parent c54cd216 --tiers 3,4 --target 16 \
    --window 28,40 --seed 17355655966389063929 --neutral --audit
```

A[1,0] and the k = 0 term of C[1,7] move from tier 3 to tier 4. A[1,1] and the k = 1 term move in the other direction. These are values 16, 670, 17 and 677. With all other lifetimes fixed, each of the 14 nonempty proper subsets violates capacity. The unchanged parent misses the window. All four changes together cost zero, giving `264c9d632a0a2b35`. Repairing instructions [61,91) on that input yields **61,567**, `bb36262061206827`. The two beams trimmed five and seven layers respectively.

[The alternative search](src/parity/search/charge/force/ordered.rs) can find the same saving without a prescribed operand or window.

```bash
"$bin/force" --parent c54cd216 --seed 2036007 --range 2,8 \
    --mask 1 --sites 2 --probes 3 --lift 16 --shift 12 \
    --radius 14 --lift-mask 9 --check
```

This considers 1,543 candidate source occurrences across tier pairs before reaching the successful assignment. Two exchanges are feasible within the allowed price, and the first tested one is the same four-value cycle. The [product move](src/parity/search/charge/lift.rs) takes the multiplication at rank 38 toward rank 29, where a cheap copy of A[1,0] already exists. It brings the B[0,2] copy at instruction 71 along with the multiplication at 83. The proposed schedule appears three points cheaper but is short of storage at 18 tier and cut positions. The solver searches the compressed range [50,96) with displacement up to 12, visiting 107,294 order states and 1,934,961 placement states. The products finish at ranks 29 and 31. The verified child `106a0632911b084b` saves one point.

With `--tiers 3,4 --target 16 --origin 29,38` in place of `--range 2,8`, displacements 9 through 11 miss, and 12 through 14 succeed. The same range on `264c9d63` with ordinary ordering, local terms and alias reads tied through displacement 16. The movement mode keeps one or more suppliers together across a longer distance before rescheduling. In `force`, `--lift` bounds that distance in product ranks and `--shift` sets the final displacement on the compressed clock. The `--lift-mask` bits are 1 for earlier, 2 for later, 4 for equal-price suppliers, 8 for keeping the other operand, 16 for a live alternative, 32 for an ancestor and 64 for both sides of the receiving use.

Across eight seeds the window method recovered 61,567 with 80 probes and the displacement method with ten product trials. One displacement trial can be much more expensive than one window. These searches were tuned after seeing a successful example.

## Bypass a high copy

```bash
"$bin/relay-shift" --parent 92dbbedb --remove 3257 --trim \
    --sweep 0,13 --flex 1 --radius 14 --check
```

[The high-tier search](src/parity/search/charge/high.rs) treats storage at or above tier 14 as a common pool while ordering a selected region. Here it removes the A[7,1] relay at instruction 3257 and bypasses a short predecessor. The original source must survive longer, raising peak demand from 461 to 462 for one cut [3242,3243). Six high values have endpoints in the affected region. They must use at most three available places there.

| Displacement limit | Result |
| --- | --- |
| 0 through 4 | No feasible order returned |
| 5 or 6 | 61,566 |
| 7 through 13 | **61,565** |

At displacement seven the child is `958c6b0fb532da77`. The [final packing](src/parity/search/charge/high/chains.rs) processes intervals in either time direction, reuses the compatible address with the most reads so far and assigns the busiest chains to the cheapest tiers. It takes the less expensive of those two covers. The address count equals peak occupancy. Minimizing read cost for that count remains heuristic. The successful cover has 210 one-read addresses, 195 two-read addresses and 56 three-read addresses, costing 14,524 in total. The temporary tier used in the ordering pass is replaced before billing.

The driver also supports inserting a copy with `--relay LOW,AFTER,TIER`. Later reads of the nearest ancestor still in use past that point are redirected. `--match LO,HI` can limit the high pool to roots with at least two reads ending inside the region and single-read definitions born there and used later. The `high-relays` example saves five points on high addresses but pays eight more elsewhere. Its actual bill rises from 61,565 to 61,568.

## Repeated repairs on two fixed parents

* On `7347543d` at 61,572, two matched twelve-seed runs tested an initial one-point increase followed by up to four rounds of targeted repairs. [The sampler](src/bin/repay/sites.rs) tracks mathematical product identities through changes of order. It revisits newly shared inputs, products that have become more expensive and earlier successful regions. [A closing exchange](src/bin/repay/close.rs) rebuilds the line system to try to recover the remaining increase. With `--close 4`, 119 of 288 starts reached the original cost again, compared with 107 of 288 with `--close 0`. These searches made 84,835 and 84,833 window probes. With `--chain` a recovered tie can change subsequent proposals. Neither run beat 61,572.
* At 61,565 on `ac510274`, `last-price-sample` tested 5,010 directed cycles. Of those, 4,916 cost one or two points. Across 34,530 probes, 1,429 cycles recovered exactly their cost by compatible window repairs. Further assignment or order changes saved something in 62 of 1,554 attempts, with no strict improvement over the parent.

## All orders near the tier 7 conflict

The [proposed 61,564 assignment](../README.md#check-the-tier-7-conflict) changes 19 values and leaves tier 7 one slot short across cuts [1774,1778). Allowing displacement through 13 leaves this unresolved. The following cases test the entire 32-instruction region [1760,1792). Displacement 31 permits every order within that region. Tier 1 and 2 copies may change globally, and mobile terms may exchange consumers of the same output when both ends are inside the region.

```bash
"$bin/charge-replay" --case all-orders-raw
"$bin/charge-replay" --case fourth-and-seventh
```

| Case | Compressed region | Order states | Transitions | Placement visits | Result |
| --- | --- | ---: | ---: | ---: | --- |
| `all-orders` | [1744,1776) | 2,125 | 2,450 | 12,541 | Empty after step 1760 |
| `all-orders-raw` | [1744,1776) | 11,378 | 50,233 | 186,523 | Empty after step 1761 |
| `seventh-slot` | [1743,1774) | 11,804 | 14,233 | 278,226 | 61,567 |
| `fourth-and-seventh` | [1740,1770) | 18,095 | 35,879 | 46,584,971 | 61,566 |

`relay-shift --explain` reports cumulative counts including the fixed prefix. The second case additionally permits alternate live raw sources and temporary input copies. Both searches run out of legal orders with the proposed exterior placements. Their scope leaves other placements, dependencies and regions open.

The last two cases use the first case's operand rules and let the values produced at 1436 and 1773 compete for one tier-7 slot and the low slots. The fourth also shares up to three tier-4 slots and releases values produced at 1629, 1767, 1771 and 1776. Copies inside those enlarged sets disappear before ordering and can be rebuilt elsewhere. Repeating the fourth command from [the fixture](repay.json) with `--flex 7` in place of `--flex 1` returns the identical child `05439486acc4` after 173,132 order states, 667,712 transitions and 975,827,116 placement visits.

In `retier-seven`, changing the copy at 1436 to tier 8 gives a checked **61,565** even with zero displacement. Its new address packing gives `6acd6cd2c417`. The [shared experiment](../RESULTS.md) reaches the same score by changing that price.

### A tier 3 conflict that does admit an order

```bash
"$bin/relay-shift" --parent ac510274 --price 6167,3 \
    --shift 31 --radius 9 --flex 7 --check --explain
```

Moving the k = 9 term of C[12,8] from tier 4 to tier 3 appears to save one point. It leaves tier 3 over capacity for thirteen cuts. Searching all displacements within [6164,6196) repairs the shortage. In the checked child, C[14,8] combines terms 8 and 9 early enough to retire a tier 3 operand before the next demand. Reading that new sum at tier 2 costs the saved point. Both `--flex 1` and `--flex 7` return `f639477781a6` at 61,565. They explore 35,397 and 3,302,091 order states respectively.

## Running other searches

To explore other schedules, `repay --support N` tries up to N windows around existing copies and their readers. `--retouch K` probes neighboring pairs between rounds, `--credit` bounds their extra cost and `--reserve` preserves a tie before risking another increase. `--joint 5` varies the [joint assignment solver](FRONTIER.md) at the final round. `--extra M` allows one-point losses on up to M additional proposals for that solver.

The charged search is opt-in. [The library entry points](src/parity/search/charge.rs) are `parity::charge::{menu, overdraw}`, `force::search`, `force::ordered::search`, `lift::{proposals, attempt}` and `high::attempt`. The three search binaries accept `--file FILE` for direct IR and `--check` for independent verification. `repay --check-all` also checks the intermediate candidates it keeps. Only explicit `--submit` on an archived parent can submit a strict improvement.
