# Bounded instruction orders and shared storage

An [order search](src/parity/marginal/frontier/forks/compose/order.rs) chooses a legal operation order, carrier locations and paid transfers together. It can also change the reduction trees. Two historical gains from the lab give small tests of this joint search. The starts and intervals were chosen after seeing those gains, so these are recovery experiments.

Build from the [main instructions](README.md#build-and-run). The examples run from the repository root. Set `bin=matmul/compounding16/fragment/target/release` and use `r="$bin/sutro-fragment"`. The archive is required for the historical parents. `--parent seed` always means the bundled 62,036 program.

## Eight earlier assignments enable a seven-instruction change

This example uses only the bundled seed. It was isolated from a larger solve that allowed every exterior addition on tiers 5 and 6 to switch between those tiers. At most two switches may be active at any time.

```bash
points=736-737,740-741,869-870,877-878,1140-1141,1148-1149,1273-1274,1277-1278
for priority in 257 258 262400
do
  "$r" --parent seed --kind order --first 1 --last 2 --local-terms \
    --bands "$points,1564-1571" --lead 6 --lag 6 --ties \
    --exterior 5,6 --exterior-width 2 --exterior-mask 68 --tie-mask "$priority"
done
```

All nine intervals use the instruction numbers after removal of 162 copies internal to tiers 1 and 2. Intervals are zero-based and half open. Only the last interval can change instruction order. Each earlier interval contains a single addition. `--local-terms` allows interchangeable mobile terms only if both their producer and their original consumer lie in the selected intervals. Tiers 1 and 2 still have globally optimized carrier paths.

The cheapest result costs **62,035**, one less than the start. In the first eight intervals, matching partial sums of C[1,2] and C[2,2] exchange their tiers. The four pairs end at inner indices 7, 9, 11 and 13. The C[1,2] partial at tier 5 retires earlier than its C[2,2] counterpart would have. This frees room for a tier-5 copy of B[15,2] before the C[2,2] reduction. That reduction adds inner index 14 before 15. The retained carrier for B[15,2] can also feed C[0,2] at tier 1.

| Secondary objective among primary optima | Minimum | Child SHA-256 prefix |
| --- | ---: | --- |
| Moved operations, 257 | 6 | `8a2a3d4190a2a0ed` |
| Total absolute distance, 258 | 18 | `8a2a3d4190a2a0ed` |
| Changed exterior assignments, 262400 | 8 | `e5160a6629b0c360` |

For the first result the old instruction indices in the final band are `1564 1568 1569 1570 1566 1565 1567`. The first product stays in place but its consumer must be allowed to change. Excluding that product by starting the last band at 1565 loses the gain. Each of the eight leave-one-out trials on the earlier additions also lost the gain, even allowing all permutations of the seven last instructions. A single simultaneous switch fails. With two simultaneous switches, the smallest symmetric displacement that suffices is four. These controls passed independent verification.

The [automatic selector](src/parity/marginal/frontier/forks/compose/order/exterior.rs) places a band around each eligible transfer and can follow the incoming sums backward. It adds earlier producers as singletons. This generalizes the example to the whole seed.

```bash
for trail in 0 8
do
  "$r" --parent seed --kind order --first 1 --last 2 --local-terms \
    --copy-radius 4 --copy-trail "$trail" --lead 4 --lag 4 --ties \
    --exterior 5,6 --exterior-width 2 --exterior-mask 68 --tie-mask 262400
done
```

At trail zero the 28 merged neighborhoods give 62,022 (`a5451ae30eb6ce95`). At trail eight the solver adds 531 singleton bands, makes eight switches and reaches 62,021 (`74b80f49f8813e84`). Both settings still score 62,036 at displacement three. Both tie at 61,572 on `7347543d` and `c10b8388`, and at 61,660 on `ee0fead7`. The final scores measure these starts and bounds, with the old copy positions selecting the neighborhoods.

`--copy-sites` selects transfer destinations (1, the default), transfer sources (2), and direct product reads (4) by exterior tier. `--limit` limits the number of triggers before merging. A nonzero seed shuffles their priority. The arithmetic ancestry search starts at additions up to the trail distance outside the active neighborhoods and follows both operands.

## A threshold at eight instructions

The 61,573 input `dcb98e0b074c4e21` is a precursor from the [second priced walk](PARITY.md#a-second-priced-walk). We restrict reordering to its old operations [9909, 9939). Positions passed to the solver count the instructions left **after** it erases copies internal to the selected pool. All indices start at zero and the right endpoint is exclusive. A fixed-tree solve frees all transfers within tiers 1, 2 and 3. It cannot save a point even with the whole interval free to permute. Interchangeable arithmetic inputs allow a saving at displacement eight.

```bash
for d in 7 8
do
  "$r" --parent dcb98e0b074c4e21 --kind order3 --last 3 --terms \
    --from 9467 --until 9496 --lead "$d" --lag "$d" --ties
done
"$r" --parent dcb98e0b074c4e21 --kind order3 --last 3 \
    --from 9467 --until 9496 --lead 28 --lag 28 --ties
```

| Allowed storage | Arithmetic | Symmetric displacement | Score | Child SHA-256 prefix |
| --- | --- | ---: | ---: | --- |
| All tiers 1–3 | Fixed | 28 | 61,573 | `8cf50290d6b8c09a` |
| All tiers 1–3 | Interchangeable | 7 | 61,573 | `3a05909725bf7221` |
| All tiers 1–3 | Interchangeable | 8 | **61,572** | `f6ffe917beaa3fc8` |
| Tiers 1 and 2, one shared slot at tier 3 | Interchangeable | 7 | 61,573 | `6859a6e49ec6ede9` |
| Tiers 1 and 2, one shared slot at tier 3 | Interchangeable | 8 | **61,572** | `2b4c2e2b4ccdd1f0` |

One slot suffices because the solver can use a vacancy even when its physical address changes. The product for row 2, column 15, inner index 11 goes from tier 2 to tier 3. The product for row 1, column 15, inner index 7 goes from tier 3 to tier 1 during that lifetime. The reduction can now form the sum of products at inner indices 4 and 7 before consuming the product at 11.

```bash
for m in 0 1 2 3
do
  "$r" --parent dcb98e0b074c4e21 --kind loan-order --first 3 --last 0 \
    --lanes 1 --age 4 --mask "$m" --terms --from 9696 --until 9726 \
    --lead 8 --lag 8 --ties
done
```

Mask 0 only lends existing vacancies. Mask 2 also makes short additions eligible. Both tie at 61,573 through displacement 12. Masks 1 and 3 expose short products and both reach 61,572 at displacement eight. The one-slot solve with mask 1 took 58 ms and the full triple took 1.59 s in these runs. The 35 individual pairs of fixed physical addresses at tiers 3 and 4 and the 28 choices of two consecutive addresses at tier 3 and one at tier 4 all tied at displacement eight. Each trial used its own collapsed clock for [9909, 9939).

## Moving the raw load and borrowing a slot

The other precursor `7d3239d8647a3315` comes from [the lab search](../lab/after-edit.json). A [raw pivot](src/parity/marginal/frontier/forks/compose/order/exchanges/pivots.rs) moves a loaded value from A[9,6] to A[9,10]. The original two users can read A[9,6] at tier 4. Their two counterparts computing those same outputs at inner index 10 can now read the new tier-1 copy. During the pivot, a spare tier-4 slot holds the product at row 6, column 1, inner index 6.

```bash
for d in 12 13
do
  "$r" --parent 7d3239d8647a3315 --kind loan-order --first 4 --last 0 \
    --lanes 1 --age 4 --mask 0 --terms --pivot-gap 16 \
    --from 2670 --until 2703 --lead "$d" --lag "$d" --ties
done
```

The result at 13 is **61,573**, digest `61374b9409b458e9`. The same interval at 12 ties at 61,574. A matched comparison at displacements 13, 14 and 16 tested every combination of three switches. Removing *any* of `--terms`, `--pivot-gap 16` or the shared slot prevents the gain at all three displacements. For the last switch, replace the loan settings with `--kind order --first 1 --last 2`. Every switch uses the same collapsed interval. All 24 children passed the independent checker.

## How the dynamic program works

An instruction can advance by `--lead` or wait by `--lag` positions. Their sum must be at most 62. The default is two each way. Optional `--bands 150-180,280-305` restricts motion to disjoint intervals. The solver still prices the whole program including lifetimes crossing those intervals.

At step *k*, every operation before *k − lag* has already run, and none at or after *k + lead* has run. A bit set tracks which operations between these two positions have run. The operation at its last legal position is compulsory if still pending. For every other choice the solver checks availability of all operands. It computes the free exterior slots after reads and before writing a result. It rejects a write that exceeds capacity.

For a fixed executed set, and any pending operand or placement changes, every path has identical live value identities and free exterior capacities. This invariant is checked at merges. A [carrier table](FRONTIER.md) stores the minimum bill for each feasible placement of those values. Internal copies were removed before scheduling. The table prices transfers, raw duplication and retirement at each cut. The terminal price includes reading all outputs. The winning path reconstructs the changed order and operands, solves for paid transfers again and checks the emitted program against the predicted bill.

With `--terms`, each mobile arithmetic result is a single-use token labelled by its output. Its old consumers may take any available token with that label. Every product appears once, and two tokens combined by an addition disappear before the new sum is made available. Consequently an executed set determines the live count per output. The table uses canonical numbers within each output. The winning path remembers the ranks it consumed to reconstruct actual reductions. The IR check accounts for all sixteen products of every output.

The `order_states` counter counts reachable scheduling states processed, before the final layer. `peak_orders` is the maximum across layers. `transitions` counts feasible advances, including alternative operands and any distinct secondary score cohorts. `state_visits` counts logical carrier entries inspected during relevant events. It excludes intermediate shortest path states. `decisions` counts the distinct choices retained for recovery across all layers, including ones subsequently discarded as unreachable. The cache matches full normalized price vectors and event data. Compaction retains all winning ancestors. Neither operation limits the search.

### Comparing the same displacements

The two-tier solver jointly selects operations and all internal copy paths. These commands recover the first two numerical columns.

```bash
for d in 0 1 2 3 4 5 6 8
do
  for terms in "" "--terms"
  do
    "$r" --parent seed --kind order --first 1 --last 2 --seed 0 \
      --lead "$d" --lag "$d" --ties $terms
  done
done
```

| Displacement | Seed, fixed operands | Seed, interchangeable | `7347543d579d091c`, either mode |
| ---: | ---: | ---: | ---: |
| 0 | 62,036 | 62,036 | 61,572 |
| 1 | 62,036 | 62,036 | 61,572 |
| 2 | 62,036 | 62,034 | 61,572 |
| 3 | 62,033 | 62,031 | 61,572 |
| 4 | 62,015 | 61,999 | 61,572 |
| 5 | 62,014 | 61,998 | 61,572 |
| 6 | 62,013 | 61,997 | 61,572 |
| 8 | 62,005 | 61,996 | 61,572 |

At displacement four, the two seed digests start with `b2f7de6f1e5eb5d8` and `a47abeab8e7a1b29`. Adding `--term-swaps 24` permits exchanges of exterior arithmetic operands and yields 61,998 with two exchanges (`95a639c03560fd65`). At displacement 24 the seed with fixed operands reaches 61,994 (`4794c28ecbb5fe39`).

The 61,572 input also tied at displacement 31 with both operand policies on tiers 1 and 2. Fixed operands required 1,796,025 scheduling states and 5,153,762 feasible advances. With interchangeable operands those counts rose to 137,968,949 and 392,178,545. The latter run visited 1,879,455,820 logical carrier states. Tiers 1 and 3 tied at displacement 20 with interchangeable operands, after 445,828,101 advances. These are exact negative results for the stated operators and bounds. Broader input reassignment, additional storage tiers and arbitrary unbounded permutations remain outside those results.

The independent 61,660 input `ee0fead7` also tied with fixed operands at displacement 31 on tiers 1 and 2. Its 1,893,758 scheduling states gave `d9145db3e41d133d`. With interchangeable operands it tied at displacement 21 on the same pair and at 14 on each of 1 and 3 and 1 and 4.

The [early checks](src/parity/marginal/frontier/forks/compose/order/guard.rs) reject a start when a required predecessor or sum is missing, or when the destination is full and neither operand can free it. They apply only to dense orders with stable placement and operand rules. On the fixed-operand 61,572 run at displacement 31, the median elapsed time in a paired local test fell from 8.30 to 4.11 seconds. The tested schedule hashes and state counts were unchanged, including the 32 dashboard controls.

## How many operations have to move farther?

A [sparse placement](src/parity/marginal/frontier/forks/compose/order/jumps.rs) adds specific legal positions to the ordinary bounds. A link `new-old` lets the old instruction run at the new position. For each instruction the solver reserves one bit from its earliest legal position through its latest, including any gaps in between. It frees the bit just after that deadline and can reuse it for another instruction. The limit is 64 overlapping intervals, regardless of how far apart the two ends of a link are.

The 61,572 recovery needs just **two** moves beyond distance seven. Both delay additions of output C[2,15] by eight positions. The 61,573 recovery needs **three** beyond twelve. Two advance the product for row 7, column 1, inner index 10 and its addition by 13 positions. The third delays the product at row 9, column 1, inner index 6 by 13. The indices below are on each solver's collapsed clock.

```bash
"$r" --parent dcb98e0b074c4e21 --kind loan-order --first 3 --last 0 \
  --lanes 1 --age 4 --mask 1 --terms --from 9696 --until 9726 \
  --lead 7 --lag 7 --links 9716-9708,9717-9709 --tie-mask 768 --ties

"$r" --parent 7d3239d8647a3315 --kind loan-order --first 4 --last 0 \
  --lanes 1 --age 4 --mask 0 --terms --pivot-gap 16 --from 2670 --until 2703 \
  --lead 12 --lag 12 --links 2679-2692,2680-2693,2687-2674 --tie-mask 768 --ties
```

All three proper subsets of the first list scored 61,573 (`6859a6e49ec6ede9`). All seven proper subsets of the second scored 61,574 (`af21d9b04222478c`). For the empty subset omit `--links`. The two complete lists recreate `2b4c2e2b4ccdd1f0` and `61374b9409b458e9` respectively.

Allowing **all** links out to the full displacement and minimizing the number used among the cheapest solutions establishes minimality for these bounds. Keep the two commands above, set `--lead` and `--lag` to *d* and replace the explicit links with `--jump-mask 896 --jump-min "$((d+1))" --jump-max "$bound" --jump-width 64 --jump-limit 0`. Set `bound=8` or `bound=13` for the first or second case. Read the resulting `counts.jumps` or `counts.reward`.

| Ordinary distance *d* | 0 | 2 | 4 | 6 | 7 | 8 | 9 | 10 | 11 | 12 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Minimum moves beyond *d* for 61,572 at bound 8 | 22 | 12 | 7 | 5 | 2 | 0 | | | | |
| Minimum moves beyond *d* for 61,573 at bound 13 | 25 | 18 | 13 | 9 | 8 | 6 | 5 | 5 | 3 | 3 |

The 15 range-based trials reproduced the digests and search counts of explicit lists of all allowed links. All outputs of both sets of trials and the 12 subset trials passed the independent checker. The counts measure operation positions. A mobile sum with interchangeable operands may be assigned a different label while emitting the same arithmetic, so large jumps by themselves are a weak measure of program diversity.

### Selecting the links from the operation graph

The [position selector](src/parity/marginal/frontier/forks/compose/order/features.rs) can recover both gains without a manually supplied list of movements. The intervals, displacements and features are still informed by these historical examples. In the two commands above, replace `--links` and its list with `--jump-mask 12288 --jump-min 8 --jump-max 8 --jump-width 4 --jump-limit 0` for the first case, using 13 for both distances in the second. Each search adds just four legal positions. Both return the same winners as the explicit lists.

| Feature mask | Candidate operations | 61,573 start | 61,574 start |
| ---: | --- | ---: | ---: |
| 4096 | Two successive adds with a later product of the same output | **61,572** | 61,574 |
| 8192 | Boundary products and immediate adds where at least three outputs use the same pair of input labels | 61,573 | **61,573** |
| 12288 | Both features | **61,572** | **61,573** |
| 16384 | Copy with nearby first and last product users | 61,573 | 61,574 |
| 32768 | All products in the paired groups, with immediate adds | 61,573 | **61,573** |

At width two only the first start improves. Width eight gives the same scores as width four. All 30 cases passed independent verification.

## Additional storage

The mobile pool always includes tiers 1 and 2 except in `--kind order`, where both members are explicit.

| Solver | Scope |
| --- | --- |
| `--kind order3 --last 3` | All physical slots of one more tier, either 3 or 4 |
| `--kind slot-order --first 3 --last 4 --left-slot 0 --right-slot 0 --lanes 1` | Consecutive physical addresses of the first exterior tier and one address of the second, indexed from zero |
| `--kind loan-order --first 3 --last 0 --lanes 1` | Up to five vacancies at the first exterior tier. With a nonzero last tier, up to three at the first and one at the last |
| `--kind shared-order --tiers 3,4 --first 0` | One carrier can use any listed tier. A nonzero first tier supplies a separate cheaper slot |

The [loan solver](src/parity/marginal/frontier/forks/triple/loans.rs) can expose old intervals as mobile values. For each slot, it chooses a maximum-weight nonoverlapping set from those allowed by `--mask` and `--age`. This preserves feasibility of the old order. The interval weight is one by default. Mask bits 1, 2 and 4 admit products, other arithmetic and raw inputs. Bit 8 weights by read count and bit 16 also multiplies by a seeded positive integer. Age is the maximum old lifetime, with zero allowing any lifetime. For instance, the shortest of 235 tier-3 raw lifetimes on `7347543d` spans 127 instructions. The default age of four excludes all of them.

The [shared solver](src/parity/marginal/frontier/forks/triple/shared.rs) chooses one such set across the union of its eligible tiers. It can borrow a vacancy even when another tier was used for the last value. The physical tier is recorded while occupied. Moving a live value requires a paid transfer. At a cut where a vacancy disappears, a redundant raw copy can be dropped, and any paid migration of a sole carrier must already have happened.

These commands start from the bundled seed and vary which old values are eligible.

```bash
for m in 0 1 4 7
do
  for tiers in 3 4 3,4
  do
    "$r" --parent seed --kind shared-order --terms --first 0 --tiers "$tiers" \
      --age 4 --mask "$m" --lead 4 --lag 4 --ties
  done
  "$r" --parent seed --kind shared-order --terms --first 3 --tiers 4 \
    --age 4 --mask "$m" --lead 4 --lag 4 --ties
done
```

| Mask | Tier 3 | Tier 4 | One slot on 3 or 4 | Separate slots on 3 and 4 |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 61,997 | 61,998 | 61,996 | 61,996 |
| 1 | 61,995 | 61,998 | 61,994 | 61,994 |
| 4 | 61,997 | 61,998 | 61,996 | 61,996 |
| 7 | 61,995 | 61,998 | **61,991** | **61,991** |

At mask 7, one flexible slot took 0.48 seconds and two separate slots took 1.68 seconds. Both yielded `22a4e7876367664f`. At mask 0 both use only preexisting vacancies. These timings describe individual runs.

The two historical examples also work with the same storage options. Take the feature-selected versions above, replacing the loan options with `--kind shared-order --tiers 3,4 --first 0 --age 4 --mask 7`. The winners are `2b4c2e2b4ccdd1f0` and `cb653b30abe3174d`. The first requires tier 3 among the two choices, the second requires tier 4. All 24 single- and multiple-tier variants and the 16 seed controls passed independent verification.

For the last two solvers, `--sites 3 --width 31 --pad 1 --limit 4` chooses up to four disjoint bands. Site bits select raw pivots (1), short products near long products of the same column (2), old transfer roots (4), vacancies (8), any product (16), delayed sums (32), paired product groups (64), shared aliases (128) and products that could share a tier-3 or tier-4 input (256 or 512). Repeat with another seed to choose different bands. The solver optimizes all selected bands together.

### Flexible exterior assignments

An [exterior switch](src/parity/marginal/frontier/forks/compose/order/exterior.rs) chooses a new tier when a value is produced. It remains there until its actual last read, even when reordering changes this time. The order state stores every active switch by value and tier. The solver checks capacity before writing. It bills the new tier at all reads including final output collection.

For example, `--exterior 5,6 --exterior-width 2 --exterior-mask 68` from the nine-interval example selects additions (4) whose producers lie in the active bands (64). The width limits simultaneous changes to between one and four. The exterior pair must be outside the mobile pool. Additional bits allow raw copies (1), products (2), arithmetic copies (8), intervening tiers (256) and terminal outputs (512). Bit 1024 restricts the choices to outputs. To restrict eligibility, use only raw groups (16), instructions with sparse placements on either end of the lifetime (32), or users in an active band (128). `--exterior-sample N` retains approximately one in N eligible producers.

## Changing the consumers

Arithmetic and input changes can be combined with order and placement. These options use the collapsed clock.

* `--term-swaps 12`, `--raw-swaps 12` and `--handoff-gap 12` permit an arithmetic operand exchange, an equivalent raw input exchange or transfer of a read across retirement of a raw alias. At most one exchange can be open at a time. `--alias-reads` additionally permits a raw input substitution when both copies still have later uses.
* `--group-gap 8` groups nearby additions of one output. Each may consume available exterior inputs of its group and interchangeable mobile terms. A bit per exterior input records whether its actual consumption differs from the original schedule on that same set of executed operations. The two displacements plus twice the gap must sum to at most 63. For longer ranges and sparse placements use `--sum-min 1 --sum-gap 64 --sum-size 2 --sum-width 2` instead. This selects fixed-size groups, assigns bits over the full range of their legal positions and allows up to two overlapping ranges in this example. In both cases `--group-limit` bounds the number of differing consumption bits, with zero unlimited.
* `--bridges` introduces a paid mobile copy for a sequence of exterior reads. The exterior source can retire immediately or survive and supply later reads. `--bypass` can postpone an old copy past some users or omit it entirely. `--share-gap` lets two aliases diverge from their original live sets for a bounded time. `--pivot-gap` retargets a load to products of matching outputs. `--redirect-gap` allows other nearby product groups, optionally changing their size with `--redirect-size`.
* `--hold-gap 12 --max-tier 5` promotes short arithmetic lifetimes into the mobile pool or places them on an exterior tier through tier 5. `--raw-hold-gap` extends this to raw aliases. `--fold-reloads` merges downstream mobile copies too.

For example, append these switches to the seed comparison at displacement four, tiers 1 and 2, seed zero and `--terms`.

| Further switches | Score | Child SHA-256 prefix |
| --- | ---: | --- |
| None | 61,999 | `a47abeab8e7a1b29` |
| `--bridges` | 61,996 | `f6117d3a40c32c56` |
| `--bridges --bypass` | 61,995 | `4cc7e781a999e8b7` |
| `--hold-gap 12 --max-tier 5` | 61,997 | `55610fd2a2231d94` |
| `--term-swaps 12 --raw-swaps 12 --alias-reads` | 61,999 | `95a0dbca64cd9625` |
| All switches in this table | **61,989** | `bcc2b9c99a13a6d4` |

### Letting groups of raw reads share copies

The [grouped raw search](src/parity/marginal/frontier/forks/compose/order/cover.rs) chooses groups of products and possible suppliers, then solves their read assignments jointly. Each product can use any compatible live supplier, even before its old copy has run. The state records the difference between the current set of live suppliers and the set implied by the original read assignments. Other obligations keep a supplier alive. A group can also use a temporary mobile copy paid for at a product. When both operands introduce a new copy the solver tries both orders.

Use this on a separate step from the other raw operators. The gap bounds the radius for grouping. Width limits overlapping groups to at most eight with temporary copies or sixteen without. Their selection is heuristic. The dynamic program searches the permitted choices in the selected groups.

```bash
for m in 7 31 95 207 223
do
  "$r" --parent seed --kind order --first 1 --last 2 --lead 4 --lag 4 \
    --terms --group-gap 8 --seed 1750991 --cover-gap 24 --cover-mask "$m" \
    --cover-width 2 --tie-mask 16384 --ties
done
```

| Mask | Options | Score | Child SHA-256 prefix |
| ---: | --- | ---: | --- |
| 7 | Omit old loads (1), include sibling copies (2) and groups without extra direct users (4) | 61,998 | `dc5d74bfe0cf981c` |
| 31 | Also retarget to another exterior supplier with matched (8) or unmatched (16) outputs | 61,998 | `ce673c6d83d3a428` |
| 95 | Mask 31 and temporary copies (64) | 61,997 | `b14b90e54bd3002d` |
| 207 | Mask 7, matched outputs, temporary copies and direct product groups (128) | 61,996 | `b6061e2114f8f97f` |
| 223 | Also allow unmatched outputs | **61,995** | `5f1914415a3c4508` |

Bits 4096 and 8192 let two groups share a product and introduce two temporary copies at it. The counters `cover_both` and `cover_double` count products with both supplier choices changed and both copies introduced respectively. A virtual supplier can replace an old copy at the same price and position. The counters describe chosen actions and may overstate the actual difference between emitted programs.

In the 61,573 recovery with four feature-selected positions, replace `--pivot-gap 16` by `--cover-gap 16 --cover-width 1 --cover-mask 8`. The gain and digest `61374b9409b458e9` are unchanged. Mask 7 fails for widths 1, 2 and 4. All 30 mask and width controls passed independent verification.

## Secondary objectives

`--tie-mask` adds [secondary rewards](src/parity/marginal/frontier/forks/compose/order/rank.rs) for selected actions. The solver sends separate cohorts of equal reward through the carrier transitions. Each carrier state keeps the lowest price first, then the best reward. Combining bits adds their rewards. Bit 256 reverses the sign to minimize the selected sum.

| Bits | Counted actions |
| --- | --- |
| 1, 2 | Instructions displaced, total absolute displacement |
| 4, 8, 16, 32, 64, 128 | Exchanges, group changes, bridges, bypasses, lifetime moves, alternative arithmetic picks |
| 512, 1024, 2048, 4096 | Use of any sparse position, or one for a copy, product or addition |
| 8192, 16384 | Shared raw reads, changed grouped raw actions |
| 32768, 65536, 131072, 262144 | Temporary copies introduced, old loads retargeted, omitted loads, exterior switches |
| 524288, 1048576 | Products changing both raw suppliers, products with two new temporary copies |

`--order-slack D` retains [nondominated price and reward pairs](src/parity/marginal/frontier/forks/compose/order/detour.rs) within D points of the minimum for each exact state. This is safe because two paths to the same state have identical possible continuations. The JSON `counts.tradeoffs` reports the final frontier within D of `counts.minimum`. The chosen solution maximizes signed reward in that range and breaks ties by lower price. A higher-cost solution can be written locally for study. Increasing the parent's bill never qualifies as an improvement.

```bash
for p in seed 7347543d 8e166bf0 c10b8388
do
  "$r" --parent "$p" --kind order --first 1 --last 2 --terms \
    --lead 4 --lag 4 --seed 1750991 --cover-gap 36 --cover-width 2 \
    --cover-mask 3392 --tie-mask 32768 --order-slack 2 --jump-mask 393216 \
    --jump-width 3 --jump-pad 1 --jump-limit 0 --jump-min 5 --jump-max 36 --ties
done
```

Here the [sparse positions](src/parity/marginal/frontier/forks/compose/order/meeting.rs) try to bring together products reading the same tier-3 or tier-4 input. Direct users can open temporary copies. On the seed the price and maximum copy counts are (61,999, 54), (62,000, 55) and (62,001, 56). On `7347543d` they are (61,572, 4), (61,573, 5) and (61,574, 6). The two compact variants start with 12 copies in this count at 61,572. All four series gained exactly one opening per extra point through slack four. All 20 outputs passed independent verification.

These are constrained optima for the generated groups and allowed order changes. They do not prove a global lower bound. On a strict budget, a width of four per direction, one pair of tiers and a small set of extra choices is a useful first test. Reachable states can grow quickly with simultaneous changes.


## Composing orders and repairs

The [order-chain driver](src/bin/order-chain.rs) alternates order solves and zero-price tier changes. Each round draws its own parameters from the seed and round number. `--detail` records the actual displacements and tier pairs. `--drop I` skips the order solve at round I and `--drop-flow I` skips its tier search. `--save DIR` writes intermediate IR files. `--check` independently checks each endpoint. The help text lists the mask bits for choosing operator families. These chains are heuristic searches, even when each individual order solve is exact.

Here is a matched control with the separate 61,660 parent `ee0fead721389541`. Mask 131105 uses interchangeable terms, a raw assignment pass and varying exterior tier pairs. Each solve chooses transfer neighborhoods and their ancestors. For a small trial change `--repeat 56` to `--repeat 1`.

```bash
common=(--parent ee0fead7 --seed 1953007 --repeat 56 --stride 7 \
  --steps 12 --width 5 --flow 8 --mask 131105 --pre-flow 7 \
  --copy-radius 9 --copy-trail 8 --copy-sites 1 --targets 6 \
  --exterior 5,6 --exterior-mask 71 --exterior-width 2 --tie-mask 262145 \
  --cover-gap 24 --cover-mask 12511 --cover-width 2 --check)
probe=(--follow 48 --follow-phase 3 --follow-mask 31 --follow-width 9 --follow-beam 196)
"$bin/order-chain" "${common[@]}"
"$bin/order-chain" "${common[@]}" "${probe[@]}"
"$bin/order-chain" "${common[@]}" "${probe[@]}" --carry 32
"$bin/order-chain" "${common[@]}" --follow 32 --follow-phase 1 --follow-mask 31 \
  --follow-width 6 --follow-beam 166 --follow-bases 31 --carry 32
```

[Follow-up selection](src/bin/order-chain/follow.rs) compares mathematical product identities before a round with their new positions, prices and neighboring vacancies. Mask 31 combines rising attributable cost (1), different source or destination tiers (2), a newly free slot (4), a change in which tiers filled or emptied since the previous product (8) and displacement (16). Bit 32 assigns a uniform baseline and bit 64 randomizes among eligible windows. Phase 1 checks after the order solve, phase 2 after the tier search, and phase 3 both. By default a successful probe must be strict. `--carry N` permits up to N disjoint neutral repairs per ordinary probe batch. With `--follow-bases`, a nonzero carry enables a tied [joint storage solution](FRONTIER.md) over the sampled windows.

| Follow-up | Probes | Endpoints differing from the first arm | Best bill |
| --- | ---: | ---: | ---: |
| Disabled | 0 | 0 / 56 | 61,660 |
| Strict | 61,140 | 0 / 56 | 61,660 |
| Disjoint neutral repairs allowed | 64,457 | 56 / 56 | 61,660 |
| Joint storage, ties allowed | 21,311 | 56 / 56 | 61,660 |

The first arm displaced 46,939 operations and changed 8,991 exterior assignments over 672 solves. These counts sum decisions along the trajectories. They include changes subsequently reversed. Every endpoint in all four arms passed the independent checker.

To test a one-point detour, use `--order-slack 1 --paid-round 1 --paid-mask 32768 --paid-interval 4`. This changes the tie objective on rounds 1, 5, 9 and so on only while the bill equals its initial value. If a strict improvement is available the driver reruns that solve at zero slack to retain the gain. `--settle-through 8` additionally tries every pair through tier eight while above the start. Only strict improvements are submitted by `order-chain --submit`.
