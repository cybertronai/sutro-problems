# Partial sums and repeated schedules

The Rust `--sparse` worker repairs selected reductions across fixed instructions.
On the 61,606 ancestor it recovers **61,604** by moving five products. On
the later 61,596 parent, it reproduced both timing changes suggested by
fractional solutions of the team's LP. Neither lowered the verified integer cost.
A separate six-parent survey found the same equal-cost partial transfer
through the 61,594 schedule.
All product ranks and matrix coordinates below are zero-based. The rank of
an addition is the number of earlier multiplications.

## Replay

Run from `matmul/compounding16/templates`.

```sh
cargo build --release --locked --offline
cargo test --release --locked --offline
B=target/release/sutro-templates
"$B" --sparse-replay quick
"$B" --sparse-replay clocks
"$B" --sparse-replay packet
"$B" --sparse-replay all
```

The 192 cases cover twelve suites. The quick suite only needs the bundled 62,036 seed. Other suites use the shared
archive by default. To run independently of the search archive, add
`--sparse-reference DIRECTORY` with these four fixed input programs, and set
`SUTRO16_WORK` to an empty directory. Replay derives the intermediate for the
two-change case itself. It never submits. All search and replay loops use Rust.
The shared archive invokes the official and independent Python checkers.

| File | SHA-256 |
| --- | --- |
| `61606.ir` | `1b7f595a54904d5964c252c987ebd0793f73f58144bb01d0c977d589fb74ab3b` |
| `61601.ir` | `57f02c9cc8d0d0b7dce09664d297b030829706bf25ddca689e5e18a2027f80e1` |
| `61597.ir` | `7ab9b5271689d1ad1e59a7ebc625de682f20640339856ab22871bb75b948d904` |
| `61596.ir` | `43cb9b9be154e3430bea1998f37ab1b78fb9ce295231f5d8e5896da56fa41882` |

`src/sparse/replay.rs` reconstructs each command. Every row of
`sparse.jsonl` contains [suite, case, seed, parent cost, cost, SHA-256,
queries, accepted, eligible follow-ups, proof digest, matched plan digest].
The proof digest covers counters, edits and official receipts. Matched
controls also check every requested start, width, seed and pressure.
`--replay all` remains the original 235-case study. The combined count is 427.

## Gap timing and partial copies

```sh
"$B" --sparse --parent 1b7f595a --region 1367,1376,215,231 --beam 64 --tries 1 --check
"$B" --sparse --parent 43cb9b9b --region 66,74,70,71 --detach 2 \
  --sum-copies 1 --exact-copies --beam 115 --tries 1 --extra 0 --check
```

A region specifies [first product, exclusive end) followed by output indices
`16 * row + column`. The first command rebuilds C[13,7] and C[14,7] around
13 fixed instructions, reaching `6219e9da5d58ffef` in 51 expanded states.
Using only C[14,7] over [1368,1376) moves two products around 20 fixed
instructions for 61,605 in four states. This stages A[14,0] in tier 1 for
two reads. Adding C[13,7] recovers a point otherwise lost on the first term.
The `timing` controls `--lock-gaps` and `--static-raw` both lose the savings.
The beam never truncated these two winning runs.

The second command gives another 61,596 schedule, `25baa0ac2b`. It removes
a two-use A[4,0] copy from tier 4 to tier 2. C[4,6] temporarily occupies tier 2
and moves to tier 4 after the second use. A pattern from another two-index
panel also led to this exchange on 61,597. The `stages` suite reproduces
`5b5515c821` both with and without donor weighting. The local timing and
alias choices suffice once the site is known.

## Two unusual reductions on 61,596

A tier-4 input serving two reads directly costs eight. Copying it to tier 2
and reading the alias twice also costs eight. The distinction is when each
tier is occupied. Among the 34 raw tier 4 to 2 copies with exactly two
multiplication consumers, 17 distinct sums in tier 4 combine two products
immediately after the later product. Each sum uses at least one of those
aliases. The two operands cost three reads in two sums, four in thirteen
and five in just the following two.

| Rank | Output | Alias | Product tiers | Candidate gap, owner |
| ---: | --- | --- | --- | --- |
| 69 | C[4,6] | A[4,0] | 1, 4 | 153, 150 |
| 877 | C[9,7] | A[9,10] | 2, 3 | 2199, 2201 |

These are exactly the two fractional sites identified by the joint LP.
The rule was chosen after seeing those sites. The `clocks` suite checks the
counts and reproduces all three new integer schedules below. The base case
is `43cb9b9be154e343` at 61,596. These witnesses give upper bounds.

| Change | Score | SHA-256 prefix |
| --- | ---: | --- |
| Move the pair at 877 one instruction earlier | 61,596 | `f5bbadb35212f98a` |
| Move the pair at 69 two instructions later | 61,598 | `a11f04c68947390d` |
| Apply both | 61,598 | `ccb8f0fb89f86ca4` |

```sh
"$B" --sparse --parent 43cb9b9b --kind balance --radius 0 --active 4 --detach 2 \
  --tries 1 --sum-copies 1 --beam 115 --extra 0 --include-center --check
"$B" --sparse --parent 43cb9b9b --region 875,877,151 --carry-cut '[2199,2201]' \
  --beam 115 --tries 1 --extra 0 --static-raw --check --out target/late.ir
"$B" --sparse --file target/late.ir --region 67,70,70 --carry-cut '[153,150]' \
  --beam 1150 --tries 1 --static-raw --aliases 50 --alias-pairs --extra 2 --borrow 2 --check
```

`--carry-cut [gap,owner]` pins a product and the closing addition of a two-term
reduction to a gap in the fixed instructions. Owner is the one-based original
multiplication index. Gap counts original instructions preceding the new
location. Other selected operations can share a gap. In the exact 69 witness,
the moved product reads B[1,6] from tier 1, saving one. Its sibling moves
from tier 1 to tier 4, costing three. The 877 witness keeps every tier.

On the easier 62,036 seed, `--kind balance --count 2 --tries 1 --beam 115
--seed 287 --radius 6 --active 7 --span 4` reaches 62,035 at rank 3,372.
The three controls in `extended` freeze product timing, freeze raw aliases,
or remove neighboring products. Each stays at 62,036.

## Other search families

* The `structure` and `extended` suites include a full eight-use A[4,12]
  rewrite. `--wide` merges adjacent gaps away from active operations, using
  the minimum free capacity in each tier over the entire interval.
  At [3540,3614) there are 152 fixed instructions and 120 writable gaps.
  Without compression that instance exceeds the 128-position calendar.
* `--kind slab` matches two-index panels by strip height, row or column,
  stage, run length and ordinal position. `--kind arch` follows a complete
  input burst. `--kind spill` follows a short-lived alias and its reductions.
  `--kind switch` permutes future products after compatible row or column
  cuts. A fixed cut on 61,601 exchanges 224 products at equal cost.
* `--kind gate` looks for compensating tier changes that would save reads
  if one tier briefly had space. It then replans around that shortage.
  `--kind chain` accepts several disjoint shortages in one residual cycle
  and checks the final bill after repairing each window.
* A walk can combine moves with `--mix balance@8,gate@64,spill@80 --burst 2
  --mix-random --mix-focus`. Each number after `@` limits the candidates
  per sweep. `--follow` chooses how many contiguous repairs to request after
  the batch. `--full 4` first searches for improving tier exchanges up to
  four tiers apart. Only the last transform in a batch can borrow cost.
* `--details PLAN.json --trace` records selected regions and exact requests.
  Reuse `--scan PLAN.json` in a control arm. Eligibility can still change
  when a different schedule occupies the same product range.

## Matched trials

The `matched` suite uses eight new seeds per family, four steps per run
and 110 requested repairs per step. For each seed the three controls use
the same repair list as the main run. All 64 official scores were 61,596
after 27,378 eligible follow-ups. No advantage was measured in this sample.

| Family and seeds | Main moves | Main follow-ups | Fixed-choice control | Tier exchanges only | Base only |
| --- | ---: | ---: | ---: | ---: | ---: |
| Paired k, 49001–49008 | 32 | 3,465 | 3,464 | 3,443 | 3,443 |
| Gate, 49101–49108 | 1,409 | 3,391 | 3,394 | 3,389 | 3,389 |

The fixed-choice control holds the k labels in place for the first family.
For the second it keeps the same target windows but omits the exterior tier
changes. Values in the last three columns count eligible follow-ups.

## Bounds on permuting contracted indices

The `bound` suite checks every group of two, three or four contracted indices
on the 61,596 parent. Product times and reduction instructions stay fixed.
Within each output, terms using the selected indices may be permuted. Every
input row and column has the original group's aggregate occupancy as an upper
bound in each tier at each step. An existing raw copy can be deleted,
reparented, or used by another input in the group. One optional new copy
into tiers 1 through 5 is allowed immediately before each line event.

The solver relaxes the requirement that the A row and B column agree on
which k goes at a product slot. Even with this extra freedom, the minimum
read cost equals the old cost on every line below. Consequently no consistent
permutation in this family saves a read. This also covers simultaneous
disjoint groups if each keeps its own occupancy budget. Other timing and
capacity changes remain open.

| Group size | Groups | Independent lines | Expanded states | Largest layer |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 120 | 3,840 | 311,078 | 470 |
| 3 | 560 | 17,920 | 13,531,449 | 18,132 |
| 4 | 1,820 | 58,240 | 338,733,592 | 3,717,932 |

Two wider relaxations also give zero savings. Pairs can claim all unused
space through tier 8 and insert two copies into any tier per event.
Triples can claim unused space through tier 5 and insert one copy into
tiers 1 through 5 per event. These checks cover one group at a time.

```sh
"$B" --sparse --parent 43cb9b9b --kind k-bound --k-width 4 --k-slots 1 \
  --details target/quartets.json --check
"$B" --sparse --parent 43cb9b9b --kind k-bound --k-width 2 --k-slots 2 \
  --k-spare 8 --k-cheap 31 --check
```

The `k-bound` solver visits complete rows and columns. `--k-set '[0,1,2,3]'`
isolates one group in the first command. A line records the outputs already
served by each k and the tiers still holding it. Permuting these records
together leaves future choices equivalent. When capacity shrinks, the solver
enumerates all necessary evictions. For pruning, it solves easier suffix
problems in which each input can claim the entire group budget independently.
`--k-prune 0` disables the suffix bounds. A line reaching the `--k-graph`
state limit reports a missing delta. Every complete result in the table has
zero limited lines. The `limited` control intentionally sets that limit to one.

The separate `--kind inner-pair` search requires matching row and column
assignments and emits physical schedules. Its independent pair graphs also
give zero savings across all 120 pairs on this parent. A selected change of
110 output cells in one adjacent pair retained the verified cost.

## Pooling four input trees

The `cell` suite removes the per-line occupancy split. For one output
C[i,j] and two contracted indices a and b, the inputs A[i,a], A[i,b],
B[a,j] and B[b,j] now share their four original storage profiles. The
solver may permute input tiers, replace or erase any of their old copies
and add copies immediately before their original events. The two products
can exchange k labels. All other products keep their k labels.

On 61,596 the full search covers 256 outputs times 120 pairs. The wider
runs allow two new copies into any tier per input event and use spare
capacity through tier 5. Neither the exchange nor the fixed-label control
saved reads. Each had 30,720 trials and zero state-limit exits.

| Mode | Expanded states | Largest layer |
| --- | ---: | ---: |
| Exchange, one cheap insertion, no spare slots | 3,567,602 | 10,694 |
| Exchange, two insertions, spare slots | 134,314,477 | 599,953 |
| Fixed labels, two insertions, spare slots | 284,903,816 | 604,022 |

Of 2,048 swaps between paired indices (0,1), (2,3) and so on, 600 could
retain the cost with a single optional insertion into tiers 1 through 5
and no spare slots. The selected `8a7d5ac820` swaps (10,11) at C[12,2].
It removes one copy at the cost of one additional multiplication read.

The 62,036 control reaches 62,034 at C[9,1] with labels (14,15) fixed.
Two inputs, B[15,1] and A[9,14], each save a read by branching through
tier 1 first. The cell solver returns `549bd1051c`. Reversing the pair,
disabling extra copy slots, or limiting spare seats to tiers 1 through 3
each loses the gain. The same two points survive in the two-product search
below even with both product times held fixed. This is evidence for copy
placement on the older seed.

```sh
"$B" --sparse --parent 43cb9b9b --kind k-cell --k-pairs 3 --count 30720 \
  --k-slots 2 --k-cheap 31 --k-spare 5 --k-graph 1950000 --include-center --check
"$B" --sparse --file ../seeds/best_62036.ir --kind k-cell --cell 145 \
  --k-set '[14,15]' --k-fixed --k-slots 1 --k-spare 4 --k-graph 1500000 --check
```

## Retiming two products and their sum

The `packet` suite lets two direct product siblings and their addition
run in gaps around their old positions. The four input trees are rebuilt
over the entire program. During the local window, a state also records
the tiers of live products or their sum. An optional copy can return the
sum to the old outgoing tier before the end of the window. An independent
suffix calculation for each input prices its remaining fixed reads and
one movable read. Each layer keeps the cheapest path to a given state.
The `limited` counter reports runs that stopped at the per-layer state limit.

On 61,596, the first scan exposed all 975 direct reductions with at most
80 original instructions from the earlier product to the sum. It used
ten extra gaps on either side, one optional input copy per event and spare
slots through tier 4. A second scan considered 982 combinations with a
neighboring input transfer. Each reduction contributes up to two transfer
candidates, preferring cost-neutral two-use aliases. A transfer wholly inside
the window with at most three reads can also change tier or be eliminated.
Neither scan saved reads. Both finished without reaching the state limit.

| Choice at C[4,6] | Product gaps | Product tiers | Sum gap | Score | SHA-256 prefix |
| --- | --- | --- | ---: | ---: | --- |
| Free or pinned to gap 152 | 147, 152 | 2, 2 | 152 | 61,596 | `0c5cd47d28` |
| Pinned to gap 153 | 147, 153 | 2, 4 | 153 | 61,598 | `c20c007823` |
| Gap 153 with the neighboring copy movable | 147, 153 | 2, 2 | 153 | 61,596 | `0c5cd47d28` |

All three witnesses stage the sum in tier 2 and copy it to tier 4 at
gap 161. The A[1,1] input copy at operation 152 occupies a tier-2 slot.
Moving it to gap 153, after the addition, restores the exact program from
the gap-152 run. This last case changes the clock's fixed reference and
is outside the earlier two-pin comparison.

```sh
"$B" --sparse --parent 43cb9b9b --kind k-packet --cell 70 --k-set '[0,1]' \
  --k-window 12 --sum-copies 1 --exact-copies --extra 0 --k-slots 1 \
  --k-spare 4 --k-graph 250000 --carry-cut '[153,150]' --k-peer 153 --check
```

`--k-peer` is the one-based original copy index. The adjacent transfer
can move before or after the products in its chosen gap. The `linked`
suite tests eight fresh seeds (50,201 through 50,208) and the same
four-step, 110-request design as `matched`. The main, fixed product
timing and direct-sum arms each made 32 moves and completed 3,418 eligible
follow-ups. The base-only control completed 3,414. All 32 programs scored
61,596. In each seed the main and direct-sum arms produced identical
programs. Freezing product timing changed seven of eight program hashes.
No advantage emerged in the 13,668 eligible follow-ups. The three matched
families together total 96 runs and 41,046 eligible follow-ups.

## Crossing output boundaries

The `cross` suite swaps two products from different outputs when both
consumers come later. The four input trees and all uses of their aliases
are rebuilt. When two products share an input, that input's paired k
neighbor supplies the fourth tree. Each original addition still receives
the intended term. With destination tiers attached to their products, only
the interval between the two product slots changes its storage demand.

The 61,596 scan found 2,818 eligible pairs up to 128 products apart.
Each input event could insert a copy into tiers 1 through 5, using spare
slots through tier 2. A total of 366 swaps preserved the cost, including
`d75a2daf3a` at ranks 3,150 and 3,151. Holding the product order fixed
did not produce a saving either. A second mode tested 18,218 choices of
changed product tiers within one level of their old tiers through tier 6.
Most were impossible as soon as the new reservations were accounted for. The
remaining choices yielded no savings and no search hit the state limit.

```sh
"$B" --sparse --parent 43cb9b9b --kind k-cross --count 65536 --gap 128 \
  --include-center --k-slots 1 --k-spare 2 --k-graph 700000 --extra 0 --check
```

## Wider checks on 61,594

Four additional scans used `6397a401`, the 61,594 parent of the last
transfer in the survey below. No line in either relaxed bound had a
negative delta. Neither of the four-input searches found a saving.
All four scans completed without hitting the state limit. These runs
are separate from the frozen suites.

| Search | Trials | Expanded states | Largest layer |
| --- | ---: | ---: | ---: |
| Independent lines, pairs | 3,840 | 19,086,715 | 28,965 |
| Independent lines, triples | 17,920 | 90,441,129 | 162,272 |
| Four inputs, exchanged labels | 30,720 | 136,204,834 | 546,643 |
| Four inputs, fixed labels | 30,720 | 271,051,351 | 621,374 |

```sh
"$B" --sparse --parent 6397a401 --kind k-bound --k-width 2 --k-slots 2 \
  --k-spare 8 --k-cheap 31 --check
"$B" --sparse --parent 6397a401 --kind k-bound --k-width 3 --k-slots 1 \
  --k-spare 5 --k-cheap 5 --check
"$B" --sparse --parent 6397a401 --kind k-cell --k-pairs 3 --count 30720 \
  --k-slots 2 --k-cheap 31 --k-spare 5 --k-graph 1950000 --include-center --check
"$B" --sparse --parent 6397a401 --kind k-cell --k-pairs 3 --count 30720 \
  --k-slots 2 --k-cheap 31 --k-spare 5 --k-graph 1950000 --include-center --k-fixed --check
```

## One recurring partial transfer on six parents

The supplemental Rust survey requires exactly one new transfer of the
two-product sum. The cost cannot increase. It scans every direct sibling
pair whose earlier multiplication is at most 80 instructions before the
addition. The window extends 12 instructions either way, clipped at the
next consumer. Spare capacity through tier 4 and one optional input copy
per event are available. Existing partial-sum copies outside the chosen
reduction remain in place.

Only **C[4,6]** qualified on each parent. Both products and their sum
go to tier 2. A[4,0] stays in tier 4 for two reads. After the last of
those reads, the sum moves to tier 4. Every result ties its parent.

| Parent cost | Parent SHA-256 prefix | Reductions | Qualifying | New copy gap | Result SHA-256 prefix |
| ---: | --- | ---: | ---: | ---: | --- |
| 61,606 | `1b7f595a` | 994 | 1 | 161 | `daa35e35ce` |
| 61,601 | `57f02c9c` | 908 | 1 | 163 | `989568e8ec` |
| 61,597 | `7ab9b527` | 908 | 1 | 163 | `86cc2c8026` |
| 61,596 | `43cb9b9b` | 975 | 1 | 161 | `0c5cd47d28` |
| 61,595 | `c3ab28c0` | 1,017 | 1 | 165 | `341dd0fdc8` |
| 61,594 | `6397a401` | 1,053 | 1 | 166 | `8541e0b11a` |

The six scans visited 291,116,238 states across 5,855 reductions.
None hit the state limit. These parents share ancestry, so the counts
describe persistence in one family. They do not measure prevalence in
unrelated schedules. Each control below changes one choice at C[4,6]
and keeps the requirement of one additional transfer.

| Local control | Parents retaining an equal-cost transfer |
| --- | ---: |
| Keep the order of the k labels | 6 of 6 |
| Keep the four initial input tiers | 6 of 6 |
| Keep the old product and sum gaps | 6 of 6 |
| Disable extra input copy slots | 6 of 6 |
| Restrict spare capacity to tiers 1 through 3 | 0 of 6 |
| Shorten the gap extension from 12 to 6 | 0 of 6 |

On the 61,594 parent the slot released by deleting the A[4,0] alias
allows its first product to move from tier 4 to tier 2. Multiplication
reads increase by four while addition and copy reads each decrease by two.
The total stays at 61,594.

```sh
cargo build --release --locked --offline
cargo run --example relay_survey --release --locked --offline
```

This separate example verifies all six scans and 36 controls with the
official checker. The 42 rows of `relay.jsonl` store the cost, variant,
parent and result hashes, probe and completion counts, state count,
peak layer size and chosen events. With local inputs, append
`-- DIRECTORY` to the second command and set `SUTRO16_WORK` to an empty
directory. Supply the four files listed in the replay section plus
`61595.ir` and `61594.ir`, with the exact hashes in `relay.jsonl`.

All reported bounds and failures to improve refer only to their specified
families. The runs do not establish global optimality.
