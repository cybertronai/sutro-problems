# Packet migration with joint storage and instruction order

This Rust package looks for a legal schedule after an arithmetic or copy change. It uses a single HiGHS thread and the same archive and checker as the [packet worker](../README.md). All times in a probe count operations from **zero**, except `rank` and `sync` which identify multiplication numbers from **one**. A lower weighted-read score is better.

| What to inspect | Reproduction |
|---|---|
| The 61,565 repair and 2,495-copy ties | [Prefetch and disjoint schedules](PREFETCH.md) |
| The 61,572 schedule with 2,505 copies | [Two local deletions](#two-fewer-copies-at-61572) |
| Packet exchanges with k substitutions and dynamic arithmetic tiers | [Direct comparisons](#combining-line-choices-with-packet-order) and [boundary terms](#tier-choices-at-a-packet-boundary) |
| The 61,572 capture and 61,573 contracted exchange | [Capture order](#changing-the-order-of-input-captures) and [inner products](#contracted-exchange-with-copy-removal) |
| An outright 61,577 record on the 61,578 parent | [Packed walk and controls](#new-result-at-61577) |
| The 61,575 role swap with a new shared copy | [Two short commands](#adding-a-relay-across-a-role-boundary) |
| The 61,574 alias merger, including a fixed-tier comparison | [Step 14](#eliminating-a-local-raw-copy-tree) |
| The 61,574 program with 2,513 copies | [Compression passes](#rebuilding-an-unsplit-alias) |
| A second control where adaptive placement succeeds | [Adjacent columns](#sharing-a-raw-input-across-successive-columns) |

## Reproduce the results

Build from the repository root. The solver needs the archive, or a restored copy selected through `SUTRO16_WORK`. Four compressed fixtures contain the fixed-allocation price certificates for the parents used in these experiments and in [receipts.json](receipts.json). The executable checks the price-file hash, the parent digest and the dual objective before use. For other parents it reads `$SUTRO16_WORK/certs/<first 16 digest characters>.certificate.json` or the explicit file passed to `--prices`.

```sh
d=matmul/compounding16/migration/rent
cargo build --manifest-path "$d/Cargo.toml" --locked --release
cargo test --manifest-path "$d/Cargo.toml" --locked --release
u="$d/target/release/sutro-migration-rent"
"$u" --replay
```

Replay is read-only. Each saved case checks the full child digest, score and tier change count. Every integral program passes Rust dependency, symbolic and address checks, a round trip through emitted IR and the archive's official and independent checkers. Only `--submit` can add a result to the archive. It requires an improvement over the parent, unless `--keep` also permits new ties. Fractional and over-capacity relaxations never enter the archive.

## Arithmetic relay at C(11,6)

The `rust_relay_paths` search first found a four-point improvement on the 61,601 parent `57f02c9c`. With its relay site supplied, this solver independently reached the same score using 18 additional storage changes. Inserting the copy in isolation adds a read and costs 61,602. The baseline invocation below ends at 61,597 with digest `c09d09ee3c85ec9e` and archive proposal 164734.

```sh
"$u" --parent 57f02c9c --probe stage,3385,3387 --integer --detail
```

| Change to that invocation | Score | Tier changes after insertion |
|---|---:|---:|
| None | 61,597 | 18 |
| `--long 1200` | 61,597 | 18 |
| `--long 2600` | 61,602 | 0 |
| `--radius 4` | 61,602 | 0 |
| `--radius 7` | 61,597 | 18 |
| `--slack 1` | 61,602 | 0 |
| `--slack 2` | 61,597 | 18 |

These controls show why distant allocations matter in this particular search. Each setting changes the menu of allowed assignments. It does not establish a universal cutoff.

## Two carry movements on the 61,596 parent

The parent LP suggested moving the multiplication and addition at one-based operations 150–151 after original 153 and moving 2201–2202 after original 2199. The first movement concerns multiplication 69 and the second concerns multiplication 877. Fixing both orders reproduces 61,598. Moving the first pair one slot earlier recovers the 61,596 tie `8e93a0e55b9d2d1d`, archive proposal 173534.

```sh
"$u" --parent 43cb9b9b --probe seq,146,01256347,2197,01342567 \
  --probe seq,146,01253467,2197,01342567 --rebind --regroup --span 0 \
  --integer --nodes 50 --near --pad 20 --long 20000 --radius 3 --limit 4 --slack 5 --detail
```

The corrected placement reuses the tier-1 B(1,6) copy from original operation 152. The first C(4,6) product moves from tier 1 to 4, the next moves from tier 4 to 2, and the changed B read saves one, for a net cost change of zero. With original operation 153 first, the tier-2 A(1,1) copy blocks the second promotion. Fixing the raw read on the corrected order gives 61,597. A second tie `77d19290fde2d331` lets the integer solver reorder both windows concurrently. It uses one rebind and 22 tier changes.


## Search model

* Each optional storage change is one column. Differencing occupancy equations gives two endpoints per changed interval on each affected tier. `--long` admits remote long lifetimes. `--near` restricts the local menu to values with a boundary close to a window. The certificate prices order alternatives. `--radius`, `--limit`, `--slack` and `--outside` prune that menu.
* A `free,start,width` or `rank,product,width` window uses one bit per operation and cut to indicate completed instructions. Prefix cardinalities, monotonicity and predecessor constraints encode a permutation. `--span` bounds its displacement. `--ordered` also enables this model for an explicit mutation.
* `--paths` instead chooses a total order by forbidding directed triangles. It also disallows inversions of pairs originally farther apart than `--span`. Each tier reserves one slot per local path. The path count equals assigned values minus reuse links. A slot may be reused at the producer immediately after all reads or at the last reader itself. Once the order and tiers are integral, the reuse links are a bipartite matching and can be continuous. `sync,width,rank,rank,...` shares storage decisions across up to eight disjoint windows.
* `--rebind` selects which live version of a raw input supplies each local read. The selected tier and the selected reader jointly determine the charge. `--regroup` permits any binary reduction of the leaves of a connected local addition tree while preserving its root. Both imply `--paths`. The `seq,start,permutation,...` probe applies an explicit permutation. Its digits are base-32 offsets in the original window. Use `--span 0` to hold that order fixed.
* `stage,i,cut` adds a copy after operation `i` and before `cut`, redirecting later references. `drop,i` removes a copy. `jump,i,width,gap` moves a product and up to three consecutive dependent additions beside a peer that shares a raw input, choosing a live alias at the destination if possible. `swap,i,width,j` exchanges equal-width packets. A jump or exchange allows independent reordering of the two ends of the move while intermediate operations retain their relative order.
* `--screen` relaxes the exterior capacity constraints using their dual prices. The reported `reduced` change includes those exterior charges and excludes tie breaking. `predicted` is the weighted cost of a possibly infeasible assignment. `overloads` reports omitted capacity failures. A score appears only when a full legal program has been verified.

## Coverage on the plateau

These are restricted searches, each requiring an improvement of at least one read. No arm in this table improved on 61,596. The counts cover models solved as infeasible under their listed restrictions, including six retries at higher node limits.

| Search | 43cb9b9b | 252f1c23 |
|---|---:|---:|
| Single copy deletion | 2,598 | 2,489 |
| One delayed arithmetic relay per eligible producer | 4,172 | 4,253 |
| Twelve operations near every fourth product | 1,024 | 1,024 |
| Move a product with dependent additions | 2,568 | 2,467 |
| Move one product alone | 3,828 | 3,843 |
| Balanced packet exchanges | 1,313 | 1,261 |

The following commands reconstruct the search settings on `43cb9b9b`. The near-window menu keeps at most four alternatives per value, a tier radius of three outside the window, and a 20-operation exterior margin. The copy-deletion run on `252f1c23` used `--margin 5`, and the product sweep on that parent started at rank 3. Other exploratory runs that hit their solve limits remain inconclusive.

```sh
set -- --parent 43cb9b9b --rebind --regroup --integer --near \
  --pad 20 --long 20000 --radius 3 --limit 4 --slack 5 --gain 1
"$u" "$@" --span 4 --nodes 950 --drops --margin 4
"$u" "$@" --span 4 --nodes 50 --stages 7500 --delay 4 --margin 3
awk 'BEGIN { for (i=1; i<=4096; i+=4) print "rank," i ",12" }' > ranks.txt
"$u" "$@" --span 4 --nodes 950 --batch ranks.txt
set -- "$@" --span 3 --nodes 45 --margin 2 --reach 180
"$u" "$@" --jumps 5000 --minimum 12 --jump-kind 2
"$u" "$@" --jumps 5000 --minimum 12 --jump-kind 1
"$u" "$@" --jumps 7500 --minimum 7 --exchange --per-site 3
```

## Neutral walks and later repair

Each `--walk` step solves a local order and storage problem. A hard constraint prevents a score increase. `--tie` gives a small charge per changed edge and tier, with one tenth of that charge per inverted pair. `--pressure` uses the parent's dual prices to prefer a release of occupied capacity outside the chosen interval. A positive `released` value measures that local change in old dual charges. The table sums these changes over the accepted moves. It can count the same slot multiple times and does not measure a guaranteed score improvement.

| Parent and sampling | Pressure | Seeds | Accepted moves | Changed graphs | Released | Improved endpoints |
|---|---:|---:|---:|---:|---:|---:|
| `43cb9b9b`, 25 sites | 0.35 | 36 | 1,293 | 1,136 | 90 | 0 |
| Same seeds and sites | 0 | 36 | 1,293 | 1,140 | 58 | 0 |
| `252f1c23`, uniform | 0.35 | 30 | 1,075 | 1,035 | 17 | 0 |
| Same seeds and sites | 0 | 30 | 1,075 | 1,035 | 17 | 0 |

All 132 endpoints remained at 61,596 after a flow pass between each pair of tiers at distance at most six. For 14 fresh seeds on each parent a second trial used 42 steps, pressure 0.5 and `--after 2`. This asks for a one-point improvement first by expanding the storage menu globally, then by staging the top-ranked arithmetic copy with another restricted menu. All 56 requests were infeasible with those menus. The model's dual prices remain tied to the original graph and no longer certify an optimum after a walk.

```sh
sites=1191,1806,2711,3891,1395,3577,1091,877,69,1363,3548,431,296,2194,3237,261,380,381,1071,521,4037,3957,3797,980,3877
set -- --width 8 --rebind --regroup --span 4 --nodes 55 --near \
  --pad 10 --long 20000 --radius 3 --limit 4 --slack 5 --tie -0.0001 --flow 6
for x in 0.35 0
do
  "$u" "$@" --parent 43cb9b9b --walk 36 --rounds 36 --pressure "$x" --seed 6700129 --sites "$sites"
  "$u" "$@" --parent 252f1c23 --walk 36 --rounds 30 --pressure "$x" --seed 7710247
done
for sha in 43cb9b9b 252f1c23
do
  "$u" "$@" --parent "$sha" --walk 42 --rounds 14 --pressure 0.5 --seed 8711277 --sites "$sites" --after 2
done
```

Walk seeds advance by 23 between rounds. The HiGHS seed stays at the first seed, so use `--seed ROUND_SEED --solver-seed FIRST_SEED --rounds 1` for an individual trial. `--submit --keep` captures the solved proposal before any postprocessing, then captures any subsequent improvement linked to that proposal.

## Changing the graph across windows

`revive,src,dst,i,j` moves the raw reads of value `src` in operations `i` through `j` to an alias `dst` whose old last use precedes `i`. A value is either a raw input numbered 0–511 or the output of operation `v-512`. The two endpoints and an earlier retirement of the displaced source can be repaired simultaneously. The following search tried 5,416 candidates on `43cb9b9b` and 5,054 on `252f1c23`. All were infeasible for a strict gain under those restrictions.

```sh
"$u" --parent 43cb9b9b --revives 8000 --minimum 4 --reach 260 --per-site 2 \
  --margin 2 --rebind --regroup --span 3 --integer --nodes 50 --near \
  --pad 20 --long 20000 --radius 3 --limit 4 --slack 5 --gain 1
```

The following extensions permit a larger set of assignments.

* `--elastic R` allows reads from aliases retired up to R cuts before the window. Each possible raw source chooses its tier and last-use region jointly. Its final use must follow all compulsory reads outside the windows. The chosen last-use region must contain a selected read. With integral tiers and reader assignments exactly one last-use region is possible. Its interval occupies capacity across the exterior cuts and participates in the path covers at both endpoints. `--reward` favors changes to the last-use region.
* `--prune` permits disabling a raw copy when every user has another supplier. `--offer I,J` inserts an optional copy of each listed raw input read in a window. `--extra N` offers up to N additional copies per region, prioritizing the total cost of existing reads above tier one. A disabled copy has no input charge or occupied slot. The decoder removes it and renumbers the remaining operations. Positive `--trim` favors disabling more copies.
* `--rotate` pools multiplications from the same output across all selected windows. A permutation assigns each selected contraction index exactly once. Two conditional raw demands for that index determine the actual products. `--rotate-credit` favors another index in a slot. The alias, order, reduction and storage choices are solved together. `--gain 0` keeps each resulting schedule at or below the parent score even with secondary incentives.

The two prune examples below each remove one copy at 61,596. The second command reassigns the k indices of four products near rank 867, again at 61,596. Together with the other replayed cases these illustrate movements on the plateau. They do not prove that the whole problem is optimal.

```sh
set -- --parent 43cb9b9b --elastic 96 --regroup --span 4 --integer --nodes 50 \
  --near --pad 20 --long 20000 --radius 3 --limit 4 --slack 5 --gain 0 --tie 0.0001
"$u" "$@" --probe rank,381,12 --probe rank,1091,11 --reward 0.01 --trim 0.02 --extra 1
"$u" "$@" --probe rank,867,12 --rotate-credit 0.03 --reward 0.01
```

## Optional partial transfers and paired windows

`--transfers` lets the integer model delete a staged partial by extending the source to the future consumer. `--carriers N` offers up to N extra transfers per window. Eligible sources are products, partials and final results with one future consumer outside all windows. The old dual ranks the best split of each lifetime. A binary switch selects one uninterrupted interval or two adjacent intervals. Only a selected transfer pays the extra read. `--carrier-credit` changes the secondary objective.

```sh
set -- --parent 57f02c9c --probe free,3385,2 --carriers 1 --integer --nodes 50 --span 0 --gain 0
"$u" "$@"
"$u" "$@" --long 2600
"$u" --parent 57f02c9c --probe free,3382,9 --carriers 3 --integer --nodes 50 --span 1 --gain 0
```

The two-operation trial chooses one transfer at 61,597 (`0e27ced79a758f7e`). With `--long 2600` it leaves the parent unchanged at 61,601. The nine-operation trial offers two possible transfers, keeps one and reaches 61,597 (`6b71b631f8acd248`).

In a walk, `--follow P` gives a P percent chance of selecting the next rank within 11 products of the most recent successful rank. `--tandem P` gives a P percent chance of requesting a second disjoint window related through an input or output. The timestamp guide splits or merges its rows as copies appear and disappear. Its prices are heuristic after the first edit. The emitted program is checked at the actual weighted-read cost.

The paired experiments below used 26 seeds on `6397a401`, beginning at 9,041,257 and advancing by 23, with 27 proposals per seed. The two arms use identical seed lists. Later windows may differ following changes in the chosen programs. Every endpoint scored 61,594.

| Arm | Accepted proposals | Changed programs | Paired changes | Lowest copy count |
|---|---:|---:|---:|---:|
| Extra raw copy, deletion and redirection reward | 700 | 667 | 295 | 2,574 |
| Fixed raw slots, no redirection reward | 700 | 654 | 292 | 2,577 |

The first arm offered 998 dormant copies and removed 1,021 including unused offers. None of the 938 product-index reassignments crossed between the disjoint windows. On a fresh 22-seed run with two additional arithmetic offers per window, eight transfer selections survived individual window solves. A second 22-seed run near the column-11 transitions on the compressed `b18dd2f5` parent kept none. Neither arm lowered the weighted score.

Another 30-seed trial on the 61,594 parent used 30 steps per seed and prioritized ranks 69, 842, 877, 1,630, 1,648, 1,650, 2,141 and 2,331. Of 900 steps it accepted 892 with 865 graph changes. Two of 2,144 product reassignments crossed between neighboring windows. On step 13 at seed 9,301,231, operations 4,122 and 4,126 exchanged contraction indices between [4114,4125) and [4125,4136). That walk replayed as `29a9617f8955cfbd`. Every endpoint again tied the parent.
## Column transitions and short reductions

A second executable called `bridges` searches around the latest high-scoring placements. It does not need the price certificates. Each move fits within 64 instructions. Producers and reads retain their exact identities while the program is assembled. A bounded depth-first search assigns every internal lifetime to a tier with a free slot at each required cut. A tier with cost z has 2z − 1 slots. The search stops at a feasible improvement or its node limit. Failure to find a move gives no lower bound.

```sh
b="$d/target/release/bridges"
"$b" --replay
"$b" --parent c3ab28c0 --stream 16 --seed 1399441
"$b" --parent c3ab28c0 --stream 16 --seed 1399441 --ablate
```

With `--stream N`, the scanner visits each accepted state before local follow-ups of the [fragment walk](../../fragment/README.md). Its probes leave the walk's random sequence unmodified. `--ablate` suppresses the scanner, preserving the original walk and its follow-ups. For an improvement, `--submit` stores the exact winning precursor and then its repaired child. A raw file passed with `--ir` can only be used for diagnostics. The [saved cases](bridges.json) check the parent and child digests, the exact precursor digest for a successful scan, all movement details and the counters used in each case.

| Frozen parent | Seed | First step with the repair | Repair | Score | Repaired digest | Walk alone at same score |
|---|---:|---:|---|---:|---|---|
| `43cb9b9b` | 1,399,049 | 27 | Share A(5,2) across columns 11 and 10 | 61,595 | `01451fa8` | `c3ab28c0` |
| `c3ab28c0` | 1,399,441 | 9 | Share A(2,15) across columns 11 and 12 | 61,594 | `62b05ccb` | `6397a401` |
| `c3ab28c0` | 1,399,238 | 47 | Change the last reader of B(0,13) | 61,594 | `5a9ace8a` | `acf5c415` |
| `dffce53d` | 1,407,189 | 38 | Delay a reduction of C(4,11) | 61,592 | `f2c17ef9` | `7a8f1b8c` |
| `7a8f1b8c` | 1,413,259 | 7 | Stage three early B(2,3) reads | 61,591 | `f9927c44` | `6bbb7492` |
| `6bbb7492` | 1,415,049 | 57 | Change the final B(8,9) user and reorder rows | 61,590 | `3a0381fa` | `c2264d6d` |

These are positive controls on historical improvements by the fragment worker. The replay chooses the latest among equally cheap candidates. The first step in the table comes from the full list of all successful probes.

### What each search changes

* The default search brings two complete multiplication and addition chains together and inserts a cheap common raw copy. It can move a third chain into the vacant region. `--double` tries two new crossings. `--columns N` rearranges the surrounding column transition using at most N row schedules per candidate. The existing carry-in rows, local rows and new outgoing rows share the same exact capacity test. With `--only-columns --extend 5 --neutral`, exchanging rows around products 2,099 and 2,109 produces the new `62d7007d` tie at 61,592 from `7a8f1b8c`. Applying that construction to its compressed sibling `a079cce8` gives `f462046a` at the same score.
* `--retire 1` selects a new last user of a tier-1 raw input. The original last multiplication can retain its place. The former partner and its add move alongside the new last reader. On the third control, operations 7,418 through 7,426 run in the order 7420, 7421, 7422, 7424, 7425, 7418, 7419, 7423, 7426.
* `--lift 32` delays a stored partial by up to 32 operations. It can rewrite (x + y) + z as x + (y + z). It seeks the first overfull cut of x's tier, then moves a releasing packet ahead of that cut. On the fourth control, the add at 10070 moves immediately before 10087. Operations 10080–10082 move before 10078, freeing the tier-6 slot. Restricting this repair with `--repair 0` loses that point on the fixed precursor.
* `--split 432` tries a short B copy before its longer-lived carrier. Three early multiplication reads use the short copy. The two additions for each affected output can regroup around its old partial. An incoming A crossing can reverse order so its current-column product waits while the prior column finishes. The fifth control changes 17 old instructions at [309,326) and adds one copy. Its new B(2,3) prefix supplies C(4,3), C(3,3) and C(1,3).
* `--exchange 3` adds candidate tier switches from the existing exterior circulation solver. `--twins N` combines offers on disjoint tier pairs. The local scheduler must repair all deficits inside the contracted region. Exterior prices and color changes are included in the weighted-read check.
* `--settle 160` rebuilds all rows around a short tier-1 B operand. An incoming row can close immediately or occupy the last read. A local pair can perform its second contraction before or after the final B read. Any older partial can regroup with either product. The sixth control changes [9678,9691) while retaining every raw alias.
* `--loan Z` allows one provisional extra occupant of tier Z. The residual repair clips that occupancy to capacity and sends flow between each overloaded segment's endpoints. A lifetime currently in tier Z has a forward arc, while a lifetime in the other tier has a reverse arc. Their cost is the exact read difference. Time arcs have capacities determined by the unused slots in each tier. A bounded search attempts to restore feasibility without spending the saving. Every accepted program still passes full allocation, symbolic and official checks. `--partner Z` fixes the second tier, and `--distance D` otherwise limits how far it may be from the first one.

### Which changes enable a saving

`--observe edited` runs the bridge scanner immediately before the first tier exchange, while `--observe endpoint` scans the final walk state once. The seed 1,407,189 case saves one at step 38 from the unpriced `018e317c` variant when `--loan 4 --partner 6` allows the older sums for C(4,11) and C(2,11) to exchange tiers. Only labels 10356 and 10359 move, giving `6867555a`. The usual walk also exchanges a second pair. That second change is unnecessary for this delayed-addition repair. Seed 1,415,049 already admits a 61,590 solution at step 56 using `--loan 6 --partner 5`, with ten assignment changes in the witness `59bea4e9`. Disabling the loan leaves that endpoint at 61,591.

`--bundle N` builds an additional parent before the walk. It collects neutral schedules with a fixed exterior, assigns seeded priorities by instruction bin and chooses non-overlapping intervals. Existing variables are renumbered once per pass in the newly assembled order. Each pass has its charge, dependencies and physical allocation rechecked. The resulting program is independently verified before submission. `--bins` controls the spacing in instructions. `--take` caps the number retained per pass. `--favor` can prioritize new raw links, delayed additions, column closures or retirement switches (1 to 4). After the last pass, `--pre-flow` optionally optimizes pairs of tiers.

An archived example is seed 4,429,933 on `dc0c2f19` at 61,580. Three passes place 270, 143 and 85 edits, producing `89e71aa8`. A 17-step walk then gives `a40ebd50` at 61,579. The gain comes from the interval [10211,10238) after a parity step. Zero, one and two passes each leave the same seed at 61,580. Three passes still save one if the bridge scanner or the initial flow is disabled. Omitting the targeted fragment follow-ups leaves it at 61,580. This controlled replay shows an enabling change in one particular trajectory.

### Fixed-order copy contraction

`--fuse N` tests each copy as a merge with its source for up to N passes. Two lifetimes with read counts a and b become a single interval of weight a + b − 1. Its proposed tier is the cheaper of the two. The repair prices a two-tier reassignment over the entire program. It can change the merged value's tier again if needed. `--reach-tier D` also permits other tiers within distance D as repair partners. `--direct` disables the repair. The flow search uses a bounded queue and rejects a predecessor cycle, so an exhausted attempt has no optimality claim. Merges are installed greedily. Surviving operations stay in the same relative order.

On `ec4941bf`, two passes with `--reach-tier 16 --scans 16` retain the 61,578 score and remove 16 copy instructions across 38 reassigned intervals. This gives `fc8e38b2`, with 2,543 copies. The [packet scheduler](../README.md) subsequently removes 32 more, giving `0a167c50`. Starting the packet scheduler directly on the same parent also reaches 2,511 copies with a different digest, `d9f8ef03`. No further deletion appeared in the two-tier scan on that endpoint.

### Reversing an existing bridge

The 61,579 gain narrowed to one row crossing between columns 12 and 13. `--reverse 1 --reverse-tier 1 --prior 21` on `6ef3c066` gives `f1592da2` after changing [10213,10233). It moves the B(2,13) copy ahead of two products using A(1,2), reverses those products, delays the C(1,13) addition and gives that row the last read of B(3,13). All copy counts are unchanged. `--forge Z` tries adding a common A copy at an input currently in tier Z or above.

The single-layout variant already works at step 15 from `89e71aa8`, producing `be4b6bb6`. The control walk finishes step 15 at 61,580. Both are saved in the replay list. On `ec4941bf`, this section already has the reversed order. A fresh comparison from that parent tried 320 seeds starting at 4,725,057 with stride 23, paired with and without the same three packing passes. The packed arm assembled 119,837 neutral edits and ran 120,609 focused follow-ups. Its control ran 120,577 focused follow-ups. Both arms finished every seed at 61,578, so this cohort provides no evidence of a general advantage.

```sh
base="--parent ec4941bf --seed 4725057 --rounds 320 --min 4 --max 4 --mate-tier 2 --enter --split 55 --lift 35 --retire 1 --settle 36 --loan 4 --partner 6 --stream 17 --mask 839151624 --targets 23 --focus 260 --flow 6 --walk-span 0 --beam 166"
"$b" $base --bundle 3 --bins 11 --take 270 --favor 1 --pre-flow 5 > packed.jsonl
"$b" $base > control.jsonl
```

### New result at 61,577

Seed 5,326,874 started at `d9f8ef03` and produced `a62b7661`, checked independently at 61,577 weighted reads. The full digest is `a62b7661508cebbd86222612ed3d74d3ddc9fce558bad1b5828a8f03d38c0cf4`. Its packed foundation `e3f111a2` and the last pre-repair state `aa2f87e7` were preserved as separate archive entries, both at 61,578.

```sh
"$b" --parent d9f8ef03 --seed 5326874 \
  --min 4 --max 4 --mate-tier 2 --enter --split 55 --lift 35 --retire 1 --settle 36 \
  --bundle 3 --bins 15 --take 175 --favor 3 --pre-flow 5 --pool 5 6 --scans 5 --loan-limit 80 \
  --stream 21 --mask 13724053512 --targets 35 --focus 260 --flow 6 --walk-span 0 --beam 166 \
  --reverse 64 --prior 20 --reverse-tier 2 --band 0 4096 --forge 3 \
  --expect a62b7661508cebbd86222612ed3d74d3ddc9fce558bad1b5828a8f03d38c0cf4
```

Three passes composed 175, 120 and 77 local changes. The first pass staged one additional copy of B(7,5) and reversed the A(9,4) crossing between columns 0 and 5. The next 21 proposals yielded 18 accepted states, 627 targeted follow-ups and 383 carried neutral repairs. The last tier exchange saved one after a parity step. The [fragment study](../../fragment/README.md) isolated one repair at [7902,7929) among 20 in that step. An A(8,11) copy now supplies columns 13 and 14. Two later B(5,13) links disappear. C(8,13)'s older sum rises from tier 4 to tier 5, allowing a C(6,14) partial and the newly delayed C(8,13) product to drop from 5 to 4. Each is read once.

With the same seed, zero, one or two passes leave the score at 61,578. So do disabling the `--forge` proposal generator, disabling the fragment targets, stopping at step 20 and disabling the last exchange. The original winning digest survives disabling the bridge scanner, omitting the initial flow or dropping the 5/6 pool. Starting separately from `e3f111a2` reproduces both later digests. The proposal generator changes the set from which schedules are sampled. These are trajectory-specific controls.

To separate the selected changes from the sampling step, `--pieces 0 65536` reconstructs the original schedule from 210 independent intervals. It reproduces both packed and final digests. The single interval containing a new raw copy is number 53 at [2481,2500). Keeping this interval alone with `--raw-pieces`, or keeping all 209 others with `--raw-pieces --drop-pieces`, leaves the same seed at 61,578. `--fraction N` retains a seeded sample with probability N/1000 for each interval. Afterward the packet scheduler preserved 61,577 and reduced the copy count from 2,565 to 2,513 at `833d0eba`.

### Pooled assignment and copy replacement

`--pool 4 5` treats the 7 tier-4 slots and 9 tier-5 slots as 16 provisional slots while finding a local schedule. A whole-program repair then restores both capacities. For ordinary proposals the search computes separate nonnegative prices for the two sets of slots from a residual time graph. For every interval, take the lower of its two read charges including slot prices over its lifetime. Subtract the price of every available slot across the timeline. This is a lower bound since a legal allocation cannot consume more than the available slots. Discarding an attempt by this bound concerns only the candidate schedule's two-tier reassignment. The bounded repair may miss other gains.

`--bulk N` with `--pool` and `--bundle` postpones the assignment until after the disjoint edits are assembled. The exact two-tier solver routes one path per cheap slot along the time axis. Each path may skip from a lifetime's birth to its last use for a reward equal to its number of reads. Idle arcs are capped by the total free capacity of the two tiers, forcing enough live values into the cheaper tier. Integer flow gives an assignment, and the total reward determines the exact minimum charge for that fixed pair. If a batch loses score, split it into smaller groups and try at most N assignments. `--ties 1` randomizes equal-cost choices and `--ties 2` favors relocating values. The [shared solver](../../rust/src/flow/pooled.rs) tests the two-tier flow against exhaustive assignment on 500 small cases.

`--splice 1` places the 61,577 repair directly on `aa2f87e7`. The chosen layout replaces [7905,7929) by 23 operations. A single shared A copy and the removal of two B copies permit a new reduction order. The exact 4/5 assignment reaches `6710df0c` in the first layout with 15 local placement nodes. Preserving exterior tiers gives a 61,578 tie. The same 4/5 placement first succeeds at step 21 from the packed foundation. The full command and controls are stored in [bridges.json](bridges.json).

### Additional controls on later parents

A matched retrospective comparison reran the 166 seeds at 5,325,057 with stride 23, using the previous 61,577 command without `--expect`. Its packed arm chose 61,928 edits, tried 104,871 targeted follow-ups and found one improvement. Omitting `--bundle 3 --bins 15 --take 175 --favor 3 --pre-flow 5` gave 106,182 follow-ups and no improvement. The packed set includes the discovery run. The separate 320-seed comparison above was fresh.

Another walk from `d9f8ef03` reached 61,577 at step 33 with seed 88,836,471. An earlier opening at step 29 gives `cf2abe92` from the saved precursor `8921bc57`. The first layout using `--reverse 1 --prior 21` changes just [7975,7985), reversing A(5,10) between columns 13 and 14. The same seed ends at 61,578 after step 28 or when the reversal is omitted at 29. On the step 33 precursor `91797740` this direct reversal also succeeds, yielding `afaf9817`.

`--ladder N` reschedules all uses of a B column, searching up to N layouts. `--stages 0`, `1` or `2` specifies the number of copies to make from an entering column. The default `3` tries all three counts. For example, on `ef617f63` the two-copy move in [8200,8214) produces the 61,576 tie `7dcd8e6f`. `--debt K` lets the local schedule cost up to K more before checking the two-tier bound and recovery. `--pool 6 7 --sweep 4` assigns pairs 6/7, 5/6 and 4/5 in successive packing passes and repeats.

### Recovering a large batch

`--prune 1` gets slot prices from a failed batch's exact two-tier assignment. It maps the charges of the unchanged parent to the new timeline and estimates each edit's contribution to the excess. For values spanning multiple changes it splits the charge at the old final read. It removes edits with positive estimated cost together, then resolves the entire assignment. The attribution is a heuristic. The accepted subset must pass an independent physical assignment and score check. `--prune 2` removes the highest-priced half of those edits. `--prune 3` stops removing them when their estimated cost covers the measured loss.

`--costed` also puts the [marginal prices](../../fragment/src/parity/marginal.rs) into local placement. Each interval's pooled option is sorted among its ordinary tiers by effective charge. `--debt K` can additionally limit the nominal local loss. `--dots` lets the [fragment solver](../../fragment/README.md) reassign reductions in each accepted pass. `--aliases` also allows it to change which live version supplies each raw read. `--rescue K` tries this before pruning when the measured loss is at most K.

In a fresh comparison from `9204c0e6`, 96 paired seeds starting at 6,725,057 with stride 23 chose 50,400 changes per arm. Price-guided pruning kept 30,893 changes in 576 assignments. Bisection kept 2,616 in 4,032 assignments. The two arms then tried 94,523 and 95,112 targeted follow-ups respectively. Every endpoint tied at 61,576. The gain in retention did not establish a score advantage.

```sh
base="--parent 9204c0e6 --seed 6725057 --rounds 96 --min 4 --max 4 --mate-tier 2 --enter --split 55 --lift 35 --retire 1 --settle 36 --bundle 3 --bins 15 --take 175 --favor 3 --pre-flow 5 --pool 5 6 --sweep 7 --bulk 14 --ties 1 --debt 1 --loan-limit 4 --stream 21 --mask 1113235681288 --targets 54 --focus 263 --flow 6 --walk-span 0 --beam 166 --reverse 14 --prior 20 --reverse-tier 2 --band 2300 4096 --forge 3 --every 7 --ladder 4 --stages 1 --splice 2 --relax 3"
"$b" $base --prune 1 > prices.jsonl
"$b" $base > halves.jsonl
```

### Exchanging roles inside a rectangle

The role search looks for short regions where two or three rows cover exactly the same set of (column, contracted index) pairs. The column version reverses those roles. It then exchanges all of the corresponding products, reductions and raw-copy destinations. A pair of incoming sums can have different sets of completed terms. All that matters is that each output ultimately receives the same sixteen distinct products. Matched entering and departing values preserve the interfaces of the region. The verifier checks the full mathematical product independently.

`--roles 4` limits the search to four products per selected row. `--role-axis` chooses rows (1), columns (2) or both (3). `--role-cycle 3` tries both orientations of a three-cycle. `--role-edges` controls how far to extend each end past the outermost selected products, counted in operations belonging to those lines. `--role-mode` is a mask. Bits 1, 2 and 4 require respectively a raw read saving, differing arithmetic masks and no increase to the entering charge. `--role-flex 1` or `2` assigns entering raw reads to cheap live copies, preserving every alias that must retire in the interval. These two values prioritize earliest and latest retirement respectively.

`--role-subset 1` restricts the changed input and output labels to those touched by the selected products. `--role-motion N` tests up to eight topological orders that favor releasing each entering value by its original last use and delaying each departing value to its original birth. `--role-regroup R` tries R additional local reduction associations before applying those ordering rules. The scheduler checks all actual lifetimes and storage slots after every change.

The [lab revisit](../../lab/layers.json) reached 61,576 from a 61,577 parent. A separate application of the role search on that walk's 21-step endpoint `24c4364b` gives the same cost at `bd63131b`. This isolated reproduction requires one layout and 16 placement nodes.

```sh
"$b" --parent 24c4364b --min 31 --max 31 --roles 4 --role-axis 1 \
  --role-edges 1 --low 3909 --high 3910 --role-mode 1 --nodes 96 \
  --expect bd63131bf61d4d1fef404d3a22d3b3b422cba55817f2cfba3e45d5fda99bcee2
```

On [10015,10040) it exchanges rows 2 and 4 across columns 9 and 11 for k = 4 and 7. A(2,7) was read directly twice in tier 4. A(4,7) was read once in tier 3 and then twice through a tier-1 copy. Swapping their roles makes A(2,7) the shared value. This saves one and keeps the instruction types unchanged. Subsequent packet compression preserves 61,576 and reduces the 2,554 copies to 2,509 at `16cba3e6`.

Using [the same 21-step walk](bridges.json) from `88117159` at seed 2,806,774, the width-four scan tested 12 positive layouts near product 3,909. It succeeded at priced steps 18 through 21. Width three or no boundary extension left all 21 states at 61,577. Step 17's endpoint `ed1aab47` already succeeds, with child `25dbc6b5`. Steps 15 and 16 and the step 17 control omitting the scan tie at 61,577. A wider general beam found earlier openings on this trajectory.

### Matching disjoint storage pairs to a particular exchange

With `--pair-search 0` each proposed rectangle or rectangle plus new alias gets an independent fixed-tier attempt. `--pair-search N` repeats that attempt and also tests up to N combinations of disjoint tier pairs chosen from the changed lifetimes. Each mandatory slot deficit must meet spare capacity in its partner at every affected time. Earlier births, later retirements and opposing slack rank the remaining choices. `--pair-budget K` bounds the number of disjoint pairs, `--pair-radius R` their separation, `--pair-debt D` the local nominal overspend, and `--pair-limit M` the maximum full recoveries per parent. A dual bound screens the assembled changes before the [exact two-tier assignment](../../rust/src/flow/pooled.rs) recovers each pair over the whole program. A physical assignment and both verifiers are required to report a new child.

The reported `pairing.fingerprint` depends on the interval, orientation, operation order, operation types and both inputs of every proposed graph. It excludes the selected storage method. The matched 61,576 cohort contained 7,021 programs with archive program indices through 144,383. With `--min 31 --max 31 --roles 8 --role-axis 1 --role-edges 1 --role-mode 1 --nodes 96`, 437 programs produced 611 valid raw-saving layouts. None beat the parent with fixed tiers or 24 pair choices of radius four and up to one, two or three pairs. Allowing neutral steps and 12 choices gave 128 successful fixed placements, 172 with one adaptive pair and 171 with up to two adaptive pairs. Expanding the choices can displace an effective single pair at a fixed search limit.

The 61,576 tie `d9413b8b` → `c73bd511` needs a 14↔15 reassignment of SSA values 9,305 and 9,501 to support the changed interval [8940,8990). Fixed tiers already fail before the first search node. The paired search needs 34 placement nodes. A separate 1,272-parent sample with extra regrouping and ordering attempted 105,133 layouts. No strict saving survived either setting.

### Adding a relay across a role boundary

With `--role-relay D`, the solver checks for a newly adjacent use of the same entering raw SSA value within D instructions of either edge. A new copy just before the earlier use then supplies both products. The assignment covers the enlarged region including that extra operation. The default leaves the copy count unchanged.

This isolated move on `d6c46770` reproduces 61,575 in eight fixed-tier search nodes. On [241,252), rows 1 and 3 trade column 3 terms for k = 2 and 3. A tier-1 copy of A(1,3) also feeds C(1,4). The raw terms save two while the C(1,4) product moves from tier 1 to 2. Reducing the width, the edge extension or the relay distance to one loses the win. An ordinary shared-copy scan on the same pair of product positions also fails.

```sh
"$b" --parent d6c46770 --min 31 --max 31 --roles 2 --role-edges 2 \
  --role-relay 2 --nodes 96 --low 101 --high 102 \
  --expect 4798efa76dcea6d708d0f3a77569dc517d5eb3697b542e2d561a140a2c4a3e5f
"$b" --parent cf45849c --min 31 --max 31 --roles 2 --role-edges 2 \
  --role-relay 2 --nodes 96 --low 101 --high 102 \
  --expect ec6bc28e46792edcbd2481d04b95e304885653723d24f77c831afd93e68480b4
```

On the projected walk from `f24e02ad` at seed 9,271,161, step 14's endpoint `cf45849c` already contains the opportunity. The same role exchange produces `ec6bc28e` at 61,575. Priced step 14 precedes its carried repairs and still ties. The [receipts](bridges.json) also include the priced scan through step 15 and the intermediate steps through 23. The variant `4798efa7` compresses from 2,590 to 2,519 copies while preserving 61,575 at `fd31f8c5`.

The first matched sample used all 1,270 ties at 61,575 through program index 148,494. The scan above, omitting `--low` and `--high`, made 12,350 identical proposals in each arm. Fixed tiers, one adaptive pair and up to two adaptive pairs all failed to improve. With eight choices of radius three, debt one and a limit of 64 recoveries per parent, the one-pair arm attempted 2,472 full assignments. The two-pair arm attempted 7,937 recoveries involving 14,785 pair assignments.

### Alternate placements under the same dual prices

`--pair-variants V` retries up to V assignments per promising pair combination after the first placement fails. It enumerates the local intervals again, sorting offers by nominal read cost plus the dual fee of their particular birth and retirement. Every request has independent lower bounds on both nominal and adjusted cost. Both budgets must hold before sending a layout to physical recovery. The three extra counters are the number of such enumerations, additional whole-program checks and additional successful checks.

On the same 1,270 ties, allowing six variants with at most two pairs tried 12,210 extra assignments. With the original per-parent cap of 64, the total number of complete checks rose to 20,109. No saving survived physical recovery. The `cf45849c` win and the `d9413b8b` neutral recovery remain independently reproducible with this mode enabled.

Using 18 combinations, up to three pairs, nominal debt three, 12 variants and a 140-recovery limit, the same parent and proposal fingerprints received 115,464 physical checks. These used 267,069 exact pair assignments. No strict win emerged in this setting either.

### Separating products from reduction assignments

`--role-weave V` first exchanges the raw operands of two homologous products. Within the same row pair and column, it may also exchange matching products for other contracted indices, up to the `--roles` limit. Each of the two affected outputs has a separate inventory. An addition takes two terms and returns one. A copy takes one and returns one. Enumerating these event labels and trying alternative assignments of the live terms avoids requiring equal boundary ports on the two sides. All original incoming terms must be consumed. A bijection to the original outgoing identifiers restores the exact external interface. The search keeps at most V distinct assignments per choice of terms.

One assignment suffices to reach `76016c09` from `d6c46770` at 61,575. The necessary extension now counts all later events of either selected dot, so the two products of k = 2 and the last two additions need three positions after the paired k = 3 products. Omitting the k = 2 exchange or reducing that extension to two leaves 61,576.

```sh
"$b" --parent d6c46770 --min 31 --max 31 --roles 2 --role-edges 3 \
  --role-weave 1 --role-relay 2 --nodes 96 --low 101 --high 102 \
  --expect 76016c09c06483b4a0df0079fb79cd9a37e1a065318b65a0789a2d104600fe0c
```

With eight candidate assignments, both axes, relay distance four and the same three-event extension, the 1,270-parent sample produced 189,105 matched shapes. Neither the fixed scan nor up to two adaptive pairs won. The latter made 101,552 complete attempts, including 57,311 alternate assignments after the first placement.

### Positioning the shared copy and dividing the recovery budget

`--role-tight K` moves the prerequisites of the second product before the new copy and the descendants of the first product after it. Intervening independent operations can move either way. The solver tests up to K extra orders with adjacent products or one intervening sum. `--pair-ration R` caps the number of complete recoveries for any one graph. Without this cap, the first few graphs can consume all the available attempts.

For instance, on `cf45849c` with 20 graph choices, 64 unreserved attempts recovered none of the four fixed-tier successes. A cap of one attempt per graph recovered the same four successes in 20 attempts. The eight-order scan over the 1,270 ties considered 1,284,495 graphs in each arm. Fixed tiers and 63,500 adaptive recovery attempts with one per graph both failed to improve 61,575.

### Moving an existing two-use copy

`--role-share L` exchanges a shared raw copy with a neighboring row that reads its counterpart directly twice. The direct and shared rows trade their two products in each affected column. Independent reduction inventories for the two columns cover all four output dots. At most L combinations of these two inventories are priced per interval. As in the original rectangle scan, `--role-mode 1` restricts the trial to a positive raw saving.

The 61,576 example on `24c4364b` also has this independent reconstruction with different addition assignments. Four label choices failed on this example. Twelve succeeded, transferring the tier-1 alias at instruction 10,029 from A(4,7) to A(2,7).

```sh
"$b" --parent 24c4364b --min 31 --max 31 --roles 2 --role-edges 3 \
  --role-weave 12 --role-share 256 --role-mode 1 --nodes 4096 \
  --expect 7fe92614374a13c1dd93338939d4293d2b0914a87217c7a76349f0dadb68614c
```

The first 369 ties at 61,574, through program index 151,987, produced 202,520 matched proposals with both axes, 12 assignments, 128 combinations and 96 placement nodes. No improvement occurred with fixed tiers or 37,371 physical recovery attempts.

### Eliminating a local raw copy tree

`--collapse M` redirects the products of a short raw copy tree to the first alias. `--axis 2` selects B and `--collapse-tier Z` caps the initial tier of the first alias. Each of up to M layouts selects a leading paired row, a terminal read and which other partner products can wait until the alias retires. Some rows bring in a partly computed result while others keep a product for later. All arithmetic dependencies, incoming reads and outgoing lifetimes are rechecked.

The projected walk at seed 26,628,577 from `06170491` produced `ace7498f` at 61,574. A direct scan reaches the same cost on priced steps 21–24. On `a2adeecd`, two layouts and 39 search nodes suffice. Within [10098,10116), B(5,14)'s tier-1 alias replaces its second copy. The scheduled column finishes C(1,14) first, stages C(4,14)'s k = 5 term and releases the alias at C(2,14). One layout fails.

```sh
"$b" --parent a2adeecd --min 31 --max 31 --collapse 2 --collapse-tier 2 \
  --low 3897 --high 3907 --axis 2 --nodes 320 \
  --expect a4e75342c0fd0f21c7afed93144ffe938d01cd74f3197b70fd78f8607f5391c2
```

With `--collapse-tail R`, a row can also delay adding a pre-existing sum if the new partial would meet a product in the next R instructions. This reaches the earlier opening on **step 14**, the first step where the general scheduler succeeded. On `3ed6f8b9` the solver removes two aliases of B(5,14) and moves the sum at 10,114 to just before 10,122. Without this option, 616 layouts with 500 physical recovery attempts all fail. With it, six layouts per case suffice for `a0524e9f`, while the cap of five leaves the cost unchanged.

There is a smaller positive control for adaptive placement. With two attempts per case, four graph proposals have identical fingerprint `5eebeb6d236c21ec`. Fixed tiers reject all four, even with 4,096 search nodes available. Selecting just one adjacent pair recovers 61,574 with one exact 6↔7 assignment. Only SSA values 10,614 and 10,626 change tier during physical recovery.

```sh
"$b" --parent 3ed6f8b9 --min 31 --max 31 --collapse 2 --collapse-tier 2 \
  --collapse-tail 5 --low 3897 --high 3898 --axis 2 --nodes 16 \
  --pair-search 1 --pair-ration 1 --pair-budget 1 --pair-radius 1 \
  --expect 3aa7275b0fb274ad530ebae372d143ced630346372c4c4d5589420d4e991412a
```

The [matched sample receipts](matched.json) record the parent queries, bounds and outcomes. Run each arm's flags with `--batch KEYS` on a snapshot containing the listed archive indices. KEYS contains one digest per line in query order. If a preselection is specified, first apply those flags to the whole query and retain only parents whose `stats.tried` is positive. Each digest is the SHA-256 of compact JSON lines containing `[parent, shapes, fixed, fingerprint]` from the parent's result and its `stats.pairing` object. This checks that the compared arms saw the same graphs and fixed-tier outcomes. The broader 61,575 comparison considered 14,596,861 shapes per arm without a strict saving. The first 981 ties at 61,574 produced 1,227,904 graph proposals for the alias merger, with no strict improvement in either arm. These bounded comparisons do not prove global optimality.

### Rebuilding an unsplit alias

The two step-14 witnesses `a0524e9f` and `3aa7275b` each compress from 2,665 to **2,523 copies** at 61,574 using four packet passes. Their children are `ff877d72` and `d4b6d307`, respectively. The same procedure on `ace7498f` leaves 2,532. A later thirteen-pass walk from `ff877d72` with seed 27,031,952, reassociation and copy compression reaches **2,513 copies** at `430c7c59`. Four more pure compression passes preserve that exact digest. See [compression receipts](../transit.json).

The compressed programs have fewer copy trees to merge. `--collapse-single` also considers primary aliases without children. `--collapse-stage L` moves the row chosen for the terminal read earlier and tests up to L extra arrangements, optionally adding one or two new copies before that read and among the remaining products. With `--collapse-pivot P`, the solver instead tries up to P new terminal rows from the locally paired or unfinished rows. A paired row can consume its old sum before loading the partner, or combine both products first.

The 1,866-parent delayed-merge sample made 304,236 matched proposals. The next 768-parent snapshot with new copy positions made 3,199,830 per arm. A 192-parent subset with new terminal rows made 3,160,896 per arm. The [matched results](matched.json) include graph fingerprints and recovery counts. None improved 61,574.

### Sharing a raw input across successive columns

`--collapse-cross K` combines the alias merger with a new common copy at either end of the rebuilt group. With B as the central axis, this joins two products in different columns via a single A value. One product belongs to a dot in the group. The other lies within `--prior` or `--reach` instructions of its boundaries. `--splice-tier` sets the minimum price of the common input. The first K orders include moving product prerequisites and dependent sums around the crossing. The move can shorten the B copy tree at the same time.

This gives a second matched control with a strict advantage for adaptive placement. Starting from `aa2f87e7`, all 24 fixed choices fail. Adaptive placement reaches 61,577 using five full assignments on the same 24 graph proposals (fingerprint `d46173704a7ac3a0`). Within [7905,7932) it removes two B(5,13) aliases, introduces a shared A(8,11) copy and reprices SSA values 8,297 and 8,321 across tiers 4 and 5. This ordering differs from `6710df0c`. With only one new terminal row or five layouts per row the search misses it.

```sh
"$b" --parent aa2f87e7 --min 31 --max 31 --axis 2 --collapse 6 \
  --collapse-pivot 2 --collapse-tier 2 --collapse-cross 2 --prior 8 --reach 1 \
  --low 3077 --high 3078 --nodes 32 --splice-tier 4 --pair-search 1 \
  --pair-budget 1 --pair-radius 1 --pair-ration 1 --pair-limit 10 \
  --expect a3d08a2060f343028dc5f263fde66a26534e45a99f2ad27bd630edf6f8354a9d
```

Set `--pair-search 0` and omit `--expect` to reproduce the fixed comparison. The corresponding 768-parent scan at 61,574 made 41,856 proposals per arm. Allowing single aliases on 384 parents made 361,792. Extending the reach while keeping the original terminal rows on 192 parents made 1,836,718. No strict saving occurred in these three [matched comparisons](matched.json).

### Exchanging two contracted indices in one column

`--inner K` looks for two short B copy trees in a column that serve exactly the same set of rows. The A-centred case is symmetric. It interchanges the two values entering the trees, then exchanges the corresponding two A operands in each incident row. Every dot still receives its original 16 products, while the uses that terminate an input may now move far apart.

An A crossing to another column can also change which of the two contracted indices it shares. The solver tries up to K subsets of such changes. `--inner-tight T` brings each pair of shared uses closer in up to T candidate orders. `--inner-relay D` adds a new common copy when a second use lies within D instructions of a product. For ablations, the `--inner-mode` flags combine by bitwise OR.

| Bit | Restriction |
|---:|---|
| 1 | Change an existing crossing |
| 2 | Require that changes to crossings reduce the price of entering inputs |
| 4 | Exclude increases in that price |
| 8 | Require a newly added common copy |
| 16 | Leave the two contracted indices in their original positions |
| 32 | Permit an unsplit second tree when using `--inner-merge` |

On 5,214 schedules at 61,574, the simple two-index exchange tested 1,977,793 matched graphs. Only nine schedules offered a lower entering price when also changing old crossings. The 997 graphs on these nine schedules and 1,198 more on 17,595 historical schedules at 61,575–61,579 all failed to reduce total cost. On 256 schedules at 61,573, the new common copy gave 895,023 proposals per arm with no saving. Examples of verified ties in [the replay file](bridges.json) include `c8ea7f50` and `dd5ce95a`.

### Contracted exchange with copy removal

`--inner-merge L` changes the second raw tree while exchanging its contracted index with the first. Its products share the first alias of that tree. For each of up to L arrangements the solver chooses a leading row, a terminal row and which partner products to delay. A crossing at the beginning of the group can reverse the neighboring products. A crossing at the end can move the first addition of the next column before the last product of this one.

This reproduces 61,573 on `7d3239d8`, the early input at step 15 of the `turns_plain` walk. The 26 proposals cover one matched pair of B trees. The winner exchanges k = 6 and 10 for C(5,1) through C(9,1), changes the leading A(9,6) crossing to A(9,10), removes a redundant B copy and moves three partner products after the last cheap read. It finishes [2722,2754) with digest `723c42d5`, independently verified and archived at proposal 266904.

```sh
"$b" --parent 7d3239d8 --min 31 --max 31 --axis 2 --low 1069 --high 1070 \
  --nodes 24 --inner 2 --inner-merge 13 --inner-mode 1 \
  --expect 723c42d5ecbc79b72fca70ffc219c720ffe14d21ce319925c5381e419893b8ca
```

With a cap of 16 placement nodes, twelve layouts or one crossing choice, no saving appeared. Disabling the contracted exchange with mode 17 failed even at 4,096 placement nodes, 96 layouts, eight choices and adaptive recovery. A group of 357 tied 61,572 parents produced 95,088 eligible graphs. Allowing an unsplit alias and 32 layouts increased this to 1,356,607. Neither matched comparison found a better score.

The two `turns` records also admitted shorter schedules at the same scores. Four pure compression passes on `ec6f72ad` reduced 2,628 copies to 2,519 at `3eb27c31`. Thirteen passes with reassociation then reached 2,514 at `52f78ac5`. For `7347543d`, the counts were 2,614 to 2,518 at `bee0027b`, then 2,514 at `a5d2ea64`. The [compression receipts](../transit.json) include both stages.

### Changing the order of input captures

`--drain D` picks a row that uses the last available copy of a raw input and also uses one or more upcoming inputs. Each upcoming input starts with a copy and may include a second, longer-lived copy. The solver chooses who reads the last old copy, which of the new inputs to capture first and when to fold in older partials of the chosen row. D bounds the number of schedules per group. `--prior` can include a recently created partial in the placement region. The same operation applies after transposing the roles of the input matrices.

This reaches **61,572** from `29c2930b`, a 61,573 state captured during the `turns` walk. Six schedules and 118 placement nodes suffice at the settings below. The successful schedule over [9909,9937) moves the B(4,15) copy to the first A(2,4) capture, reads that input ahead of A(2,5) and delays the C(2,15) reduction. C(1,15) now takes the last cheap read of B(7,15). The archive accepted the result at proposal 268743 using a larger cap.

```sh
"$b" --parent 29c2930b --min 31 --max 31 --low 3851 --high 3852 \
  --axis 2 --drain 1 --prior 3 --nodes 24 \
  --expect 96d936dc7b7deec8434bf8429bd6ed3c4e8e35bfbfaf2662b12b7a948c4eb5d6
```

With only two preceding operations or sixteen placement nodes this run ties its input. On a subsequent group of 744 tied 61,572 schedules, neither ordinary placement nor either of the two adaptive placement methods found a lower score across the same 467,944 proposals. [Matched runs](matched.json) gives the proposal digests and recovery counts.

### Detecting an earlier opportunity

`--observe all` follows a fixed walk before the mutation, after the mutation, after repricing and after local repairs. It scans adjacent identical schedules only once. The endpoint after local repair is the next accepted step's input. `accepted` counts mutations and `visited` counts distinct observations searched. `--ablate` still executes the same walk and disables these extra searches. None of these probes consume the mutation generator's random stream.

Both `turns` trajectories yielded an earlier route to the same score.

| Start and seed | First saving | Independent result | Walk without the bridge |
|---|---|---|---|
| `30319ac6`, 13460686, eight rounds | Step 7, after repairs at `70debe23` | `84ac4c8d`, 61,573 | 61,574 |
| `5330b63d`, 11107061, sixteen rounds | Step 16, after editing at `dcb98e0b` | `85d7db2f`, 61,572 | 61,573 |

The first run scanned 19 distinct schedules from six accepted mutations. The second scanned 46 from fifteen and found 61,572 on all three post-edit schedules at step 16. The other results were `0ecd6d72` just after repricing and `75a353cc` after repairs. The last equally good proposal wins the tie. The individual phases and controls replay from [bridges.json](bridges.json). These are retrospective tests on known productive seeds. They establish that a local move is sufficient at that point in a walk.

A [fresh comparison](trajectories.json) used 72 seeds starting at 8,883,751 on `a5d2ea64` and 72 starting at 8,886,881 on `21a1b0b5`. Each arm advanced by 23. The two groups supplied 4,155 and 3,298 distinct observations with 4,131,908 and 3,309,504 additional placement trials. All new runs tied at 61,572. The paired controls also tied, with identical accepted mutation counts and final digests in each pair.

To verify a group, run `"$b"` with each set of `flags` from its entry and save its standard output. The digest covers the fields below in order.

```sh
jq -cr '[.seed,.parent,.accepted,.focused,.carried,.followup,.sha]' run.jsonl | sha256sum
```

### Two complete packets before the first capture

`--drain-turn T` extends the placement region over a preceding packet with the exact same row support as the current one. The solver changes the contracted label of every incident product in the two packets, exchanges the operands on the opposite axis and tries up to T independent orders of the preceding packet. `--drain-mode 1` suppresses the exchange while keeping the wider placement region and the same orders.

On `29c2930b`, widening the placement with mode 1 still reaches `96d936dc`. Forcing the contracted swap loses that saving even with 120 orders and four layouts per row. On 300 recent 61,572 schedules the two methods each made 1,853,960 proposals. Ordinary and both adaptive placement arms matched on the proposal digest within each method. None lowered the score.

## Assigning the contracted labels across a whole line

A selected B copy can have many descendants. Its support is the set of rows where those descendants are multiplied. Collect all selected B copies in one column with exactly the same support. Each supplies a different k. Any permutation of these k labels preserves all products for this rectangle if every incident A operand changes accordingly. The A-centred case is symmetric. Each trial changes **one group**, with no limit of 64 operations. It keeps all current copy instructions and product positions.

The [Rust matcher](src/bin/bridges/align.rs) solves a square assignment with up to 16 labels. For each arc it can choose a different active alias of each required raw input. A moved root can use earlier aliases of its donor. Only one use of any raw name can move in a group. An alias with a single reader must retain it. These restrictions ensure that every original variable still has a reader.

At fixed tiers, the assignment matrix includes the exact read charge. It also accounts for changed live intervals. Moving or replacing the last read can release a range of cuts. Extending an alias occupies a range. Since the raw names are distinct, these changes add exactly for every combination of assignments. The [screen](src/bin/bridges/align_screen.rs) first assumes that *all* potential releases are available together. If this optimistic test fails, the extension is impossible. Extra passes remove arcs outside permutation cycles and update the earliest possible retirement time.

When an assignment still overfills a tier, [cut prices](src/bin/bridges/cut_prices.rs) charge it for occupancy at an overloaded cut. For any nonnegative prices, subtracting the value of the old spare slots from the minimum adjusted assignment gives a lower bound on the new read cost. The solver uses integer quarter units throughout. A group is `closed` if this bound excludes any saving of at least one read. The bound applies only to the selected support, aliases and placement model.

| Option | Effect |
|---|---|
| `--align W` | Select supports of at least W products, one copy per k and support. |
| `--axis 3` | Include both row and column groups. |
| `--align-gap D` | Permit a selected raw alias to end up to D instructions later. |
| `--align-prune F` | Run F passes of the optimistic availability test. |
| `--align-cuts K` | Try up to K price updates per group. |
| `--align-pool Z W` | Allow the two specified tiers to share capacity during matching, then optimize their full physical assignment. Requires cut pricing. |
| `--align-mode M` | Combine bits 1 to lock aliases, 2 to lock k labels, 4 to prefer changed labels on ties, 8 to keep aliases for unchanged labels and 16 to allow lifetime extensions only at the roots. |

### Results from 1,823 schedules at 61,572

The [results and archive queries](alignment.json) include one case with 559,825 groups of support two or larger. With a four-instruction extension, unconstrained matching proposed 139,058 nominal savings. Every one exceeded a capacity. Pricing the cuts excluded all savings in that experiment. At extension 12, thirteen groups still had a positive upper bound. Availability screening closed all 559,825 groups even with an extension of 16,384, longer than the entire program. Allowing singleton supports raised the count to **575,606**, all closed. These counts do not exclude savings from multiple simultaneous exchanges, different copy trees or other tier assignments.

The match can still move products at equal cost. On `21a1b0b5` it exchanges k = 2 and 3 in column 6 for rows 5 through 9. The 12 changed reads at [2954,2979) give the independently verified 61,572 program `0e9b56fc`.

```sh
"$b" --parent 21a1b0b5 --align 2 --axis 3 --align-gap 16384 \
  --align-cuts 16 --align-prune 8 --align-mode 4 --neutral \
  --expect 0e9b56fc842192651f9b655707893170ebe8d5637e65e72f2ef2769903a4dc81
```

The two-tier version adds the change in each affected interval's [dual charge](src/bin/bridges/pricing.rs) before matching. It then uses [exact two-tier assignment](../../rust/src/flow/pooled.rs) on the proposed graph. It independently verifies score and storage after recovery. Matching is a relaxation, so a positive bound alone need not imply a lower score.

On `7347543d`, changing tiers 1 and 2 for two variables allows k = 14 and 15 to trade places across ranks 2,037–2,048 at the same score (`d521e42d`). On `a5d2ea64`, tiers 3 and 4 allow k = 8 and 9 to trade across ranks 3,207–3,216 (`4ae1d515`). The commands and digests are in [bridges.json](bridges.json). On 300 recent schedules the four pairs 3/4, 4/5, 2/3 and 1/2 made 101,874 full assignments. No strict saving occurred. Some groups remain unresolved with movable tiers.

## Smoothing storage prices

Large opposite price changes on adjacent cuts can be almost invisible to the objective of a fixed schedule. They can still produce very loose estimates when a raw operand moves by a few operations. On `7347543d`, the original two-tier prices for tiers 1 and 2 have zero gap, yet the largest price is 2,110 and the sum of absolute changes in height is 820,942.

`--smooth M` uses the [bounded height solver](../../fragment/src/parity/marginal.rs) in pooled placement, endpoint recovery, bulk pruning and whole-line matching. For tiers z and w it adds the two neighboring difference constraints that limit each change to w − z. Initial heights rise linearly across the program. Modes 1 through 5 choose a total rise of 0, 1, 1.25, 2 or 1.5 times the original height range, respectively. Mode 6 compares all five. Each mode also considers the original prices, which remain the default. It minimizes the gap first, then total variation, then peak. Every upper bound adds its own measured gap.

On the same tiers of `7347543d`, mode 2 reduces total variation to 3,177 and mode 6 to 2,920. Both retain zero gap and a peak of one. [Pair profiles](smooth.json) report gap, total and peak in that order. From the same 1,550 groups across five pairs the original bounds left 742 unresolved, mode 2 left 143 and mode 6 left 51.

A second [matched test](alignment.json) used 300 of the schedules at 61,572 with the pairs 3/4, 4/5, 2/3 and 1/2. All three methods considered the same 368,872 support groups.

| Price choice | Unresolved | Full assignments | Lower scores |
|---|---:|---:|---:|
| Original | 106,861 | 101,874 | 0 |
| Original or mode 2 | 5,672 | 2,319 | 0 |
| Best of six | 4,336 | 2,164 | 0 |

All three historical positive controls retained their exact child digests under modes 1, 2 and 6. These are `a62b7661` from the packed walk, `a3d08a20` from the shared copy crossing and `3aa7275b` from the paired placement. They replay through [bridges.json](bridges.json).

### Starting a walk with several label exchanges

`--align-stage N` permits up to N neutral matching passes before the usual walk. Each pass excludes groups already changed. Without an explicit `--align-pool`, passes rotate through eight small tier pairs with a seeded starting offset. Each accepted pass is checked independently in Rust. For a strict saving, `--submit` stores the resulting precursor before the packed and final stages. The fragment walk's own smoother is enabled separately through its `SMOOTH` bit.

The first [96 matched seeds](trajectories.json) on `a5d2ea64` reached 5,014 distinct observations after the label exchanges and 4,988 without them. Both tied the parent. In a separate 92-seed run on `7347543d`, mode 2 and the original prices gave identical endpoints. That run used ordinary packing with the two-tier settings applied only to the subsequent chain searches. Bulk packing is needed to apply those settings to the initial selection.

A third [matched comparison](trajectories.json) on `7347543d` put pricing directly into bulk packing. Each arm started 118 walks with the same seeds. Each walk selected three sets of 175 non-overlapping edits. The table counts edits retained after exact recovery and full solves of the pooled assignment. The fragment walk in all three used its own span-smoothed prices.

| Price choice in packing | Retained out of 61,950 | Full solves | Best score |
|---|---:|---:|---:|
| Original | 16,747 | 789 | 61,572 |
| Original or mode 2 | 34,115 | 768 | 61,572 |
| Best of six | 41,808 | 770 | 61,572 |

## Several exchanges coupled by storage

The [chain solver](src/bin/bridges/align_chain.rs) retains the arithmetic order and permits multiple contracted-index swaps, individual raw redirects and short interval moves between tiers. A contracted swap can change one alias as well. Each action supplies signed changes in the number of live variables over half-open ranges of cuts. Disjoint sets of affected raw inputs let the solver sum those changes exactly. It indexes the actions by each cut at which they free a slot. If an action overfills one or more slots, the solver tries actions at the most constrained cut first. A feasible sequence that has yet to gain a point can continue by using its newly freed slots.

`--align-chain K` bounds the action count. `--align-range D` limits the exchange distance and affected ranges, `--align-shift R` permits tier moves through distance R and `--align-loss L` limits intermediate loss and the loss of each action. `--nodes` limits visits per initial action and `--align-limit` caps the full search. The `--align-mode` flags still allow locking labels, locking aliases and excluding direct redirects. The solver independently verifies the winning program.

With the following settings, `7347543d` reaches the same `d521e42d` through three actions, a swap at instructions 5,231 and 5,233 and tier changes for SSA 5,744 and 5,746. On `a5d2ea64`, the same search changes 14 reads over [4387,4415), changes tiers for SSA 4,902 and 4,903, and reaches `3c60c3da`. Both tie at 61,572.

```sh
"$b" --parent a5d2ea64 --align 2 --axis 3 --align-gap 64 --align-range 64 \
  --align-chain 4 --align-loss 1 --align-shift 1 --align-mode 8 --nodes 96 \
  --align-limit 80000 --neutral \
  --expect 3c60c3da49efaa3cef12088ec55e36787bd03f98aa52df48923b2271c5425465
```

[Matched probes](chain.json) on 1,000 tied parents, a wider variant on 340 of them and a historical check on 1,600 parents between 61,573 and 61,590 gave no strict savings. On the first 1,000, depth four without tier changes never reached a feasible state from a positive starting action. Allowing one-tier shifts and nonpositive starts gave 213,045 feasible visits. The most permissive depth-six run reached its overall cap for each parent. These bounded probes leave wider exchanges open.

## Minimum variation of complementary prices

Given heights h at every lifetime endpoint, a tier-z assignment of r reads over [s,e) requires h[e] − h[s] ≤ (w − z)r. Tier w reverses this inequality. At a cut where z has spare room, height cannot rise. Where w has spare room, it cannot fall. Satisfying these constraints makes the prices complementary to the old assignment. Among such fields the solver minimizes the sum of absolute changes in height. A zero gap certifies only the old assignment against reallocating these two tiers on its fixed graph.

The [shared Rust solver](../../fragment/src/parity/marginal/circulation.rs) has two independent methods.

* Modes 7 and 8 use successive minimum cuts. Tight constraints restrict which heights can rise together. An unequal neighboring pair contributes a signed linear cost. An equal pair contributes one unit if separated by the proposed cut. The solver repeats strictly improving steps. Any cheaper feasible integral field would decompose into a sequence of nested one-step sets whose changes at the current field sum to at most the proposed change. Therefore a non-improving minimum cut certifies optimal variation.
* Modes 9 and 10 use minimum-cost circulation. Each constraint creates an arc whose cost is the allowed difference. Each neighboring pair adds one free unit in either direction. Saturating the negative reduced-cost arcs leaves only endpoint imbalances to repair. Blocking flow moves on zero-cost paths. Updating all heights by distances to the nearest deficit can open many paths in one pass.

Modes 7 and 9 constrain the price of one cut to at most w − z when the initialization meets this cap. Modes 8 and 10 omit that cap. Without a zero-gap starting field the solver keeps the best available ramp. The [pair profiles](smooth.json) include the number of cuts or circulation rounds. The shared Rust tests compare both methods with exhaustive enumeration on 512 small difference systems.

On `7347543d`, the capped circulation and the independent successive cuts gave the same minimum total variation on all seven pairs tested.

| Pair | Best of six ramps | Minimum with cap | Cut steps | Flow rounds |
|---|---:|---:|---:|---:|
| 1/2 | 2,920 | 2,121 | 55 | 4 |
| 1/3 | 1,112 | 840 | 33 | 6 |
| 2/3 | 545 | 424 | 19 | 5 |
| 3/4 | 1,121 | 323 | 11 | 5 |
| 4/5 | 146 | 48 | 3 | 3 |
| 5/6 | 1,389 | 46 | 3 | 3 |
| 9/10 | 6 | 6 | 0 | 0 |

Minimum variation does not guarantee a tighter bound for every edit. For example, on the same first five pairs of `7347543d`, mode 6 left 51 unresolved groups and mode 9 left 68. All three archived gains retained their exact child hashes under all four new modes.

The 118-seed [bulk packing comparison](trajectories.json) continued on `7347543d` with the same fragment settings. Mode 7 retained 51,416 of 61,950 selected edits after 819 complete assignments. Mode 9 retained 51,348 after 816. Mode 9 spent about 349 seconds on these walks, compared with about 606 for mode 7 and 345 for mode 6. All three tied at 61,572. The times are single-thread observations on a shared machine.

## Reusing prices for changed lifetimes

`--reflow 1` starts the [physical assignment](src/bin/bridges/reflow.rs) of a proposed schedule from the old complementary prices. Insertions and deletions remap the height samples to the new timeline. An interval from its birth to its last read earns the difference between the two tier charges. The idle paths at each cut use at most the free capacity of the pooled tiers. Saturating negative reduced-cost arcs and repairing the imbalance with the same transport algorithm as above gives the exact minimum weighted-read score on this graph.

`--reflow 2` also uses the returned complementary field when deciding which edits to drop in bulk packing. Both modes use `--ties` as a starting preference on zero-cost arcs. Final tie choices can differ from the original full assignment, which includes a secondary objective. The primary cost is tested by enumerating every physical assignment of 1,152 small interval systems and comparing five complete schedule pairs against the existing pooled solver. Three historical gains also reproduced the original hashes under mode 1.

The 93-seed [comparison](trajectories.json) on `a5d2ea64` used three groups of up to 212 edits per walk. Ordinary assignment retained 51,310 of 52,640 proposals, reflow mode 1 retained 51,311 of 52,642 and reflow mode 2 retained 49,310 of 53,347. Each arm tied at 61,572. The first proposed batch of each matched walk is the same. Later batches can differ because the secondary assignment affects the next graph.

## Compressing the price calculation

Modes 11 through 13 of `--smooth` keep only the endpoints of lifetimes in the two tiers. An interval between consecutive endpoints has constant occupancy. Identifying its endpoints is exact when both tiers have room. Otherwise its total allowed rise or fall scales with its length. Given the endpoint heights, monotone interpolation inside this interval minimizes variation. Modes 11, 12 and 13 place the steps late, evenly or early. All three reproduce the minimum variation from mode 9 on the [14 tested pair assignments](smooth.json). The heights at individual cuts can differ.

In the 118-seed comparison, using the fragment walk's own circulation prices on top of mode 9 still retained exactly 51,348 edits. The formation of the packed input precedes the walk. The change to the walk altered the final program digest and produced 225,202 focused solves. No strict saving occurred in this arm.

## Simultaneous disjoint tier pairs

Use `--costed --pool 1 2 --level 3 4 --level 5 6` for one layout with three independent pairs. Up to four additional pairs are allowed. Each duration in a pair consumes a pooled slot and pays the lower price of the two possible placements. The bound adds each pair's correction to the provisional total once. The [bulk solver](src/bin/bridges/prune.rs) then restores physical capacities independently in each disjoint pair and checks their joint score.

`--tighten K` solves [another transport problem](src/bin/bridges/tight_price.rs) on the proposed interval plus K−1 cuts on either side. An interval from s to e with r reads has relative fee H(e)−H(s)−(w−z)r for tiers z and w. H is the old cumulative price difference. The local solver can select different tiers for crossing intervals and leaves all exterior slack uncharged. Its minimum slack tightens the upper bound on the improvement. The final physical solve covers the full timeline, including the missing exterior.

[Fresh probes](trajectories.json) used 72 seeds per row on `7347543d`. Each walk ran three packing passes. The three pairs are 1/2, 3/4 and 5/6. The five pairs are 2/3, 4/5, 6/7, 8/9 and 10/11. Later proposal sets can differ once the first packed schedule changes. All arms tied at 61,572.

| Pairs | K | Layouts excluded / tested locally | Selected | Retained | Whole batch solves |
|---:|---:|---:|---:|---:|---:|
| 3 | 0 | – | 45,792 | 2,840 | 666 |
| 3 | 1 | 833,388 / 1,124,722 | 45,792 | 26,325 | 497 |
| 3 | 21 | 866,890 / 1,121,183 | 45,792 | 29,010 | 471 |
| 5 | 0 | – | 45,792 | 26,657 | 625 |
| 5 | 1 | 76,338 / 280,055 | 41,625 | 34,332 | 447 |
| 5 | 21 | 81,259 / 279,172 | 41,955 | 35,678 | 432 |

## Recovering rejected placements

`--feedback F` uses each failed local solve to impose another bound on [subsequent placements](src/bin/bridges/feedback.rs) of the same operations. A dual price field from the failed placement gives a fee for every possible internal choice. External charges are constant across these choices. Therefore the next placement must reduce that fee total by at least the deficit. The depth-first search retains earlier bounds and the capacity constraints. Each additional solve can suggest a different cut, up to F attempts. Falling short within the node budget leaves an unresolved proposal.
The 64-seed walk on `033c28f7` with tiers 1/3, 2/4, 5/7 and 6/8 selected 19,501 edits and retained 14,556 at F = 0. For F = 3, 24,445 rejected layouts recovered enough slack and 20,789 of 27,108 selected edits were retained. At F = 6 these numbers were 28,377 and 21,646 of 28,430. All three arms used 384 whole batch solves and tied at 61,572.

`--chase C` keeps a tie as fallback while separately requiring a gain of at least one read in C more separating steps. A surviving strict bound gets its own full physical solve up to `--loan-limit`. A strict candidate can therefore escape the ordinary bulk tie-breaking. The [receipts](bridges.json) include a six-order case with `--pool 4 5` on `29c2930b`. Without the chase this example offered just one neutral placement. Six extra steps permitted the original 61,572 schedule `96d936dc`. A wider set of four pooled pairs on that same example missed the saving in both arms. `--shorter` prioritizes copy deletions and discards neutral proposals that increase the number of copies.

On `05199748`, 52 matched seeds at C = 4 recovered 780 new strict bounds after 37,674 alternate layout tests. Whole assignments accepted none of the 3,066 strict attempts. With `--shorter` on, the three passes kept 17,569 of 24,667 proposals, compared with 17,554 of 24,481 at C = 0. No packed schedule changed the 2,507 copies. Without `--shorter`, C = 4 kept 17,608 of 24,805. All arms tied the weighted score.
## Reordering all uses of a shared copy

`--gather W` builds an [operation DAG](src/bin/bridges/gather.rs) for up to 64 consecutive operations around an alias and keeps W partial schedules at each depth. Products served by the same input and additions for the same outputs can move anywhere in the interval, subject to dependencies. A label records which operations ran, the occupied slots, live assignments and local read charges. States with the same completed operations and active assignment fingerprint coalesce. A heuristic adds the dual charge of each retired internal interval. Each surviving complete order goes to the ordinary slot solver and physical replay.

The bits of `--gather-mode` enable single deletion (1), pure movement (2), double deletion (4), unrestricted order for the remaining operations (8), physical slot estimates during pooled search (16) and arithmetic copies (32). `--gather-turn T` tries up to T reassociations of nested additions. `--gather-join` also combines rotations on disjoint pairs. The beam and the later node cap both limit coverage. A failed search leaves the true optimum unresolved.

### Two fewer copies at 61,572

Starting from [the 2,507-copy parent](../README.md#reproducing-two-shorter-schedules-at-61572), the beam removed a B[0,8] copy at operation 7,202 and moved operations across the interval [7,195, 7,259). This reduced the copy charge by one and the addition charge by two, offsetting three more weighted reads for products. The next search eliminated the A[10,0] copy at 7,188 in [7,184, 7,205). Copy and product charges changed by −4 and +4. The final 10,441 operations comprise 4,096 products, 3,840 additions and 2,505 copies.

The commands below read the two parents from the shared archive. They verify the full output hashes and the official score without submitting anything. The first uses six completed orders from 156,223 beam expansions. The second needs one order from 1,230 expansions. The corresponding [receipts](bridges.json) also include the original broad searches.

```sh
d=matmul/compounding16/migration/rent
cargo build --manifest-path "$d/Cargo.toml" --locked --release --bin bridges
bridges="$d/target/release/bridges"
"$bridges" --parent 051997489fb7274ac3107a6730bae1875264aaaadd1438dbbf1733e2463d55f4 \
  --min 31 --max 31 --axis 2 --low 2806 --high 2807 --nodes 48 \
  --seed 9030428 --gather 90 --gather-mode 9 --gather-pad 4 --gather-slots 3 --neutral \
  --pool 1 2 --costed --debt 1 --smooth 12 --reflow 1 \
  --expect 8e166bf02fd7c7c194c25eff84d9944f22fbfe828203a86a2d6330aa41220ef4
"$bridges" --parent 8e166bf02fd7c7c194c25eff84d9944f22fbfe828203a86a2d6330aa41220ef4 \
  --min 31 --max 31 --axis 1 --low 2802 --high 2803 --nodes 48 \
  --seed 9030428 --gather 18 --gather-mode 9 --gather-pad 4 --neutral \
  --pool 1 2 --level 3 4 --costed --debt 1 --smooth 12 --reflow 1 --gather-keep 1 \
  --expect c10b838882e0826a2bf1fd5d3317e349d035a57fdb07deca7bc583f022b29265
```

With only five orders the first replay missed the deletion. Both steps also missed it when the unchanged operations were forced to keep their relative order. The second edit alone on `05199748` missed. An alternative second edit on `8e166bf0` removed the A[10,1] copy by a different reassociation and gave the same 2,505 copies at `b74504e7`. Neither 2,505-copy variant admitted the other deletion in 84 further targeted tests.
### Sharing the other input

`--gather-share N` permits up to N extra copy placements per proposal. The new copy can move past unrelated operations while retaining two or three of the original operand reads. `--gather-reach R` limits the distance between products. The `--gather-channels` bits allow sharing the opposite input (1), redistributing the original input (2), triples as well as pairs (4), and requiring an insertion (8). Each proposal still pays for its new copy. See [the Rust implementation](src/bin/bridges/gather_share.rs).

In the positive control on `f975e0d3`, an extra copy inserted in [17,42) reduced 62,036 to 62,035 at `72d4d73d`. Restricting to `--low 10 --high 11 --gather 28 --gather-mode 2 --gather-share 5 --gather-channels 9 --nodes 112 --min 31 --max 31 --axis 3 --neutral` still found the same hash in four proposals. Disabling insertion or allowing it only for the original input tied. The control and the other short runs are in [bridges.json](bridges.json). [gather.json](gather.json) records five matched comparisons of 160 schedules at 61,572. The methods tried single and paired deletions, rotations of additions, pooling, and alternative insertions. None of those ten arms lowered the weighted score on this cohort.

For each matched arm, run the SQL in the archive and save its single-column result as newline-separated hashes. Use `bridges --batch FILE` with the recorded flags from the compounding directory. The cohort SHA-256 covers the ordered file with its trailing newline. The result digest is the SHA-256 of compact JSON lines `[.parent,.stats.gather,.stats.nodes,.sha]`. The five gather counters record eligible aliases, emitted graphs, beam expansions, completed sequences and priced proposals.
## Permuting whole groups with live tier assignments

[The subset search](src/bin/bridges/chunks.rs) treats each packet of operations as an ordered unit. A bit mask records which packets ran. At each step any remaining packet whose inputs are ready can run next, regardless of distance. The last user among the scheduled packets releases a value only when no remaining packet or later operation needs it. The resulting free slots and retirement times form the key for a bounded local assignment solve. Unchanged feasible layouts remain candidates.

* `--chunks K --chunk-size S --chunk-stride D` scans K consecutive groups of S products at every Dth product. K ranges from 2 to 14. D defaults to S. Each group can contain up to 64 operations. A packet may absorb up to `--chunk-debt D` extra weighted reads if another packet recovers them.
* The `--chunk-mode` bits keep leading copies with the preceding group (1), count instructions instead of products (2), jitter internal cuts (4), freeze internal tiers (8), prefer more travel on ties (16), preserve group order (32), randomize the crossing values (64), include the original copy graph when deleting (128), randomize deletion priority (256), and prefer reassigned additions and require them on neutral results (512).
* [Crossing values](src/bin/bridges/chunks_mobile.rs) may change tiers with `--chunk-slots T`. Up to `--chunk-cross B` eligible outputs of every packet can use any tier 1 through T. The default B is one. An output must start and finish in the window. The `--chunk-terms` mask selects copies (1), products (2) and additions (4). Three bits per crossing value suffice for T ≤ 7. Histories with identical live tiers and completed groups merge at the better score. The width cap is `--chunk-width W` per subset, default 64. Width and node caps can both discard useful paths.
* [Removing copies](src/bin/bridges/chunks_delete.rs) uses `--chunk-drop 1` for one, 2 for a pair or 3 for both. The solver tries up to `--chunk-pick P` graphs per window. It reroutes all reads through the original supplier and updates its final use and read count before scheduling. Two removed copies can lie on the same path.
* [Reassigning additions](src/bin/bridges/chunks_chain.rs) uses `--chunk-turn 1` when each packet adds a local product to an incoming sum. Mode 2 accepts a local partial sum as well. Mode 3 also considers incoming terms. The number of completed packets in a chain determines which accumulator the next packet reads and writes. The final consumer must wait for all the participating packets. This permits a reversal of whole product-and-add pairs that would otherwise introduce a cycle.
* [Recovery](src/bin/bridges/chunks_price.rs) uses `--chunk-rescue R --pool Z W` on complete windows of at most 64 operations. Mode 1 generates orders with physical capacities. Modes 2 and 3 merge each tier pair into its cheaper or dearer tier. The preliminary score can lose up to `--chunk-loss L` reads, default three. The complete order then goes through the shared pricing, physical assignment and verification. Preliminary gains under a merged capacity are estimates.

### A positive control for both the ordering and assignment

The fixed seed at 62,036 permits a one-read improvement by moving seven groups at [1962,1975) into the order 0,3,5,4,2,1,6. The two middle packets now add their products to different incoming sums. This uses 31 subset states, 83 attempted transitions and one complete physical assignment. The changed order alone ties. The same pooled assignment without the carry change also ties. The [four controls](bridges.json) are under `--low 783 --high 784`.

```sh
"$bridges" --parent f975e0d3ef376c5aa64fc362032da0a1f88f22a055e0c58c5fa1e4fe99f3aa26 \
  --low 783 --high 784 --chunks 7 --chunk-size 1 --chunk-mode 528 --chunk-turn 1 \
  --chunk-rescue 1 --pool 1 2 --neutral \
  --expect b8d818f2989335fda4bfac3c858bbb75596d850ff8025bf9ca35dbfe4ea613d3
```

[Matched scans](chunks.json) use the same cohort and result hashing as [the copy scans](#sharing-the-other-input), replacing `.stats.gather` with `.stats.chunks`. With 160 parents at 61,572, opening three tiers improved the count of equal-cost single deletions from 7,515 to 17,695 and double deletions from 1,680 to 2,905. These are counts of overlapping proposals. The 32-parent compact cohort started at 2,505 to 2,513 copies. Single deletion tied on seven parents. Pair deletion tied on none. The 2,505-copy parents remained at 2,505 in this experiment.

The base counters in order are windows, subset states, packet transitions, assignment cache misses, assignment solves, search nodes, exhausted node budgets, feasible transitions, reordered results, neutral changes, provisional improvements, crossing assignments tried, merged histories and histories dropped by the width limit. Deletion adds the number of proposed graphs and total copies removed in non-worsening proposals. Carry assignment then adds chains, participating operations, non-worsening changed chains counted by window, and operations reassigned. Recovery appends attempted and immediately accepted physical proposals. Bulk candidates are accounted for separately by the packing solver.
### Matching arbitrary partial sums across packets

`--chunk-inventory M` replaces fixed carry order with a [set of live terms](src/bin/bridges/chunks_inventory.rs) for each output. Each one-use arithmetic value enters the set at most once. A packet may withdraw any combination of terms with the right output identities. Withdrawals preserve the count of reads charged to each producer. No arithmetic value has two consumers. The dependency order therefore makes the terms disjoint, and the final symbolic checker separately verifies every contracted subset.

Each membership bit refers to a particular SSA value, so two live terms for the same output can still occupy different tiers. The DP merges histories only when their completed packets, inventory and active tier choices agree. It explores up to M withdrawal vectors per history and packet. The implementation allows 128 names in the window and 16 flexible reads in each packet. Groups outside those limits keep their original wiring.

`--chunk-local L` includes local products (1), local additions and arithmetic copies (2), or both (3). These terms can leave their original packet. Eligibility at each read checks the birth position. A temporary that is both born and consumed inside one packet pays its assigned tier and releases the slot before the next packet.

The [160-parent comparison](chunks.json) with groups of one product increased equal-cost changes from 142,036 to 202,009 by raising M from 1 to 24. With two-product groups the counts were 65,607 and 197,668. Several different input assignments can preserve the original product order. Each equal-cost result above counts one overlapping window. No improvement over 61,572 occurred in those scans. The optional inventory counters count the complete withdrawal vectors tried and the calls truncated by M.
### Changing terminal terms and pricing partial orders

[Terminal exchanges](src/bin/bridges/chunks_exits.rs) use `--chunk-exits E` with `--chunk-inventory M`. The two producers keep their opcodes but exchange their SSA identities. A term from inside the window takes the place of an exported term for the same output. Later reads keep their old names and tiers. Within the window the inventory must still supply every addition. A candidate may reorder both packets. The groups must be distinct and the exchanged terms must each have one reader. When just one term leaves for an output the solver excludes promoting a lone product.

E limits exchanges **tried separately** per starting graph. The priority favors shortening the costlier lifetime. The mode bits 128 and 256 also retain the unchanged graph and randomize exchange priorities. The three extra counters report proposed exchanges, attempted schedules and non-worsening preliminary scores.

[Incremental pricing](src/bin/bridges/chunks_rate.rs) uses `--chunk-price P` and `--chunk-rescue R`. The solver carries birth cuts for live terms and adds the dual cost of each interval when its last read is placed. Deleted copies collapse time. Surviving cuts inherit the old prices, including the old endpoint prices. P=1 ranks partial orders by nominal gain and breaks ties by projected gain. P=2 ranks projected gain first. P=3 ranks the sum of those two gains first. Histories with different birth times can still merge. These scores guide a bounded search. Only complete orders with verified physical assignments can produce an improvement. The final two counters count complete orders with a projection and those with a positive projection.

An independent Rust test reconstructs every charged lifetime in the complete candidate and checks the projection from the physical parent. It exercises seven configurations, including pooled tiers and deleted copies. In the 160-parent comparison, terminal exchanges gave 63,427 nominal ties under physical capacity. The cheap pooled model yielded 107,585 ties and 17 preliminary gains. All strict proposals failed physical recovery. With unchanged terminal terms and physical capacity, prioritizing the projection increased the positive projections from 66,254 to 115,690 in 218,240 completed orders. No verified improvement resulted in the [direct scans](chunks.json) or the [matched continuation trials](trajectories.json) on `7347543d` and `bbdbcfd1` (42 and 78 seeds respectively).

## Changing multiple reads per raw input

[Line search](src/bin/bridges/align_lines.rs) groups the old and new demands of each raw input before choosing any suppliers. Every alias must have an earlier definition. The solver computes its read count and last use over all its demands together. It can therefore see a retirement that takes two changes. Optional copy removal follows a chain of empty suppliers backward.

* `--align W --align-lines L` exchanges two k labels across L output lines. [Shape](src/bin/bridges/align_shapes.rs) 0 uses W or more outputs under a copy root in each line. The selected lines must have a common output coordinate and each line must offer both labels on the same support. Shape 1 also requires identical support across lines.
* `--align 1 --align-lines L --align-shape 2` exchanges both raw operands directly at L paired products along a single line. Shape 3 does this on a 2 by L rectangle. L ranges from 1 through 4. Axis 1 holds the row or row pair fixed. Axis 2 holds the column or column pair fixed. Axis 3 visits both and avoids the redundant transpose of a square.
* `--align-span R` caps the distance in product rank of each paired slot. Zero leaves distances unrestricted. `--align-gap D` permits extensions of old raw lifetimes up to D operations. The mode bits 1 and 16 require the old supplier and forbid extensions at products respectively.
* `--align-drop D` searches direct exchanges with at least one obsolete raw load. Up to D loads per logical input can disappear. Position and cost accounting use the original timeline. A removed load and its supplier read disappear together. No surviving interval starts or finishes there, so either neighboring cut has the same surviving occupants.
* `--align-pool Z W` permits assignment of every interval on that pair of tiers. The bound includes the duality gap and the changed cost of each interval. `--align-limit` bounds branch nodes per pattern and `--align-checks` bounds physical recoveries across the scan. The report counts node truncations in `lines.clipped` and recovery truncations in `pool.stopped`.

The [capacity calculation](src/bin/bridges/align_footprint.rs) partitions each tier at all possible lifetime changes. Only the smallest available capacity in each part can bind. Subtract the smallest load delta attainable by each remaining input separately in each part. That permits even mutually exclusive releases. Each actual supplier assignment now consumes a nonnegative amount of the remaining budget. A negative budget rules out that branch. A Rust test compares every accepted choice to enumeration on 128 small randomized systems.

### Complete two-output and square scans

The [28 untruncated scans](lines-exact.json) start from `7347543d` (2,614 copies) and `c10b8388` (2,505 copies), both at 61,572. Each tests every k pair with every pair of outputs sharing one coordinate (460,800 patterns) or every 2 by 2 square (1,728,000). These scans retain every copy and allow any earlier supplier of a required name. The seven assignments per parent and shape are fixed tiers and pairs 1↔2, 2↔3, 3↔4, 4↔5, 1↔3 and 2↔4. In all, 30,643,200 pattern trials counting repetitions across assignment regimes reached 1,700 physical solves and zero improvements. This excludes a strict gain under those restrictions. The full arithmetic schedule, copy sites, copy suppliers and unchanged product operands stay fixed.

```sh
"$bridges" --replay-lines
```

[Matched smaller scans](lines.json) cover 160 parents, with rank distance at most 24 and extensions at most 32 operations. Fixed-tier choices of up to four pairs along a line and two pairs per row of a rectangle produced no strict gain. Some pooled searches reached the 128-recovery cap. The digest of each scan is the SHA-256 of compact JSON lines emitted by `jq -cr '[.parent,.stats,.sha]'`.

### A six-product deletion control

Three rows in column 7 of the historical 62,036 parent can exchange k=8 and k=9. One raw load at operation 987 disappears. The provisional gain of four pays for six tier changes and the result ties at 62,036. The same interval at fixed tiers cannot remove a copy at that cost. Neither can any exchange of one or two of the three rows with the same tier freedom. The successful run takes ten branch nodes and one physical assignment.

```sh
"$bridges" --parent f975e0d3ef376c5aa64fc362032da0a1f88f22a055e0c58c5fa1e4fe99f3aa26 \
  --axis 2 --low 394 --high 400 --align 1 --align-lines 3 --align-shape 2 \
  --align-gap 96 --align-span 6 --align-pool 1 2 --smooth 12 --reflow 1 \
  --seed 9461121 --neutral --align-drop 1 --align-checks 256 \
  --expect cb75719339dff9eaaed823be2e4b9e6586483e72341d794456685c637624ba16
```

### Continuing a search from several changed lines

`--align-stage K` in the multi-read method packs up to K fixed-tier, equal-cost choices with disjoint raw identities before a packet or parity walk. It retains up to 16,384 candidate transpositions in one pass. Each addition must preserve the cumulative slot budget. The `--align-bias` bits favor changes to the chosen supplier (1) or its lifetime (2). The solver records and verifies the entire combined parent before continuing.

In [42 matched walks](trajectories.json) on `7347543d`, a 24-transposition prefix consisting of two outputs, four outputs in a rectangle, or individual outputs led to 80,553, 79,391 and 78,550 focused probes respectively. The same seeds without a prefix gave 79,677. None improved. The prefixes retimed raw lifetimes but happened to retain each paired read's original supplier throughout this cohort.

## Scheduling a whole line backward

[Reverse scheduling](src/bin/bridges/align_sweep.rs) chooses which of two k labels to consume at each of 32 products on one row or column. The later occurrence for each output fixes the earlier one. This permits any subset of the 16 output exchanges. The products keep their positions and output identities. The additions retain their order, inputs and prices.

[Timeline construction](src/bin/bridges/align_timeline.rs) distinguishes the two primary inputs of the chosen row or column from the 32 opposite inputs. It considers alternative earlier suppliers of both operands. Every opposite alias keeps its other readers. On a backward traversal its last immutable read or its birth gives a fixed prefix. The first mobile read beyond the prefix activates a suffix, which consumes one slot until the traversal reaches that prefix. A primary copy takes a label and tier from its first backward customer. All later customers in the traversal must agree.

Equal live suffix masks, copy labels and outstanding k exchanges have identical legal continuations. The dynamic program keeps the best cumulative weighted reads and then copy count for each such key. A remaining tie favors more exchanges and then more operand changes. A width limit retains the original path and the best other states by this ordering. The report counts unrepresentable domains (`sweep.omitted`), truncated domains (`sweep.trimmed`) and discarded states (`sweep.clipped`). A changed transition can delete a copy and put an equivalent optional load at the same effective position. `sweep.changed` counts changed scripts and may include those identities.

* Use `--align 1 --align-sweep M` with M=1 for fixed copy suppliers, 2 to reassign every primary copy's source, 3 to allow unused primary copies to disappear, and 4 to let such copies carry either primary label. A retained copy pays for a read of an earlier supplier and is available for other copies as well as products.
* `--align-flex Z` gives these mobile copies the choice of tiers 1 through Z and their old tier. `--align-insert Z` offers one new optional copy in those low tiers just before each selected product. The new copy may span up to `--align-distance D` original operations. Optional loads get separate cuts. Both sides inherit the original slot capacities.
* `--align-gap D` limits the extension beyond the original last use of an old supplier. `--align-span S` limits exchanges by product rank, where zero is unrestricted. Mode bits 1 and 4 pin the primary and opposite source respectively. Bit 2 prevents exchanges. `--align-row I` selects a single one-based row or column. `--pair K L` selects one pair of zero-based k labels.
* `--align-look 7` applies three necessary conditions. Check even the earlier occupancy required by the suffix, require a customer for a mandatory alias by its earliest possible use and reject a paired exchange if either end is impossible. The tests include small exhaustive comparisons with both look-ahead settings.

### Complete single-line experiments

[Replay records](bridges.json) include four bounded domains on both `c10b8388` and `7347543d`. Each covers all 3,840 line and k-pair choices with no omitted or truncated domain. All use mode 4 and allow both suppliers to change. Every run ties at 61,572. The results only cover the specified arithmetic schedule, fixed readers on the opposite axis and listed transfer options.

| Old extension | Exchange span | Old low-tier options | New tier options | New span | Peak states on compact parent | Peak on original |
|---:|---:|---|---|---:|---:|---:|
| 128 | any | fixed | none | — | 458,752 | 338,688 |
| 32 | any | 1, 2 | none | — | 101,328 | 101,328 |
| 16 | 16 | fixed | 1, 2 | 8 | 880,656 | 1,895,020 |
| 32 | 64 | 1, 2 | 1 | 16 | 373,392 | 373,392 |

On the 2,614-copy parent, the last run chooses row 4 and k labels 4 and 12, all zero-based. It removes ten loads, introduces four and changes one old tier. The products keep their labels. The resulting 2,608-copy program matches the primary score. None of the four runs saved a copy at 2,505 on the compact parent.

```sh
"$bridges" --parent 7347543d579d091cb0834bb1f659b3101aeeaae368fec9570a5ab262f5fc6fef \
  --axis 3 --align 1 --align-sweep 4 --align-width 1048576 --align-gap 32 \
  --align-span 64 --align-look 7 --align-flex 2 --align-insert 1 --align-distance 16 \
  --seed 9513821 --neutral --expect 8bed2f42d246609bedf17f6d689715f3a191bfffa5660987c0e539bcda540d5b
```

### Two lines sharing the opposite inputs

`--align-dual 1` selects two rows or two columns, a total of 64 products. Opposite aliases can lose two readers together. The scheduler finds the fixed prefix from the last three old reads. Each mobile copy remains on its original line. `--align-dual 2` also permits relabeling these copies across both lines. A load can now carry any of four names. `--align-other J` restricts the second one-based line index. Optional insertions are offered on the first line. The limit of 64 mobile copy identities per domain includes these optional offers.

[The width-96 comparison](bridges.json) attempted all 28,800 line-pair and k-pair domains on each of `7347543d` and `c10b8388`, with old lifetime extensions and k exchange spans at most 32. The four settings confined copies to their line, then permitted both lines, then added tiers 1 and 2 as choices, then added insertion on those tiers. All eight scans tied. The fourth setting skipped 192 domains and 16 domains respectively due to representation limits. Some layers reached the width limit in every setting.

### Local follow-ups on a line proposal

[Assembly](src/bin/bridges/align_bundle.rs) greedily keeps up to `--align-stage K` scripts with disjoint raw identities and changed sites. It rebuilds and checks the physical schedule after each addition. Fewer copies take priority. `--align-bias` can then favor k exchanges (1), insertion (2) or both (3). `--align-take M` samples M domains by seed before solving them. The 42-walk pair on `7347543d` reached 80,275 subsequent walk probes with optional insertions and 79,839 without. Both arms tied, as did [similar controls](trajectories.json) on the compact parents.

[Directed scheduling](src/bin/bridges/align_follow.rs) compares products by operand identity, tier, parent price, birth and retirement rank and read count. It prioritizes newly shared inputs within nine products and changed or expensive reads. Of up to `--align-probe P` probes on 6, 8, 10 or 12 products each, half are reserved for nonoverlapping neighborhoods. Probe mode also discards identity scripts during assembly.

`--align-order 0` keeps disjoint equal-cost repairs without increasing copies. Mode 1 also permits extra copies. Mode 2 requires a copy reduction on a tie. Mode 3 only seeks a strict score improvement. `--align-flow W` runs exact two-tier exchanges up to distance W. `--align-cycles R` repeats proposal and repair from the new schedule. On a winning path the archive captures the assembled line schedules, patched programs and any successful final assignment in chronological order.

The [matched walks](sweeps.json) use a shadow control (`--align-shadow`). The shadow draws the same first proposed schedule and plans the same windows, then solves those windows on the original schedule. Later states may differ and each arm plans from its own state. The first 64 paired runs from `c10b8388` made 81,564 and 81,408 actual solves. Both retained the 2,505-copy minimum observed here. On `7347543d`, allowing extra copies gave 2,526 versus 2,539 over 64 seeds at 61,572. On `ee0fead7`, two-line proposals reached 2,463 versus 2,464 over 42 seeds at 61,660. The SHA-256 digest in each row covers `jq -cr '[.seed,.parent,.copies,.score,.sha]'` on the round output.

## Combining line choices with packet order

Each [packet](src/bin/bridges/align_turn.rs) is a product and zero or more contiguous adds consuming the previous arithmetic result. `--align-turn R --align-run L` exchanges two equal-length packets of at most L instructions among the selected products. Their starting ranks differ by at most R. The variant `--align-rotate` tries both directions of three-packet cycles on distinct outputs. The original consumers follow the relocated values. All incoming partials must be available at the new times.

A moved arithmetic definition changes slot availability at its old and new birth cuts. Its incoming partials also retire at new cuts. The solver accumulates those differences in the compressed timeline used for the raw suffix masks. The k-pair scheduler then chooses sources and raw copy plans in that new order. A turn is mandatory on this path and can make every assignment infeasible. A null score means that the search retained no eligible move.

* By default arithmetic tiers travel with their packets. With `--align-end 1` the tiers remain at their original positions. For a two-packet exchange `--align-end Z` with Z from 2 through 7 additionally prices each terminal on its old tier or any tier up to Z. Intermediate arithmetic slots retain their tiers. The shifted consumption and changed prices of both terminal intervals are included.
* `--align-style` bits request a shared opposite coordinate (1), the same k (2), a packet containing at least one add (4), mixed k labels (8) or distinct opposite coordinates (16). `--align-places K` samples up to K legal placements per domain before trying terminal assignments. The domain also respects `--align-take`. The placement seed is independent of the k-exchange decision, permitting a matched control with exchanges disabled by `--align-mode 2`.
* The tests compare fixed-supplier turns with full physical reconstruction on both axes, including pair swaps, terminal price changes and cycles. Each returned result passes the symbolic and address checks and the official checker.

The [extra comparisons](turns.json) use `7347543d`, `c10b8388` and the separate 61,660 parent `ee0fead7`. They compare the same packet choices with k exchanges enabled and disabled. Counts include both arms and repeated placements with distinct terminal assignments.

| Choice | Attempted | Completed | Equal-cost changes | Domains skipped | Beam limits hit |
|---|---:|---:|---:|---:|---:|
| One line, terminal tiers through 2 | 709,608 | 75,242 | 14,468 | 0 | 38,200 |
| Two lines, terminal tiers through 2 | 416,306 | 19,089 | 4,349 | 1,186 | 18,812 |
| Three-packet cycles | 188,014 | 44,704 | 9,734 | 288 | 29,100 |

No strict gain appeared in these comparisons. The skipped counts are individual placements outside the representable state size. The width and sampling limits leave other orders and assignments open. Run the following in Bash after building `bridges` above to compare all 24 reports, including the null results.

```bash
set -euo pipefail
while IFS= read -r row; do
  read -ra flags <<< "$(jq -r .flags <<< "$row")"
  "$bridges" "${flags[@]}" | jq -ce --argjson row "$row" '
    {parent,initial,sha,score,pairs:.stats.pairs,ordered:.stats.ordered,
      tried:.stats.tried,sweep:.stats.sweep,turns:.stats.turns}
    | if . == ($row|del(.flags)) then [.parent,.score,.sha,.tried]
      else error("packet replay mismatch") end'
done < <(jq -c '.[]' "$d/turns.json")
```

### Historical adjacent-product control

On `aac67535` from the 62,700 branch, the broad trial yielded `1d1f676e` with 62,699 reads, two fewer copies and several unrelated raw changes. The smaller witness below needs just 180 transitions. Operations 7,197 and 7,198 use A(10,3) to update columns 13 and 12. Computing the column-12 product first allows the column-13 product to use tier 1 for its one-instruction lifetime. Its addition consumes it at operation 7,199. The other addition still runs at 7,206. The original supplier trees and all k labels stay fixed.

```sh
"$bridges" --parent aac6753503d971cc604c536b98404cea789be139d1f647150b520a456a3a4104 \
  --axis 1 --align 1 --align-row 11 --pair 3 7 --align-sweep 1 --align-width 1 \
  --align-gap 1 --align-mode 7 --align-turn 1 --align-look 7 --align-end 2 --neutral \
  --expect f4376652481c58e12247b54dca12461611ede80a4c11fb6474e5612d6e00987c
```

Changing the last tier option to 0 or 1 and omitting `--expect` leaves the exchange at 62,700. A zero extension budget rules out the move. This example tests packet order and terminal assignment. It supplies no evidence that a k exchange was necessary.

## Tier choices at a packet boundary

`--align-spare Z --align-room K` lets the [timeline solver](src/bin/bridges/align_timeline.rs) choose tiers for up to K arithmetic intervals alongside the raw supplier choices. Z ranges from 2 to 8. The default K is 6 and the maximum is 24. The priority is to cover deficits in the old allocation, followed by short intervals near the moved products. The solver selects at most one term per read instruction. Each selected interval keeps its old tier or takes any tier up to Z. The reverse search charges the chosen tier at the read and reserves the storage back to its birth.

By default these are single-use terms with stationary endpoints and old tier at most Z. `--align-carry 1` gives priority to the external terms consumed by moved additions, ending at their new consumers. Bit 2 includes each packet's terminal partial, starting at its new birth and ending at its old consumer. Use `--align-end 0` with that bit so the terminal does not get two charges. Both options permit old tiers above Z. Small exhaustive tests compare all four masks against reconstructed schedules and full lifetime checks.

The first twelve [comparisons](exterior.json) reuse the packet candidates from the first two rows in [turns.json](turns.json) with four available tiers and room for ten intervals. Each row aggregates the k-exchange and fixed-k arms on all three parents.

| Choice | Attempted | Completed | Equal-cost changes | Domains skipped | Beam limits hit |
|---|---:|---:|---:|---:|---:|
| One line | 709,608 | 100,609 | 15,319 | 0 | 50,397 |
| Two lines | 416,306 | 25,864 | 4,560 | 1,186 | 27,589 |

This raised completions from 94,331 to 126,473 and equal-cost changes from 18,817 to 19,879. No strict improvement appeared. Each terminal tier combination counts separately, so a placement can contribute several completions.

The next 24 runs use seed 9,869,203 and the same 11,617 candidate swaps per row across three parents and one or two active lines. The beam width was 64, Z was 3 and K was 8. Eight candidates per row exceeded the state representation.

| Mobile terms eligible for reassignment | Completed | Equal-cost changes | Beam limits hit |
|---|---:|---:|---:|
| None | 3,918 | 1,064 | 2,234 |
| Incoming | 4,114 | 1,071 | 2,659 |
| Outgoing | 4,282 | 1,070 | 2,865 |
| Both | 4,466 | 1,077 | 4,237 |

The final twelve runs allow both types with Z equal to 4, K equal to 10 and a beam of 96. They test 186,966 swaps, with 87,650 completions, 18,321 equal-cost changes, 198 skipped and 60,135 hitting the beam limit. The terminal assignments are now internal search choices. No result in either group beat its starting score.

### Small example on the independent schedule

Records 37–39 isolate a tie on `ee0fead7`. Two product/addition packets starting at 4,507 and 4,509 exchange places. Both use B(11,5), for rows 13 and 10. The stationary C(13,5) product at 4,511 moves from tier 1 to 2, allowing the new partial at 4,510 to use tier 1. This gives another legal program at 61,660. The same packet order also ties when the exterior choices are disabled.

```sh
"$bridges" --parent ee0fead7213895411663ffa3d38582b32ea52db6afe2c8c27b02203c211ebf95 \
  --axis 2 --align 1 --align-row 6 --pair 1 11 --align-sweep 1 --align-turn 1 \
  --align-run 2 --align-style 4 --align-mode 7 --align-gap 2 --align-look 7 \
  --align-width 2048 --neutral --align-end 2 --align-spare 2 --align-room 1 \
  --expect 02648adc3a072e70e4047b6729ffdc70cdefc5da1b7c73b88287d6148f1fbd33
```

All 51 entries can be replayed and compared in Bash.

```bash
set -euo pipefail
while IFS= read -r row; do
  read -ra flags <<< "$(jq -r .flags <<< "$row")"
  "$bridges" "${flags[@]}" | jq -ce --argjson row "$row" '
    {parent,initial,sha,score,pairs:.stats.pairs,ordered:.stats.ordered,
      tried:.stats.tried,sweep:.stats.sweep,turns:.stats.turns,exterior:.stats.move.exterior}
    | if . == ($row|del(.flags)) then [.parent,.score,.sha,.tried]
      else error("packet replay mismatch") end'
done < <(jq -c '.[]' "$d/exterior.json")
```
### Packet choices during a walk

The final four [trajectory controls](trajectories.json) visited the same 922 states from 42 seeds on `7347543d`. The ordinary follow-up walk solved 96,564 focused fragments in each arm. The packet scan saw 819,473 placement and terminal combinations with fixed k, variable k, or variable k plus three-tier exterior assignment. Transition counts were 371,029,327, 425,969,967 and 597,448,290 respectively. Moving the incoming and outgoing tier choices into the state gave 138,341 placements and 403,899,711 transitions. All four produced the same sequence of endpoint hashes at 61,572. The search spaces of the last two arms differ because the integrated option also changes how interior tiers travel.

The last four triples of [packed follow-ups](sweeps.json) instead install a compatible set of changes between walks. Each row uses fresh seeds, first with the complete four-tier packet solver, then with the old arithmetic tiers traveling with each packet, then with the complete arithmetic solver and no k substitutions. A moved packet can still change which raw label occurs at a given product index. The starting schedules and candidate seeds match across arms. Later choices can diverge.

| Parent | Seeds per arm | Completed targeted solves by arm | Minimum copies by arm |
|---|---:|---|---|
| `7347543d` | 48 | 36,757 / 36,774 / 36,750 | 2,552 / 2,563 / 2,582 |
| `ee0fead7` | 28 | 21,494 / 21,493 / 21,496 | 2,541 / 2,530 / 2,527 |
| `c10b8388` | 36 | 27,516 / 27,521 / 27,531 | 2,587 / 2,577 / 2,561 |
| `7347543d`, two lines and at least one add | 42 | 26,679 / 26,467 / 26,740 | 2,570 / 2,578 / 2,570 |

All tied their parents on weighted reads. The copy counts are the best endpoints in these walks. They can exceed the initial count, as on the compact parent. In the earlier three-packet trial with two active lines, no eligible script survived selection. That arm still ran 92,775 ordinary focused probes.
