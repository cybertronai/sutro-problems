# Packet migration for Sutro 16×16

This Rust worker moves complete multiplication and addition groups through a fixed mathematical matrix product. A trial starts from a verified archive parent, records its first changed schedule before refinement and compounds short changes to layout, storage and local ordering. The archive lane is `rust_migration`. Lower weighted reads are better.

The [prefetch experiments](rent/PREFETCH.md) reached **61,565** by changing arithmetic order at a one-slot transfer conflict. Further searches retained that read score with **2,495 copies**. The report includes commands for both verified results and matched fixed-order controls.

The separate [joint storage and ordering solver](rent/README.md) includes fixed-parent replays for the four-point arithmetic relay, the one-slot change that recovers a tie at 61,596 and the later 61,577 record `a62b7661`. Its `bridges` executable packs several hundred neutral changes before a parity walk and targeted local repairs.

## Replay

From the repository root, using the live archive or an archive rebuilt with the shared [restore command](../restore.py) and selected via `SUTRO16_WORK`, run

```sh
d=matmul/compounding16/migration
cargo test --release --locked --manifest-path "$d/Cargo.toml"
cargo build --release --locked --manifest-path "$d/Cargo.toml"
bin="$d/target/release/sutro-migration"
"$bin" --replay wins
"$bin" --replay lineage
"$bin" --replay copies
"$bin" --replay compression
"$bin" --replay transit
"$bin" --replay handoff
"$bin" --replay fork
"$bin" --replay controls 61612
"$bin" --replay onset 61612
"$bin" --replay fresh 61612
```

A score list restricts the wins, controls, onset and fresh modes. `--replay all` also runs the neutral ancestry, seed and copy comparisons when no scores are supplied. Replay reads full parent digests from [records.json](records.json), checks output with the official checker and never submits to the archive. The first mode checks proposal and endpoint SHA-256, branch counters and all positive local repair windows. Each `hit` stores the product count followed by lists of product rank, starting operation, exclusive ending operation, gain and solver seed. Overlapping positive windows need not all be accepted. Only the width is present if the gain came from a tier rotation (61,611) or packet placement (61,609). In the latter case, `record_sha` and `seq` identify the winning pre-refinement proposal and `sha` and `endpoint_seq` identify the equally priced walk endpoint.

To repeat one branch using the current leader, remove `--submit --brief` for a dry run. The default stride between branches is 23 and the pass stride is 65,537.

```sh
"$bin" --parent best --seed 5652707 --steps 8 --lines 0 \
  --gaps 64 --update 2 --gap-limit 46 \
  --groups 610 --pause 1 --obstacles 6 --left 8 --group-limit 25 \
  --targets 135 --rotate 20 --neutral --width 10 \
  --band 3300-4096 --boost 18 --beam 171 --delay 1 --submit --brief
```

## Native API

Add `sutro-migration = { path = "../migration" }` from a sibling crate. The library uses the same program type as `sutro16`. The calls below are single-threaded, use no archive and leave the parent unchanged.

```rust
let (child, counters) = sutro_migration::migrate(&parent, seed, 16)?;
let (mixed, _) = sutro_migration::migrate_with(
    &parent, seed, 30, sutro_migration::MIXED_OPTIONS
)?;
let (adaptive, _) = sutro_migration::migrate_with(
    &parent, seed, 32, sutro_migration::ADAPTIVE_OPTIONS
)?;
let (proposal, _) = sutro_migration::migrate_with(
    &parent, seed, 1, "--targets 0 --rotate 0"
)?;
```

The default settings reproduce 61,611 from parent `af9a477d21961ffd` with seed 9,133,677. This took 10 passes, 192,176 single-packet sequences, 460 single updates, 624 grouped rows, 2,272,728 DP states, 3,723 tier shifts and 1,350 fragment solves. The corresponding `Counters` fields are `steps`, `scans`, `stitched`, `bundled`, `tables`, `rotations` and `windows`. The string argument appends overrides to `DEFAULT_OPTIONS`. Begin it with `--bare` to replace the entire option set and start from regular CLI defaults. `MIXED_OPTIONS` includes that prefix and reproduces the walks from 61,610 to 61,609 and from 61,609 to 61,608. `ADAPTIVE_OPTIONS` reproduces 61,601 from `0faa6bc58648a380` with seed 13,334,505 and 32 passes. Consumers must verify final candidates through the archive before reporting a record.

## Search operators

* `--lines` assigns packet ownership across two to six rows or columns. At common contraction masks with exactly one partial per output, a permutation specifies which output a physical packet works on. Successive permutations reconnect incoming partials and raw aliases. The dynamic program prices permutation changes. `--retier 2` also adjusts partial tiers between their births and retirements. Setting `--lines 0` disables this stage.
* `--leaps` samples nonlocal positions, moves one to three products at once and uses the joint solver to rebuild the affected additions and input routes. It can cross dozens of operations, at a higher cost per attempt.
* `--gaps` scans every candidate insertion cut near a single complete update. The two-product version removes two multiplications and one or two additions. A prefix sweep prices input lifetimes and a suffix sweep prices outgoing lifetimes. Each product order is rebuilt with the cheapest feasible temporary tiers. `--fixed` freezes incoming and outgoing tiers. `--reroute` tests other available raw aliases, including the cost and lifetime of any deleted copy chain.
* `--groups` considers adjacent packets sharing two right inputs for one column. `--across` transposes the search to columns sharing two left inputs. A subset dynamic program chooses row order, product order and transfers between input copies. The key records completed rows, active relay tiers, any preserved exports and unfinished rows. `--pause` limits the number of temporary tiers tried at each interruption. `--pending` allows up to three unfinished rows. `--tree` enumerates local subtrees even if another partial of the same output remains live. `--internal` permits the input or output partial to be defined or consumed within the group. `--obstacles` lets other instructions interleave in their original relative order, respecting dependencies and last reads. `--left` reconnects aliases of the unshared operand. `--reserve` allows a temporary copy while retaining the original carrier.
* `--defer` allows both products of an unfinished row to remain live, postponing one or both additions. It can first merge the two products or add either to the incoming sum, then cross unrelated rows or fixed instructions before the last addition. In this mode `--pending` counts open products and `--bias 8` favors deferred additions when packing.
* `--flex` adds partial tier moves and swaps on both sides of a group. For two inputs alive at the same boundary, only the interval between their births needs checking for a swap. For outputs the analogous interval lies between retirements. `--ports` extends this search to the two shared relay inputs and exports, accounting for exterior reads. `--pack` uses weighted interval scheduling over the extended lifetimes of all candidate edits, subject to the group count limit and a zero spending budget. After maximizing the saving, `--bias -1` minimizes copies, `1` maximizes copies, `2` favors exterior exchanges and `3` favors longer fixed-instruction shifts.
* After maximizing the weighted saving, `--bias 4` maximizes vacancies ahead of multiplication instructions. `5` minimizes those vacancies and `6` maximizes the absolute change from each edit. A vacant slot at tiers one through five contributes 8, 5, 3, 2 and 1 respectively. The calculation uses product ranks at births and last uses, including exterior paths. A regression test compares the predicted change with a full scan of all 4,096 product boundaries.
* `--tiles N` selects packets with up to N strides between adjacent members. This mode freezes the copy instructions and tracks sets of product users for both operands. `--capture N` adds up to N alternatives for removing, retiering or bypassing an internal copy. `--duo N` tests up to N simultaneous copy changes on different raw inputs. Costs add, but the DP tests shared capacity jointly. This allows a move to a more expensive tier to free a cheaper slot for another operand. `--bias 7` favors such pairs when weighted savings tie. Several packets can use a common alias. The final consumer releases it once all moving and fixed uses finish.
* `--chain` lets a tile contain disjoint pairs from the same output reduction. It also samples two or three consecutive pairs directly. Their products may move ahead of earlier sums, but a mask prevents each sum from consuming an unfinished partial. `--bias 9` favors these links when packing.
* `--fork N` inserts a new tier-one copy before an existing copy in a tile and redirects selected products or another copy to it. The retained carrier keeps its exterior uses. The inserted parent can advance past up to three instructions when its source is available. The search considers at most N alternatives per tile, rechecks all lifetimes and adds one operation for each accepted fork. `--bias 10` prioritizes forks in equal-cost packings.
* `--relay N` tests up to N ways to split a partial sum entering or leaving a tile. An arriving partial can move to tier 1 or 2 early. A completed sum can instead wait there until a fixed copy transfers it to its original tier. Its row is still free to move. `--bias 12` favors such relays after maximizing the saving. Existing arithmetic copies serve as packet boundaries. Complete-line permutations skip the affected outputs and the optional joint `--leaps` search pauses on a program containing such copies.
* `--mix N` alternates three search modes across passes. In order they are the usual groups, tiles of stride up to N, and groups on the opposite axis. `--short` breaks ties in each dynamic programming state in favor of fewer copies made so far.
* `--slide N` tests additional fixed instruction orders by moving one instruction past independent neighbors. The DP remaps producer and last-use positions before each solve.
* `--shift N` moves a fixed addition alone or a fixed multiplication together with its next addition by up to 12 fixed operations. It permits shared inputs and rebuilds all dependencies and last-use cuts. In tile mode, the closest arithmetic to `--sites` is tried first. `--pivot N` favors edits moving a selected product and its first addition by N operations. Positive N favors later execution. Each `--sites` value here denotes the cut after that many products. The displacement is local to the rewritten interval. A higher weighted saving always wins. Neutral group edits with no selected operation moving in the requested direction are skipped.
* `--cross N` combines fixed arithmetic shifts and up to N of the tile alternatives produced by `--capture`, `--duo` or `--fork`. It rechecks fixed and moving users on the same input after both changes. `--bias 11` favors combined changes.
* `--swing N` tests N explicit instruction shifts after packet placement. It computes the changed lifetimes in the original value numbering, then repairs overloaded tiers by solving integral two-tier assignments in a padded time interval. Each backward interval edge buys placement in the higher tier. Forward edges carry the difference between the needed and actual number of such placements. The minimum-cost flow is exact for each pair. The search across pairs keeps only three continuations at each level, with at most `--swing-depth` levels. Longer intervals crossing the padded region are fixed.
* `--swing-mode 1` moves a multiplication together with its adjacent addition. Mode 2 moves the multiplication, mode 3 moves its first consumer, and mode 4 shifts a preceding input capture. Mode 0 tries the first three. `--swing-span` limits displacement in either direction and `--swing-pad` controls the allocation region. `--sites` and `--pivot` select ranks and a preferred signed movement. The result is checked against full weighted cost and physical storage before any local repair.
* `--swing-mode 5` deletes a copy and redirects its users to its source. Mode 6 replaces the copy with its source operation and rewrites intermediate reads. Mode 7 tries both directions. The eliminated version must fit inside the window. The surviving version may extend across either boundary. Use `--pin` and `--pin-flex` for these modes.
* `--swing-mode 8` optimizes the position of a raw copy alongside the products that use the two versions. Earlier local readers use its input and later readers use its output. Uses outside the window remain unchanged. Mode 9 forces a signed displacement and retains this change of readers.
* `--swing-pack` selects a maximum-saving collection of disjoint changes and maximizes their number in remaining ties. The protected region extends over all affected tier reassignments. A single temporarily expensive request can still be selected if no neutral or profitable change survives.
* Mode 10 freely reschedules a product neighborhood. `--pin-paths N` permits N exterior reallocations per region. The [shared residual search](../rust/src/flow/exterior.rs) examines a full region and two overlapping subregions. Disjoint pairs of tiers can contribute two paths at once. The scheduler chooses all assignments internal to the full region and checks the new load at every cut.
* Mode 11 rotates a pair of linked additions. Either of the initial summands can trade places with the later input. The scheduler rebuilds transitive dependencies before emitting either order.
* Modes 12–14 each insert an extra task. Mode 12 stages an arithmetic result briefly before the copy occupying its exterior tier. Mode 13 stages an outgoing raw input and permits its first consumers to read the temporary. Mode 14 inserts a copy of an incoming input and reassigns all later local readers. Every extra read is charged at the selected tier. A temporary copy must have a consumer.
* `--pin N` reschedules nearby operations at each forced shift. A beam of N dependency-closed subsets keeps one order per subset, penalizing capacity violations. A selected product pair must occupy its requested slots while other operations can move freely. `--pin-margin` adds context on each side up to a total of 32 operations. `--pin-exact` tests only the signed shift given by `--pivot`. Without pinning, the intervening operations retain their original order.
* `--pin-flex N` permits retiering values born and consumed entirely in the pinned region. Each cut tracks active placements as well as the scheduled subset. Births try up to N cheap tiers and the original tier when available. The score charges each value by its read count. In this mode every partial schedule must fit before the next operation.
* `--pin-feed N` tests N rebindings of a multiplication input to another copy of the same symbol. The new source may have been produced later in the old schedule. Both versions must retain demand, and the search rebuilds dependencies, last reads and the exact charge of the new source.
* `--pin-tail N` tests N exterior assignments when flexible pinned scheduling is enabled. Incoming or outgoing values may change to a vacant tier or swap with another boundary value or one spanning the entire window. The common overlap of a swap preserves both occupancy counts, and suffix tables check availability on the remaining exterior intervals.
* `--bypass N` moves a live-through value into a cheaper tier when every blocking cut is inside the rewritten frame. `--paths N` asks the shared exterior circulation solver for tier exchanges around N frames. The group DP pins the new boundary tiers and charges local uses exactly once.
* `--debt N` tests a single group change costing exactly N extra reads. `--halo N` raises sampling weight on windows near the affected products. With `--carry N` the changed region receives up to N extra rounds of tier rotations and local repairs. Further placements pause while the score exceeds the budget. A checkpoint restores the previous schedule on timeout or at the end of a branch. Without carry, an over-budget pass immediately returns to the previous endpoint.
* `--rotate` calls the shared tier allocator. `--targets` calls the fragment solver on selected windows and applies compatible improvements. `--neutral` admits equal-score schedules between passes. `--band` increases sampling weight near a range of product ranks. `--cluster N` confines packet selection to N successive product ranks for a branch. The search explored broad draws and also focused near recurrent improvements around products 1,160–1,249, 2,846–2,945 and 3,988–3,996. It stops a branch when the score beats its original parent.
* `--pulse N` performs packet placement on the first pass and once every N passes thereafter. Other passes run just tier rotations and local repairs. Mixed packet modes advance once per placement.
* `--sites 1122,1284,1363,1554` raises the sampling weight of windows containing one of those product ranks. With `--cluster` the placement region is centered near one selected site. The example uses cuts where the relaxed storage optimizer assigned fractional timings to additions on program `2bd33bb8`.
* `--joint` uses the fragment solver’s lower bound on tier-one input and partial-sum competition. `--edges` includes input copies at a fragment boundary even if the matching products are outside. `--timing N` frees the export timing of up to N input symbols. `--partials N` permits independent additions from up to N output groups.
* `--compress 1` prioritizes windows near relay copies. Removing a copy saves a read of the source and reprices every affected use. A count of full source-tier slots along the extended lifetime penalizes likely conflicts. `--compress 2` also updates an eight-product history of copy reductions, alternative schedules found and attempted repairs, decaying older observations by a factor of three quarters per pass. `--feedback N` draws an N-product neighborhood for the next packet pass using that history. `--probe N` reranks a shortlist of up to N times as many windows by the gap above the joint lower bound. That estimate never rejects a repair.
* For `--focus 10` through `16` the walk attributes tier changes to windows. Product ranks at births and last uses give intervals of eligible starts, and a difference table sums the contributions in linear time. A regression test compares every score with direct scans of up to 24 products.
* `--focus 14` favors overlapping runs where one input can serve three or more products and the opposite input can serve at least two. `15` emphasizes repeated expensive reads and split aliases, and `16` also prioritizes the last two products of a reduction. `--feedback` can use these scores to guide the next packet region.
* `--sum-relays N` permits up to N independent partial-sum transfers during local fragment repair. `--raw-relays N` does the same for input symbols. `--pool-outputs` lets final sums with a common retirement time exchange tiers. These are fragment options. The packet solver's `--relay` introduces arithmetic copies before that repair.
* `--contract 1` deletes an input copy when extending its source is feasible. `2` also tries changing the tier of the merged value. `3` can shift a value spanning all conflicting cuts into a freed tier. `4` also tries contracting that value together with another copy into the freed tier. Up to two extra reads for one contraction may be offset by the simultaneous change. The sweep orders feasible edits by saving, copy reduction and seeded ties. It checks every affected lifetime and accepts a disjoint set of variables with no net cost increase. Contraction runs before tier rotation, including on passes between packet placements.
* `--contract 5` runs the single-displacement sweep followed by two-tier residual path search with 28 extra cuts on each side. `6` searches those paths first with 76 extra cuts, then runs the single-displacement sweep. If either old tier can contain the merged value by accepting one extra interval of demand, a path through free slots and movable live ranges can offset that interval. Both modes cap the interval and the relaxation work, then recheck the complete occupancy of all moves together.
* `--trim` drops neutral local patches that increase the number of copies. Each patch preserves arithmetic counts, so the displacement of an unchanged multiplication between patches gives the cumulative change in copy count. Adjacent patches without such a separator are treated together. A check confirms the same weighted saving after pruning.
* `--lean` chooses an exact maximum-saving subset of disjoint local patches, then minimizes copy count and favors more neutral edits in remaining ties. It supersedes `--trim` when both are given. It optimizes over the patches actually found by the beam search.

All stages use Rust. The archive checks complete proposals using its official and independent interpreters. The solver also checks single-use partials, A-then-B operand order, live tier capacity and emitted score changes. An exploratory alias rewrite had reversed two operands, which the official checker rejected at archive attempt 105969. The corrected replay passed at attempt 106500. A regression test covers operand order.

## Where the three reads after 61,610 were saved

`"$bin" --replay lineage` needs only the stored parent beginning with `4ec216a3` in the archive. It builds all later parents in memory and checks all ten hashes in [lineage.json](lineage.json) against the official checker. The parent came from the shared `rust_migrate_split` lane.

| Endpoint | Weighted reads | Copies | What changed |
| --- | ---: | ---: | --- |
| `4ec216a3` | 61,610 | 2,585 | Starting program |
| `519d770b` | 61,610 | 2,576 | First packet placement only, seed 11,432,159 |
| `e7d3588a` | 61,610 | 2,574 | First packet placement only, seed 11,333,010 |
| `906e22a2` | 61,610 | 2,508 | Thirty passes including shorter neutral repairs |
| `e5472b33` | 61,609 | 2,506 | Pass eight, tile placement before rotation and repair |
| `71d6ec36` | 61,609 | 2,506 | Same pass after rotation and repair |
| `4aa0ee28` | 61,608 | 2,503 | Twenty-eight more passes, final nine-product repair |
| `3fccb124` | 61,607 | 2,487 | Pass 95 of a copy-count control with no packet placement |

The tile improvement rearranged three rows within operations [2925, 2943), covering product ranks [1165, 1172). The number of operations in that interval stayed at 18. The next weighted improvement came at product rank 1,239. Both of these same-seed walks tied their parents when all packet placement was disabled. The two isolated final actions also tied those parents. The replay of the tile pass worked only after the seventh repair. The final nine-product repair was already possible after the second rotation.

On the `906e22a2` parent, 19 of 42 fresh packet-enabled walks improved. Fifteen of the 19 wins came directly from grouped placement. Eleven of 42 no-placement controls improved. One control with seed 1,821,593 reached 61,608 directly in six passes by repairing two disjoint windows at product ranks 1,163 and 1,239. On the `71d6ec36` parent, 3 of 42 full walks and 2 of 42 no-placement controls improved.

The 61,607 gain came from a control using deep tier rotations and local repairs with `--trim`. On pass 95, two overlapping six-product windows starting at ranks 1,003 and 1,004 saved one read each in isolation. Only one could be applied. Repeating the 95-pass budget with 42 fresh seeds produced three wins with mixed packet placement and one without.

### Direct follow-up at 61,606

A separate tree optimization reached `1b7f595a` with 61,606. Restricting motion to ranks [1312, 1415) and sampling repairs there reached 61,604 at `2bd33bb8`. Three overlapping ten-product windows at ranks 1,366, 1,367 and 1,371 each offered two reads. The isolated window below reaches 61,604 directly at `c2ff18ce`. Among 42 fresh matched seeds the same 40 won with and without packet placement.

```sh
"$bin" --parent 1b7f595a54904d59 --seed 12333125 --lines 0 \
  --targets 1 --window 1366 --width 10 --draw 776315441 --delay 1 \
  --beam 265 --neutral --pressure 65 --joint --edges --timing 2 \
  --expect c2ff18ce649e0889a7f8f6841d0a141035e0c85b77e0275a37703d3eba6a72f6
```

### Adaptive placement at 61,601

The `0faa6bc5` parent scored 61,602 with 2,520 copies. The adaptive walk reached `57f02c9c` with 61,601 and 2,491 copies. It tested 34,102 single-packet sequences, moved 145 individual packets, placed 575 rows of grouped packets, expanded 779,514 group DP states, made 11,127 tier shifts and solved 3,840 local windows. The following command reproduces that endpoint without adding it to the archive.

```sh
"$bin" --parent 0faa6bc58648a380 --seed 13334505 --steps 32 \
  --lines 0 --gaps 64 --update 2 --gap-limit 46 \
  --groups 480 --pause 2 --pending 2 --maxrows 3 --obstacles 46 \
  --capture 6 --duo 6 --left 8 --pack --tree --internal --mix 2 \
  --short --bias -1 --group-limit 96 --targets 120 --rotate 20 \
  --neutral --beam 201 --focus 11 --delay 1 --lean --chain \
  --sites 1122,1284,1363,1554 --boost 125 --compress 2 --feedback 112 \
  --probe 2 --bypass 4 --flex 2 --ports --pulse 2 \
  --joint --edges --timing 1 --partials 1 \
  --expect 57f02c9cc8d0d0b7dce09664d297b030829706bf25ddca689e5e18a2027f80e1
```

The first placement covered 202 rows globally. Later placements were limited to 112-product bands, all of which missed the final winning window. Pass 32 ran only rotation and local repair. Its nine-product window from rank 1,229 covered operations [3088, 3112). That pass accepted 48 disjoint local patches, increasing copy count by one overall while saving one weighted read. The isolated final window on the parent and the same-seed walk without either placement stage both tied the parent. Of 34 single-setting controls, only `--fixed` also won, reproducing the same SHA. Changing `--chain` changed the tile candidates, although this particular walk used no linked pair in its selected edits. The 42 fresh matched seeds yielded 0 wins with packet placement and 0 without.

The isolated final window first succeeded after pass 30 repair. After pass 32 rotation the pre-repair program was `6cdd40a3`. Applying that window alone yielded `9ce03c98` with 61,601. The old copy path for B[1,4] used tiers 16 → 2 → 5. The replacement made a tier-1 copy and forked it to tiers 2 and 5. Both paths cost 18 copy reads. Moving the row-9 product ahead of the A[7,1] pair let that product read B[1,4] from tier 1. The other price changes canceled out. Matrix and operation indices here are zero-based.

### Direct packet replay of the same saving

`"$bin" --replay fork` reconstructs the complete prefix and checks [six independent packet passes](fork.json) on the frozen pre-repair program. Seed 14,501,722 selects rank band [1220, 1248) and moves at most one pair of two-product updates. With `--fork 16`, the packet solver alone reached 61,601 after 30,407 DP states. The corresponding pass without fork insertion reached 61,602 after 4,933 states. Both disabled local beam repairs and tier rotations. The packet result `e3fde4f8` creates the tier-5 child before the tier-2 child and uses a different product order for B[0,4], giving a distinct schedule at the same score. The operator was designed after observing this example. Recovery on the frozen prefix is a regression check.
## Neutral placement feeding the 61,596 handoff

The partial-copy parent `7ab9b527` came from `rust_relay_paths` at 61,597. A single pass accepted 46 individual packet moves after 21,384 scans and selected 72 grouped edits covering 184 rows. Five additions were deferred. The new `6c34f231` schedule still cost 61,597 and still contained 2,492 copies. It entered the archive before local repair as proposal 153034. The separate `rust_handoff` search subsequently reached 61,596 on `43cb9b9b` from this proposal. Its later changes account for the saving.

```sh
"$bin" --parent 7ab9b527 --seed 16931998 --steps 1 --lines 0 \
  --gaps 64 --update 2 --gap-limit 46 --groups 480 --pause 2 --pending 2 \
  --maxrows 3 --obstacles 46 --left 8 --pack --tree --internal --short \
  --group-limit 72 --defer --expect 6c34f231
"$bin" --replay handoff
```

[handoff.json](handoff.json) includes the one-pass reconstruction and five controls. Removing either placement stage, turning off deferred sums, using only one pending row or omitting interval packing changed the digest but kept the same weighted cost. These one-pass comparisons do not measure subsequent recovery by other workers.

The replay also checks three intentionally more expensive shifts on the same parent. A multiplication and its adjacent addition moved together. At product rank 3,548 a shift of three operations later raised cost by three before local repair. At 69 a shift of four later cost two. At 1,363 a shift of four earlier cost four. In all three samples local repair recovered 61,597. The replay verifies the initial placement and the repaired endpoint with the official checker.

A wider scan forced adjacent pairs to move by one through five or seven operations in either direction. A beam of 26 with three cheap tier choices and six surrounding operations per side tried 36,397 requests. It found 35,230 feasible schedules, 3,830 of them neutral, and no direct saving. This is a bounded search. The positive-three part of the scan is included in the replay.

## Rescheduling copy users

The parent `43cb9b9b` scores 61,596 with 2,598 copies. After four passes with seed 19,111,722, all of these searches still scored 61,596. The table counts remaining copy instructions. The compact [receipts](transit.json) include exact digests and per-pass counts of attempted variants, visited scheduling transitions, feasible variants, applied changes and rerouted reads. The replay verifies every complete result.

| Four-pass search | Copies |
| --- | ---: |
| Fixed order and source tier | 2,580 |
| Fixed order and one displacement | 2,493 |
| Fixed order and wider two-tier paths | 2,492 |
| Reschedule after eliminating only the later version | 2,534 |
| Reschedule after eliminating only the earlier version | 2,514 |
| Try both directions, one change per pass | 2,594 |
| Both directions, disjoint packing, beam 16 | 2,490 |
| Add the fixed-order path search after each pass | 2,490 |
| Both directions, beam 64, two exterior alternatives | 2,489 |

The beam of 16 accepted 102, 3, 3 and 0 changes. The final row removed 99 and 10 copies on the first two passes. Both results tie the weighted objective, which is the metric used for records. The following commands reproduce the smaller beam and the whole comparison.

```sh
"$bin" --parent 43cb9b9b --seed 19111722 --steps 4 --lines 0 \
    --swing 4096 --swing-mode 7 --swing-pack --pin 16 --pin-flex 3 \
    --pin-margin 4 --expect 8853d0d5
"$bin" --replay transit
```

A separate pass at seed 19,411,722 moved relay boundaries without deleting copies. The beam of 16 chose 481 disjoint local changes, including 28 rebindings between input versions. Requiring a signed displacement left 190 disjoint changes and six rebindings. Both still scored 61,596.

For a separate insertion test on this same parent, the beam of 32 used six operations of context on each side. Staging outgoing raw values added 30 copies while redirecting 40 reads. Adding copies of incoming values added 60 copies and redirected 123 reads. Both were neutral. Inserting a short-lived accumulator was more difficult. None of the 2,595 tested arithmetic births saved or tied with those settings.

The same beam of 64 compressed the following later schedules. In each row the weighted score stayed unchanged. The [joint model](rent/README.md) also tests optional raw and arithmetic transfers, switches between reduction paths and orderings, and a common-raw insertion search.

| Score | Parent | Original copies | Compressed digest | Remaining copies |
|---:|---|---:|---|---:|
| 61,595 | `c3ab28c0` | 2,587 | `4a7d8eb7` | 2,498 |
| 61,594 | `6397a401` | 2,577 | `b18dd2f5` | 2,500 |
| 61,594 | `acf5c415` | 2,597 | `7aef99c0` | 2,504 |
| 61,593 | `dffce53d` | 2,579 | `7cc3dacd` | 2,502 |
| 61,592 | `7a8f1b8c` | 2,612 | `a079cce8` | 2,502 |
| 61,591 | `6bbb7492` | 2,557 | `14efda4d` | 2,498 |
| 61,590 | `c2264d6d` | 2,596 | `52f04537` | 2,499 |
| 61,589 | `854b63b8` | 2,594 | `b1c0cc23` | 2,503 |
| 61,587 | `d685c8f9` | 2,612 | `32d64405` | 2,505 |
| 61,586 | `2260e97c` | 2,562 | `29f015b6` | 2,504 |
| 61,585 | `0976f03f` | 2,591 | `6e1c97fe` | 2,507 |
| 61,583 | `2ea083f0` | 2,585 | `32054d44` | 2,509 |
| 61,582 | `9a6891e7` | 2,576 | `ac5dce3f` | 2,518 |
| 61,580 | `dc0c2f19` | 2,622 | `3c83d229` | 2,516 |
| 61,579 | `689b10c5` | 2,634 | `c53ca360` | 2,519 |
| 61,579 | `a40ebd50` | 2,585 | `4d59b9c0` | 2,517 |
| 61,578 | `ec4941bf` | 2,559 | `d9f8ef03` | 2,511 |
| 61,578 | `fc8e38b2` | 2,543 | `0a167c50` | 2,511 |
| 61,577 | `a62b7661` | 2,565 | `833d0eba` | 2,513 |
| 61,576 | `ef617f63` | 2,558 | `9204c0e6` | 2,509 |
| 61,576 | `bd63131b` | 2,554 | `16cba3e6` | 2,509 |
| 61,575 | `a15dd83b` | 2,592 | `f84bc0e7` | 2,519 |
| 61,575 | `4798efa7` | 2,590 | `fd31f8c5` | 2,519 |
| 61,575 | `ec6bc28e` | 2,631 | `f3b498ca` | 2,521 |
| 61,575 | `e97b69f5` | 2,630 | `1c1d58ac` | 2,521 |
| 61,574 | `ace7498f` | 2,652 | `6d40d295` | 2,532 |
| 61,574 | `a4e75342` | 2,668 | `3c0a389e` | 2,532 |
| 61,574 | `a0524e9f` | 2,665 | `ff877d72` | 2,523 |
| 61,574 | `3aa7275b` | 2,665 | `d4b6d307` | 2,523 |
| 61,574 | `a9cc8674` | 2,665 | `d983272f` | 2,523 |
| 61,574 | `430c7c59` | 2,513 | `430c7c59` | 2,513 |
| 61,573 | `ec6f72ad` | 2,628 | `3eb27c31` | 2,519 |
| 61,572 | `7347543d` | 2,614 | `bee0027b` | 2,518 |
| 61,572 | `0ecd6d72` | 2,609 | `39888845` | 2,521 |
| 61,572 | `85d7db2f` | 2,609 | `21a1b0b5` | 2,521 |
## Reproducing two shorter schedules at 61,572

The first command removes a copy at product rank 1,212 and gives 2,510 copies. The second removes six at ranks 572, 1,939, 543, 2,886, 3,008 and 1,212 and gives 2,507 copies. Ranks here identify the next multiplication in the parent and start at one. Both results keep 4,096 multiplications and 3,840 additions. The [full replay](transit.json) includes three more passes in each run, all without further changes. These shorter commands keep the first pass, compare its full SHA-256 and run the official checker.

```sh
"$bin" --parent 033c28f78bb722d6bfde769e7eda48a6d1fad0fbecd5cf7267793d0ea9ecd303 \
  --seed 28432040 --steps 1 --lines 0 --gaps 0 --update 2 --gap-limit 46 --groups 0 \
  --swing 4096 --swing-pack --swing-mode 7 --pin 64 --pin-flex 3 --pin-tail 2 \
  --pin-margin 7 --targets 0 --rotate 0 --neutral --beam 201 --delay 1 \
  --expect 9b452701e358ef1d70c789776b7a36c46f79113e57356cde00e6932e588e8010
"$bin" --parent c53768dca1013ab8af50391a46a3e95b52a40402b2a807e7276d68c16ea2b76c \
  --seed 28432541 --steps 1 --lines 0 --gaps 0 --update 2 --gap-limit 46 --groups 0 \
  --swing 4096 --swing-pack --swing-mode 7 --pin 64 --pin-flex 3 --pin-tail 2 \
  --pin-margin 7 --targets 0 --rotate 0 --neutral --beam 201 --delay 1 \
  --expect 051997489fb7274ac3107a6730bae1875264aaaadd1438dbbf1733e2463d55f4
```

Two further local deletions reduced `05199748` to 2,505 copies at the same score. The [group search replay](rent/README.md#two-fewer-copies-at-61572) checks both steps and records which experiments lost the saving.
## One-pass comparisons

`"$bin" --replay cohorts` replays [these controls](cohorts.json) with only the included 62,036 seed. To isolate the comparison, set `SUTRO16_WORK` to an empty directory first. The archive imports that seed automatically. Each row uses seed 65,123 with no rotations or local repair.

| Group search | Reads |
| --- | ---: |
| Complete rows, fixed instruction positions | 62,036 |
| One unfinished row, one temporary tier | 62,035 |
| Interleave up to six fixed instructions | 62,036 |
| Combine these two changes | 62,031 |
| Try two temporary tiers | 62,023 |
| Two unfinished rows, up to three rows, weighted packing | 62,006 |
| Two unfinished rows, up to six rows, weighted packing | 62,001 |
| Raise the edit limit from 32 to 4,096 | 62,000 |
| Also enumerate subtrees, interior dependencies and left aliases, interleaving up to 12 fixed instructions | 61,999 |

The final configuration solves 21,036,018 DP states. A different configuration using three unfinished rows also reaches 61,999. These figures measure progress from the original seed. On the stronger 61,612 parent, the 62,000 configuration by itself only tied the parent.

## Copy counts and weighted reads

[Twelve matched runs](copy_counts.json) use a 96-pass budget and seed 11,231,722 on each parent. Each cell reports the final number of copy operations. The full walk uses packet moves, tier rotations, neutral local repair and `--trim`. Each arm removes one component or keeps the full walk. `"$bin" --replay copies` checks the hashes, weighted scores, counts and search counters.

| Walk | d301dc60, 2,585 initial copies | fde313a3, 2,518 initial copies | 4aa0ee28, 2,503 initial copies |
| --- | ---: | ---: | ---: |
| No packet moves | 2,496 | 2,488 | 2,487 |
| Full walk | 2,502 | 2,487 | 2,492 |
| No local repair | 2,514 | 2,497 | 2,499 |
| No pruning of longer repairs | 2,553 | 2,552 | 2,555 |

The first two parents and all eight of their endpoints scored 61,610. The third parent scored 61,608. The no-packet arm beat it on pass 95 and stopped early with 61,607. The remaining three arms tied it. Copy count is secondary to weighted reads. No program execution times were measured.
## Further compression at tied scores

`"$bin" --replay compression` checks [additional controls](compression.json). The first two columns of results below come from two separate 96-pass walks with seed 13,431,722. The initial schedules score 61,603 and 61,602 respectively. All twelve walks tied their parent on weighted reads.

| Walk | Copies from `ad1960ff`, initially 2,533 | Copies from `f8504973`, initially 2,573 |
| --- | ---: | ---: |
| Mixed packets with deferred sums, chains and exact interval packing | 2,504 | 2,502 |
| Replace exact packing with `--trim` | 2,505 | 2,503 |
| Disable both interval packing and pruning | 2,565 | 2,552 |
| Disable both chaining and deferred sums | 2,504 | 2,503 |
| Disable packet placement | 2,511 | 2,518 |
| Use adaptive compression, feedback, probing and every other placement pass | 2,517 | 2,526 |

Exact packing saved one operation relative to pruning on each of these two walks. The choice of neutral moves changes subsequent search states, so individual passes and longer walks can rank the options differently.

### Direct relay contractions

A separate one-pass experiment with seed 13,631,722 disabled all packet motion, rotations and local repairs. Each entry counts deleted copies. Every resulting program tied its parent's weighted cost.

| Contraction | `2bd33bb8` | `ad1960ff` | `f8504973` |
| --- | ---: | ---: | ---: |
| Fixed source tier | 0 | 5 | 13 |
| Any merged tier | 3 | 32 | 50 |
| Permit one displaced value | 3 | 36 | 66 |
| Also permit paired contractions | 3 | 36 | 66 |
| Single displacement followed by two-tier paths | 3 | 36 | 70 |
| Wider two-tier paths first, then single displacement | 3 | 36 | 72 |

The single-displacement and paired options produced identical endpoints in each case. At `f8504973` the solver initially found 72 individually feasible choices with at most one displaced value. They competed for variables and capacity. The 66 accepted contractions moved 18 additional variables and left 2,507 copies.

The wider path search on `f8504973` accepted 21 contractions with 22 tier shifts before the direct sweep. Both stages together left 2,501 copies at 61,602. This compares to 2,502 after 96 passes in the separate mixed walk above.
## Controls

[Surveys](surveys.json) summarize earlier experiments. Static, dynamic and identity assignment each improved 8 of 8 branches from 62,036 after local repairs, each reaching 62,012. All three had zero wins across 86 matched branches per arm from 61,649. A later dynamic search tested 581,760 windows in 480 branches from 61,646 and saw no wins. On a fixed 61,646 parent, two-product relocation accepted 3,318 moves across 46 branches and single-product relocation accepted 9,428. Both arms had zero wins. A separate distant relocation sweep moved packets by up to 41 operations. Survey digests hash UTF-8 TSV rows of parent, seed, starting score, final score, endpoint hash and window count sorted by seed. The `best` pool changes over time. Only fixed-parent surveys are deterministic.

In [records.json](records.json), controls reuse each record's parent, seed and successful pass count. Each control omits the named component, except `none` removes both single-gap and grouped placement, `singles` places one product, `fixed` freezes single-gap boundary tiers, `strict` removes neutral local edits and reduces solver jitter and `direct` runs the final improving window, tier rotation or placement pass alone on the parent. For 61,607 the winning branch was the no-placement arm. Its `placement` control adds back mixed packet placement. Its first placement hash equals the parent and has no separate archive receipt. `deep` removes the higher-tier rotations. `--replay onset` tries the same action after every placement, rotation and repair to locate the first prefix where it improves the score.

Fresh pairs use identical parent hashes, pass budgets and fresh seeds with and without packet placement. The first record has 96 pairs and each later record has 42. `wins_at` lists zero-based branch indices for paired comparison. A fresh digest hashes UTF-8 TSV rows of parent, seed, starting score, final score, endpoint hash, sequence scans, single-packet moves, tier shifts and repair windows, with a trailing newline per row. The same-seed records were selected for success and the fresh pairs still use record-producing parents. These checks measure reproducibility and sensitivity. They do not establish an average benefit across unrelated schedules.

The 20 records in the packet search reached 61,601 at the last recorded step. Other lanes contributed interleaved improvements. Among the records from packet-enabled walks, the no-placement control also improved on 4 of those same seeds, and the isolated final action worked directly from the parent in 4 cases. Over 894 fresh seed pairs, 136 full walks and 132 no-placement walks beat their parent. Both arms improved in 82 pairs. Placement alone succeeded in 54, the control alone in 50 and neither in 708.
