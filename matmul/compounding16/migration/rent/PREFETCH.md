# Arbitrary copy times and packet movement

The `prefetch` Rust binary reconstructs local copy trees at every gap between operations. It can also change the order of arithmetic packets and the grouping of additions. Its first verified **61,565** result came from serializing two overlapping transfers in a proposed schedule whose nominal score was 61,566. A schedule with any unresolved capacity conflict has no verified score.

Run from `matmul/compounding16`. These commands use the archive in `work` or `SUTRO16_WORK` and the official checker. To read a local parent use `--ir FILE` in place of `--parent DIGEST`. Search and all experimental loops are Rust.

```sh
cargo build --manifest-path migration/rent/Cargo.toml --release --locked --bin prefetch
P=migration/rent/target/release/prefetch
R=packing/starts/92dbbedb.relaxed.json
"$P" --parent 92dbbedb --seed 10521541 --relaxed "$R" --resolve 12 \
  --expect ac5102741b7156772436aa791b391171d1dbc5301ef63b82c1cf095c92019c83
```

The independent Rust parser and symbolic checker, the physical address allocator and the official checker must all agree. `--output FILE` writes only after successful verification. `--submit` stores a verified improvement, or with `--keep` a new tie. With neither flag these commands do not publish anything.

## Serializing overlapping transfers

A `.relaxed.json` proposal contains `score`, ordered `ops` encoded as `[opcode,a,b]` with zero-based SSA operands, `tiers` for the 512 inputs followed by every result and `outputs` for the 256 final values. The supported opcodes are `copy`, `mul`, `add`. Capacities are recomputed from lifetimes and do not depend on diagnostic fields in the file. The proposed graph must pass symbolic verification. Each tier `z` from 1 to 31 holds `2z−1` values.

`--resolve N` groups nearby bad cuts. At each group it tries up to N candidate sets of mobile raw names per configuration. An eight-configuration search widens the radius from small windows to 26 operations, varies the permitted reordering, and allows transfers of up to three selected partial sums. It stops after repairing a group, recomputes all conflicts and visits the others in the new coordinates. Every accepted edit strictly lowers the total overdraw in slots summed over cuts. A stalled group does not block later groups. `--mode 8388608` completes every configured search for a group before choosing among repairs. `--debt D` allows the entire provisional program to cost at most D more than the starting proposal. Results are heuristic and may leave unresolved conflicts.

A result has `solved:true` only if all conflicts are gone. Otherwise `left` counts the unresolved cut and tier pairs, `mass` gives the summed overdraw and the result retains the starting verified parent's score and digest. `history` records attempted windows and the chosen edits. `--detail` includes local before and after operations. `--fixed` keeps the exact sequence of products and the output of each addition, permitting reassociation within one output. Add `--wired` to preserve the original arithmetic wiring as well. Each accepted edit checks the promised order. Omit `--resolve` for a single user-selected configuration, optionally repeated up to `--rounds N` while it continues to reduce conflicts.


### A one-slot conflict gives two verified records

The verified parent `92dbbedb237f6e2b` scored 61,567. The unrestricted transfer optimizer produced [a symbolic schedule](../../packing/starts/92dbbedb.relaxed.json) with score 61,566 and file digest `9b418230e5efde7b`. At zero-based cut 3,243 the tier 1 slot was needed by both a finished C[6,2] and an entering A[10,1]. At the preceding cut tier 17 still held the raw input, which prevented the opposite order of the transfers.

The repair rebuilt A[10,1] from logical input 161. It moved the C[10,2] packet before the end of C[6,2], consumed tier 17 early and wrote C[6,2] to tier 17 directly. It also reassociated C[5,2]. Inside the old half-open instruction interval [3,235, 3,251) the solver erased three copies, inserted two and saved one weighted read relative to the proposal. The 61,565 child has 4,096 products, 3,840 additions and 2,536 copies. On the first attempt 2,913 reverse states and 51,245 arcs sufficed. No class, state or memory caps were hit.

| Repair on the same proposal | Verified read score | Copies | Digest prefix |
|---|---:|---:|---|
| First working packet reorder, no partial transfers | 61,566 | 2,537 | `a39f74d908717ff4` |
| Arithmetic fixed, up to 12 root sets per profile | Unresolved | — | — |
| Same, budget one higher | 61,567 | 2,535 | `a623567210557423` |
| Fixed arithmetic and fixed reduction wiring | Unresolved | — | — |
| Same, budget one higher | 61,567 | 2,537 | `1bd32bac5722a548` |
| Packet movement and transfers | **61,565** | 2,536 | `ac5102741b715677` |

The early 61,566 and 61,565 discoveries are archive receipts 380210 and 380216. The following commands replay those results with explicit parameters. Replacing `--drift 6` in the second command with 0 left the conflict, 1 through 3 gave 61,566 and 4 or 5 gave 61,565. Replacing only `--relay 1` with `--relay 0` gave 61,566. Each of these comparisons fit inside the configured state limits.

```sh
"$P" --parent 92dbbedb --seed 10521541 --relaxed "$R" --symbols 161 \
  --span 8 --drift 4 --length 2 --movers 3 --tiers 5 --local 3 --dots 1 --relay 0 \
  --width 600 --paths 180 --limit 3500000 --trials 66 --mode 2097152 \
  --expect a39f74d908717ff446a0920099561618940129eb6f3f5078b824d987c950cd81
"$P" --parent 92dbbedb --seed 10521541 --relaxed "$R" --symbols 161 \
  --span 8 --drift 6 --length 2 --movers 3 --tiers 3 --local 4 --dots 3 --relay 1 \
  --width 350 --paths 120 --limit 3500000 --trials 66 --mode 2097152 \
  --expect ac5102741b7156772436aa791b391171d1dbc5301ef63b82c1cf095c92019c83
```

With `--resolve 12 --mode 8388608` the solver explored all 96 domains, completed 68 and chose the same winner. The two fixed-order controls explored 96 each without any trimming. Widening both to 528 attempts with `--resolve 66` also left the conflict. The flexible-reduction version trimmed 16 states in this wider test. These are restricted searches, so they cannot prove an optimum over all fixed-order assignments.

An independent [proposal from the layout worker](../../packing/starts/11cd415d.relaxed.json) had the same local conflict in another schedule. It yielded a second 61,565 endpoint in the same 2,913 states, receipt 382028.

```sh
"$P" --parent 11cd415d --seed 10521541 --relaxed packing/starts/11cd415d.relaxed.json \
  --resolve 12 --expect d7005d4fb0cac7b9f2dd89e69baec1a6030664c41fc9dd5ef5c872c959827684
```


## Searching packet order and copy positions

A raw name is a logical input. Raw IDs 0–255 encode A[row, k] as `16*row + k`. IDs 256–511 encode B[k, col] as `256 + 16*k + col`. An output ID is `16*row + col`. All product ranks, instruction indices and SSA IDs in this executable start at zero. SSA values 0–511 are the inputs and op i produces value 512+i. Cut i precedes op i. Ranges exclude the right endpoint.

1. Choose one or more mobile raw names. Erase their existing local copies and preserve the tiers owed to every exterior reader. Local consumers may read any available carrier with the correct name. A carrier needed by a fixed exterior reader remains available at its given tier.
2. Run a reverse search. A bit represents one obligation to provide a given raw name at a given tier. At every gap, a shortest-path search can replace a pending destination by any allowed source of that name. It pays the source tier. An already needed source pays once per actual copy and can serve more than one consumer. The simultaneous occupancy test also includes every unrelated live value.
3. Group consecutive operations of one output into packets of up to `--length L` operations. The state records the scheduled suffix as a subset of up to 64 packets. Try dependency-ready packets within `--drift K` positions of the old order. The search recomputes exterior occupancy at each step from the actual suffix. The middle of two exchange windows can remain a single longer packet.
4. Optionally select outputs and count their pending arithmetic terms by tier. The reverse search can postpone the choice of which partials to add. For the first `--relay R` selected outputs it may also pay to move pending terms between tiers at any gap. Every materialized partial is a distinct SSA value. Symbolic comparison against the full matrix product checks every term exactly once.
5. The primary objective is read cost. Equal-cost paths prefer fewer copies and then larger displacement. A bound ignores capacity and prices the cheapest required sources. `--paths` limits the number of suffix subsets in a layer, `--width` limits the states per subset and `--limit` caps the action store. The counters `skipped`, `clipped` and `limited` expose these three truncations. Zero counters concern only the specified packetization, options and selected names.

Use `--cuts LO HI --symbols LIST` for one hand-selected region. For an automatic scan use `--start A --stop B --stride D --span N --movers M` on product ranks. `--trials K` samples up to K proposals in a deterministic seed order. Set `--tiers Z` to allow raw destinations in 1 through Z in addition to original tiers. `--local Z` controls low-tier assignment of selected intermediate values. `--dots N` chooses outputs automatically and `--outputs LIST` names them explicitly.

`--reach D` extends the search for new copies by D instructions on both sides while preserving the exterior arithmetic order. `--launch Z` can change initial tiers of chosen raw names when the interval reaches the beginning of the program. `--dock Z` changes the tiers of selected outputs at the end. `--roots --chain` visits input names and carries forward a shorter valid result after each root. The default root horizon covers the whole schedule. `--seam LEFT RIGHT` preserves the internal order of an intermediate packet. `--floating` moves that packet and `--cross` demands a product crossing. `--apart D` finds paired windows automatically. `--branch D` targets raw names where a cheap copy and a more expensive earlier carrier are both used nearby.


### Changing one piece at a time

A local test on `29c2930b` reproduces a one-point improvement from 61,573 in 19,700 states. Its mobile input 335 is B[4,15]. With the same settings, selecting 0, 2 or 3 outputs, or disabling movement, tied the starting score. Selecting 4 outputs with input 36 or 37 also saved a point. This case does not require that particular B input.

```sh
"$P" --parent 29c2930b --cuts 9909 9937 --drift 8 --length 1 --tiers 2 --local 3 \
  --width 150 --paths 6000 --limit 900000 --symbols 335 --dots 4 \
  --expect 68ec263dc6b646c7ea9e453ad9d6ae3332745b4e489ed04e24c9ef41a6020fff
```

Moving the capture time alone can also reduce the number of copies. On the 61,572 parent `c10b8388`, moving A[12,9] into a cheap carrier much earlier removed two copies at equal score. The fixed-order subproblem `pcRWinD0` solved this with 296 reverse states. The resulting copy count fell from 2,505 to 2,503. A second pair of fixed-order input passes on `77b562e9` reached 2,500. An independent control lineage from `ee0fead7` ended with 2,457 copies on `99a6be82` at the higher score of 61,660.

```sh
"$P" --parent c10b8388 --cuts 4239 4241 --reach 60 --symbols 201 --drift 0 \
  --tiers 1 --local 0 --width 150 --paths 1 --mode 16 --length 1 --dots 0
```

### First-input forks

Parent `c54cd216` had score 61,568. The following search found `2f9d9181` with 61,567 reads and 2,618 copies, receipt 379295. The solver interchanges the original tiers of A[1,0] and A[1,1], moves the B[1,2] capture and reschedules an arithmetic packet across the middle block. This is a separate route to the 61,567 score. It uses no earlier assignment from another program.

```sh
"$P" --parent c54cd216 --seed 10477177 --cuts 70 85 --seam 74 79 --floating \
  --reach 84 --symbols 16,17,274 --outputs 18,23,50 --launch 4 --local 2 \
  --tiers 2 --length 1 --drift 9 --width 7000 --paths 1600 --limit 3500000 \
  --mode 2098176 --expect 2f9d9181ce60f0855f88aeeb39816cfb8b7b6c54a7504493b382f25cae5b3024
```

Cases `pcPaidF1` through `pcPaidF11` each lost the saving. In this configuration the gain survived shortening the reach from 84 to 81, but not to 80. It survived reducing the displacement bound from 9 to 7, but not to 6. The automatic two-candidate scan `pcBranchA0` recovered the same digest while considering the first 48 product ranks.

## Paying temporarily for different schedules

`--evict E` prevents captures within E product ranks of the old ones. `--link L` brings two nearby products sharing an input together. `--share Z` requires the same carrier at tier Z. `--escape K` tries up to K changed schedules per round. `--debt D` limits the temporary cost increase, `--risk R` sets a preferred increase and `--age A` limits the time spent outside the last paid schedule. `--repair N` probes changed regions with the fragment solver, `--beam B` controls each local solve, and `--settle W` permits another round of tier exchanges. `--shadow` does the corresponding repairs on the unedited schedule. The same seeds and budgets are used in each pair. The two trajectories can subsequently differ, so proposal and probe counts can diverge.

| Parent | Paired seeds | Debt proposals | Repaid | Repair probes, edited / shadow | Fewest copies, edited / shadow |
|---|---:|---:|---:|---:|---:|
| `7347543d` | 6 | 1,558 | 1,500 | 31,823 / 31,831 | 2,555 / 2,554 |
| `e9a470cd` | 9 | 1,804 | 1,556 | 22,192 / 22,134 | 2,507 / 2,507 |
| `899fe315` | 10 | 1,243 | 1,040 | 24,546 / 24,665 | 2,505 / 2,504 |
| `8463ad3f` | 13 | 1,512 | 1,231 | 31,232 / 31,647 | 2,502 / 2,503 |
| `4efc7120` | 11 | 2,015 | 1,747 | 29,003 / 28,989 | 2,501 / 2,500 |
| `ac510274` | 11 | 2,018 | 1,736 | 28,949 / 28,930 | 2,522 / 2,522 |

Neither arm improved the primary score in these cohorts. The best copy count sometimes favored the shadow. The 61,567 lineage nevertheless reached 2,504 copies at `fe816da5` by crossing separated packets. It used 95 steps with 348 crossing candidates and 662 crossing products in `pcBandsDebtD0`.

### Compact 61,565 schedules

The full raw pass `pcWinRootsA0` reduced `ac510274` from 2,536 to 2,514 copies. The following independently replayable lineage starts from the 2,526-copy schedule `ff46855d`. All rows retain 61,565, 4,096 products and 3,840 additions.

| Manifest case | Change | Digest prefix | Copies |
|---|---|---|---:|
| `pcWinRootsA1` | Two passes over all raw names | `8463ad3f` | 2,505 |
| `pcCompactA0` | Separated packet exchanges | `4efc7120` | 2,502 |
| `pcCompactB0` | Evictions and linked products | `d418f1ac` | 2,501 |
| `pcCompactC0` | Two raw passes | `d81a971b` | 2,500 |
| `pcCompactD0` | Exchange across up to 80 ranks | `b85e582e` | 2,498 |
| `pcCompactE0` | Two raw passes | `627a0fa2` | 2,497 |
| `pcCompactF0` | Exchange with extra transfer choices | `1490e5e1` | 2,496 |
| `pcCompactG0` | Linked products from `1490e5e1` | `ae2f933bdcf43064` | **2,495** |
| `pcCompactG1` | Alternative reach from `1490e5e1` | `964a26e9a77a716e` | **2,495** |

The two endpoints each require 10,431 operations. Both spend 19,385 reads on additions and 4,199 on final outputs. The first spends 19,971 on copies and 18,010 on multiplications. The other trades four copy reads for four multiplication reads. Reproduce either final step with the corresponding case.

```sh
"$P" --replay migration/rent/prefetch.json pcCompactG
```

## Borrow a slot, then repair

The next tests loosen capacity to generate candidate schedules. A solver may report attractive nominal cost, yet no usable schedule. Only a physical result is eligible for the archive.

* `--handoff R` looks for an input and a partial sum whose high-tier lifetimes overlap briefly. A paired tier flow optimizes the surrounding assignments.
* `--loan R Z W` finds residual paths transferring assignments between tiers Z and W with one temporary overdraw lasting at most R cuts. `--outer L` requires long-lived endpoints. `--neutral` permits a tie before repair. With `--resolve 1 --profiles 2`, the residual path trials in `pcLoanOuterB0`, `B4` and `B7` repaired 51, 50 and 4 proposals on tier pairs 3/4, 5/6 and 17/18 respectively. None reduced the read score.
* `--tour T --mix` carries repaired schedules into later rounds and revisits affected birth and retirement sites. In 11 paired 62-step walks from `ac510274`, the edited arm kept 1,193 of 3,233 proposed repairs. The shadow kept 1,286 of 2,600. Both arms tied the read score. Two further sets of 11 walks on `ae2f933b` and `964a26e9` also tied.
* `--permit R CERT` uses a MIP with the verified fixed-order capacity prices. It may change multiple tiers at once. `--loans K` allows K simultaneous loans and `--pin CUT Z` fixes the first. `--alternatives` excludes prior assignments, otherwise the exclusion applies to selected loan starts. `--project D` limits tier movement and `--nodes N` limits solver nodes. Lower bounds from a fixed order do not apply after changing that order.

The restricted MIP in `pcPermitD1` has 8,865 assignment offers, 459 possible loans and 18,799 capacity rows. It found a nominal 61,564 assignment changing 19 tiers. The only loan covered tier 7 at cuts [1774,1778). Excluding that loan made this particular restricted model infeasible. A second test `pcPermitK0` added tier 1 at [1786,1790) and found a nominal 61,563. Neither produced a strictly better physical program. A single tier correction recovers 61,565 from the first proposal by moving SSA 1948 from tier 7 to 8. This returns `9873165885e4dc3d`.

To reproduce that diagnostic only, write the unverified proposal to a separate file. Its SHA-256 starts with `d62fcd1f3a2ded3d`. The second command requests a verified tie.

```sh
C=migration/rent/fixtures/ac510274.json.gz
X=work/migration/ac510274.relaxed.json
mkdir -p work/migration
"$P" --parent ac510274 --seed 10791065 --permit 4 "$C" --floor 3 --ceiling 22 \
  --project 3 --slack 0 --outer 16 --broad 16 --resolve 4 --trials 6 --nodes 30 \
  --stride 1 --mode 4194304 --provisional "$X"
"$P" --parent ac510274 --seed 11054677 --inverse "$C" --relaxed "$X" \
  --pad 8 --horizon 40 --ceiling 12 --project 4 --nodes 30 --detail --keep
```

## Reassign exterior lifetimes after a packet change

With `--inverse CERT` the search first chooses a provisional order, then solves a separate allocation problem on the resulting graph. Each compressed fixture is checked against the parent digest. Its nonnegative prices charge only full capacities. The assigned tier must minimize read cost plus rent for every parent lifetime.

A lifetime born at s and consumed through cut e with r reads costs `z*r + F_z(e) - F_z(s)` on tier z, where F is cumulative rent. Summing the minimum for each lifetime and subtracting the total capacity rent gives a lower bound. After an edit, the search preserves prices in the unchanged prefix and suffix. A local linear program redistributes rent inside the changed interval with `--pad P` extra cuts, keeping each tier's total fixed. A positive bound on possible savings does not imply a feasible improvement.

The integral allocation stage removes individually unaffordable tier assignments. At a cut where leaving one slot idle costs more than the remaining budget, it requires full occupancy. It propagates forced tiers before building a compressed capacity model. `--ceiling Z` limits eligible old and new tiers, `--horizon H` limits eligibility to intervals touching the padded region within H cuts and `--project D` caps changes in tier number. Zero horizon or zero project removes that limit. The final placement and exact IR are checked independently.

* `--bank 2,3` offers a temporary slot on tiers 2 and 3 inside the local order search. `--charge LIST` subtracts slots. `--pulse L R` confines those changes to a range of product counts inside the core. `--slope N` and `--spill M` add weighted net rent and explicit penalties for overdraw to the order heuristic. Weight 32 corresponds to one unit of search cost. Twelve paired scans of 683 proposals each, with and without those penalties, priced 7,983 and 8,042 distinct orders. Their bounds admitted 426 and 440 strict attempts. Neither produced a strict win. The ties in `pcMarkB0` and `pcMarkB1` require two and three tier changes.
* `--join K --spread D` composes up to K pairs of disjoint SSA edits separated by at most D instructions. A value produced in one window and consumed in the other has a single lifetime across the gap. Prioritize shared values or use `--sensitive` to estimate how much a coupled tier change can save. In four sets of 400 pairs, the combined integer-rounded savings bound exceeded the sum of individual rounded bounds 17 times with shared values and 3 times on the random control. The sensitivity variant counted 144 of 1,200. None produced a strict improvement. The tie in `pcJoinC3` removed a copy.
* `--regroup K --surround L` can reassign same-output terms to later consumption slots. A minimum-cost matching supplies a lower bound and reduced costs for each assignment. A joint integer choice of term, tier and slot respects readiness and the exact number of reads at each deadline. `pcRegD3` exercises both reassociation and repricing. Eight scans on `ac510274` priced 3,522 orders with 795 promising bounds and no strict improvement.
* `--carriers K` selects K raw inputs touched by the edit. Alternatively `--roster ID,...` names them explicitly. A reverse flow graph for each name covers all 16 products and the existing copy sites. A state lists up to `--fanout B` simultaneous carrier tiers. A purchase can be skipped, or it can replace one pending destination with a source that is also needed later. The source tier is paid at every read. A unit flow chooses the whole path and is tied into all capacity rows. A small independent forward solver checks the reverse costs. Fanout counts all live copies including the initial value. For example, the `2f9d9181` case needs tiers 1, 2, 4 and 21 simultaneously for A[1,0] in one interval. A fanout bound of three excludes this assignment.
* `--gaps G --extend L` reserves optional, initially unpriced events every G instructions in the edited region with L more instructions on each side. Each reserved event has its own capacity cut. The integer solution pays for each selected copy and removes every unselected event before the IR is checked. An assignment's `created` list gives the zero-based insertion gap, input ID, source tier and new tier. The solver bounds this expanded model to 1,536 placeholders and uses a deterministic order within a shared gap. On the compact and original 61,565 parents, six scans each of existing copy sites priced 2,439 and 2,461 orders, respectively. Neither improved the score.

## Physical schedules from arithmetic hints

This section uses **one-based arithmetic ranks** because the input calendar omits all copies. A rank counts only additions and multiplications. `--swap A B` accepts a pair directly. `--calendar FILE` reads the same pairs from the `negative` array of the packing worker’s price scan. In a file scan, `--start`, `--stop` and `--stride` select records. The solver checks the parent SHA-256. A negative price is a search suggestion.

`--bundle K` expands a swap to rotations and packet exchanges around its seam. `--inventory` permits replacing a forward arithmetic dependency with an available term of the same output. After the edit, all original products, exactly one use of each reassigned term and the full result are checked by symbolic execution. The exterior assignment and raw trajectories use the same physical capacity model described above.

The 3,431 negative pairs from `work/calendar/scan4.json` on `ac510274` led to 8,691 distinct trials within their respective batches with `--bundle 1 --inventory`. An additional 338 orders were rejected before allocation. The fixed-supplier arm sent 498 orders to an infeasible MIP. With two mobile input trajectories, three simultaneous tiers and optional new captures at every local instruction, 4,119 reached the same status. No order in either arm improved the verified score. The prefilters and the subset of supplier choices limit this conclusion.

The most attractive hint, 3440/3441, exchanged one product and one addition. It tied at 61,565 with two shifted copies. A[14,10] moved from tier 1 to 12 before op 4543 and B[10,1] from tier 12 to 2 before op 4547. These edits yielded `5a360c5e97828b02`, receipt 390541. A matched trial without new capture locations also tied, `bc0aa06190ac0156`. The following replay keeps the original untrimmed carrier graph to reproduce the first witness. The normal presolver also removes routes that can no longer satisfy capacity along their full path.

```sh
"$P" --parent ac510274 --seed 11979317 --inverse "$C" --swap 3440 3441 \
  --pad 3 --ceiling 11 --project 3 --nodes 18 --tiers 3 --horizon 64 \
  --regroup 3 --surround 2 --carriers 2 --gaps 1 --fanout 3 --keep \
  --mode 34359738368 --expect 5a360c5e97828b02e6477fe578c9fe2e0545198e40e0879a9a78ea779363e79e
```

### Simultaneous orders in separate windows

With `--panels K --span S`, the rank pair anchors a physical window of S operations. Other disjoint windows are selected near births and last uses linked by crossing lifetimes, or supplied as zero-based op centers through `--anchors LIST`. `--apart D` requests a gap of at least D operations. The two anchor operations may keep their original order unless `--reverse` is specified. `--shifted N` requires changes in at least N windows.

The model chooses a permutation in each window and a single tier for each value across all windows. A producer must precede every actual consumer. A multi-reader value retires at the latest actual use. A continuous table with one-hot date and tier margins charges occupancy from definition through that retirement. `--drift K` bounds displacement in physical slots. Zero permits all positions in a window. `--fixed` preserves the order of arithmetic operations. `--nodes` and optional `--millis` limit each MIP separately. The solver runs with one thread and disables HiGHS presolve in this mode after a stalled run at 5237/5239. `pcCheckB6` exercises that case.

The first 300 hints generated 274 distinct pairs of windows at span 7 and displacement 3. With arithmetic fixed, 254 were infeasible and 20 were excluded by the lower bound. Freeing the order gave 253 infeasible, 2 excluded and 19 timed out. A larger run over all 3,431 hints used three windows each, minimum gap 50 and displacement 2. Out of 3,038 distinct models within batches, 2,931 were infeasible, one was excluded by its bound and 106 reached the time limit. No gain was found. Time-limited runs are descriptive only and are omitted from the exact digest replays.

`--redirect R` offers up to R changes of raw supplier, with no carrier in two handoffs. Both retirement dates follow the binary supplier choice. An unused old dependency is conditional, so a redirected product can move before its former supplier. `--reach D` limits how far a replacement carrier may be extended. A test independently enumerates every swap and every selected handoff over two small windows. It checks symbolic execution and actual capacity for each graph.

A tied example at arithmetic hint 5121/5123 changes two of three windows. The order in [6277,6284) moves the C[12,12] product and addition ahead of two copies of B[4,12]. The C[14,12] product at old op 6283 now reads the tier 1 alias SSA 6788 instead of the tier 2 alias SSA 6789. SSA 6791, formerly a tier 1 product, moves to tier 2. The second order change swaps ops 6808 and 6809. The 61,565 result is receipt 392031.

```sh
"$P" --parent ac510274 --seed 12173513 --inverse "$C" --swap 5121 5123 \
  --panels 3 --span 7 --drift 2 --horizon 8 --ceiling 7 --project 2 --nodes 12 \
  --keep --shifted 2 --mode 4947802324992 --apart 50 --redirect 6 --reach 80 \
  --expect bbe1164179e6c51205f3cc4c463fa9cdd94f1578a2e720e0dd43ac5a5ddcf39b
```

The corresponding strict control `pcCheckB1` is infeasible in this domain. `pcCheckB2` and `pcCheckB3` admit one point of intermediate debt and run the same focused probes around changed operations on the edited or shadow schedule. In these experiments the target is the parent score minus one plus `--debt D`. `--keep` adds one to that target. A repaired result must be at least as good as the original parent.

### Focused repairs after disjoint edits

`--repair N` probes up to N neighborhoods around the changed instructions and remote tier endpoints. `--settle W` then revisits the allocation. `--shadow` tests the corresponding neighborhoods on the original parent. `--redirect` and `--rebalance B` allow raw handoffs and exchanges of two single-reader terms of the same output, respectively. A shared binary exchange variable selects both new consumers and both retirement dates. Chronology is checked on every chosen edge. The exhaustive test covers these exchanges as well as raw handoffs.

For the first 360 hints, a one-point debt trial considered 331 models in each arm. The edited arm found 226 feasible assignments and used 4,031 focused probes. The shadow produced 229 and 4,085. The respective time limits were reached in 105 and 102 models, so only the submitted tasks were paired. Of 63 charged assignments in the edited arm, 62 recovered the parent score. A separate two-point test on later hints recovered all 116 charged assignments, including 46 that owed both points. None of these trajectories beat the parent.

### Reassigning two terms while changing orders

The first 800 hints gave 733 distinct models within their batches when both six handoffs and six pair exchanges were eligible. Of these, 550 were infeasible and 183 hit the time limit. Requiring a changed pair and allowing a tie in the first 600 hints gave 325 feasible schedules in 553 models. A separate set of 600 hints with a one-point allowance yielded 343 schedules in 526 models. The 7,461 follow-up probes recovered the parent score in 178 of the 180 charged schedules. None improved it.

In `pcCheckC0`, receipt 392839, the 61,565 schedule exchanges the readers of two C[9,5] terms. They are SSA 3000, the product with k=4, and SSA 2827, an older partial sum. It also reverses three pairs of neighboring instructions at zero-based positions 2339, 2344 and 2491. Requiring a strict saving made this model infeasible. A second matched example, `pcCheckC2` and `pcCheckC3`, uses a one-point repair in [8312,8341) after an exchange at a different location. The same probe on the unedited parent has zero saving.

```sh
"$P" --parent ac510274 --seed 12173513 --inverse "$C" --swap 1898 1900 \
  --panels 3 --span 7 --drift 2 --horizon 8 --ceiling 7 --project 2 --nodes 12 \
  --keep --shifted 2 --mode 18141941858304 --apart 50 --redirect 6 --reach 80 \
  --rebalance 6 --expect e61a661faab69ad03dbdeabda485b441bee38ac73dcce49e7a150c79b1c0d8cd
```

### Physical follow-up to a fractional one-point saving

[near18.json](fixtures/near18.json) lists 16 pairs selected by matching the stripped instruction positions in `work/calendar/near-all/0018/choices.json` against `work/calendar/scan4.json`. The rank pairs run from 3746 to 3763. The continuous model projected about one point of savings. It had 16 fractional variables.

* `pcCheckC5` retains the arithmetic dependencies. Nine of the 16 swaps admitted a topological order. All nine allocations were infeasible.
* `pcCheckC6` permits replacing forward edges from the same output's inventory. All 16 now reached integer allocation. Each model was infeasible for a strict saving. The search offers three simultaneous tiers per mobile input, two mobile inputs per trial and new captures at every local instruction.
* `pcCheckC7` gives up to three mobile inputs and four live tiers. It retains the dependencies, admitting nine orders and rejecting all nine placements.
* `pcCheckD0` and `pcCheckD1` mobilize A[15,12], A[15,13] and the four B inputs with k=12 or 13 and column 4 or 7. Both arms permit allocation changes through tier 16 and regroup up to five outputs. The second extends the horizon to 128 instructions and allows four live tiers per input. Each rejected all 16 swaps for a strict saving. A separate arm added A[14,12] and A[14,13] and unbounded the tier distance through tier 17, with the same result.
* `pcCheckC4` instead allows changes in two windows of width 12, forces the hint to reverse, and limits each movement to two instructions. These 16 models were infeasible as well.

Two packet searches using `--bundle 2` and `--bundle 3` reached 101 and 177 distinct assignments, respectively. Their bounds or propagation rejected 3 and 10 orders. The remaining 98 and 167 reached integer infeasibility. Six configurations incorporating manually selected birth and use sites in up to six separate windows produced 78 models. Of those, 51 were infeasible and 27 hit the time limit.

Four further configurations forced the reversal and allowed one point of debt, using windows of 9 to 13 physical instructions. Of 64 models, 25 were infeasible and 22 hit the time limit. Five solutions tied directly and twelve cost an extra point. The 995 follow-up probes recovered the parent score in all 17. In `pcCheckC8`, ranks 3760/3761 reverse and a local repair in [4925,4972) pays for the change. The same repair applied directly to the parent in `pcCheckC9` has no gain. These experiments leave the wider search open.

```sh
"$P" --parent ac510274 --seed 11979317 --inverse "$C" \
  --calendar migration/rent/fixtures/near18.json --stride 1 --inventory \
  --pad 3 --ceiling 11 --project 3 --nodes 32 --tiers 3 --horizon 64 \
  --regroup 3 --surround 2 --carriers 2 --gaps 1 --fanout 3 --mode 34359738368
```

### Independent companion swaps

`--partner C D` requires exchanging arithmetic ranks C and D as well as trying the given calendar swap or packet. The two ranges can interleave if the packet leaves both partner endpoints fixed. The implementation then applies both permutations at once. It checks topology, reassigns available terms when requested and solves for one physical allocation across the joint interval.

The only positive exchange weight of the first fractional result was 1/2 on ranks 3749 and 3752. Of 13 other disjoint hints, 12 admitted an order and no joint assignment tied. The [wider scan](fixtures/partners18.json) paired 3749/3752 with all 120 swaps of the remaining 16 ranks from 3743 through 3760. There were 43 accepted orders and 77 rejected before allocation. The 43 accepted orders all gave integer infeasibility for a strict saving with six mobile inputs. `pcPartnerA0` reproduces the hints and `pcPartnerB` and `pcPartnerC` cover the 120 second swaps.

A second fractional half-swap, ranks 7933/7934, occurred near the end of the schedule. The [endpoint hints](fixtures/near267.json) and [all independent companions](fixtures/partners267.json) test this case. In the 120-pair sweep, 36 admitted an order and none tied under the six-input model. Independently, the single swap was infeasible for a tie with eight mobile raw inputs, four live tiers per input, new capture options every instruction, a 520-instruction horizon and allocation changes through tier 22. For an extra point, `pcTailD2` found a physical schedule at 61,566. It raises the product for C[2,8] with k=0 from tier 1 to tier 2. `pcTailD3` allows two points and finds 61,567 with one fewer copy. The two dropped and recreated B captures in the first case occupy the same slots after unused placeholders are removed.

Six different order models found a 61,566 solution for this exchange with a one-point allowance. All six returned to the parent score after focused repairs. In `pcTailG0`, the product moves from SSA 10981 to SSA 10980. Repairing [10454,10472) saves exactly one point. In `pcTailG1` the same probe budget on the original schedule found no reduction.

```sh
"$P" --replay migration/rent/prefetch.json pcPartner
"$P" --replay migration/rent/prefetch.json pcTail
```

## Replays and limits

The [replay manifest](prefetch.json) records the exact parent and expected endpoint hashes, search flags, arithmetic counts where applicable, state counts, completion counts and truncation counters. Replays neither submit results nor modify the source schedules. These commands exercise the official checker again.

```sh
cargo test --manifest-path migration/rent/Cargo.toml --release --locked --bin prefetch
"$P" --replay migration/rent/prefetch.json pcResolveA
"$P" --replay migration/rent/prefetch.json pcCheck
"$P" --replay migration/rent/prefetch.json
```

Cases rely on the archive having the pinned parent programs. The manifests deliberately omit verbose diagnostic traces, provisional invalid programs and wall-time measurements. Use `--detail` on a direct command to inspect decisions. Search results concern the chosen parent, objective, order constraints, pricing and budget. A bound for fixed lifetimes certifies neither optimality over other graphs nor a matrix multiplication lower bound.

### Option bits used by these replays

Bits in `--mode` combine by addition. The table gives the values used in the replay examples or their matched controls.

| Value | Effect |
|---:|---|
| 2 | Allow both raw axes in automatic name selection |
| 16 | Check each completed local schedule |
| 1,024 | Extend selected arithmetic groups through the expanded range |
| 2,048 | Skip equal-score follow-up patches |
| 8,192 | Permit one additional raw transfer option in the follow-up search |
| 16,384 | Preserve exterior term bindings at the core interface |
| 32,768 | Carry equal-length ties in a raw pass |
| 65,536 | Suppress distant product crossings |
| 131,072 | Pair by output |
| 2,097,152 | Permit exterior terms and repricing of outgoing pairs |
| 4,194,304 | Inspect a provisional conflict before repair |
| 8,388,608 | Keep searching after the first successful result |
| 134,217,728 | Prefer larger assignment changes as a tiebreaker |
| 536,870,912 | Try paired orders only |
| 1,073,741,824 | Sample disjoint pairs without shared endpoints |
| 34,359,738,368 | Keep the original route graph without the additional saturation filter |
| 549,755,813,888 | Disable MIP symmetry detection and heuristic effort for disjoint orders |
| 4,398,046,511,104 | Require a changed supplier in a disjoint order solve |
| 17,592,186,044,416 | Require a changed pair of terms |
