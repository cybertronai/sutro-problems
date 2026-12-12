# What changed in Sutro 16×16

**61,565 weighted reads** for the [verified program](results/leader.ir). This saves **471** (0.759%) against the [62,036 program recovered on server-sm120](seeds/best_62036.json), and **1,461** (2.318%) against the [63,026 entry in upstream main](https://github.com/cybertronai/sutro-problems/blob/main/matmul/README.md#1616-record-history) checked on 12 December 2026. Smaller scores are better. The result is local. No submission was sent upstream.

| Read cost | 62,036 | 61,565 | Change |
| --- | ---: | ---: | ---: |
| Input and partial-sum copies | 20,224 | 20,050 | −174 |
| Multiplication operands | 18,650 | 17,950 | −700 |
| Addition operands | 18,990 | 19,350 | +360 |
| Reading the result | 4,172 | 4,215 | +43 |
| **Total** | **62,036** | **61,565** | **−471** |

Both programs multiply 4,096 pairs and perform 3,840 additions. The copy count goes from 2,565 to 2,536 and the largest address from 634 to 630. The biggest change is where multiplication gets its inputs. Making those reads cheaper was worth paying more for some additions. Another [program at the same score](http://100.120.137.42:8766/ir/ae2f933bdcf430646c2c9b19e9b4257f54601780a1edc8d44c3881b8b07ac39d.ir) uses 2,495 copies.

The [scorer](../matmul.py) charges each read of a positive address `a` by `ceil(sqrt(a))`, including the final 256 outputs. This gives tier `z` exactly `2z−1` addresses. The score is a property of the instruction stream. It does not measure execution time on a GPU.

- The original file was `/home/mnau/Projects/sutro-problems/superopt_16x16/archive/records/best_62036.ir` on `mnau@server-sm120`. Its SHA-256 is `f975e0d3ef376c5aa64fc362032da0a1f88f22a055e0c58c5fa1e4fe99f3aa26`. An earlier local checkout stopped at 62,697. Numbers such as 62,006 in optimization logs were not verified program scores.
- The 61,565 program has SHA-256 `ac5102741b7156772436aa791b391171d1dbc5301ef63b82c1cf095c92019c83`. [The history](results/summary.json) records the first program to achieve each score, the saved body count, the evaluation counts and the hashes of the checkpoint parts. The dashboard can move ahead while an export is being checked.
- Run `make -C matmul/compounding16 score` to check both programs with the official and independent symbolic interpreters. Run `make -C matmul/compounding16 proof` for an exact lower bound on the stated choices. See the [build and replay guide](README.md) for a full audit.

## How the search works

The controller follows the archive-based approach in [Qu et al., CompoundingKernel, sections 3.1–3.4](https://arxiv.org/pdf/2611.19230). Eight agents contributed directions across several waves. In each wave the controller selected parents and directions, compared the resulting programs, isolated successful changes and assigned further work. Separate native workers kept expanding archived programs while the agents developed the operators.

1. Choose a verified program, an independent design or a set of donors. The default Rust policy samples record holders, recent ties and occasionally programs a little above the best. Controlled trials fix the parent and seed in advance.
2. Propose a program and run explicit follow-up repairs. The [driver](lab/src/main.rs) records each submitted step. It can change storage, regroup terms, move input copies, exchange product labels, or combine verified pieces. [Program joins](rust/src/bin/stitch.rs) require compatible live values at each cut. The [donor solver](packing/src/bin/fuse/main.rs) can instead align two or more schedules and select compatible definitions and uses.
3. Reconstruct physical addresses. Verify polynomial identities and score the emitted text. The [Rust archive writer](rust/src/archive.rs) sends each previously unseen file to a separate [external checker](checker.py) before accepting it. Repeated hashes reuse the earlier verified result with a native score check. A losing program can be a future parent. A solver estimate never becomes a record.
4. Save the verified program, primary parent, donor choices, score, settings and outcome. The complete live archive is local. The portable snapshot contains all evaluation receipts and a selection of program bodies, including answers, replay dependencies and multi-parent joins. Restoring it checks the included bodies and reconstructs the recorded combinations.

There are two important differences from the paper's setting. The main branch used the recovered program as a warm start. Also, the objective here is exact and deterministic. The speed measurements below describe the search implementation.

## Where the savings came from

| Program | Change worth replaying |
| --- | --- |
| 61,831 | An improved program included pieces from higher-cost descendants. Three compatible source programs at 61,835, 61,836 and 61,833 contributed five sections. |
| 61,723 | A joint search saved one point after accepting 426 equal-cost changes. A [reduced replay](joint/witness.json) kept four edits. Among their 16 ordered subsets, only all four reproduced the gain in that replay. Other subsets of the original 426 remain possible. |
| 61,631 | From 61,638, pricing 26,951 alternative input-copy times selected 1,260. A joint solve saved seven points. The integer proof rules out 61,630 for that set. |
| 61,604 | A proof about a different, restricted problem suggested looking near product 1,363. A ten-product repair on the 61,606 branch saved two points. |
| 61,597 | From 61,601, moving the first two terms of C[11,6] after product 1,363 cost five points in copies. It saved one in additions and eight in output reads. [The physical program](packing/transfers/cases.json) uses tier 1 before the move and tier 8 afterward. |
| 61,596 | A neutral change to the input schedule opened a cheaper assignment between tiers 12 and 13. Revisiting those tiers alone on the preceding programs did not save the point. |
| 61,577 | A [migration search](migration/rent/README.md) combined equal-cost input moves with a storage exchange between tiers 4 and 5 near operation 7,920. |
| 61,576 | A second pass over intermediate programs found a one-point improvement that the original walk missed. |
| 61,575 | A repair near the beginning of the program saved one point after a sequence of changes to input sharing and storage. |
| 61,574 | Pricing the use of scarce slots and keeping several local proposals enabled a cheaper route for B[5,14]. |
| 61,573 | Rechecking an intermediate schedule before the next storage assignment removed a copy of B[10,1]. |
| 61,572 | Rearranging 10 products late in the schedule saved 11 in multiply reads at the cost of 8 in copies and 2 in addition reads. |
| 61,568 | Replacing the available copy times with [arbitrary branching and timing](#arbitrary-copy-times-for-every-input) saved four points and proved the minimum for that arithmetic order. |
| 61,567 | A repair before reassigning storage on the fourth pass changed 15 arithmetic positions near the beginning. It saved one point on addition reads. |
| 61,566 | A reverse search reloaded A[10,1] before finishing C[6,2], resolving a conflict for the only tier-1 slot. |
| 61,565 | Writing the final sum directly to the vacated tier-17 slot saved one more point. |

Product and instruction ranks in this report start at one. Matrix coordinates start at zero. Rust interval endpoints in the saved experiments are zero-based and half-open.

## From 61,568 to 61,565

The search made a four-point improvement on a fixed order and then changed that order. The [first step](#arbitrary-copy-times-for-every-input) allowed arbitrary input copying. Starting from the resulting program at 61,568, a storage repair kept a temporary schedule until a local recheck could use it. The fourth pass reached `2c5ecce1`. Reordering 15 arithmetic positions in the window from instruction 61 through 90 cost one less in addition reads, producing `92dbbedb` at 61,567. The shorter [alternative Rust replay](fragment/src/bin/force.rs) starts with just four linked tier changes. It reaches the same score by changing a different program.

### Resolving a blocked swap

I transferred the prices of `7347543d` to `92dbbedb` by product number and solved again. The [resulting bound](packing/starts/92dbbedb.relay.json) is 221,859,237,557 / 3,603,600, just short of 61,566. The [provisional assignment](packing/starts/92dbbedb.relaxed.json) has that integer cost, but fails address allocation at step 3,243. It is excluded from all program scores.

| Schedule | Copy reads | Mul reads | Add reads | Output | Total | Copy instructions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `92dbbedb` | 20,048 | 17,948 | 19,350 | 4,221 | 61,567 | 2,538 |
| Infeasible proposal | 20,051 | 17,950 | 19,350 | 4,215 | 61,566 predicted | 2,537 |
| `a39f74d9` | 20,051 | 17,950 | 19,350 | 4,215 | 61,566 | 2,537 |
| `ac510274` | 20,050 | 17,950 | 19,350 | 4,215 | **61,565** | 2,536 |

The virtual swap transfers A[10,1] from tier 17 to tier 1 as C[6,2] goes the other way. Initially 33 of 33 slots are occupied in tier 17 and the only slot in tier 1 is also full. Neither transfer fits first. [The step-by-step replay](packing/conflict.json) records occupancy after each instruction in the repair.

[The reverse search](migration/rent/src/bin/prefetch.rs) opened instructions 3,236 through 3,251, starting with input 161, A[10,1]. It found the 61,565 program after 2,913 states. At step 3,239 the input moves into tier 1, freeing the slot in tier 17. Ten steps later the last addition for C[6,2] writes directly into it. This saves the read that the earlier repair spent copying the result. Across the whole program, nine arithmetic positions changed compared with `92dbbedb`.

Two controls fixed the order, one with free reduction wiring and the other with the original wiring. In each, 96 attempted repairs failed at the predicted cost. Both could tie 61,567 with one point of slack. These are bounded searches. They leave the status of 61,566 for the original order open. A different parent (`11cd415d`) produced the same conflict and gave another verified 61,565 result (`d7005d4f`) with the same repair settings. A separate price search on this order returned 55,463,908,447 / 900,900. The two checkers agreed and the ceiling is again 61,565.

Finally, two exact checkers independently obtained 147,903,755,861 / 2,402,400 for the arithmetic order of `ac510274`. Its ceiling is **61,565** even with arbitrary timing and branching for all input copies, partial-sum transfers and regrouping of sums. A cheaper program must leave that domain. The [replay commands](README.md#replay-the-storage-repair) reproduce the repair and its controls.

### Testing a provisional 61,564

A later search allowed a temporary shortage of storage on tier 7. Its proposed 61,564 assignment needs 14 simultaneous values there, where only 13 fit. [Enumerating legal orders](packing/src/serialize.rs) in a 128-operation window around the conflict exhausted 2,264 subsets without finding a way to execute the proposed assignment. This test preserves the whole dependency graph and the assigned tiers. Moving value 1,948 to tier 8 restores feasibility and adds one point. The [verified repair](README.md#check-the-tier-7-conflict) `9873165885e4dc3d` ties the record. It has one fewer weighted addition read and one more weighted copy read than `ac510274`.

## Replaying 61,573 and 61,572

```sh
D=matmul/compounding16
L="$D/lab/target/release/sutro-lab"
"$L" --parent 30319ac6 --hold --seed 13460686 --arm turns_plain \
  --moves 320 --jobs 1 --rounds 1 --repair 0 --flow 0 --loss 0
"$L" --parent 5330b63d --hold --seed 11107061 --arm turns \
  --moves 401 --jobs 1 --rounds 1 --repair 0 --flow 0 --loss 0
```

[The recheck](lab/src/turns.rs) tracks each scalar product by its output and contraction index as its rank, inputs and copy lifetimes change. It prioritizes short-lived changes. Each step offers up to three programs, taken just after the main edit, after changing storage tiers and after applying a set of equal-cost repairs. The ordinary endpoint remains available. A winning intermediate program always gets rebuilt and checked.

The first run ends at 61,574 without rechecking. A window of 13 products in the edited program at step 15 reaches 61,573. In instructions `[2721,2755)` a tier-9 value for B[10,1] goes directly to tier 2. B[6,1] uses tier 1 and two terms of C[9,1] exchange positions. Copy reads save one, multiplication saves three and addition costs three more. Replaying only 15 steps also succeeds. The [20 matched variants](lab/turns-pilot.json) use a selected winning seed. The [isolated changes](lab/after-edit.json) include instruction-level costs and two earlier records found with the same technique.

In the second run, the ordinary walk itself reaches 61,572 at step 17. Rechecking keeps it. The reduction from the immediately preceding priced program `29c2930b` is in instructions `[9909,9939)`, covering products 3,850 through 3,859. Other routes to the same score use fewer copies. The [checkpoint](results/summary.json) follows the first verified arrival at each score.

## Replaying the projected moves

These two full Rust trials reproduce the first programs at 61,575 and 61,574 on the restored checkpoint.

```sh
D=matmul/compounding16
L="$D/lab/target/release/sutro-lab"
"$L" --parent f24e02ad --hold --seed 9271161 --arm projected \
  --moves 468 --jobs 1 --rounds 1 --repair 0 --flow 0 --loss 0
"$L" --parent 06170491 --hold --seed 26628577 --arm project_priced \
  --moves 581 --jobs 1 --rounds 1 --repair 0 --flow 0 --loss 0
```

The first search solves parity equations to make nearby products share inputs and reassigns reads among equivalent copies. After 22 steps and 2,410 follow-up windows the new program saves a point in instructions `[230,253)`. Stopping one step earlier ties. The same seed and budget using `hunt_all`, `alias_lines` or `plain_project` also tie. These trials test one selected win. They do not measure an average advantage of using both changes. A [different recovery](migration/rent/README.md) already finds a way to save a point after step 14 by exchanging products from two rows of column 3.

The second search adds a price for using scarce slots. It can temporarily spend more in one region and try several resulting schedules before checking the cost of the repaired program. It accepts 23 neutral mutations, then saves a point in instructions `[10096,10122)` on step 24. Across that search it checks 2,637 follow-ups and carries 1,507 equal-cost edits. The new opportunity involves sharing a cheap copy of B[5,14]. An independent search can remove two copies and delay an addition in the edited program from step 14. This illustrates why retaining a range of intermediate states helps.

## Replaying the 61,576 result

With the archive restored, run the following command at the repository root. No archive writes are needed.

```sh
D=matmul/compounding16
"$D/lab/target/release/sutro-lab" --parent 88117159808d18e7 --hold \
    --seed 2806774 --arm revisit_wide --moves 420 --rounds 1 --jobs 1 \
    --repair 0 --flow 0 --loss 0
"$D/lab/target/release/layers" --check
```

The unmodified walk ended at 61,577. After its eleventh batch of equal-cost repairs, a [new check](lab/src/revisit.rs) reconsidered products 3,910–3,921. Two copies staged B[4,11] and A[2,7] in tier 1. Those copies cost six, multiplication operands saved nine, and additions cost two more. Output reads stayed put. This comparison starts at the step-11 program `b8fe3238`. The original starting program `88117159` differs in other ways too.

The [window replay](lab/layers.json) checks 43 intermediate states and nine deeper tests. It includes all supported windows of the specified widths that overlap the winning products, for 12,411 probes and 82 distinct checked programs. With up to 220 states per layer there were 40 winning windows in 11,007 attempts. The earliest hit came before the repairs at step 8. At step 15 even eight products sufficed. With 16,384 states, all 1,404 additional probes at selected steps ran without reaching that limit. Eleven won. These are overlapping observations on one selected walk.

## Comparisons and limits

### What helped on fresh runs

The [recheck comparison](lab/rescan.jsonl) used 15 earlier record holders from 61,590 to 61,576 and 20 new seeds per parent. The six results for a seed share one walk. Each second pass keeps the original walk's result if it ties or wins. The extra budget was at most 46 windows per step. The five strategies split their checks between before and after the main repairs, or spent the entire extra budget on one side.

| Second pass | Improved over parent, out of 300 | Extra wins over shared walk | Extra window solves |
| --- | ---: | ---: | ---: |
| None | 8 | — | 0 |
| Rank by input reuse | 9 | 1 | 271,754 |
| Random windows | 10 | 2 | 271,016 |
| Rank by changed products | 9 | 1 | 271,752 |
| Before the repairs | 9 | 1 | 268,817 |
| After the repairs | 9 | 1 | 271,692 |

Only three sets had any extra win. Several strategies found the same improvement. There is little evidence here for preferring the reuse ranking. The run that first found 61,576 used a different, earlier version of the second pass.

A [second comparison](lab/turns.jsonl) used 18 previous record holders from 61,591 to 61,574 and 14 new seeds per parent. The baseline uses up to 14 steps. Three rechecks attempted at most 18 changed windows per phase of each step. The immediate version puts up to 52 windows after the edit with a larger beam. Each window contains 10 to 13 products.

| Extra search | Improved over parent, out of 252 | Extra wins | Extra windows |
| --- | ---: | ---: | ---: |
| None | 3 | — | 0 |
| Brief changes | 3 | 0 | 178,093 |
| Random among changed windows | 3 | 0 | 178,617 |
| Immediately after the edit | 3 | 0 | 164,757 |
| Overlap the first or last 800 products | 4 | 1 | 171,402 |

The one additional win came from 61,586 at step eight on products 3,646 through 3,658. That is weak evidence for concentrating resources near the ends. The immediate check that found 61,573 used a different base walk and a longer budget.

A [larger trial](lab/ends.jsonl) then compared early checks on 640 matched sets. Each score from 61,587 down to 61,572 contributed the first program and the most compact one by copy count at selection time. Both received 20 fresh seeds.

| Policy | Wins over start | Extra wins over shared walk | Extra windows |
| --- | ---: | ---: | ---: |
| Shared walk | 8 | — | 0 |
| Brief changes | 9 | 1 | 454,544 |
| Random changes | 11 | 3 | 455,533 |
| Brief changes near the ends | 11 | 3 | 436,355 |
| Random changes near the ends | 12 | 4 | 439,945 |

Only 14 sets improved. They all started at 61,586, nine with `29f015b61e05` and five with `2260e97cb36c`. Six of those wins required an extra check. The slight lead of random changes near the ends tells us little about the current plateau.

An alternative tested many previously saved schedules directly. A [scan of 420 programs](lab/corpus/full10.json) considered 1,715,891 ten-product windows and tried one representative of each of 1,504,864 sampling keys. None improved. A separate set of 1,000 programs supplied 275,000 twelve-product windows at the [start](lab/corpus/head12.json) and another 275,000 at the [end](lab/corpus/tail12.json), also without improvement. Sampling hashes can merge different problems. Search limits also clipped 794,405, 214,697 and 183,923 windows respectively. A [wider scan of 840 programs](lab/corpus/wide14.json) ranked 3,423,475 distinct sampling keys by input reuse and tried 155,000 fourteen-product windows. None improved. The search dropped states in 127,766 of them. A [further test](lab/corpus/extra11.json) allowed two delays and one extra raw input option in 230,000 eleven-product windows from 720 programs. There were no improvements and 150,382 searches reached their beam limits. These experiments motivate intervening earlier during a walk.

The [eight-way comparison](lab/factors.jsonl) isolated three options in 288 groups. Each group started with the same program and seed and ran each combination for up to 29 steps. The first and the most compact programs at each of 12 scores supplied the 24 starts. “Compact” here means fewest copies at selection time.

| Use storage prices | Reassign equivalent reads | Without projection | Project equations for input sharing |
| --- | --- | ---: | ---: |
| No | No | 1 | 0 |
| No | Yes | 2 | 3 |
| Yes | No | 1 | 0 |
| Yes | Yes | 0 | 0 |

All seven improvements came from the two starts at 61,584. Six seed groups produced them. These counts give little reason to concentrate the entire search on a single combination. In particular, the combination that found 61,574 had no win in this comparison.

The [storage price comparison](lab/ramps.jsonl) used 28 starting programs from 61,585 through 61,572 and 14 seeds for each. The baseline, a smoother choice of prices, and a choice among six alternatives each received 19 steps. All 1,176 outcomes tied their parent. In 327 of the 392 groups the three choices gave three different program files. The cost alone would miss that variation.

The [region experiment](lab/regions.jsonl) held the walk budget at 38 steps and compared targeting the final 768 products, a randomly chosen earlier stretch of equal length and the full sequence. These restrictions apply to target selection. A window can overlap the edge and storage changes can reach further. The point totals sum separate programs.

| Cohort | Sets | Final 768 | Earlier 768 | Full sequence |
| --- | ---: | ---: | ---: | ---: |
| Twelve earlier records | 192 | 14 | 0 | 9 |
| [Six more recent scores and two programs at each](lab/regions-fresh.jsonl) | 192 | 4 | 1 | 1 |

Ten of the first batch's 14 wins came from the same parent at 61,586. The advantage was smaller on the newer programs. In another experiment a storage conflict around product 1,363 suggested a [targeted search](lab/priority-fresh.jsonl). On 232 matched sets it found 19 improvements, compared with seven for equal weighting and four for targeting the opposite half. The conflict was selected after inspecting earlier failures.

Other results give mixed support for the value of history. In [100 matched sets](lab/cohort.json), the combination of storage rotations and cost-guided windows beat the plain uniform strategy 31 times, tied 50 and lost 19. In [200 further sets](lab/map-study.jsonl), weighting by cost saved 247 points in total against 210 for uniform sampling. In [a separate input-copy search](copies/rust/README.md), 75 archive-guided runs saved 120 points against 126 for uniform sampling. In [684 matched migration trials](migration/README.md), the two strategies improved 71 and 78 times. These parents have common ancestors. These experiments do not estimate the effect of using the paper's entire system.

### Selecting parents from the full archive

The default policy reads the top 1,500 programs in score order, preferring recent ties. When more than 1,500 programs tie, sampling within that list cannot reach most earlier programs at the same score. The controller also sometimes selects the first program to achieve the record.

The [Rust sampler](lab/src/bin/diversity.rs) considered all 13,946 programs at 61,572 up to program sequence number 180,886. They represented 13,924 distinct orders of the 4,096 mathematical products. Each of four lists starts with the first program at that score. The [frozen measurements](lab/panels/61572.json) count distinct sequences of four consecutive products, ignoring intervening copies and additions. A separate count uses the product and both operand tiers.

| How the next 31 programs were chosen | Product sequences | Product and tier combinations |
| --- | ---: | ---: |
| Most recent | 69,638 | 10,691 |
| Random, without replacement | 76,529 | 11,786 |
| Fewest copies, then oldest | 23,949 | 5,930 |
| Most new sequences at each step | 109,868 | 17,427 |

The last rule scores well on its own selection criterion. The separate search comparison tests whether this translates into better programs. All four policies receive the same four seeds at each of six scores from 61,572 through 61,586. Each trial runs up to 16 steps of `turns_plain`. Overlaps between groups reduce 3,072 group entries to 2,792 different parent and seed combinations. An identical trial is run once and credited to every group that asked for it. The [dashboard](http://100.120.137.42:8766/#evidence/parents) shows counts for each completed population.

| Starting score | Distinct trials | Recent | Random | Fewest copies | Most new sequences |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 61,572 | 500 | 0 | 0 | 0 | 0 |
| 61,573 | 484 | 0 | 0 | 0 | 0 |
| 61,574 | 492 | 0 | 0 | 0 | 0 |
| 61,576 | 496 | 0 | 0 | 0 | 0 |
| 61,584 | 468 | 6 | 4 | 0 | 6 |
| 61,586 | 352 | 21 | 24 | 25 | 25 |

The four right columns count improvements out of 128 trials per policy and starting score. The 79 distinct wins each saved one point. No policy won at all starting scores. The high-coverage group does find more varied parents, but the observed gains do not justify selecting every parent that way.

### Can two programs share an intermediate state?

A [Rust scan](rust/src/bin/stitch/census.rs) checked all [147,038,161 instruction boundaries](rust/census.json) in the same 13,946 programs. At each boundary it recorded the cost so far and a signature for the multiset of live mathematical values and their storage tiers. Equal multisets always produce the same signature. Collisions can create extra candidates. A proposed improvement still requires a full check.

Across 4,611,370 repeated signatures, there were **zero** with different costs so far. The cost at a shared boundary therefore depends only on the boundary. Any chain of exact handoffs between those programs still costs 61,572. This test leaves open other donor programs, transitions that change the live set and explicit rearrangement at a join.

A [follow-up](rust/chains.json) included all 34,734 programs through the same cutoff with scores of 61,572–61,576. Of 366,023,628 boundaries, 57,458,985 had a repeated signature. The cost so far differed at 55,030 signatures. Taking the cheapest prefix at every signature still gives no improving suffix. A [shortest-path check](rust/src/bin/stitch/census/chains.rs) then allowed any number of switches. No segment could further reduce the minimum cost of reaching a shared boundary. This rules out strict gains through exact handoffs within those donors.

A [broader test](rust/symmetry.json) permits any partition of the completed products among the live partial sums for an output. It matches finished outputs by tier and can redistribute the original tiers of inputs that have never been read. It also allows renaming a row, column or inner index throughout the suffix. Each run permits the full permutation group of **one** axis. [The implementation](rust/src/bin/stitch/census/symmetry.rs) reconstructs the physical schedule for a proposed improvement. It checks every polynomial and the cost, then invokes the independent scorer.

All four versions recovered a known two-point improvement from eight earlier programs. The search found no strict gain at 61,572 on the same 13,946 tied donors, on the larger set of 34,734 or on an expanded sample of **60,779** donors through program 215,279. In the last set we checked 639,523,959 boundaries per version. A shared cut is a visit to a boundary whose signature occurs more than once. A cheaper prefix may have a more expensive continuation.

| Index allowed to change | Shared cuts | Prefix costs improved | Best complete score |
| --- | ---: | ---: | ---: |
| None | 100,334,856 | 3,184 | 61,572 |
| Row | 100,357,214 | 3,188 | 61,572 |
| Column | 100,336,906 | 3,184 | 61,572 |
| Inner | 100,348,111 | 3,184 | 61,572 |

A [second Rust search](rust/src/bin/stitch/pool.rs) pools the one slot in tier 1 with all slots of one higher tier. A value keeps its assigned tier from creation to last read. A switch may occur anywhere two programs agree on the live values, their unchanged tiers and the occupant of the tier 1 slot, including leaving that slot empty. Choosing a value for the slot discounts every read until the end of its lifetime. The [path search](rust/src/bin/stitch/pool/paths.rs) carries that choice across switches and repeats until a full pass lowers no prefix cost.

| Tiers | Programs | Shared placements | Decreases in prefix cost | Full passes | Best cost |
| --- | ---: | ---: | ---: | ---: | ---: |
| [1 and 2](rust/pool2.json) | 34,734 | 54,855,881 | 3,913,540 | 4 | 61,572 |
| [1 and 3](rust/pool3.json) | 34,734 | 76,697,418 | 56,839,654 | 4 | 61,572 |
| [1 and 4](rust/pool4.json) | 34,734 | 106,619,342 | 63,398,363 | 4 | 61,572 |
| [1 and 5](rust/pool5.json) | 34,734 | 131,677,765 | 24,736,867 | 6 | 61,572 |

One placement can improve several times. A decrease also counts reaching a placement that was previously inaccessible. Each test found cheaper prefixes without producing a cheaper complete program. A different set of schedules or joint changes to other tiers could still help.

An [earlier positive case](rust/positive.json) uses the eight best available programs before archive program 886. The best donor costs 61,833. Reassigning tiers 1 and 2, with at most one switch, also gives 61,833. With repeated switches, a path through seven sections of six programs gives [61,831](http://100.120.137.42:8766/ir/1b7a84573477a9f35de810e5370d469d3e2029e76e6bec813e8643488da9b37d.ir). The official scorer confirmed the emitted program. This is a separate construction from the original three-program result.

### How much the order matters

The [120-run comparison](lab/displacement.jsonl) restarts from four fixed programs with limits of 0 through 10, 12, 16, 20 and 24 positions in either direction. The [Rust driver](lab/src/bin/displacement.rs) removes internal copies on tiers 1 and 2, then optimizes their placement with the operation order. One variant keeps each addition’s inputs fixed. The other may pair live contributions to the same output in those tiers. This covers four physical memory cells. Higher tiers retain their assignments.

| Maximum displacement | Fixed operands from 62,036 | Regrouping from 62,036 |
| ---: | ---: | ---: |
| 0 | 62,036 | 62,036 |
| 2 | 62,036 | 62,034 |
| 4 | 62,015 | 61,999 |
| 8 | 62,005 | 61,996 |
| 12 | 62,000 | 61,993 |
| 16 | 61,995 | 61,987 |
| 20 | 61,994 | 61,979 |
| 24 | 61,994 | 61,978 |

Every limit tied the independent program at 61,671 and both 61,572 programs, including the one with 2,514 copies. The later independent result at 61,670 used a sequence of different tier pairs, exchanges and a follow-up walk. Each order solve uses a dynamic program over legal prefixes, without a beam cutoff. The scorer confirmed all costs. The tested alternatives leave room for other changes, particularly to storage on higher tiers.

A [different search](lab/src/detour.rs) can temporarily spend a point or two on a product permutation. It retries the surrounding schedule, rebuilds physical addresses and keeps an equal-cost result only if a pair of products has actually changed order. At 61,572, `detour_ends` with `--parent 3cf728d829a3757b --hold --seed 3567900381 --moves 810 --rounds 1 --jobs 1 --repair 0 --flow 0 --loss 0` preserved nine such inversions over four accepted edits. It produced `033c28f78bb722d6` with 2,511 copies. [Follow-up copy removal](migration/README.md) reached 2,510 copies from that program and 2,507 from the separate `detour_large` result `c53768dc`. [Two more deletions](migration/rent/README.md) with local reordering gave `8e166bf0`, then `c10b8388` with 2,505 copies. All had the same weighted cost.

Two [small replays](fragment/ORDER.md) test why larger displacements sometimes help. For `dcb98e0b`, a bound of seven positions recovers 61,572 if two additions for C[2,15] may move eight places later. Neither exception alone suffices. For `7d3239d8`, a bound of twelve recovers 61,573 with three exceptions at distance thirteen. The product A[7,10] × B[10,1] and its addition move earlier. A[9,6] × B[6,1] moves later. All seven proper subsets miss the gain. Allowing all placements at the extra distance and minimizing how many are used confirms the counts of two and three for those intervals and settings.

### Changing which product occupies each slot

A program computing C[i,j] must form 16 products, one for each inner index k. A [first search](layout/src/weave/inner.rs) considers a pair of indices and decides separately at all 256 outputs whether to swap them. The 16 pairs of A input trees and 16 pairs of B trees have to agree at every intersection. When each pair uses only its original address capacity, 48 of the 120 index pairs admit a different order at 61,572. The search sampled 112 distinct ties on the original schedule and 112 on the version with 2,505 copies. Two follow-up searches per candidate gave 448 ties. The same procedure on 140 variants of the independent 61,663 program also gave 280 ties. This sampled search allows many changes per input.

A [different experiment](packing/twists/checks.json) allows **all 16! product permutations at every output** and any combination across outputs, with a different restriction. Each of the 512 raw inputs can change the time of at most one of its 16 multiplications. Its copies may be dropped or rerouted at their original slots. The test allows any storage tier, regrouping of additions at fixed output labels and transfers of partial sums. It fixes the arithmetic slots and the output they serve.

| Program | Initially cheaper swaps | Cheaper swaps with final prices | Ties with final prices | Exact lower bound |
| --- | ---: | ---: | ---: | ---: |
| [61,572](packing/twists/7347543d579d091c.relay.json) | 33 | 0 | 973 | 738,864 / 12 |
| [61,663](packing/twists/b402cb136ea5d647.relay.json) | 32 | 0 | 1,045 | 1,233,260 / 20 |

The [interactive map](http://100.120.137.42:8766/#evidence/permutations) shows every two-term exchange. Each initial price suggested a saving before enforcing competition for the same memory cells. For instance, exchanging indices 0 and 1 at C[4,4] initially priced 4.5 points below the original. The final price difference is zero. Ties in this calculation do not imply feasible schedules.

The [Rust matcher](packing/src/bin/twist.rs) removes one multiplication read and inserts it at each of the 15 alternative times for the same output. There are 512 × 16 × 15 = 122,880 altered input trees. Changing a product from index k to occupy the slot of index d has the combined price change of its A and B trees. The one-read restriction makes these changes additive for every legal schedule. Pricing the output reductions gives the same lower bound for all assignments because the output label at each slot stays the same.

An [optimization with two sets of equalities](packing/src/bin/rent/twists.rs) linked the two altered reads of every proposed product and balanced incoming and outgoing choices at each slot. This supplied revised capacity prices. We then repriced **all** changed inputs, including choices absent from that optimization. For every cell the minimum assignment costs exactly as much as the identity. Even dropping the one-read restrictions from the final matching step cannot lower that sum. Those restrictions are needed earlier for additivity.

A [second Rust verifier](packing/src/bin/backcheck.rs) reconstructs input aliases from the IR and scans in reverse. It checks for negative cycles of any length at each cell. The two verifiers matched every entry of all 256 cost matrices for both programs. An [independent calculation](relayproof.py) checked the base prices, including additions, transfers and capacity. These bounds leave open two or more changed reads of the same input, moving input copies to new times and changing which output owns a slot.

### Two changed reads per input

The [61,572 program](packing/paired/checks.json) also attains the lower bound when **each of the 512 inputs can change up to two multiplication times**. All changes can happen together. This keeps the arithmetic slots and the output assigned to each slot fixed. Every product of an output must still appear once. Input copies may be dropped or rerouted at their own times. The model still allows arbitrary tiers, addition regrouping and transfers of partial sums.

Two moves of a single input can share a copy or let its last use happen earlier. This makes their joint cost different from the sum of their individual costs. We first priced 512 × 120 × 15² = **13,824,000** joint assignments. We used those prices to look for combinations of swaps within a row, column or rectangle of outputs.

| Swap pattern | Tested | Initially cheaper | Cheaper after repricing | Final ties |
| --- | ---: | ---: | ---: | ---: |
| Same two indices at two cells | 460,800 | 10 | 0 | 6,312 |
| Two swaps with one index in common | 12,902,400 | 0 | 0 | 2,906 |
| Same swap in a rectangle of four cells | 1,728,000 | 27 | 0 | 7,010 |

The 37 proposals gave a new [set of storage prices](packing/paired/7347543d579d091c.relay.json). The fixed-order lower bound is (633,521 + 397,509 − 292,166) / 12 = 61,572. The listed patterns helped find prices. The following argument covers all permutations subject to the two-read limit, including longer cycles and changes affecting many outputs.

For each move of product k to slot d at output c, the [charge file](packing/paired/charge.json) specifies how to split a signed price between the two raw operands. In units of 1/8,640 of a point, A receives its single-change price minus the stored discount α. B receives the remaining amount so that A + B = h[c,d] − h[c,k]. The potentials h cancel over each output's permutation. For a raw input with zero, one or two changed reads, the minimum change in storage and access cost is at least the sum of its assigned charges. Summing these inequalities over the 512 inputs proves the same lower bound as for the original order.

The [reverse solver](packing/src/bin/backcheck.rs) computed every price and the [charge checker](packing/src/bin/twins.rs) checked all inequalities with integers. A [forward solver](packing/src/bin/twist/paired.rs) independently sought a counterexample to every pair inequality without loading those prices. Both checks passed. A [third implementation](packing/src/bin/leases/flexible.rs) scans all possible read dates jointly for each input and looks for any violating assignment. Its single-worker replay finished in 21.2 seconds after deriving the single-change prices. This faster test can verify a proposed split. Finding the split and building the full cost tables are separate tasks.

### All 16 reads per input

The [61,572 program `7347543d`](packing/permute/16/checks.json) is optimal for **every independent permutation of the 16 products at each of the 256 outputs**, with the following choices and limits.

- Keep the order of arithmetic slots, the type of operation in each slot and its assigned output. There are (16!)²⁵⁶ assignments of the inner indices. This includes changes that affect all 16 reads of an input together.
- Each original raw-input copy can be deleted or fed by another available copy of the same input. It keeps its original time and input identity. All storage tiers are free to change.
- Regroup the additions of each output and allow transfers of intermediate sums between events. [The transfer calculation](relayproof.py) relaxes competition during those transfers, so it remains a lower bound.

In the last test **all 512 input residuals were zero**. This rules out even a one-point improvement within the model. The proof leaves open moving a raw copy to another time, using it for another input, changing which output owns a slot and changing the arithmetic sequence.

| Read changes allowed per input | Reverse states | Forward states | Residual in points | Integer lower bound |
| --- | ---: | ---: | ---: | ---: |
| [3](packing/permute/3/checks.json) | 722,728,336 | 1,005,022,592 | 669,600 / 1,036,800 | 61,572 |
| [16](packing/permute/16/checks.json) | 1,129,595,159 | 3,506,665,120 | 0 / 62,208,000 | 61,572 |

The [storage prices](packing/permute/16/7347543d579d091c.relay.json) give an exact base bound of (633,557 + 397,521 − 292,214) / 12 = 61,572. The three terms cover inputs, reductions and the capacity credit. For a move (c,k,d) from inner index k to slot d in output c, the [integer charges](packing/permute/16/charge.json) give A its price for a single change minus α[c,k,d]. B receives the rest of h[c,d] − h[c,k]. The two charges sum to a potential difference. Their sum over a complete permutation is zero. The identity has zero charge on each side.

For each raw input, minimize the cost of its reads, copies and storage, minus its assigned charges. Each of its 16 requests independently chooses one of 16 dates. The input calculation can use schedules that do not agree with the other inputs. If even this minimum falls only ε below the original price, we may subtract ε from the base bound. Add those residuals over the 512 inputs and round the resulting lower bound up to the next integer. At the intermediate limit of three changes the only nonzero residuals belonged to B[0,7] and B[10,15]. Their sum was 31/48 of one point.

The [reverse Rust search](packing/src/bin/leases/flexible.rs) tracks the requests already served and the tiers still required in the past. It limits the count of moves only when the limit is below 16. A [lower bound on remaining costs](packing/src/bin/leases/flexible/prefix.rs) accounts for reads, reaching the active tiers and the minimum number of copies. The [forward Rust search](packing/src/bin/leases/flexible/forward.rs) instead tracks live copies, credits and future deadlines. It visits all 256 candidate dates per input. The two searches agreed on the residual of every input and stayed below their state limits. A [small exhaustive test](packing/src/bin/leases/flexible/tests.rs) checks the algorithms on randomized problems with known exact costs.

The [price search](packing/src/bin/leases/flexible/balance.rs) adds inequalities for input schedules that violated the current charge split. We used those conflicts to revise storage prices, then adjusted charges for the larger read limit. Rescaling and recentering the final search removed the last fractional gap. The integer replays above check the charges directly and do not depend on floating-point optimality claims.

### Exchanging products between outputs

The [crossing search](packing/src/bin/rent/cross.rs) exchanges products belonging to different outputs. It can leave the additions in place or move an adjacent addition with each product. A candidate has to agree on the new arithmetic order for both outputs and on the read schedules of up to four input values. [The integer recovery model](packing/src/bin/rent/integer.rs) imposes the same agreement as the fractional model. An earlier recovery routine lacked one equality. Its inconsistent forced example failed verification and was excluded.

For a span of 32 operations on `7347543d`, the fixed-addition screen admitted 6,017 of 127,126 proposals. Another 52,975 of 60,528 proposals were legal when carrying the additions. Prices suggested 389 and 1,162 possible gains respectively. The four joint runs tried 430 distinct proposals in total. After repricing the whole schedule, none of those runs found a saving. These counts describe the screen and follow-ups, with no claim of exhaustive coverage.

[Two forced examples](packing/crossings.json) yielded valid programs. Swapping the products at slots 3,965 and 3,966 in the trace with sum transfers stripped gave 61,574. Moving two products with their additions at 3,451–3,452 and 3,486–3,487 gave 61,583. The slots are one-based. The first example recovered a tie at 61,572 on 366 of 384 follow-up walks. The second reached 61,576 at best. The same 384 seeds on the unchanged parent all tied 61,572.

### When a proposed six-point saving turned into a tie

The [calendar search](packing/src/bin/calendar.rs) considers products and additions at most four arithmetic positions apart. It keeps both output labels, exchanges the two positions and allows each output to regroup its terms. It discards swaps that require a sum before two terms are available. For each of the remaining 12,074 swaps it prices all affected input and output schedules, allowing branching copies and transfers between tiers. Many swaps use the same set of read times for an input. Reusing the result for each set left 21,714 input schedules and 24,404 reductions to evaluate.

[At the original storage prices](packing/slots.json), 3,431 swaps looked cheaper, 5,108 tied and 3,535 cost more. Only 2,291 left room for an integer saving of at least one. With three further price tables from joint product searches, 2,085 still passed all four screens. An inexpensive proposal can still fail when several values need the same address.

The strongest proposal exchanged the multiplication A[14,10] × B[10,1] with an addition for C[14,4] at arithmetic positions 3,440 and 3,441. The estimated saving was 43,728,032 / 7,207,200, or 6.07. Reassigning physical memory gave a valid program (`5a360c5e`) that tied 61,565 with 2,536 copies. All 7,934 other arithmetic positions matched and all four weighted costs stayed the same. [Compare the two orders interactively](http://100.120.137.42:8766/#evidence/swaps) or run `make -C matmul/compounding16 swap-study` after restoring the archive.

### Can one adjacent swap improve the record?

**No single adjacent swap of arithmetic instructions lowers 61,565** in the verified order `ac510274`. The [interactive check](http://100.120.137.42:8766/#evidence/adjacent) shows the lower bounds for every pair that initially appeared cheaper. Start with the 7,936 arithmetic instructions. Ignore copy instructions when counting positions. A multiplication has a destination cell and a contraction index. An addition has a destination cell. An order leaves open the choice of which partial results to add, where to put all copies and which copy serves each read.

There are 7,935 neighboring pairs. In 948 cases the labels are identical. In 1,835 cases the proposed order would need an addition before two terms are available. These leave 5,152 legal changes.

| Stage | Different outputs | Same output |
| --- | ---: | ---: |
| Legal changes | 3,100 | 2,052 |
| Lower relaxed cost at the starting prices | 632 | 1,335 |
| Bound still permits a one-point saving | 354 | 1,223 |
| After placing the two changed events | 92 | 520 |
| After including neighboring events | 58 | 285 |
| After adjusting prices | **0** | **0** |

[Calendar alignment](packing/src/bin/calendar/align.rs) lets the same arithmetic order have different strictly increasing dates. Each gap can hold all copies between its two arithmetic events. Remove the capacity constraints inside those transfers and charge for occupancy at the boundaries. Nonnegative prices give a valid lower bound for each placement, so taking the largest bound is safe. Rust tried 44,103 placements of two events, then 3,708,273 placements that included up to two neighbors on each side.

[Price optimization](packing/src/bin/calendar/tune.rs) uses a linear program to suggest changes in storage prices. Each known plan for one input or output gives an upper bound on that plan owner's minimum cost at another set of prices. Rust minimizes the fee again at the suggested prices and adds the newly found plans. To verify a price set, sum the minima for all 512 inputs and 256 outputs and subtract the prices paid by the available addresses. The final replay uses integer arithmetic throughout. No floating-point estimate or solver status can certify a swap.

The [cross-output replay](packing/adjacent/cross.report.json) gives a bound of at least 443,704,141,713 / 7,207,200 for every legal swap in that group. The [within-output replay](packing/adjacent/within.report.json) gives at least 443,704,061,082 / 7,207,200. The latter is only 282 ticks above the cost of 61,564. Since every score is an integer, both imply at least 61,565.

Ranks 574 and 575 were the last case. The first prices suggested a saving of three. Moving a multiplication past an addition and repairing storage gave another 61,565 program, `227fd3a1`. Reusing its prices required 109 changes. Repricing this order from scratch gave 443,711,267,320 / 7,207,200. The general [fixed-order proof](#arbitrary-copy-times-for-every-input) also covers the 948 unchanged cases. This result leaves open sequences of swaps, other order changes and different algorithms.

### What about swaps farther apart?

**All 47,661 legal swaps within 16 arithmetic positions of one another also cost at least 61,565** in this order. The audit covers 126,840 pairs. Identical addition labels account for 2,309 of them. A further 76,870 moves would require forming a partial sum before both operands exist.

| Distance | Outputs | Pairs | Legal changes | Lower initial bound | Could save one | Needed new prices | Still open |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | [Different](packing/adjacent/cross.report.json) | 3,100 | 3,100 | 632 | 354 | 58 | 0 |
| 1 | [Same](packing/adjacent/within.report.json) | 4,835 | 2,052 | 1,335 | 1,223 | 285 | 0 |
| 2–4 | [Different](packing/adjacent/cross4.report.json) | 18,964 | 8,974 | 2,799 | 1,937 | 1,067 | 0 |
| 2–4 | [Same](packing/adjacent/within4.report.json) | 4,835 | 1,425 | 479 | 337 | 311 | 0 |
| 5–16 | [Different](packing/adjacent/cross16.report.json) | 92,033 | 30,800 | 3,014 | 1,819 | 1,065 | 0 |
| 5–16 | [Same](packing/adjacent/within16.report.json) | 3,073 | 1,310 | 256 | 159 | 132 | 0 |
| **Total** | | **126,840** | **47,661** | **8,515** | **5,829** | **2,918** | **0** |

For nonadjacent pairs the two changed events alone were repositioned before adjusting prices. The remaining 2,918 cases across all six groups each have a separate set of price changes that the Rust audit replays. The weakest bound across all groups still exceeds 61,564 by 282 / 7,207,200. This is a result for the [specified parent and single swap](http://100.120.137.42:8766/#evidence/adjacent). A program with a different order can have very different opportunities.

### Following up every cheaper swap

The [group search](packing/src/bin/neighborhoods.rs) grouped the 3,431 initially cheaper pairs by the first of their two arithmetic positions, in blocks of 16. The solver could choose several exchanges on disjoint outputs at once. It repriced the affected input trees and sum transfers, including requests up to two positions to either side. Other parts of the program kept their original assignments.

Of [489 groups](packing/nearby.jsonl), 487 fell below the one-point threshold. Three needed a second pass after the first reached its limit. In two groups the relaxation obtained a one-point saving by taking half an exchange. In the first, the estimates fell to 0.81 and 0.94 points in the separate cases with and without the move. In the second, they fell to 0.75 and 0.67. The accepted passes required 23,764 rounds, including 2,700 full passes over unrestricted input copying. Counting all legal swaps at distances through 16 gave 42,874. Another [484 groups](packing/far16.jsonl) checked the 3,014 extra cheaper pairs. All fell below one point. The same test with four-position swaps on the independent 61,636 program gave 3,358 initially cheaper pairs across 487 groups. None survived the separate cases.

The [early exit](packing/src/bin/rent/screen.rs) adds a correction for ungenerated assignments to the relaxed saving, using the largest positive reduced cost charged to each original value. The search stops early below 0.95 when it has also checked unrestricted copying. Other groups can proceed to integer recovery. This is a local floating-point filter. The result neither certifies optimal storage after an exchange nor excludes improvements outside the selected neighborhood.

A positive control moved two instructions at ranks 5,113 and 5,114 and increased the verified cost by one. Without starting columns the solver found a fractional gain but no physical repair after 532 rounds. [Starting with the original storage tiers and nearby alternatives](packing/src/bin/rent/incumbent.rs) recovered the exact 61,565 file after four rounds. The recovery received only the altered program, prices and slot choices. The [five rotation controls](packing/cycle-checks.jsonl) each restored the one-point saving in two to five rounds. In all five, the recovered arithmetic labels matched all 7,936 original positions. Equivalent operand orders can produce different IR hashes.

### Three-instruction rotations

The [Rust scan](packing/src/bin/calendar/rotations.rs) moves three distinct instructions through the same three slots in either direction. A multiplication is identified by its output and inner index. An addition is identified by its output. Two of the three instructions may belong to one reduction. When two terms read the same input, their changes are priced together.

| First to last arithmetic position | Legal | Initially cheaper | Tied | Higher |
| --- | ---: | ---: | ---: | ---: |
| 2 to 4 | 35,903 | 17,449 | 9,456 | 8,998 |
| 5 to 8 | 103,199 | 25,446 | 10,626 | 67,127 |
| **Total** | **139,102** | **42,895** | **20,082** | **76,125** |

The best initial estimate saved 101,763,387 / 7,207,200, or 14.12 points. It moved the instruction at rank 100 to rank 103, then 103 to 102 and 102 back to 100. The relaxed solver gave the rotation weight ½ and predicted a one-point saving. Testing the two decisions separately gave 0.32 and 0.20. The full group had 18 candidates. Testing every possible first choice left all 18 below one. [The live report](http://100.120.137.42:8766/#evidence/rotations) separates these estimates from verified program costs.

All 42,895 cheaper rotations went through the local solver. The [first range](packing/rotations/triples4.jsonl) used 1,966 groups and 655 additional cases. The [second](packing/rotations/outer8.jsonl) used 1,934 groups and 134 cases. Among 83 groups requiring a split, 60 produced fractional estimates, 21 hit the 800-round limit and two returned an unknown rounding status. Every additional case finished below the threshold. In total the completed passes took 161,790 pricing rounds, including 26,141 full passes over the input trees. This rules out none of the alternatives outside the local search. Run `make -C matmul/compounding16 rotation-study` to regenerate the two scans and audit the group coverage.

In a split, the solver tries each possible first selected rotation in lexicographic order and permits later choices on disjoint outputs. It preserves the storage neighborhood of the original group. An incentive favors the selected rotation, and the same incentive is deducted from the reported saving. Nothing is added to the physical program's score. The exact fixed-order bound already covers the choice of no rotations.

### Every order of three consecutive instructions

**No rearrangement of three consecutive instructions lowers 61,565** in the order `ac510274`. [Choose a starting rank](http://100.120.137.42:8766/#evidence/orders) to compare all six permutations. Among 7,934 overlapping blocks the [inspection table](packing/rotations/orders3.json) covers 47,604 permutations. Of these, 10,782 leave the sequence of labels unchanged. Another 12,154 require an addition too early. The 24,668 remaining changes represent 16,084 distinct legal orders once duplicates across blocks are removed.

Any permutation of three positions is the identity, one swap or one of two directed rotations. The earlier swap check covers all transpositions in this range. Of the 15,868 rotations, 5,016 involve repeated labels and reduce to a swap or the original order. Another 3,535 would run an addition too early. Among the 7,317 legal changes still to test, 4,119 had a lower price at first, 2,672 tied and 526 cost more at those prices.

Only 3,388 could save a full point. [The price updates](packing/rotations/local3.json) cover every one of them. In the [integer replay](packing/rotations/local3.report.json), the weakest final bound on a rotation was 443,704,061,195 / 7,207,200. This is 395 ticks above the cost of 61,564. Together the rotation proof and the earlier swap proof exclude 54,978 distinct order changes. Both refer to the same parent.

One difficult case moved rank 2,494 to the front of the block starting at 2,492. Shifting the virtual dates from 6,518, 6,522 and 6,530 to 6,518, 6,521 and 6,522 preserved the order. Repricing just two coordinates then raised the bound to 61,564.125. A separate calculation using a larger price region on the original timeline produced that same lower bound.

A second [Rust enumeration](packing/src/bin/calendar/windows.rs) used permutations instead of directed cycles. It reproduced every initial estimate below the parent bound. For the check of the new prices, [an independent pass](packing/src/bin/calendar/window_audit.rs) grouped tables by time. It used the smallest and largest price at each coordinate to bound the minimum fee for each unchanged request. When these two fees agree, the same fee applies to all intermediate tables. The solver recomputed all other minima and subtracted the capacity deduction for each table separately. This gave identical starting and final bounds in all 4,119 rows.

### Arbitrary copy times for every input

The 61,572 certificate for [all product permutations within each output](#all-16-reads-per-input) keeps the available input copy slots fixed. A different experiment held the arithmetic order constant and removed the restriction on copies. A raw input can branch in any gap, keep any number of copies subject to storage capacity, and change which copy serves each read. Every output may regroup its sums and move them between tiers.

This found a valid **61,568** program. Both [the price file](packing/transfers/49a2492ad87bc1d8a57447814747afeda40c3863d4b230d743ef98c45aa693a8.json.gz) and [the witness](packing/transfers/cases.json) refer to the arithmetic order of `7347543d`. The exact lower bound is 443,732,889,517 / 7,207,200. Its ceiling is **61,568**, so this particular order is solved under the stated rules. This leaves other orders open. The 61,567 program changes the order.

| Weighted reads | Before | After | Change |
| --- | ---: | ---: | ---: |
| Copies | 20,135 | 20,139 | +4 |
| Multiplication | 17,795 | 17,790 | −5 |
| Addition | 19,413 | 19,412 | −1 |
| Output | 4,229 | 4,227 | −2 |
| **Total** | **61,572** | **61,568** | **−4** |

The 26 changed input schedules jointly cost the same. Their copies cost five more and the products saved five. One copy of the two-term partial sum C[4,4] moved from after product 73 to after product 69. Its source tier fell from 2 to 1. That saved a point in copies, and the remaining savings came from addition and output reads. The total number of copy instructions grew from 2,614 to 2,617.

Four inputs, A[3,0], A[4,3], A[11,11] and B[1,4], use at least one new copy time and reach three live copies. The earlier rule allowed either any subset of the original slots or at most two mobile copies per input. The [witness checker](relay_study.py) explicitly rules out that interpretation of this program. Another program at the same score could still fit a narrower rule.

[The Rust pricing algorithm](packing/src/unlimited.rs) works backwards. It tracks the set of occupied tiers needed by the remaining reads of one input. At a fixed price, two copies of that input in the same tier offer no advantage. A state can also be dropped when a subset of its tiers suffices for no more cost. Suppose a gap must produce `m > 0` new tiers and the cheapest existing source tier costs `x` to read. At least one read costs `x` and the others cost at least one, giving `x + m − 1`. When `m > 1` and neither the source nor a new target is tier 1, the minimum is one higher. The extra read creates a temporary tier-1 copy before the fan-out. These formulas ignore conflicts during the gap. This relaxation is valid for a lower bound. An accepted program still needs a feasible sequence and physical addresses.

[The independent checker](packing/src/bin/one-copy.rs) instead expands one copy at a time until no price can decrease. Its read dates come from [an independent parse](relayproof.py). The two calculations agreed on the exact rational bound and on 1,250 generated price tables. A separate [forward enumeration](packing/src/pairpath.rs) checked 5,000 small problems and the replayed transfer instructions.

### Minimum copies for fixed arithmetic

The [secondary optimizer](packing/src/bin/rent/compact.rs) gives each point of read cost weight 8,000 and each retained copy weight one. The solver checks that the original schedule has fewer than 8,000 copies. It may delete input copies or change any storage assignment or input supplier. It keeps existing arithmetic dependencies and all partial-sum transfers. All resulting schedules are checked using the ordinary score. The weighted objective is used only for the search.

On the first 61,572 program this removed **94 copies**, from 2,614 to 2,520 (`d9534bcb` and `f44d3a35`). An [integer lower bound of 492,578,519.999998](packing/compact/7347543d579d091c.compact.json) confirms that 2,520 is minimal under these conditions. The 2,505-copy variant `c10b8388` was produced with reordering. The [integer bound](packing/compact/c10b838882e0826a.compact.json) for its own order is 492,578,504.999951. Rounding up gives 8,000 × 61,572 + 2,505 exactly. There is no cheaper assignment and no removal at the same score in that model. The two fixed transfer instructions are included. [Rust](packing/src/lex.rs) priced each complete input tree forwards. An [independent reverse search](lexproof.py) matched all three integer subtotals for inputs, fixed lifetimes and storage capacity.

At 61,565 the solver removed eight copies from `ac510274` at fixed order. The [bound](packing/compact/ac5102741b715677.compact.json) is 492,522,527.999994. Its integer ceiling equals 8,000 × 61,565 + 2,528, and `b44951bf` attains it. Two other orderings each attain **2,495 copies** under their own constraints. [The first certificate](packing/compact/ae2f933bdcf43064.compact.json) gives 492,522,494.999991 and [the second](packing/compact/964a26e9a77a716e.compact.json) gives 492,522,494.999878. Both calculations include two fixed partial-sum transfers. The [sequence of physical repairs](migration/rent/PREFETCH.md#compact-61565-schedules) explains how the shorter programs developed. Their copy counts are minima for those specific schedules and available copy times.

### Independent schedules

The [layout generator](lab/src/blueprint.rs) starts from dimensions. It varies panel splits, row blocks, contraction chunks and traversal. It produced 751 distinct initial programs across 770 settings. We ran three passes on each and extended 25 selected cases to 18 passes, checking the exact common prefix. [The configurations and results](lab/blueprints.jsonl) include the initial costs. The 8+8 split led in the initial comparison, and the 7+9 split took the lead in the longer one.

Two chosen roots then received identical streams of seeds and repair settings. Both use rows of 5, 5 and 6. The controller excludes branches with an external donor. The [trajectory audit](studies.py) checks that each parent was the root or a previous result for that layout. `confirm --lineage` starts from just one root body and can regenerate each later parent in memory.

| Matched expansions per root | 7+9 panels | 8+8 panels |
| ---: | ---: | ---: |
| 0, after 18 passes | 63,335 | 63,414 |
| 320 | 62,616 | 62,685 |
| 740 | 61,816 | 61,847 |
| 1,250 | 61,796 | 61,834 |
| 1,735 | 61,720 | 61,757 |
| 2,395 | 61,706 | 61,750 |
| 2,860 | 61,705 | 61,750 |
| 3,145 | 61,705 | 61,743 |
| 3,720 | 61,705 | 61,741 |
| 4,115 | 61,705 | 61,740 |
| 4,690 | 61,705 | 61,738 |
| 5,100 | 61,705 | 61,737 |
| 5,584 | 61,705 | 61,737 |

The comparison matches trials and search limits. Runtime differed. The 5,584 expansions per root used about 8.81 and 8.64 worker-hours respectively. The two paths produced 26,003 evaluation receipts including intermediate repairs. A Rust replay of all 12 stages reproduced each step on both paths, with 12,998 checks for 7+9 and 13,005 for 8+8. Earlier warm-start comparisons from different parents favored 8+8. The wider panel is worth retaining. This single paired trajectory cannot establish a universal layout ranking.

A separate design starting at 66,881 (`eab31165`) reached 61,636. An intermediate program at 61,670 used 2,489 copies. The tenth round moved 3,022 positions on tiers 1 and 2, reallocated storage at the same cost and then saved one point in a follow-up walk. A shortened replay produced exactly `0e5bc485017e8236` from `92139c2de5df5139` using `--arm bounded_exchange --moves 620 --seed 943392899 --hold --rounds 1 --jobs 1 --repair 0 --flow 0 --loss 0`. Allowing a sum transfer brought this down to 61,668 with `dd3036883a7315ca`. One branch reached 61,667 by moving instructions by up to three positions on the two cheapest tiers. A [separate four-expansion replay](lab/fresh-level.json) from 61,668 reached 61,666, 61,665, 61,664 and 61,663. It used the same storage-price rule for each follow-up and allowed regrouping terms. The 61,663 file `b402cb136ea5d647` uses 2,519 copies. Starting with a 61,663 variant, a [four-expansion replay](lab/fresh-rank.json) reached 61,662, 61,661, a tie and 61,660 (`ee0fead721389541`). The first gain came directly from changing instruction order. The other two arose during follow-up walks.

Reopening copy times for every input at 61,660 saved another 16 points in 37 rounds. On this branch `4ffd7dec854ccda2` changed 77 input schedules and used 2,480 copies. It spent 10 less on copies and 13 less on output reads, at a cost of 1 more for multiplication reads and 6 more for additions. The [checked price certificate](packing/transfers/03075b4142338e2f576bac51021c4beb55d532cf58087593f579034e26c18ac6.json.gz) gives 10,578,110,399 / 171,600, which rounds up to 61,644 for this arithmetic order. An independent replay from [the saved price hint](packing/starts/ee0fead7-32.partial) reproduced the winning program byte for byte.

One more change to the order brought this branch to **61,642**. The first step of a sum repair walk with seed 4,124,164,385 produced `3225a4c2ca4aa228`. Its follow-up tied. The [new bound](packing/transfers/e3c73d9696db8462211ffeed5478faf0481c66140e61e322b3ba39e740430e83.json.gz) is 44,426,622,173 / 720,720. This also rounds up to the achieved score. Another round from the 61,642 schedule, seeded with 3,141,832,065, reached 61,641 with 2,512 copies (`548faadaa2186139`).

Reoptimizing unrestricted transfers changed ten input schedules and brought this branch to **61,638** (`5fc0115872c67422`). The 53rd round saved two units on multiplication reads and one on addition reads, with no change to the number of copies. [The price certificate](packing/transfers/4521ecdc05bcb0b74959db34404809363fc714b19182367545dd3f875a046952.json.gz) gives 111,059,348,303 / 1,801,800, which rounds up to 61,638 for this arithmetic order.

The next round of order changes, with seed 3,412,835,561, removed 21 copies and saved a point (`fbc5852d358a8af3`). Another pass over all transfer times changed four input schedules and brought the cost to **61,636** with 2,490 copies (`7c924c3c864fe1ab`). The [checked bound](packing/transfers/f3627520d9b00983779199e51fc13693211d0f928ac6051095dadfc23079ccf7.json.gz) is 5,922,973,051 / 96,096 for this order. See `root_best` in [the checkpoint](results/summary.json) for the corresponding endpoint. These independent programs and the two matched layouts reuse research ideas learned elsewhere. They are independent in terms of program ancestry.

## What the lower bounds establish

[The joint placement comparison](packing/transfers/cases.json) starts at 62,036 and fixes the sequence of multiplications and the output assigned to each addition slot. All four cases allow arbitrary assignment of addresses, re-pairing the contributions to each output, removing input copies and redirecting reads to earlier copies of the correct input.

| Allowed times for input copies | No partial-sum transfers | Partial sums can move between instructions |
| --- | ---: | ---: |
| Existing slots | 62,027 | 62,011 |
| Same slots plus 1,255 specified options | 62,001 | 61,994 |

Combining two lists into 2,421 distinct options with sum transfers enabled reaches **61,992** on the server program. A lower bound of 123,983/2 rounds up to that score. The corresponding experiment at 61,576 uses 2,640 options and remains at 61,576. The lists have a different size and depend on the input program.

The 1,255 new options in the table come from a screen of 27,473 candidates. Both expanded cases use exactly the same ordered list of input IDs and times. The fourth program uses 25 additional slots, omits 45 existing copies and moves five unfinished sums. It saves 42 against the starting file. The two individual benefits over 62,027 are 26 and 16. The combined benefit over 62,027 is 33, so nine points overlap.

The [price solver](packing/src/bin/rent.rs) assigns nonnegative rents to scarce storage at specific times. Temporarily remove each capacity constraint, charge its rent to every live value in that tier, and subtract rent times capacity. Every legal program then has adjusted cost no greater than its real score. Minimizing this adjusted cost over a superset of the possible programs therefore gives a lower bound. The floating-point solver proposes rents. The published bounds use exact arithmetic.

- [Input trees](packing/src/forest.rs) choose suppliers and optional copies. [The independent checker](treeproof.py) works backward through each input's events. [Sum paths](packing/src/relay.rs) can pay for copies of an intermediate result. A separate [reverse check](relayproof.py) prices the allowed ways to pair and move these values.
- The [61,576 transfer study](packing/transfers/cases.json) keeps product order and addition slots fixed. In addition to regrouping and moving sums, it allows the 512 input trees to use 2,058 extra specified copy times. Sixteen inputs may instead follow a plan with up to two concurrent carriers and arbitrary transfer times. The exact bound is 123,151/2 = 61,575.5. Every realizable score is an integer. The actual program costs 61,576, closing this restricted problem. A different sequence of products, a different assignment of additions to outputs or more choices for input placement can beat this bound.
- The price relaxation for the 62,001 case above reaches 62,000. The [SAT audit](orders/proofs/cases.json) asks whether a valid integer assignment can attain that cost. It rebuilds the constraints, checks proof steps using only earlier clauses and unit propagation, and checks a feasible program at 62,001. Both the unpruned and the pruned encodings rule out 62,000. The unpruned proof used 609 derived clauses and 681 source clauses. This depends on the correctness of the encoding. [The checker](orders/src/bin/tight/lrat.rs) does not certify the translation itself.
- [Execution-time experiments](packing/movement/cases.json) on the 61,596 program screened 59,883 changes and offered 52 per type. Moving selected products with their following additions gave a fractional bound of 369,557/6. Splitting on two of the moves gave four conditional optima of 61,596, 61,596, 61,598 and 61,598. Moving one of those pairs a single instruction less admitted 61,596 with both moves. The order of nearby copies mattered.
- [A second branching study](packing/cover/cases.json) on the 61,594 program offered 60 paired shifts. At most one demand for each raw input may shift. Conditioning on six of the shifts yielded 64 branches. Two independent calculations checked 22 price sets across all 64 branches and closed the restricted optimum at 61,594. A combination counted in this relaxation need not fit in actual storage. It is not a scored program.

- [Combining motion and copy placement at 61,576](packing/cover/combined.json) adds 2,058 specific copy sites to a model with 52 paired moves and a limit of two shifted reads per input. The first relaxation left a bound of 861,997/14. Fixing five move decisions split the model into 32 cases, of which four ask for three shifts of the same input. Eighteen price tables cover the remaining 28 cases. The weakest of the resulting bounds is 246,301/4, so the optimum stays at 61,576 across 3,940,649,673,949,184 shift patterns before capacity constraints.
- [The 61,574 schedule](packing/cover/projected.json) allows up to two moved demands per input among 60 proposed product and addition shifts. This gives 772,367,336,094,040,064 patterns before storage limits. The unconditioned relaxation gave 369,431/6. Splitting on four choices and taking the strongest of eight exact price bounds on each of 16 branches rules out an integer saving for this set of alternatives. The later records changed the schedule beyond these choices.
- [The 61,572 schedule](packing/cover/turns.json) allows any subset of 60 paired shifts under the two-demand limit. Fractional timing left a lower bound of 184,711/3. Fixing three choices produced eight cases. Nine price tables gave integer lower bounds of 61,572 or 61,573 in every case. The independent computation reproduced all 72 numbers. This excludes a saving across all 2⁶⁰ patterns in the model without running 2⁶⁰ individual searches.
- [Expanding the 61,572 test to 96 paired moves](packing/cover/wide.json) and allowing three shifted reads per input gives 2⁹⁶ possible patterns before memory limits. The screen scored 20,484 options and kept 96. The initial bound remained 184,711/3. Two separate algorithms reproduced the same 72 conditional bounds. Four branches have a lower bound of 61,572 and four have 61,573. This is a restricted optimum for the 96 selected moves. Different product orders and other insertions remain open.
- [Adding 1,889 input copy locations to those 96 pairs](packing/cover/expanded.json) lowered the initial bound to 369,419/6. Splitting on four choices and using 11 selected price tables alongside the original table yielded bounds of 61,572 on 12 cases, 61,573 on three and 2,585,993/42 on the last. Since the score is integral, this last bound also rules out 61,571. Rust and an independent checker matched on all 192 calculations. There is no strict gain in this expanded model.
- The [61,573 and 61,572 checks](packing/transfers/cases.json) fix the arithmetic order and allow sum transfers, two simultaneous copies for 16 selected inputs and 1,891 or 1,889 additional copy sites respectively. The exact lower bound equals each starting score within its restricted model.

The [verified archive](results/summary.json) is the source of achieved scores. Intermediate LP values, counts of possible labelings and proposed changes in individual windows are separate measurements.

## Search throughput

The live experiment loop runs in Rust. Matching the old program hashes allowed a timing comparison without rewarding a change in the search quality.

| Matched workload | Earlier driver | Rust | Ratio |
| --- | ---: | ---: | ---: |
| [Join 12 donor batches, four repetitions](rust/bench_stitch.json), search only | 43.073 s | 0.888 s | 48.50× |
| Same runs with independent scoring | 45.276 s | 2.271 s | 19.93× |
| [Fold 34,823 input-tree options](copies/rust/fold-benchmark.json) | 535.49 ms | 19.80 ms | 27.04× |
| [Ten tree sweeps](copies/rust/trees-benchmark.json) | 23.846 s | 1.464 s | 16.29× |
| [3,410 product shifts](copies/rust/benchmark.json) | 6.423 s | 2.244 s | 2.86× |
| [128 windows of width 12](windows/rust/benchmark.jsonl) | 73.97 ms | 6.75 ms | 10.96× |
| 512 windows of width 18 | 189.36 ms | 106.34 ms | 1.78× |
| 128 windows of width 31 | 434.39 ms | 339.82 ms | 1.28× |

The first two rows are totals across the same 48 checks, with all 48 digests matching. The 12 batches were selected from past wins. Their 218 donor appearances keep the original order. The copy experiments report medians, with both shift cases summed. The window rows are averages from four-worker runs. Both drivers in that comparison use the same C++ search, which takes most of the time on wide windows. See the [second copy run](copies/rust/benchmark-repeat.json) and [second window run](windows/rust/benchmark-repeat.jsonl). No row includes writing the SQLite archive. These elapsed times are specific to the workloads and to a shared machine.

Within Rust, [streaming the order constraints](orders/scaling.json) reduced total time over 350 matched SAT searches from 4,499 to 519 seconds and peak memory from 12.04 to 1.92 GiB. Search limits were reached in 85 and 36 cases respectively. Neither set improved the incumbent. A faster search can reach more decisions without producing a better program.

### Pricing alternatives for one multiplication read

The [timing record](packing/twist-speed.json) compares two Rust builds on the same 61,565 program and storage prices. The [updated search](packing/src/unlimited.rs) reuses the table of pending tiers between charges. When a single source can supply every requested tier at the next gap, the only distinction in the extra cost is whether that source is in tier 1. Keeping the two minima avoids repeating that search. Most proposals fail a cost check before any instructions need to be reconstructed.

| Order | Rust build | Elapsed seconds | CPU seconds |
| --- | --- | ---: | ---: |
| 1 | Original | 392.07 | 975.67 |
| 2 | Updated | 173.40 | 479.69 |
| 3 | Updated | 198.68 | 522.68 |
| 4 | Original | 358.92 | 983.71 |

Each run priced all 122,880 changes, then checked 30,720 swaps and solved an assignment problem for each of the 256 outputs. All four JSON reports matched byte for byte. Across the two runs per build this was **2.02×** as many changes per elapsed second and **1.95×** per CPU second. The three pinned CPUs were shared with other jobs. The comparison excludes integer recovery and final scoring. The [live view](http://100.120.137.42:8766/#evidence/throughput) also shows the individual rates.

### Improving the Rust inner loop

A [three-build timing comparison](lab/native.json) ran 12 searches four times each, rotating the order of the builds. The [driver](lab/src/bin/speed.rs) rejects differences in program hashes, scores, steps or other counters. Times are summed seconds for these 48 trials per build on the same loaded AMD Ryzen 9 9950X3D2 host. Both columns exclude archive writes.

| Rust build | Search with native checks | Including the external checks |
| --- | ---: | ---: |
| Original release | 128.44 | 133.93 |
| Target this CPU | 117.88 | 122.49 |
| Same target and faster inner loop | 109.64 | 114.63 |

This gives **1.17×** the original throughput in both measures. The third build finished the search portion faster than the original in all 48 trials and the checked portion faster in 47. The [solver](fragment/src/search.rs) handles the last multiplication of a sum directly, bounds scratch choices by the remaining budget and shares the first operand's placement across second-operand choices. Reversing the loads can help only if the first one fails before the second operand releases a slot.

The [differential test](lab/src/bin/differential.rs) compared two builds targeting the same CPU. All 16,384 traces matched exactly, including 16,276 extracted windows and 7,866 physical rebuilds. These comparisons test the acceleration, independently of whether a particular search direction is useful.

### Reusing prices while testing rotations

[Six matched runs](packing/rotation-speed.json) priced 152 rotations in 16 groups on a single logical CPU. Each needed 536 pricing rounds, including 111 full passes over flexible input copies. Both receipt hashes matched across all six runs after dropping elapsed times. The numbers include solver startup and file I/O.

| Rust implementation | First run | Second run | Average |
| --- | ---: | ---: | ---: |
| Independent price conversion for each family | 53.40 s | 54.77 s | 54.09 s |
| Share one price table and interval paths per round | 44.47 s | 44.21 s | 44.34 s |
| Also reuse identical read requests and skip unnecessary trace recovery | 31.88 s | 33.70 s | 32.79 s |

The final version ran **1.65× faster** than the first on this workload. The [input solver](packing/src/bin/rent/forks.rs) can omit the instruction trace when even the possible rounding error would leave the proposal too expensive. At every full pass it still compares the integer costs. [Replay instructions](README.md#test-groups-of-swaps-and-rotations) include both digest calculations. These are elapsed times on the shared research machine.

### Sharing work between swaps

In [six matched runs](packing/adjacent/timing.json), a Rust worker repriced the same [24 swaps](packing/adjacent/benchmark.json) in each mode on logical CPU 7. Both modes needed 204 pricing rounds and closed 23 cases within the 55-round limit. Removing the elapsed time field gave the same SHA-256 digest in all six runs, including the prices, bound and count of new plans at each round.

| Rust pricing mode | Run 1 | Run 2 | Run 3 | Median |
| --- | ---: | ---: | ---: | ---: |
| Separate runs | 154.51 s | 142.79 s | 118.55 s | 142.79 s |
| Shared block | 34.31 s | 38.21 s | 27.18 s | 34.31 s |

The **4.16×** median speedup measures this search stage. The [batched implementation](packing/src/bin/calendar/tune.rs) computes plans for the parent once. Within a block it reduces every adjustable price as far as the search permits, giving a lower bound for each input or sum. If an unchanged plan attains its bound at the proposed prices, another optimization cannot improve it. Otherwise Rust solves that subproblem again. Final integer checks run separately without this cache.

### Using one set of prices for more than one order

A [Rust change](packing/src/bin/calendar/reuse.rs) takes prices that worked for one order and tries them on other permutations of the same block. It recomputes the minimum fee for each affected input and output and keeps the remaining fees. A new search is needed only if the resulting bound still permits a saving.

In a [matched timing test](packing/rotations/timing.json) on logical CPU 10, each mode processed the same [360 orders](packing/rotations/benchmark.json) in a single batch. These are the first 360 eligible permutations in the five-instruction scan.

| Mode | Pricing rounds | Reused solutions | Time | Cases ruled out |
| --- | ---: | ---: | ---: | ---: |
| Shared parent plans | 1,961 | 0 | 265.37 s | 360 |
| Also share completed prices | 694 | 247 | 93.88 s | 360 |

This is a **2.83×** speedup on this sample. The initial bound and decision matched in every case. The new method found a stronger integer bound of 61,566 on 18 orders. All 720 final price tables were verified one at a time outside the timing measurement.

## Corrections and safeguards

- An early splice implementation read dictionary values in insertion order. It now retrieves each tier by its SSA index. Repeating the nine high-cost fallbacks after the correction matched the best parent at 61,817.
- A migration candidate used the opposite operand order in a multiplication. The Sutro checker rejected it even though the polynomials commute. The archive retains that rejection. The producer now checks the operand order, and a corrected run passed.
- A redundant initial solution supplied to HiGHS led to an objective inconsistent with the returned choices. I removed that start, added a cost check and repeated [all 33 affected experiments](packing/reruns.json) without presolve. The returned programs tied their parents. Separate presolve failures on feasible inventory problems led to a retry with presolve disabled. All 120 cases in the affected comparison were checked again. The score always comes from the executable program.
- Pricing two simultaneous input copies originally missed a cheap intermediate tier-one copy. The [forward](packing/src/pairpath.rs) and [backward](forkproof.py) searches now allow it. The counterexample costs 35 instead of 36. Rechecking the six earlier completed certificates preserved their conclusions.
- In two randomized packing trials, moving the last user of a raw input left a stale cost estimate, and combining equivalent inputs dropped a definition that a later operation needed. Both trials stopped before submission. The fixes recompute the minimum and retain the original exterior uses. The same 27-step trials now pass with scores 61,573 (seed 21469317 on `b55c583b`) and 61,572 (seed 21707242 on `1784a97a`).
- A transfer fee on a virtual schedule belongs at the last possible point before the next original event. I corrected that mapping and repeated the affected timing scans. Simultaneous input and arithmetic options give each event a private time. The log now uses that time when displaying fractional choices.

No search result here rules out a cheaper general program. The largest unresolved questions are which product orders admit better reuse, how to select productive equal-cost changes, and how often the benefits found on this family of related parents recur on independent starts.
