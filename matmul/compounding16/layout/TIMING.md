# Moving input copies while scheduling four outputs

The [input scheduler](src/weave/trees/crossed/lifetimes.rs) can replan the timing of 64 products, four complete addition trees and one or two input copies. Two successive changes reduce the bundled seed from **62,036 to 62,034**. On the stronger archived schedules below these changes generated many equal-cost alternatives. None of the direct sweeps in this note lowered those scores.

## A reproducible one-point improvement

From the repository root, no archive restoration is needed for this example.

```bash
dir=matmul/compounding16/layout
cargo build --manifest-path "$dir/Cargo.toml" --locked --release --features repair --bin weave
bin="$dir/target/release/weave"
SUTRO16_WORK="$PWD/matmul/compounding16/work/layout/seed-demo" \
  "$bin" --parent seed --crossed --hold --live-inputs --folds 1 --relays \
  --vary --either --free 5 --beam 144 --budget 0 --seed 7501104 --slide 8 \
  --dense 3 --collapse 512 --corridor 16 --capture 5 --all-copies --forward \
  --carrier 7643 --outputs 168,172,188,248 --expect 52cc5ed039f9a993
```

Among the 64 selected products, positions 56, 57 and 58 issue in the order 57, 58, 56. This lets two products combine in tier one before the older partial sum is read. In the zero-based operation interval `[7126,7139)` the four additions originally paid 6, 4, 8 and 4 for their operands. They now pay 8, 3, 6 and 4. The total addition cost falls from 18,990 to 18,989. The other components stay unchanged.

Removing `--forward` and changing the expected prefix to `b957772bdca41719` reproduces a tie at 62,036. It makes the same product cycle and the same capture decision. Allowing external readers to switch sources changed which states survived the beam. The winning path used no such switch. This comparison therefore cannot establish that the wider search was necessary. The [seed tests](src/weave/trees/crossed/lifetimes/tests.rs) check both hashes, their prices and the arithmetic charges. In the complete `seed-cycle` sweep, one of 2,565 proposals improved the score and 1,334 tied.

## Copy choices

A [capture](src/weave/trees/crossed/lifetimes/capture.rs) copies an input from its predecessor. The scheduler removes the old definition and credits the corresponding read. It can write a replacement at a different cut in any tier through `--capture Z` or the old tier. Selected products read the predecessor until the replacement exists. The new copy then needs a slot through its last read. A separate state byte for each copy distinguishes pending, active and completed copies.

* `--redirect` also switches nearby selected readers of the predecessor.
* `--all-copies` permits readers outside the chosen outputs. They retain their times. The first is a deadline for the replacement, the last permits its release, and every read pays the replacement tier.
* `--forward` schedules a checkpoint at every outside read. A read before the replacement uses the predecessor, and the copy may become unnecessary. These checkpoints can also change the capacity estimates between decisions.
* `--paired N` permits two distinct inputs within N original operations. `--forked N` chooses a copy and its child. A child must read the new location of its parent. `--siblings N` chooses two copies of one predecessor, which must cover both groups until each is supplied.
* `--separate N` requires at least N multiplication ranks between related copies. Each gets its own scheduling neighborhood. Between them the old pending products, arithmetic tiers and live partial-sum labels are restored. Changes in input storage still count over the whole gap.

Each `capture` or `second_capture` array gives the original operation, insertion cut on the original timeline, old and new tiers, and selected readers still pending. The cuts on either side of the deleted operation are counted as the same original site. A moved pair below requires **both** captures outside those two cuts. The tables count proposals, including reconstructions identical to the parent. They do not count unique programs.

## Controls on 61,574

All arms below use `ace7498f48017841`. Each row fixes the same proposed copies, groups of outputs, random seed and beam size across its arms. The first row uses terminal copies only. The next covers all 2,650 input copies. The last two select captures at most twelve operations apart. The columns count ties before any follow-up repair.

| Group | Proposals | Normal capture | With redirect | With forwarding | Moved in forwarding arm |
| --- | ---: | ---: | ---: | ---: | ---: |
| Terminal | 734 | 189 | 146 | — | — |
| All copies | 2,650 | 1,105 | 859 | 1,364 | 398 |
| Independent pair | 1,200 | 226 | 148 | 417 | 31 |
| Linked pair | 960 | 322 | 78 | 593 | 133 |

Simply deleting the terminal copies without recreation tied in 13 trials. In the linked forwarding arm, 37 of the 593 ties redirected at least one exterior reader and 65 contained fewer copies. As in the single positive example, the changed beam and added checkpoints can affect the search even if the finished schedule retains every outside reader.

## Assigning two tiers together

`--share A,B` provisionally admits arithmetic and inputs under the sum of both capacities. Every value still has a provisional tier. The [interval solver](../rust/src/flow/pooled.rs) then assigns every lifetime in the pair. Only the exact cost and a physically colorable program are accepted. The provisional nominal bill can exceed the requested budget.

`--shadow` adds [marginal prices](../fragment/src/parity/marginal.rs) to the beam ranking. Each live sum and capture pays for the relevant interval. A released operand earns a credit only where a slot is usable throughout the interval. These are heuristic priorities for changed schedules.

The [bounded price solver](src/weave/trees/crossed/lifetimes/pressure.rs) adds a limit on each price using `--slope N`. Let h be cumulative cheap-tier prices minus cumulative dear-tier prices. For a lifetime `[s,e)` with r reads assigned to A, require `h[e] - h[s] <= (B - A) r`. Reverse this inequality for an assignment to B. A slack tier has zero price. Bounding adjacent differences in both directions limits each price while preserving those inequalities. If relaxation exhausts its visit budget, the solver uses the ordinary prices. The first field of `prices` reports whether a bounded solution was found. The others give the peak price and total variation of h.

The same 192 linked pairs produced 109 ties with separate capacities. All three bounded runs below found supporting prices. Smoothing reduced the largest charges. Simply omitting prices gave more ties in each of these comparisons.

| Tiers | Peak ordinary | Peak bounded | No prices | Ordinary | Bounded |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 and 2 | 2,076 | 1 | 27 | 7 | 6 |
| 2 and 3 | 418 | 1 | 64 | 4 | 41 |
| 1 and 3 | 812 | 2 | 51 | 18 | 22 |

On `ec6f72ad823295de` at 61,573, the 316 linked proposals near multiplication ranks `[760,1520)` allowed two extra points and up to two follow-up repairs. The ordinary copy and predecessor pool ended with 200 ties. Sharing tiers 2 and 3 gave 186, or 168 with unit-bounded prices.

## Distant captures

On `7347543d579d091c` at 61,572, each neighborhood extended 16 operations on either side of a copy. The two copies were separated by at least 128 multiplication ranks. Of 553 sibling pairs, 346 tied and 77 moved both captures. Of 333 linked pairs, 251 tied and 51 moved both. One linked pair spans ranks 19 and 4,025.

```bash
"$bin" --parent 7347543d579d091c --crossed --hold --live-inputs --folds 1 \
  --relays --vary --either --free 5 --beam 128 --budget 0 --seed 7501151 \
  --slide 8 --dense 3 --collapse 512 --corridor 16 --capture 5 --all-copies \
  --forward --separate 128 --forked 12000 --carrier 557 --partner 10892 \
  --outputs 49,53,62,63 --expect 64b532de8ab18bf1
```

## Testing the arithmetic change directly

The [fold selector](src/weave/trees/crossed/lifetimes/fold.rs) looks for `(prefix + A) + B` where A and B are nearby products. With `--fold-gap N` the two products are within N operations, the final add is within 2N of A and the capture is within N of the first add. That capture feeds one of the products or shares its source. `--fuse` marks the two terms in the live slots. They must merge with each other before meeting any other term, in a provisional tier cheaper than the old first add. Add `--fold-gap 8 --join 7639 --fuse` to the opening example to reproduce the gain under that constraint.

The [resident search](src/weave/trees/crossed/lifetimes/resident.rs) lets fixed values change tiers while the scheduler moves products. With `--resident A,B`, both endpoints of each eligible lifetime are in one capture neighborhood. A mask records which of these intervals use A. The rest occupy B. At each change, the scheduler releases retiring values before admitting new ones. A backward pass computes the lowest possible remaining cost for those intervals alone. The main beam also accounts for changing input and sum reservations. The interval tests compare all path costs against direct enumeration.

On `7347543d579d091c`, 1,406 matched trials used radius 8, width 144 and no budget increase. Without the fusion constraint there were 765 ties. Sixteen of them actually merged the terms in a cheaper tier. Enforcing the constraint found 60 such ties. Sharing tiers 1 and 2 globally yielded 19 ties of which 14 kept the cheaper tier after assignment. Allowing local assignments with `--resident` on pairs (1,2), (2,3) and (3,4) gave 60, 64 and 61 ties respectively. On the first pair, 26 ties actually moved outside intervals. The larger choice set can also lose a path at fixed beam width. On the bundled seed the 2,678 constrained trials yielded 373 ties and one improvement. Adding residents on tiers 1 and 2 yielded 292 ties and no improvement.

## Changing dependencies and reader assignments

`--rewire split` lets two linked copies read the original predecessor directly. `--rewire chain` connects two siblings. `--rewire reverse` tries a chain with the later copy first. Either copy can still disappear. `--divide N` orders the old external and selected users of both copies by instruction, then tries each new division that changes between one and N users. Each consumer pays for the source it actually reads.

Of 924 linked trials on `7347543d579d091c`, 581 tied in the original order, 15 when split and 49 in reverse. No split or reversed tie retained both captures under this budget. The `split-repair` and `reverse-repair` examples allow two extra points. Both restore the starting cost after repairs.

## Pricing the return to fixed times

`--restore` uses the next locked cut as a [target](src/weave/trees/crossed/lifetimes/restore.rs). A required future product cannot issue before this cut. For each output, the current terms plus the intervening products must supply every required token. Their surplus gives the necessary additions. A missing target token must pay at least its destination tier. If the additions and products cannot provide all the missing tokens, at least one copy is required per remaining shortfall. The solver rejects paths that cannot fit these operations and uses the charges to rank survivors.

| Schedule and selection | Trials | Baseline ties | Ties with endpoint bound | Baseline wins | Wins with bound |
| --- | ---: | ---: | ---: | ---: | ---: |
| 61,572 linked | 924 | 581 | 880 | 0 | 0 |
| 61,572 changed reader divisions | 1,835 | 107 | 255 | 0 | 0 |
| 61,572 forced merges | 1,406 | 60 | 128 | 0 | 0 |
| 62,036 forced merges | 2,678 | 373 | 714 | 1 | 2 |

The two winning trials reproduce the same one-point arithmetic gain with different output groups. Add `--restore` to the opening example, select `--carrier 7646 --outputs 91,172,188,204 --fold-gap 8 --join 7639 --fuse` and change the expected prefix to `0081821ea73c5da8` to see the second one.

## Comparing repairs on the same product ranks

`--supply N` permits a different predecessor of the same raw input even when its old last read is up to N operations before the copy. The scheduler accounts for extending that alias and releasing the former source. The proposed source must precede every old consumer. With N set to 64 and no debt, none of 1,673 trials at 61,572 or 1,461 at 62,036 found a tie or better.

With `--control`, the [repair routine](src/weave/trial.rs) also applies each pass to the parent. It uses the same ordered multiplication ranks, widths, solver settings and number of passes. The proposal determines the sample. The compatible patches can differ between the two schedules.

Allowing two extra points, two groups per predecessor and two repairs admitted 203 plans on the seed. Of these, 177 beat the original score, but just **three** beat the corresponding control. There were 172 ties and 28 losses against that control. The best modified score was 62,028 and the best control was 62,027. At 61,572, 309 plans qualified and 273 recovered the original score. All 309 controls tied the parent.

The same comparison for linked copies on the seed gave two wins, 249 ties and six losses among 257 feasible proposals. For forced merges there were six wins, 358 ties and 24 losses among 388 proposals. In the largest individual difference, `492954ca36a8cf03` reached 62,031 against its 62,034 control. The best control across the merge sample was 62,027. These selected improvements give little evidence for applying the change to every repair.

## Specifying which copy a product must read

The [reader exchange](src/weave/trees/crossed/lifetimes/trade.rs) takes products within `--trade N` old instructions of a capture. With `--ring 3` or `--ring 4`, each receives the next product's supplier around the cycle. With `--paired 16`, two swaps use distinct raw symbols. The two captures can be up to 16 instructions apart.

`--carry` moves the origins of the timing windows with the permutation. The normal `--slide` allowance still applies. With `--firm` the solver must actually use the proposed suppliers. The output field `aim` lists the requested sources and `delivery` pairs each realized source with the new cut. The source codes 0, 1, 2 and 3 denote a predecessor, the first capture, the second capture and an alternative supplier respectively.

On `7347543d579d091c` the paired experiment tried 2,314 groups. Requiring both exchanges produced 28 ties, all reversing both pairs in execution order. With flexible suppliers there were 64 ties, of which 23 used the requested routing. Among 1,280 three-product cycles on linked copies, requiring the routing gave 64 ties. The flexible solver found 122 ties, including 42 that used that routing.

## A second independent one-point gain

`--resident 1,2,3` permits simultaneous changes to three tiers with up to 13 slots in total. Each tier has a mask for the active intervals. Even between adjacent decision points, the search accounts for the highest occupancy of fixed values. Retiring intervals release their slots before new ones arrive at the same cut.

On the 61,572 schedule this gave 129 ties among 1,406 forced merges, one more tie than with all resident tiers fixed. On the seed, 710 of 2,678 proposals tied and three improved the score. The extra gain occurs in another section of the schedule.

```bash
"$bin" --parent seed --crossed --hold --live-inputs --folds 1 --relays \
  --vary --either --free 5 --beam 144 --budget 0 --seed 7501104 --slide 8 \
  --dense 3 --collapse 512 --corridor 16 --capture 5 --all-copies --forward \
  --restore --fold-gap 8 --fuse --resident 1,2,3 --carrier 2308 \
  --outputs 87,98,101,103 --join 2306 --expect 4eca05f1e30e33a4
```

The first merge moves to tier one. Value 2302 also moves from tier two to tier one. Values 2293 and 2295 move from tier three to tier two and 2294 takes the reverse route. Each reads once. Holding all four fixed, or allowing only one of the three tier pairs, gave 62,036 at this beam width. Changing the parent to the first result `52cc5ed039f9a993` and the expected prefix to `44851b9c980edfec` gives 62,034 after both changes. This second command uses the restored archive.

## Removing a transfer of a partial sum

The 61,572 parent contains two such copies. The [transfer selector](src/weave/trees/crossed/lifetimes/relay.rs) includes one of their outputs and selects nearby input captures with `--relay-gap N`. With `--retire` the scheduled tree must finish without the selected transfer. The field `final_relays` records all partial-sum copies after any follow-up repair.

In 1,540 local trials the unconstrained solver found 1,537 ties. Requiring removal found none at the original score. Giving the trial six extra points admitted 322 plans. With three repair passes and no new sum copies, 36 tied and kept output 68 free of a transfer. Allowing sum copies gave 136 ties. Of those, 26 kept the elimination, eight reinstated a transfer of output 68 and 102 reinstated one of output 164. The selected `relay-shorter` case, `2c2eb7652368ee7f`, has six fewer copies than the parent.

`--birth N` can add a new input capture for a suffix of up to N reads. The donor pays for the actual copy. The scheduler recomputes when the old source can retire. With `--birth 4` and required removal there were 56 ties in 8,008 trials. All 56 moved the final two reads of input 48 to a tier-two capture, with value 660 as the first reader. This releases tier four in time to write the sum for output 68 directly. Without requiring removal all 8,008 tied, though just four actually added a capture.

```bash
"$bin" --parent 7347543d579d091c --crossed --hold --live-inputs --folds 1 \
  --relays --vary --either --free 5 --beam 176 --budget 0 --seed 7501421 \
  --slide 10 --dense 3 --collapse 512 --corridor 16 --capture 5 --all-copies \
  --forward --restore --relay-gap 18 --retire --birth 3 --donor 48 \
  --carrier 662 --trigger 660 --outputs 7,39,55,68 --expect 95e7bd582bab03d8
```

The separate [interval scheduler](STRIP.md) confirms the same exchange with all internal operations free to move. It also checks the more expensive transfer at output 164 under explicit restrictions.

## Retrying temporary reader changes

Following the [trajectory study](../lab/src/turns.rs), `--trail N` enables a [walk observer](src/weave/trajectory.rs) that compares consecutive equal-cost schedules. It matches each product by output and inner index, then compares the order, cost and lifetime of the inputs it reads. Readers that change and then revert get higher priority. The top N distinct inputs get retries at their intermediate schedules. Only a strict improvement replaces the unmodified walk endpoint.

On `7347543d579d091c`, sixteen 17-step walks with and without this observer ended at the same sixteen hashes. Across 256 intermediate schedules, 160 linked-copy retries gave 61 changed plans within the budget and 57 ties after the local repairs.

See [replay instructions](WEAVE.md#reproduce-the-experiments), the [individual cases](weave_cases.json) and the [complete sweeps](weave_sweeps.json). The replay verifies ordered proposal fingerprints including the capture locations and the exact assignment costs.

See [interval scheduling and disjoint edits](STRIP.md) for a [45-point saving](REDUCTIONS.md) on the bundled seed and the two partial-sum copies at 61,572.
