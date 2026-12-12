# Irregular exchanges between full rows and columns

`weave` is a second Rust executable in the [layout crate](README.md). It can change the row or column of each individual product while retaining each of the 4,096 required terms exactly once. Several modes also move multiplications in time.

On the archived **61,576** program `ef617f63041784c7`, selecting the exchange during scheduling yielded **1,846 equal-cost choices** across 10,886 eligible crossings. Choosing one exchange before scheduling yielded **489**. Neither sweep found a lower cost. The two searches cover different subsets, and the adaptive pass took more CPU time.

A small positive test on an earlier **61,586** program reached **61,585** after a four-product move and subsequent fragment repairs. Matched controls below show the influence of the starting program. A new pattern of products is useful for exploring the plateau, but its existence alone does not demonstrate a lower score.

## Reproduce the experiments

From the repository root, build the release binary. The optional `repair` feature includes the walk and follow-up operators.

```bash
export CARGO_BUILD_JOBS=3 CMAKE_BUILD_PARALLEL_LEVEL=3
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
dir=matmul/compounding16/layout
bin="$dir/target/release/weave"
cargo build --manifest-path "$dir/Cargo.toml" --release --locked --features repair --bin weave
"$bin" --help
cargo test --manifest-path "$dir/Cargo.toml" --release --locked --features repair -- --test-threads=1
```

The ordinary tests use a bundled program. To run a direct example independently of the shared archive, use a temporary work directory. This deliberately accepts a one-point increase to demonstrate a transfer. The independent alternative costs two more points than the seed.

```bash
SUTRO16_WORK="$PWD/matmul/compounding16/work/layout/seed-demo" \
  "$bin" --parent seed --pivot --trellis --at 1 --inner 0 --other 10 \
    --beam 20000 --budget 6 --expect e29848607209f437
```

The remaining examples need their parents from the [shared archive](../README.md). This command finds a permutation of twelve product positions. The independent plans for its two active groups cost three extra points. Sharing their slots keeps the original score.

```bash
"$bin" --parent ef617f63041784c7 --pivot --trellis --at 18 --inner 15 --other 15 \
  --folds 1 --slots 1 --relays --free 3 --beam 240 --budget 2 --seed 6300108 \
  --expect 4792af1a35c5c028
```

[Selected replays](weave_cases.json) store the full parent and resulting IR digests with arguments and expected decisions. [Whole sweeps](weave_sweeps.json) store every arm's arguments and a SHA-256 digest of ordered decisions and results. The [test](tests/weave.rs) defines the exact fields, including failed attempts. It ignores timing, search counters and archive sequence numbers. All replays omit submission flags.

```bash
cargo test --manifest-path "$dir/Cargo.toml" --release --locked --features repair \
  --test weave -- --ignored weave_examples --test-threads=1 --nocapture
WEAVE_CASE=projection,trellis cargo test --manifest-path "$dir/Cargo.toml" \
  --release --locked --features repair --test weave -- \
  --ignored weave_sweeps --test-threads=1 --nocapture
```

Unset `WEAVE_CASE` to replay every sweep. Each command runs one CPU worker. A run writes one JSON record per trial and a final summary. `patterns` counts attempted keys, including crossings without an eligible class. `feasible` counts reconstructed candidates reaching the scoring step, possibly several per key. `best` includes the parent. `--budget` admits a bounded provisional cost increase. `--submit` sends strict improvements to the shared archive, and `--keep N` permits up to N ties when submission is enabled.

## Matching an irregular grid

For a pair of rows, bit `M[k,j]` exchanges the two products at contraction index `k` and column `j`. A column pair instead uses the opposite row as its second coordinate. A line ID is `16*i+j` for two rows or `256+16*i+j` for two columns, with zero-based labels and `i < j`. The usual 91 pairs respect row groups of sizes 5, 5 and 6, and column groups of sizes 8 and 8. `--wide` removes those boundaries.

Each of the sixteen raw-input pairs prices a row of this grid. Each of the sixteen pairs of complete output reductions prices a column. Input states remember available carriers per tier and unresolved swaps. Arithmetic states hold a sorted multiset of pairs of logical output and tier. A first occurrence selects an owner, and the second must agree with the same swap bit. This gives each output exactly one product per inner index. Two held portions of that output therefore have disjoint support and may be added. A partial sum can move through a copy if `--relays` is enabled. Every arithmetic value has one eventual read, so its read cost is charged when the destination tier is chosen.

The [prefix representation](src/surface.rs) merges previously completed choices that reach the same live values, pending bits and cost. The [matcher](src/weave/factors.rs) turns a flat affine mask domain into binary equations. It projects the global system back onto the remaining domains, tightens cost bounds, and branches on residual alternatives. Sampling is bounded by `--draws`, `--nodes` and `--states`. A capped reduction search falls back to unchanged or completely exchanged labels. Reversing all 256 decisions only exchanges the names of the two lines.

On `6397a40193f1451a`, every one of the 32 domains for each of the 91 pairs was flat and affine at the original cost. The `grid` run reconstructed 105 partial permutations with a median of 32 moved positions. With extra slots and a one-point local allowance, 26 of 1,456 reduction tables offered a cheaper plan. The `spare` sweep reconstructed 109 feasible choices from 133 proposals and achieved no strict global savings. Competing claims on spare addresses are checked after reconstruction.

## A shared crossing

A fixed `--pivot` pools the reservation of one operand pair with that of one output pair. A multiplication may consume a carrier and leave its result in the released slot. The reverse trade is possible when folding partial sums. `--apart` gives each group only its original reservation and the allowed idle slots. The independent minimum can fail reconstruction if both groups choose the same idle slot. The shared solver uses a beam and can miss feasible assignments.

| Run | Parent | Crossings | Feasible | Equal cost after repairs |
| --- | --- | ---: | ---: | ---: |
| `swap` | `854b63b826f84ca2` | 23,296 | 510 | 510 |
| `hold` | `854b63b826f84ca2` | 23,296 | 21,307 | 21,307 |
| `joint` | `d685c8f91902899f` | 23,296 | 1,845 | 1,452 |
| `apart` | `d685c8f91902899f` | 23,296 | 1,883 | 1,526 |

The first two arms had no follow-up. In `hold`, labels stayed fixed and 124 proposals transferred cost between raw inputs and sums. In the last two arms, 299 crossings were feasible only in the joint search and 337 only in the separate search. Both accepted up to three provisional points and tried two rounds of repairs. Neither improved on the parent.

## Projecting two complete masks

The [projection](src/weave/factors/project.rs) removes both constraints at one crossing. It keeps the other thirty factors at zero or lower extra cost within their own reservations. A non-affine factor in this step is conservatively restricted to unchanged or reversed labels. The binary residuals of the two omitted domains classify the possible repairs. Zero denotes a solution already available to the original matcher. The class of changing only the crossing is handled by ordinary `--pivot`. Both classes are excluded here.

* `--pivot --project` chooses representatives of the remaining classes before solving for the carriers and additions.
* `--pivot --trellis` chooses the same kind of masks while scheduling. Its [trellis](src/weave/joint/trellis.rs) rejects a partial decision whose binary parity errors cannot be cancelled by any suffix. It retains pending decisions until their second occurrence. Once neither excluded class is reachable, histories can merge using the smaller set of parity checks for the thirty retained factors. Every returned mask has a complete grid extension.

On `ef617f63041784c7`, both methods considered 23,296 crossings, 10,886 of which had a new class. Both used width 240 and accepted up to two provisional points, without repairs.

| Search | Feasible | Equal cost | Equal cost only in this arm | CPU seconds observed |
| --- | ---: | ---: | ---: | ---: |
| Static, one representative | 2,478 | 489 | 105 | 23 |
| Trellis | 6,479 | 1,846 | 1,462 | 63 |

The two arms shared 384 equal-cost crossings. The trellis gave 1,840 distinct equal-cost IR digests and 338 moves of at least 100 product positions. Repricing its chosen masks independently failed to match five equal-cost results. The timings are approximate single-worker elapsed seconds on this machine. The tests compare the adaptive price with every legal fixed pair of masks for three small unpruned cases, including the final crossing where the usual symmetry bit is itself selected.

## Changing several coordinates at once

The [cube solver](src/weave/cube.rs) chooses two rows, two columns and two contraction indices. Each of the three roles A, B and C has four labels in that cube, with two selected occurrences each. For every role it considers the three perfect matchings of its labels, prices balanced assignments to each pair, and joins the projections that agree on all three coordinates. Each accepted assignment has eight distinct triples. Other products retain their original identities, and affected carriers and reductions can change outside the cube.

The aligned sweep on `dc0c2f1958dd5dfa` covered 15,680 cubes. At the original cost it found 29,335 one-axis and 819 two-axis orders, excluding full reversals. The two-axis orders occurred in 763 cubes. It found no three-axis order. Expanding the allowances produced eleven three-axis proposals, all rejected when the combined schedules competed for slots. The search covers only its specified pairing model.

The [product-site solver](src/weave/swap.rs) can pool up to six raw symbols and two complete reductions. It tracks the locations of all active aliases, asks for the cheapest surviving source on each read and retains maximal subsets of aliases at overfull tiers. It can insert a copy at a synthetic cut, insert a fold, or move a product onto a permitted arithmetic site. `--either` allows alternative product orders inside the motion bands. The search keeps a separate beam for each set of products left to place. Single-carrier suffix estimates order states, with no optimality claim. `--corridor` restores the old set of carriers outside the selected region.

On `ec4941bf6c777640` the solver tested all 3,088 pairs of products differing along all three axes and at most six ranks apart. The unique equal-cost direct result exchanged positions 2,885 and 2,890. It swapped the triples `(6,15,0)` and `(7,14,1)` in row, column, contraction order. The following commands replay that exchange and a four-product example. Product ranks are zero based.

```bash
"$bin" --parent ec4941bf6c777640 --swap --axes 3 --left 2885 --right 2890 \
  --corridor 38 --slots 2 --folds 1 --relays --free 5 --sites 31 --beam 176 \
  --budget 5 --seed 4218908 --vary --expect 64ad42285edb7d9a
"$bin" --parent ec4941bf6c777640 --swap --rectangle --pattern 0 \
  --left 3990 --right 4000 --corridor 24 --beam 64 --budget 6 --free 3 \
  --slots 1 --folds 1 --sites 5 --relays --slide 6 --dense 4 --either \
  --seed 4883001 --vary --expect 124f57ce328a600f
```

| Sweep | Keys | Priced within budget | Equal cost at end |
| --- | ---: | ---: | ---: |
| `three-axes`, fixed times | 3,088 | 84 | 1 |
| `slide`, six instructions of motion | 3,088 | 159 | 1 |
| `bridged`, fixed times with up to three repairs | 3,088 | 84 | 26 |
| `rectangle`, sample of four-product placements | 250 | 121 | 70 |
| `middle`, exchange the middle products | 693 | 60 | 1 |
| `free-order`, wider rectangle selection | 1,302 | 763 | 500 |

These use different coverage and budgets. None lowered this parent's score. A provisional estimate can exceed the reconstructed charge when the winning suffix did not read an alias. The solver removes dead copies and rechecks the exact program.

An optional [exterior move](src/weave/swap/exterior.rs) allows one outside interval at a time to trade storage tiers. Its entire lifetime must fit in the selected region. The move pays for all reads and changes the reserved capacity on every overlapping cut. On `ef617f63041784c7`, allowing exterior moves produced 115 ties in 693 rectangles, compared with 162 in the matched fixed-exterior beam. Six of those 115 used an exterior transfer. The `borrow` example moved value 9,729 from tier 2 to tier 1, offsetting one additional point of input cost. The larger choice set can push otherwise viable paths out of the beam.

## Moving a crossing

The [movable pivot](src/weave/swap/flex.rs) connects the projected masks to a search over two products and their shared third input. Other decisions still have to extend to all thirty retained factors. A canonical orientation leaves the direct pivot bit clear. During replay the solver also checks the fixed-time quote for the same masks. The reported `products` for this operator counts the two changed labels per set bit before any timing changes or normalization by a whole-line reversal. For example, 508 changed labels can differ from a whole-line reversal by just four positions.

On `ef617f63041784c7`, the `mobile-pivot` sweep of line 18 found 36 feasible and 10 equal-cost cases in 256 attempted crossings. With the bundled 62,036 seed, reversing the order of the two products at crossing `[1,9,7]` recovers the one point that the fixed schedule would spend. An isolated test checks both quotes and the resulting IR.

## Two perpendicular grids

A row pair and a column pair meet at four complete reductions with 64 products. The [crossed solver](src/weave/trees/crossed.rs) removes those two output factors from each grid and keeps the remaining thirty factors per grid. It chooses the row change from the original column and the column change from the original row. At each contraction index the four old products must map one-to-one onto four output cells. A four-bit occupancy mask rejects duplicate destinations. Twelve of the sixteen possible flip patterns are valid at one index. Simultaneously varying each flip with the other coordinate causes a collision.

The scheduler tracks four output labels in each partial sum, plus the two projection trellises. The two axes can leave their ordinary mask domains independently. `--axes 1` requires at least one such change and `--axes 2` requires both. Internal masks can include whole-line reversals. The reported `products` counts all changed triples by multiplication rank after reconstruction, including those reversals. `reordered` counts only changes of contraction index.

On `ef617f63041784c7`, 1,959 of 1,960 in-group pairs had a possible new class along an axis. With fixed slots and up to two points of provisional cost, `crossed` reconstructed 190 schedules. Two tied the parent, with line IDs `[89,5]` and `[222,6]`. The latter was the only affordable solution among 299 pairs eligible for a new class on both axes. It exchanges rows 13 and 14 for contraction indices 5 and 6 in columns 0 and 6, and swaps the same columns at those indices in rows 10 through 15. Eight of its 24 changed products switch both coordinates. Widening the search to all 14,400 pairs at zero provisional cost produced the same two pair choices. The beam never truncated these fixed-slot runs. The projection restrictions, original reservations and fixed slots still constrain them.

```bash
"$bin" --parent ef617f63041784c7 --crossed --rows 222 --cols 6 --axes 2 \
  --beam 240 --budget 2 --seed 6500902 --expect 11a48de8640343d4
"$bin" --parent ef617f63041784c7 --crossed --rows 35 --cols 174 --axes 1 \
  --folds 1 --free 3 --relays --beam 240 --budget 2 --seed 6500912 --vary \
  --slide 6 --dense 2 --either --expect 3e8b8ae070ebd425
```

With `--slide`, each read may advance as far as the last possible preceding copy of either input pair permits. Each selected raw input therefore remains available. A multiplication can pass unrelated products. With `--either`, it can also precede its immediate predecessor among the 64 products. When this happens the scheduler processes both trellis decisions together and keeps the skipped product's decisions pending until its deadline. These adjacent exchanges are disjoint.

The following sweeps used a beam of 240 per progress state and allowed one extra fold per product, arithmetic copies and free slots up through tier three. The first three arms kept the same seed and two-point provisional budget. Each tested all 1,960 pairs. The held arms kept the grid labels fixed, accepted no extra cost and allowed the product times to change.

| Sweep | Within budget | Equal cost | Equal with an earlier read | Equal with an adjacent exchange | Equal with changed contraction order |
| --- | ---: | ---: | ---: | ---: | ---: |
| `fixed-time` | 1,274 | 453 | 0 | 0 | 0 |
| `timed` | 1,320 | 448 | 226 | 0 | 7 |
| `adjacent` | 1,403 | 556 | 345 | 138 | 12 |
| `hold-motion` | 1,731 | 1,731 | 532 | 0 | 2 |
| `hold-adjacent` | 1,733 | 1,733 | 542 | 11 | 4 |

An earlier read requires a strictly smaller original operation index. The `advanced` array can also report replacing an old site by an insertion immediately before the same operation. None of these arms lowered the score. Up to two follow-up repairs on `timed` raised its equal-cost count to 944. The record in `crossed-repairs` distinguishes the original proposal from the score after repairs.

## Letting input lifetimes change

The [input scheduler](src/weave/trees/crossed/lifetimes.rs) keeps four complete outputs, 64 terms in total. With `--live-inputs` and `--either`, it can place any pending term in its timing window. The beam is divided by the number of terms left to place. A history needs only the pending term mask and the live partial sums. The original alias of each operand must already have been written.

Each raw carrier has a last read by an unselected operation and a set of selected readers. After the last unselected operation it can retire as soon as the last selected reader fires. If that happens early, its tier can hold a sum. If it happens late, the scheduler charges an extra slot until the read. Between two decision sites a refund must apply throughout the interval, while a charge at even one cut requires room. This conservative rule can reject a feasible schedule. The `usage` counters report the number of scheduling intervals using released slots for arithmetic and reserving extra slots for delayed readers, summed over slots.

On `ef617f63041784c7`, all four runs allowed six instructions of movement in either direction, two extra nearby sites per direction, a beam of 144 and no cost increase. Each tie in a given row had a distinct resulting IR hash. No run found a lower score.

| Four outputs | Groups | Ties | Changed product labels | Changed contraction order | Used a released slot |
| --- | ---: | ---: | ---: | ---: | ---: |
| `lifetimes` at a row/column intersection | 1,960 | 1,022 | 964 | 686 | 987 |
| `refetch` at the same intersections | 1,960 | 1,017 | 960 | 680 | 982 |
| `lines` on a common row or column | 2,640 | 2,115 | 2,013 | 1,129 | 1,986 |
| `neighbors` from nearby multiplications | 1,410 | 199 | 193 | 153 | 199 |

The last three runs also allowed reading a cheaper alias held for another operation. The optimistic discount affected the beam. None of their final schedules used this option. `--groups lines` enumerates sets of four in the original groups. `--groups near` starts at each multiplication and takes the next four distinct outputs, then removes duplicate sets. The solver can also accept four explicit output IDs.

```bash
"$bin" --parent ef617f63041784c7 --crossed --hold --live-inputs --rows 4 --cols 172 \
  --folds 1 --relays --free 3 --beam 144 --budget 0 --seed 6500912 --vary \
  --slide 6 --dense 2 --either --expect 5615fc4ecf1ed043
```

## Deleting a capture

A [copy contraction](src/weave/trees/crossed/lifetimes/contract.rs) chooses a terminal input copy whose readers all belong to at most four output groups. It removes the copy and assigns these multiplications to the predecessor. For `n` reads, predecessor tier `a` and copy tier `b`, the initial read cost changes by `n(a-b)-a`. The last subtraction credits the read that created the copy. The predecessor often has to live longer. Other selected outputs are chosen for overlapping reservations in its tier or nearby activity. The `--collapse` limit applies to this initial change, before retiming.

To concentrate the beam, `--corridor N` requires the original pending-product set, partial-sum multiset and arithmetic charge at sites outside the interval from the old copy to its last reader, expanded by N instructions on either side. The selected sums can still contain different subsets of terms. Each output must recover all sixteen terms exactly once.

`--pool` allows an input that would overfill one tier to borrow a slot from the other. The [two-tier flow solver](../rust/src/flow/pooled.rs) then assigns every lifetime in both tiers and charges the actual read cost. The unpriced proposal and the final allocation must each fit the specified budget. The `fixed` quote applies the deletion and exact tier assignment at the old arithmetic times. A `fixed` quote that strictly improves on the parent and beats the retimed candidate is preserved.

All of the following runs started from `a15dd83b1973034e` at 61,575. A trial is a copy and one set of four outputs. The first pair used a zero allowance on the direct read change. The remaining arms allowed up to two points. The last two used a provisional cost budget of four and tried up to two follow-up repairs. The corridor was 24 instructions when enabled.

| Sweep | Trials | Priced within budget | Ties before repair | Ties at end |
| --- | ---: | ---: | ---: | ---: |
| `drop-wide` without corridor | 256 | 0 | 0 | 0 |
| `drop-local` | 256 | 6 | 6 | 6 |
| `contraction` | 1,006 | 6 | 6 | 6 |
| `drop-repairs` | 1,006 | 307 | 6 | 217 |
| `pooled-contraction` | 1,006 | 333 | 9 | 246 |

No arm improved the score. The fixed-time deletion tied in 69 of the 1,006 pooled trials. Several sets of outputs use the same deletion. In 37 of the 246 final ties the program had fewer total copies than the parent. Repairs can introduce copies again. The two examples below show a direct tie and a case where pooling alone would cost 16 extra points, retiming reduced that increase to one, and follow-up repairs recovered the parent score.

```bash
"$bin" --parent a15dd83b1973034e --crossed --hold --live-inputs --collapse 2 \
  --carrier 4443 --outputs 164,196,212,244 --corridor 24 --folds 1 --relays \
  --free 5 --beam 192 --budget 0 --seed 6501914 --vary --slide 10 --dense 6 \
  --either --refetch --expect 21b292ece644b3b8
"$bin" --parent a15dd83b1973034e --crossed --hold --live-inputs --collapse 2 \
  --carrier 5913 --outputs 175,222,254,255 --corridor 24 --folds 1 --relays \
  --free 5 --beam 192 --budget 4 --seed 6501914 --vary --slide 10 --dense 6 \
  --either --refetch --pool --bridge 2 --neutral --targets 82 --reach 8 \
  --relay-sum 1 --relay-raw 1 --expect 56356f41b7f720f9
```

## Moving captures

The [timing experiments](TIMING.md) let one or two copies change their placement and allocation during scheduling. A direct example on the bundled 62,036 seed saves one point. The controls include linked copies, captures spanning opposite panels and bounded prices for sharing two tiers.

## Matched walks

The `repair` feature can interleave these proposals with [fragment searches](../fragment). A fixed implementation seed determines separate streams for line moves, rectangles and follow-up searches. Equal seeds pair the starting conditions and follow-up budgets. The actual windows can diverge once a proposal changes the program. The walk stops on a strict gain.

The `rectangles`, `control`, `trellis-walk` and `quartets` sweeps start from `2260e97cb36c239a` with seeds 14,890,011 through 14,890,034. Each uses up to two stages with 19 follow-up steps per stage, concentrated in the last 768 multiplication ranks. All wins saved exactly one point.

| Move before the follow-up | Better than parent | Wins shared with control | Wins only in this arm | Wins only in control |
| --- | ---: | ---: | ---: | ---: |
| None | 16 / 24 | 16 | 0 | 0 |
| Up to three rectangles | 17 / 24 | 14 | 3 | 2 |
| Up to six trellis crossings | 15 / 24 | 10 | 5 | 6 |
| Up to three perpendicular pairs | 16 / 24 | 14 | 2 | 2 |

The rectangle arm changed product identities in 12 runs, the trellis arm in 22 and the perpendicular pairs in 17. These small differences do not establish an advantage. On the stronger `4792af1a35c5c028` program at 61,576, `late-control`, `late-trellis` and `late-quartets` each had **zero wins in 48 trials**. Across 192 stages, the second arm installed 158 grid changes and the third installed 82. Their 14,872 and 9,612 changed product labels respectively count repeated edits across stages. The evidence supports a larger set of equal-cost alternatives. It leaves the score benefit of these moves unresolved.

The `line-walk` and `line-control` sweeps start from `a15dd83b1973034e` at 61,575. They use 48 matched seeds with three stages of eight follow-up steps each. The first arm also installed one of three candidate line schedules at each stage. All 144 installs together changed 2,037 product labels, counting repeated edits. Neither arm scored below the parent.

See [interval scheduling and disjoint edits](STRIP.md) for a [45-point saving](REDUCTIONS.md) on the bundled seed and the two partial-sum copies at 61,572.
