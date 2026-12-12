# Direct parity gains and exact tier assignments

Seven successive one-point improvements took a verified 61,596 program to 61,589. Two later searches on other archive branches reached 61,585 and 61,583. All nine used [line exchanges](EXTENSIONS.md#matching-product-identities-across-separate-cuts). One search found a direct saving in the exchange itself. Another found a saving during the final tier optimization. Seven found cheaper schedules after carrying earlier changes at the same score. Each child implements the full 16 by 16 classical product.

| Parent | Walk seed | Proposal | Child | Score | Where the saving appeared |
| --- | ---: | ---: | --- | ---: | --- |
| `43cb9b9be154e343` | 1399049 | 28 | `c3ab28c024b3255c` | 61,595 | Products [2941, 2951) |
| `c3ab28c024b3255c` | 1399441 | 16 | `6397a40193f1451a` | 61,594 | Products [3489, 3499) |
| `6397a40193f1451a` | 1399749 | 18 | `dffce53d29f704e4` | 61,593 | Rows 6 and 7 |
| `dffce53d29f704e4` | 1407189 | 38 | `7a8f1b8cd28475d2` | 61,592 | Products [3897, 3907) |
| `7a8f1b8cd28475d2` | 1413259 | 8 | `6bbb74924b91be4d` | 61,591 | Products [129, 138) |
| `6bbb74924b91be4d` | 1415049 | 57 | `c2264d6da87bec4e` | 61,590 | Products [3758, 3768) |
| `c2264d6da87bec4e` | 1417049 | 23 | `854b63b826f84ca2` | 61,589 | Exchange on tiers 3 and 4 |
| `2260e97cb36c239a` | 1421273 | 11 | `0976f03fe72a5733` | 61,585 | Products [3648, 3658) |
| `b44a6b4dbe15a431` | 1421378 | 53 | `2ea083f058ac7be2` | 61,583 | Products [3674, 3681) |

Product, instruction and line numbers start at zero. Proposal numbers start at one. Use the [build instructions](README.md#build-and-run) and the shared archive. [Extended records](extended.json) include full digests, the official bill, every winning setting and the complete reruns with individual options removed. The [first two walks](EXTENSIONS.md#two-consecutive-records) used ordinary mutations and line exchanges in roughly equal proportions.

## A direct saving of one read-cost point

The parity-only comparison below reached 61,593. To reproduce it and save the exact input of the improving exchange, run

```bash
bin=matmul/compounding16/fragment/target/release
dir=$(mktemp -d)
common=(--late --fork --through --varied --joint-bound --boundary-copies
        --sample 6 --sum-relays 1 --pool-outputs --chain-repairs --polish 10
        --delay 1 --check)
"$bin/ring" "${common[@]}" --parent 6397a40193f1451a --walk 18 \
  --width 7 --beam 155 --seed 1399749 --mask 33845248 --targets 124 \
  --flow 7 --focus 4 --span 7 --snapshots "$dir" --study 1
"$bin/sutro-fragment" --file "$dir/0018-before.ir" --kind parity --at 103 \
  --mask 2687 --width 5 --steps 1 --delay 1 --fork --late --beam 155 \
  --seed 3453853321677973687 --far 64 --slack 0 --cap 2 --bases 1 \
  --span 7 --mode 13835058055953269281 --jitter 80 --pressure 20 \
  --reassign 3 --delta 1 --ties --out "$dir/isolated.ir"
```

At cut 7372, values 7802 and 7788 carry A[6,1] and A[7,1]. They cost four and three per read, respectively. Their remaining uses require the same columns, but one name has four direct reads and the other has three. Exchanging these uses changes the bill from 25 to 24. Thirteen additional switches keep the output polynomials correct. The combined exchange changes 40 product identities. An exact assignment on tiers 5 and 7 reassigns 214 values at no extra cost and restores capacity. There is no local rescheduling in this final proposal.

The isolated result has digest prefix `565210bd83a51279`. Replacing the mask with 68223 requires a direct gain and gives the same result. With reassignment disabled, neither of those two capped searches finds the saving. After the ordinary exchange pass the full walk emits `dffce53d29f704e4` at the same cost. The previous 15 accepted proposals tested 1,785 follow-ups and carried 545 neutral edits.

## Reassigning the most values at the same cost

The next experiment asks the two-tier solver for a second objective. For each value v let x(v) indicate that v takes the cheaper tier. Let w(v) count reads and h(v) be a signed preference. Assign the cheap interval edge reward

```text
U = 1 + sum(abs(h(v)))
reward(v) = U * w(v) + h(v)
```

Every attainable difference in the secondary total is smaller than U. The same integral [minimum-cost flow](src/parity/restore.rs) therefore optimizes both objectives in order. With h = +1 on values previously expensive and −1 on values previously cheap, maximizing the secondary total maximizes the number of price changes. The test suite checks the weighted objective against exhaustive enumeration on 200 small networks, including infeasible cases.

`parity::ranked(&trace, lo, hi, &[])` returns the exact assignment for this objective, or accepts an explicit slice of signed 16-bit preferences in SSA order. Its result has the pair, edits and savings. The `walk::REASSIGN` bit adds one to three sampled pairs before the settlement pass. The `walk::VACANCIES` variant can give opposite preferences to cheap occupancy on either side of a column change. A prefix sum of the signed preferences on cuts gives each lifetime's weight. Other sampled objectives favor selected arithmetic result births or final outputs. Each pair is exact with the graph and other tiers fixed. The sequence of pairs remains a heuristic.

```bash
"$bin/ring" "${common[@]}" --parent dffce53d29f704e4 --walk 38 \
  --width 6 --beam 160 --seed 1407189 --mask 168062984 --targets 128 \
  --flow 9 --focus 135 --span 7 --snapshots "$dir" --study 1
```

There were 18 accepted ordinary and 18 accepted parity mutations. The walk made 7,561 tier changes including repeat visits, tested 4,596 windows and carried 1,922 neutral repairs. The last ten-product repair at instructions [10064, 10090) saves one addition read-cost point. The final child has 4,096 multiplications, 3,840 additions, 2,612 copies and a final read charge of 4,112. Removing maximum reassignment in a complete rerun tied the parent. Of eleven complete variants, only omitting the final pair pass after follow-ups reproduced this winner.

The original winning beam clipped two product layers. To check the same interval with a wider beam and unrestricted product span, run

```bash
for stage in before edited priced
do
  "$bin/sutro-fragment" --file "$dir/0038-$stage.ir" --kind run --at 3897 \
    --width 10 --beam 16384 --span 0 --delay 1 --late --fork --varied \
    --joint-bound --boundary-copies --sum-relays 1 --pool-outputs \
    --seed 25692622951483364 --jitter 19 --pressure 120
done
```

No layer hits this beam limit. The pre-mutation schedule and the ordinary mutation both retain 61,593. The input after the exchange pass permits 61,592 with digest prefix `085c96645060091d`. The complete winning walk also carries neutral edits from other windows, giving the different digest in the results table.

The [price controls](src/walk/study/prices.rs) isolate this effect more closely. The randomized tier walk changed 170 prices and left the repair unprofitable. The exact assignment on tiers 4 and 6 changed six more and made the repair profitable. Four of those six values were created or retired in the repair window. Projecting just the first two changes onto the edited graph works. Value 10356 moves from tier 4 to 6 and 10359 from tier 6 to 4. This assignment has the same total cost and remains physically feasible. Keeping only the other two changes, 10591 and 10594, also has the same total cost but the repair then fails to save a point.

## What enabled later savings

The next walks used preferences for the location of free slots or the number of changed prices. The exact command for any row is in [extended.json](extended.json). To repeat a study, select its seed.

```bash
"$bin/fragment-replay" --extended --seed 1413259 --study
"$bin/fragment-replay" --extended --seed 1415049 --study
"$bin/fragment-replay" --extended --seed 1417049 --study
```

* **61,591** used the free-slot objective. Eight accepted proposals carried 424 edits, made 1,843 tier changes and tested 920 follow-ups. The nine-product repair at instructions [305, 330) traded one extra copy read-cost point and one extra addition point for three fewer multiplication points. It was already available before proposal 7. Two of three uniform follow-up runs also reached this score.
* **61,590** used the same objective and direct probes for positive exchanges. Fifty-three accepted proposals carried 2,462 edits, made 9,387 tier changes and tested 5,773 follow-ups. The strict repair at [9675, 9699) became feasible after the final randomized exchange of 306 prices. The subsequent assignment on tiers 9 and 11 changed another 47 and retained the gain. Removing the direct probes reproduced the winning digest. They draw from a separate random stream.
* **61,589** used the maximum-change objective and six accepted three-line permutations. The last line exchange used inner indices 4 and 5, changing 272 products. Of the 36 neutral repairs that followed it, one by itself enabled a cheaper final assignment. The repair at [9611, 9634) reduced the number of reads of A[3,6] on tier 3 from seven to six. Exchanging its price with A[2,8] on tier 4, still read seven times, saved a point. The isolated digest starts with `8ce3cb26f916f16e`. All 12 complete flag variants tied the parent. The [persistent operand search](EXTENSIONS.md#persistent-operands) can make this same saving in a single solve.
* **61,585** and **61,583** came from 61,586 and 61,584. Each accepted two exchanges of paired partials. The strict repairs at [9393, 9420) and [9443, 9462) first appeared after repricing proposals 9 and 40, respectively. Both full walks tied their parents when paired partials were disabled. In each case one of three uniform follow-ups also reached the score.

## Matched trajectory controls

The [study driver](src/walk/study.rs) records only accepted proposal frames. A frame includes the graph before the proposal, after the mutation and after tier exchanges. It also records the original random state of each stage, attempted follow-up product starts and the surviving edits. The following options to `ring` require one walk. Add `--check` to validate the retained control programs through the independent checker.

| Level | Additional measurements |
| ---: | --- |
| `--study 1` | Probe the winning product ranks or direct exchange at the three stages of every frame. Isolate price changes, terminal optimization or the final repair as applicable. |
| `--study 2` | Replay complete walks with omissions such as tier exchanges, neutral carry, parity, ordinary proposals or the secondary score. |
| `--study 3` | Omit the mutation of one accepted proposal at a time. |
| `--study 4` | Also omit one set of follow-ups at a time. |

The omitted-mutation runs retain the same exchange and follow-up opportunities. Each stage receives its original random state and each follow-up plan uses the same attempted starts as its corresponding frame. The modified graph can alter eligibility, the sampled edits and which products occupy those ranks. These comparisons differ from `--audit 3`, whose control arms test each round independently, and from complete flag variants that let the random stream and the sequence of accepted proposals change.

```bash
"$bin/fragment-replay" --extended --study
```

[study.json](study.json) contains the resulting digests and summaries. Replay verifies each digest over the full diagnostic sections and counts the independently checked controls. A shorter replay with `--seed` selects one row. The two right columns count single omissions that still reached the same score. They need not emit the same bytes.

| Score | Accepted frames | Checked controls | Omit one mutation | Omit one follow-up |
| ---: | ---: | ---: | ---: | ---: |
| 61,595 | 26 | 62 | 5 | 2 |
| 61,594 | 16 | 45 | 10 | 7 |
| 61,593 | 16 | 40 | 9 | 3 |
| 61,592 | 36 | 92 | 6 | 2 |
| 61,591 | 8 | 32 | 4 | 1 |
| 61,590 | 53 | 116 | 10 | 2 |
| 61,589 | 22 | 57 | 8 | 4 |
| 61,585 | 10 | 34 | 4 | 0 |
| 61,583 | 47 | 106 | 18 | 14 |

In all nine matched comparisons, removing neutral carry, parity, tier exchanges, the equal-cost secondary score, arithmetic copy tickets or terminal pricing tied the parent. The same happened on the six later walks when the ranked pair assignments were disabled. Removing the final tier pass retained the winning score on eight walks. This selected collection of rare successes cannot estimate an average effect. For example, proposals 10 through 16 were individually dispensable in the 61,594 case, where the repair was already possible immediately after proposal 9.

Use `--snapshots DIR` to save the three graphs per accepted proposal and `--precursor FILE` to save the last input to a follow-up. For a direct saving, the last follow-up can precede the winning proposal. Price diagnostics count differing entries of successive tier vectors. The graph can change at the mutation stage, so that count only has a direct interpretation as changed prices between stages of the same graph.

## The fixed historical inputs

[parity.json](parity.json) defines a comparison on five sets of 160 walks. Each set uses the same seed list, twelve rotating settings and a 52-proposal limit. The first seven walks start on 61,596, the next 56 on 61,595 and the last 97 on 61,594. These are the parent changes from the original mixed campaign. All comparison runs keep those historical inputs regardless of their own earlier results. Every emitted endpoint receives a fresh official check.

| Setting | Proposals | Follow-up probes | Carried edits | Improvements |
| --- | ---: | ---: | ---: | ---: |
| Mixed | 8,260 | 920,991 | 424,623 | 2 |
| Ordinary mutations only | 8,320 | 972,741 | 484,320 | 0 |
| Parity mutations only | 8,282 | 876,504 | 370,315 | 2 |
| Mixed, default equal-cost selection | 8,271 | 917,645 | 424,503 | 1 |
| Mixed, no neutral follow-ups carried | 8,320 | 931,413 | 0 | 0 |

The mixed replay matched all 160 original seed, score and counter rows, and both recorded winning digests. The parity-only arm produced an alternative 61,594 at seed 1399238 from the 61,595 parent, then 61,593 at seed 1399749 on the historical 61,594 parent. These two parity-only winners are independent. Default equal-cost selection produced another 61,594 at seed 1399077. These observations describe a selected campaign with shared ancestors and few wins. The comparisons use different numbers of solved windows and cannot establish general success rates.

```bash
"$bin/parity-cohort" --arm all
"$bin/parity-cohort" --arm parity --skip 106 --limit 1 --detail
```

The [driver](src/bin/parity-cohort.rs) verifies a digest over the ordered seeds, parent scores, endpoint scores, child SHA-256 digests and eight counters for each full arm. The counters are steps, attempted follow-up solves, exchange count, carried edits, ordinary and parity proposals, then ordinary and parity acceptances. A partial run checks its endpoints individually and prints its own summary.

## Three additional line exchanges

The ordinary [parity search](EXTENSIONS.md#matching-product-identities-across-separate-cuts) exchanges two line labels. Three optional extensions change the form of that exchange.

* `FUSE` combines two disjoint pairs on one axis. Their labels and arithmetic trees are separate, but the pressure released by one exchange can absorb an excess in the other. The candidate index uses blocks of 32 cuts. Every selected pair undergoes an exact combined pressure check.
* `BRANCH` computes the remaining product mask of each live raw alias from its future direct uses. A child created before the cut remains an independent branch. Equal remaining masks allow a branch swap even if other aliases are also live.
* `ORBIT` searches for a third homologous value at a common cut for every switch in a two-line dependency. The input permutations alternate direction on nested suffixes. The output permutations start with the inverse direction on the outermost subtree. The search requires nested or disjoint incidence sets and private switch endpoints. It evaluates both orientations and alternative tier choices. One rotation is implemented as two transpositions. The pressure calculation needs only the two strips between the three starts or the three ends.

The following bundled controls reach 62,035 without clipping a beam layer. They all repair [3100, 3113). The original labels also allow a saving in that small window, so these checks demonstrate feasibility of the larger transformations.

```bash
pair=(--kind parity --delay 1 --fork --late --joint-bound --boundary-copies
      --width 5 --steps 2 --beam 2400 --seed 1385001 --far 256
      --slack 1 --cap 96 --bases 5 --span 0)
"$bin/sutro-fragment" "${pair[@]}" --mask 4222 --at 293
"$bin/sutro-fragment" "${pair[@]}" --mask 16510 --at 325
"$bin/sutro-fragment" "${pair[@]}" --mask 33406 --at 309
```

| Case | Changed products | Observable detail | Child digest prefix |
| --- | ---: | --- | --- |
| Disjoint pairs | 384 | Pairs 293 and 275 | `7e6eb33d1a224e18` |
| Branches required | 192 | Seven branch exchanges | `e2f6befda9928b32` |
| Three-cycle | 288 | Columns 3, 5 and 1 | `f439ed2cfedc77a6` |

## Matching unions of partial sums or raw reads

Two partials of one dot product can coexist when their inner-index masks are disjoint. A different dot product may have the same union divided differently between its two partials. [FOREST](src/parity/forest.rs) exchanges both pairs at a shared cut, tries the two possible pairings and charges their combined pressure. Other arithmetic switches must avoid the exchanged terms. On the seed, the following exchange of rows 0 and 1 changes four products. The tier-2 excess at cuts [9063, 9072) is repaired at instructions [9055, 9079) for no change in cost. The digest starts with `9d5461e068f5ec82`.

```bash
"$bin/sutro-fragment" "${pair[@]}" --mask 262783 --ties --at 1
```

[PICK](src/parity/pick.rs) changes selected direct reads of a pair of aliases. The selected positions need not be consecutive. For each direct read, mark every product reachable through that read, including descendants of a copy. Construct a bipartite graph on the two lists of reads, linking any two reads that cover the same product position on opposite lines. Each connected component must move together. Discard components where a required position is missing on one side. The search tries each component, pairs of components and their full union. It keeps up to `--budget` choices for each input pair, ranked by read savings and a seeded key. Equal complete suffixes are already covered by other operators.

Both definitions must be available before the earliest transferred read. Changing which reads move can change the number of reads and the last use of each alias independently. The pressure calculation first accounts for any swap of the two birth prices, then shifts the two retirement events. The [test suite](src/parity/pick.rs) compares those events with recomputed lifetimes, including unequal counts.

```bash
pick=(--kind parity --delay 1 --fork --late --joint-bound --boundary-copies
      --width 5 --steps 2 --beam 2400 --seed 1385001 --far 256
      --slack 1 --cap 32 --bases 3 --span 0 --budget 7)
"$bin/sutro-fragment" "${pick[@]}" --at 513 --mask 1051263 --ties
"$bin/sutro-fragment" "${pick[@]}" --at 461 --mask 1051391 --reassign 3 --delta 2
```

The first example changes six products at inner indices 0 and 1 for the original cost 62,036, digest `4d9ca483b6209374`. Its three selections include masks 10 and 5, exchanging the second and fourth reads of one alias with the first and third reads of the other. The second changes 40 products of columns 12 and 13. It reassigns 284 values between tiers 5 and 7 and 96 between tiers 4 and 6. The follow-ups at [8787, 8803) and [8757, 8770) each save one point, giving **62,034** and digest `5ce02b2c3a6a8cbd`. Neither example clips a product layer.

On the second example, dropping reassignment retains 62,036. Disabling selected reads by changing the mask to 2815 reaches 62,035 with or without reassignment. These four searches use the same cap, though the available plans differ.


## Solving for nearby products that could share a value

A [projected parity search](src/parity/projection.rs) considers products from two different rows separated by fewer than `--width` ranks. If their inner indices agree, swapping the row label on exactly one of the products makes them share an A operand. If their column indices agree, the same change makes them contribute to one output. Column and inner-index exchanges give the corresponding alternatives.

Mask bit 2097152, `LINKS`, ranks feasible parity plans by such opportunities and requires at least one. Each link has weight

```text
min(16, 1 + price(left) + price(right)) * (width + 2 - distance)
```

A raw link uses the direct operand prices. A reduction link uses the product prices. The optional focused probes try windows containing both products in descending weight order. Ties in local cost may be retained when requested. A link is a possible reuse. The local scheduler still decides whether it fits.

Mask bit 4194304, `PROJECT`, adds combinations of zero-cost dependencies. The label flip of a product is the XOR of its initial flip and its flips in the selected dependencies. Each desired link therefore imposes one binary equation on the dependency choices. The solver processes these equations in priority order, retaining every consistent one, and can sample up to seven further orders with seeded weights. A small exhaustive test checks the priority rule. Another compares predicted links against the actual renamed products across all three kinds of line exchange.

```bash
for mask in 2815 2099967 4197119
do
  "$bin/sutro-fragment" --kind parity --delay 1 --fork --late --joint-bound \
    --boundary-copies --beam 32768 --seed 1487001 --span 0 --sum-relays 1 \
    --pool-outputs --varied --steps 3 --width 8 --slack 0 --delta 2 --ties \
    --mask "$mask" --far 128 --cap 4 --bases 2 --budget 6 --reassign 2 --at 173
done
```

At rows 10 and 13, ordinary parity and link ranking both retain 62,036. Projecting the equations changes eight product identities and creates 13 links. Reassigning 31 values on tiers 2 and 3 costs one point. The solves at [5935, 5960), [6718, 6749) and [3685, 3723) each save one. All three comparisons avoid beam clipping. The independent checker gives **62,034**, digest `bc5d4aee4e38ec8a`. The proposals are capped at four per pair in this experiment.

The outcome depends on the pair. Across all line pairs with beam 180 and the other settings above, ordinary parity reaches 62,033 and both link searches reach 62,034 on the same bundled seed. All three searches retain 61,576 on archive parent `ef617f63041784c7` at that beam.


## Joint price and reduction assignment

The [reduction flow](src/parity/dots.rs) keeps the instruction order and the set of values belonging to a selected pair of tiers. All raw reads and arithmetic reads outside the pair stay fixed. For one output, an eligible partial can be consumed at any later eligible read of that output. Since every arithmetic value has exactly one consumer, such rebindings preserve all products and the result.

The flow uses one unit per cheap address. In addition to the global timeline, each output has a timeline of eligible births and departures. A cheap birth enters the output's timeline and earns the ordinary read reward. A cheap consumption exits it. The capacity between events is the total number of eligible live partials there, so the implied inventory of expensive partials remains nonnegative. Departures at each instruction precede the new birth. The total live count at every global cut is unchanged. Bounding the idle flow as in the two-tier solver therefore enforces both capacities. Decoding the two inventories produces an explicit operand assignment.

The primary optimization is exact under these restrictions. The [small test](src/parity/dots.rs) compares both objectives against exhaustive matching and price assignment on 280 instances. `parity::dots::ranked` additionally accepts one signed preference per birth, with the same empty-slice convention as `parity::ranked`. `parity::dots::assign` accepts a graph whose tiers initially violate individual capacities and returns a count of changed prices and rewired reads. Verify the whole program after all such pairs have been assigned.

```bash
"$bin/sutro-fragment" --kind dots --first 1 --last 3 --mask 4 \
  --at 2890 --width 5 --seed 1512073 --beam 290 --span 0 \
  --delay 1 --fork --late --joint-bound --boundary-copies \
  --pool-outputs --sum-relays 1 --varied
```

With `--at`, the trial first merges the two tiers for a local schedule. Mask bit 4 prices the merged slot at the higher price. The low two bits control tie breaking. Zero prefers the incumbent, one draws seeded weights and higher values prefer changes. The example creates a temporary schedule costing 62,067 after optimal fixed-reader reassignment. Rebinding the reduction inputs lowers this to 62,065. The independent checker confirms digests `b5e13b69f2a4f57b` and `8f24a322c2d51267`. Both are worse than the starting 62,036, so the reported search score stays 62,036. Neither beam 290 nor 32,768 clips a layer. Without `--at`, the two assignments act directly on the parent.

A check of all 325 pairs among the first 26 tiers on each of three schedules found no improvement over fixed-reader assignment. The graphs were the bundled seed, `ef617f63041784c7` and a 61,578 precursor of `a62b7661`. Rebinding did help on a few provisional schedules. Of 6,528 admissible local schedules on the seed, two improved relative to their fixed-reader costs, including the example above. Among 6,492 on `ef617f63041784c7`, one improved from 61,626 to 61,624. None of the three results beat its original parent.


### Reassigning earlier reads and final raw uses

Mask bit 8 in `--kind dots` adds [raw alias assignment](src/parity/dots/aliases.rs). Each selected alias has one terminal read. The set of terminal read times stays fixed for each raw value, but any live equivalent alias within the pair can supply a given terminal read. Earlier reads can use the cheapest equivalent live alias, including those outside the pair. Every such outside alias keeps its original last use.

Between consecutive births and retirements of one raw label, the first available cheap alias earns all the available savings on earlier reads. The solver represents this with one rewarded unit of capacity and any remaining units at zero reward. Each raw birth already earns its terminal read reward. As with arithmetic assignment, the output of the flow is decoded into concrete operands and prices. The exhaustive test checks 180 small instances that include cheap alias lifetimes, earlier reads and fixed outside options.

```bash
for mask in 0 8
do
  "$bin/sutro-fragment" --kind dots --first 2 --last 4 --mask "$mask" \
    --at 3119 --width 7 --seed 1512189 --beam 290 --span 0 --delay 1 \
    --fork --late --joint-bound --boundary-copies --pool-outputs \
    --sum-relays 1 --varied
done
```

With fixed raw reads, the temporary schedule costs 62,041. The joint assignment lowers it to 62,039, digest `7c89efbc1b5460d0`. It remains more expensive than the bundled parent. Repeating the previous pooled trials gave 42 lower costs on the seed and 59 on the 61,576 parent relative to fixed-reader assignments. The following example recovers a tie on the latter, while mask 4 costs one extra point. Both example beams avoid clipping.

```bash
"$bin/sutro-fragment" --kind dots --parent ef617f63041784c7 \
  --first 1 --last 2 --mask 12 --at 4057 --width 7 --seed 1512105 \
  --beam 32768 --span 0 --delay 1 --fork --late --joint-bound \
  --boundary-copies --pool-outputs --sum-relays 1 --varied --ties
```

The independent checker gives **61,576**, digest `ca18bf85c134fa10`. The library entry points are `parity::aliases::ranked` and `parity::aliases::assign`.


## Cut prices and borrowed slots

[Marginal prices](src/parity/marginal.rs) treat two tiers as potential substitutes. For a lifetime on tiers `a < b` with `r` reads, write `d = (b-a)*r`. Heights on the cuts are relaxed against the following difference constraints.

* If the lifetime is cheap, impose `h[end] - h[start] <= d`. Reverse this inequality for an expensive lifetime.
* At a cut where the cheap tier has vacancy, the height may only decrease. At a cut where the expensive tier has vacancy, the height may only increase.

The cumulative positive and negative changes give the two prefix price arrays returned by `parity::marginal(p, a, b)`. Each lifetime is quoted at the lesser of the two read bills including the corresponding interval price. Subtract the cost of all available space to get a lower bound for this fixed set of lifetimes. The bounded relaxation may stop short of equality, so `Prices::new` reports the remaining gap. These prices do not bound a change of order or a change of readers.

The [beam](src/search/pricing.rs) may provisionally borrow `--slack` places from the other tier. It checks combined capacity after individual operations, including intermediate copies and additions. Its nominal cost ceiling still uses `--extra`. With positive `--weight`, ranking adds this percentage of the change in cut rents. With a negative weight, it charges its absolute percentage of one plus the old price only for slots in excess of the individual capacity. With zero, the ranking uses no cut prices. New cuts beyond the old window have zero price. This is a ranking heuristic. Bounds and route generation designed for the original tiers may exclude useful proposals when borrowing.

With `--cap K`, the solver retains up to K completed paths from the last beam layer. [Local assignment](src/parity/marginal/local.rs) compares those paths before the final choice. It fixes the reader labels and the prices of values crossing either end of the window, widened by `--far` old instructions on each side. At a cut with remaining capacities a and b and n flexible live values, the idle arc has capacity at most `a+b-n`. Inject or remove flow at each change in a. Every used value arc earns its number of reads. The result is exact for each restricted assignment. If no path has such an assignment the first heuristic choice still receives a whole-program trial.

Use `Prices::recover` to reconstruct provisional patches. Ordinary application may fail because the individual capacities have yet to be enforced. The two low mask bits select a tie policy. Mask 4 permits reassignment of arithmetic users and mask 8 includes raw reads too. The default 8 maintains the parent as a preference on price ties. With `--batch`, several disjoint proposals share one global assignment. The grouped rollback accounts for both the original and the new intervals of any changed operand.

```bash
for radius in 0 12
do
  "$bin/sutro-fragment" --kind marginal --first 1 --last 2 --at 485 \
    --width 4 --cap 48 --far "$radius" --slack 1 --weight -12 --extra 1 \
    --ties --mask 8 --beam 2200 --span 0 --delay 1 --late --fork --varied \
    --joint-bound --boundary-copies --sum-relays 1 --pool-outputs --seed 1553229
done
```

On the bundled seed, the first of 12 distinct terminal paths has a nominal gain of zero and costs 62,037 after assignment. With no padding the solver rejects the trial. With 12 extra instructions on each side it ranks the fourth path highest. Its nominal bill is one point higher, and the recovered program ties **62,036**, digest `91fcad5e1d0d42d1`. No layer was clipped. The tests also compare the moving-capacity solve to exhaustive assignment on 380 tiny inputs and the local accounting to full substituted graphs.

### Comparison on eight pairs

For each parent, solve 585 starts at stride 7 with the following command and tier pairs 1/2, 2/3, 1/3, 3/5, 4/5, 5/6, 9/11 and 12/13. The totals combine separate runs on the same initial parent. The savings cannot be added to make a new program. The independent checker accepted every emitted program.

```bash
"$bin/sutro-fragment" --kind marginal --parent ef617f63041784c7 \
  --first 1 --last 2 --slack 1 --weight -12 --extra 2 --mask 8 \
  --cap 16 --far 12 --batch --ties --width 7 --beam 200 --stride 7 \
  --span 0 --delay 1 --late --fork --varied --joint-bound \
  --boundary-copies --sum-relays 1 --pool-outputs --seed 1552047
```

| Borrowed slots | Weight | Paths | Padding | Retained on 62,036 | Summed savings | Retained on 61,576 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0 | 1 | 0 | 2,117 | 181 | 2,405 |
| 1 | 0 | 1 | 0 | 1,591 | 125 | 1,764 |
| 1 | 100 | 1 | 0 | 1,116 | 92 | 1,148 |
| 1 | −12 | 1 | 0 | 1,811 | 146 | 1,971 |
| 1 | 0 | 16 | 12 | 1,620 | 128 | 1,802 |
| 1 | 100 | 16 | 12 | 1,195 | 96 | 1,194 |
| 1 | −12 | 16 | 12 | 1,820 | 145 | 1,983 |

No run improved 61,576. The no-borrowing control produced the most retained patches. Comparing extra completions sometimes kept more proposals, at additional computational cost, with no consistent improvement in savings.


## Chronological assignment of raw reads

The [chronological solver](src/parity/strands.rs) selects direct reads over an entire pair of copy trees. For an inner-index exchange it does this on both input matrices. Each simultaneous live slot stores a binary label. Copies inherit their source label. A product can either preserve or exchange its line. The first occurrence of an opposite index records this choice and the second must agree. For example, when exchanging the two inner indices of a row of A, the opposite index is the output column.

Any earlier read may choose an active alias and pays its actual tier. When a last read retires a different live alias at the same tier, the other alias inherits its place in the remaining schedule. This changes neither tier's occupancy. The dynamic program tracks labels and the mask of changed product pairs, merging equal states by savings. It can also exchange the two original input addresses and complement every label.

The solver inserts an independent subset of the resulting masks into the parity system. A linear combination need not itself be achievable. The solver looks up the final XOR separately in each input table, rejects absent masks and substitutes the concrete routes. The mask `STRANDS` is 33554432. Using `UNSEEN` instead, 67108864, requires at least one selected mask outside the span of the ordinary uncharged suffix and branch exchanges. This compares a specific class of linear constraints. It does not exclude other ways to obtain the same program.

```bash
for mask in 2815 4197119 67111679 71305983
do
  "$bin/sutro-fragment" --kind parity --at 513 --mask "$mask" \
    --seed 1579011 --budget 12 --width 6 --cap 6 --bases 2 --far 128 \
    --slack 0 --steps 2 --beam 32768 --span 0 --delay 1 --fork --late \
    --joint-bound --boundary-copies --pool-outputs --sum-relays 1 \
    --varied --ties
done
```

| Raw method | Projected links | Score |
| --- | --- | ---: |
| Ordinary | No | 62,034 |
| Ordinary | Yes | 62,036 |
| Chronological with a new mask | No | 62,036 |
| Chronological with a new mask | Yes | **62,033** |

All four scheduling beams finished without clipping. The last trial changes 16 products, creates 55 possible links and saves one point at each of [3071, 3087), [3124, 3139) and [3175, 3190). The independent checker gives digest `25d0c1b6a52227bf`. The table search itself is bounded. It limits each partial cost increase to `--slack` and caps the number of states per event at 16 times `--budget` clamped to 64 through 2,048. Parity and focused scheduling retain their existing proposal limits.

The raw table replaces direct suffix and selected-user generation. It can combine with arithmetic forest exchanges. Direct searches reject combinations with required selections from the old picker, three-line rotations or fused line pairs.


### Retiring one alias early

The parity flag `RETIRE` (134217728) allows one exchange of the last reads of two different tiers per raw table. If the alias on the old tier a survives until b's original last use, the program needs one extra a slot and one fewer b slot throughout the interval. The table charges that interval and all later reads of the surviving alias. `--far` bounds its length. At least one such exchange is required in the selected assignment. The normal tier and schedule repairs then have to make the combination feasible.

On the same example, change the mask to 201329407, add `--delta 2 --reassign 2` and leave the other arguments unchanged. Ten products change identity. The proposal initially saves ten points, extending a tier 14 slot over [7011, 7016) and releasing a tier 15 slot. A tier 1/2 reassignment costs 14 points. Five scheduled intervals save six, for a net gain of two and an independently checked **62,034**, digest `52d115ffb4074498`. The ordinary method ties that score via different changes. Requiring a new chronological mask without cross-tier retirements stays at 62,036.

### Matching finite mask domains

The parity flag `MATRIX` (268435456) uses [direct equality propagation](src/parity/strands/matrix.rs) instead of the linear span of raw masks. A change to a product identity appears once in a row mask and once in a column mask. The solver propagates shared bits on which all remaining masks in one domain agree, rejects contradictions and branches among the surviving masks. A complete assignment meets every equality. The search caps domain sizes, keeps one implementation per mask and bounds branching by a node budget. The JSON reports `mask_nodes` and `mask_limits`.

```bash
for mask in 71305983 268438271 339741439
do
  "$bin/sutro-fragment" --kind parity --at 513 --mask "$mask" \
    --seed 1593013 --budget 8 --width 6 --cap 4 --bases 2 --far 128 \
    --slack 0 --steps 2 --delta 2 --reassign 2 --beam 32768 --span 0 \
    --delay 1 --fork --late --joint-bound --boundary-copies \
    --pool-outputs --sum-relays 1 --varied --ties
done
```

With a projected search for new links, the linear span gives no improvement. With finite domains and no link guidance, the result costs 62,035. Requiring a new mask and using projected links in the domain ranking gives **62,033**, digest `8def9f17036bf34f`. This trial changes 60 products, creates 188 possible links and finds three one-point savings. Removing the new-mask requirement leaves the same digest. The winning search hits its branch budget once. No scheduling layer clips. The independent checker accepts both improved outputs.


### Several incoming copies of the same input

Both search drivers accept `--alias-slots K`, encoded for library users by `Trace::with_alias_slots(K)` or `walk::alias_slots(K)`. By default K is zero. When a window would be rejected because products depend on different incoming copies of one raw label, K ≥ 1 allows a second extraction that tracks each definition separately. The original bindings occupy the first trial. With K from 2 through 15, [additional trials](src/bindings.rs) can reassign users between a pair of aliases. The scheduler must preserve earlier extant definitions, promised exports and all other operands. Each attempt charges its own reads and must fit in the original boundaries.

The extra trials apply to `solve` and `solve_at` on ordinary windows before timing expansion. Already frozen intervals, explicit changes to exterior assignments, and preparsed relays or transfers keep the original binding. The provisional cut-price solver uses only the first binding.

```bash
for slots in 0 1 15
do
  "$bin/sutro-fragment" --kind run --at 3996 --width 16 --seed 1604996 \
    --beam 380 --extra 0 --span 0 --delay 1 --fork --late --joint-bound \
    --boundary-copies --pool-outputs --sum-relays 1 --varied --ties \
    --alias-slots "$slots"
done
```

With K = 0 extraction fails. With K = 1 or 15, [10246, 10280) saves one point on the seed. Both programs score **62,035** and the checker gives digest `d721ce16386044db`. The two trials report 13 and 20 clipped layers respectively.

For a separate test, change the arguments to `--parent a15dd83b --at 1060 --width 20 --seed 1602060`. The first binding does not recover the parent's price. Allowing 15 bindings gives a checked **61,575** tie, digest `23b70e77797ae46b`, with 37 clipped layers. Across all starts at width 20 on this parent, additional definitions restore 277 formerly rejected regions. Searching the changed regions gave ties at 103 starts with the first binding and 105 with up to 15. There was no strict improvement.


### Packing windows after capacity repairs

The parity flag `PACK` (536870912) spends the focused scheduling budget on the repaired program. Previously a parity proposal that needed local overdraw repairs had no subsequent focused scheduling within the same proposal. The [window picker](src/parity/pack.rs) favors changed products on both sides of a single-use raw copy, new links, and the endpoints of intervals that change tiers. The first pass spreads candidate starts across the schedule. The remaining budget permits closer starts and different widths. The interval solver maximizes the total savings of a set of disjoint windows, breaking ties by a seeded preference for changed orders. The wider windows and later timing both affect the outcome.

```bash
for mask in 339741439 876612351
do
  "$bin/sutro-fragment" --kind parity --at 513 --mask "$mask" \
    --seed 1579011 --budget 12 --width 6 --cap 6 --bases 2 --far 128 \
    --slack 0 --steps 2 --delta 2 --reassign 2 --beam 32768 --span 0 \
    --delay 1 --fork --late --joint-bound --boundary-copies \
    --pool-outputs --sum-relays 1 --varied --ties
done
```

With the same budget of 12 windows per proposal, the baseline reaches 62,033 and packing reaches **62,031**, digest `505c82ec42ef88f2`. Both hit one mask search limit. Neither clips a scheduling layer. The winning assignment changes 66 product identities. It saves one point at each of five intervals. The independent checker confirms both totals. For `--beam 170` the two totals repeat, with 60 and 277 clipped layers respectively.


## Why a 61,574 walk improved

The shared lab's `project_priced` run from `06170491731faa31` found `ace7498f48017841` at proposal 24. This [walk replay](src/walk/study/replay/tune.rs) reproduces the full digest with the fragment driver. Run against the restored archive.

```bash
dir=$(mktemp -d)
recipe=(
  --parent 06170491731faa31 --jobs 1 --walk 29 --late --fork --through
  --varied --joint-bound --boundary-copies --sample 6 --sum-relays 1
  --pool-outputs --chain-repairs --polish 10 --delay 1 --width 6
  --beam 170 --seed 26628577 --mask 31886676357128
  --targets 115 --flow 6 --focus 263 --span 0
)
"$bin/ring" "${recipe[@]}" --study 1 --snapshots "$dir" --check
"$bin/ring" "${recipe[@]}" --study 4 --check
"$bin/ring" "${recipe[@]}" --study 1 --price-study 3 --check
```

The first command saves every accepted proposal before the edit, after the edit, and after the tier exchange. There were 23 accepted proposals, including 11 cut-price batches. The second runs the existing matched omissions. It verifies 68 distinct controls. Skipping any one of batches 1, 3, 4, 5 or 7 loses the gain. Skipping any one of the other six preserves it. Disabling parity, projected links, ordinary edits, tier exchanges or neutral carry also loses the gain.

The last command takes several minutes. Its `price_study` section holds 158 trajectories. The checker verifies 70 distinct controls including standalone window results. The accepted frames, original proposal draws, tier pairs, exchange draws and follow-up starts stay fixed. Arms differ only in how they process the cut-price batches. Every arm advances its own full schedule. The controls measure sensitivity of this particular successful trajectory. They do not measure a win rate across fresh seeds.

| Level | Intervention in each specified batch | Final score |
| ---: | --- | ---: |
| 1 | Original settings | 61,574 |
| 1 | Skip the batch, keep the exchange and follow-ups | 61,575 |
| 1 | Keep only the first terminal path, with the original prices and starts | 61,575 |
| 1 | No added padding for assigning local tiers | 61,574 |
| 1 | Zero cut weights | 61,575 |
| 1 | No borrowing | 61,575 |
| 1 | No nominal cost increase | 61,575 |
| 1 | Keep raw readers fixed, reassign arithmetic readers | 61,574 |
| 1 | Keep both reader classes fixed | 61,575 |
| 2 | Keep only the first terminal path just at step 5 or just at step 10 | 61,575 |
| 2 | Do that at any one of the other nine batches | 61,574 |

Level 3 also disables weights, borrowing or padding one step at a time. It then tests the 46 starts where local assignment actually chose a different terminal path. The `choice` column counts from zero. On step 5, eight starts change. Among those, enabling reranking only at 73 succeeds. Removing it only there fails. On step 10, 16 starts change. Enabling reranking only at 3222 succeeds. Removing it at 3222 or at any one of 13 others fails. The two starts are far from the final window. Even proposals later discarded can affect the batch assignment. Many of the omissions on step 10 give the same changed digest.

### An earlier repair on the same path

An independent probe checks the winning product ranks [3897, 3907) on every accepted schedule until the first saving. It never feeds the result back into the walk. The first strict result is immediately after step 14's inner-index exchange, ten proposals before the original endpoint. That proposal changes 34 products and repairs two overdrafts at [9969, 10002) and [10003, 10035). The new alias chain at [10098, 10110) supplies B[5, 14] through tiers 1, 2 and 1. The successful follow-up collapses those three copies to one.

```bash
for phase in before edited
do
  "$bin/sutro-fragment" --kind run --file "$dir/0014-$phase.ir" \
    --at 3897 --width 10 --beam 32768 --span 0 --delay 1 --late --fork \
    --varied --joint-bound --boundary-copies --pool-outputs --sum-relays 1 \
    --pressure 60 --jitter 19 --seed 19485373511920960
done
```

The first probe finds no saving. The second gives a verified 61,574, digest `783b7d27c5a952c2`. Neither clips a layer. At beam 170 the second result also scores 61,574, digest `489f631e744d7cc5`, with four clipped layers. The window spans [10096, 10123) at step 14 and [10096, 10122) at step 24.

The following control starts directly from the pre-edit graph. The second mask enables packing inside parity and reaches **61,574** in one proposal, digest `b5670a626c83ae43`. It chooses the new raw-copy chain as the first of six follow-ups. The baseline remains at 61,575. These are retrospective tests, as the priority for raw chains was motivated by this example. The independent checker accepted both programs. The packed run clips 93 layers across all proposals.

```bash
for mask in 23071423 559942335
do
  "$bin/sutro-fragment" --kind parity --file "$dir/0014-before.ir" \
    --mask "$mask" --mode 13835058055953269281 --beam 170 --at 581 \
    --delay 1 --late --fork --jitter 170 --pressure 20 \
    --seed 6991111635122279871 --budget 6 --width 8 --cap 2 --bases 2 \
    --far 128 --slack 0 --steps 3 --span 0 --ties
done
```

## Rechecking a specified window on each accepted state

A [matched probe](src/walk/study/replay/tune.rs) tries the same strict product interval before the edit, after the edit, and after the first price exchange. It stops reporting on each trajectory at the first successful phase. No probe changes the walk. The default probe uses beam 271, span 0, jitter 19, pressure 90 and six alias assignments. It takes the diversity, joint bound, boundary copy, output pooling and sum relay settings from the walk. Override its beam and alias limit with `--probe-beam` and `--probe-slots`. The library also exposes `Study::repairs(round)`, the ordinary follow-up patches relative to the corresponding priced snapshot, before the final exchange.

```bash
common=(
  --jobs 1 --late --fork --through --varied --joint-bound --boundary-copies
  --sample 6 --sum-relays 1 --pool-outputs --chain-repairs --polish 10
  --delay 1 --width 6 --beam 170 --targets 115 --flow 6 --focus 263 --span 0
)
"$bin/ring" "${common[@]}" --parent 30319ac63e4e65be --walk 16 \
  --seed 13460686 --mask 5498397290504 --probe-study 4 \
  --probe-window 1068-1081 --probe-seed 3970905825641053497 --check
```

The [lab trajectory](../lab/after-edit.json) found **61,573** after edit 15. Rechecking its winning interval on every preceding phase shows it already works after edit 10, transforming `787df82de2c1e92d` into `651965883f57e63b` over instructions [2729, 2764). Seven layers clip. The ordinary endpoint still ties at 61,574.

Level 1 tests the original trajectory. Levels 2 through 4 add operator omissions, individual mutation omissions and individual follow-up omissions. Here level 4 gives 41 trajectories with 90 distinct independently checked controls. Every individual omission still exposes a saving at some phase. Removing all parity edits, neutral carry, flexible reduction reads or new links prevents this probe from finding one. Removing the secondary cost exposes a gain before edit 2. These are retrospective tests using a selected interval.

### A second priced walk

```bash
recipe=(
  "${common[@]}" --parent 5330b63df37b991e --walk 20
  --seed 11107061 --mask 31886676357128
)
"$bin/ring" "${recipe[@]}" --study 4 --check
"$bin/ring" "${recipe[@]}" --study 1 --price-study 3 --check
```

The walk ends at proposal 17 with **61,572**, digest `7347543d579d091c`. The first command checks 49 distinct programs across 48 matched comparisons. Omitting any of mutations 1 through 5 or mutation 16 loses the gain. Omitting any of follow-ups 1 through 6, 8, 13 or 17 also loses it.

The second command checks 43 distinct controls across 38 price comparisons. It probes [3849, 3859) and recovers 61,572 already after proposal 16. The strict patch at [9909, 9939) has no clipped layers and transforms `dcb98e0b074c4e21` into `a2fbcd76c754dce9`. Disabling the first price batch, at tiers 8 and 9, loses the gain. Disabling borrowing only in the second batch, at tiers 5 and 6 on step 7, also loses it. The original score survives either removing the completion lists or setting all cut weights to zero. The only changed terminal choice was at rank 168 in step 15.


The [order solver](ORDER.md#a-threshold-at-eight-instructions) independently recovers the last two gains with a bounded change to the operation order. It also establishes the smallest sufficient displacement and how many moves must exceed a smaller bound in each case.

## Alias regressions

Two stress cases in the lab exposed failures before candidate submission. [Transport](src/pair/transport.rs) now resets the price floor when an alias loses its last product and can later be reactivated. [Exchange assignment](src/exchange/assign.rs) now preserves all incoming names of the same symbol and updates the displaced lifetimes together. The original cases and two unit regressions pass.

```bash
common=(--jobs 1 --walk 27 --late --fork --through --varied --joint-bound \
  --boundary-copies --pool-outputs --chain-repairs --polish 10 --delay 3 \
  --width 6 --targets 115 --flow 6 --focus 263 --span 7 --alias-slots 4 --check)
"$bin/ring" "${common[@]}" --parent b55c583b0c88c6ce --sample 4 --sum-relays 2 \
  --relay 2 --beam 170 --seed 21469317 --mask 9039088078581772
"$bin/ring" "${common[@]}" --parent 1784a97abbe8aba5 --sample 6 --sum-relays 1 \
  --relay 1 --beam 126 --seed 21707242 --mask 9039087005364232
```

The independent checker returns 61,573 (`6ac8539721496647`) and 61,572 (`27d5ec3465804fc9`). A further 180 varied trials of 14 rounds each on `7347543d` passed, with 268,764 follow-up probes. These checks cover the sampled cases and are separate from the record replays.
