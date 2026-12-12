# Coupled schedule and storage experiments

Two searches mixing ordinary windows with parity-constrained line exchanges reached **61,594** from 61,596. An earlier search reached 61,602 from 61,603. These were intermediate records in the shared experiment. The small examples below include six storage changes that require two different schedule repairs. Each repair increases its own local bill. Their combined cost is smaller than the saving from the assignments.

Build from the repository root using the [main instructions](README.md#build-and-run). The examples use `bin=matmul/compounding16/fragment/target/release`. Without `--parent` or `--file`, `sutro-fragment` reads the bundled 62,036 seed. Product and instruction indices start at zero. A range [a, b) excludes b. SSA value numbers start with the 512 inputs, followed by one value per instruction.

## Two consecutive records

These are the first two of seven successive one-point gains. [Direct parity gains and exact tier assignments](PARITY.md) covers the other five and subsequent archive branches.

The entries in [extended.json](extended.json) have the complete settings, child digests, checker breakdowns, comparisons and repair intervals. With the shared archive restored, replay either with `fragment-replay --extended --seed SEED --audit`. To reproduce the two main trajectories directly, run

```bash
common=(--late --fork --through --varied --joint-bound --boundary-copies
        --sample 6 --sum-relays 1 --pool-outputs --chain-repairs --polish 10
        --delay 1 --width 6 --mask 33845256 --check --audit 3)
"$bin/ring" "${common[@]}" --parent 43cb9b9be154e343 --walk 28 \
  --beam 170 --seed 1399049 --targets 115 --flow 6 --focus 260 --span 0
"$bin/ring" "${common[@]}" --parent c3ab28c024b3255c --walk 16 \
  --beam 160 --seed 1399441 --targets 128 --flow 9 --focus 135 --span 7
```

| Observation | First walk | Second walk |
| --- | ---: | ---: |
| Parent score | 61,596 | 61,595 |
| Child score | **61,595** | **61,594** |
| Child SHA-256 prefix | `c3ab28c024b3255c` | `6397a40193f1451a` |
| Accepted ordinary mutations | 16 | 8 |
| Accepted parity mutations | 10 | 8 |
| Tier changes, including repeated visits | 2,081 | 2,566 |
| Neutral follow-up edits carried into later proposals | 1,146 | 794 |
| Follow-up probes | 2,795 | 2,040 |
| Saving interval in the final proposal | [7582, 7604) | [8994, 9013) |
| Copies in verified child | 2,587 | 2,577 |

Both runs saved one point on a ten-product follow-up after an ordinary mutation. Each comparison below starts on the respective parent. Complete reruns retain the original step count unless specified. The two records were selected from a search, so the comparisons are descriptive and cannot establish how often this combination improves other schedules.

| Complete rerun | First walk | Second walk |
| --- | ---: | ---: |
| Ordinary mutations only or parity mutations only | 61,596 | 61,595 |
| Default equal-cost path selection | 61,596 | 61,595 |
| No neutral follow-ups carried between steps | 61,596 | 61,595 |
| No arithmetic staging tickets | 61,596 | 61,595 |
| Fixed terminal prices | 61,596 | 61,595 |
| Disable the three tier-pair passes of the walk | 61,596 | 61,595 |
| Disable repricing inside parity proposals | 61,596 | 61,595 |
| Stop after a single proposal | 61,596 | 61,595 |
| Disable only the final pair pass after follow-ups | 61,595 | 61,594 |

The last comparison reproduced both winning digests exactly. Changes in other settings can change subsequent random draws. A second comparison reused the recorded proposal seeds and follow-up starts without carrying the control repairs into later rounds. Both parents held their scores on the unchanged schedule, with exchanges alone, with mutations alone, and with either mutation family plus exchanges. On each realized trajectory the checks before the final exchange and one of three equally sized uniform follow-up samples also achieved the lower score. This limits how much credit can be assigned to the start ranking or the final exchange.

## An earlier recorded walk

[extended.json](extended.json) keeps the 61,603 parent, the exact settings, the verified child and the controls. With the results archive restored, run

```bash
"$bin/fragment-replay" --extended --audit

"$bin/ring" --parent ad1960ffb972b281 --walk 34 --late --fork --through \
  --joint-bound --boundary-copies --prefetch --postpone --bypass --stage \
  --pull --push --swap-sums --delay 1 --width 7 --beam 145 --seed 53282 \
  --mask 14 --targets 110 --flow 11 --focus 263 --span 0 --polish 9 \
  --check --audit 3
```

The sixth proposal reached `f8504973e8774fd2`. The walk accepted three inventory sweeps, two paired sweeps and one ordinary sweep. It changed 372 tier assignments in the interval pass, counting repeat visits, and tested 658 follow-up windows. The saving came from the final nine-product repair at instructions [8019, 8043). The official verdict counted 4,096 multiplies, 3,840 additions, 2,573 copies and a final read charge of 4,138.

| Matched control | Lowest score |
| --- | ---: |
| Walk with fragment moves but no interval exchanges | 61,602 |
| Final repair on its actual input before the final exchange | 61,602 |
| Same follow-up starts on the unchanged parent | 61,603 |
| Exchange pass alone | 61,603 |
| Ordinary moves and exchanges | 61,603 |
| Multi-window moves and exchanges | 61,603 |
| Three uniform comparisons, 658 starts each | 61,603 |

The matched controls use the same local operator seeds and chronological follow-up starts. Changed graphs can alter which edits are feasible. The five additional flag variants in the manifest all tied. Changing the enabled moves changes the random trajectory. In particular, the transfer flags were enabled in the winning recipe and the walk did **not** draw a transfer in these six steps. These comparisons do not attribute the entire result to a single flag.

## Two schedule repairs for one price change

The [unlock search](src/routes/unlock.rs) starts with two tiers of a fixed schedule. A variable in the cheaper tier has a forward residual arc costing its read count times the price difference. A variable in the more expensive tier has the reverse arc with negative cost. Spare capacity supplies zero-cost time arcs. Pairs with a negative cycle on the unchanged order are skipped and can be handled by the shared [pair solver](../rust/src/flow.rs).

[Additional arcs](src/routes/network/unlock.rs) permit temporary use of one more slot on a saturated interval. Every improving cycle must include an added arc of negative reduced cost. For each such anchor the search computes forward distances from its end and backward distances into its start. These price a possible second overdraw. The two paths must have disjoint vertices. The algorithm checks the actual overdrawn ranges and rebuilds a schedule covering both endpoints of each violation. Overlapping ranges can be covered in one larger solve. For two disjoint windows, the first solve gets credit for a lower bound on the other. The second gets the exact remainder.

```bash
"$bin/sutro-fragment" --kind unlock --first 1 --last 17 --delta 2 \
  --mask 2 --at 656 --gap 8 --far 36 --right 4 --steps 2 --budget 128 \
  --width 4 --beam 2400 --span 0 --delay 1 --fork --late --joint-bound \
  --boundary-copies --sum-relays 1 --seed 1232021
```

The change moves value 656 from tier 2 to 3 and values 666, 673, 680, 698 and 704 in the other direction. It saves four points on the original order but exceeds tier 3 capacity on cuts [145, 153) and [199, 208). The two repairs cost two and one points. The emitted program costs **62,035** and has SHA-256 prefix `93d13ce651bd45c7`. The ordinary, ports and routes controls on starts 71 and 86 all keep 62,036. No product layer in these comparisons exceeded the beam width. The tests in [controls.rs](tests/controls.rs) replay these settings and check the whole child digest.

Both `--kind unlock` and `--kind routes` use `--first`, `--last`, `--delta` for tier limits, `--min-flips` for a minimum number of price changes and `--budget` for a visit limit per shortest path. For `unlock` the mask adds 1 for a single overdraw and 2 for two. `--right` bounds how many consecutive time edges each added arc can span, from 1 to 32. `--far` limits its length in instructions. `--gap` sets minimum separation between the two proposed starts. `--steps` tries several placements per affected range. `--at` filters by an SSA value in the cycle. `--skip` and `--limit` sample the list of cycles in seeded order.

[Routes](src/routes.rs) takes the reverse approach. Given a product window, it looks for paths between specific variables or time arcs crossing its boundary. Distinct ways to enter and leave can lead to different interior prices. `--slack` bounds the provisional cost increase. `--cap` limits single paths per window and `--steps` adds combinations using disjoint tier pairs. `--mask` selects one of six ranking orders from 0 to 5. Here `--at` is the starting product rank. Only a repaired and physically verified program is eligible for submission.

## Persistent operands

[Carriers](src/routes/network/carriers.rs) changes the price of an operand that is live at both boundaries. Select the interval arc of a raw matrix entry used in this window. A second interval arc spans the same window in the opposite direction. Shortest paths wholly before and wholly after the window connect their endpoints. The two paths are independent because they use disjoint cuts. Together they form a circulation, so both tier occupancies stay unchanged inside the window. The altered prices can still change which copies are worth making. The solver charges the exterior movement and rebuilds the window using the new prices. `--budget` bounds the number of settled vertices on each side and `--slack` bounds the increase before repair. The other route settings apply unchanged. Pairs admitting an improving cycle in the original order are skipped.

```bash
for kind in run routes carriers
do
  "$bin/sutro-fragment" --kind "$kind" --parent seed --at 3475 --width 6 \
    --first 1 --last 7 --delta 3 --budget 16000 --cap 256 --beam 16384 \
    --span 0 --seed 1425126 --fork --late --joint-bound --boundary-copies \
    --delay 1 --sum-relays 1 --pool-outputs
done
```

In this control the original solve and all 34 route profiles keep the parent at 62,036. Six profiles exchange persistent inputs. Swapping the prices of SSA values 9419 and 9433 on tiers 3 and 4 permits a one-point saving at [8949, 8961), giving digest `55e01926ca5b49d8`. Neither shortest paths nor product layers hit the configured limits.

The same technique isolates the final step of [the 61,589 walk](PARITY.md#what-enabled-later-savings). Given the archived parent, first recover the last input to the follow-up.

```bash
dir=$(mktemp -d)
"$bin/ring" --parent c2264d6da87bec4e --walk 23 --late --fork --through \
  --varied --joint-bound --boundary-copies --sample 6 --sum-relays 1 \
  --pool-outputs --chain-repairs --polish 10 --delay 1 --width 6 \
  --beam 170 --seed 1417049 --mask 1241804808 --targets 115 --flow 6 \
  --focus 260 --span 0 --check --precursor "$dir/input.ir"
for kind in run routes carriers
do
  "$bin/sutro-fragment" --kind "$kind" --file "$dir/input.ir" --at 3740 \
    --width 10 --beam 8192 --span 0 --delay 1 --late --fork --joint-bound \
    --boundary-copies --sum-relays 1 --pool-outputs --varied \
    --seed 5748411092514208627 --jitter 19 --pressure 30 \
    --first 3 --last 4 --budget 700 --cap 256 --delta 1 --slack 0
done
```

The precursor digest starts with `65387e60236ddec3`. Both `run` and `routes` retain 61,590. `carriers` finds one admissible profile, exchanging two values 10002 and 10008. The untrimmed solve expands 1,172 states and saves one point at [9611, 9634). The independent checker gives **61,589** and digest `53ca7cc043677b98`. This calculation changes prices before choosing the local schedule. The original walk used a neutral local schedule followed by a price change, producing different bytes.

## Crossing a temporary increase

[Saddle](src/saddle.rs) permits a local schedule to cost one or more points extra, provided a second schedule repays the entire increase. `solve_at` changes the state table of the ordinary beam. It keeps paths with the same live values and different costs in separate entries, and admits only completions with the requested exact cost. This removes the cheaper incumbent as a competitor at completion. The finite beam can still discard a path before completion.

The first pass chooses disjoint product windows and installs their changes in a temporary program. The second pass shifts each window to the left or right, keeping a proper overlap and adding at least one product. It uses ordinary minimization on the updated graph. An [inverse patch](src/replay.rs) restores each first window whose repair is missing or too expensive. This allows many trials to share one set of recomputed lifetimes. Independent tests remove arbitrary subsets of first windows, including cases where instruction counts changed, and compare the resulting programs with the corresponding direct edits.

```bash
overlap=(--parent seed --delay 1 --fork --late --joint-bound --boundary-copies
         --beam 16384 --seed 1443000 --span 0 --sum-relays 1
         --pool-outputs --varied)
"$bin/sutro-fragment" "${overlap[@]}" --kind saddle --at 48 --width 5 \
  --steps 8 --gap 6 --slack 1 --right 7
"$bin/sutro-fragment" "${overlap[@]}" --kind run --at 48 --width 5
"$bin/sutro-fragment" "${overlap[@]}" --kind run --at 51 --width 7
"$bin/sutro-fragment" "${overlap[@]}" --kind run --at 48 --width 10
```

In this control the independent five-product and seven-product solves both retain 62,036. A temporary five-product schedule raises the cost to 62,037. The shifted repair starting at rank 51 saves two points, producing **62,035** and digest `fd6aa5a7e9fca49d`. A full ten-product solve also saves one point. It expands 9,411 states. The temporary and shifted solves together expand 2,147 states, including all eight shift choices. None of these comparisons encounters the beam limit.

The default batch uses chronological selection. `--slack` sets the exact first increase from 1 through 4. `--gap` is the minimum product separation between first windows and `--steps` bounds shifted solves per first window. `--ties` accepts exact repayment. A sweep on the seed with width 5, gap 6, stride 1, eight shifted attempts, second width 7, beam 1,500 and the other settings above installs 366 increases. Without ties, 39 repairs each repay two points. The resulting score is **61,997**, digest `ae675e3bfa0369a7`. Repeating those settings on the 61,578 program `ec4941bf6c777640` found no strict gain. With ties, 303 of 365 increases were repaid at the same score. Both full sweeps clipped some product layers.

### A common repayment for two increases

The [packing variant](src/saddle/packed.rs) can pay two disjoint increases with one solve. It requires a shifted window beginning inside the first schedule and ending inside the second. Each candidate interval includes both the first schedules and the repayment. Weighted interval scheduling maximizes net savings, then the number of retained first schedules, then the number of joint repayments. Mask 1 allows only single repayments, 2 allows only joint repayments, and 3 considers both. Mask 0 retains the original chronological rule.

```bash
for mask in 1 2
do
  "$bin/sutro-fragment" "${overlap[@]}" --kind saddle --skip 2292 --limit 7 \
    --stride 1 --width 5 --steps 8 --gap 1 --slack 1 --right 7 --mask "$mask"
done
```

In this control the first schedules start at 2292 and 2298, each paying one extra point. The joint repayment starts at 2294 and saves three. Neither first window nor the middle window can improve the parent alone. Mask 1 also keeps the original score. Mask 2 reaches **62,035**, digest `1d9283067114e723`, after expanding 2,936 states. The full eleven-product solve reaches the same score after 11,114 expansions. None of these searches clips a layer.

On the full seed batch above, changing the gap to 1 enables 33 strict joint repayments using 66 first schedules. The result costs 62,002. With gap 6, mask 1 and ties allowed, interval scheduling retains 317 first schedules and 39 strict savings. Chronological selection with ties retains 307 and 32. The comparison also changes the number of shifted solves because early choices in chronological order can block later proposals.

### A two-cycle price change across three tiers

The [three-tier solver](src/triple.rs) looks for a circulation on tiers A and B that changes the residual graph on B and C. The two graphs share a clock of births and deaths. If a pair has no improving circulation, shortest-path potentials give nonnegative costs for all its residual arcs. A subsequent improving cycle on B and C must use at least one newly available arc of negative reduced cost. The solver targets first-cycle arcs that would create such an arc, and closes the second cycle through the new arc after installing all changes from the first.

The search skips pairs without feasible potentials, limits candidate arcs and visited vertices and uses a single negative arc per second cycle. It can miss profitable two-cycle changes. `--kind triple` tests both orders of each pair of pairs. `--delta` bounds the difference between the dearest and cheapest tiers. Mask bits 1, 2 and 4 select the middle, cheapest or dearest tier as the common one. `--slack` permits a temporary first-cycle increase. `--cap` limits anchors per orientation and `--budget` bounds each path search.

The [repricing variant](src/saddle/reprice.rs) creates a prescribed local increase, optimizes tier pairs on the new lifetimes and optionally follows with the three-tier solver. It accepts a result only when the bill improves, or ties with `--ties`. The two-tier pass reaches a fixed point across occupied prices at distance at most `--delta`. Mask zero uses just this pass. A nonzero mask enables the three-tier solver, with the same mask bits as above, maximum diameter `--far` and an optional independent `--cycle-seed`.

```bash
for mask in 0 2
do
  "$bin/sutro-fragment" --kind reprice --delay 1 --fork --late --joint-bound \
    --boundary-copies --beam 16384 --seed 1459012 --span 0 --sum-relays 1 \
    --pool-outputs --varied --at 862 --width 8 --slack 1 --delta 30 --ties \
    --cycle-seed 1457100 --first 4 --last 6 --mask "$mask"
done
```

In the [regression test](tests/controls.rs), the local schedule costs 62,037, digest `b7e7c0b189664ec2`. None of its 325 tier pairs improves it. An equal-price cycle changes ten assignments between tiers 6 and 4, then a second cycle changes fifteen assignments between 4 and 5. The combined result restores **62,036**, digest `f896ab9ba2722ab1`. The independent checker verified both graphs. The local beam kept every layer. The cycle search did hit some path limits.

In a separate experiment, the 234 accepted mutation frames from the nine [matched studies](PARITY.md) gave zero direct savings before their usual price changes. Each frame used `--kind triple --first 1 --last 17 --delta 3 --mask 7 --cap 256 --budget 128 --seed 1457100 --slack 0`. These limited trials provide a negative control on recent programs.

### Sharing a global assignment across many increases

`--batch` uses one price pass over many disjoint temporary changes. Every changed lifetime and every first schedule contributes a closed interval on the temporary program's operation clock. An input read by an inverse patch extends through that patch. The solver groups overlapping intervals, charges each group all its temporary costs and credits it with its own assignment savings. It restores every losing group. An unpaid change sharing an interval with a profitable change can suppress both. A retained equal-price group can also be an exact reversal. `--gap` sets the minimum product separation between the temporary changes.

```bash
shared=(--kind reprice --delay 1 --fork --late --joint-bound --boundary-copies
        --beam 290 --seed 1464901 --span 0 --sum-relays 1 --pool-outputs
        --varied --stride 8 --width 6 --slack 1 --delta 2 --ties)
for parent in seed ef617f63041784c7
do
  "$bin/sutro-fragment" "${shared[@]}" --parent "$parent"
  "$bin/sutro-fragment" "${shared[@]}" --parent "$parent" --batch
done
```

In a single timing run with one worker, the bundled seed yielded 444 temporary schedules. Pricing each separately required 21,781 pair tests and 2.92 seconds. The shared pass used 66 pair tests and 0.27 seconds, retaining eleven schedules at digest `a6b2d74c2c9fce08`. On the 61,576 parent the corresponding counts were 461 schedules, 22,597 versus 55 pair tests, and 2.45 versus 0.17 seconds. The batched result kept five first schedules at digest `ddfe2af795936107`. None of the four searches improved its parent score. Each emitted graph passed the independent checker.

## Moving an overload to another tier

The [displacement search](src/routes/displace.rs) starts with one of these provisional cycles. It transfers a value occupying the crowded tier, takes a [residual path](src/routes/network/unlock/relief.rs) through another tier, or exchanges two partly overlapping values. A displacement can incur a surcharge if it opens a cheaper schedule. The solver recomputes all outstanding capacity violations, groups them into up to three [mutable regions](src/routes/displace/repair.rs), and charges each price change once.

```bash
"$bin/sutro-fragment" --kind displace --at 656 --width 3 --mask 7 \
  --delay 1 --fork --late --joint-bound --beam 6800 --span 0 --first 1 \
  --last 12 --delta 3 --right 4 --slack 0 --cap 8 --steps 2 --budget 80 \
  --sum-relays 1 --boundary-copies --seed 1335007
```

In this control the two separate three-product windows both fail to improve in isolation, including with outgoing tier assignments enabled. Switching the command to `--kind unlock` gives the same provisional exchange of six variables between tiers 2 and 3 described above. The direct displacement changes one of those six variables to tier 4. The two overloads in tier 4 occur at cuts [145, 149) and [201, 205). Both fits are untrimmed at the listed settings.

| Method | Provisional saving | [142, 154) | [196, 210) | Verified score | Child prefix |
| --- | ---: | ---: | ---: | ---: | --- |
| Two tiers | 4 | −2 | −1 | 62,035 | `c58dce2145210769` |
| Three tiers | 3 | −2 | +3 | **62,032** | `8e01cb38a0626aca` |

Mask bits 1 and 2 select the initial overdraw count as in `unlock`. Add 4 for direct displacements, 8 for residual paths or 16 for partial overlap exchanges. `--reassign N` permits up to three rounds of displacement, with at most `--cap` candidates per parent. `--slack S` admits provisional savings up to S points below the desired improvement. The final physical replay must still meet the original threshold. The search skips plans needing more than eight distinct overdraw intervals, a violation at the initial or final cut, or more than three repair windows.

## Rerouting raw reads

The [rerouting search](src/reroute.rs) takes a consecutive group of uses of a matrix entry. It rebinds them to another copy or creates a new copy, recursively removing any stranded ancestors. This can extend a retired value through a crowded region. A [sparse projection](src/reroute/view.rs) translates cuts between the old and new instruction numbering, accounts for new and removed copies, and materializes just the operations needed by each repair. A successful candidate is always assembled and verified as a complete program.

```bash
"$bin/sutro-fragment" --kind reroute --at 3704 --width 4 --mask 673 \
  --delay 1 --fork --late --joint-bound --beam 6800 --span 0 --first 1 \
  --last 4 --slack 0 --cap 8 --steps 3 --sum-relays 1 \
  --boundary-copies --seed 1366028
```

In the bundled control six reads move to a new tier-one copy made from SSA value 545. The copy producing value 3704 disappears. The provisional saving is six, but this overfills tier one at eight separate intervals. The [adaptive search](src/routes/displace/repair/adaptive.rs) chooses the coverage and endpoints of the repairs. It constructs a graph whose arcs cover consecutive overdraws, initially pricing each with its local lower bound. It solves one arm of the most promising feasible path and updates the graph until every arm in the selected path has been solved. Arms on the same path cannot overlap.

The three chosen ranges [3187, 3198), [3198, 3206) and [3206, 3218) cost one, four and zero extra points, respectively. The resulting score is **62,035**, digest `941b065eac856524`. With mask 161 the same proposal class fails to improve at the fixed width. Neither run trims the beam. The control restricts the solution to a whole-group rerouting with multiple repairs. Other moves in this area can also save one point.

| Mask bits | Effect in `--kind reroute` |
| ---: | --- |
| 1, 2, 4, 8 | Select all readers, a proper prefix, a proper suffix, or an interior subrange. |
| 16, 32 | Permit a new copy from the original carrier or from another carrier. |
| 64 | Also try placing the copy up to `--gap` instructions earlier. |
| 128, 256 | Keep only multi-arm solutions, or only solutions with a separate tier change. |
| 512 | Adapt the size and split of repair windows, up to `--width` products per window. |

`--first` and `--last` bound fresh tiers. `--cap` limits plans per original alias. `--reassign N` permits N attempts to relocate a second value from a crowded tier at a distance up to `--delta`. `--steps` counts placements per range or group of ranges. In `--kind displace` mask 32 enables the same adaptive search. It allows up to 32 individual violations and 24 merged regions under either command. The last element of the hits histogram counts repairs with three or more windows.

## Timing, copies and destination prices

A single-use arithmetic copy adds one read. A [relay](src/search/sums.rs) can move an unfinished partial sum or put an already complete result into a scratch slot until its final slot opens. The solver charges the scratch read immediately and keeps the terminal read in its estimate. It can hold several completed sums at once. The normal final output bill remains part of every replay.

| Option | Search extension |
| --- | --- |
| `--sum-relays N` | Up to seven chosen groups can each make one independently scheduled arithmetic copy. |
| `--pool-outputs` | Permute tiers of complete output values produced by the fragment. All retire at the same final read. |
| `--partials N` | Up to 15 chosen groups can each merge two outstanding terms between products. |
| `--exports N` | Up to 15 chosen matrix entries can emit a required copy before, between or after their products. |
| `--relay N` | Up to 15 chosen entries can make an additional independent staging copy. |
| `--boundary-copies` | Permit up to four otherwise unmatched copies leaving an ordinary slice. The direct and walk single-window searches use this extraction rule. |

The event mask holds 32 group and timing bits in total. A fixed gap consumes one bit. Selection can therefore use fewer events than requested. The Rust equivalents are the named flags and field encoders in [timing.rs](src/timing.rs), ORed into `Config.mode`. Use `Trace::extract_with` or `Trace::slice_with` to apply the extraction setting.

[Ports](src/ports.rs) can change the tiers of sums crossing the right boundary. Remove the incumbent sums from each exterior cut. At one tier, slot k lasts until the first cut with fewer than k available addresses. Processing the latest retirements first and assigning each the cheapest compatible slot gives the minimum exterior bill. A shorter occupant of that slot can always exchange with a later occupant. The product beam chooses the actual write, paying any increase above the recomputed matching bound. A local write must still fit **at the time it is made**.

* `--kind ports --width W --steps K` adds up to K alternative slots to the cheapest assignment, favoring incumbent slots. The mask holds at most 32. `--discounted` skips windows without an exterior discount. A positive `--gap` can be combined with `--right` and `--mask` to use separated regions.
* `--kind release --far R` selects a producing interval and the first cut when a cheaper tier stays vacant until the sum's last read. R counts intervening products. `--width` and `--right` choose how many products to include on the two sides. Mask bits 1 and 2 extend past the left and right targets to the next product when possible, 4 and 8 narrow the respective starting edges, and 16 tries a merged solve for at most 32 products. `--at` selects one SSA value.
* Both methods accept `--reassign N` for [incoming values](src/ports/incoming.rs). Enumerate changed entry assignments in order of birth. Each used slot must remain available until entry, and the bill includes earlier raw reads. The defaults limit each tier change to two levels, each plan to four changed variables and the estimated increase to two points. Override them with `--delta`, `--cap` and `--slack`. At most N changed assignments are tried.

### Small controls

Use the following settings for the first four rows and increase `--beam` to 18500 and add `--boundary-copies` for the last three. The second column lists the variable settings. The initial score is 62,036. A dash in the control column means the same start with the added move disabled gives no strict improvement.

```bash
common=(--beam 900 --delay 1 --fork --late --joint-bound --span 0 --seed 223)
"$bin/sutro-fragment" "${common[@]}" --kind run --at 2739 --width 4 --exports 12
```

| Search | Variable settings | Control score | Verified score | Child prefix |
| --- | --- | ---: | ---: | --- |
| Export | `--kind run --at 2739 --width 4 --exports 12` | — | 62,035 | `7fc0483baf67ab87` |
| Addition | `--kind run --at 2649 --width 4 --partials 1` | — | 62,035 | `b35110f6a5626522` |
| Prefetch | `--kind transfer --at 2272 --width 6 --gap 1 --prefetch` | — | 62,035 | `db57a473e4d54592` |
| Fixed gap | `--kind disjoint --at 1261 --width 3 --right 3 --gap 3 --mask 3 --boundary-copies` | — | 62,035 | `c0afaeaf7bc6804d` |
| Arithmetic copy | `--kind run --at 82 --width 7 --sum-relays 7` | — | 62,035 | `6a8d21a275046f43` |
| Exterior plus copy | `--kind ports --at 2902 --width 7 --steps 3 --sum-relays 7` | 62,035 | 62,034 | `b2f9d27f013ad4ed` |
| Both boundaries | `--kind ports --at 2740 --width 3 --steps 3 --sum-relays 7 --reassign 6 --delta 3` | — | 62,035 | `2a1d81e65e2499a9` |

At 2902 the ordinary beam returns no improvement with or without the seven relay allowances. Exterior prices alone save one point by moving partial 7962 from tier 13 to 8. Adding the relay option saves a second point. At 2740 four entry values switch prices and two final outputs exchange tiers 17 and 19.

## Moving work over a gap

[Disjoint windows](src/disjoint.rs) share a single dependency search with a fixed internal instruction sequence. Products can move across that sequence. The gap transition checks its source dependencies, destination obligations and the minimum available capacity of each tier. On the bundled seed the two isolated three-product windows at ranks 1261 and 1267 both tie. Jointly the original products at instructions 3200 and 3198 move after [3202, 3207).

The two arm widths and gap count are in products. Mask bits 1 and 2 include nonmultiplications adjacent to the gap in the flexible arms. Bits 4 and 8 narrow the outer edges to the nearest multiplication. `--reprice-gap N` also allows up to N points of anticipated savings before crossing. A [bounded assignment search](src/disjoint/pricing.rs) then prices private lifetimes inside the fixed order using tiers 1 through 6. It considers at most 42 lifetimes, 18 concurrent, a gap of at most 120 instructions and 48 states per layer. Its allowance can miss improvements. The actual change in cost is checked during replay.

[Transfers](src/transfer.rs) connect one local rewrite to an exterior use. `--pull` absorbs a live summand and removes a later add, `--push` defers one term to an exterior consumer, and `--swap-sums` exchanges terms of the same output. These three form the default `--kind transfer` menu. [Copy moves](src/transfer/copy.rs) can pull a later copy into the window with `--prefetch`, delay an export with `--postpone`, redirect later reads to another alias with `--bypass` or make a cheaper alias for a feasible prefix of uses with `--stage`. Specify all flags desired when mixing the two menus. `--gap` and `--far` bound the separation in instructions. Changed lifetimes extend the occupied range used for packing.

## Product exchanges

[Exchange](src/exchange.rs) sends complete reduction groups or subsets of products between two windows. [Input reconstruction](src/exchange/assign.rs) chooses carriers on both sides. A product can lose its old carrier, consume a different alias, or require a new copy in the earlier window. The solver checks the capacity change on every affected interval in the gap. It gives the first solve credit for the best possible saving in the second, then charges the actual first result against the second budget.

The following bundled control swaps products [1571, 1573] with [1579, 1581]. Each ordinary three-product solve at starts 612 and 616 has no strict saving with the same settings. The untrimmed swap gains five points in the left window and spends four in the right, giving **62,035** and digest `c7c77188ba2e1b98`. With mask 16 the final tiers change places too. The savings become zero and one with digest `b15e3cdfc6ac3a5a`. Other coupled operators can also improve this neighborhood.

```bash
"$bin/sutro-fragment" --kind exchange --at 612 --width 3 --mask 2 \
  --delay 1 --fork --late --joint-bound --beam 900 --span 0 --seed 223 \
  --sum-relays 1 --boundary-copies --gap 1 --steps 1 --slack 3 --cap 24
```

Mask 1 tries one-way moves, 2 swaps complete groups, 4 transfers terms of a common output, 8 allows a fresh alias in tiers 1 through `--delta`, 16 swaps whole final groups and their prices, and 32 tries the cheapest available alias even if its old lifetime must be extended. The subset search considers at most two products per side or that group's entire set. Width, right width and gap count products. The `--steps` gap lengths start at `--gap` and advance consecutively, or sample up to an explicit larger `--far`. A gap of zero tries splits of the intervening additions and copies. `--cap` limits the plans solved per pair, and `--slack` bounds the increase in their minimum bill relative to the original lower bound.

## Changing the terms of a partial sum

[Partition](src/partition.rs) collects the products and incoming summands of two partial results from the same output. It enumerates different ways to distribute these terms between the two outgoing uses. A partial can enter from before the chosen window and have its sole consumer long after that window. In this case the old value is consumed in the new reduction. A fresh SSA label binds its replacement to the later consumer. A forwarded operand stays live through the mutable schedule and is checked all the way to its destination.

```bash
"$bin/sutro-fragment" --kind partition --at 2426 --width 5 --mask 10 \
  --delay 1 --fork --late --joint-bound --beam 6500 --span 0 --seed 223 \
  --sum-relays 1 --boundary-copies --gap 0 --steps 3 --cap 24
```

In the bundled control the old result for row 12, column 8 covered inner indices 10 through 15 and occupied tier 8 until instruction 6231. The new schedule consumes it at instruction 6198 with the product for index 9. The product for index 8 stays separate at tier 3 until instruction 6231. This saves one point, score **62,035**, digest `1afde799acf991cd`. The untrimmed fixed window, outgoing price search, single transfers and partition without repricing do not improve this control.

Mask 1 selects two branches in the window, 2 brings in a live partial crossing the window, 4 allows a single operand to pass through as a result, 8 reprices the outgoing assignments, and 16 permits a single operand to be copied. `--steps` sets the number of alternative output slots. `--cap` limits the splits solved per window. For crossing partials `--gap` and `--far` bound the number of intervening instructions before the old consumer.

## Matching product identities across separate cuts

[Parity](src/parity.rs) changes the identities of products while preserving the number of products and the set of monomials at every output. Consider exchanging rows 0 and 3. For each inner index `k`, find cuts where exactly one copy of each corresponding left input is live and both rows still need the same set of columns. Exchanging the remaining users of the two copies flips those products between the two rows. At a different cut, two live partial sums for the same column can exchange their single users if they cover identical sets of inner indices.

Each exchange marks a subset of a 16 by 16 table indexed by inner index and column. The raw exchange marks one row of this table. The partial exchange marks one column. The two sides agree when every entry receives an even number of marks. Column exchanges use the transposed construction. For two inner indices, the table is indexed by row and column, and the two families of exchanges come from left and right input trees. Each exchange uses its own cut. Raw swaps are applied from the last cut to the first, so that each earlier change carries the new downstream graph with it.

The [elimination](src/parity/system.rs) uses four 64-bit words per column. The first basis contains exchanges with no price or occupancy change. Reducing the other candidates against this basis gives a residual vector for each. A zero residual, two equal residuals or three with zero XOR can be completed using basis columns. With `--bases N`, additional seeded bases may include priced exchanges, giving dependencies with more than three of those exchanges. This search omits many combinations, including some with shared endpoints. The verifier still checks every product label and polynomial before accepting a child.

Exchanging only the readers changes occupancy between the two last uses. Also exchanging prices moves that change to the interval between the two definitions. The search adds all these signed changes before scheduling repairs. With `--reassign N`, up to N rounds first try [a new assignment between two tiers](src/parity/restore.rs). A unit of forward flow is a cheap address. An interval edge earns the number of reads when that variable uses a cheap address. Each gap edge carries at most the free capacity across the two tiers combined. This gives an integral minimum-cost assignment even when the incumbent has an excess. The chosen sequence of pairs remains heuristic. Tests compare 200 small networks with exhaustive enumeration.

```bash
"$bin/sutro-fragment" --kind parity --at 3 --mask 63 --width 5 \
  --steps 2 --beam 2400 --seed 1385001 --far 96 --slack 1 --cap 64 \
  --bases 3 --span 0 --delay 1 --fork --late --joint-bound --boundary-copies
```

In this bundled control, 18 coordinated exchanges change 126 products of rows 0 and 3. The provisional bill is unchanged. Three intervals exceed capacity, two in tier 3 and one in tier 6. The solver repairs [9668, 9685) and [9782, 9797), saving one point on the first and breaking even on the second. The same fixed windows on the parent cannot improve it. No beam is clipped in these comparisons. The checker gives **62,035**, digest `bae1011d1ac5309d`. Dropping the extra bases also achieves 62,035 by a different single-window repair, so the control isolates a possible route to a saving.

The line pair ID `--at` is `256 × axis + 16 × i + j` with `i < j`. Axes 0, 1 and 2 mean rows, columns and inner indices. Omit it to scan all enabled pairs. The direct driver uses one worker. `--far` bounds the length in instructions of a single occupancy change. `--cap` limits plans per pair. `--slack` permits a provisional bill above the desired bill. `--steps` sets alternative local repairs per required area.

| Mask bit | Effect |
| ---: | --- |
| 1, 2, 2048 | Select rows, columns or inner indices. |
| 4, 8 | Allow occupancy changes between last uses or between definitions. |
| 16, 32 | Include pairs or triples of nonzero residuals. |
| 64 | Choose repair coverage adaptively. |
| 128, 256 | Probe changed products when no excess remains, or settle nearby tier pairs after repair. |
| 512 | Include free dependencies and randomize which equal-price proposals meet the cap. |
| 1024 | Require a provisional capacity excess. |
| 4096 | Combine exchanges of two disjoint line pairs when their pressure changes compensate. |
| 8192, 16384 | Allow a single branch among several live aliases of a raw name, or require at least one such branch. |
| 32768 | Rotate three lines through the same product incidences. Use separately from 4096. |
| 65536 | Require a direct gain and repair pressure by reassignment alone. |
| 131072, 262144 | Allow or require a joint exchange of two partials per affected output. Use separately from 32768. |
| 524288, 1048576 | Allow or require matched non-suffix selections of direct reads. Use separately from 32768. |
| 2097152, 4194304 | Rank newly shared values, optionally solving projected binary equations. Use separately from 4096 and 32768. |
| 8388608 | Allow reassignment of reduction inputs while repairing a deficient pair of tiers. |
| 16777216 | Reassign both reduction inputs and raw alias reads during price repair. |

[Further controls](PARITY.md#three-additional-line-exchanges) exercise each of the branch, disjoint-pair and three-line cases on the bundled seed.

## Choosing an equal-cost path

The optional [secondary score](src/search/ties.rs) selects equal-cost paths at each shared state and at completion. It leaves the beam ranking, pruning bounds and acceptance threshold in the original cost units. Enable it with `--varied` or `sutro_fragment::VARIED` in `Config.mode`. The low three bits of each local seed choose the objective. Zero and one maximize and minimize the weighted free slots in tiers 1 through 3 after each event. Two and three minimize and maximize raw copy and arithmetic staging counts. Four rewards displacement from the starting product order. Five rewards free slots in a seeded tier from 4 through 15. Six and seven use seeded weights for event and remaining-job combinations. A walk draws new seeds as its proposals change.

```bash
dir=$(mktemp -d)
common=(--kind run --width 5 --span 0 --beam 1024 --jitter 0 --seed 0 --joint-bound --late --fork --delay 1)
"$bin/sutro-fragment" "${common[@]}" --at 14 --ties --extra 0 --varied --out "$dir/neutral.ir"
"$bin/sutro-fragment" "${common[@]}" --at 18 --file "$dir/neutral.ir" --out "$dir/child.ir"
```

In the bundled control, the first window has 51 expanded states and eight complete candidates with or without the flag. Both schedules cost 62,036 and use 2,565 copies. Only the alternate order swaps the last two products, enabling a one-point saving at start 18. Searching at 18 directly or after the default tie selection yields no improvement. None of the five solves clips its beam. The checker gives **62,035**, digest `9ef46ae5e3684082`, for the two-step child.

## Walk settings

Add the following bits to the original [walk mask](README.md#walks). These flags have the same names in [walk.rs](src/walk.rs). Any selected transfer flag independently enables a transfer mutation.

| Bit | Rust name | Effect |
| ---: | --- | --- |
| 64 | `FROZEN` | Sample disjoint rewrites. |
| 128, 256 | `MIXED_GAPS`, `ONLY_GAPS` | Use some or all separated follow-ups. |
| 512, 1024 | `PORTS`, `RELEASE` | Mutate exterior assignments or target releases. |
| 2048 | `PRICE_PORTS` | Use exterior assignments in follow-up windows. |
| 4096 | `WIDE_FLOW` | Sample more expensive tiers in the exchange pass. |
| 8192 | `SETTLE` | Optimize all adjacent or nearby tier pairs after each mutation. |
| 16384 | `BOTH_SIDES` | Add incoming changes to the ports search and enable combinations in the routes and unlock mutations. |
| 32768, 65536 | `ROUTES`, `ROUTE_PROBES` | Enable residual routes as mutations or as follow-up searches. |
| 131072 | `UNLOCK` | Repair provisional cycle overdrafts. |
| 262144 | `FINAL_FLOW` | Reoptimize tier pairs at distance one and two after accepted follow-up edits. |
| 524288, 1048576 | `EXCHANGE`, `EXCHANGE_PROBES` | Exchange reduction groups in mutations or follow-ups. Combine with `BOTH_SIDES` to try fresh and extended aliases. |
| 2097152, 4194304 | `PARTITION`, `PARTITION_PROBES` | Redistribute terms of one output in mutations or follow-ups. |
| 8388608 | `DISPLACE` | Sample multi-tier displacements. `BOTH_SIDES` also permits multiple overdraws in the initial cycle and a second round of displacement. |
| 16777216 | `REROUTE` | Redirect raw reads and repair affected cuts. Combine with `BOTH_SIDES` for additional tier changes. |
| 33554432 | `PARITY` | Match switches of two rows, columns or inner indices. `BOTH_SIDES` also permits reassigning tier pairs before local repairs. |
| 67108864 | `BRANCHED` | Include branches of a raw input in parity mutations. One third of draws require a branch. |
| 134217728 | `REASSIGN` | Maximize reassigned values among minimum-cost assignments on one to three tier pairs. |
| 268435456 | `VACANCIES` | Prefer selected occupancy, birth or terminal prices on the exact tier pairs. This objective takes priority over `REASSIGN` when both are set. |
| 536870912 | `HUNT` | Check a second sample of pairs for direct savings before drawing the ordinary parity proposal. |
| 1073741824 | `ROTATE_LINES` | Try three-line permutations on half of parity draws. |
| 2147483648 | `FORESTS` | Include paired partial exchanges on parity draws that keep two lines. |
| 4294967296 | `CARRIERS` | Use persistent operand prices for `ROUTES` and `ROUTE_PROBES`. |
| 8589934592 | `PICKS` | Try matched non-suffix sets of raw readers during two-line parity draws. The same candidates are available to `HUNT`. |
| 17179869184 | `SADDLE` | Propose an exact one-point or two-point increase and require complete repayment by a partially overlapping solve. |
| 34359738368 | `TWINS` | With `SADDLE`, sample pairs of nearby increases and look for a common repayment. |
| 68719476736 | `TRIPLE` | Check two consecutive residual cycles sharing a tier before the focused repair pass. |
| 137438953472 | `REPRICE` | Pay a local increase with global tier changes. Combine with `TRIPLE` to test two successive cycles as well. |
| 274877906944 | `BATCH` | With `REPRICE`, group many local increases in one assignment pass. |
| 549755813888 | `LINKS` | With `PARITY`, target nearby products that could share an input or reduction. |
| 1099511627776 | `PROJECT` | With `PARITY`, combine independent exchanges by [solving for new links](PARITY.md#solving-for-nearby-products-that-could-share-a-value). |
| 2199023255552 | `DOTS` | Use [joint price and reduction assignment](PARITY.md#joint-price-and-reduction-assignment) for sampled tier pairs and parity repairs. |
| 4398046511104 | `ALIASES` | Include [raw aliases](PARITY.md#reassigning-earlier-reads-and-final-raw-uses) in the joint assignments. |
| 8796093022208 | `MARGINAL` | Guide provisional schedules by [cut prices](PARITY.md#cut-prices-and-borrowed-slots), then assign the tier pair. |
| 17592186044416 | `SHORTLIST` | With `MARGINAL`, compare several terminal paths by exact local reassignment. |
| 35184372088832 | `STRANDS` | With `PARITY`, choose [chronological raw read assignments](PARITY.md#chronological-assignment-of-raw-reads). |
| 70368744177664 | `UNSEEN` | Require an assignment outside the uncharged suffix and branch span. |
| 140737488355328 | `RETIRE` | Require a [cross-tier exchange](PARITY.md#retiring-one-alias-early) of the last reads of two raw copies. |
| 281474976710656 | `MATRIX` | Use [finite domains](PARITY.md#matching-finite-mask-domains) for the row and column masks. |
| 9007199254740992 | `PACK` | Pack focused [parity follow-ups](PARITY.md#packing-windows-after-capacity-repairs) after restoring capacity. |
| 18014398509481984 | `FRONTIER` | Select among [competing windows with shared tier prices](FRONTIER.md). |
| 36028797018963968 | `FRONTIER_POOL` | Generate additional windows on merged tiers. |
| 72057594037927936 | `FRONTIER_READS` | Include changes of operands in the window selection. |
| 144115188075855872 | `FRONTIER_RELAY` | Include paid moves and final copy elision in selection. |
| 288230376151711744 | `FRONTIER_FORK` | Rebuild paired copies after selection, allowing simultaneous raw carriers. |
| 576460752303423488 | `FRONTIER_JOINT` | Optimize compatible windows and raw carriers in one solve. |
| 1152921504606846976 | `SMOOTH` | Use [bounded price changes](FRONTIER.md#choosing-prices-for-heuristic-search) between successive cuts. |
| 2305843009213693952 | `SMOOTH_MIN` | Compare several initial price ramps. |
| 4611686018427387904 | `CIRCULATION` | Minimize total price variation on a bounded complementary dual when feasible. |

`--alias-slots K` sets the number of [incoming alias assignments](PARITY.md#several-incoming-copies-of-the-same-input) to try on a conflicting window. In the library, use `walk::alias_slots(K)` in the walk mask, separate from the mode bits of the scheduling configuration. Masks require 64-bit integers.

`--sample D` subsamples contiguous blocks of 48 products for cycle and inventory candidates and reduces several local trial counts. The divisor ranges from 1 through 16. `--band L-H` limits candidate starts to a half-open product band. Linked endpoints and exterior prices can be outside that band. `--chain-repairs` carries selected neutral follow-ups into the next proposal. `--trim-repairs` also excludes neutral ordinary repairs that add copies. Weighted interval packing prioritizes strict savings. In audit mode the control arms evaluate follow-ups independently at each round. They never carry those follow-ups into further rounds.

## Crossing archive branches

[Splice](src/splice.rs) matches equal product sets at compatible arithmetic counts. Partial-sum partitions may differ if the live counts for each output agree. Each changed crossing lifetime can keep the prefix or suffix tier. The search uses exact capacity inequalities on both sides and bounds the number of differing lifetimes and branch nodes. Optional `--aliases 1` or `--aliases 2` permits matching some different input alias counts. `--repair N` tries local re-synthesis around a provisional join. `--endpoints N` tries affected external endpoints after the join.

To combine the first two small controls, use a temporary directory. Add `--check` to `splice` for an additional verdict through the restored archive environment.

```bash
dir=$(mktemp -d)
common=(--beam 900 --delay 1 --fork --late --joint-bound --span 0 --seed 223)
"$bin/sutro-fragment" "${common[@]}" --kind run --at 2649 --width 4 \
  --partials 1 --out "$dir/left.ir"
"$bin/sutro-fragment" "${common[@]}" --kind run --at 2739 --width 4 \
  --exports 12 --out "$dir/right.ir"
"$bin/splice" --file "$dir/left.ir" --donor-file "$dir/right.ir" --out "$dir/join.ir"
```

The join at cuts 6830 and 6829 costs **62,034**, digest `8fc82763ae140efe`. A further test adds a surcharge on different long-lived inputs in the two donors, forcing the join to take a tier choice from each. In a separate negative experiment, all 19,110 unordered pairs of 196 equal 61,601 branches provided 135,094,230 compatible cuts. Neither the bounded assignment search nor the follow-up with 50,982 local repair solves improved the score. [performance.json](performance.json) contains aggregate measurements and the pool digest. Repeating that historical sweep requires the full branch pool. The small control uses only the bundled seed.

## Search cost and limits

The [tier-one bounds](src/reserve.rs) exploit the fact that at most one operand can occupy the cheapest slot. A retained operand makes a transient product cost at least two. `--reserve` chooses between charging for this retention and pricing tier-one operand uses at a premium with one credit per product. `--joint-bound` combines the charges across the operand incidence graph and adds a bound for pending partial sums. `--occupied` also recomputes a suffix relaxation when the remaining schedule cannot free tier one. The solver caches immutable input-routing tables by their tier and use-count pattern.

The benchmark used one Rust worker on `f8504973e8774fd2` with three repetitions per setting on a shared machine. The flag order rotated between rounds. [performance.json](performance.json) records the trial times and counters. For example, the 12-product scan ran as follows with each extra flag or none.

```bash
"$bin/sutro-fragment" --kind run --parent f8504973e8774fd2 --width 12 \
  --stride 1 --beam 180 --span 6 --delay 1 --fork --late --jobs 1 \
  --seed 844013 --joint-bound
```

| Products | Windows searched | Original median | Reserve | Joint bound | Occupied |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 4,040 | 0.864 s | 0.527 s | 0.405 s | 0.415 s |
| 10 | 4,035 | 2.254 s | 1.368 s | 1.133 s | 1.132 s |
| 12 | 4,032 | 3.925 s | 2.583 s | 2.115 s | 2.212 s |
| 16 | 3,939 | 7.559 s | 5.322 s | 5.293 s | 4.633 s |

At width 12 the joint bound reduced generated candidates from 61,593,332 to 18,178,886. All four settings tied on score. Tighter pruning can alter which states survive a limited beam. The [small untrimmed comparisons](tests/controls.rs) check agreement with the original relaxation on sampled windows.

The same measurement file gives three later six-product probes on `43cb9b9be154e343` at 61,596. Ports made 19,382 solves. Routes tried 34,870 single and 23,117 combined profiles. Unlock tested 10,164 cycles and solved 31,131 windows. All three kept the parent score. Truncated path searches, capped alternatives, order limits and beam trimming remain important restrictions. These results establish no global optimum.
