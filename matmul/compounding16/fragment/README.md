# Rewriting linked fragments in Rust

A schedule can improve when two pieces of the program agree to change what they exchange. In a small controlled example, changing the storage of two shared inputs saves one read-cost point on the left and another on the right. Reads in the unchanged gap cost one more point. The combined saving is one. The two independent searches, keeping storage fixed, both return empty.

On later schedules, strict local improvements were scarce. The most useful search made **cost-neutral changes** across multiple fragments, changed storage for other live values and retried windows near products whose share of the bill had increased. This produced seven consecutive archive records from 61,670 to 61,663. They are intermediate results in the shared experiment.

The [later walks](#isolating-a-direct-improvement) include a direct paired saving at 61,654 and an inventory path at 61,651. The replay separates those changes from other edits that happened to cost zero.

The [next round](EXTENSIONS.md) reached 61,602 from 61,603. After other searches improved the program to 61,596, seven walks using [parity-constrained exchanges](EXTENSIONS.md#matching-product-identities-across-separate-cuts) reached **61,589**. Two later walks on separate archive branches reached 61,585 and 61,583. [The experiments](PARITY.md) include a direct saving on two rows, an exact secondary objective for tier assignments, and 800 checked trajectories on fixed historical inputs. The original replay files retain their settings.

The [joint storage solver](FRONTIER.md) also considers competing repairs, paid moves and simultaneous raw copies. The [bounded order solver](ORDER.md) chooses placements, transfers, reduction terms and operation order together. One small [nine-interval example](ORDER.md#eight-earlier-assignments-enable-a-seven-instruction-change) on the bundled seed needs all eight earlier partial-sum assignments to make a local improvement. Two further tests recover the shared lab's last steps from 61,574 to 61,572.

The [pricing experiments](REPAY.md) include a seven-product example that first spends one point, then saves two. They also reproduce 61,567 through a four-value exchange and 61,565 by eliminating a long-lived copy. Run `"$bin/charge-replay" --bundled` after the build below for the controls on the supplied 62,036 seed.

## Build and run

Run from the repository root. The search, scheduling, physical coloring and symbolic replay run in Rust. This crate uses the shared [Rust archive and interval solver](../rust) and the two independent checks in [checker.py](../checker.py).

```bash
here=matmul/compounding16/fragment
bin="$here/target/release"
cargo build --release --locked --manifest-path "$here/Cargo.toml"
cargo test --release --locked --manifest-path "$here/Cargo.toml"
"$bin/sutro-fragment" --kind pair --mask 8 --width 5 --stride 1 \
    --gap 7 --cap 7 --beam 240 --span 6 --steps 2 --skip 37 --limit 1
```

The example runs on the bundled 62,036 seed without a database. `--out FILE` writes the lowest-cost candidate if one is selected. `--parent best` or `--parent HASH` reads an existing archive. `--file FILE` supplies IR directly. To submit new programs to the current archive, pass `--submit`. It uses the parent digest and the `rust_fragment` lane. Add `--ties` to retain equal-cost candidates. Search commands emit JSON, with extra lines from `--detail` where supported.

For a separate replay of the preserved archive, choose a **new** work directory. The shared [restore command](../restore.py) verifies the frozen results and checks the new database.

```bash
export SUTRO16_WORK="$PWD/matmul/compounding16/work/fragment-demo"
python3 -m matmul.compounding16.restore --out "$SUTRO16_WORK" --jobs 3
"$bin/fragment-replay"
"$bin/fragment-replay" --seed 6522 --audit
"$bin/fragment-replay" --extended --audit
"$bin/fragment-replay" --extended --study
```

`fragment-replay` reads [records.json](records.json), checks the parent SHA-256 and score, repeats each search and requires the recorded child bytes and counters. It asks the Python checker for a fresh verdict on every reconstructed child. It never submits a candidate. `--audit` also redoes the recorded matched controls. If you have the exact parent IR, use `--seed N --file FILE` to replay a single walk without restoring the archive. The measured runs used Rust 1.97.1 on 64-bit Linux. The beam uses unstable selection for equal priorities, so a toolchain change can affect exact replay.

### One recorded walk

```bash
"$bin/ring" --parent b789340c99ccace1 --walk 18 --seed 6522 \
    --width 6 --beam 150 --late --through --delay 0 --mask 14 \
    --targets 124 --flow 7 --check --audit 3
```

The child costs **61,668**. Its digest starts with `30eea63e5e37dbfd`. The two independent symbolic checks agree on 4,096 multiplications, 3,840 additions, 2,513 copies and a final-output charge of 4,169. The last repair covers instructions [9714, 9736) in its immediate input. Indices are zero-based, with the right endpoint excluded.

For a new search, the following command runs three walks with consecutive seeds on the current leader. Each walk stops on its first strict improvement or after the given number of proposals. The archive is consulted for the starting parent once per invocation.

```bash
"$bin/ring" --parent best --walk 40 --jobs 3 --seed 70101 \
    --width 6 --beam 150 --late --through --mask 15 \
    --targets 124 --flow 7 --submit
```

## How the search works

1. **Extract a fragment.** Convert physical addresses to immutable definitions. Count available addresses at every instruction cut. Tier `t` provides `2t - 1` addresses. A last read can release its slot for the result of that instruction. Group local products and incoming partial sums by the output value that must be produced.
2. **Replan input traffic.** For each matrix entry, tabulate possible copies, reads, releases and required exports by remaining product count and current scratch tier. The independent minimum ignores competition for addresses. Each transition pays its excess over that minimum, including the remaining estimate. The two operands can load in either order. `--late` permits postponing a required export. `--fork` can save a tier-two copy just before the last tier-one read.
3. **Rebuild the arithmetic.** A beam move normally schedules one multiplication. It can fold any subset of available summands into that product, keep other summands for later and choose a storage tier for the new partial. The beam merges identical dependency and storage states. Terminal sums must reach their required tier. Optional delayed additions let unrelated products go first. The solver limits beam width, order displacement and alternative scratch tiers. A failed search gives no proof of optimality.
4. **Change what crosses a cut.** The paired search, inventory dynamic program and cycle search below expose different ways to change the interface. An endpoint can cost more if the other endpoint or a distant run of reads covers the increase.
5. **Replay the whole program.** Remap old identifiers to the new definitions, account for every changed read in untouched code, and require the predicted total. Symbolic tags track the exact subset of inner indices for each output. Physical coloring, emission, reparsing and symbolic replay reject an infeasible result.

The extractor supports classical schedules with no dead definitions, one consumer per arithmetic value, up to 32 products and 32 distinct raw entries per fragment, up to 48 stored summands and at most eight terms in a local group. It follows unary arithmetic copies as part of the same reduction tree. It allows one incoming alias and up to two required outgoing copies for a raw symbol in an ordinary fragment. An unsupported slice is skipped or trimmed at its ends.

### Three ways to connect fragments

* [Paired windows](src/pair.rs) choose two disjoint intervals connected by live inputs or sums. They can change the tier of the connecting value, exchange two tiers, or shift part of the addition tree across the gap. A second mode [moves products](src/pair/transport.rs) or whole arithmetic groups. Every cut and read in the gap counts.
* [Inventory dynamic programming](src/seam.rs) chooses which live values and extra copies to keep at each cut between consecutive fragments. A transition runs the product beam for that pair of inventories. The best path can include locally costly transitions. The unmodified path stays available. A gap without a valid extraction resets the inventory.
* [Cycle search](src/ring.rs) represents a tier change over a lifetime, or a spare address across a cut, by an oriented arc. An edge between two arcs carries a local replan cost for their endpoints. A profitable circuit proposes a joint change across many fragments. The search replans affected fragments again with the **actual** crossing loads before accepting it. When no positive circuit remains, [tight edges](src/ring/zero.rs) can provide disjoint cost-neutral circuits.

The [walk](src/walk.rs) selects one of these moves or a sweep of ordinary single-window changes. The optional interval pass then changes assignments on several sampled tier pairs. [Exact attribution](../rust/src/attribution.rs) divides each input-copy charge among the products that use the copy and each sum charge among its contributing products. The walk compares each product with its previous charge and samples follow-up windows near increases. An iteration can change many local schedules. Only the walk endpoint is offered to the archive.

## Controls on the bundled seed

The first command at the top exchanges values 591 and 593 between tiers 1 and 2. Neither fixed-boundary solve improves with the same beam, span and product count. These three searches discard no layer for exceeding the beam width. Two reads of the first shared input and three of the other in the gap explain the extra point. The [test](tests/controls.rs) verifies the entire child digest.

| Fragment | Product indices | Instruction indices | Saving |
| --- | --- | --- | ---: |
| Left | [37, 42) | [70, 84) | 1 |
| Gap | [42, 47) | [84, 91) | −1 |
| Right | [47, 52) | [91, 102) | 1 |

Three broader controls on the same initial input exercise different searches. They are alternatives from the same parent.

```bash
"$bin/sutro-fragment" --kind pair --mask 63 --width 5 --stride 4 \
    --gap 1 --cap 7 --beam 180 --span 5 --steps 2
"$bin/ring" --first 4 --last 5 --width 6 --beam 256
"$bin/ring" --seam --mask 127 --delay 2 --width 5 --beam 180 --states 36 --delta 2
```

| Search | Verified score | Child SHA-256 prefix |
| --- | ---: | --- |
| Paired sweep | 62,010 | `f70749c34d6cd3a9` |
| Tier 4 and 5 circuit | 62,034 | `bebfd56dcb95f172` |
| Inventory path | 62,021 | `5291f50073c1c5d5` |

The circuit changes storage for two values and replans [8841, 8859) and [8948, 8960). The inventory path includes a two-point loss in [29, 38), offset by a three-point saving in [38, 47).

## Seven successive records

Each row starts from the previous child. The first parent is `b6a2b811cbc3fbb3`. Accepted sweeps are listed in the order cycle, inventory, paired, ordinary. Interval flips count assignments changed by the optional post-sweep pass, including repeat visits. Follow-ups count successfully extracted local starts. The ranges refer to the final repair in each walk.

| Seed | Score | Steps | Accepted sweeps | Interval flips | Follow-ups | Final repair | Child |
| ---: | ---: | ---: | --- | ---: | ---: | --- | --- |
| 6443 | 61,669 | 19 | 8, 9, 0, 0 | 0 | 1,832 | [1597, 1618) | `b789340c99ccace1` |
| 6522 | 61,668 | 18 | 0, 4, 9, 5 | 2,040 | 2,222 | [9714, 9736) | `30eea63e5e37dbfd` |
| 6553 | 61,667 | 7 | 2, 3, 0, 2 | 186 | 681 | [8919, 8940) | `f4b0b30c4e58090a` |
| 6593 | 61,666 | 39 | 0, 12, 10, 17 | 4,129 | 4,276 | [8735, 8764) | `055eb47744029613` |
| 6818 | 61,665 | 23 | 0, 8, 8, 7 | 1,076 | 3,557 | [7169, 7197) | `9d9c8291141b9301` |
| 6821 | 61,664 | 21 | 4, 7, 4, 6 | 3,237 | 2,825 | [9525, 9551) | `9fb82967bc1de546` |
| 6832 | 61,663 | 38 | 0, 15, 14, 9 | 4,497 | 4,168 | [9548, 9578) | `8f822af52446b287` |

These seven walks were selected after observing gains. [Batches A, B and C](campaign.jsonl) ran 159 walks on changing shared parents, taking 5,978 proposal steps and testing 692,355 follow-up starts. They also produced an equal-cost alternative at 61,664. The Rust drivers reported 559.25 seconds in total with three workers, about 1,238 follow-up probes per second including perturbations. That measurement excludes archive reads and submissions and includes contention from concurrent searches. The campaign log names the original parent for each batch entry and gives a command without submission flags. Replaying a historical entry requires the corresponding archive body.

### Matched checks

The [control harness](src/walk/audit.rs) uses separate random state. Each variant starts at the same parent, receives the same accepted-step operator schedule and operator-local seeds, and tests the same chronological product starts, widths and beam settings. Disabled operators are skipped. Changed dependencies can alter which local proposals and follow-up windows are feasible. Any strict follow-up is measured separately and never used to update a control trajectory.

The uniform comparison keeps the actual intermediate schedules. It samples feasible extraction starts without replacement, requesting the original number of probes at each step. An accepted repair can suppress a later overlapping probe. Each of three repetitions covered 19,561 probes across these seven walks.

| Variant | Walks reaching a lower cost |
| --- | ---: |
| Unchanged parent with the same follow-up starts | 0 of 7 |
| Interval pass only | 0 of 7 |
| All scheduled fragment moves, no interval pass | 2 of 7 |
| Ordinary fragments with interval pass | 0 of 7 |
| Multi-window moves with interval pass | 2 of 7 |
| Omit just the current step's interval pass | 6 of 7 |
| Uniform follow-up on the actual intermediate schedules | 2 of 21 |

For seed 6443 the original configuration had no separate interval pass and no ordinary sweep. These retrospective comparisons diagnose the observed paths. They cannot establish an expected success rate. In particular, six paths still exposed a saving before their final exchange.

### Fresh seeds on one parent

A second comparison used the 61,669 parent and the fixed settings of seed 6522. The twelve new seeds, 86001 through 86012, were chosen before measuring their results. Each walk took 18 steps. **None of the twelve improved.** The primary walks tested 26,622 follow-up windows. The three uniform controls per walk totaled 79,866 probes and also found no saving. All other matched variants stayed at 61,669. Even on this previously successful parent, the selected result was hard to repeat.

The [cohort](cohort.json) includes the neutral child digests and every control count. Recheck all twelve using the same Rust search and fresh independent checker verdicts.

```bash
"$bin/fragment-replay" --cohort --audit
```

### Continuing from other workers

A separate run started at `e9f77536bbf72bf4`, a 61,661 parent in the shared archive. This run enabled `--fork`. Seed 7104 took 37 proposals and reached 61,660 at `14c53e95a8ee4fed`. Seed 7122 continued for 35 proposals and reached 61,659 at `377aa83a9b8cefa3`. Both appear in the same replay file. Repeating those two commands with the same seeds and budgets but omitting `--fork` ended at 61,661 and 61,660 respectively. The switch changes which neutral schedules are reached and therefore the later proposals. This comparison does not isolate a single copy as the cause.

### Isolating a direct improvement

The last step need not be a follow-up. For every profitable paired or inventory sweep the [diagnostic](src/isolate.rs) removes unrelated edits and rebuilds a program for each independently profitable part. An inventory path can be cut whenever the original set of values and tiers returns. The replay checks each such program with both symbolic checkers. It also checks the actual full child submitted to the archive.

```bash
"$bin/fragment-replay" --seed 7442
"$bin/fragment-replay" --seed 7749
```

Seed 7442 started from `806771d75d54aca2` at 61,655. After 33 neutral steps it reached `566b39936dae8863`. Step 34 moved the complete arithmetic group containing multiplication 8821 earlier. That multiplication computes `A[7,14] × B[14,11]` using zero-based indices. Instruction 8816 stayed between the two edited intervals. Moving the work cost eight points on the left and saved nine on the right. The isolated edit reached **61,654** at `a2547925aa286776`. The full sweep and interval pass reached the same score at `23205f77d0340be5`.

| Solve on the same intermediate program | States expanded | Layers exceeding the beam | Saving |
| --- | ---: | ---: | ---: |
| Fixed left [8798, 8816) | 9 | 0 | 0 |
| Fixed right [8817, 8830) | 52 | 0 | 0 |
| Winning paired proposal | 266 | 0 | 1 |
| Merged [8798, 8830), beam 155, span 6 | 1,057 | 6 | 0 |
| Merged, beam 620, span 6 | 3,702 | 5 | 0 |
| Merged, beam 155, unrestricted product order | 1,421 | 8 | 1 |
| Merged, beam 620, unrestricted product order | 4,596 | 6 | 1 |

The first four rows used a beam of 155 and span six. The winning proposal's count excludes other proposals considered during the sweep. Removing the product order restriction recovered the point at both beam sizes. Increasing only the beam size did not. A zero saving means the specified search found no strict gain.

After another worker improved the shared record, seed 7448 started from `1d0bce9c08f0d82b` at 61,653. A follow-up at [9936, 9969) on step 25 produced `ff763f52f5368949` at **61,652**. The control omitting the final interval pass also succeeded. None of the three uniform comparisons did.

Seed 7749 started from this new child and took 31 neutral steps to reach `e36d86852fb5397e`. Step 32 changed the inventory between [9541, 9552) and [9552, 9569). Value 10059, the product `A[2,8] × B[8,12]`, moved from tier four to tier two. Value 10058, the product `A[1,8] × B[8,12]`, moved from tier two to tier four. The left fragment tied and the right saved one. Isolating these two fragments produced `a5e0fdfc948b8914` at **61,651**. The full child was `4c95432a3a360752` at the same score. Both checks agreed on each digest.

Neither fixed six-product solve improved. All four merged twelve-product solves improved, including the original beam of 140 and span six. One of the three uniform controls also found a saving during the earlier 31 steps. The inventory path was one way to find the point. In this example the alternative searches could reach the same score.

The direct checks use the search's immediate input, before the final improving step. Identifiers are input or instruction-result numbers in that program, with 512 as the first instruction result. Independent fixed-boundary solves preserve the assignments of values live at the cut. Report fields `fixed` and `merged` use the original beam and span. For merged intervals with up to twelve products, `free_order` removes the span restriction, `large_beam` quadruples the beam and `wider` combines these changes. A null control indicates that the interval was unsupported or skipped. A null saving inside a control indicates that it ran without a strict gain.

### Campaign totals

The [walk log](campaign.jsonl) covers 169 batches of three walks. Across the 507 walks, 21,351 proposals led to 21,077 accepted steps and 2,509,119 follow-up probes. The driver timers totaled 2,011.87 seconds, including the perturbations. Of the twelve archive records, ten came from follow-ups, one from moving a product between two fragments and one from an inventory change. These counts include runs on different parents and tuned settings. They do not measure an expected success rate for a new parent.

### Direct scans on a later parent

The [baseline log](baselines.jsonl) records nineteen direct searches on `63d7fdcffd03e711` at 61,649. These searches kept that parent fixed. Eleven paired searches moved products across gaps using widths from four to seven. They extracted 44,790 left fragments and priced 114,111 proposals. Eight single-window searches used the settings of the merged controls above, scanning 32,436 intervals with eleven or twelve products. The interval counts include repeat visits under different settings. **No direct search improved this parent.**

To repeat the first paired sweep after restoring the archive, run

```bash
"$bin/sutro-fragment" --kind pair --mask 48 --stride 1 \
    --width 5 --right 5 --mode 0 --delay 1 --beam 150 --late --fork \
    --seed 8401 --span 6 --steps 3 --gap 1 --parent 63d7fdcffd03e711 --jobs 1
```

## Search settings

Use `--jobs 1` through `--jobs 4`. Work partitions are independent. In walk mode the driver assigns consecutive seeds. Direct sweeps order the collected proposals before choosing disjoint edits. In the following tables, mask values are independent bits to add together.

| Shared settings | Meaning |
| --- | --- |
| `--beam N`, `--span S`, `--choices C` | Keep at most N search states per layer. Choose from S product indices starting at the first unscheduled index, or the entire fragment for zero. Try up to C temporary sum tiers. |
| `--jitter J`, `--seed K` | Add a deterministic integer between zero and J to the priority, with seed K. One read-cost point contributes 100 priority units. |
| `--guide G`, `--pressure P` | Reward progress on inputs with a high original bill. Penalize consuming scarce slots on tiers one and two. Walks sample the pressure and jitter internally. |
| `--delay D` | Zero folds the reduction into the last product. One admits independent delayed additions. Two also schedules a separate final addition for every multi-term group. Three does this for groups with at least two incoming summands. |
| `--late`, `--fork` | Delay exports as needed or permit a tier-two relay just before consuming the current tier-one copy. |
| `--width W` | Number of products per window in most modes. In walk mode the perturbation samples W, W−1 or W−2 with a minimum of three. |

### Direct and paired sweeps

The `sutro-fragment` binary accepts `--kind run` for a sliding product range, `--kind turn` for a change of adjacent inner-index pairs at one column, `--kind cross` for a range straddling a change of pair and `--kind column` for W consecutive column blocks sharing one pair. Use `--at A` for one run starting at product A. `--stride`, `--skip` and `--limit` control sampling. `--extra -1` requires a strict local saving. `--extra 0 --ties` allows ties.

With `--kind pair`, the left interval starts on the same product grid as `run`. Set `--right` to choose another right-hand width. The minimum gap `--gap` and search horizon `--far` count instructions. `--steps` selects offsets around a shared value's final use or nearby windows for product movement. `--mode 1` solves the right fragment first. `--slack` permits a local increase, while `--cap` and `--delta` bound the highest tier and the size of a price change.

| Pair mask | Move |
| ---: | --- |
| 1 | Shift an incoming partial sum between endpoints |
| 2 | Change the price of an input copy |
| 4 | Change the price of a partial sum |
| 8 | Exchange two connecting values' prices |
| 16 | Move a complete arithmetic group |
| 32 | Change which products contribute to a connecting partial sum |

`--leaders N` scans up to N entries tied for the lowest score in a live archive. `--every K` subsamples these parents and `--repeat-a` requires a repeated A entry. A local search signature suppresses repeat work and never substitutes for checking a candidate. The search stops after the first improved parent. `--brief TEXT --parent HASH` updates the lane's archive note.

### Cycles and inventory paths

The `ring` binary covers `--rounds N` partitions starting at `--offset I`. The basic cycle search checks tier pairs from `--first` through `--last` with maximum separation `--delta`. `--through` also prices potential savings at reads away from interval endpoints. `--feasible` controls repricing of local assignments already known to fit. Zero skips them, one includes changed raw operands and two includes all. `--slack` bounds local repair cost and `--retries` limits conflict retries. `--rotate N` enables up to N tight circuits if no profitable circuit remains. On the resulting neutral branch, `--flow T` can optimize interval prices through tier T and `--polish W` can test W-product follow-ups.

Use `ring --seam` for inventory paths. `--states` limits candidates at each cut. `--cap` and `--delta` bound repricing. `--slack` sets the allowed deficit relative to the unchanged inventory.

| Seam mask | Choice |
| ---: | --- |
| 1, 2 | Change one price or exchange two |
| 4, 8, 16 | Stage, drop or replace an input copy |
| 32 | Combine copy changes with repricing |
| 64 | Include values spanning multiple cuts |
| 128 | Also replan between unchanged inventories |
| 256, 512 | Carry two new staged aliases from one row, or extend that option to different rows |
| 1024 | Prefer cuts at column and inner-index changes |

### Walks

`ring --walk N` samples operators for at most N proposals. The walk mask selects cycles (1), inventory paths (2), pairs (4) and ordinary sweeps (8). Bit 16 adds occasional paired follow-up searches. `--flow K` samples between one and K tier pairs after an accepted perturbation, capped at 30. Zero skips that pass. `--targets N` limits the number of proposed follow-up starts per step. `--polish W` fixes the follow-up width, otherwise it varies from eight to twelve products.

`--focus F` limits the products used to nominate new starts. Bits 1, 2 and 4 select the first, middle and last thirds of the multiplication order. The default 7 includes all three. Bit 8 uses the initial walk parent as the attribution reference. Bit 16 ranks only raw-input charges, and bit 32 ranks only arithmetic and output charges. Using both keeps all charges. Bit 64 assigns arithmetic charges to the latest contributing product, which enabled the addition. This preserves the full cost when all charges are included. Bit 128 ranks input copies alone. Bit 256 spaces the first selection of starts apart by at least one third of the width, then fills remaining places without that restriction.

Walk mask bit 32 specializes paired sweeps for moving products. It samples 288 left starts and three right offsets using pair mask 48. The default paired sweep samples 96 left starts, two offsets and one of pair masks 15, 48 or 63.

`--check` requests a new official verdict even for a tie or a known digest. `--audit N` repeats matched controls and N uniform comparisons without consuming random draws from the primary search. Matched comparisons cover only rounds that requested follow-ups. A direct saving skips the follow-up. For paired and inventory sweeps, diagnostics for that round appear in `direct`.

The [extra walk masks](EXTENSIONS.md#walk-settings) add multi-window moves, changes to the price of live values and options for carrying neutral repairs into the next proposal.
