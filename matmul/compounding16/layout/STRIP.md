# Scheduling all instructions in a short interval

On the bundled **62,036** program `strip` saves **45** weighted reads and reaches **61,991**. The first pass finds 21 disjoint improvements. They include 14 changes to which copy a multiplication reads, four copy deletions and three changes to the addition trees. This saves 22 points. Repeating the search saves five more. A third identical pass finds no improvement. Widening the intervals and changing which terms feed each sum saves five points. Three paired edits save one point each. [Rebuilding whole reductions](REDUCTIONS.md) saves nine more, including two points from a single interval. Combining those choices with a new input copy saves the final point.

The same search on `7347543d` at **61,572** finds no improvement. With ties allowed, a separate pass changes the identities of the products at 2,475 of the 4,096 positions at equal cost. These results concern specific intervals, edits and starting programs.

Run [`seed_path`](README.md#build-and-replay) to rebuild the complete 15-step result directly from the bundled seed. It uses only the selected intervals. The examples below show how to search for them.

## Two examples

Run from the repository root. The first example needs the bundled program only. It adds a copy of the input at index 1 and directs two multiplications to it.

```bash
dir=matmul/compounding16/layout
bin="$dir/target/release/strip"
cargo build --manifest-path "$dir/Cargo.toml" --release --locked --bin strip
export SUTRO16_WORK="$PWD/matmul/compounding16/work/layout/interval-demo"
"$bin" --parent seed --window 519,552 --lag 35 --levels 15 --keep 0 --beam 0 \
  --budget -1 --take 1,544,551 --expect a574ce6389c53960
```

All value numbers in `strip` refer to the parent. Inputs are numbered 0 through 511. Value 512 is the result of the first instruction. Both endpoints in `--window` are inclusive. The new copy occupies tier 1 at position 548. Original value 546 moves from tier 1 to tier 2. The total drops to 62,035. Reordering the original graph alone has minimum cost 62,036 in this interval. Inserting that copy while requiring the prepared order also fails to save a point.

Use a separate work directory for the two full passes below. Submission runs the external checks and stores the first result for the second pass.

```bash
set -- --window 512,545 --lag 10 --levels 15 --keep 0 --beam 0 \
  --budget -1 --stride 7 --pack --menu --reshape --exchange 5 --subset 5 --bypass
"$bin" --parent seed "$@" --submit --expect 9a8d240f06446b3c
"$bin" --parent 9a8d240f06446b3c "$@" --submit --expect 3e3ebc116d5d7bf0
"$bin" --parent 3e3ebc116d5d7bf0 "$@"
```

| Starting score | Changes available | Proposals | Improvements | Distinct winning intervals | Selected | Score |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 62,036 | Order and temporary tiers only | 1,496 | 17 | 17 | 5 | 62,030 |
| 62,036 | Also rotations and copy deletion | 24,067 | 191 | 34 | 12 | 62,023 |
| 62,036 | Also changes of input supplier | 223,565 | 320 | 65 | 21 | 62,014 |
| 62,036 | Same choices, prepared order only | 223,565 | 4 | 2 | 1 | 62,035 |
| 62,014 | Full menu again | 223,094 | 24 | 14 | 5 | 62,009 |
| 62,009 | Full menu again | 222,494 | 0 | 0 | 0 | 62,009 |
| 61,572 | Full menu on `7347543d` | 228,000 | 0 | 0 | 0 | 61,572 |
| 61,572 | Full menu on `ec3ee34b` | 225,799 | 0 | 0 | 0 | 61,572 |

The first full pass moves 158 product positions. The second moves two, keeps four rotations and removes one copy. Every row uses the same range of temporary tiers and disables both beam limits. A lag of 10 still restricts issue order. Each scan starts at value 512, steps by seven and stops at the last complete 34-instruction interval. Each row counts overlapping proposals, so only the last column describes the score of the assembled program.

## What is optimized

The [scheduler](src/strip.rs) accepts one edited dependency graph of at most 63 instructions. At entry, it counts the free addresses in each tier. Each candidate instruction reads its operands, releases their slots on the last read and writes its result. Every value read later outside the interval keeps its required tier. A temporary can choose any tier through `--levels`, up to 15.

The initial charge treats every temporary as if all its readers cost one. Assigning tier z adds `(z−1) × reads`. The dynamic program remembers which instructions have issued and the tiers of temporaries that still have readers. For a fixed graph these determine all remaining capacities. It keeps only the cheapest prefix for each state. For ties, a nonzero seed awards reproducible bonuses for moving instructions.

The [lower bound](src/strip/cover.rs) finds pairs of temporaries that necessarily coexist. Each producer must strictly precede some reader of the other. Such a pair cannot share the unique tier-one slot. A minimum weighted vertex cover of the resulting graph lower-bounds the surcharge, with each weight equal to the number of readers. A value forced to overlap an existing tier-one assignment pays its weight directly.

* `--lag L` permits issuing a ready instruction up to L positions past the earliest unissued instruction in the prepared graph. A new copy starts just before its first assigned read. If a reader switches to a later copy, that copy and its prerequisites move forward to restore topological order. Lag zero fixes this prepared order.
* `--keep K` and `--beam B` bound the number of states per issued subset and per depth. Zero disables each limit. `--lag 63 --levels 15 --keep 0 --beam 0` covers all topological orders for that graph and those temporary tiers. It can be expensive.
* `floor` is the lower bound before issuing any instructions. Using tier 16 or higher costs at least `floor + 14`, since the bound counts at most one extra unit per reader. This permits small cases to rule out omitted higher tiers too.
* `--budget D` requires a cost at most the parent score plus D. With positive D, inspect the candidate's `score`. The summary's `best` also includes the parent.

The [interval selector](src/strip/pack.rs) keeps the best result per pair of endpoints and solves weighted interval scheduling over these results. It prioritizes total savings, then changed product positions, then edit count. `--short` puts copy savings immediately after read savings. It remaps all surviving references, verifies physical capacity and recomputes the score and product changes. Packing requires unchanged exterior tiers, retained sum copies and a nonpositive budget. The single JSON result reports `tried`, `found`, `intervals`, `selected` and the selected changes in `pieces`.

## Edits and outside paths

* `--drop V` deletes a local input copy whose readers are all local. For a sum copy, it writes the single-use source directly at the outgoing tier. `--bypass` tries each eligible input deletion. `--birth U,V` makes a new copy of U for reads starting at V, and `--suffix N` tries up to N final local reads as split points.
* [Reader changes](src/strip/routing.rs) allow a new copy for a particular set of product reads (`--take`) or exchange reads in either direction between two existing copies (`--switch`). `--subset N` and `--exchange N` enumerate sets of up to N products. New copies require at least two products in this scan. `--paired` combines two edits on different inputs. `--replace` combines a reader edit and a deletion on another input.
* `--rotate V,K` moves child K of addition V up to the parent addition and moves its sibling from the parent down to V. `--reshape` tries both choices at each eligible pair. By default it combines rotations with the requested input edits. `--menu` instead tests the original graph and individual edits separately.

[Exterior changes](src/strip/outside.rs) offer another way to free slots. For two tiers, a value on the cheaper tier can be moved to the dearer one along an arc from birth to last read. A reverse arc moves a dear value to the cheaper tier. The cost is the tier difference times the number of reads, with sign chosen by direction. Adjacent times are connected where the corresponding tier has spare capacity. The solver skips pairs with a negative cycle in the original assignment. It uses potentials and Dijkstra's algorithm to keep a cheapest outside path for each reachable pair of boundary edges. It then solves the interior with the new crossing assignments.

`--outer Z --gap G --margin C` selects tiers through Z, tier differences through G and exterior charges up to C. `--visits 0` removes the limit on settled nodes per start. `--couple` combines two disjoint tier pairs. These settings explore a limited family of exterior assignments.

On the seed in `[10977,11012]`, fixed exterior tiers give 62,035. The greatest offered exterior saving comes from moving value 10980 from tier 7 to 3, worth four reads. That proposal cannot complete with a strict overall gain. Moving 11004 from tier 3 to 2 saves only one externally but reaches 62,034. Of 59 offers, 20 reach 62,035 and three reach 62,034.

## Moving contributions between sums

The [term enumerator](src/strip/terms.rs) allows two distinct local additions to exchange disjoint contributions to the same output. A contribution can be a single product or a partial sum carried from before the interval. Each needs a unique reader. The search compares the sets of contraction indices in the two terms, reroutes both readers, restores a topological order, then schedules the interval. `--trade U,V` selects one pair. `--regroup` enumerates all such pairs. These choices include rotations of nested additions. Preparing an exchange can move a later operand forward. The rotation routine can move an earlier addition back. With lag restrictions, they can find different schedules even for the same mathematical reassociation.

On the bundled program, the following exchange uses an incoming partial of C[11,12] carrying 14 products and a single product with inner index one. It reduces the score from 62,036 to 62,035.

```bash
"$bin" --parent seed --window 7612,7645 --trade 7398,7641 \
  --levels 15 --keep 0 --beam 0 --lag 10 --budget -1 --expect f68fc487d537fbdb
```

Starting at 62,009 on `3e3ebc11`, widen the intervals from 34 to 41 instructions and increase the lag from 10 to 11. The following three scans share the same intervals and tier limits.

| Available changes | Proposals | Improvements | Distinct winning intervals | Selected | Score |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fixed dependencies | 1,495 | 0 | 0 | 0 | 62,009 |
| One rotation | 20,484 | 8 | 3 | 2 | 62,007 |
| One exchange of terms | 23,400 | 34 | 12 | 3 | 62,006 |

The three selected exchanges affect C[5,0] once and C[5,7] twice. They change 15 product positions in total. Running the term exchange scan again selects a single interval from 23,418 proposals and reaches 62,005. The new interval exchanges a local term with value 2328, which was produced earlier. A final scan combining both sets of choices with the original dependencies finds two successes at one interval, reaching 62,004. Use the restored archive for this sequence.

```bash
set -- --window 512,552 --regroup --levels 15 --keep 0 --beam 0 \
  --lag 11 --budget -1 --stride 7 --pack
"$bin" --parent 3e3ebc116d5d7bf0 "$@" --expect f00988e055dc0269
"$bin" --parent f00988e055dc0269 "$@" --expect 08896c8e9b704304
"$bin" --parent 08896c8e9b704304 "$@" --menu --reshape --expect 0c81ea7e98af4343
```

## When two edits are necessary together

Each of the next three intervals saves one point. The four entries on each row hold the exterior tiers fixed and optimize the same interval for all topological orders. The lag exceeds the interval length minus one, both beams are disabled and the initial bounds rule out any improvement at tier 16 or higher. These comparisons concern the two selected edits. Other edits may lead to the same score.

| Parent | Interval | Unchanged graph | First edit | Second edit | Both |
| --- | --- | ---: | ---: | ---: | ---: |
| `0c81ea7e` | 6173–6197 | 62,004 | 62,004 | 62,004 | 62,003 |
| `76f73537` | 6700–6733 | 62,003 | 62,003 | 62,003 | 62,002 |
| `1d7b9295` | 5993–6026 | 62,002 | 62,002 | 62,002 | 62,001 |

In the first interval, products 6187 and 6188 feed the same addition for C[11,8]. Each can switch one B read from tier two to tier one. One needs an earlier alias, the other needs a later one. Taking both saves two multiplication reads at a cost of one additional unit for addition reads. A wider scan using `--paired` at lag nine found just two improvements among 1,925,588 proposals. Six of 180 two-alias proposals win on this single interval without the lag restriction. The example uses zero-based proposal 53.

```bash
set -- --parent 0c81ea7e98af4343 --window 6173,6197 --lag 25 \
  --levels 15 --keep 0 --beam 0 --budget 0
"$bin" "$@"
"$bin" "$@" --switch 6174,6178,6188
"$bin" "$@" --switch 6172,6192,6187
"$bin" "$@" --exchange 1 --paired --start 53 --count 1 --expect 76f735375d2ade14
```

The second interval switches product 6713 to a later tier-one copy of B[8,8]. This product contributes to C[14,8]. Exchanging two contributions to a **different output**, C[10,8], lets the search realize the saving without an offsetting cost.

```bash
set -- --parent 76f735375d2ade14 --window 6700,6733 --lag 34 \
  --levels 15 --keep 0 --beam 0 --budget 0
"$bin" "$@"
"$bin" "$@" --switch 6695,6716,6713
"$bin" "$@" --trade 6708,6729
"$bin" "$@" --switch 6695,6716,6713 --trade 6708,6729 --expect 45e18c6877782485
```

The discovery run at lag 10 with `--tree 0 --tree-cap 12 --regroup --pack` chooses the same two edits and a different schedule at 62,002 (`1d7b9295`).

The third interval changes which copy of B[13,14] product 6008 reads. The other edit exchanges an incoming two-term sum and a local product for C[12,14]. An initial scan using `--exchange 1 --regroup --pack` at lag 10 found two successes among 449,108 proposals. With `--tree 0 --tree-cap 16 --regroup` in 41-instruction intervals at lag 11, none of 1,521,208 proposals worked. The capped trees cover different choices.

```bash
set -- --parent 1d7b929506fcb640 --window 5993,6026 --lag 35 \
  --levels 15 --keep 0 --beam 0 --budget 0
"$bin" "$@"
"$bin" "$@" --switch 5998,6001,6008
"$bin" "$@" --trade 5906,6016
"$bin" "$@" --switch 5998,6001,6008 --trade 5906,6016 --expect 95e3c88db217c6e9
```

With `--paired`, use `--same-line` to require one row of A or one column of B. Use `--shared-sum` to require two distinct products read by the same addition. On two programs at 61,572, no proposal in the table below reduced the score. These scans use 41-instruction intervals every seven instructions and no beam limits.

| Edits | Lag | `7347543d` proposals | `c10b8388` proposals |
| --- | ---: | ---: | ---: |
| `--regroup` | 11 | 24,692 | 24,556 |
| `--exchange 1 --paired --same-line` | 10 | 139,643 | 134,528 |
| `--exchange 1 --subset 2 --paired --shared-sum` | 10 | 177,225 | 183,967 |

The later [forest and all-output experiments](REDUCTIONS.md) begin at 62,001 and allow changes to terms carried beyond the interval.

## Rebuilding the suppliers of an input

The [tree enumerator](src/strip/trees.rs) keeps every input copy present at the entrance and every exported copy. It can remove one through N internal copies of one input with `--tree N`. With `--tree 0` it keeps all copies. Every surviving copy and multiplication using that input can select any available supplier, even one issued later in the old program. The search rejects cycles and requires a local reader for every retained alias that expires in the interval. Copies already held at the entrance can have separate histories, so the resulting local graph can be a forest. The default `--tree-cap 256` limits plans for each symbol in each interval. Zero removes that limit. The enumerator handles up to 64 suppliers of a symbol.

`--companion K` combines the first tree with one change to an intact tree for a different input, with up to K such changes per symbol. A multiplication can switch both of its suppliers at once. Before scheduling a packed tree proposal, a cheap lower bound prices all internal temporaries at one and enforces a minimum of three for each binary instruction. Both operands must be live before the read, and only one can occupy tier 1. This eliminates many proposals before cloning the program.

On `7347543d` the starting copy count is 2,614. The following comparison keeps the **61,572** score, scans intervals of 41 instructions every seven and uses `--pack --short --levels 15 --keep 0 --beam 0`. One deletion by bypass redirects all readers to the original source. Each of the four capped tree scans keeps up to 64 plans per symbol. No beam limit applies.

| Supplier changes | Lag | Plans | Selected intervals | Copies removed |
| --- | ---: | ---: | ---: | ---: |
| Single bypass, including unchanged inputs | 10 | 9,429 | 137 | 73 |
| Remove one, capped | 0 | 75,514 | 75 | 75 |
| Remove one, capped | 10 | 75,514 | 78 | 78 |
| Remove one to three, capped | 0 | 76,497 | 72 | 89 |
| Remove one to three, capped | 10 | 76,497 | 75 | 91 |
| Remove one to three, uncapped | 10 | 1,051,566 | 77 | 93 |

In the last row, 35 products change position. Copy reads save 133 points. Multiplication and addition reads cost 126 and seven more, respectively. A second pass capped at 64 reaches **2,517** copies. The [global assignment study](../RESULTS.md) also reaches shorter programs. The copy count is a secondary measure here.

```bash
set -- --window 512,552 --stride 7 --lag 10 --levels 15 --keep 0 --beam 0 \
  --tree 3 --short --pack
"$bin" --parent 7347543d579d091c "$@" --tree-cap 0 --expect fd2c8e461587dfe4
"$bin" --parent fd2c8e461587dfe4 "$@" --tree-cap 64 --expect 0397ab03aec4232f
```

On `c10b8388` and `b74504e7`, each already at 2,505 copies, the uncapped scan tries 970,822 proposals apiece and finds no shorter tie. On `c10b8388` a separate test combines input changes with exterior paths. It uses 34-instruction intervals, through tier seven and up to 20 exterior options. No tie appeared among its 268,503 proposals. The two-tree test with 41-instruction intervals, lag 11, uncapped deletions and up to four companion trees per symbol also finds no tie in 14,529,818 proposals. Replacing the companion input with one exchange of output contributions yields no tie in 13,234,532 proposals.

## Cost of screening input choices

In a packed scan, `--no-screen` disables the early binary-read bound. The two settings gave identical packed results for each case below, including the selected intervals and program digest. Times are medians of three runs of the same release executable, alternating the order of the two settings. They reflect the shared machine used for these tests. The manifest includes all six timings per case.

| Cases in the manifest | Proposals | Feasible | Selected | Screened | Unscreened | Result |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `paired-cost`, `paired-control` | 50,000 | 2 | 1 | 2.16 s | 10.30 s | 62,003, `76f73537` |
| `tree-cost`, `tree-control` | 100,000 | 418 | 35 | 3.29 s | 22.38 s | 61,572, `e70676c9` |

## Two 14-instruction examples

The 2,520-copy parent `d9534bcb` is already at its [restricted minimum](../RESULTS.md) for a fixed order. With lag 10 and up to 64 plans per symbol, the tree search removes two further copies, changing six product positions. The same two intervals and input choices also work on `f44d3a35`. The two deletions can each be reproduced by ordinary bypass once the interval is known. In the following shorter examples lag 20 permits every topological order.

```bash
set -- --parent d9534bcbe3e83603 --levels 15 --keep 0 --beam 0 --budget 0
"$bin" "$@" --window 3226,3239 --drop 3226 --lag 20 --expect a78cb567cb291845
"$bin" "$@" --window 5425,5438 --drop 5425 --lag 20 --expect 45949f77a7a5fe5c
"$bin" "$@" --window 3226,3239 --stride 2199 --lag 20 --tree 3 --tree-cap 0 \
  --pack --short --expect 91af20aeca8fd2b7
```

* Removing value 3226 saves one copy read and redirects three products to a tier-one copy of B[6,5], saving three more. Four arithmetic values move from tier one to two, consuming the saving. Product 3238 and addition 3239 pass three instructions.
* Removing value 5425 saves one copy read and one read of A[15,12]. Product 5437 moves forward together with the copy at 5433. It uses tier four in place of tier two until addition 5438, consuming both points.

Forbidding reordering increases the minimum costs after these deletions to 61,574 and 61,575 respectively. In each case the initial lower bound at lag zero equals the attained cost. Removing the last instruction from either interval prevents a tie even when its remaining instructions can move freely. The final command samples four intervals with a stride chosen to include both examples. It assembles the two successes at 61,572 and 2,518 copies.

## Deleting the two partial-sum copies

The following cases use the 61,572 program `7347543d`. The two options in `--take` after the donor number are product value numbers. Flattened matrix indices start at zero.

```bash
"$bin" --parent 7347543d579d091c --window 658,689 --drop 672 --lag 32 \
  --levels 15 --keep 0 --beam 0 --budget 0 --take 48,660,671 \
  --expect d9324831ae72b52f
"$bin" --parent 7347543d579d091c --window 3926,3971 --drop 3948 --lag 46 \
  --levels 15 --keep 0 --beam 0 --budget 2 --expect 3977cc14444ab1ec
```

The first copy moves a partial of C[4,4] from tier 2 to tier 4. The first command instead writes the partial directly at tier 4. It makes a new tier-two copy of A[3,0] for products 660 and 671. The score remains 61,572. This was the only success in the scan of 147 changes to one set of product readers. With two simultaneous supplier changes and lag 10 there was one success in 7,606 proposals, again using A[3,0].

The second copy moves a partial of C[10,4] from tier 1 to 8. After deleting it, the best cost in the given interval with the other dependencies and exterior fixed is **61,574**. The second command attains it. With `--budget 1` the solver finishes with no path. No lag or beam restriction removed a state. The lower bound before scheduling is 61,562, excluding any better result that uses a temporary at tier 16 or higher.

All the following additional scans on the second interval fail to reach 61,573. They have lag 46, levels 15 and both beam limits disabled. Their minimum initial bound is at least 61,560, so higher tiers cannot close the gap either. These are separate families of edits to the graph after removal of copy 3948.

| Additional choices | Graphs tested |
| --- | ---: |
| Input suffix or deletion, including unchanged inputs | 58 |
| Same choices with one rotation | 116 |
| One new set of product readers or alias exchange | 417 |
| Same choices with one rotation | 834 |
| One reader edit and a different input deletion | 2,529 |
| Exterior path through tier 15, gap up to 8, cost up to 2 | 67 |

A further scan of 65,487 pairs of reader edits with lag 10 found no tie. The lag restriction matters for this scan. These tests leave larger intervals and different combinations of edits open.

## Equal-cost alternatives and follow-up walks

On `7347543d`, intervals 28 instructions wide every 14 instructions give 752 positions. With seed 26396504 and lag 10, allowing rotations and bypasses selects 361 intervals and moves 2,432 product positions at the same score (`76de489b`). Adding reader changes through size four selects 362 intervals and moves 2,475 product positions (`ec3ee34b`). The latter set has 242 rotations, 71 reader edits and 20 deletions. The remaining intervals change order or tiers only. The beam trimmed at least one layer in 15 of 9,944 proposals in the first scan, and 118 of 81,375 in the second.

The [drift worker](src/strip/drift.rs) can try 14 stages of local reordering before a shared storage pass and a [fragment walk](../fragment). The retiming and follow-up use separate random streams. Each stage samples up to seven intervals of 28–34 instructions near products in the zero-based half-open range `[3328,4096)`. It accepts the first changed schedule with no increase.

* On `7347543d`, 48 paired seeds with 17 follow-up steps yielded zero wins in each of four arms. The arms used zero stages, local changes only, an exterior change, or two exterior changes. The same 48 seeds with zero stages on each broad tie above also yielded zero wins.
* On the earlier 61,586 parent `2260e97c`, 24 paired seeds with 38 follow-up steps yielded 18 wins with local changes and 17 with zero stages. Twelve seeds won in both arms, six only after reordering, five only in the control and one in neither. All wins came during the follow-up. This small comparison provides little evidence of a general advantage.

## Replaying the saved trials

The seed-only examples at the beginning work in a new directory. For the other commands, first [restore the shared archive](README.md#build-and-replay) and set `SUTRO16_WORK` to that restored directory. The [manifest](strip_runs.json) records the exact arguments, parent hashes, costs, bounds and fingerprints. The [integration test](tests/strip.rs) reruns the workers without submitting programs. It hashes the ordered JSON rows in blocks of 512 after removing elapsed time and archive receipts. The packed runs hash their summary of selected intervals and the aggregate counters.

```bash
dir=matmul/compounding16/layout
cargo test --manifest-path "$dir/Cargo.toml" --locked --release --features repair \
  --test strip strip_examples -- --ignored --nocapture --test-threads=1
cargo test --manifest-path "$dir/Cargo.toml" --locked --release --features repair \
  --test strip strip_sweeps -- --ignored --nocapture --test-threads=1
```

Set `STRIP_CASE` to a comma-separated selection in the appropriate group. For example, `STRIP_CASE=first-take,second-bound,second-cost` selects three short cases. Ordinary library tests include exhaustive comparisons on small schedules, brute force on weighted covers, reconstruction of synthetic transfers, supplier changes, exterior capacity checks and composition of overlapping offers.
