# Reassigning rows, columns and contraction indices together

The [Rust search](src/labels.rs) found a second route to **61,565**. Starting from `92dbbedb` at 61,567, it changed 1,944 product labels at equal cost. Joint allocation then produced a tentative 61,566 schedule with one conflict. The [migration solver](../migration/rent/src/bin/prefetch.rs) repaired that conflict by changing the order of nine packets. Its verified result was `d7005d4f` at 61,565 with 2,536 copies. The original order also led to 61,565 via `ac510274`. Both two-point savings came after the relabeling step or its control.

## Construction

Each product slot has a label `(row, column, k)`. Partition each of the three axes into disjoint classes. A product can change to any triple in the Cartesian product of its classes. The left input, right input and partial sum must match the projections `(row, k)`, `(k, column)` and `(row, column)`. Each of the 512 inputs, 4,096 product triples and 256 outputs must appear exactly once in its respective list. The instruction types and destination tiers stay fixed during the assignment. A copy of a raw input can be deleted in a strict search.

The [SAT encoding](src/labels/formula.rs) counts active values of each label at every tier. It preserves the class and tier of every retirement, allowing a different copy to retire. A read of an input needs a compatible active alias. An addition takes two live terms for the same output in the original operand tiers. The solver wrapper checks the assignment against every clause before reconstruction. The [witness builder](src/labels/witness.rs) turns counts back into actual operands, prunes dead copies and checks the full program including physical addresses.

By default, no input read may get more expensive and at least one must get cheaper. A deleted copy counts as a zero-cost read. `--debt D` allows up to D units of extra read charges if savings cover them. `--neutral` permits equality and disables deletions in the SAT model. Pruning can still remove a copy with no readers. `--fixed` freezes the initial input labels and the products as a control.

Use `--sets R,C,K` to group all indices selected by each hexadecimal mask. Zero leaves an axis unchanged. Use `--pairs RCK` for decimal counts of disjoint row, column and contraction pairs. The [pair generator](src/labels/partition.rs) keeps row pairs inside the 5+5+6 strips and column pairs inside the two halves. It breaks a global renaming symmetry by ordering the first appearances of paired names.

## What changed

For each input and output, collect the 16 multiplication ranks using it. Sort these groups to ignore renamings of whole inputs or outputs. The three entries of `diff` count new groups of ranks on the left, right and output sides. `moved` counts individual product positions with changed triples before removing renaming symmetries.

| Parent | Score | Neutral draws | Changed rank groups in at least one class | Most positions changed | Strict gains |
| --- | ---: | ---: | ---: | ---: | ---: |
| `7347543d` | 61,572 | 80 | 79 | 3,590 | 0 |
| `92dbbedb` | 61,567 | 136 | 134 | 3,336 | 0 |
| `ac510274` | 61,565 | 96 | 95 | 3,476 | 0 |

All 312 draws used seed 4732123 and sampled the pair counts `788,708,88,588,353,778,566,688`. Each arm restarted the same random sequence. The selected `11cd415d` changed 131 left, 136 right and 52 output groups. Each draw tested a single assignment. These figures describe a search sample.

On `ac510274`, strict searches over each of the three whole row strips, each column half and each contraction half returned unsatisfiable. They used zero debt and one active axis at a time. On the earlier `5c57ece9`, grouping rows zero through four saved four points from 62,906 by removing a copy. Both the free and fixed controls reached 62,902. The free one moved 1,036 product labels.

The optional [price screen](src/labels/prices.rs) ranks ties with the parent's capacity prices held fixed. It prices each input independently with arbitrary fanout. For each output it matches 31 births to 30 addition operands and a final read. Each edge can transfer across tiers. The reported discount is a difference of relaxed costs. Independent paths can compete for the same space.

On `7347543d`, 76 of 80 assignments had a positive discount. The highest was 143,986,765 / 7,207,200, or about 19.98 points, for `41113bd9`. This assignment changed 2,260 positions and 127 left, 124 right and 34 output groups. Full joint allocation reached 61,568 on that order (`5f85ca9d`), exactly the same score that full allocation reached on the parent. The screen identified different demands without demonstrating an advantage over the original layout.

## Replay

First [restore the shared archive](README.md#build-and-replay). Run from `matmul/compounding16` with that work directory selected. The recorded SAT results used the Z3 4.8.12 executable and gzip. Different SAT solver releases may choose different satisfying assignments.

```bash
cargo build --manifest-path layout/Cargo.toml --release --locked --bin labels
cargo build --manifest-path migration/rent/Cargo.toml --release --locked --bin prefetch
layout/target/release/labels --parent 92dbbedb --pairs 708 \
  --seed 9980051252928757585 --neutral --expect 11cd415d
sha256sum packing/starts/11cd415d.relaxed.json
migration/rent/target/release/prefetch --parent 11cd415d --seed 10521541 \
  --relaxed packing/starts/11cd415d.relaxed.json --resolve 12 --detail \
  --expect d7005d4fb0cac7b9f2dd89e69baec1a6030664c41fc9dd5ef5c872c959827684
```

The [saved allocation](../packing/starts/11cd415d.relaxed.json) has SHA-256 `15813de12fb5d46cad658546b475277dc160408ebbec0b929715c9254b630045`. This intermediate schedule has a tier-one conflict at zero-based operation 3,242. Reordering the transfers alone failed after 2,652 subsets. The repair uses 2,913 search states and checks the final digest. The saved intermediate allows replay without rerunning the joint allocation.

To reproduce the price screen for the highest ranked example and check the full [manifest](label_runs.json), run the following.

```bash
layout/target/release/labels --parent 7347543d --pairs 708 \
  --seed 13064056694815268185 --neutral --expect 41113bd9 \
  --rents packing/transfers/49a2492ad87bc1d8a57447814747afeda40c3863d4b230d743ef98c45aa693a8.json.gz
cargo test --manifest-path layout/Cargo.toml --release --locked --test labels \
  -- --ignored --nocapture --test-threads=1
```

The [replay tests](tests/labels.rs) check 15 individual cases and all 312 sampled assignments. They compare the full ordered JSON records after removing elapsed time, verify scores and digests, and submit nothing. The two tests took 634 seconds together in a serial release run on the development machine.
