# Schedule templates for classical 16×16 multiplication

This Rust worker searches complete schedules of 4,096 products and 3,840 additions.
Lower read cost wins. Its two isolated changes compose to **61,620 from 61,622**.
The controlled tests on 61,610 and 61,608 found no further savings. These are local results,
and no optimality claim follows from a failed search.

The follow-up [sparse schedule studies](SPARSE.md) cover partial copies, a two-point
repair on the 61,606 parent, and constrained searches on the 61,596 family.
The follow-up includes 192 replay cases. Use `--sparse-replay all` for those.
A separate 42-case `relay_survey` example checks a recurring transfer on
six related schedules through 61,594.

## Running and replaying

Run these commands from `matmul/compounding16/templates`.

```sh
cargo build --release --locked --offline
cargo test --release --locked --offline
B=target/release/sutro-templates
"$B" --replay transfer
"$B" --replay quick
"$B" --replay all
```

The bundled `../seeds/best_62036.ir` suffices for `transfer` and `interfaces`.
The other suites use fixed archive entries. On another machine, restore the archive
or supply `--reference /path/to/61622.ir` and `--recent-reference /path/to/61610.ir`.
The quick suite only needs the first extra reference. Full parent hashes follow.

| Cost | SHA-256 |
| ---: | --- |
| 62,036 | `f975e0d3ef376c5aa64fc362032da0a1f88f22a055e0c58c5fa1e4fe99f3aa26` |
| 61,622 | `ee2110b4f0df2c13703dfdd80c2081962296ad4f1c762ae846fb2a00ff9e3d1a` |
| 61,610 | `d301dc60c3592d4e1e170e8b58ae9ba8d8bdcf5e45e017c23be0d94fa6eb142d` |

`replay.jsonl` stores [suite, variant, seed, steps, cost, SHA-256, probes].
`src/replay.rs` reconstructs each command and the intermediate used by the composed test.
It verifies the parent, final cost, digest and probe count. Two-stage runs check both receipts.
Probes count local queries for single sweeps or strict follow-ups for walks. They exclude
any preliminary repayment attempts. Different states can admit slightly different numbers of
eligible cuts at the same starts. All search and replay loops use Rust. The shared archive
uses Python 3 for the official and independent symbolic checkers. Replay never submits.

## Reproducing the two changes separately

Product offsets and matrix coordinates use zero-based indexing. The first command
reschedules C[12,7] and C[10,7] across their entire reductions. It keeps the original
cost, then a single repair of 11 products at 1,372 saves one. The second command
reschedules three overlapping windows and exchanges the tiers of two partial sums.
A single 12-product repair at 3,989 saves another point.

```sh
parent=ee2110b4f0df2c13
"$B" --parent "$parent" --check --out target/pair.ir \
  --single --axis 1 --gap 47 --guide 1200 --beam 106 --repair-beam 152 --span 6 --forks \
  --low 11 --high 11 --samples 0 --from 1372 --to 1373 --left 199 --right 167 \
  --solver-seed 9647479369267229101 --repair-seed 1429855002794492468 \
  --repair-pressure 90 --seed 35104 --block --timing 3
"$B" --file target/pair.ir --check --out target/both.ir \
  --seed 2942 --walk 4 --contracts 575 --reroute 160 --arm free --width 7 --count 400 \
  --tries 4 --beam 87 --span 6 --follow 166 --flow 0 --repair-beam 145 --fragment \
  --full 0 --low 6 --high 12 --delay 1 --pin 3992,3989,3993,- \
  --tier-plan '[[[3997700,2],[1900548,4]],[],[],[]]' --at-final 3989
```

The expected IR digests begin `5370a4d2dbf5c257` and `ec46a2516d43330d`.
Replacing `--file target/pair.ir` with `--parent "$parent"` in the second command
isolates the other one-point improvement, `65330b547ecf50a4`.

## Matched checks

* **Transfer.** On the 62,036 seed, 4,073 common ten-product windows got three tries
  each at beam 64. For seeds 287, 7301, 7302, 7303, importing a distant output pattern
  gave 62,012 / 62,008 / 62,005 / 62,000. Reusing the local pattern gave
  62,015 / 62,015 / 62,015 / 62,014. Fixed order gave 62,020 in every run.
  Shuffled patterns gave 62,032–62,035. Free order won at 61,962–61,963 and consumed
  about 4–5 times the elapsed time in these runs. With free order capped at 900
  windows, it still won three out of four cases. For the same seeds the scores were
  61,997 / 61,995 / 61,986 / 62,001. These capped runs took 2.57–3.12 seconds versus
  2.33–2.61 seconds for the donor sweeps. Elapsed times depend on machine load.
* **Paired outputs.** The `pair` tests show that the isolated win survived removal of
  block moves. It disappeared under identity assignment or fixed addition timing.
  In `pairs`, seeds 35101–35112 gave five one-point wins with paired outputs, five
  with the paired operator alone on the same seeds, and zero when it was removed.
  These repeated gains cluster near the same products. They do not add together.
* **Boundary changes.** Only one of the 16 subsets in `pins` succeeded, using all
  three local windows and the tier exchange. In `boundary`, fresh seeds 35201–35212
  gave no gains in any of five matched arms. This success was specific to the case.
* **Costly moves.** One `interfaces` example spent a point at 2,455 and recovered
  two across disjoint repairs at 2,458 and 2,447. Trying the same 21 starts on the
  untouched 62,036 input found nothing. On the 61,610 reference, `recent` tested
  eight new seeds with each of four variants. All ended unchanged. The full method
  paid back 2,798 of 3,653 tentative moves and made 8,749 further probes.
* **New transitions.** In `frequency`, seeds 36201–36208 tested eight six-step walks
  on 61,610. Rewarding new neighbors and shared reads accepted 1,428 rewrites and
  ran 6,926 strict probes. It tied the three matched controls on all eight seeds.
  Controls disabled the sharing bonus, the neighbor operator, or all structural
  sweeps while retaining tier exchanges. A separate check outside the frozen replay
  repeated these four variants on `4aa0ee28d4664372` using seeds 36301–36308.
  All 32 official scores stayed at 61,608 after 26,826 strict probes.

## Search controls

* Default `--arm donor` mines output-label sequences at least 96 products away.
  `--route cycle` tries direct, reversed and flexible contracted-index rankings.
  Compare `--arm self`, `fixed`, `random` and `free` on identical eligible windows.
  The beam tracks unpaid reads, aliases and live reduction tiers at each cut.
* `--twins --axis 1 --block --timing 3` relabels products between outputs sharing a
  column, in blocks of four. Axis 2 shares a row and 3 considers both directions.
  Addition slots may move after (bit 1) or before (bit 2) products.
  `--outputs 4` permutes one contracted index across four outputs. The two-output
  version also supports `--matching`, `--move-copy` and `--copy-tier`.
  Add `--rectangle` to cover two rows and two columns together. This chooses
  opposite corners for two outputs or all four corners for four outputs.
* `--contracts 575 --reroute 100 --arm free` admits changed raw aliases and sum
  tiers at the cuts. A residual two-tier network prices the exterior.
  `--contracts 4161536` explores moving additions across cuts. See `handoff.rs`
  and `handoff/retime.rs` for the individual alternatives.
* `--walk N --fragment` alternates neutral sweeps, tier exchanges and strict repairs.
  The Rust fragment solver comes from `../fragment`. `--funded M` accepts moves
  costing one only after a local repayment within M tries. `--vault --multi` can
  combine several disjoint repayments for one move. `--remix N` revisits compatible
  intervals from earlier states. `--graft HASH1,HASH2` uses explicit donor programs.
  `--fresh N` periodically scores new neighboring products by their frequency over
  the walk. `--affinity 8` also rewards adjacent uses of the same raw input.
* Supply `--seed` and `--parent` to fix the search. Use `--details PLAN.json --trace`
  for accepted rewrites, then `--scan PLAN.json --control notwins` to reuse repair
  starts while removing the paired step. Match the successful run's actual number
  of steps. A walk stops at its first strict improvement.
* `--check` requests fresh official verification. `--submit` records changed programs
  with their parents in lane `rust_templates`. Add `--strict` to submit only gains.
  Explicit `--single` and `--vault` wins submit their intermediate before the child.
  Multi-step walks submit the aggregate candidate. Internal probes stay local.
