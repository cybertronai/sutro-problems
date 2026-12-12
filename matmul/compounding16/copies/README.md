# Copy trees for 16×16 Sutro matrix multiplication

The [Rust driver and measured replays](rust/README.md) cover the ten-sweep result, folded captures, product exchanges and window repairs. Use that driver for new experiments. The Python commands below preserve the original controls and the LP experiments.

The 512 scalar inputs each feed 16 products, often in clusters thousands of instructions apart. A copy can reduce subsequent read fees by moving an input into a cheaper address tier. A live copy also occupies a slot that another input or partial sum could use. These experiments vary the timing and parent of each copy, which alias supplies each multiply, and the order of the products themselves. Lower scores are better.

## A reproducible 25-point improvement

Start with `646e27ac62532157` at 61,817. Ten sweeps of the input trees reached `eab38b2740e2631a` at 61,792. The sequence of multiplication and addition instructions, their mathematical operands and the outputs are identical after erasing copies. Twenty-five left inputs cost one point less each. All other inputs have the same total read cost.

| Input tree strategy | Copies | Copy reads | Multiply reads | Add reads | Outputs | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 2,568 | 20,254 | 18,209 | 19,185 | 4,169 | 61,817 |
| Ten sweeps | 2,526 | 20,180 | 18,258 | 19,185 | 4,169 | 61,792 |
| One folded sweep | 2,526 | 20,147 | 18,292 | 19,185 | 4,169 | 61,793 |

The ten scores were 61,817 → 61,811 → 61,797 → 61,797 → 61,796 → 61,794 → 61,794 → 61,793 → 61,793 → 61,792. Accepting a tie at the first sweep let the algorithm reuse newly positioned copies in later passes.

The `b` operation reconnects reads across a long idle gap to an earlier alias. For example, a short-lived tier-one copy serving the first column panel can also stage an input for the second panel. A later tier-one stage may then be redundant. The `h` operation combines that reconnection with bypassing the original source. It reached 61,793 in one pass on this parent, recorded as `af743f0317c009be`.

All controls started from the same 61,817 program and used seed 2201 plus 119 per sweep. Each pass randomly orders the inputs. Ties use the preference below and then random choice. This comparison studies one selected input program and one seed sequence.

| Modes | Tie preference | Sweeps | Final | SHA-256 prefix |
| --- | --- | ---: | ---: | --- |
| `rts` | Random | 10 | 61,817 | `f47e61a151cc8a9f` |
| `rtsg` | Random | 10 | 61,817 | `c7da140d7f103639` |
| `rtsb` | Random | 10 | 61,799 | `510fa8b35d25411d` |
| `rtsbg` | Random | 10 | 61,793 | `a29f47bb2af3ddab` |
| `rtsbg` | More copies | 10 | 61,793 | `98e4ca2e66bc0454` |
| `rtsbg` | Fewer copies | 10 | 61,792 | `1a87e0541bb7925c` |
| `rtsbg` | Cycle more, random, fewer | 10 | 61,792 | `eab38b2740e2631a` |
| `h` | Random | 1 | 61,793 | `af743f0317c009be` |

From the repository root, the first command verifies the three main programs in the frozen archive and checks each control's recorded parent chain and score. Regeneration checks the SHA-256 and both interpreters on every step. These commands do not update the live archive.

```sh
python3 -BSm matmul.compounding16.copies.replay
# Use a Python environment with numpy, highspy and ortools below.
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -Bm matmul.compounding16.copies.replay --regenerate
python -Bm matmul.compounding16.copies.replay --controls
python -Bm unittest matmul.compounding16.copies.test_copies -v
```

## Reproduce the original LP and tree experiments

All search commands below use the active archive and one worker. Initialize a fresh archive with `python3 -Bm matmul.compounding16.archive init`. A parent may be a SHA prefix or local copy of an already registered IR file. Omit it to use the current leader. Use a new run name for each command. Results and settings go under `matmul/compounding16/work/copies/`.

```sh
# Start from an arbitrary archived parent, chain sweeps and restart from the
# latest leader every ten passes. Omit --parent on a seed-only archive.
python -Bm matmul.compounding16.copies.direct refresh --parent 646e27ac62532157 \
    --seed 2201 --chain --restart 10 --count 30 --seconds 150

# Refit storage and copy trees globally, alternating different changes.
python -Bm matmul.compounding16.copies.rounds fit --follow leader \
    --modes ma,fm,r,h --limit 8 --width 6 --slack 1 --certs \
    --penalty .00005 --count 4 --budget 240 --seconds 60
```

A direct sweep releases one input's entire tree, then checks candidate lifetimes against the remaining capacity of each address tier. It bounds each node independently, branches over feasible tiers of overlapping nodes, and books the chosen tree before moving to the next input. Intervals are half open. Inserted copies use ordered subevents inside original gaps, conservatively rounding outward for the capacity check. The emitted program uses the precise subevent order and is recolored. All claimed savings are checked against the actual read fees.

The edit alphabet includes `r` for redirecting some or all readers, `m` for merges only, `t` for retiming, `s` for splitting, `g` for transferring trees by read rank within one matrix, `b` for long-gap connections and `h` for folded moves. Direct mode `z` allows changing only tiers as an additional candidate. Set `--preference 1` for fewer copies or `--preference -1` for more. Set `--refit` to try an extra address allocation pass after each sweep. The seconds and budget settings are checked between passes.

The global LP uses one choice per input and shares identical segments between its alternative trees. It assigns tiers to input and arithmetic lifetimes jointly, separating capacity violations after each solve. A `.rents` file provides nonnegative capacity prices. We charge a segment's weighted reads plus prices across its lifetime and keep a screened set of choices. Prices from a different trace are projected by arithmetic instruction rank. Both projection and rounding the resulting LP are heuristics. The restricted LP objective and its saved prices cannot certify unrestricted or global optimality.

For LP experiments, use `z` alone as a storage control. Add `a` to reassign partial-sum consumers, `d` or `u` to price contiguous demand trees, or `o` for integer routing on selected inputs. Alternative formulations include recombining tree segments with `f`, pricing whole trees with `c`, pricing omitted tiers with `p` and assigning reads to activated lifetimes with `v`. The latter formulations broadened the search but did not consistently outperform the simpler sweeps. Several apparent gains from exchanging products were also obtained by storage-only refits on the same initial programs.

## Reproduce the original product-order controls

Build the two native solvers once in a new checkout. Run this outside active searches so no loaded library is overwritten.

```sh
d=matmul/compounding16
mkdir -p "$d/work/windows"
g++ -std=c++20 -O3 -march=native -fPIC -shared "$d/relay.cpp" -o "$d/work/relay.so"
g++ -std=c++20 -O3 -march=native -DSUTRO_WIDE "$d/windows/search.cpp" -o "$d/work/windows/search"

python -Bm matmul.compounding16.copies.relay_pairs moves --seed 2702 \
    --neutral 0 --limit 24 --trials 6 --mode 2 --pref 0

python -Bm matmul.compounding16.copies.compound branch --seed 2502 \
    --kinds shared,swap,ring,relay --count 10 --restart 3 --sweeps 2 \
    --seconds 240 --focus --strict --widths 41 --budget 174000 --windows 128 \
    --policy 0,1,55,1,22,0,0,0,0,0,0,0,0,7,14
```

The pair search exchanges products while preserving each output's arithmetic terms. When the two products share an operand, only two input schedules change. For each of several possible placements of the shifted products, we replan both affected inputs using the time-expanded search in `relay`. The `team` solver splits contested slots between these inputs. At `--depth 2` the search can also rotate up to two partial sums of the same output to make room for a later product. The search caps and discrete choices limit coverage.

On `75313519557cb6db` the settings of the first command accepted one of 970 tested pairs. Swapping products at instructions 6,704 and 6,705, then replanning inputs 213 and 181, reached `15fe5ac82195471b` at 61,749. Rebuilding the free-slot index for each product placement cut this run from 16.26 to 10.28 seconds on a shared machine and reproduced the same SHA-256. These timings describe one workload.

The compound driver mixes LP-guided product swaps or rotations with direct copy-tree sweeps and bounded window searches around changed arithmetic. The window solver checks whether independently found changes can share terminal tiers. A more expensive intermediate can also be retained with `--extra 1`. One branch went from 61,773 to 61,774 via `b282f6781272`, crossed several neutral sweeps, and ultimately reached 61,770 at `c35b414e58598421`. This illustrates one successful lineage. It does not isolate a causal effect of the costly step.
