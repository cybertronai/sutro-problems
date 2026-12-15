[View this project on GitHub ↗](https://github.com/cybertronai/sutro-problems/tree/main/matmul)

# Matmul

<img width="780" height="430" alt="naive_4x4_matmul" src="https://github.com/user-attachments/assets/dfab8831-876a-4cdd-bda4-79a7ef869152" />


- DeepMind's [AlphaTensor](https://github.com/google-deepmind/alphatensor) discover a better 4x4 matrix multiplication algorithm in terms of FLOPs. 
- What is the best algorithm when we care about *energy* instead?
- To measure energy, use simplified version of Bill Dally's [model](https://github.com/cybertronai/simplified-dally-model), v0 [instruction set](https://github.com/cybertronai/simplified-dally-model/tree/main/instruction-sets)

## API

```python
import matmul

# Verify your IR computes A @ B correctly and return its read-cost.
cost = matmul.score_1x1("1,2;mul 3,1,2;3")    # 5

ir = matmul.generate_baseline_4x4()      # naive triple loop, 4×4
cost = matmul.score_4x4(ir)

ir = matmul.generate_baseline_16x16()    # naive triple loop, 16×16
cost = matmul.score_16x16(ir)

ir = matmul.generate_tiled_16x16()       # 4×4 scratchpad-cached tiles
cost = matmul.score_16x16(ir)
```

Correctness is checked symbolically, so an IR must compute `A @ B` for
arbitrary inputs, not just one sample pair. Intermediates above degree two are
rejected, which admits the usual bilinear matmul algorithms.

## 4×4 Record History

| Date       | Cost  | Submission                                          | Contributors                                 | Description                              |
| -          | -:    | -                                                   | -                                            | -                                        |
| 2026-04-29 | 1,316 | [ir](submissions/baseline_4x4.ir), [report](submissions/baseline_4x4.md)       | [@yaroslavvb](https://github.com/yaroslavvb) | `generate_baseline_4x4` (naive)          |
| 2026-04-30 |   800 | [ir](submissions/outer_product_4x4.ir), [report](submissions/outer_product_4x4.md)  | [@sjbaebae](https://github.com/sjbaebae)     | `generate_outer_product_4x4` (size-1 sA) |
| 2026-09-01 |   689 | [ir](submissions/best_689.ir), [report](submissions/best_689.md), [py](submissions/best_689.py) | [@jurajselep](https://github.com/jurajselep) | row-wise lifetime fusion + dead-A output reuse + exact tier allocation |
| 2026-09-01 |   683 | [ir](submissions/hkkk_ilp_4x4.ir), [report](submissions/hkkk_ilp_4x4.md), [py](submissions/hkkk_ilp_4x4.py) | [@npow](https://github.com/npow) | HKKK + one deferred output add + exact fixed-schedule allocation |
| 2026-09-01 |   681 | [ir](submissions/best_681.ir), [report](submissions/best_681.md), [py](submissions/best_681.py) | [@jurajselep](https://github.com/jurajselep) | hybrid row-0 schedule + JIT A staging + interleaved final adds |
| 2026-09-04 |   675 | [ir](submissions/best_675.ir), [report](submissions/best_675.md), [py](submissions/best_675.py) | [@jurajselep](https://github.com/jurajselep) | selective A/B lifetime splits + dependency-safe scheduling + exact lifetime coloring |
| 2026-09-20 |   667 | [ir](submissions/best_667.ir), [report](submissions/best_667.md), [py](submissions/best_667.py) | [@jurajselep](https://github.com/jurajselep) | contraction-order search + input captures + storage allocation |
| 2026-12-02 |   659 | [ir](submissions/best_659.ir), [report](submissions/best_659.md), [py](submissions/best_659.py) | [@jurajselep](https://github.com/jurajselep) | interleaved contraction indices and input reuse |
| 2026-12-15 |   658 | [ir](submissions/best_658.ir), [report](submissions/best_658.md), [py](submissions/best_658.py) | [@jurajselep](https://github.com/jurajselep) | matching live values across schedules ★ best |

## 16×16 Record History

| Date       | Cost    | Submission                                          | Contributors                                 | Description                                   |
| -          | -:      | -                                                   | -                                            | -                                             |
| 2026-04-29 | 340,704 | [ir](submissions/baseline_16x16.ir), [report](submissions/baseline_16x16.md)     | [@yaroslavvb](https://github.com/yaroslavvb) | `generate_baseline_16x16` (naive)             |
| 2026-05-08 | 237,456 | [ir](submissions/recursive_16x16.ir), report   | [@yaroslavvb](https://github.com/yaroslavvb) | `generate_recursive_16x16` (1×1-leaf D&C, Z-order) |
| 2026-04-29 | 133,783 | [ir](submissions/tiled_16x16.ir), [report](submissions/tiled_16x16.md)        | [@yaroslavvb](https://github.com/yaroslavvb) | `generate_tiled_16x16` (4×4 tiles)            |
| 2026-04-30 | 110,743 | [ir](submissions/tiled_16x16_opt1.ir), report   | [@SethTS](https://github.com/SethTS)         | `generate_tiled_16x16_opt1` (tmp@1)           |
| 2026-04-30 |  80,217 | [ir](submissions/hierarchical_16x16.ir), [report](submissions/hierarchical_16x16.md) | [@sjbaebae](https://github.com/sjbaebae)     | `generate_hierarchical_16x16` (asym. reload)  |
| 2026-04-30 |  73,602 | [ir](submissions/sa_cache_16x16.ir), report     | [@adotzh](https://github.com/adotzh)         | sA-cache + sB scratchpad (rank2)              |
| 2026-05-01 |  72,642 | [ir](submissions/redirect_16x16.ir), report     | [@sjbaebae](https://github.com/sjbaebae)     | + redirect last-mul to addr 1                 |
| 2026-05-01 |  71,724 | [ir](submissions/sc_outputs_16x16.ir), report   | [@sjbaebae](https://github.com/sjbaebae)     | + last-super-block outputs in sC              |
| 2026-05-01 |  70,053 | [ir](submissions/dead_input_outputs_packed_16x16.ir), [report](submissions/dead_input_outputs_packed_16x16.md) | [@sjbaebae](https://github.com/sjbaebae)     | + dead-input output reuse + B packing |
| 2026-05-06 |  69,697 | [ir](submissions/aliased_16x16.ir), [report](submissions/aliased_16x16.md)     | [@yaroslavvb](https://github.com/yaroslavvb) | C↔A address aliasing + final-add fusion       |
| 2026-05-05 |  68,452 | [ir](submissions/colmajor_fused_16x16.ir), [report](submissions/colmajor_fused_16x16.md) | [@zh4ngx](https://github.com/zh4ngx)         | + column-major order + fused final copy-out |
| 2026-05-13 |  68,390 | [ir](submissions/output_repacked_tail_16x16.ir), [report](submissions/output_repacked_tail_16x16.md) | [@cosminscn](https://github.com/cosminscn) | + liveness order + output-read-aware packing + five-output scratch tail |
| 2026-05-13 |  67,834 | [ir](submissions/output_repacked_tail_deferred_value_colored_live_b_16x16.ir), [report](submissions/output_repacked_tail_deferred_value_colored_live_b_16x16.md) | [@cosminscn](https://github.com/cosminscn) | + live-B evacuation + output deferral + A staging + value-lifetime coloring |
| 2026-05-14 |  67,821 | [ir](submissions/output_repacked_tail_deferred_value_colored_live_b_tiny_a_endpoint_16x16.ir), [report](submissions/output_repacked_tail_deferred_value_colored_live_b_tiny_a_endpoint_16x16.md) | [@cosminscn](https://github.com/cosminscn) | + live-B evacuation + output deferral + tiny A-staging mask + staged-reload endpoint lift + value-lifetime coloring |
| 2026-05-08 |  66,707 | [ir](submissions/weighted_lifetime_copyelim_66707.ir), [report](doc/metaskills/weighted_lifetime_hillclimb_writeup.md), [py](submissions/weighted_lifetime_copyelim_66707.py) | [@sjbaebae](https://github.com/sjbaebae)     | weighted-lifetime pressure search + copy elimination |
| 2026-05-25 |  66,633 | [ir](submissions/macro_b_staging_66633.ir), [report](submissions/macro_b_staging_66633.md), [py](submissions/macro_b_staging_66633.py) | [@cosminscn](https://github.com/cosminscn) | macro B-staging + row-7 later-panel prestaging from addr 1 |
| 2026-05-25 |  66,524 | [ir](submissions/cheap_capture_66524.ir), [report](submissions/cheap_capture_66524.md), [py](submissions/cheap_capture_66524.py) | [@cosminscn](https://github.com/cosminscn) | late B-block cheap capture from addr 1 + value-lifetime coloring |
| 2026-05-26 |  66,400 | [ir](submissions/motif_bundle_66400.ir), [report](submissions/motif_bundle_66400.md), [py](submissions/motif_bundle_66400.py) | [@cosminscn](https://github.com/cosminscn) | late copy-schedule motif bundle + value-lifetime coloring |
| 2026-05-28 |  66,300 | [ir](submissions/best_66300.ir), [report](submissions/best_66300.md), [py](submissions/best_66300.py) | [@cosminscn](https://github.com/cosminscn) | Claude-assisted simulated annealing over a leaderboard physical-address IR |
| 2026-08-29 |  66,199 | [ir](submissions/best_66199.ir), [report](submissions/best_66199.md), [py](submissions/best_66199.py) | [@sigkillme0](https://github.com/sigkillme0) | dependency-safe rescheduling + exact tier allocation |
| 2026-08-30 |  66,178 | [ir](submissions/best_66178.ir), [report](submissions/best_66178.md), [py](submissions/best_66178.py) | [@sigkillme0](https://github.com/sigkillme0) | exact LP-optimal address assignment (provably optimal for this operation order) |
| 2026-09-04 |  65,084 | [ir](submissions/best_65084.ir), [report](submissions/best_65084.md), [py](submissions/best_65084.py) | [@jurajselep](https://github.com/jurajselep) | newest-first snake passes + JIT A staging + local exact tier allocation |
| 2026-09-04 |  64,431 | [ir](submissions/best_64431.ir), [report](submissions/best_64431.md), [py](submissions/best_64431.py) | [@cosminscn](https://github.com/cosminscn) | asymmetric panel schedule + persistent B captures + dependency-safe order search |
| 2026-09-07 |  64,074 | [ir](submissions/best_64074.ir), [report](submissions/best_64074.md), [py](submissions/best_64074.py) | [@SecurityQQ](https://github.com/SecurityQQ) | temporary input captures + cheapest surviving replica reads + redundant-copy deletion |
| 2026-09-07 |  63,819 | [ir](submissions/best_63819.ir), [report](submissions/best_63819.md), [py](submissions/best_63819.py) | [@SecurityQQ](https://github.com/SecurityQQ) | 6+10 asymmetric panels + dependency-safe scheduling + input captures and address allocation (frozen-artifact verifier) |
| 2026-09-15 |  63,639 | [ir](submissions/best_63639.ir), [report](submissions/best_63639.md), [py](submissions/best_63639.py) | [@jurajselep](https://github.com/jurajselep) | input copy-chain and neutral-plan optimization + whole-program allocation with an exact rational certificate |
| 2026-09-15 |  63,354 | [ir](submissions/best_63354.ir), [py](submissions/best_63354.py) | [@jurajselep](https://github.com/jurajselep) | exact block reordering + joint reduction-tree and storage allocation |
| 2026-09-18 |  63,350 | [ir](submissions/best_63350.ir), [report](submissions/best_63350.md), [py](submissions/best_63350.py) | [@jurajselep](https://github.com/jurajselep) | joint reduction-tree/storage repair + redundant-copy elimination |
| 2026-09-18 |  63,290 | [ir](submissions/best_63290.ir), [report](submissions/best_63290.md), [py](submissions/best_63290.py) | [@jurajselep](https://github.com/jurajselep) | structural schedule search + six local sum reassociations (frozen-artifact verifier) |
| 2026-10-18 | 63,026 | [ir](submissions/best_63026.ir), [report](submissions/best_63026.md), [py](submissions/best_63026.py) | [@sigkillme0](https://github.com/sigkillme0) | reduced weighted read cost |
| 2026-12-12 | 61,565 | [ir](submissions/best_61565.ir), [report](submissions/best_61565.md), [py](submissions/best_61565.py) | [@jurajselep](https://github.com/jurajselep) | product reordering and storage reuse for copies and partial sums ★ best |

[access_distance](doc/access_distance/) — read-distance histograms for the plotted submission set.
