# 4×4 matrix multiplication in 661 weighted reads

The program computes all 16 entries of `A @ B` with 64 multiplications, 48 additions and 25 copies. It saves six weighted reads over the 667 entry on `main` and three over the 664 submission in [PR #146](https://github.com/cybertronai/sutro-problems/pull/146).

The search started from a 664-cost program in the earlier search archive. It reached 662 through changes to the arithmetic schedule and explored two-output reconstructions and alternative placements. A compound schedule move produced the 661 program. [Archived starting program](https://github.com/jurajselep/sutro-problems/blob/ff4858a2c1d39c7e16ab712a25f18c5bffa8029e/swarm_4x4/attempts/attempt_0661_ub_outer_schedule_joint_panel_order/candidate/best_4x4.ir)

| Read source | Archived starting program | This submission |
| --- | ---: | ---: |
| Multiplication operands | 218 | 224 |
| Addition operands | 266 | 261 |
| Copy sources | 129 | 125 |
| Final outputs | 51 | 51 |
| **Total** | **664** | **661** |

## Verification

Run the verifier from the repository root. It checks the submitted file's SHA-256, verifies the 16 output polynomials with the official scorer and prints the weighted reads by source.

```sh
python3 -S matmul/submissions/best_661.py
```

The SHA-256 of [the submitted IR](best_661.ir) is `20428f17943d31f94bf62b05b6ade69282cd1f107fb89fb9761323d103575f19`.
