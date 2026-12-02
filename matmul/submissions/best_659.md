# 4×4 matrix multiplication in 659 weighted reads

The program computes all 16 entries of `A @ B` with 64 multiplications, 48 additions and 25 copies. It saves eight weighted reads over the 667 record and two over the 661 program in [PR #147](https://github.com/cybertronai/sutro-problems/pull/147).

For products of the form `A[i,k] * B[k,j]`, the first 16 multiplications use `k = 3`. Each group of four reads the same `B[3,j]` from address 1 and uses it across all four rows. The middle of the schedule interleaves `k = 0` and `k = 1`, including a single `k = 0` product between two groups of eight `k = 1` products. The final 16 multiplications use `k = 2`.

| Read source | 667 record | 661 in PR #147 | This program |
| --- | ---: | ---: | ---: |
| Multiplication operands | 319 | 224 | 227 |
| Addition operands | 178 | 261 | 260 |
| Copy sources | 102 | 125 | 121 |
| Final outputs | 68 | 51 | 51 |
| **Total** | **667** | **661** | **659** |

## Verification

From the repository root, run the verifier to check the file digest, all 16 output polynomials and the read-cost breakdown.

```sh
python3 -S matmul/submissions/best_659.py
```

The SHA-256 of [the submitted IR](best_659.ir) is `df56133a2fd8a2a9fdbf4ddafb28b67ab4f4108824b6bb14169d53c21b387658`.
