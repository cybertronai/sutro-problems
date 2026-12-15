# 4×4 matrix multiplication in 658 weighted reads

The program computes all 16 entries of `A @ B` with 64 multiplications, 48 additions and 26 copies. It saves one weighted read over the [659 program](best_659.md) from [PR #149](https://github.com/cybertronai/sutro-problems/pull/149).

The search joined the beginning of one schedule to the end of another by matching the values still needed at the join. The resulting program splits the four uses of `B[2,3]` (zero-based). Its first use is multiplication 21, and its remaining uses are the last three multiplications. In the 659 program, all four uses came at the end.

Multiplication and addition operands save five weighted reads. The extra copy and changed addresses bring the cost of copies and final outputs up by four.

| Read source | 659 record | This program |
| --- | ---: | ---: |
| Multiplication operands | 227 | 225 |
| Addition operands | 260 | 257 |
| Copy sources | 121 | 124 |
| Final outputs | 51 | 52 |
| **Total** | **659** | **658** |

## Verification

From the repository root, run the verifier to check the file digest, all 16 output polynomials and the read-cost breakdown.

```sh
python3 -S matmul/submissions/best_658.py
```

The SHA-256 of [the submitted IR](best_658.ir) is `ac3cdf1b6234467a2a2547442eafbbab6a6f1a3001889662b4c21b5dab851449`.
