# 4×4 matrix multiplication in 664 weighted reads

A search over classical 4×4 multiplication schedules lowered the weighted read
cost from 667 to **664**. The program computes the same 64 scalar products and
48 sums as the previous record. It uses 25 copies to place values in cheap
cells before reuse. For example, it copies the input at address 5 to address 1
and uses that copy in four successive multiplications.

| Read source | Previous record | This submission |
| --- | ---: | ---: |
| Multiplication operands | 319 | 222 |
| Addition operands | 178 | 264 |
| Copy sources | 102 | 127 |
| Final outputs | 68 | 51 |
| **Total** | **667** | **664** |

The final search started from a 665-cost schedule. Attempt 607 evaluated
56,656,143 candidate schedules on one CPU core and produced the submitted IR.

## Verification

Run the verifier from the repository root. It checks the file's SHA-256 digest
and calls `matmul.score_4x4`, which verifies all 16 outputs symbolically and
returns the weighted read cost.

```sh
python3 -S matmul/submissions/best_664.py
```

Expected output is `best_664.ir: score=664`.
