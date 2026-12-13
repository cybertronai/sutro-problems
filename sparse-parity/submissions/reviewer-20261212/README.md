# MASK32 independent verification, December 12

All five programs reproduced their static costs and qualified on the 1,024 development
cases. Each of the last three columns counts exact matches out of 2,048 cases
on a new fixed key for that PR. Keys and digests are in the linked results. Each
secret has eight trials. These counts describe the sampled cases.

| Target | Results | Weighted reads | Development | Suite 1 | Suite 2 | Suite 3 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 20% | [#155](pr155/verification.json) | 41,493 | 273 | 668 | 600 | 532 |
| 40% | [#156](pr156/verification.json) | 45,147 | 492 | 1,073 | 1,028 | 1,122 |
| 60% | [#155](pr155/verification.json) | 79,849 | 746 | 1,570 | 1,504 | 1,566 |
| 80% | [#155](pr155/verification.json) | 105,209 | 910 | 1,879 | 1,829 | 1,859 |
| 100% | [#161](pr161/verification.json) | 187,004 | 1,024 | 2,048 | 2,048 | 2,048 |

The scalar and vector evaluators and a separate read count agreed, including
the 32 exit reads. Each generator reproduced its submitted IR twice. The three
keyed suites from each submission reproduced exactly. A separate elimination
check also matched each output on the four partial searches. The 100% target
applies to the development suite. We reproduced #161's counterexample where
the projected rank drops to 17 and the program returns zero for a unique mask.
Its author's unkeyed random draw could not be replayed.

To repeat the checks from `sparse-parity/` with Python and NumPy, run

```sh
review=submissions/reviewer-20261212
python3 -B "$review/verify.py" 155 .
python3 -B "$review/verify.py" 156 .
python3 -B "$review/pr161/verify_program.py" /tmp/pr161-program.json
python3 -B "$review/pr161/run_suites.py" /tmp/pr161-suites.json
```
