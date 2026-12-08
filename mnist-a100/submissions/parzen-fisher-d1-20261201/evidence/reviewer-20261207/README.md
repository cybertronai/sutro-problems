# Independent reviewer evidence — December 7, 2026

PR #148, head `1b5889aecc0fba076cad8bfc21c28346450fbfb0`; source SHA-256 `cd9db78eeb580c8d83e9eb1831cc11fd5634cc99799f2cc4e38b3941d1d6a75f`.
The first fixed group qualified **3/3 complete score runs** under
the unchanged stock canonical sandboxed Modal A100-80GB runner. All 45 timed
calls are retained. Median ranked time: **0.603229425 ms**;
energy: **36.343086 mJ above idle**. Energy acceptance is separate from score qualification.
Pooled MNIST error **4.451515152%** is descriptive;
each complete run must independently qualify.

| Run | MNIST correct | Gate margin, labels | Ranked ms | Accepted mJ |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 105,066/110,000 | +1006 | 0.580884366 | 50.775621 |
| 2 | 105,084/110,000 | +1024 | 0.603229425 | 35.454818 |
| 3 | 105,160/110,000 | +1100 | 1.529214950 | 36.343086 |

`verification.json` is a derived copy of the parent's exact canonical
reconstruction with only `source_file` normalized to a repository-relative path.
`fresh-independent-audit.json` separately reconstructs the frozen results.
The original author records remain unchanged and separate; `author-audit.json`
describes their environment and scope. They are not pooled with reviewer runs.
Source and optional host audits retain their caveats, including any sparse-bucket
seed-index initialization limitation. Record status and leaderboard edits are
handled separately from this evidence package.

No failed run was replaced and no recipe was tuned. Source/harness hashes were
frozen before launch. The stock scorer generates fresh private random draws;
records do not contain replayable draw seeds or released arrays. The external
1,200-second group limit and owned-app cleanup did not alter scoring defaults.
The retained log contains 4 CUDA startup banners for three logical
requests/returned results; their cause or any extra scoring outcome is not
inferred. Owned-app stopped-zero proof is retained.

Energy excludes compilation and host/system energy. Host type, scorer-clock
floors and draw variation limit comparisons with the separately measured
accepted baseline. `accepted-baseline-pin.json` contains only its public path,
SHA-256 and medians, without a private inventory.

From this evidence directory, replay saved records without importing the learner:

```bash
python -B verify_records.py . ../../submission.py --difficulty 1 --function parzen_d1 --output /tmp/pr148-verification.json
```

The sibling `canonical/` files and `verify_records.py` are frozen trusted code.
`audit-implementation/` preserves byte-exact original audit implementations and
static evidence; those scripts reference their original private directory
layout and are **not standalone packaged replay commands**. Use the command
above for portable saved-record replay. `evidence-sha256.json` inventories every
file in this evidence directory except itself.
