# Independent reviewer evidence — December 7, 2026

PR #152, head `6a9ae7543f531525fe0cb680c0b9510ae15d4f73`; source SHA-256 `610c7f11ded401052c7095746979a55b40ac37127a5fa9704e762c61e094a6e1`.
The first fixed group qualified **3/3 complete score runs** under
the unchanged stock canonical sandboxed Modal A100-80GB runner. All 45 timed
calls are retained. Median ranked time: **2.296310730 ms**;
energy: **86.345334 mJ above idle**. Energy acceptance is separate from score qualification.
Pooled MNIST error **3.160909091%** is descriptive;
each complete run must independently qualify.

| Run | MNIST correct | Gate margin, labels | Ranked ms | Accepted mJ |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 106,446/110,000 | +186 | 2.496963025 | 86.345334 |
| 2 | 106,559/110,000 | +299 | 2.296310730 | 88.992415 |
| 3 | 106,564/110,000 | +304 | 1.511905441 | 85.355341 |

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
The retained log contains 3 CUDA startup banners for three logical
requests/returned results; their cause or any extra scoring outcome is not
inferred. Owned-app stopped-zero proof is retained.

Energy excludes compilation and host/system energy. Host type, scorer-clock
floors and draw variation limit comparisons with the separately measured
accepted baseline. `accepted-baseline-pin.json` contains only its public path,
SHA-256 and medians, without a private inventory.

From this evidence directory, replay saved records without importing the learner:

```bash
python -B verify_records.py . ../../submission.py --difficulty 2 --function flash_pcg_d2 --output /tmp/pr152-verification.json
```

The sibling `canonical/` files and `verify_records.py` are frozen trusted code.
`audit-implementation/` preserves byte-exact original audit implementations and
static evidence; those scripts reference their original private directory
layout and are **not standalone packaged replay commands**. Use the command
above for portable saved-record replay. `evidence-sha256.json` inventories every
file in this evidence directory except itself.
