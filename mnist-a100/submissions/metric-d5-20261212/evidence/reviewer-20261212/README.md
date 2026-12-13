# Independent D5 results

The [canonical results](verification.json) use all three original runs.
[Independent arithmetic](fresh-audit.json) verifies the timing and energy
calculations. The [source review](source-review.json) and
[author evidence audit](author-audit.json) explain what was checked before
leaderboard placement. The [run details](provenance.json) identify the
source, scorer, runner and earlier baseline.

Replay the saved results from this directory using the existing
[verifier](../../../parzen-fisher-d1-20261201/evidence/reviewer-20261207/verify_records.py)
and its matching frozen scorer. This uses only Python and does not train
the learner. The source path in the saved report is repository-relative.

```sh
python3 -B ../../../parzen-fisher-d1-20261201/evidence/reviewer-20261207/verify_records.py . ../../submission.py --difficulty 5 --function metric_d5 --output /tmp/pr158-verification.json
```
