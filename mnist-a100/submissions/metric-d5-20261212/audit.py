"""Audit saved measurements against the checked-in scorer. Does not run the learner."""

import hashlib
import json
import statistics
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
import mnist


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(source, path, scorer_records, *, replay=False):
    original = ROOT / "submissions/wd-ladder-w480-s240-d5-20261025/submission.py"
    freeze, seeds, result = [
        json.loads((path / f"{k}.json").read_text()) for k in ("freeze", "seeds", "result")
    ]
    assert freeze["scorer"] == digest(ROOT / "mnist.py")
    assert freeze["sources"] == result["entrants"]
    assert freeze["script"] == digest(HERE / "compare.py")
    assert seeds["replay"] == replay and freeze["repeats"] == 5
    assert freeze["sources"]["proposed"]["function"] == "metric_d5"
    assert freeze["sources"]["record"]["function"] == "ladder_kernel"
    for name, file in [("proposed", source), ("record", original)]:
        desc = freeze["sources"][name]
        mnist.check_source(file.read_bytes(), desc["function"])
        assert mnist.review_flags(file.read_bytes()) == desc["review_flags"]
        assert file.stat().st_size == desc["bytes"]
        assert digest(file) == desc["sha256"]
    assert freeze["frozen_at"] < seeds["created_at"] < result["ended_at"]
    assert seeds["seeds"] == [d["seed"] for d in result["draws"]]
    assert len(result["draws"]) == len(set(seeds["seeds"])) == 5
    assert len({d["input_sha256"] for d in result["draws"]}) == 5
    for name in ("proposed", "record"):
        group = [d[name] for d in result["draws"]]
        for row in group:
            assert len(row["errors"]) == len(row["ms"]) == len(row["hashes"]) == freeze["repeats"]
            assert all(0 <= e <= 10000 for e in row["errors"])
            assert all(0 < v < 60000 for v in row["ms"])
            assert len(set(row["hashes"])) == len(set(row["errors"])) == 1
        times = [v for d in group for v in d["ms"]]
        errors = [d["errors"][0] / 100 for d in group]
        assert errors == result[name]["errors_pct"]
        assert statistics.median(times) == result[name]["median_ms"]
        assert statistics.mean(times) == result[name]["mean_ms"]
        assert sum(e <= 1.90 for e in errors) == result[name]["passed"]
        assert statistics.median(errors) == result[name]["median_error_pct"]
        assert max(errors) == result[name]["worst_error_pct"]
        print(name, "errors (%)", errors, "median (ms)", statistics.median(times))
    assert result["proposed"]["passed"] == 5
    speedup = result["record"]["median_ms"] / result["proposed"]["median_ms"]
    assert speedup == result["speedup"]
    print("median timing ratio", speedup)
    passed = 0
    for rec in scorer_records:
        data = json.loads(rec.read_text())
        assert data["source_sha256"] == digest(source)
        assert data["function"] == "metric_d5" and data["version"] == mnist.VERSION
        assert data["device"] == result["gpu"] and data["torch"] == result["torch"]
        assert data["band_bp"] == mnist.band_bp(5)
        calls = [mnist.Call(**c) for c in data["calls"]]
        assert len(calls) == 15 and sum(c.dataset == "mnist" for c in calls) == 11
        assert sum(c.dataset == data["holdout"] for c in calls) == 4
        assert all(c.total == 10000 and 0 <= c.correct <= c.total for c in calls)
        problems, ms, summary = mnist.judge(calls, 190)
        assert problems == data["problems"] and summary == data["summary"]
        assert data["ranked_ms"] == (None if problems else ms)
        print(rec.name, summary, problems, "sandboxed", data["sandboxed"])
        passed += not problems
        if problems:
            for i, c in enumerate(calls, 1):
                if c.ms > c.parent_ms + 1.0:
                    print(
                        f"call {i} ({c.dataset}) event {c.ms:.6f} ms, parent {c.parent_ms:.6f} ms"
                    )
    if scorer_records:
        print(f"Unmodified local D5 scorer: {passed}/{len(scorer_records)} passed")
    return passed, result


def cross_checks():
    # Separate from the three fixed CLI runs. Keep timing failures in the record.
    old = json.loads((HERE / "evidence/incumbent-local.json").read_text())
    assert old["source_sha256"] == digest(
        ROOT / "submissions/wd-ladder-w480-s240-d5-20261025/submission.py"
    )
    assert old["function"] == "ladder_kernel" and old["band_bp"] == mnist.band_bp(5)
    calls = [mnist.Call(**row) for row in old["calls"]]
    assert len(calls) == 15 and sum(c.dataset == "mnist" for c in calls) == 11
    problems, ms, summary = mnist.judge(calls, old["band_bp"])
    assert problems == old["problems"] and summary == old["summary"]
    assert old["ranked_ms"] == (None if problems else ms)
    print("Reference CLI", summary, problems)
    # The Python API returns the scalar and logs a summary, without per-call labels.
    api = json.loads((HERE / "evidence/api-once.json").read_text())
    assert api["sha256"] == digest(HERE / "submission.py")
    assert api["scorer"] == digest(ROOT / "mnist.py")
    assert api["function"] == "metric_d5" and api["difficulty"] == 5
    assert api["energy"] is False
    assert sum(line.strip().startswith("call ") for line in api["stdout"].splitlines()) == 15
    if api["ranked_ms"] is not None:
        assert f"score {api['ranked_ms']:.3f} ms" in api["stdout"]
    else:
        assert api["exception"] == "Disqualified"
    print("Separate API check (ms)", api["ranked_ms"])


if __name__ == "__main__":
    passed, first = check(
        HERE / "submission.py",
        HERE / "evidence/paired",
        [HERE / f"evidence/local-{i}.json" for i in range(1, 4)],
    )
    assert passed == 2
    cross_checks()
    _, replay = check(HERE / "submission.py", HERE / "evidence/paired-replay", [], replay=True)
    assert first["ended_at"] < replay["started_at"]
    assert first["gpu"] == replay["gpu"] and first["torch"] == replay["torch"]
    changed = 0
    for a, b in zip(first["draws"], replay["draws"]):
        assert a["seed"] == b["seed"] and a["input_sha256"] == b["input_sha256"]
        assert a["proposed"]["hashes"] == b["proposed"]["hashes"]
        assert a["proposed"]["errors"] == b["proposed"]["errors"]
        changed += a["record"]["hashes"] != b["record"]["hashes"]
    print(
        f"Replay: candidate predictions matched on 5/5 inputs, reference changed on {changed}/5"
    )
