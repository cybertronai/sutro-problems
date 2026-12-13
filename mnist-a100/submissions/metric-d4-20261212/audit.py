"""Verify the saved paired timing records; reproduce a scorer verdict if supplied."""

import argparse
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


def check(source, path, scorer_records):
    original = ROOT / "submissions/hybrid-walk-220-d4-20261101/submission.py"
    freeze, seeds, result = [
        json.loads((path / f"{k}.json").read_text()) for k in ("freeze", "seeds", "result")
    ]
    if (path / "initial-freeze.json").exists():
        first = json.loads((path / "initial-freeze.json").read_text())
        initial = json.loads((path / "initial-seeds.json").read_text())
        # The first harness missed this import when hashing predictions.
        old = (HERE / "compare.py").read_bytes().replace(b"import numpy as np\n", b"", 1)
        assert first["script"] == hashlib.sha256(old).hexdigest()
        for key in ("sources", "scorer", "scope", "repeats"):
            assert first[key] == freeze[key]
        assert first["frozen_at"] < initial["created_at"] < freeze["frozen_at"]
        assert initial["seeds"] == seeds["seeds"]
        assert not initial["replay"] and seeds["replay"]
    assert freeze["script"] == digest(HERE / "compare.py")
    assert freeze["scorer"] == digest(ROOT / "mnist.py")
    assert freeze["sources"] == result["entrants"]
    for name, file in [("proposed", source), ("record", original)]:
        desc = freeze["sources"][name]
        mnist.check_source(file.read_bytes(), desc["function"])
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
        times = [v for d in group for v in d["ms"]]
        errors = [d["errors"][0] / 100 for d in group]
        assert errors == result[name]["errors_pct"]
        assert statistics.median(times) == result[name]["median_ms"]
        assert statistics.mean(times) == result[name]["mean_ms"]
        assert sum(e <= 2.30 for e in errors) == result[name]["passed"]
        assert max(errors) == result[name]["worst_error_pct"]
        assert statistics.median(errors) == result[name]["median_error_pct"]
        print(name, "errors (%)", errors, "median (ms)", statistics.median(times))
    speedup = result["record"]["median_ms"] / result["proposed"]["median_ms"]
    assert speedup == result["speedup"]
    print("median timing ratio", speedup)
    for rec in scorer_records:
        data = json.loads(rec.read_text())
        assert data["source_sha256"] == digest(source)
        assert data["function"] == freeze["sources"]["proposed"]["function"]
        assert data["band_bp"] == mnist.band_bp(4)
        calls = [mnist.Call(**c) for c in data["calls"]]
        assert len(calls) == 15 and sum(c.dataset == "mnist" for c in calls) == 11
        assert data["holdout"] in ("fashion", "kmnist")
        assert sum(c.dataset == data["holdout"] for c in calls) == 4
        assert all(c.total == 10000 and 0 <= c.correct <= c.total for c in calls)
        problems, ms, summary = mnist.judge(calls, 230)
        assert problems == data["problems"] and summary == data["summary"]
        assert data["ranked_ms"] == (None if problems else ms)
        print(rec.name, summary, problems, "sandboxed", data["sandboxed"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("paired", type=Path)
    parser.add_argument("records", nargs="*", type=Path)
    args = parser.parse_args()
    if not __debug__:
        parser.error("run without Python optimization to enable checks")
    check(args.source, args.paired, args.records)
