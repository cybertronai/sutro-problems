"""Recheck both symbolic interpreters and the archived neutral-parent experiment."""

from __future__ import annotations

import gzip
import json
from hashlib import sha256
from pathlib import Path

from matmul.submissions.search_64431 import core

from .control import HERE, PARENTS, SEEDS, WIDTHS


def verify(folder: Path = HERE):
    record = json.loads((folder / "paired.json").read_text())
    blob = (folder / "control_programs.json.gz").read_bytes()
    if sha256(blob).hexdigest() != record["programs_sha256"]:
        raise ValueError("control bundle checksum changed")
    programs = json.loads(gzip.decompress(blob))
    checks = {h: core.verify_ir(ir) for h, ir in programs.items()}
    for h, row in checks.items():
        assert row["sha256"] == h
    assert all(checks[h]["score"] == 61943 for h in PARENTS.values())
    rows = {(r["seed"], r["arm"]): r for r in record["runs"]}
    assert len(rows) == len(record["runs"]) == len(PARENTS) * len(SEEDS)
    used = set(PARENTS.values())
    for arm, parent in PARENTS.items():
        for seed in SEEDS:
            row = rows[seed, arm]
            last = checks[parent]
            for w, r in zip(WIDTHS, row["passes"], strict=True):
                assert w == r["width"]
                assert r["tested"] == sum(last["operations"].values()) - w + 1
                assert r["truncated"] <= r["tested"]
                assert r["expanded"] <= r["nodes"]
                verify = checks[r["sha256"]]
                assert last["score"] >= r["score"] == verify["score"]
                assert (r["winners"] > 0) == (last["score"] > r["score"])
                used.add(r["sha256"])
                last = verify
            assert last["score"] == row["score"] == 61943 - row["gain"]
            for field in ("tested", "truncated", "nodes", "expanded", "winners"):
                assert row[field] == sum(p[field] for p in row["passes"])
    assert set(programs) == used
    return rows


if __name__ == "__main__":
    data = verify()
    for seed in SEEDS:
        print(
            seed,
            "direct",
            data[seed, "direct"]["score"],
            "neutral",
            data[seed, "neutral"]["score"],
        )
