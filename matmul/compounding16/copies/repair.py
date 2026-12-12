"""Revisit the regions touched by a new input-copy tree or product exchange."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from random import Random
from time import perf_counter

from matmul.compounding16 import archive
from matmul.compounding16.windows import search
from matmul.submissions.search_64431 import core

from .menus import WORK


def mapping(body):
    p = core.parse_ir(body)
    owner = list(range(512))
    tiers = [core.cost(p.assignment[i]) for i in range(len(p.assignment))]
    blocks = []
    captured = []
    for op in p.ops:
        if op.code == "copy":
            src = op.src[0]
            raw = owner[src]
            owner.append(raw)
            captured.append((raw, tiers[src], tiers[op.dest]))
        else:
            owner.append(-1)
            reads = tuple(sorted((owner[v], tiers[v]) for v in op.src))
            blocks.append((op.dest, op.code, tuple(captured), reads, tiers[op.dest]))
            captured = []
    return blocks


def touched(old, new):
    a, b = mapping(old), mapping(new)
    ranked = []
    for i, (before, after) in enumerate(zip(a, b, strict=True)):
        if before[1:] == after[1:]:
            continue

        def raws(block):
            return [r for r, z in block[3]]

        def captures(block):
            return [r for r, x, y in block[2]]

        score = 10 if before[1] != after[1] or raws(before) != raws(after) else 0
        if captures(before) != captures(after):
            score += 6
        if before[2] != after[2]:
            score += 3
        if before[3] != after[3]:
            score += 2
        if min(before[4], after[4]) <= 3:
            score += 1
        ranked.append((score, after[0]))
    return ranked


def run(
    key,
    path,
    width,
    budget,
    seed,
    limit,
    exe,
    policy="0,0,0,0",
    neutral=0,
    focus=None,
    strict=False,
):
    stamp = perf_counter()
    with archive.connect(True) as db:
        sha = archive.identify(db, key)
        ancestor, score = db.execute(
            "SELECT parent,score FROM programs WHERE sha=?", (sha,)
        ).fetchone()
    body = archive.fetch(sha).decode()
    ancestor_body = archive.fetch(focus or ancestor).decode()
    rng = Random(seed)
    changed = touched(ancestor_body, body)
    n = len(core.parse_ir(body).assignment)
    starts = set()
    for ranking, where in sorted(changed, key=lambda t: -(t[0] + rng.random())):
        if len(starts) >= limit:
            break
        left = max(512, min(n - width, where - rng.randint(width // 5, 4 * width // 5)))
        if all(abs(left - other) > width // 7 for other in starts):
            starts.add(left)
    settings = {
        "budget": budget,
        "seed": seed,
        "extra": -1 if strict else 0,
        "scratch": 3,
        "jitter": 0,
        "policy": policy,
    }
    windows = [(j, j + width) for j in sorted(starts)]
    report = {
        "parent": sha,
        "focus": focus or ancestor,
        "settings": settings,
        "width": width,
        "selected": [],
        "changes": len(changed),
    }
    if windows:
        patches, stats = search.search(body, windows, settings, jobs=1, exe=exe)
        report["stats"] = stats
        selected = search.select(patches, rng, neutral)
        if selected:
            out, selected = search.assemble_compatible(core.parse_ir(body), selected)
            path.with_suffix(".ir").write_text(out)
            msg = (
                f"Repair {len(selected)} regions near changed input copies or products. "
                f"Test {len(windows)} windows of {width} instructions each."
            )
            receipt = archive.submit(
                out, sha, "copies", msg, seconds=perf_counter() - stamp
            )
            report["receipt"] = receipt
            report["selected"] = [(p.lo, p.hi, p.saved) for p in selected]
            if receipt["score"] is None or receipt["score"] > score - sum(
                p.saved for p in selected
            ):
                raise ValueError(receipt)
            print(receipt, flush=True)
    report["elapsed"] = perf_counter() - stamp
    path.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        sha[:16],
        score,
        "width",
        width,
        "elapsed",
        round(report["elapsed"], 2),
        flush=True,
    )
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parent")
    p.add_argument("tag")
    p.add_argument("--exe", type=Path, default=search.WORK / "search")
    p.add_argument("--width", type=int, default=24)
    p.add_argument("--budget", type=int, default=9000)
    p.add_argument("--seed", type=int, default=12)
    p.add_argument("--limit", type=int, default=150)
    p.add_argument("--policy", default="0,0,0,0")
    p.add_argument("--neutral", type=int, default=0)
    p.add_argument("--focus")
    p.add_argument("--strict", action="store_true")
    a = p.parse_args()
    WORK.mkdir(exist_ok=True, parents=True)
    run(
        a.parent,
        WORK / a.tag,
        a.width,
        a.budget,
        a.seed,
        a.limit,
        a.exe,
        a.policy,
        a.neutral,
        a.focus,
        a.strict,
    )
