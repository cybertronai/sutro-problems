"""Alternate tier-aware order search and a feasible copy-tree sweep."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from random import Random
from time import perf_counter

from matmul.compounding16 import archive
from matmul.compounding16.copies.direct import Library, sweep

from . import deadlines
from .wide import WORK


def direct(key, tag, seed, modes, extra, preference):
    t0 = perf_counter()
    body = archive.fetch(key).decode()
    text, score, stats = sweep(Library(body), seed, modes, extra, preference)
    note = f"Refit input copies after rescheduling partial sums. Sweep {modes} with seed {seed}, changing {stats.get('better', 0)} to cheaper trees and {stats.get('equal', 0)} to equal-cost trees."
    result = archive.submit(text, key, "schedule", note, seconds=perf_counter() - t0)
    assert score == result["score"]
    (WORK / (tag + ".ir")).write_text(text)
    report = dict(
        parent=key,
        seed=seed,
        modes=modes,
        extra=extra,
        preference=preference,
        stats=stats,
        receipt=result,
        score=score,
        elapsed=round(perf_counter() - t0, 3),
    )
    (WORK / (tag + ".json")).write_text(json.dumps(report, indent=2) + "\n")
    print(tag, score, result["status"], result["sha"][:16], stats, flush=True)
    return result["sha"]


def run(a):
    t0 = perf_counter()
    rng = Random(a.seed)
    key = a.parent
    widths = [int(x) for x in a.widths.split(",")]
    for j in range(a.cycles):
        if perf_counter() - t0 > a.seconds:
            break
        prefix = f"{a.tag}-{j:02}"
        if not (a.direct_first and j == 0):
            width = widths[j % len(widths)]
            label = prefix + "-dp"
            stride = a.stride or max(2, width // 4)
            args = deadlines.parser().parse_args(
                [
                    label,
                    key,
                    "--archive",
                    "--exe",
                    str(a.exe),
                    "--width",
                    str(width),
                    "--stride",
                    str(stride),
                    "--offset",
                    str(rng.randrange(stride)),
                    "--budget",
                    str(a.budget),
                    "--band",
                    str(a.band),
                    "--top",
                    str(a.top),
                    "--mode",
                    str(a.mode),
                    "--scratch",
                    str(a.scratch),
                    "--seed",
                    str(rng.randrange(10**7)),
                    "--neutral",
                    str(a.neutral),
                    "--extra",
                    str(a.extra),
                    "--eager",
                    str(a.eager),
                ]
            )
            report = deadlines.run(args)
            if "receipt" in report:
                key = report["receipt"]["sha"]
        for i in range(a.sweeps):
            seed = a.seed + (j * a.sweeps + i) * 119
            key = direct(
                key,
                prefix + f"-direct{i}",
                seed,
                a.methods,
                a.spend,
                (j * a.sweeps + i) % 3 - 1,
            )
    print("final", a.tag, key, round(perf_counter() - t0, 3), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tag")
    p.add_argument("parent")
    p.add_argument("--exe", type=Path, default=WORK / "deadlines")
    p.add_argument("--methods", default="rtsbg")
    p.add_argument("--widths", default="23,31,37,44")
    p.add_argument("--direct-first", action="store_true")
    for k, d in [
        ("sweeps", 2),
        ("cycles", 4),
        ("spend", 0),
        ("eager", 0),
        ("seconds", 240),
        ("seed", 7331),
        ("stride", 0),
        ("budget", 27000),
        ("band", 18),
        ("top", 7),
        ("mode", 15),
        ("scratch", 3),
        ("extra", 0),
        ("neutral", 100),
    ]:
        p.add_argument("--" + k, type=int, default=d)
    run(p.parse_args())
