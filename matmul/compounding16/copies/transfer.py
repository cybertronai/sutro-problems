"""Common archive and CLI handling for the native input rerouting experiments."""

import argparse
import json
from time import perf_counter

from .. import archive
from .menus import WORK


def trial(key, tag, seed, method, description, **settings):
    start = perf_counter()
    root = WORK / tag
    root.mkdir(exist_ok=True, parents=True)
    with archive.connect(True) as db:
        sha = (
            archive.identify(db, key)
            if key
            else db.execute(
                "SELECT sha FROM programs ORDER BY score,seq LIMIT 1"
            ).fetchone()[0]
        )
    body = archive.fetch(sha).decode()
    out, score, stats, events = method(body, seed, **settings)
    note = f"{description} Accepted {len(events)} of {stats.get('tested', 0)} moves. Seed {seed}."
    (root / "result.ir").write_text(out)
    receipt = archive.submit(out, sha, "copies", note, seconds=perf_counter() - start)
    assert receipt["score"] == score
    report = {
        "parent": sha,
        "seed": seed,
        "options": settings,
        "stats": stats,
        "receipt": receipt,
        "elapsed": perf_counter() - start,
        "events": events,
    }
    (root / "result.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        tag,
        sha[:16],
        score,
        stats,
        receipt["sha"][:16],
        round(report["elapsed"], 2),
        flush=True,
    )
    return report


def parser(description, width, count=0, limit=5, trials=2):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("tag")
    p.add_argument("--key")
    p.add_argument("--seed", type=int, default=3243)
    p.add_argument("--count", type=int, default=count)
    p.add_argument("--width", type=int, default=width)
    p.add_argument("--neutral", type=float, default=0.2)
    p.add_argument("--pref", type=int, default=1, choices=(-1, 0, 1))
    p.add_argument("--mode", type=int, default=0, choices=(0, 1, 2))
    p.add_argument("--limit", type=int, default=limit)
    p.add_argument("--trials", type=int, default=trials)
    return p
