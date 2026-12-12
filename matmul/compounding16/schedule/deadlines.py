"""Reschedule a fixed DAG and rematch live arithmetic values to tier slots."""

from __future__ import annotations

import argparse
import json
import subprocess
from hashlib import sha256
from pathlib import Path
from random import Random
from time import perf_counter

from matmul.compounding16 import archive
from matmul.compounding16.windows.search import Patch, pack, select
from matmul.submissions.search_64431 import core

from .crossing import WORK, CutPatch, build


def unpack(data, p):
    life = core.lifetimes(p)
    lines = iter(data.splitlines())
    for i, line in enumerate(lines):
        seq, l, r, before, saved, nchanges, *extra = map(int, line.split())
        assert i == seq
        changes = tuple(tuple(map(int, next(lines).split())) for _ in range(nchanges))
        nops = extra[1] if len(extra) > 1 else r - l
        ops = tuple(tuple(map(int, next(lines).split())) for _ in range(nops))
        patch = Patch(l, r, before, extra[0] if extra else before - saved, ops)
        lo = min([l] + [v for v, _ in changes])
        hi = max([r] + [life[v][1] + 512 for v, _ in changes])
        yield CutPatch(lo, hi, saved, changes, patch)


def run(a):
    t0 = perf_counter()
    body = archive.fetch(a.parent)
    p = core.parse_ir(body.decode())
    rng = Random(a.seed)
    windows = [
        (j, j + a.width)
        for j in range(512 + a.offset, len(p.assignment) - a.width + 1, a.stride)
    ]
    rng.shuffle(windows)
    if a.sample:
        windows = windows[: a.sample]
    config = (
        a.budget,
        a.band,
        a.scratch,
        a.top,
        a.mode,
        a.eager,
        a.seed,
        a.extra,
        len(windows),
    )
    request = (
        pack(p)
        + " ".join(map(str, config))
        + "\n"
        + "".join(f"{l} {r}\n" for l, r in windows)
    )
    out = subprocess.run([a.exe], input=request, text=True, capture_output=True)
    if out.returncode:
        raise RuntimeError(out.stderr[-1000:])
    options = list(unpack(out.stdout, p))
    tried, expanded, truncated, found = map(int, out.stderr.split())
    assert len(options) == found
    chosen = select(options, rng, limit=a.neutral)
    before = core.assignment_score(p)
    score = before - sum(q.saved for q in chosen)
    stats = dict(
        seconds=round(perf_counter() - t0, 3),
        windows=len(windows),
        tried=tried,
        expanded=expanded,
        truncated=truncated,
        found=found,
        selected=len(chosen),
        before=before,
        projected=score,
    )
    dump = dict(
        args=vars(a) | {"exe": str(a.exe)},
        parent=sha256(body).hexdigest(),
        stats=stats,
        selection=[(q.patch.lo, q.patch.hi, q.changes, q.saved) for q in chosen],
    )
    if chosen:
        ir = build(p, chosen)
        checked = core.verify_ir(ir)
        assert checked["score"] <= score, (checked, score)
        stats["score"] = checked["score"]
        dump["result"] = checked
        if a.archive:
            method = f"Reschedule {len(chosen)} regions of width {a.width}, matching {sum(len(q.changes) for q in chosen)} changed partial sums to slots according to outside lifetimes."
            if a.mode & 768:
                method += " Route reads to cheaper live copies."
            if a.mode & 1024:
                method += " Permit a new temporary input copy."
            receipt = archive.submit(
                ir, a.parent, "schedule", method, seconds=perf_counter() - t0
            )
            dump["receipt"] = receipt
            print(receipt["status"], receipt["score"], receipt["sha"][:16], flush=True)
        (WORK / (a.tag + ".ir")).write_text(ir)
    with (WORK / (a.tag + ".json")).open("x") as f:
        json.dump(dump, f, separators=(",", ":"))
    print(a.tag, stats, flush=True)
    return dump


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tag")
    p.add_argument("parent")
    p.add_argument("--exe", type=Path, default=WORK / "deadlines")
    p.add_argument("--archive", action="store_true")
    for k, d in [
        ("width", 25),
        ("stride", 3),
        ("offset", 0),
        ("budget", 14000),
        ("scratch", 3),
        ("band", 13),
        ("seed", 721),
        ("mode", 3),
        ("extra", -1),
        ("neutral", 0),
        ("eager", 1),
        ("top", 7),
        ("sample", 0),
    ]:
        p.add_argument("--" + k, type=int, default=d)
    return p


if __name__ == "__main__":
    run(parser().parse_args())
