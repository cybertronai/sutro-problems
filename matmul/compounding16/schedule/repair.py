"""Resynthesize the affected parts of a woven schedule after each mutation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from random import Random
from time import perf_counter

from matmul.compounding16 import archive
from matmul.compounding16.windows.search import assemble, pack, run_worker, select
from matmul.submissions.search_64431 import core

from . import weave
from .groups import symbol_table
from .wide import WORK


def changed(before, after):
    """Match products by chronological occurrence despite inserted or deleted copies."""

    def read(p):
        sym = symbol_table(p)
        return [
            (
                o.dest,
                (
                    sym[o.dest],
                    tuple(core.cost(p.assignment[v]) for v in o.src),
                    core.cost(p.assignment[o.dest]),
                ),
            )
            for o in p.ops
            if o.code == "mul"
        ]

    old = read(before)
    new = read(after)
    return [v for (_, x), (v, y) in zip(old, new, strict=True) if x != y]


def windows(p, centers, width, stride, rng):
    # Cover each change at several offsets. Keep a single copy per grid start.
    lo = 512
    hi = len(p.assignment) - width
    offset = rng.randrange(stride)
    starts = set()
    for c in centers:
        for i in range(-width // 2, width // 2 + 1, stride):
            l = (c + i - width // 2 - offset) // stride * stride + offset
            l = max(lo, min(hi, l))
            if l <= c < l + width:
                starts.add(l)
    order = [(j, j + width) for j in sorted(starts)]
    rng.shuffle(order)
    return order


def repair(args, tag, base, parent, seed):
    original = core.parse_ir(archive.fetch(base).decode())
    body = archive.fetch(parent).decode()
    rng = Random(seed)
    reports = []
    for phase in args.phases.split(","):
        t0 = perf_counter()
        width, stride, budget, fixed = map(int, phase.split("/"))
        p = core.parse_ir(body)
        focus = changed(original, p)
        pos = windows(p, focus, width, stride, rng)
        if args.cap:
            pos = pos[: args.cap]
        if not pos:
            break
        cfg = dict(
            budget=budget,
            extra=-1,
            scratch=3,
            jitter=args.jitter,
            seed=rng.randrange(10**7),
            policy=f"0,1,70,1,{min(width, 22)},0,0,0,0,{fixed}",
        )
        offers, stats = run_worker(args.exe, pack(p), pos, cfg, len(reports))
        patches = select(offers, rng)
        base_score = core.assignment_score(p)
        info = dict(
            parent=parent,
            width=width,
            stride=stride,
            settings=cfg,
            stats=stats,
            centers=len(focus),
            chosen=[(q.lo, q.hi, q.saved) for q in patches],
            before=base_score,
        )
        if patches:
            body = assemble(p, patches)
            note = f"Resynthesize {len(patches)} regions around changed products after swapping whole updates. Use width {width}, stride {stride}."
            receipt = archive.submit(
                body, parent, "schedule", note, seconds=perf_counter() - t0
            )
            assert receipt["score"] <= base_score - sum(q.saved for q in patches), (
                receipt
            )
            info["result"] = receipt
            parent = receipt["sha"]
            print("repair", tag, width, receipt, flush=True)
            (WORK / f"{tag}-pass{len(reports)}.ir").write_text(body)
        reports.append(info)
        (WORK / f"{tag}-repair.json").write_text(json.dumps(reports, indent=2) + "\n")
    return parent


def run(args):
    if args.child:
        repair(args, args.tag, args.parent, args.child, args.seed)
        return
    rng = Random(args.seed)
    for i in range(args.count):
        tag = f"{args.tag}-{i:03}"
        seed = rng.randrange(10**7)
        recipe = weave.parser().parse_args(
            [
                tag,
                args.parent,
                str(args.rents),
                "--archive",
                "--seed",
                str(seed),
                *args.flags,
            ]
        )
        report = weave.run(recipe)
        if report.get("result"):
            parent = report["result"]["sha"]
            repair(args, tag, args.parent, parent, seed)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tag")
    p.add_argument("parent")
    p.add_argument("rents", type=Path)
    p.add_argument("--count", type=int, default=1)
    p.add_argument("--child")
    p.add_argument("--cap", type=int, default=550)
    p.add_argument("--seed", type=int, default=56)
    p.add_argument("--jitter", type=int, default=0)
    p.add_argument("--exe", type=Path, default=WORK / "local")
    p.add_argument("--phases", default="22/4/8500/0,32/7/27000/0,54/9/64000/1")
    p.add_argument("--flags", nargs=argparse.REMAINDER, default=[])
    run(p.parse_args())
