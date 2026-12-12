"""Perturb exterior slots, then resynthesize around their other endpoints."""

from __future__ import annotations

import argparse
import json
import random
import time
from bisect import bisect_left
from pathlib import Path

from matmul.compounding16 import archive
from matmul.submissions.search_64431 import core

from . import search


def endpoints(p, patches, kind, distance):
    """Report remote operations touching a repriced exterior value."""
    uses = [[] for _ in p.assignment]
    for op in p.ops:
        for i in op.src:
            uses[i].append(op.dest)
    answer = {}
    for q in patches:
        points = set()
        changes = list(q.incoming)
        changes.extend(
            (v, k)
            for v, _, _, _, k in q.ops
            if v < len(uses) and k != core.cost(p.assignment[v])
        )
        for v, _ in changes:
            raw = v < 512 or p.ops[v - 512].code == "copy"
            if kind == "input" and not raw or kind == "sum" and raw:
                continue
            if 512 <= v < q.lo and q.lo - v >= distance:
                points.add(v)
            for x in uses[v]:
                if (
                    x < q.lo
                    and q.lo - x >= distance
                    or x >= q.hi
                    and x - q.hi >= distance
                ):
                    points.add(x)
        if points:
            answer[q.lo] = points
    return answer


def remap(p, q, anchors):
    """Track approximate positions by arithmetic count as copies change."""
    before = [o.dest for o in p.ops if o.code != "copy"]
    after = [o.dest for o in q.ops if o.code != "copy"]
    assert len(before) == len(after)
    return {after[min(len(after) - 1, bisect_left(before, i))] for i in anchors}


def starts(p, anchors, width, count, rng):
    """Sample several offsets at each endpoint before filling in gaps."""
    order = sorted(anchors)
    last = len(p.assignment) - width
    result = {}
    for _ in range(8):
        rng.shuffle(order)
        for site in order:
            left = max(512, min(last, site - rng.randrange(width)))
            result[left] = left + width
            if len(result) == count:
                return list(result.items())
    return list(result.items())


def expand(args):
    output = args.output
    output.mkdir(exist_ok=True, parents=True)
    rng = random.Random(args.seed)
    body = args.parent.read_text()
    report = []
    original = core.verify_ir(body)
    parent = args.parent
    anchors = set()
    phases = [(args.width, args.budget, 0)]
    phases.extend(tuple(map(int, x.split("/"))) for x in args.repair.split(",") if x)
    for step, (width, budget, count) in enumerate(phases):
        t = time.perf_counter()
        p = core.parse_ir(body)
        if not step:
            offset = rng.randrange(args.stride)
            windows = [
                (j, j + width)
                for j in range(512 + offset, len(p.assignment) - width + 1, args.stride)
            ]
            rng.shuffle(windows)
            note = f"Find changes to distant slots using {width}-operation windows"
        else:
            windows = starts(p, anchors, width, count, rng)
            note = f"Resynthesize {width}-operation windows around the other ends of changed lifetimes"
        if not windows:
            break
        if args.submit:
            archive.brief(
                "windows",
                "active",
                f"{note}. Test {len(windows):,} starts with up to {budget:,} states each.",
                parent,
            )
        policy = args.repair_policy if step else args.policy
        policy = policy.replace("SPAN", str(min(20, width - 3)))
        cfg = {
            "budget": budget,
            "seed": rng.randrange(10000000),
            "extra": -1 if step else args.extra,
            "scratch": 3,
            "jitter": args.jitter if not step else 0,
            "policy": policy,
        }
        offers, stats = search.search(body, windows, cfg, args.jobs, args.exe)
        eligible = offers
        if not step:
            points = endpoints(p, offers, args.kind, args.distance)
            eligible = [
                q
                for q in offers
                if q.saved > 0
                or q.lo in points
                and (not args.uphill_only or q.saved < 0)
            ]
        chosen = search.select(eligible, rng, 0 if step else args.limit)
        row = {
            "step": step,
            "width": width,
            "parent": original,
            "settings": cfg,
            "workers": stats,
            "offered": len(offers),
            "eligible": len(eligible),
            "pack": [],
        }
        if chosen:
            new, chosen = search.assemble_compatible(p, chosen)
            result = core.verify_ir(new)
            assert result["score"] <= original["score"] - sum(q.saved for q in chosen)
            row["result"] = result
            row["pack"] = [[q.lo, q.hi, q.saved] for q in chosen]
            if not step:
                for q in chosen:
                    anchors.update(points.get(q.lo, ()))
                    if not args.remote_only:
                        anchors.update((q.lo, q.hi - 1))
            else:
                for q in chosen:
                    anchors.update((q.lo, q.hi - 1))
            anchors = remap(p, core.parse_ir(new), anchors)
            row["anchors"] = sorted(anchors)
            path = output / f"step{step}.ir"
            path.write_text(new)
            if args.submit:
                noun = "change" if len(chosen) == 1 else "changes"
                row["archive"] = archive.submit(
                    new,
                    parent,
                    "windows",
                    f"{note}. Applied {len(chosen)} {noun}. Seed {args.seed}.",
                    seconds=time.perf_counter() - t,
                )
            parent = path
            original = result
            body = new
        row["seconds"] = time.perf_counter() - t
        report.append(row)
        print(
            json.dumps(
                {
                    k: row[k]
                    for k in ("step", "width", "eligible", "result", "seconds")
                    if k in row
                }
            ),
            flush=True,
        )
        (output / "steps.json").write_text(json.dumps(report, indent=2) + "\n")
        if not step and not chosen:
            break
    return report


def cli(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--parent", type=Path, default=archive.SEED)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--exe", type=Path, default=search.WORK / "search")
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--seed", type=int, default=1218)
    p.add_argument("--width", type=int, default=19)
    p.add_argument("--budget", type=int, default=14000)
    p.add_argument("--stride", type=int, default=5)
    p.add_argument("--limit", type=int, default=20)
    p.add_argument("--jitter", type=int, default=1)
    p.add_argument("--extra", type=int, default=0)
    p.add_argument("--uphill-only", action="store_true")
    p.add_argument("--kind", choices=("input", "sum", "both"), default="both")
    p.add_argument("--distance", type=int, default=24)
    p.add_argument("--remote-only", action="store_true")
    p.add_argument("--policy", default="0,1,55,1,SPAN,0,0,0,0,0,0,0,0,9,6,9,1,2,2")
    p.add_argument(
        "--repair-policy", default="0,1,55,1,SPAN,0,0,0,0,0,0,0,0,7,6,6,1,2,2"
    )
    p.add_argument(
        "--repair",
        default="25/44000/220,37/101000/128,49/180000/80",
        help="Comma-separated width/state budget/start count triples.",
    )
    p.add_argument("--submit", action="store_true")
    return p.parse_args(argv)


if __name__ == "__main__":
    expand(cli())
