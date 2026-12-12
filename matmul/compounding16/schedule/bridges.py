"""Choose tiers for long-lived values and separately reschedule both ends."""

import argparse
import json
import subprocess
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from random import Random
from time import perf_counter

from matmul.compounding16 import archive
from matmul.compounding16.windows.search import Patch, pack, select
from matmul.submissions.search_64431 import core

from .crossing import WORK, assemble


@dataclass(frozen=True)
class Pair:
    lo: int
    hi: int
    saved: int
    changes: tuple
    ends: tuple
    route: tuple = ()


def unpack(data, p, pressure=False, route=False):
    life = core.lifetimes(p)
    lines = iter(data.splitlines())
    for i, line in enumerate(lines):
        idx, *changes_data, saving = map(int, line.split())
        assert i == idx
        count = changes_data.pop(0) if pressure else 2
        requests = (changes_data.pop(0), changes_data.pop(0)) if route else ()
        patches = []
        changes = list(zip(changes_data[::2], changes_data[1::2], strict=True))
        for j in range(count):
            seq, l, r, before, saved, nchanges, after, nops = map(
                int, next(lines).split()
            )
            assert seq == (3 if pressure else 2) * i + j
            changes.extend(
                tuple(map(int, next(lines).split())) for _ in range(nchanges)
            )
            ops = tuple(tuple(map(int, next(lines).split())) for _ in range(nops))
            patches.append(Patch(l, r, before, after, ops))
        lo = min([q.lo for q in patches] + [v for v, _ in changes])
        hi = max([q.hi for q in patches] + [life[v][1] + 512 for v, _ in changes])
        yield Pair(lo, hi, saving, tuple(changes), tuple(patches), requests)


def build(p, chosen):
    altered = p.clone()
    patches = []
    for q in chosen:
        for v, k in q.changes:
            altered.assignment[v] = (k - 1) ** 2 + 1
        if q.route:
            src, dst = q.changes[0][0], q.changes[1][0]
            start, end = q.route
            for j in range(start - 512, end - 511):
                op = altered.ops[j]
                if src in op.src:
                    altered.ops[j] = core.Op(
                        op.dest, op.code, tuple(dst if v == src else v for v in op.src)
                    )
        patches.extend(q.ends)
    return assemble(altered, patches)


def run(a):
    t0 = perf_counter()
    body = archive.fetch(a.parent)
    p = core.parse_ir(body.decode())
    if a.exe is None:
        a.exe = WORK / ("pressure" if a.pressure else "bridges")
    if a.pressure and a.drift:
        raise ValueError("Choose either pressure or drift")
    if a.route and not a.pressure:
        raise ValueError("Routing requires pressure repair")
    config = (
        a.budget,
        a.band,
        a.scratch,
        a.top,
        a.mode,
        a.eager,
        a.seed,
        a.extra,
        a.width,
        a.radius,
        a.minimum,
        a.span,
        a.family,
        a.sample,
        a.maxloss,
        a.jitter,
        a.arity,
    )
    config += (a.pressure, a.reach, a.route) if a.pressure else (a.drift,)
    out = subprocess.run(
        [a.exe],
        input=pack(p) + " ".join(map(str, config)) + "\n",
        text=True,
        capture_output=True,
    )
    if out.returncode:
        raise RuntimeError(out.stderr[-1000:])
    options = list(unpack(out.stdout, p, a.pressure, a.route))
    pairs, tried, expanded, truncated, found = map(int, out.stderr.split())
    assert len(options) == found
    chosen = select(options, Random(a.seed), limit=a.neutral)
    before = core.assignment_score(p)
    projected = before - sum(q.saved for q in chosen)
    stats = dict(
        seconds=round(perf_counter() - t0, 3),
        pairs=pairs,
        tried=tried,
        expanded=expanded,
        truncated=truncated,
        found=found,
        winners=sum(q.saved > 0 for q in options),
        selected=len(chosen),
        before=before,
        projected=projected,
    )
    dump = dict(
        args=vars(a) | {"exe": str(a.exe)},
        parent=sha256(body).hexdigest(),
        stats=stats,
        selection=[(q.lo, q.hi, q.changes, q.saved, q.route) for q in chosen],
    )
    if chosen:
        ir = build(p, chosen)
        checked = core.verify_ir(ir)
        assert checked["score"] <= projected, (checked, projected)
        stats["score"] = checked["score"]
        dump["result"] = checked
        if a.archive:
            note = f"Choose tiers for {len(chosen) * a.arity} long-lived values. Reschedule both their definitions and their last reads in regions of width {a.width}."
            if a.pressure:
                note = f"Choose tiers for {len(chosen) * a.arity} long-lived values. Repair the resulting capacity violations in {sum(len(q.ends) for q in chosen)} regions up to {a.width} instructions wide."
            if a.route:
                note = f"Redirect groups of reads between {len(chosen)} pairs of input copies. Reprice both copies and reschedule {sum(len(q.ends) for q in chosen)} overloaded regions."
            receipt = archive.submit(
                ir, a.parent, "schedule", note, seconds=perf_counter() - t0
            )
            dump["receipt"] = receipt
            print(receipt["status"], receipt["score"], receipt["sha"][:16], flush=True)
        (WORK / (a.tag + ".ir")).write_text(ir)
    with (WORK / (a.tag + ".json")).open("x") as f:
        json.dump(dump, f, separators=(",", ":"))
    print(a.tag, stats, flush=True)
    return dump


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tag")
    p.add_argument("parent")
    p.add_argument("--exe", type=Path)
    p.add_argument("--archive", action="store_true")
    p.add_argument(
        "--pressure",
        type=int,
        default=0,
        help="Repair up to this many overloaded regions per tier change (1..3)",
    )
    p.add_argument(
        "--reach", type=int, default=26, help="Highest tier tried by --pressure"
    )
    p.add_argument(
        "--route",
        type=int,
        default=0,
        help="Redirect at most this many consecutive input requests per repair",
    )
    for k, d in [
        ("width", 25),
        ("budget", 14000),
        ("scratch", 3),
        ("band", 13),
        ("seed", 721),
        ("mode", 12),
        ("eager", 1),
        ("top", 8),
        ("sample", 0),
        ("extra", 3),
        ("radius", 3),
        ("span", 50),
        ("family", 7),
        ("minimum", 1),
        ("maxloss", 3),
        ("jitter", 0),
        ("neutral", 0),
        ("arity", 2),
        ("drift", 0),
    ]:
        p.add_argument("--" + k, type=int, default=d)
    run(p.parse_args())
