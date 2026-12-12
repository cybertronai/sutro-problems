"""Reschedule a segment while moving crossing values into different price tiers."""

import argparse
import json
import os
import subprocess
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from random import Random
from time import perf_counter

from matmul.compounding16 import archive
from matmul.compounding16.windows.search import OPS, Patch, pack, select
from matmul.submissions.search_64431 import core

WORK = Path(__file__).resolve().parents[1] / "work/schedule"


@dataclass(frozen=True)
class CutPatch:
    lo: int
    hi: int
    saved: int
    changes: tuple
    patch: Patch


def unpack(data, p):
    life = core.lifetimes(p)
    lines = iter(data.splitlines())
    for i, line in enumerate(lines):
        x, k, y, h, saved, seq, l, r, b, n, expanded, ok, a, nops = map(
            int, line.split()
        )
        assert i == seq and ok and a >= 0
        ops = tuple(tuple(map(int, next(lines).split())) for _ in range(nops))
        patch = Patch(l, r, b, a, ops)
        # Disjoint supports leave each pricing argument independent.
        changes = ((x, k), (y, h)) if y >= 0 else ((x, k),)
        lo = min(l, *(v for v, _ in changes))
        hi = max(r, *(life[v][1] + 512 for v, _ in changes))
        yield CutPatch(lo, hi, saved, changes, patch)


def assemble(p, patches):
    """Assemble local read prices after every exterior tier is already applied.

    The deadline engine retains original IDs even for internal arithmetic.
    A tier change on such an ID has no exterior charge. Each patch's after
    price is exactly the sum of that patch's own input reads.
    """
    emitted = []
    z = {v: core.cost(x) for v, x in p.assignment.items()}
    start = 512
    fresh = len(z)
    for q in patches:
        assert q.lo >= start and not q.incoming
        emitted.extend(p.ops[start - 512 : q.lo - 512])
        rename = {}
        cost = 0
        for dest, typ, a, b, k in q.ops:
            src = tuple(rename.get(v, v) for v in (a, b) if v >= 0)
            if dest >= len(p.assignment):
                rename[dest] = fresh
                dest = fresh
                fresh += 1
            emitted.append(core.Op(dest, OPS[typ], src))
            cost += sum(z[v] for v in src)
            z[dest] = k
        assert cost == q.after, (q.lo, q.hi, cost, q.after)
        start = q.hi
    emitted.extend(p.ops[start - 512 :])
    needed = set(p.outputs)
    kept = []
    for op in reversed(emitted):
        if op.dest in needed:
            kept.append(op)
            needed.update(op.src)
        else:
            assert op.code == "copy"
    out = core.Program(p.inputs, list(reversed(kept)), p.outputs, {})
    out.assignment = core.color_tiers(out, z)
    return core.emit(out)


def build(p, chosen):
    altered = p.clone()
    for q in chosen:
        for v, k in q.changes:
            # assemble() uses this virtual address only to look up its price,
            # then recolors the whole trace from the selected tiers.
            altered.assignment[v] = (k - 1) ** 2 + 1
    return assemble(altered, [q.patch for q in chosen])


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
        a.extra,
        a.scratch,
        a.jitter,
        a.seed,
        len(windows),
        a.radius,
        a.mode,
        a.limit,
        a.kmax,
    )
    request = (
        pack(p)
        + " ".join(map(str, config))
        + "\n"
        + "".join(f"{l} {r}\n" for l, r in windows)
    )
    out = subprocess.run(
        [a.exe],
        input=request,
        text=True,
        capture_output=True,
        env={**os.environ, "SUTRO_WINDOW_POLICY": a.policy},
    )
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
        winners=sum(q.saved > 0 for q in options),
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
            method = f"Reschedule {len(chosen)} segments of width {a.width}, changing crossing tiers for {sum(len(q.changes) for q in chosen)} values with exact exterior capacity checks."
            receipt = archive.submit(
                ir, a.parent, "schedule", method, seconds=perf_counter() - t0
            )
            dump["receipt"] = receipt
            print(receipt["status"], receipt["score"], receipt["sha"][:16], flush=True)
        (WORK / (a.tag + ".ir")).write_text(ir)
    with (WORK / (a.tag + ".json")).open("x") as f:
        json.dump(dump, f, separators=(",", ":"))
    print(a.tag, stats, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag")
    p.add_argument("parent")
    p.add_argument("--exe", type=Path, default=WORK / "crossing")
    p.add_argument("--policy", default="0,0,0,0")
    p.add_argument("--archive", action="store_true")
    for k, d in [
        ("width", 15),
        ("stride", 3),
        ("offset", 0),
        ("budget", 8000),
        ("extra", -1),
        ("scratch", 3),
        ("jitter", 0),
        ("seed", 721),
        ("radius", 2),
        ("mode", 3),
        ("limit", 0),
        ("kmax", 8),
        ("sample", 0),
        ("neutral", 0),
    ]:
        p.add_argument("--" + k, type=int, default=d)
    run(p.parse_args())
