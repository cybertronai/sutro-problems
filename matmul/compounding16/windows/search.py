"""Resynthesize short windows, then combine non-overlapping improvements."""

from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import time
from bisect import bisect_right
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from statistics import median

from matmul.compounding16 import archive
from matmul.submissions.search_64431 import core

WORK = Path(__file__).resolve().parents[1] / "work" / "windows"
OPS = ("copy", "mul", "add")


@dataclass(frozen=True)
class Patch:
    lo: int
    hi: int
    before: int
    after: int
    ops: tuple
    incoming: tuple = ()

    @property
    def saved(self):
        return self.before - self.after


def pack(p):
    z = [core.cost(p.assignment[i]) for i in range(len(p.assignment))]
    lines = [str(len(z))]
    lines += [f"-1 -1 -1 {z[i]}" for i in range(512)]
    lines += [
        f"{OPS.index(o.code)} {o.src[0]} {o.src[1] if len(o.src) > 1 else -1} {z[o.dest]}"
        for o in p.ops
    ]
    lines.append(" ".join(map(str, p.outputs)))
    return "\n".join(lines) + "\n"


def run_worker(exe, packed, windows, settings, idx):
    params = [settings[k] for k in ("budget", "extra", "scratch", "jitter", "seed")]
    run = packed + " ".join(map(str, [*params, len(windows)])) + "\n"
    run += "".join(f"{l} {r}\n" for l, r in windows)
    t0 = time.perf_counter()
    env = os.environ.copy()
    if "policy" in settings:
        env["SUTRO_WINDOW_POLICY"] = settings["policy"]
    res = subprocess.run(
        [exe], check=False, input=run, text=True, capture_output=True, env=env
    )
    if res.returncode:
        raise RuntimeError(f"{exe} failed with {res.returncode}: {res.stderr[-2500:]}")
    it = iter(res.stdout.splitlines())
    patches = []
    sizes = []
    steps = 0
    truncated = 0
    supported = 0
    for i, window in enumerate(windows):
        seq, l, r, b, n, expanded, ok, a, nops = map(int, next(it).split())
        assert (l, r) == window and i == seq
        sizes.append(n)
        steps += expanded
        truncated += n >= settings["budget"]
        supported += ok
        if a >= 0:
            ops = tuple(tuple(map(int, next(it).split())) for _ in range(nops))
            # Type 4 accounts for the original cost of all repriced
            # exterior reads. The objective includes their new prices.
            if ops and ops[0][1] == 4:
                a -= ops[0][4]
                ops = ops[1:]
            # Type 3 changes the tier of a definition before this window.
            # It emits no instruction or additional reads.
            changes = tuple((v, k) for v, typ, _, _, k in ops if typ == 3)
            if changes:
                ops = tuple(row for row in ops if row[1] != 3)
            patches.append(Patch(l, r, b, a, ops, changes))
    assert next(it, None) is None
    stats = {
        "index": idx,
        "tested": len(windows),
        "supported": supported,
        "truncated": truncated,
        "nodes": sum(sizes),
        "expanded": steps,
        "median": median(sizes) if sizes else 0,
        "feasible": len(patches),
        "winners": sum(q.saved > 0 for q in patches),
        "seconds": round(time.perf_counter() - t0, 3),
    }
    print(json.dumps(stats), flush=True)
    return patches, stats


def select(patches, rng, limit=0):
    # Pick a maximum-saving packing by instruction ranges. Reassignment
    # outside disjoint windows may conflict, so run assemble_compatible
    # on the result whenever exterior tier matching is enabled.
    ordered = sorted(patches, key=lambda q: (q.hi, rng.random()))
    ends = [q.hi for q in ordered]
    best = [0]
    prev = []
    for i, q in enumerate(ordered):
        k = bisect_right(ends, q.lo, 0, i)
        value = best[k] + q.saved
        if value > best[-1]:
            prev.append(k)
            best.append(value)
        else:
            prev.append(-1)
            best.append(best[-1])
    i = len(ordered)
    selected = []
    while i:
        if prev[i - 1] < 0:
            i -= 1
        else:
            selected.append(ordered[i - 1])
            i = prev[i - 1]
    if limit:
        remaining = [q for q in ordered if q.saved <= 0]
        rng.shuffle(remaining)
        for q in remaining:
            if all(p.hi <= q.lo or q.hi <= p.lo for p in selected):
                selected.append(q)
                limit -= 1
                if not limit:
                    break
    return sorted(selected, key=lambda q: q.lo)


def assemble(p, patches):
    ops = []
    z = {i: core.cost(p.assignment[i]) for i in range(512)}
    start = 512
    fresh = len(p.assignment)
    raw_uses = None

    def reads():
        nonlocal raw_uses
        if raw_uses is None:
            raw_uses = {}
            for o in p.ops:
                for v in o.src:
                    raw_uses.setdefault(v, []).append(o.dest)
        return raw_uses

    for patch in patches:
        assert patch.lo >= start
        for o in p.ops[start - 512 : patch.lo - 512]:
            ops.append(o)
            z[o.dest] = core.cost(p.assignment[o.dest])
        expected_shift = sum(
            z[v] - core.cost(p.assignment[v])
            for o in p.ops[patch.lo - 512 : patch.hi - 512]
            for v in o.src
            if v < patch.lo
        )
        exterior_delta = 0
        own = dict(patch.incoming)
        for v, tier in patch.incoming:
            if z[v] != core.cost(p.assignment[v]):
                raise ValueError(f"Tier reassignment conflict at {v}")
            if v < 512 or p.ops[v - 512].code == "copy":
                prior = sum(t < patch.lo for t in reads()[v])
                actual = sum(v in o.src for o in ops)
                delta = tier - z[v]
                if (actual - prior) * delta > 0:
                    raise ValueError(f"Tier price conflict before {patch.lo}")
                exterior_delta += (
                    prior + sum(t >= patch.hi for t in reads()[v])
                ) * delta
            elif v in p.outputs or reads()[v][0] >= patch.hi:
                exterior_delta += tier - z[v]
            z[v] = tier
        rename = {}
        fee = 0
        earlier_tier_shift = 0
        for dest, typ, a, b, tier in patch.ops:
            if dest < len(p.assignment):
                delta = tier - core.cost(p.assignment[dest])
                if typ in (1, 2):
                    exterior_delta += delta
                elif delta:
                    count = sum(x >= patch.hi for x in reads()[dest])
                    exterior_delta += count * delta
            src = tuple(rename.get(i, i) for i in (a, b) if i >= 0)
            if dest >= len(p.assignment):
                rename[dest] = fresh
                dest = fresh
                fresh += 1
            fee += sum(z[v] for v in src)
            for v in src:
                if v < patch.lo and v not in own:
                    earlier_tier_shift += z[v] - core.cost(p.assignment[v])
            ops.append(core.Op(dest, OPS[typ], src))
            z[dest] = tier
        if earlier_tier_shift > expected_shift:
            raise ValueError(f"Tier price conflict at {patch.lo}")
        assert fee + exterior_delta == patch.after + earlier_tier_shift, (
            fee,
            exterior_delta,
            patch,
        )
        start = patch.hi
    for o in p.ops[start - 512 :]:
        ops.append(o)
        z[o.dest] = core.cost(p.assignment[o.dest])
    need = set(p.outputs)
    kept = []
    for o in reversed(ops):
        if o.dest in need:
            kept.append(o)
            need.update(o.src)
        else:
            assert o.code == "copy"
    q = core.Program(p.inputs, list(reversed(kept)), p.outputs, {})
    q.assignment = core.color_tiers(q, z)
    return core.emit(q)


def assemble_compatible(p, selected):
    """Return IR text and accepted patches after checking exterior overlaps.

    First try the entire selection. If changing boundary tiers creates a
    conflict, prefer higher savings and bisect only the conflicting batches.
    A patch that fails even in isolation is an error.
    """
    accepted = []
    text = None

    def try_batch(batch):
        nonlocal accepted, text
        trial = sorted(accepted + batch, key=lambda x: x.lo)
        try:
            candidate = assemble(p, trial)
        except ValueError as exc:
            if not str(exc).startswith("Tier "):
                raise
            if len(batch) <= 1:
                if not accepted:
                    raise
                assemble(p, batch)
                return
            half = len(batch) // 2
            try_batch(batch[:half])
            try_batch(batch[half:])
        else:
            accepted = trial
            text = candidate

    try_batch(sorted(selected, key=lambda x: -x.saved))
    return text, accepted


def search(body, windows, settings, jobs=4, exe=WORK / "search"):
    if not windows:
        return [], []
    p = core.parse_ir(body)
    packed = pack(p)
    workers = min(len(windows), jobs)
    with ThreadPoolExecutor(workers) as pool:
        futures = [
            pool.submit(run_worker, exe, packed, windows[i::workers], settings, i)
            for i in range(workers)
        ]
        data = [f.result() for f in futures]
    return [q for batch, _ in data for q in batch], [s for _, s in data]


def paired_cuts(p):
    # Find stable transitions between successive pairs of inner indices,
    # tolerating one stray product in either five-product neighborhood.
    roots = list(range(len(p.assignment)))
    events = []
    for op in p.ops:
        if op.code == "copy":
            roots[op.dest] = roots[op.src[0]]
        elif op.code == "mul":
            a, b = [roots[x] for x in op.src]
            k = (a if a < 256 else b) % 16
            events.append((op.dest, k // 2))
    changes = []
    for i in range(5, len(events) - 5):
        cut, k = events[i]
        if (
            k != events[i - 1][1]
            and sum(events[i + j][1] == k for j in range(5)) >= 4
            and sum(events[i - j - 1][1] == k for j in range(5)) <= 1
        ):
            changes.append(cut)
    return changes


def run(args):
    t0 = time.perf_counter()
    rng = random.Random(args.seed)
    parent = args.parent
    body = parent.read_text()
    p = core.parse_ir(body)
    params = {
        k: getattr(args, k)
        for k in (
            "budget",
            "extra",
            "scratch",
            "jitter",
            "seed",
            "width",
            "stride",
            "offset",
        )
    }
    params["policy"] = getattr(args, "policy", "0,0,0,0")
    params["neutral"] = args.neutral
    params["original_bound"] = "SUTRO_WINDOW_ORIGINAL_BOUND" in os.environ
    pos = [
        (i, i + args.width)
        for i in range(
            512 + args.offset, len(p.assignment) - args.width + 1, args.stride
        )
    ]
    radius = getattr(args, "paired_radius", 0)
    if radius:
        cuts = paired_cuts(p)
        pos = [
            (left, right)
            for left, right in pos
            if any(abs((left + right) // 2 - cut) <= radius for cut in cuts)
        ]
        params["paired_radius"] = radius
    rng.shuffle(pos)
    if args.count:
        pos = pos[: args.count]
    note = f"Synthesize {args.width}-operation windows with freely reassociated partial sums and new scratch copies"
    flags = [int(x) for x in params["policy"].split(",")]
    ingress = len(flags) > 15 and flags[15]
    permute_tiers = ingress or (len(flags) > 13 and flags[13])
    if len(flags) > 19 and flags[19]:
        note = f"Move a value spanning both boundaries and repair interior capacity conflicts in {args.width}-operation windows"
    elif len(flags) > 18 and flags[18]:
        note = f"Match entering replicas and partial sums to free slots, charging reads on both sides of {args.width}-operation windows"
    elif len(flags) > 17 and flags[17]:
        note = f"Match input replicas and partial sums to shared slots, charging all later reads in {args.width}-operation windows"
    elif len(flags) > 16 and flags[16]:
        note = f"Use vacant exterior slots to change the tier counts of partial sums in {args.width}-operation windows"
    elif ingress:
        note = f"Match incoming partials to slots by their creation times while resynthesizing {args.width}-operation windows"
    elif permute_tiers:
        note = f"Match output partials to slots by their later read times while resynthesizing {args.width}-operation windows"
    elif len(flags) > 12 and flags[12]:
        note = f"Redistribute products among partial sums bound for a common output in {args.width}-operation windows"
    elif len(flags) > 10 and flags[10]:
        note = f"Exchange operations between two {flags[10]}-operation intervals separated by {args.width - 2 * flags[10]} fixed tier transitions"
    elif len(flags) > 9 and flags[9] > 2:
        note = f"Resynthesize selected input trees and all reductions in {args.width}-operation windows"
    elif len(flags) > 9 and flags[9]:
        note = f"Reschedule {args.width}-operation windows while retaining every input copy and reassociating sums"
    elif len(flags) > 8 and flags[8]:
        note = f"Coordinate paired inner indices and input reuse in {args.width}-operation windows"
    if getattr(args, "label", None):
        note = args.label + f" with {args.width}-operation windows"
    if radius:
        note += " near transitions between inner-index pairs"
    if args.submit:
        archive.brief(
            "windows",
            "active",
            note
            + f". Budget {args.budget:,} states per window across {len(pos):,} starts.",
            parent,
        )
    args.output.parent.mkdir(exist_ok=True, parents=True)
    patches, stats = search(body, pos, params, args.jobs, args.exe)
    selected = select(patches, rng, args.neutral)
    rec = {
        "params": params,
        "parent": core.verify_ir(body),
        "workers": stats,
        "improvements": [
            [q.lo, q.hi, q.saved]
            for q in sorted(patches, key=lambda q: q.lo)
            if q.saved > 0
        ],
        "pack": [[q.lo, q.hi, q.saved] for q in selected],
    }
    if selected:
        new, selected = assemble_compatible(p, selected)
        rec["pack"] = [[q.lo, q.hi, q.saved] for q in selected]
        r = core.verify_ir(new)
        expected = rec["parent"]["score"] - sum(q.saved for q in selected)
        assert r["score"] <= expected, (r, expected)
        args.output.with_suffix(".ir").write_text(new)
        rec["winner"] = r
        if args.submit:
            rec["archive"] = archive.submit(
                new,
                parent,
                "windows",
                note + f". Combined {len(selected)} disjoint rewrites.",
                seconds=time.perf_counter() - t0,
            )
    rec["seconds"] = time.perf_counter() - t0
    args.output.with_suffix(".json").write_text(json.dumps(rec, indent=2) + "\n")
    print(
        json.dumps(
            {
                k: v
                for k, v in rec.items()
                if k not in ("workers", "improvements", "pack", "parent")
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    return rec


def cli():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--parent", type=Path, default=archive.SEED)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--exe", type=Path, default=WORK / "search")
    for k, d in [
        ("width", 12),
        ("stride", 1),
        ("offset", 0),
        ("budget", 4000),
        ("extra", 0),
        ("neutral", 0),
        ("scratch", 3),
        ("jitter", 0),
        ("seed", 721),
        ("jobs", 4),
        ("count", 0),
    ]:
        p.add_argument("--" + k, type=int, default=d)
    p.add_argument(
        "--policy",
        default="0,0,0,0",
        help=(
            "Comma-separated integers for active groups, eager finish, weight per "
            "thousand, staging, span, beam, guide, pressure, inner-pair flags, "
            "copy graph, flank, crossing limit, common outputs, outgoing tiers, "
            "speed, incoming tiers, spare slots, outgoing copies, incoming copies, "
            "spanning tier distance and exterior price increase. See README.md."
        ),
    )
    p.add_argument(
        "--paired-radius",
        type=int,
        default=0,
        help="Keep windows centered this close to an inner-index pair transition.",
    )
    p.add_argument("--submit", action="store_true")
    p.add_argument("--label")
    return p.parse_args()


if __name__ == "__main__":
    run(cli())
