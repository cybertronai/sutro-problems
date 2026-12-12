"""Pack exchanges of complete output updates with a sparse CP-SAT interval model."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from random import Random
from time import perf_counter

import numpy as np
from ortools.sat.python import cp_model

from matmul.compounding16 import archive
from matmul.submissions.search_64431 import core

from .blocks import Blocks
from .wide import WORK, Frame, U


class Slots:
    """Charge only changes relative to the parent at each cut."""

    def __init__(self, f, model):
        self.model = model
        self.f = f
        occ = np.zeros((f.K + 1, len(f.p.ops) + 3), dtype=np.int32)
        for k, (s, e, w) in zip(f.old, f.base):
            occ[k, s // U] += 1
            occ[k, e // U] -= 1
        self.occ = occ.cumsum(axis=1)
        self.events = defaultdict(lambda: defaultdict(Counter))
        self.variables = {}

    def delta(self, y, v, after=None, k=None):
        self.variables[y.index] = y

        def change(tier, seg, amount):
            s, e, _ = seg
            self.events[tier][s][y.index] += amount
            self.events[tier][e][y.index] -= amount

        change(self.f.old[v], self.f.base[v], -1)
        if after is not None:
            change(k, after, 1)

    def capacity(self):
        rows = terms = 0
        for k, events in self.events.items():
            active = Counter()
            points = sorted(events)
            masks = {}

            def add():
                nonlocal rows, terms
                for indices, rhs in masks.items():
                    ids, weights = zip(*indices)
                    expr = cp_model.LinearExpr.weighted_sum(
                        [self.variables[i] for i in ids], list(weights)
                    )
                    self.model.add(expr <= rhs)
                    rows += 1
                    terms += len(ids)

            for t, r in zip(points, points[1:]):
                for i, z in events[t].items():
                    active[i] += z
                    if not active[i]:
                        del active[i]
                if not active:
                    continue
                free = 2 * k - 1 - int(np.max(self.occ[k, t // U : (r + U - 1) // U]))
                if sum(z for z in active.values() if z > 0) <= free:
                    continue
                signature = tuple(sorted(active.items()))
                masks[signature] = min(free, masks.get(signature, free))
            add()
        return rows, terms


def select(ex, a):
    opts = []
    rng = Random(a.seed)
    for q in ex.trades(a.min_terms, a.max_terms, a.axes, a.span, a.rules, a.maxmoves):
        if q.gain + 1e-8 < -a.slack:
            continue
        if a.direct is not None and q.direct < a.direct:
            continue
        opts.append(q)
    rng.shuffle(opts)
    if a.rank == "price":
        opts.sort(key=lambda q: -round(q.gain, 6))
    elif a.rank == "mixed":
        opts.sort(key=lambda q: -round(q.gain * 0.25 + q.direct, 6))
    elif a.rank == "small":
        opts.sort(key=lambda q: (len(q.added), -q.gain))
    elif a.rank == "density":
        opts.sort(key=lambda q: -q.gain / len(q.removed))
    if a.limit and len(opts) > a.limit:
        n = a.limit // 2
        opts = opts[:n] + rng.sample(opts[n:], a.limit - n)
    print(
        "screen",
        dict(ex.counts),
        "kept",
        len(opts),
        "top",
        [q.brief() for q in opts[:2]],
        flush=True,
    )
    return opts


def solve(ex, opts, a):
    f = ex.f
    model = cp_model.CpModel()
    slots = Slots(f, model)
    rng = Random(a.seed)
    taken = []
    locks = defaultdict(list)
    by = defaultdict(list)
    decisions = []
    charge = []
    changed = set()
    original = defaultdict(list)
    for q in opts:
        sel = model.new_bool_var("")
        taken.append(sel)
        for v in q.locks:
            locks[v].append(sel)
        for v in q.removed:
            changed.add(v)
            original[v].append(sel)
            if v in q.added:
                by[v, q.added[v]].append(sel)
            else:
                slots.delta(sel, v)
                charge.append(f.old[v] * f.base[v][2] * sel)
    for conflict in {tuple(g) for g in locks.values() if len(g) >= 2}:
        model.add_at_most_one(conflict)

    def admit(v, span, width):
        s, e, w = span
        lo = (s + U - 1) // U
        hi = (e + U - 1) // U
        target = f.price(*span) + a.tolerance + 1e-7
        old = f.old[v]
        for k in range(max(1, old - width), min(f.K, old + width) + 1):
            if k == old and span == f.base[v]:
                continue
            if (k != old or a.prune) and f.rent[hi, k] - f.rent[lo, k] + k * w > target:
                continue
            y = model.new_bool_var("")
            decisions.append((y, v, k))
            slots.delta(y, v, span, k)
            charge.append((f.old[v] * f.base[v][2] - k * w) * y)
            yield y

    for (v, span), choices in by.items():
        ys = list(admit(v, span, a.radius))
        model.add(cp_model.LinearExpr.sum(ys) == cp_model.LinearExpr.sum(choices))
    if a.expand:
        used = set(changed)
        if a.near:
            for v in changed:
                for t in f.base[v][:2]:
                    j = 511 + t // U
                    used.update(range(max(512, j - a.near), min(f.n, j + a.near + 1)))
        for v in sorted(used):
            ys = list(admit(v, f.base[v], a.expand))
            if ys:
                model.add_at_most_one(ys + original[v])
    rows, terms = slots.capacity()
    total = cp_model.LinearExpr.sum(charge)
    model.add(total >= a.minimum)
    if a.nonempty:
        model.add(cp_model.LinearExpr.sum(taken) > 0)
    bonus = [rng.randrange(1, 10) + a.retime * len(q.moved) for q in opts]
    factor = 1 if a.diversify else sum(bonus) + 1
    model.maximize(factor * total + cp_model.LinearExpr.weighted_sum(taken, bonus))
    stats = dict(
        offers=len(opts),
        intervals=len(by),
        columns=len(decisions),
        rows=rows,
        terms=terms,
    )
    print("pack", stats, flush=True)
    s = cp_model.CpSolver()
    s.parameters.num_search_workers = 1
    s.parameters.max_time_in_seconds = a.seconds
    s.parameters.random_seed = a.seed
    s.parameters.symmetry_level = 0
    s.parameters.cp_model_probing_level = 0
    s.parameters.linearization_level = a.linearize
    s.parameters.max_presolve_iterations = a.presolve
    status = s.solve(model)
    stats.update(status=s.status_name(status), wall=round(s.wall_time, 3))
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return stats, None
    selected = [q for y, q in zip(taken, opts) if s.boolean_value(y)]
    z = f.old.copy()
    for y, v, k in decisions:
        if s.boolean_value(y):
            z[v] = k
    stats.update(
        chosen=[q.brief() for q in selected],
        retier=sum(a != b for a, b in zip(z, f.old)),
        expected=f.score - s.value(total),
    )
    if not selected and not stats["retier"]:
        return stats, None
    out = ex.build(selected, z)
    actual = core.assignment_score(out)
    assert actual == stats["expected"], (actual, stats)
    return stats, core.emit(out)


def run(a):
    t0 = perf_counter()
    body = archive.fetch(a.parent)
    f = Frame(body.decode(), a.rents)
    ex = Blocks(f)
    opts = select(ex, a)
    stats, ir = solve(ex, opts, a)
    report = dict(
        options=vars(a) | {"rents": str(a.rents)},
        parent=sha256(body).hexdigest(),
        score=f.score,
        counts=ex.counts,
        stats=stats,
    )
    print(
        "outcome",
        stats["status"],
        "selected",
        len(stats.get("chosen", [])),
        "score",
        stats.get("expected"),
        flush=True,
    )
    if ir:
        (WORK / (a.tag + ".ir")).write_text(ir)
        if a.archive:
            n = sum(q[2].bit_count() for q in stats["chosen"])
            moves = sum(q[3] for q in stats["chosen"])
            note = f"Exchange {len(stats['chosen'])} pairs of output updates covering {2 * n} products. Retime {moves} copies and reassign {stats['retier']} values."
            report["result"] = archive.submit(
                ir, a.parent, "schedule", note, seconds=perf_counter() - t0
            )
        else:
            report["result"] = core.verify_ir(ir)
        assert report["result"]["score"] == stats["expected"]
        print(report["result"], flush=True)
    report["elapsed"] = round(perf_counter() - t0, 3)
    (WORK / (a.tag + ".json")).write_text(json.dumps(report, indent=2) + "\n")
    return report


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tag")
    p.add_argument("parent")
    p.add_argument("rents", type=Path)
    p.add_argument("--axes", default="rc")
    p.add_argument("--rules", default="edar")
    p.add_argument("--min-terms", type=int, default=1)
    p.add_argument("--max-terms", type=int, default=3)
    p.add_argument("--span", type=int, default=500)
    p.add_argument("--maxmoves", type=int, default=8)
    p.add_argument("--limit", type=int, default=500)
    p.add_argument("--slack", type=float, default=0)
    p.add_argument("--direct", type=float, default=None)
    p.add_argument("--tolerance", type=float, default=0)
    p.add_argument(
        "--rank",
        choices=["price", "mixed", "density", "small", "random"],
        default="price",
    )
    p.add_argument("--minimum", type=int, default=0)
    p.add_argument("--seed", type=int, default=35)
    p.add_argument("--seconds", type=int, default=40)
    p.add_argument("--radius", type=int, default=5)
    p.add_argument("--expand", type=int, default=0)
    p.add_argument("--near", type=int, default=0)
    p.add_argument("--presolve", type=int, default=3)
    p.add_argument("--linearize", type=int, default=2)
    p.add_argument("--archive", action="store_true")
    p.add_argument("--prune", action="store_true")
    p.add_argument("--nonempty", action="store_true")
    p.add_argument("--retime", type=int, default=0)
    p.add_argument("--diversify", action="store_true")
    return p


if __name__ == "__main__":
    run(parser().parse_args())
