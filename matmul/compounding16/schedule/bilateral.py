"""Pack simultaneous index swaps by keeping either the leading or trailing tiers of each pair."""

from __future__ import annotations

import argparse
import json
from bisect import bisect_right
from collections import defaultdict
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from random import Random
from time import perf_counter

import numpy as np
from ortools.sat.python import cp_model

from matmul.compounding16 import archive
from matmul.submissions.search_64431 import core

from .groups import WORK, Exchange, Frame, U


@dataclass(frozen=True)
class Pair:
    x: int
    y: int
    keep: int
    flip: int


def alternatives(ex, q):
    f = ex.frame
    for x, y in q.pairs:
        if x > y:
            x, y = y, x
        k, h = f.old[x], f.old[y]
        if k == h:
            continue
        nx = bisect_right(ex.times[x], q.cut)
        ny = bisect_right(ex.times[y], q.cut)
        wx, wy = f.base[x][2], f.base[y][2]
        keep = (wx - nx - wy + ny) * (k - h)
        flip = (nx - ny) * (k - h)
        yield Pair(x, y, keep, flip)


def capacity(f, model, events):
    # Between consecutive endpoint changes the transfer is constant, while
    # the original schedule may still vary. Use its tightest residual slot.
    occ = np.zeros((f.K + 1, len(f.p.ops) + 3), dtype=np.int32)
    for k, (s, e, w) in zip(f.old, f.base):
        occ[k, s // U] += 1
        occ[k, e // U] -= 1
    occ = occ.cumsum(axis=1)
    rows = 0
    for k, ev in events.items():
        prev = 0
        points = sorted(ev)
        for t, r in zip(points, points[1:] + [len(f.p.ops) + 2]):
            low = -int(np.min(occ[k, t:r]))
            high = 2 * k - 1 - int(np.max(occ[k, t:r]))
            new = model.new_int_var(low, high, "") if t != points[-1] else 0
            model.add(new == prev + cp_model.LinearExpr.sum(ev[t]))
            rows += 1
            prev = new
    return rows


def solve(ex, a):
    f = ex.frame
    rng = Random(a.seed)
    offers = []
    for q in ex.enumerate(a.axes):
        options = tuple(alternatives(ex, q))
        earnings = sum(max(o.keep, o.flip) for o in options)
        if earnings >= a.threshold:
            offers.append((q, options, earnings))
    rng.shuffle(offers)
    if a.rank == "price":
        offers.sort(key=lambda t: -t[0].gain)
    if a.rank == "direct":
        offers.sort(key=lambda t: -t[0].direct)
    if a.rank == "max":
        offers.sort(key=lambda t: -t[2])
    if a.limit and len(offers) > a.limit:
        head = a.limit // 2
        offers = offers[:head] + rng.sample(offers[head:], a.limit - head)
    model = cp_model.CpModel()
    taken = []
    locks = defaultdict(list)
    by = defaultdict(list)
    for q, options, _ in offers:
        sel = model.new_bool_var("")
        taken.append(sel)
        for v in q.locks:
            locks[v].append(sel)
        for item in options:
            by[item].append(sel)
    for bucket in {tuple(g) for g in locks.values() if len(g) > 1}:
        model.add_at_most_one(bucket)
    events = defaultdict(lambda: defaultdict(list))
    rewards = []
    flipped = []

    def flow(t0, t1, surplus, deficit, z):
        if t0 == t1:
            return
        if t0 > t1:
            t0, t1, deficit, surplus = t1, t0, surplus, deficit
        t0 //= U
        t1 //= U
        events[surplus][t0].append(-z)
        events[surplus][t1].append(z)
        events[deficit][t0].append(z)
        events[deficit][t1].append(-z)

    for o, selectors in by.items():
        x, y = o.x, o.y
        sx, ex_, _ = f.base[x]
        sy, ey, _ = f.base[y]
        k, h = f.old[x], f.old[y]
        keep = model.new_bool_var("")
        flip = model.new_bool_var("")
        model.add(keep + flip == cp_model.LinearExpr.sum(selectors))
        rewards.extend([o.keep * keep, o.flip * flip])
        flipped.append((o, flip))
        # An exchange of trailing consumers at the original tiers modifies
        # only the gap between last reads. Swapping the tiers as well
        # instead modifies only the gap between the two definitions.
        flow(ex_, ey, h, k, keep)
        flow(sx, sy, k, h, flip)
    rows = capacity(f, model, events)
    saving = cp_model.LinearExpr.sum(rewards)
    model.add(saving >= a.minimum)
    if a.nonempty:
        model.add(cp_model.LinearExpr.sum(taken) > 0)
    bonus = [rng.randrange(1, 10) for _ in taken]
    model.maximize(
        (sum(bonus) + 1) * saving + cp_model.LinearExpr.weighted_sum(taken, bonus)
    )
    stats = dict(
        offers=len(offers),
        pairs=len(by),
        rows=rows,
        positive=sum(t[2] > 0 for t in offers),
    )
    print("screen", dict(ex.counts), "selection", stats, flush=True)
    solver = cp_model.CpSolver()
    solver.parameters.num_search_workers = 1
    solver.parameters.random_seed = a.seed
    solver.parameters.symmetry_level = 0
    solver.parameters.linearization_level = 1
    solver.parameters.max_time_in_seconds = a.seconds
    st = solver.solve(model)
    stats.update(status=solver.status_name(st), wall=round(solver.wall_time, 3))
    if st not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return stats, None
    chosen = [q for (q, _, _), v in zip(offers, taken) if solver.boolean_value(v)]
    tiers = f.old.copy()
    changes = []
    for o, v in flipped:
        if solver.boolean_value(v):
            x, y = o.x, o.y
            tiers[x], tiers[y] = tiers[y], tiers[x]
            changes.append((x, y))
    stats.update(
        chosen=[q.brief() for q in chosen],
        changes=changes,
        expected=f.score - solver.value(saving),
    )
    if not chosen:
        return stats, None
    result = ex.build(chosen, tiers)
    assert core.assignment_score(result) == stats["expected"]
    return stats, core.emit(result)


def run(a):
    t0 = perf_counter()
    body = archive.fetch(a.parent)
    f = Frame(body.decode(), a.rents)
    ex = Exchange(f)
    stats, ir = solve(ex, a)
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
            note = f"Exchange {len(stats['chosen'])} index pairs across suffixes, choosing whether to preserve the earlier or later placement of each crossing pair. Changed {len(stats['changes'])} tier pairs."
            report["result"] = archive.submit(
                ir, a.parent, "schedule", note, seconds=perf_counter() - t0
            )
        else:
            report["result"] = core.verify_ir(ir)
        assert report["result"]["score"] == stats["expected"]
        print(report["result"], flush=True)
    report["elapsed"] = round(perf_counter() - t0, 3)
    (WORK / (a.tag + ".json")).write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tag")
    p.add_argument("parent")
    p.add_argument(
        "--rents",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "seeds/best_62036.rents",
    )
    p.add_argument("--axes", default="rck")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--threshold", type=int, default=0)
    p.add_argument(
        "--rank", choices=["price", "direct", "max", "random"], default="random"
    )
    p.add_argument("--minimum", type=int, default=0)
    p.add_argument("--seed", type=int, default=35)
    p.add_argument("--seconds", type=int, default=80)
    p.add_argument("--archive", action="store_true")
    p.add_argument("--nonempty", action="store_true")
    run(p.parse_args())
