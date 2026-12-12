"""Relocate one product across arithmetic and copy events, then replan both inputs."""

from __future__ import annotations

from collections import Counter
from random import Random
from types import SimpleNamespace

import numpy as np

from matmul.constructive16.panel_search.donors import UNIT, Library
from matmul.submissions.search_64431 import core

from .. import team
from ..relay import Availability, book
from .relay_pairs import rank_slots
from .transfer import parser, trial


def options(c, direction, width):
    """Use even ticks for original events and odd ticks for possible new positions."""
    for t, op in enumerate(c.p.ops, 1):
        if op.code != "mul":
            continue
        end = 2 * c.lives[op.dest][1]
        if direction == "end":
            if end - 1 > 2 * t + 1:
                yield t, end - 1
            continue
        if direction in ("earlier", "both"):
            for delta in range(3, 2 * width + 2, 2):
                new = 2 * t - delta
                if new < 1:
                    break
                yield t, new
        if direction in ("later", "both"):
            for delta in range(3, 2 * width + 2, 2):
                new = 2 * t + delta
                if new >= end:
                    break
                yield t, new


COUPLED = ("tight", "slide", "stretch", "split")


def coupled(c, direction, width):
    """Offer one product and its consuming addition in a pair of earlier or later slots."""
    for t, op in enumerate(c.p.ops, 1):
        if op.code != "mul":
            continue
        u = c.lives[op.dest][1]
        q = c.p.ops[u - 1]
        assert q.code == "add" and op.dest in q.src
        other = next(v for v in q.src if v != op.dest)
        lo = 3 * c.lives[other][0]
        hi = 3 * c.lives[q.dest][1]
        for offset in range(-width, width + 1):
            end = 3 * (u + offset) - 1
            if direction == "split":
                start = 3 * (t + offset) - 1
                end = 3 * u
            elif direction == "slide":
                start = 3 * t
            elif direction == "tight":
                start = end - 1
            elif direction == "stretch":
                start = 3 * (t + offset) - 2
            else:
                raise ValueError(direction)
            if not (0 < start < end < hi and end > lo):
                continue
            if abs(end - 3 * u) < 3 and abs(start - 3 * t) < 3 and u > t + 1:
                continue
            yield t, start, (u, end, other, q.dest)


class Timeline:
    """Keep immutable IDs for read ports while rearranging their physical order."""

    def __init__(self, c, step=2):
        self.c = c
        self.step = step
        self.room = np.repeat(c.free.astype(np.int16), step, axis=0)
        self.base = Availability(self.room)
        self.working = Availability(self.room)
        self.moved = {}
        self.changed = {}
        c.cells = [
            [(step * a, step * b, z, w) for a, b, z, w in cells] for cells in c.cells
        ]

    def attempt(
        self,
        t,
        new,
        rng,
        stats,
        limit,
        trials,
        allow,
        pref,
        mode,
        loss,
        extra=None,
        spend=0,
    ):
        c, room, step = self.c, self.room, self.step
        op = c.p.ops[t - 1]
        v = op.dest
        if extra is None:
            segments = [(v, new, c.lives[v][1] * step)]
        else:
            _u, end, other, q = extra
            segments = [
                (v, new, end),
                (other, step * c.lives[other][0], end),
                (q, end, step * c.lives[q][1]),
            ]
        prior = []
        for dest, a, b in segments:
            start, stop, w = c.lives[dest]
            assert w == 1 and 0 < a < b
            prior.append((dest, step * start, step * stop))
        old = sum(c.z[dest] for dest, _, _ in prior)
        raws = tuple(c.owner[u] for u in op.src)
        assert len(set(raws)) == 2 and min(raws) >= 0
        i, j = raws

        def stamp(port):
            s = port[0]
            return new if s == t else self.moved.get(s, step * s)

        ports = {r: sorted(c.ports[r], key=stamp) for r in raws}
        req = {r: [stamp(port) * UNIT for port in ports[r]] for r in raws}
        trial = SimpleNamespace(cost={r: c.cost[r] for r in raws}, requests=req)
        for r in raws:
            book(room, c.cells[r], 1)
        for dest, a, b in prior:
            room[a:b, c.z[dest]] += 1
        if extra is None:
            tiers = np.flatnonzero(room[new : segments[0][2]].min(axis=0) > 0).tolist()
            choices = [(z, (z,)) for z in tiers[:trials]]
        else:
            choices = rank_slots(room, segments, trials)
        best = None
        for charge, tiers in choices:
            if charge > old + loss:
                break
            stats["placements"] += 1
            for (_, a, b), z in zip(segments, tiers, strict=True):
                room[a:b, z] -= 1
            if extra is None and charge == old and new > step * t:
                av = self.base
                av.release(
                    team.reservations(c.cells[i])
                    + team.reservations(c.cells[j])
                    + [(old, step * t, new)]
                )
            else:
                av = self.working
                av.refresh(room)
            trial.cost[i] = c.cost[i] + old - charge + spend
            result = team.route(
                room,
                trial,
                raws,
                stats,
                limit,
                pref,
                mode,
                rng,
                neutral=(allow or spend > 0) and not best,
                availability=av,
            )
            for (_, a, b), z in zip(segments, tiers, strict=True):
                room[a:b, z] += 1
            if not result:
                continue
            gain = sum(trial.cost.values()) - sum(item[0] for item in result) - spend
            best = (gain, tiers, result)
            if gain > 0:
                break
        if best:
            gain, tiers, result = best
            for (dest, a, b), z in zip(segments, tiers, strict=True):
                room[a:b, z] -= 1
                c.z[dest] = z
            self.moved[t] = new
            if extra is not None:
                self.moved[extra[0]] = extra[1]
            for r, (price, plan, cells, _) in zip(raws, result, strict=True):
                c.cost[r] = price
                self.changed[r] = plan
                c.cells[r] = cells
                book(room, cells, -1)
            if extra is None:
                self.base.refresh(room)
            return gain
        for dest, a, b in prior:
            room[a:b, c.z[dest]] -= 1
        for r in raws:
            book(room, c.cells[r], -1)
        return None

    def emit(self):
        c = self.c
        z = dict(enumerate(c.z))
        ops = []
        args = {}
        for r, plan in self.changed.items():
            aliases = [r]
            z[r] = plan.tiers[0]
            for t, p, k in zip(
                plan.births[1:], plan.parent, plan.tiers[1:], strict=True
            ):
                v = len(z)
                z[v] = k
                ops.append((t, core.Op(v, "copy", (aliases[p],))))
                aliases.append(v)
            ports = sorted(
                c.ports[r], key=lambda q: self.moved.get(q[0], self.step * q[0])
            )
            for port, i in zip(ports, plan.edges, strict=True):
                args[port] = aliases[i]
        for t, op in enumerate(c.p.ops, 1):
            if op.code == "copy" and c.owner[op.dest] in self.changed:
                continue
            src = tuple(args.get((t, k), v) for k, v in enumerate(op.src))
            ops.append(
                (
                    self.moved.get(t, self.step * t) * UNIT,
                    core.Op(op.dest, op.code, src),
                )
            )
        assert len({stamp for stamp, _ in ops}) == len(ops)
        p = core.Program(c.p.inputs, [op for _, op in sorted(ops)], c.p.outputs, {})
        p.assignment = core.color_tiers(p, z)
        return core.emit(p)


REGIONS = ("all", "prefix", "suffix", "edges", "joints", "first", "last")


def region(c, where, span):
    """Select search neighborhoods by product rank or position within an input tree."""
    if where in ("first", "last"):
        edge = 0 if where == "first" else -1
        return {ports[edge][0] for ports in c.ports}
    products = [t for t, op in enumerate(c.p.ops, 1) if op.code == "mul"]
    ends = [0, len(products)]
    if where == "prefix":
        ends = ends[:1]
    if where == "suffix":
        ends = ends[1:]
    if where == "joints":
        ends.extend((640, 1280, 2048, 2816, 3456))
    return {t for point in ends for t in products[max(0, point - span) : point + span]}


def sweep(
    body,
    seed,
    direction="both",
    width=4,
    count=1200,
    neutral=0.2,
    pref=1,
    mode=0,
    limit=4,
    trials=1,
    loss=2,
    where="all",
    span=80,
    spend=0,
):
    rng = Random(seed)
    c = Library(body)
    before = core.assignment_score(c.p)
    if direction in COUPLED:
        line = Timeline(c, 3)
        offers = list(coupled(c, direction, width))
    else:
        line = Timeline(c)
        offers = [(t, new, None) for t, new in options(c, direction, width)]
    if where != "all":
        positions = region(c, where, span)
        offers = [q for q in offers if q[0] in positions]
    rng.shuffle(offers)
    stats = Counter(offers=len(offers))
    targets = set()
    events = []
    locked = set()
    for t, new, extra in offers:
        if t in line.moved or new in targets:
            continue
        ids = {c.p.ops[t - 1].dest}
        if extra is not None:
            if extra[1] in targets:
                continue
            ids.update(extra[2:])
        if ids & locked:
            continue
        stats["tested"] += 1
        budget = int(spend > 0 and rng.random() < 0.05)
        gain = line.attempt(
            t,
            new,
            rng,
            stats,
            limit,
            trials,
            rng.random() < neutral,
            pref,
            mode,
            loss,
            extra,
            budget,
        )
        if gain is not None:
            targets.add(new)
            locked.update(ids)
            if extra is not None:
                targets.add(extra[1])
            events.append((t, new, extra, gain))
            stats["gain"] += gain
            stats["better" if gain > 0 else "worse" if gain < 0 else "tied"] += 1
            if gain < 0:
                spend += gain
            if gain:
                print("gain", events[-1], stats["tested"], flush=True)
        if count and stats["tested"] >= count:
            break
    assert line.room[:, 1:].min() >= 0
    out = line.emit() if line.moved else body
    score = core.assignment_score(core.parse_ir(out))
    assert score == before - stats["gain"]
    return out, score, dict(stats), events


def run(key, tag, seed, direction, **opts):
    subject = (
        "products and their consuming sums" if direction in COUPLED else "products"
    )
    desc = f"Relocate {subject} across other operations and replan both inputs."
    return trial(key, tag, seed, sweep, desc, direction=direction, **opts)


if __name__ == "__main__":
    p = parser(__doc__, 4, 1200, 4, 1)
    p.add_argument(
        "--direction",
        choices=["earlier", "later", "both", "end", *COUPLED],
        default="both",
    )
    p.add_argument("--loss", type=int, default=2)
    p.add_argument("--where", choices=REGIONS, default="all")
    p.add_argument("--span", type=int, default=80)
    p.add_argument("--spend", type=int, default=0)
    run(**vars(p.parse_args()))
