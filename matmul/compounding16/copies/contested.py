"""Resolve storage conflicts between a shifted product and several input trees."""

from __future__ import annotations

import heapq
from collections import Counter, defaultdict
from itertools import count as serial
from random import Random

import numpy as np

from matmul.constructive16.panel_search.donors import UNIT, Library
from matmul.submissions.search_64431 import core

from .. import team
from ..relay import book, solve
from .displace import REGIONS, Timeline, options, region
from .transfer import parser, trial


def conflict(room, paths, mode=0):
    """Return one overloaded slot and all the paths contesting it."""
    by = defaultdict(list)
    for i, (_, _, _, cells) in enumerate(paths):
        for z, a, b in cells:
            by[z].append((a, 1, i))
            by[z].append((b, -1, i))
    candidate = None
    for z, events in by.items():
        prev = 0
        active = Counter()
        size = 0
        for t, step, i in sorted(events):
            if t > prev and size > 1:
                bad = room[prev:t, z] < size
                if bad.any():
                    if mode == 0:
                        return (prev + int(bad.argmax()), z), tuple(active)
                    if mode == 1:
                        return (t - 1 - int(bad[::-1].argmax()), z), tuple(active)
                    indices = np.flatnonzero(bad)
                    if candidate is None or len(indices) > candidate[0]:
                        candidate = (
                            len(indices),
                            (prev + int(indices[len(indices) // 2]), z),
                            tuple(active),
                        )
            active[i] += step
            if not active[i]:
                del active[i]
            size += step
            prev = t
    if candidate:
        return candidate[1:]


def route(
    room, av, req, prices, intervals, rng, stats, limit, pref, mode, allow, slack
):
    """Replan only one contested path per branch, with a bound on total read fees."""
    tiers = [np.flatnonzero(room[a:b].min(axis=0) > 0).tolist() for a, b in intervals]
    if not all(tiers):
        return
    av.refresh(room)
    raw = list(req)
    n_fixed = len(intervals)
    k = len(raw) + n_fixed
    cache = {}

    def plan(j, blocked, maxcost):
        code = j, blocked
        if code in cache:
            obj = cache[code]
            return obj if obj[0] <= maxcost else None
        if j < n_fixed:
            a, b = intervals[j]
            unavailable = {z for _, z in blocked}
            for z in tiers[j]:
                if z > maxcost:
                    break
                if z in unavailable:
                    continue
                entry = z, None, None, [(z, a, b)]
                cache[code] = entry
                return entry
            return
        stats["solves"] += 1
        r = raw[j - n_fixed]
        q, info = solve(
            room,
            req[r],
            r,
            maxcost,
            4,
            4,
            pref,
            rng.randrange(1 << 32),
            availability=av,
            blocked=blocked,
        )
        if q is None:
            return
        cells = q.intervals(req[r])
        entry = info["cost"], q, cells, team.reservations(cells)
        cache[code] = entry
        return entry

    budget = sum(prices) - int(not allow)
    blocks = (frozenset(),) * k
    paths = []
    total = 0
    for j in range(k):
        floor = 16 * min(len(raw), k - j - 1) + max(0, n_fixed - j - 1)
        cap = min(prices[j] + slack, budget - total - floor)
        q = plan(j, blocks[j], cap)
        if not q:
            return
        paths.append(q)
        total += q[0]
    stats["promising"] += 1
    order = serial()
    queue = [(total, next(order), tuple(paths), blocks)]
    seen = {blocks}
    for _ in range(limit):
        if not queue:
            return
        stats["nodes"] += 1
        cost, _, paths, blocks = heapq.heappop(queue)
        clash = conflict(room, paths, mode)
        if clash is None:
            return paths
        slot, affected = clash
        stats[f"overlap{len(affected)}"] += 1
        for j in affected:
            # A product occupies its complete interval. Blocking one instant
            # rules out the entire tier for that branch.
            ban = (intervals[j][0], slot[1]) if j < n_fixed else slot
            updated = blocks[:j] + (blocks[j] | {ban},) + blocks[j + 1 :]
            if updated in seen:
                continue
            seen.add(updated)
            paid = cost - paths[j][0]
            q = plan(j, updated[j], min(prices[j] + slack, budget - paid))
            if q is None:
                continue
            heapq.heappush(
                queue,
                (paid + q[0], next(order), paths[:j] + (q,) + paths[j + 1 :], updated),
            )
    stats["capped"] += int(bool(queue))


def nearby(c):
    """Snapshot the owner of each address in the first six tiers."""
    hints = np.full((2 * len(c.free), 36), -1, dtype=np.int32)
    for v, (a, b, _) in c.lives.items():
        addr = c.p.assignment[v] - 1
        if addr >= 36:
            continue
        hints[2 * a : 2 * b, addr] = c.owner[v] if c.owner[v] >= 0 else v
    return hints


def select(hints, line, rng, t, new, v, owners, kind, n):
    if not n:
        return []
    c = line.c
    points = (new, new - 1, 2 * t, 2 * t - 1)
    weights = Counter()
    for pos in points:
        for index, u in enumerate(hints[pos].tolist()):
            if u < 0 or u == v or u in owners:
                continue
            if u < 512:
                if kind in ("temps", "short"):
                    continue
            else:
                if kind == "raw" or c.lives[u][0] in line.moved:
                    continue
                if kind == "short" and c.lives[u][1] - c.lives[u][0] > 8:
                    continue
            weights[u] += 1 / (1 + index)
    if len(weights) < n:
        return []
    if kind == "mixed":
        return rng.sample(sorted(weights), n)
    return sorted(weights, key=lambda u: -(1 + rng.random() * 4) * weights[u])[:n]


def sweep(
    body,
    seed,
    direction="both",
    width=4,
    count=1200,
    neutral=0.2,
    pref=1,
    mode=0,
    limit=9,
    trials=4,
    where="all",
    span=80,
    blockers=1,
    kind="raw",
):
    rng = Random(seed)
    c = Library(body)
    before = core.assignment_score(c.p)
    line = Timeline(c)
    room = line.room
    offers = list(options(c, direction, width))
    if where != "all":
        positions = region(c, where, span)
        offers = [q for q in offers if q[0] in positions]
    rng.shuffle(offers)
    stats = Counter(offers=len(offers))
    targets = set()
    # Nearby original owners are hints only. The capacity test always uses
    # their latest reservations, including earlier changes in this sweep.
    hints = nearby(c)
    events = []
    for t, new in offers:
        if t in line.moved or new in targets:
            continue
        op = c.p.ops[t - 1]
        v = op.dest
        end = 2 * c.lives[v][1]
        owners = [c.owner[s] for s in op.src]
        companions = select(hints, line, rng, t, new, v, owners, kind, blockers)
        if len(companions) < blockers:
            continue
        owners.extend(u for u in companions if u < 512)
        fixed = [v] + [u for u in companions if u >= 512]
        intervals = [(new, end)] + [
            (2 * c.lives[u][0], 2 * c.lives[u][1]) for u in fixed[1:]
        ]
        stats["tested"] += 1
        req = {}
        for r in owners:
            book(room, c.cells[r], 1)
            req[r] = sorted(
                UNIT * (new if s == t else line.moved.get(s, 2 * s))
                for s, k in c.ports[r]
            )
        for u in fixed:
            a, b, w = c.lives[u]
            assert w == 1
            room[2 * a : 2 * b, c.z[u]] += 1
        prices = [c.z[u] for u in fixed] + [c.cost[r] for r in owners]
        paths = route(
            room,
            line.working,
            req,
            prices,
            intervals,
            rng,
            stats,
            limit,
            pref,
            mode,
            rng.random() < neutral,
            trials,
        )
        if paths:
            gain = sum(prices) - sum(q[0] for q in paths)
            targets.add(new)
            for u, (a, b), path in zip(
                fixed, intervals, paths[: len(fixed)], strict=True
            ):
                c.z[u] = path[0]
                room[a:b, c.z[u]] -= 1
            line.moved[t] = new
            for r, (price, plan, cells, _) in zip(
                owners, paths[len(fixed) :], strict=True
            ):
                c.cost[r] = price
                line.changed[r] = plan
                c.cells[r] = cells
            events.append((t, new, owners, fixed, gain))
            stats["gain"] += gain
            stats["better" if gain else "tied"] += 1
            if gain:
                print("gain", events[-1], stats["tested"], flush=True)
        else:
            for u in fixed:
                a, b, _ = c.lives[u]
                room[2 * a : 2 * b, c.z[u]] -= 1
        for r in owners:
            book(room, c.cells[r], -1)
        if count and stats["tested"] >= count:
            break
    assert room[:, 1:].min() >= 0
    out = line.emit() if line.moved else body
    score = core.assignment_score(core.parse_ir(out))
    assert score == before - stats["gain"]
    return out, score, dict(stats), events


def run(key, tag, seed, direction, **opts):
    desc = f"Plan shifted products jointly with their two inputs and {opts.get('blockers', 1)} nearby values."
    return trial(key, tag, seed, sweep, desc, direction=direction, **opts)


if __name__ == "__main__":
    p = parser(__doc__, 4, 1200, 9, 4)
    p.add_argument(
        "--direction", choices=["earlier", "later", "both", "end"], default="both"
    )
    p.add_argument("--where", choices=REGIONS, default="all")
    p.add_argument("--span", type=int, default=80)
    p.add_argument("--blockers", type=int, choices=(0, 1, 2, 3, 4), default=1)
    p.add_argument(
        "--kind", choices=["raw", "mixed", "temps", "short", "cheap"], default="raw"
    )
    run(**vars(p.parse_args()))
