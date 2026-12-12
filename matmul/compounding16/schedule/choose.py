"""Joint scheduling and interval coloring over a menu of compatible edits."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from random import Random
from time import perf_counter

import numpy as np
from ortools.sat.python import cp_model

from .edits import Price, Trace


def capacity_constraints(model, by_tier, available):
    """Issue only maximal interval cliques for each tier and time-varying free capacity."""
    total = 0
    for k, entries in by_tier.items():
        events = defaultdict(list)
        for v, s, e in entries:
            events[s].append(v)
            events[e].append(-v)
        active = {}
        last = 0
        # The possible set changes at an event. Between two events, use
        # the tightest capacity after removing the frozen occupants.
        for t in sorted(events):
            if active:
                n = int(available[k, last:t].min())
                if n < len(active):
                    if n == 1:
                        model.add_at_most_one(active.values())
                    else:
                        model.add(cp_model.LinearExpr.sum(list(active.values())) <= n)
                    total += 1
            for i in events[t]:
                if i < 0:
                    active.pop(-i)
                else:
                    active[i] = model.get_bool_var_from_proto_index(i - 1)
            last = t
    return total


@dataclass
class Config:
    clock_radius: int = 12
    max_per_op: int = 2
    tier_radius: int = 3
    price_tolerance: int = 1
    halo: int = 0
    seconds: float = 1.0
    cap_moves: int = 0
    codes: tuple = ("mul", "add", "copy", "tree")
    perturb: float = 0.3


class Planner:
    def __init__(self, body, rents):
        self.tr = Trace(body, rents)
        self.price = Price(self.tr)
        self.trees = list(self.tr.reassociate())

    def options(self, start, end, cfg, rng):
        tr = self.tr
        groups = defaultdict(list)
        if "tree" in cfg.codes:
            for x in self.trees:
                if x.right >= 2 * start and x.left <= 2 * end:
                    groups["tree", x.ops[0][0]].append(x)
        for x in tr.slides(cfg.clock_radius, start, end, cfg.codes):
            groups[x.op, x.ops[0][0]].append(x)
        ranked = []
        for g, changes in groups.items():
            ratings = [
                (self.price.gain(x) + rng.uniform(-cfg.perturb, cfg.perturb), x)
                for x in changes
            ]
            ratings.sort(key=lambda t: -t[0])
            selected = ratings[: cfg.max_per_op]
            for r, x in selected:
                ranked.append((r, x))
        if cfg.cap_moves > 0:
            ranked.sort(key=lambda t: -t[0])
            ranked = ranked[: cfg.cap_moves]
        return [x for r, x in ranked]

    def run(self, start, end, cfg, seed=1, target=-1, diverse=False):
        stamp = perf_counter()
        rng = Random(seed)
        tr, price = self.tr, self.price
        changes = self.options(start, end, cfg, rng)
        # Select flexible intervals. All endpoints changed by an edit must
        # participate. Optional neighbors let a released slot change hands.
        flex = {v for x in changes for v, s, e in x.spans}
        lo = max(0, 2 * start - 2 * cfg.halo)
        hi = min(tr.n * 2, 2 * end + 2 * cfg.halo)
        flex.update(
            v
            for v, (s, e) in enumerate(zip(tr.start, tr.end))
            if lo <= s <= hi or lo <= e <= hi
        )
        occ = np.zeros_like(tr.free)
        active = sorted(flex)
        np.add.at(occ, (tr.old[active], [tr.start[v] for v in active]), 1)
        np.add.at(occ, (tr.old[active], [tr.end[v] for v in active]), -1)
        available = tr.free + occ.cumsum(axis=1)
        blocked = np.pad(np.cumsum(available <= 0, axis=1), ((0, 0), (1, 0)))
        variants = {}
        old = price.old

        def places(v, s, e):
            key = v, s, e
            if key in variants:
                return variants[key]
            w, z = tr.uses[v], old[v]
            best = price.rate(s, e, w)
            accepted = []
            for k in range(
                max(1, z - cfg.tier_radius), min(tr.max_tier, z + cfg.tier_radius) + 1
            ):
                if blocked[k, e] != blocked[k, s]:
                    continue
                penalty = w * k + price.prefix[k][e] - price.prefix[k][s] - best
                if k == z or penalty <= cfg.price_tolerance:
                    accepted.append(k)
            variants[key] = accepted
            return accepted

        legal = [x for x in changes if all(places(*seg) for seg in x.spans)]
        model = cp_model.CpModel()
        moves = []
        spans = defaultdict(list)
        locks = defaultdict(list)
        for x in legal:
            choice = model.new_bool_var("")
            moves.append(choice)
            for seg in x.spans:
                spans[seg].append(choice)
            for val in set(x.locks):
                locks[val].append(choice)
        for vals in locks.values():
            if len(vals) > 1:
                model.add_at_most_one(vals)
        group = defaultdict(list)
        lookup = []
        bill = []
        slots = defaultdict(list)
        for v in active:
            spans[v, tr.start[v], tr.end[v]] = []
        for (v, s, e), links in spans.items():
            ys = []
            for k in places(v, s, e):
                y = model.new_bool_var("")
                ys.append(y)
                group[v].append(y)
                slots[k].append((y.index + 1, s, e))
                lookup.append((v, k, y))
                bill.append((k - old[v]) * tr.uses[v])
            if links:
                model.add(cp_model.LinearExpr.sum(ys) == cp_model.LinearExpr.sum(links))
        for ys in group.values():
            model.add_exactly_one(ys)
        rows = capacity_constraints(model, slots, available)
        payment = cp_model.LinearExpr.weighted_sum([x[2] for x in lookup], bill)
        model.add(payment <= target)
        if diverse:
            model.add(cp_model.LinearExpr.sum(moves) >= 1)
            model.minimize(
                5000 * payment
                - cp_model.LinearExpr.weighted_sum(
                    moves, [rng.randrange(1, 10) for _ in moves]
                )
            )
        else:
            model.minimize(payment)
        solver = cp_model.CpSolver()
        solver.parameters.num_search_workers = 1
        solver.parameters.linearization_level = 2
        solver.parameters.symmetry_level = 0
        solver.parameters.cp_model_probing_level = 0
        solver.parameters.random_seed = seed
        solver.parameters.max_time_in_seconds = cfg.seconds
        setup = perf_counter() - stamp
        status = solver.solve(model)
        state = solver.status_name(status)
        result = {
            "start": start,
            "end": end,
            "seed": seed,
            "values": len(active),
            "moves": len(changes),
            "legal": len(legal),
            "slots": len(lookup),
            "rows": rows,
            "status": state,
            "setup": round(setup, 4),
            "solver": round(solver.wall_time, 4),
        }
        if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            tiers = tr.old.copy()
            for v, k, y in lookup:
                if solver.boolean_value(y):
                    tiers[v] = k
            chosen = [x for x, y in zip(legal, moves) if solver.boolean_value(y)]
            score = tr.score + solver.value(payment)
            result.update(
                score=score,
                retier=int((tiers != tr.old).sum()),
                chosen=Counter(x.op for x in chosen),
            )
            if chosen:
                return result, (chosen, tiers)
        return result, None
