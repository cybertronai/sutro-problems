"""Small independent checks for demand cover, pricing, and allocation."""

import tempfile
import unittest
from functools import lru_cache
from itertools import pairwise, product
from pathlib import Path

import numpy as np

from matmul.compounding16.schedule.groups import symbol_table
from matmul.constructive16.panel_search.donors import UNIT, Library, Plan
from matmul.submissions.search_64431 import core

from . import displace, quadroute, relay_pairs, trees
from .assignment import Panels
from .columns import Columns, Pool
from .cycles import CycleFrame
from .delayed import LateFrame
from .direct import feasible, sweep
from .flow import Flow, assemble, pieces
from .intervals import solve_grid
from .menus import BASE, RENTS, WORK, edits, load_rent
from .oracle import optimize
from .pack import Pack
from .pairs import MatchFrame
from .project import project
from .replay import FOLD, check
from .routes import recover
from .slide import SlideFrame
from .staged import solve
from .tiercols import TierColumns


def enumerate_grid(times, slots, rent):
    """Exhaustively try partitions, direct or staged singletons and all tiers."""

    @lru_cache(None)
    def minimum(i, j, root=False):
        best = float("inf")
        birth = 0 if root else slots[i] + 1
        for opt in range(1 << (j - i - 1)):
            bounds = (
                [i] + [v for v in range(i + 1, j) if (opt >> (v - i - 1)) & 1] + [j]
            )
            n = len(bounds) - 1
            for direct in range(1 << n):
                cost = 0
                end = 0
                for pos, (a, b) in enumerate(pairwise(bounds)):
                    if (direct >> pos) & 1:
                        if b - a > 1:
                            break
                        end = times[a]
                    else:
                        if n == 1 and not root:
                            break
                        cost += minimum(a, b)
                        end = slots[a] + 1
                else:
                    for k in range(1, rent.shape[1]):
                        best = min(best, cost + n * k + rent[end, k] - rent[birth, k])
        return best

    return minimum(0, len(times), True)


def timed_brute(times, slots, rent):
    """Try every next read or child commitment until each contiguous block is filled."""

    @lru_cache(None)
    def at(i, j, birth):
        def prefix(k, cost):
            for h in range(k + 1, j + 1):
                choices = [(times[k], 0)] if h == k + 1 else []
                choices.extend((s, at(k, h, s)) for s in slots[k] if s > birth)
                for t, p in choices:
                    prior = cost + z + p
                    if h == j:
                        yield prior + rent[t, z] - rent[birth, z]
                    else:
                        yield from prefix(h, prior)

        best = float("inf")
        for z in range(1, rent.shape[1]):
            best = min(best, min(prefix(i, 0)))
        return best

    return at(0, len(times), 0)


class CopyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c = Library(BASE.read_text())
        cls.r = load_rent(cls.c, RENTS)

    def test_nodes(self):
        for raw, plan in enumerate(self.c.plans):
            req = self.c.requests[raw]
            self.assertEqual(assemble(pieces(plan, req), req), plan)
            cells = [(a, b, z) for a, b, z, w in self.c.cells[raw]]
            paid = [(t, z) for a, d, z in pieces(plan, req) for t in d]
            got = recover(cells, paid, req)
            self.assertEqual(got.births, plan.births)
            self.assertEqual(got.tiers, plan.tiers)
        with self.assertRaises(ValueError):
            assemble([(0, (2,), 1), (1, (2,), 1)], [2])

    def test_edits(self):
        for raw in range(0, 512, 37):
            req = self.c.requests[raw]
            for _, plan in edits(raw, self.c.plans[raw], req, "rtsbh"):
                q = assemble(pieces(plan, req), req)
                self.assertEqual(sorted(plan.intervals(req)), sorted(q.intervals(req)))

    def test_routing(self):
        routes = trees.alternatives(self.c)
        self.assertTrue(routes)
        for v, ends in routes.items():
            a, b, w = self.c.lives[v]
            self.assertEqual(w, 1)
            self.assertIn(b, ends)
            self.assertGreater(min(ends), a)

    def test_dp_cost_and_witness(self):
        rng = np.random.default_rng(152)
        times = np.array([[3, 6, 9, 13], [2, 4, 8, 11], [1, 2, 3, 4]])
        low = np.column_stack([np.zeros(len(times), dtype=int), times[:, :-1]])
        for _ in range(8):
            slots = rng.integers(low, times)
            rent = rng.integers(0, 5, size=(14, 5)).cumsum(0)
            rent = rent - rent[0]
            for i, (cost, plan) in enumerate(solve_grid(times, slots, rent)):
                self.assertEqual(cost, enumerate_grid(times[i], slots[i], rent))
                witness = sum(
                    k * w
                    + rent[(b + UNIT - 1) // UNIT, k]
                    - rent[(a + UNIT - 1) // UNIT, k]
                    for a, b, k, w in plan.intervals(times[i] * UNIT)
                )
                self.assertEqual(cost, witness)

    def test_timing(self):
        rng = np.random.default_rng(283)
        times = np.array([[4, 8, 12]])
        slots = np.array([[[0, 1, 2], [5, 6, 7], [9, 10, 11]]])
        for _ in range(4):
            rent = rng.integers(0, 5, size=(13, 5)).cumsum(0)
            rent = rent - rent[0]
            cost, plan = next(solve(times * UNIT, slots * UNIT, rent))
            self.assertEqual(cost, timed_brute(times[0], slots[0], rent))
            witness = sum(
                k * w + rent[b // UNIT, k] - rent[a // UNIT, k]
                for a, b, k, w in plan.intervals(times[0] * UNIT)
            )
            self.assertEqual(cost, witness)

    def test_projection(self):
        WORK.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=WORK) as d:
            out = Path(d) / "rents"
            project(BASE, BASE, RENTS, out)
            np.testing.assert_allclose(load_rent(self.c, out), self.r)

    def test_integer_price(self):
        opts = [(0, "original", self.c.plans[0])]
        plan, status = optimize(self.c, 0, opts, self.r, 91, 0.01, 0.5)
        self.assertIn(status, {"FEASIBLE", "OPTIMAL"})
        req = self.c.requests[0]
        self.assertEqual(assemble(pieces(plan, req), req), plan)

    def test_columns(self):
        opts = [[(0, "original", q)] for q in self.c.plans]
        model = Columns(self.c, opts, self.r, width=0)
        model.initialize()
        model.cut(model.seed_points[:10])
        raw = 17
        x = np.zeros(len(model.cost))
        x[model.previous] = 1
        x[model.original[raw]] = 0
        for i in model.refs[model.original[raw]]:
            x[model.np + np.flatnonzero(model.which == i)] = 0
        model.append([(0, raw, self.c.plans[raw], "test")])
        x = np.r_[x, 1.0]
        self.assertFalse(model.violations(x))
        body, score, tags = model.realize(x)
        self.assertEqual(tags, {"test": 1, "priced": 1})
        self.assertEqual(score, 62036)
        self.assertEqual(core.verify_ir(body)["score"], score)
        prices = self.r[(model.times + UNIT - 1) // UNIT]
        pi = np.full(512, 1.0e5)
        priced = list(Pool(self.c, opts).price(pi, prices, model.times, 0))
        self.assertEqual(len(priced), 512)

    def test_exchange(self):
        f = MatchFrame(BASE.read_text(), RENTS)
        for kind in ("shared", "dot", "swap"):
            pair = next(f.trials(kind, 0))
            o = next(f.exchange(*pair, 48, 1))
            self.check_exchange(f, o)

    def test_cycles_and_delays(self):
        f = CycleFrame(BASE.read_text(), RENTS)
        for kind in ("triad", "quad", "ring", "cluster"):
            row = next(
                o for args in f.cycles(kind, 0) for o in f.rotate(*args, 48, 1, kind)
            )
            self.check_exchange(f, row)
        f = LateFrame(BASE.read_text(), RENTS)
        for kind in ("defer", "late-shared"):
            row = next(
                o for args in f.trials(kind, 0) for o in f.exchange(*args, 48, 1)
            )
            self.assertEqual(row.source, "defer")
            self.check_exchange(f, row)

    def test_slide(self):
        f = SlideFrame(BASE.read_text(), RENTS)
        for mode in ("later", "earlier", *displace.COUPLED):
            row = next(o for args in f.slides(mode, 5) for o in f.shift(*args, 48, 1))
            self.check_exchange(f, row)

    def test_direct_color(self):
        room = np.ones((7, 4), dtype=np.int16)
        req = [t * UNIT for t in (2, 3, 4, 5)]
        q = Plan((0, UNIT), (0,), (0, 0, 1, 1), (3, 3))
        candidate = [("retier", q)]
        self.assertEqual(list(feasible(0, q, req, room, candidate, 6)), [])
        [(value, tag, choice)] = feasible(0, q, req, room, candidate, 7)
        self.assertEqual((value, tag, choice.tiers), (7, "retier", (1, 2)))
        self.assertTrue(np.all(room == 1))

    def test_frozen_fold(self):
        body, index = check()
        child, cost, stats = sweep(Library(body), 2201, "h", 0, 0)
        self.assertEqual((cost, stats["better"]), (61793, 24))
        self.assertEqual(core.verify_ir(child)["sha256"], index[FOLD]["sha"])

    def test_tier_column(self):
        opts = [[(0, "original", q)] for q in self.c.plans]
        m = TierColumns(self.c, opts, self.r, width=0)
        m.initialize(0.00005)
        n = len(m.cost)
        j = 0
        m.cut(m.seed_points[:10])
        m.append(np.array([j]), np.array([1 if m.pref[j] != 1 else 2]))
        self.assertEqual(m.h.getNumCol(), n + 1)
        self.assertEqual(m.cost[n], m.k[-1] * m.weights[j])
        x = np.zeros(len(m.cost))
        x[m.previous] = 1
        self.assertFalse(m.violations(x))

    def check_exchange(self, f, o):
        rows = [o.changes.get(op.dest, (f.base[op.dest][0], op)) for op in f.p.ops]
        rows = sorted(x for x in rows if x is not None)
        p = core.Program(f.p.inputs, [op for t, op in rows], f.p.outputs, {})
        lifetimes = core.lifetimes(p)
        stamps = [0, *[t for t, op in rows], (len(f.p.ops) + 1) * 256]
        expected = {v: life for v, life in enumerate(f.base) if v not in o.removed}
        expected.update(o.added)
        self.assertEqual(
            expected,
            {v: (stamps[a], stamps[b], w) for v, (a, b, w) in lifetimes.items()},
        )

    def test_rank_slots(self):
        rng = np.random.default_rng(8149)
        for _ in range(12):
            room = rng.integers(0, 4, size=(6, 6), dtype=np.int16)
            room[:, 0] = 0
            before = room.copy()
            for segments in [[(3, 2, 4), (5, 1, 5)], [(3, 2, 5), (5, 1, 4), (8, 0, 2)]]:
                best = []
                for slots in product(range(1, 6), repeat=len(segments)):
                    residual = room.copy()
                    for z, (_, a, b) in zip(slots, segments, strict=True):
                        residual[a:b, z] -= 1
                    if residual.min() >= 0:
                        best.append((sum(slots), slots))
                self.assertEqual(
                    relay_pairs.rank_slots(room, segments, 4), sorted(best)[:4]
                )
                np.testing.assert_array_equal(room, before)

    @unittest.skipUnless(
        (WORK.parent / "relay.so").exists(), "Compile relay.cpp for native integration"
    )
    def test_relay_swaps(self):
        for depth in (0, 2):
            child, score, stats, events = relay_pairs.sweep(
                BASE.read_text(),
                2111,
                count=70,
                limit=3,
                trials=1,
                neutral=1,
                depth=depth,
                late=bool(depth),
            )
            self.assertEqual(core.verify_ir(child)["score"], score)
            self.assertEqual(62036 - score, sum(d for _, _, d in events))
            if depth:
                self.assertEqual(stats.get("late", 0), len(events))

    def test_join_permutations(self):
        for axis in ("ar", "ak", "bc", "bd", "bk"):
            layout = Panels(self.c, axis)
            ids = list(layout.groups)
            choices = [
                (i, j)
                for i in ids
                for j in ids
                if i < j
                and layout.join(i, j) is not None
                and layout.join(j, i) is not None
            ]
            self.assertTrue(choices, axis)
            i, j = choices[0]
            links = [layout.join(k, j if k == i else i if k == j else k) for k in ids]
            p = layout.rewire(links)
            lives = core.lifetimes(p)
            for q in links:
                for (v, w), (a, b, z, n) in zip(q.wires, q.segments, strict=True):
                    self.assertEqual(lives[v], [a // UNIT, b // UNIT, n])
            names = {v: i for i, v in enumerate(p.inputs)}
            ops = [
                core.Op(o.dest, o.code, tuple(names.get(v, v) for v in o.src))
                for o in p.ops
            ]
            symbol_table(core.Program(self.c.p.inputs, ops, p.outputs, {}))

    @unittest.skipUnless(
        (WORK.parent / "relay.so").exists(), "Compile relay.cpp for native integration"
    )
    def test_relocation(self):
        for mode in ("later", "earlier", *displace.COUPLED):
            child, score, _stats, events = displace.sweep(
                BASE.read_text(),
                9001,
                direction=mode,
                count=48,
                limit=3,
                trials=1,
                neutral=1,
            )
            self.assertEqual(core.verify_ir(child)["score"], score)
            self.assertEqual(62036 - score, sum(row[-1] for row in events))

    @unittest.skipUnless(
        (WORK.parent / "relay.so").exists(), "Compile relay.cpp for native integration"
    )
    def test_quadroute(self):
        for kind in ("dot", "cross"):
            child, score, _stats, events = quadroute.sweep(
                BASE.read_text(), 781, kind=kind, count=55, limit=3, trials=1, neutral=1
            )
            self.assertEqual(core.verify_ir(child)["score"], score)
            self.assertEqual(62036 - score, sum(row[-1] for row in events))

    def test_feasible_parent(self):
        opts = [[(0, "original", q)] for q in self.c.plans]
        for cls in (Pack, Flow):
            p = cls(self.c, opts, self.r, width=0)
            x = np.zeros(len(p.cost))
            x[p.previous] = 1
            self.assertFalse(p.violations(x))
            self.assertEqual(float(p.cost @ x), 62036)
            body, score, tags = p.realize(x)
            self.assertEqual(tags, {})
            self.assertEqual(core.verify_ir(body)["score"], score)
            if p.seed_points:
                p.cut(p.seed_points[:10])
                self.assertEqual(p.cut(p.seed_points[:10]), 0)


if __name__ == "__main__":
    unittest.main()
