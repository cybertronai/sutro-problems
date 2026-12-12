"""Small regressions for the schedule models, independent of the live archive."""

from __future__ import annotations

import contextlib
import io
import os
import subprocess
import unittest
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace

import highspy
import numpy as np
from ortools.sat.python import cp_model

from matmul.compounding16.windows.search import pack, select
from matmul.submissions.search_64431 import core

from . import bridges, deadlines
from .assign import Assignment
from .blocks import Blocks
from .crossing import build, unpack
from .edits import SEED, Trace
from .groups import Exchange, symbol_table
from .reduced import Repriced
from .weave import Slots
from .wide import WORK, Frame, U


class Timings(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        text = SEED.read_text()
        cls.f = Frame(text, SEED.with_suffix(".rents"))
        cls.blocks = Blocks(cls.f)

    def test_seed(self):
        self.assertEqual(self.f.score, 62036)
        self.assertEqual(core.assignment_score(self.f.p), 62036)
        self.assertEqual(len(self.blocks.prod), 4096)

    def test_slides_and_reassociation(self):
        t = Trace(self.f.body)
        # Use roomy synthetic placement to test the arithmetic transform alone.
        for change in (next(t.slides(radius=8)), next(t.reassociate())):
            ir = t.build([change], [1000] * self.f.n)
            symbol_table(core.parse_ir(ir))
            with self.assertRaisesRegex(ValueError, "overlapping"):
                t.build([change, change], [1000] * self.f.n)

    def test_connected_updates(self):
        ex = self.blocks
        seen = set()
        for q in ex.trades(1, 3, "rc", 150, "edatp"):
            if q.rule in seen:
                continue
            if q.rule in "dt" and not q.moved:
                continue
            seen.add(q.rule)
            p = ex.build([q], [1000] * self.f.n)
            symbol_table(core.parse_ir(core.emit(p)))
            stamps = (
                [0]
                + [q.moved.get(o.dest, self.f.base[o.dest][0]) for o in p.ops]
                + [ex.end]
            )
            actual = {
                v: (stamps[s], stamps[e], w)
                for v, (s, e, w) in core.lifetimes(p).items()
            }
            expected = {
                v: seg for v, seg in enumerate(self.f.base) if v not in q.removed
            }
            expected.update(q.added)
            self.assertEqual(actual, expected)
            if len(seen) == 5:
                break
        self.assertEqual(seen, set("edatp"))

    def test_independent_symmetries(self):
        ex = Exchange(self.f)
        locked = set()
        chosen = []
        for axis in "rck":
            for q in ex.enumerate(axis):
                if not (locked & q.locks):
                    locked.update(q.locks)
                    chosen.append(q)
                    break
        self.assertEqual(len(chosen), 3)
        p = ex.build(chosen, [1000] * self.f.n)
        actual = {v: (s * U, e * U, w) for v, (s, e, w) in core.lifetimes(p).items()}
        expected = dict(enumerate(self.f.base))
        for q in chosen:
            expected.update(q.added)
        self.assertEqual(actual, expected)

    def test_assignment(self):
        jobs = {q.dot: q for q in self.blocks.updates(2, 2) if q.mask == 3}
        config = SimpleNamespace(
            seed=111,
            radius=1,
            span=220,
            halo=70,
            raw_radius=1,
            raw_min=1,
            raw_max=5,
            raw_span=350,
            axes="r",
            minimum=0,
            nonempty=False,
            diversify=False,
            seconds=4,
        )
        task = Assignment(self.blocks, list(jobs.values())[:15], config)
        ir = task.solve()
        self.assertIsNotNone(ir)
        self.assertGreater(task.stats["arcs"], task.stats["jobs"])
        self.assertTrue(task.stats["raw"])
        out = core.parse_ir(ir)
        symbol_table(out)
        self.assertLessEqual(core.assignment_score(out), task.stats["predicted"])
        self.assertLessEqual(task.stats["predicted"], self.f.score)

    @contextlib.contextmanager
    def native(self, name):
        source = Path(__file__).with_name(name + ".cpp")
        WORK.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=WORK) as tmp:
            exe = Path(tmp) / name
            subprocess.run(
                ["g++", "-std=c++20", "-O1", str(source), "-o", str(exe)], check=True
            )
            yield exe

    def check_options(self, opts, assemble):
        chosen = select(opts, Random(9), limit=2)
        self.assertTrue(chosen)
        out = core.parse_ir(assemble(self.f.p, chosen))
        symbol_table(out)
        self.assertLessEqual(
            core.assignment_score(out), self.f.score - sum(q.saved for q in chosen)
        )

    def test_native_dual(self):
        with self.native("matching_test") as exe:
            result = subprocess.run([exe], check=True, text=True, capture_output=True)
            self.assertGreater(int(result.stdout), 1000)

    def test_native_deadlines(self):
        # Exercise weighted raw slots, reassociation, alias routing and
        # insertion of a temporary. Each old assignment remains feasible.
        windows = {
            111: [(1480, 1511), (2454, 2485)],
            239: [(2288, 2312), (10976, 11000)],
            1903: [(532, 561), (1482, 1511), (2457, 2486)],
            12399: [(2462, 2486), (7592, 7616), (7622, 7646)],
        }
        p = self.f.p
        with self.native("deadlines") as exe:
            for mode, wins in windows.items():
                data = pack(p) + f"35000 20 3 7 {mode} 0 721 0 {len(wins)}\n"
                data += "".join(f"{l} {r}\n" for l, r in wins)
                res = subprocess.run(
                    [exe], input=data, check=True, text=True, capture_output=True
                )
                opts = list(deadlines.unpack(res.stdout, p))
                self.assertEqual(len(opts), int(res.stderr.split()[-1]))
                self.assertTrue(any(q.saved > 0 for q in opts))
                self.assertTrue(any(q.changes for q in opts))
                self.check_options(opts, build)

    def test_native_bridges(self):
        p = self.f.p
        with self.native("bridges") as exe:
            # First permute a pair. Then move a single value into spare
            # capacity and debit that slot on both matching boundaries.
            for config in (
                "8000 15 3 7 12 1 77 3 18 3 0 50 7 300 3 0 2 0",
                "11000 15 3 7 1903 1 77 3 22 3 -2 29 7 400 3 0 1 1",
            ):
                res = subprocess.run(
                    [exe],
                    input=pack(p) + config + "\n",
                    check=True,
                    text=True,
                    capture_output=True,
                )
                opts = list(bridges.unpack(res.stdout, p))
                self.assertEqual(len(opts), int(res.stderr.split()[-1]))
                self.check_options(opts, bridges.build)

    def test_native_pressure(self):
        p = self.f.p
        with self.native("pressure") as exe:
            data = pack(p) + "13000 17 3 7 1903 1 77 3 26 3 -1 31 7 700 2 0 2 3 15 0\n"
            res = subprocess.run(
                [exe], input=data, check=True, text=True, capture_output=True
            )
            opts = list(bridges.unpack(res.stdout, p, True))
            self.assertEqual(len(opts), int(res.stderr.split()[-1]))
            self.assertTrue(any(len(q.ends) > 1 for q in opts))
            self.check_options(opts, bridges.build)
            # Redirect a consecutive group of requests and account for
            # both affected copy lifetimes, including the exterior reads.
            data = pack(p) + "10000 16 3 7 1903 1 77 3 21 3 -2 31 7 240 3 0 2 3 24 3\n"
            res = subprocess.run(
                [exe], input=data, check=True, text=True, capture_output=True
            )
            opts = list(bridges.unpack(res.stdout, p, True, True))
            self.assertTrue(any(q.route and q.route[1] >= q.route[0] for q in opts))
            self.check_options(opts, bridges.build)

    def test_native_boundaries(self):
        # Compile and run on the immutable seed without requiring a dashboard.
        p = self.f.p
        with self.native("crossing") as exe:
            windows = [(j, j + 13) for j in range(512, 642, 2)]
            for mode in (3, 28):
                data = pack(p) + f"4000 0 3 0 45 {len(windows)} 3 {mode} 12 9\n"
                data += "".join(f"{l} {r}\n" for l, r in windows)
                res = subprocess.run(
                    [exe],
                    input=data,
                    check=True,
                    text=True,
                    capture_output=True,
                    env={**os.environ, "SUTRO_WINDOW_POLICY": "0,0,0,0"},
                )
                opts = list(unpack(res.stdout, p))
                self.assertEqual(len(opts), int(res.stderr.split()[-1]))
                chosen = select(opts, Random(9), limit=3)
                self.assertTrue(chosen)
                out = core.parse_ir(build(p, chosen))
                symbol_table(out)
                self.assertLessEqual(
                    core.assignment_score(out),
                    self.f.score - sum(q.saved for q in chosen),
                )


class Capacity(unittest.TestCase):
    def frame(self):
        f = SimpleNamespace(
            n=3,
            K=2,
            old=[1, 1, 2],
            base=[(0, U, 1), (U, 2 * U, 1), (0, 2 * U, 1)],
            p=SimpleNamespace(ops=[None]),
        )
        f.rent = np.array([[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 2.0, 0.0]])
        return f

    def test_half_open(self):
        f = self.frame()
        for end, want in [(U, 0), (U + 1, 1)]:
            model = cp_model.CpModel()
            a = model.new_bool_var("")
            b = model.new_bool_var("")
            model.add(a == 1)
            slots = Slots(f, model)
            slots.delta(a, 0, (0, end, 1), 1)
            slots.delta(b, 1, f.base[1], 2)
            slots.capacity()
            model.minimize(b)
            solver = cp_model.CpSolver()
            solver.parameters.num_search_workers = 1
            self.assertEqual(solver.solve(model), cp_model.OPTIMAL)
            self.assertEqual(solver.value(b), want)

    def test_repriced_objective(self):
        f = self.frame()
        with contextlib.redirect_stdout(io.StringIO()):
            joint = Repriced(f, [], width=0)
            joint.seed()
            x = joint.optimize(perf_counter() + 2)
        self.assertIsNotNone(x)
        self.assertAlmostEqual(joint.cost @ x, 4)
        self.assertEqual(joint.h.getModelStatus(), highspy.HighsModelStatus.kOptimal)


if __name__ == "__main__":
    unittest.main()
