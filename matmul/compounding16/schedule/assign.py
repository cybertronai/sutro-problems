"""Assign complete updates with a common inner-index mask to interchangeable slots."""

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
from .weave import Slots
from .wide import WORK, Frame, U


def bits(mask):
    while mask:
        q = mask & -mask
        yield q
        mask ^= q


class Assignment:
    """One CP variable per feasible job/slot pair, shared raw read choices by position."""

    def __init__(self, blocks, jobs, a):
        self.b = blocks
        self.f = f = blocks.f
        self.jobs = jobs
        self.a = a
        self.rng = Random(a.seed)
        self.model = model = cp_model.CpModel()
        self.slots = Slots(f, model)
        self.constant = model.new_bool_var("")
        model.add(self.constant == 1)
        self.reward = []
        self.bonus = []
        self.batch = []
        self.places = []
        self.users = defaultdict(list)
        self.selected = []
        self.exposed = defaultdict(list)
        self.affected = set()
        self.transfers = {}
        self.fixed = {}
        self.raw = {}
        self.prior = set()
        self.stats = Counter()
        self.candidates = {}
        self.products = {}
        for q in jobs:
            self.prior.add(q.root)
            if q.prior >= 0:
                self.prior.add(q.prior)
            for bit in bits(q.mask):
                p = blocks.prod[q.dot, bit]
                self.products[p] = (q, bit)
        for v in self.products:
            self.affected.update(blocks.op[v].src)
        # Preserve every unmodified reader. A moved capture may read its
        # input earlier. Retaining its original reservation is conservative.
        for v in list(self.affected):
            stamps = [f.base[v][0]]
            for d, j in blocks.readers[v]:
                if d not in self.products:
                    stamps.append(f.base[d][0])
            self.fixed[v] = max(stamps)
            if (
                a.raw_radius
                and a.raw_min <= f.old[v] <= a.raw_max
                and f.base[v][1] - f.base[v][0] <= a.raw_span * U
            ):
                keys = range(
                    max(1, f.old[v] - a.raw_radius),
                    min(f.K, f.old[v] + a.raw_radius) + 1,
                )
                self.raw[v] = {k: model.new_bool_var("") for k in keys}
                model.add_exactly_one(list(self.raw[v].values()))
                for k, x in self.raw[v].items():
                    self.reward.append((f.old[v] - k) * (len(stamps) - 1) * x)
        clearance = 2 * np.arange(f.K + 1)[:, None] - 1 - self.slots.occ
        for v in self.prior:
            s, e, _ = f.base[v]
            clearance[f.old[v], s // U : e // U] += 1
        for v, t in self.fixed.items():
            start = f.base[v][0] if v in self.raw else t
            clearance[f.old[v], start // U : f.base[v][1] // U] += 1
        self.closed = np.pad((clearance <= 0).cumsum(axis=1), ((0, 0), (1, 0))).tolist()
        self.arc()

    def fits(self, k, s, e):
        if e <= s:
            return True
        x = self.closed[k]
        return x[(e + U - 1) // U] == x[s // U]

    def aliases(self, v, t):
        """Raw suppliers live now, or reachable by a short extension or earlier capture."""
        b, f = self.b, self.f
        target = t - U // 4 if v < 256 else t - U // 8
        choices = []
        for u in b.aliases[v]:
            start, end, _ = f.base[u]
            for k in self.raw.get(u, (f.old[u],)):
                if start < t <= end:
                    choices.append((0, k, u))
                elif t > end and t - end <= self.a.halo * U and self.fits(k, end, t):
                    choices.append((1, k, u))
                elif start >= t and start - t < self.a.halo * U and u >= 512:
                    parent = b.op[u].src[0]
                    if f.base[parent][0] < target and self.fits(k, target, start):
                        choices.append((2, k, u))
        return sorted(choices)

    def arithmetic(self, v, end, peer):
        f = self.f
        s, _, _ = f.base[v]
        if s >= end:
            return []
        low = max(1, f.old[v] - self.a.radius)
        high = min(f.K, f.old[v] + self.a.radius)
        return [
            (v, (s, end, 1), k)
            for k in sorted(set(range(low, high + 1)) | {f.old[peer]})
            if self.fits(k, s, end)
        ]

    def route(self, slot, job):
        f = self.f
        if slot.dot != job.dot:
            if (slot.prior < 0) != (job.prior < 0):
                return
            if self.a.span and abs(slot.root - job.root) > self.a.span:
                return
            row = slot.dot // 16 == job.dot // 16
            col = slot.dot % 16 == job.dot % 16
            if not (
                ("r" in self.a.axes and col)
                or ("c" in self.a.axes and row)
                or ("x" in self.a.axes and not row and not col)
            ):
                return
        options = [self.arithmetic(slot.root, f.base[job.root][1], job.root)]
        if job.prior >= 0:
            options.append(
                self.arithmetic(job.prior, f.base[slot.prior][1], slot.prior)
            )
        if not all(options):
            return
        requirements = []
        for bit in bits(job.mask):
            p = self.b.prod[slot.dot, bit]
            t = f.base[p][0]
            k = bit.bit_length() - 1
            r, c = divmod(job.dot, 16)
            for v in (r * 16 + k, 256 + 16 * k + c):
                key = p, v
                if key not in self.candidates:
                    self.candidates[key] = self.aliases(v, t)
                if not self.candidates[key]:
                    return
                requirements.append(key)
        return requirements, options

    def arc(self):
        f = self.f
        model = self.model
        incoming = defaultdict(list)
        outgoing = defaultdict(list)
        for slot in self.jobs:
            for job in self.jobs:
                feasible = self.route(slot, job)
                if feasible is None:
                    continue
                requirements, options = feasible
                y = model.new_bool_var("")
                incoming[job.dot].append(y)
                outgoing[slot.dot].append(y)
                self.batch.append((slot, job, y))
                for key in requirements:
                    self.users[key].append(y)
                if slot != job:
                    self.bonus.append((self.rng.randrange(1, 10), y))
                for variants in options:
                    variables = []
                    for v, seg, k in variants:
                        x = y if len(variants) == 1 else model.new_bool_var("")
                        variables.append(x)
                        self.slots.delta(x, v, seg, k)
                        self.reward.append((f.old[v] - k) * x)
                        self.places.append((v, k, x))
                    if len(variants) > 1:
                        model.add(cp_model.LinearExpr.sum(variables) == y)
        for q in self.jobs:
            assert incoming[q.dot] and outgoing[q.dot]
            model.add_exactly_one(incoming[q.dot])
            model.add_exactly_one(outgoing[q.dot])
        for (p, v), selectors in self.users.items():
            srcs = []
            for kind, k, u in self.candidates[p, v]:
                x = model.new_bool_var("")
                if u in self.raw:
                    model.add(x <= self.raw[u][k])
                srcs.append(x)
                self.selected.append((p, v, u, x))
                self.exposed[u].append((f.base[p][0], x))
                self.reward.append(-k * x)
            model.add(
                cp_model.LinearExpr.sum(srcs) == cp_model.LinearExpr.sum(selectors)
            )
        self.reward.append(
            sum(f.old[v] for p in self.products for v in self.b.op[p].src)
        )
        for v in self.affected | self.exposed.keys():
            self.lifetime(v)
        rows, terms = self.slots.capacity()
        self.stats.update(
            jobs=len(self.jobs),
            arcs=len(self.batch),
            reads=len(self.selected),
            options=len(self.places),
            rows=rows,
            terms=terms,
            raw=len(self.raw),
        )

    def reserve(self, y, k, s, e, sign=1):
        if s >= e:
            return
        self.slots.variables[y.index] = y
        self.slots.events[k][s][y.index] += sign
        self.slots.events[k][e][y.index] -= sign

    def lifetime(self, v):
        f = self.f
        start, end, _ = f.base[v]
        k = f.old[v]
        fixed = self.fixed.get(v, end)
        flexible = self.raw.get(v)
        if flexible is None:
            self.reserve(self.constant, k, fixed, end, -1)
        else:
            for tier, y in flexible.items():
                self.slots.delta(y, v, (start, fixed, 0), tier)

        def maybe(y, start, end):
            if flexible is None:
                self.reserve(y, k, start, end)
            else:
                branch = []
                for tier, z in flexible.items():
                    x = self.model.new_bool_var("")
                    self.model.add(x <= z)
                    branch.append(x)
                    self.reserve(x, tier, start, end)
                self.model.add(cp_model.LinearExpr.sum(branch) == y)

        by = defaultdict(list)
        early = defaultdict(list)
        all_uses = []
        for t, y in self.exposed[v]:
            all_uses.append(y)
            if t > fixed:
                by[t].append(y)
            if t <= start:
                s = t - (U // 4 if self.b.symbol[v] < 256 else U // 8)
                early[s].append(y)
                self.transfers[v, s, y.index] = y

        def union(items, prior):
            if prior is not None:
                items = items + [prior]
            if len(items) == 1:
                return items[0]
            z = self.model.new_bool_var("")
            self.model.add_max_equality(z, items)
            return z

        ends = sorted(by)
        prev = None
        for j in reversed(range(len(ends))):
            t = ends[j]
            prev = union(by[t], prev)
            maybe(prev, ends[j - 1] if j else fixed, t)
        begins = sorted(early)
        prev = None
        for j, t in enumerate(begins):
            prev = union(early[t], prev)
            maybe(prev, t, begins[j + 1] if j + 1 < len(begins) else start)
        if fixed == start and v >= 512:
            # There are no additional consumers. If every product moves to
            # another alias, remove this copy and save the parent's read.
            active = union(all_uses, None) if all_uses else 0
            parent = self.b.op[v].src[0]
            if parent in self.raw:
                refund = []
                for tier, z in self.raw[parent].items():
                    x = self.model.new_bool_var("")
                    self.model.add(x <= z)
                    self.reward.append(tier * x)
                    refund.append(x)
                self.model.add(cp_model.LinearExpr.sum(refund) == 1 - active)
            else:
                self.reward.append(f.old[parent] * (1 - active))

    def solve(self):
        a = self.a
        model = self.model
        saving = cp_model.LinearExpr.sum(self.reward)
        model.add(saving >= a.minimum)
        bonus = cp_model.LinearExpr.sum([w * v for w, v in self.bonus])
        if a.nonempty:
            model.add(bonus >= 1)
        factor = 1 if a.diversify else 1 + sum(w for w, _ in self.bonus)
        model.maximize(saving * factor + bonus)
        solver = cp_model.CpSolver()
        solver.parameters.num_search_workers = 1
        solver.parameters.max_time_in_seconds = a.seconds
        solver.parameters.random_seed = a.seed
        solver.parameters.symmetry_level = 0
        solver.parameters.cp_model_probing_level = 0
        solver.parameters.linearization_level = 2
        status = solver.solve(model)
        self.stats.update(wall=round(solver.wall_time, 3))
        self.stats["status"] = solver.status_name(status)
        if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            return
        self.stats["predicted"] = self.f.score - solver.value(saving)
        return self.build(solver)

    def build(self, solver):
        b, f = self.b, self.f
        z = f.old.copy()
        changed = {}
        outputs = list(f.p.outputs)
        moved = {}
        permutation = []

        def set_arg(v, j, w):
            if v < 0:
                outputs[j] = w
            else:
                changed.setdefault(v, list(b.op[v].src))[j] = w

        for slot, job, y in self.batch:
            if not solver.boolean_value(y):
                continue
            if slot != job:
                permutation.append((slot.dot, job.dot))
            set_arg(*b.readers[job.root][0], slot.root)
            if job.prior >= 0:
                set_arg(*b.readers[slot.prior][0], job.prior)
        for v, k, x in self.places:
            if solver.boolean_value(x):
                z[v] = k
        for v, offers in self.raw.items():
            for k, x in offers.items():
                if solver.boolean_value(x):
                    z[v] = k
        for p, raw, u, x in self.selected:
            if not solver.boolean_value(x):
                continue
            j = int((self.b.symbol[b.op[p].src[0]] < 256) != (raw < 256))
            set_arg(p, j, u)
        for (v, t, _), y in self.transfers.items():
            if solver.boolean_value(y):
                moved[v] = min(t, moved.get(v, t))
        emitted = sorted(
            (
                moved.get(o.dest, f.base[o.dest][0]),
                core.Op(o.dest, o.code, tuple(changed.get(o.dest, o.src))),
            )
            for o in f.p.ops
        )
        needed = set(outputs)
        kept = []
        for _, op in reversed(emitted):
            if op.dest in needed:
                kept.append(op)
                needed.update(op.src)
            else:
                assert op.code == "copy"
        out = core.Program(f.p.inputs, list(reversed(kept)), tuple(outputs), {})
        out.assignment = core.color_tiers(out, z)
        score = core.assignment_score(out)
        assert score <= self.stats["predicted"], (score, self.stats)
        self.permutation = permutation
        self.stats.update(
            score=score,
            moved=len(moved),
            retier=sum(z0 != z1 for z0, z1 in zip(z, f.old)),
            deleted=len(emitted) - len(kept),
            permuted=len(permutation),
        )
        return core.emit(out)


def run(a):
    parent = a.parent
    batches = [(m, part) for m in a.masks for part in a.parts]
    for i, (mask, part) in enumerate(batches):
        mark = perf_counter()
        body = archive.fetch(parent)
        frame = Frame(body.decode(), a.rents)
        ex = Blocks(frame)
        by = defaultdict(list)
        m = mask.bit_count()
        for q in ex.updates(m, m):
            if q.mask == mask:
                by[q.dot].append(q)
        # Prefer an actual accumulator update over a product-only subtree.
        rng = Random(a.seed + i)
        jobs = []
        for dot, options in by.items():
            row, col = divmod(dot, 16)
            index = min(2, row // 5) + 3 * (col // 8)
            if part >= 0 and part != index:
                continue
            if a.random_jobs:
                jobs.append(rng.choice(options))
            else:
                jobs.append(min(options, key=lambda q: (q.prior < 0, q.root)))
        problem = Assignment(ex, jobs, a)
        print(
            "mask",
            mask,
            "part",
            part,
            "setup",
            round(perf_counter() - mark, 3),
            dict(problem.stats),
            flush=True,
        )
        ir = problem.solve()
        report = dict(
            parent=sha256(body).hexdigest(),
            options=vars(a) | {"rents": str(a.rents)},
            mask=mask,
            part=part,
            stats=dict(problem.stats),
            before=frame.score,
        )
        tag = f"{a.tag}-{i:02}"
        if ir:
            report["permutation"] = problem.permutation
            (WORK / (tag + ".ir")).write_text(ir)
            if a.archive:
                s = problem.stats
                note = f"Assign complete {m}-term updates to slots throughout the program. Permute {s['permuted']} updates, advance {s['moved']} copies and retier {s['retier']} values."
                result = archive.submit(
                    ir, parent, "schedule", note, seconds=perf_counter() - mark
                )
                report["result"] = result
                assert result["score"] == s["score"]
                if a.chain:
                    parent = result["sha"]
                print(
                    "assignment",
                    tag,
                    result["score"],
                    result["status"],
                    result["sha"][:16],
                    flush=True,
                )
            else:
                report["result"] = core.verify_ir(ir)
        report["elapsed"] = round(perf_counter() - mark, 3)
        (WORK / (tag + ".json")).write_text(json.dumps(report, indent=2) + "\n")
        print(tag, dict(problem.stats), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tag")
    p.add_argument("parent")
    p.add_argument("masks", nargs="+", type=lambda x: int(x, 0))
    p.add_argument(
        "--rents",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "seeds/best_62036.rents",
    )
    p.add_argument("--span", type=int, default=220)
    p.add_argument("--halo", type=int, default=70)
    p.add_argument("--radius", type=int, default=0)
    p.add_argument("--axes", default="rc")
    p.add_argument("--parts", nargs="+", type=int, default=[-1])
    p.add_argument("--raw-radius", type=int, default=0)
    p.add_argument("--raw-min", type=int, default=1)
    p.add_argument("--raw-max", type=int, default=5)
    p.add_argument("--raw-span", type=int, default=350)
    p.add_argument("--seed", type=int, default=713)
    p.add_argument("--seconds", type=int, default=12)
    p.add_argument("--minimum", type=int, default=0)
    p.add_argument("--archive", action="store_true")
    p.add_argument("--chain", action="store_true")
    p.add_argument("--random-jobs", action="store_true")
    p.add_argument("--nonempty", action="store_true")
    p.add_argument("--diversify", action="store_true")
    run(p.parse_args())
