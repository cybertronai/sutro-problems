"""Generate integral single-input routing proposals before whole-program allocation."""

from collections import Counter, defaultdict
from random import Random

from ortools.sat.python import cp_model

from matmul.constructive16.panel_search.donors import UNIT

from .routes import recover, segments


def optimize(c, raw, choices, r, seed, penalty, limit=0.03):
    """Select an arbitrary rooted staging tree assembled from proposed lifetimes.

    For a selected lifetime the last service is mandatory. At each earlier
    service either this lifetime or another overlapping one can supply the
    value. Every capture has exactly one source strictly older than itself.
    """
    cells = segments(c, raw, choices, r, 0)
    original = {(a, b, k) for a, b, k, w in c.cells[raw]}
    model = cp_model.CpModel()
    y = {key: model.new_bool_var("") for key in cells}
    at = defaultdict(list)
    objective = []
    for (a, b, z), v in y.items():
        at[a].append(v)
        cost = r[(b + UNIT - 1) // UNIT, z] - r[(a + UNIT - 1) // UNIT, z]
        if (a, b, z) not in original:
            cost += penalty
        objective.append(round(1000 * cost) * v)
        model.add_hint(v, int((a, b, z) in original))
    model.add_exactly_one(at[0])
    issue = {t: 1 for t in c.requests[raw]}
    for t, births in at.items():
        if not t:
            continue
        model.add_at_most_one(births)
        issue[t] = sum(births)
    readers = {}
    for t, demand in issue.items():
        cover = defaultdict(list)
        ending = defaultdict(list)
        for (a, b, z), v in y.items():
            if a < t <= b:
                cover[z].append(v)
            if b == t:
                ending[z].append(v)
        reads = []
        for z, options in cover.items():
            x = readers[t, z] = model.new_bool_var("")
            model.add(x <= sum(options))
            if ending[z]:
                model.add(x >= sum(ending[z]))
            objective.append(1000 * z * x)
            reads.append(x)
        model.add(sum(reads) == demand)
    model.minimize(sum(objective))
    solver = cp_model.CpSolver()
    solver.parameters.num_search_workers = 1
    solver.parameters.random_seed = seed
    solver.parameters.max_deterministic_time = limit
    solver.parameters.max_time_in_seconds = limit * 3
    status = solver.solve(model)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return None, solver.status_name(status)
    chosen = [key for key, v in y.items() if solver.value(v)]
    served = [key for key, v in readers.items() if solver.value(v)]
    return recover(chosen, served, c.requests[raw]), solver.status_name(status)


def generate(c, choices, r, seed, raws):
    rng = Random(seed)
    selected = rng.sample(range(len(c.plans)), min(raws, len(c.plans)))
    stats = Counter()

    def rate(plan, req):
        return sum(
            z * w + r[(b + UNIT - 1) // UNIT, z] - r[(a + UNIT - 1) // UNIT, z]
            for a, b, z, w in plan.intervals(req)
        )

    pool = [
        [opts[0], *[o for o in opts[1:] if o[1] == "merge"][:2]] for opts in choices
    ]
    for raw in selected:
        opts = choices[raw]
        if len(opts) == 1:
            continue
        req = c.requests[raw]
        base = rate(c.plans[raw], req)
        plan, status = optimize(
            c, raw, opts, r, seed + raw, rng.choice([0.001, 0.05, 0.25, 0.5])
        )
        stats[status] += 1
        if plan is None:
            continue
        key = (plan.births, plan.parent, plan.edges)
        if any((q.births, q.parent, q.edges) == key for _, _, q in pool[raw]):
            continue
        loss = rate(plan, req) - base
        stats["offers"] += 1
        if not any((q.births, q.parent, q.edges) == key for _, _, q in opts):
            stats["novel"] += 1
        if loss < 0:
            stats["negative"] += 1
        pool[raw].append((float(loss), "oracle", plan))
    print("integral input pricing", dict(stats), flush=True)
    return pool
