"""Independent exact proof for optional transfers of single-use sums.

Between two original events there may be many transfers. Charge capacity
before the first and after the last. Within that gap a single path never
benefits from copying twice, since the first read can provide the final
tier directly. The relaxation ignores intermediate capacity as well as
ordering conflicts between different moving values.

For each raw input choose either the fixed-site branching tree relaxation
or the original wiring with independent paths. For each output use exact
reverse matching over every legal pairing of its 31 arithmetic values.
Both choices are evaluated in integer multiples of a common denominator.
"""

from __future__ import annotations

import math
from bisect import bisect_right, bisect_left
from collections import defaultdict
from fractions import Fraction
from functools import lru_cache
from hashlib import sha256
from itertools import accumulate

from matmul.submissions.search_64431 import core
from . import sumproof, treeproof, timedproof


def flatten(source):
    """Elide unary partial copies. Physical placement is priced afresh."""
    p = core.Program(source.inputs, [], (), {})
    uses = core.lifetimes(source)
    raw = set(source.inputs)
    mapping = list(source.inputs)
    moved = set()
    for op in source.ops:
        src = tuple(mapping[u] for u in op.src)
        if op.code == "copy":
            if op.src[0] not in raw:
                if uses[op.src[0]][2] != 1 or uses[op.dest][2] != 1:
                    raise ValueError("Shared partial in relay proof")
                mapping.append(src[0])
                moved.add(src[0])
                continue
            raw.add(op.dest)
        v = len(p.inputs) + len(p.ops)
        mapping.append(v)
        p.ops.append(core.Op(v, op.code, src))
    p.outputs = tuple(mapping[v] for v in source.outputs)
    return p, moved


class Paths:
    """Backward DP with each tier's cost conditional on the prior slot.

    Between consecutive transfer opportunities the charges for a value
    consist of the right-hand price of one gap, a read at the intervening
    event if required, and the left-hand price of the next gap. Combine
    those costs and skip empty steps. Each closure d[z] <= min(d) + z
    is idempotent and all price increments are nonnegative. It therefore
    suffices to revisit the entries whose costs have just increased.
    """

    def __init__(self, n, k, unit, rows):
        self.n = n
        self.read = [z * unit for z in range(1, k + 2)]
        self.pre = [[] for _ in range(n + 1)]
        self.post = [[] for _ in range(n + 1)]
        self.mid = [[] for _ in range(n + 1)]
        for z, g, num, den in rows:
            val = num * (unit // den)
            row = z - 1, val
            (self.post if g % 2 else self.pre)[g // 2].append(row)
            self.mid[(g + 1) // 2].append(row)
        self.at = [h for h, r in enumerate(self.mid) if r]

    def price(self, start, requests):
        end = requests[-1]
        d = self.read.copy()
        finish = min(end, self.n)
        if start == finish:
            if end != self.n + 1:
                raise ValueError("Nonpositive lifetime")
            for z, c in self.pre[start]:
                d[z] += c
            return min(d)
        # A transfer after the final instruction only adds a read. Cut
        # n and the output read then share the same tier.
        for z, c in self.mid[finish] if end > self.n else self.post[finish - 1]:
            d[z] += c

        def close(d, changes):
            best = min(d)
            for z, _ in changes:
                d[z] = min(d[z], best + self.read[z])

        close(d, enumerate(d))
        reads = set(requests[:-1])
        i = bisect_right(self.at, start)
        j = bisect_left(self.at, finish)
        steps = self.at[i:j]
        if reads:
            steps = sorted(reads.union(steps))
        for t in reversed(steps):
            for z, c in self.mid[t]:
                d[z] += c
            if t in reads:
                d = [x + c for x, c in zip(d, self.read)]
                close(d, enumerate(d))
            else:
                close(d, self.mid[t])
        for z, c in self.pre[start]:
            d[z] += c
        return min(d)


def _prices(rows, k, upto):
    table = {}
    for entry in rows:
        if len(entry) != 4 or any(type(v) is not int for v in entry):
            raise ValueError("Price must consist of four integers")
        z, t, n, d = entry
        if not (1 <= z <= k and 0 <= t <= upto and n > 0 and d > 0) or (z, t) in table:
            raise ValueError("Invalid relay rent")
        table[z, t] = Fraction(n, d)
    return table


def any_copies(k, m, rows, unit, events, ids):
    """Price a normalized raw demand list independently, one transfer at a time."""
    import json
    from pathlib import Path
    import subprocess

    solver = Path(__file__).parent / "packing/target/release/one-copy"
    inputs = [[r, [t for t, copy in events[r] if not copy]] for r in ids]
    payload = dict(k=k, n=m, prices=rows, unit=unit, inputs=inputs)
    result = json.loads(subprocess.check_output([solver], input=json.dumps(payload).encode()))
    fees = result["fees"]
    if (
        result["unit"] != unit
        or [fee[0] for fee in fees] != ids
        or any(type(x) is not int or x <= 0 for row in fees for x in row[1:])
        or any(len(row) != 4 for row in fees)
    ):
        raise ValueError("Incomplete arbitrary copy replay")
    return {row[0]: row[1] for row in fees}


def check(body, cert, *, branch=(), weight=0, keep=None):
    """Return a lower bound for the program in the specified domain.

    By default this covers the whole certificate. For a separate branch
    test fix the signed owners of private product times. A positive owner
    must move, a negative owner must stay. Charge +/-weight on the chosen
    private slot and add back the positive constant. This cancels on the
    branch. The minimum over all choices therefore bounds the branch.
    """
    if sha256(body).hexdigest() != cert["ir_sha256"]:
        raise ValueError("Wrong relay program")
    spec = cert["relay_paths"]
    if any(
        field in cert for field in ("input_routing", "addition_timing", "regrouping")
    ):
        raise ValueError("Conflicting proof scopes")
    p, moved = flatten(core.parse_ir(body.decode()))
    n = len(p.ops)
    if len(moved) and spec.get("stripped_ops") != n:
        raise ValueError("Unspecified relay contraction")
    if "stripped_ops" in spec and spec["stripped_ops"] != n:
        raise ValueError("Relay timeline disagrees with arithmetic")
    k = cert["modeled_tiers"]
    selected = spec["owners"]
    scope = spec["scope"]
    if (
        type(k) is not int
        or not 1 <= k <= 63
        or not isinstance(selected, list)
        or any(type(v) is not int or not 0 <= v < 768 for v in selected)
        or len(set(selected)) != len(selected)
        or scope not in ("raw", "sums", "both")
    ):
        raise ValueError("Invalid path scope")

    def enabled(v):
        return (scope == "both" or (v < 512) == (scope == "raw")) and (
            not selected or v in selected
        )

    tree = cert.get("input_trees", dict(first=0, count=0))
    first, count = tree["first"], tree["count"]
    if (
        set(tree) != {"first", "count"}
        or type(first) is not int
        or type(count) is not int
        or not 0 <= first < 512
        or not int("input_trees" in cert) <= count <= 512
    ):
        raise ValueError("Invalid tree scope")
    forks = spec.get("fork_inputs", [])
    if (
        not isinstance(forks, list)
        or any(type(v) is not int or v < 0 or v >= 512 for v in forks)
        or len(set(forks)) != len(forks)
        or (forks and count != 512)
    ):
        raise ValueError("Invalid fork input scope")
    if "unlimited" in spec and (spec["unlimited"] is not True or not forks or k > 30):
        raise ValueError("Invalid unrestricted input list")
    if "input_paths" in spec and (spec["input_paths"] is not True or not count):
        raise ValueError("Invalid input path scope")
    if set(spec) - {
        "owners",
        "scope",
        "expanded_prices",
        "input_paths",
        "fork_inputs",
        "unlimited",
        "stripped_ops",
        "motion",
        "sites",
    }:
        raise ValueError("Unknown relay scope")
    slots = []
    products = carry = False
    traffic = []
    limit = 1
    if "motion" in spec:
        moving = spec["motion"]
        if (
            scope != "sums"
            or selected
            or count != 512
            or forks
            or spec.get("input_paths")
            or not isinstance(moving, dict)
            or set(moving) - {"moves_per_input"} != {"slots", "products", "carry", "traffic"}
        ):
            raise ValueError("Invalid moving reduction scope")
        slots = moving["slots"]
        products = moving["products"]
        carry = moving["carry"]
        traffic = moving["traffic"]
        if "moves_per_input" in moving:
            limit=moving["moves_per_input"]
            if type(limit) is not int or not 1<=limit<=16 or products is not True:
                raise ValueError("Invalid moving request limit")
        if (
            not isinstance(slots, list)
            or not slots
            or any(
                not isinstance(row, list)
                or len(row) != 2
                or any(type(t) is not int for t in row)
                for row in slots
            )
            or type(products) is not bool
            or type(carry) is not bool
            or not isinstance(traffic, list)
        ):
            raise ValueError("Invalid execution time domain")
    sites=spec.get("sites",[])
    if "sites" in spec and (
        scope!="sums" or selected or not isinstance(sites,list) or not sites
        or any(not isinstance(row,list) or len(row)!=2 or any(type(i) is not int for i in row)
            or not 0<=row[0]<n or not 0<=row[1]<512 or (row[1]-first)%512>=count for row in sites)
    ):
        raise ValueError("Invalid optional copy domain")
    rules, permitted, project, lift = timedproof.schedule(p, slots, products, carry,sites=sites)
    m = len(project) - 1
    shifted = {
        t
        for owner, choices in permitted.items()
        if p.ops[owner - 1].code == "mul"
        for t in choices
        if t != lift[owner]
    }
    seen = set()
    for entry in traffic:
        if (
            not isinstance(entry, list)
            or len(entry) != 4
            or any(type(v) is not int for v in entry)
        ):
            raise ValueError("Malformed port price")
        t, port, _, d = entry
        if d <= 0 or t not in shifted or port not in (0, 1) or (t, port) in seen:
            raise ValueError("Invalid moved operand port")
        seen.add((t, port))
    prices = _prices(cert["capacity_prices"], k, n)
    rows = spec["expanded_prices"]
    combined = defaultdict(Fraction)
    expanded = _prices(rows, k, 2 * m)
    for (z, t), value in expanded.items():
        combined[z, project[t // 2]] += value
    if prices != combined:
        raise ValueError("Projection of relay prices differs")
    unit = math.lcm(*(row[3] for table in (rows, traffic) for row in table))
    fee = [[0] * (m + 2) for _ in range(k + 2)]
    total = 0
    for (z, t), value in expanded.items():
        charge = value.numerator * (unit // value.denominator)
        fee[z][t // 2 + 1] += charge
        total -= (2 * z - 1) * charge
    fee = [list(accumulate(row)) for row in fee]
    life = core.lifetimes(p)
    paths = Paths(m, k, unit, rows)

    def fixed(a, b, w):
        return min(z * w * unit + fee[z][b] - fee[z][a] for z in range(1, k + 2))

    groups = sumproof._groups(p)
    additions = {i for i, op in enumerate(p.ops, 1) if op.code == "add"}
    credit = [0] * (m + 2)
    link = {}
    for t, port, num, d in traffic:
        link[t, port] = num * (unit // d)
        credit[t] += link[t, port]

    @lru_cache(None)
    def single(a, b):
        return paths.price(a, (b,))

    def direct(a, b):
        return fixed(a, b, 1)

    if keep is not None:
        if branch or weight or not (products and carry):
            raise ValueError("Joint pricing requires unconditioned paired shifts")
        from .coverproof import table

        return table(
            p, slots, keep, permitted, unit, lift, rules, additions, single, fee, total,sites=sites,limit=limit
        )
    if branch:
        if type(weight) is not int or weight <= 0:
            raise ValueError("Invalid branch weight")
        fixed_products = set()
        for value in branch:
            if type(value) is not int or abs(value) in fixed_products:
                raise ValueError("Invalid branch condition")
            idx = abs(value)
            fixed_products.add(idx)
            options = [t for t in permitted.get(idx, ()) if t in shifted]
            if len(options) != 1:
                raise ValueError("Expected one private time for a product")
            delta = weight * unit * (1 if value > 0 else -1)
            credit[options[0]] += delta
            total += max(0, delta)
    for j, values in enumerate(groups, 512):
        if not enabled(j) and moved.intersection(values):
            raise ValueError("Proof excludes a transfer used by its parent")
        total += timedproof.reverse_price(
            rules[j - 512],
            lift,
            additions,
            carry,
            single if enabled(j) else direct,
            credit,
        )

    tag = list(p.inputs)
    carriers = [[v] for v in p.inputs]
    demands = defaultdict(list)
    events = [[] for _ in p.inputs]
    for t, op in enumerate(p.ops, 1):
        if op.code in ("copy", "mul"):
            for v in op.src:
                demands[v].append(lift[t])
                events[tag[v]].append((lift[t], op.code == "copy"))
        if op.code == "copy":
            original = tag[op.src[0]]
            tag.append(original)
            carriers[original].append(op.dest)
        else:
            tag.append(None)
    # Each newly offered time has an odd transfer epoch before it.
    # This optional input read never changes the original demand list.
    copies=[[] for _ in p.inputs]
    motion_gaps=[slot[0] for slot in slots]
    for j,(gap,r) in enumerate(sites,1):
        # Arithmetic shifts come after the raw copies in a shared gap.
        t=gap+j+bisect_left(motion_gaps,gap)
        if not lift[gap]<t<lift[gap+1]:
            raise ValueError("Invalid virtual copy epoch")
        events[r].append((t,True))
        copies[r].append((t,True))
    arbitrary = any_copies(k, m, rows, unit, events, forks) if spec.get("unlimited") else {}
    for r, values in enumerate(carriers):
        if sites:
            events[r].sort()
        if (
            sum(not copy for _, copy in events[r]) != 16
            or events[r][-1][1]
            or any(not demands[v] for v in values)
        ):
            raise ValueError("Incomplete input usage")
        cost = sum(fixed(lift[a], lift[b], w) for a, b, w in (life[v] for v in values))
        if enabled(r):
            cost = min(
                cost, sum(paths.price(lift[life[v][0]], demands[v]) for v in values)
            )
        if (r - first) % 512 < count:
            if r in arbitrary:
                cost = min(cost, arbitrary[r])
            elif r in forks:
                from . import forkproof

                cost = min(
                    cost,
                    forkproof.price(paths, [t for t, copy in events[r] if not copy]),
                )
            elif spec.get("input_paths"):
                cost = min(
                    cost, paths.price(0, [t for t, copy in events[r] if not copy])
                )
            cost = treeproof._reduce(events[r], fee, unit, cost)
        total += cost
    if products:
        total -= timedproof.requests(p, lift, permitted, link, fee[1:-1], unit,copies=copies,limit=limit)
    return Fraction(total, unit)
