"""Verify prices for input routing with integer arithmetic.

A product operand, or an active copy, has one provider. Each such event is
given a signed price. A provider pays its ordinary adjusted occupancy cost
and the prices of the events it serves. Summed over the whole program these
event prices are constant. If a copy can disappear, an inactive copy pays the
price of its own source event instead. Every event is still charged once.

For one fixed provider, choose any nonempty subset of eligible reads.
Condition on the last one and a storage tier. Every earlier optional event
can be included independently, so the cheapest choice includes those with
a negative adjusted cost. The next unpriced tier dominates all higher ones.
"""
from __future__ import annotations

import math
from collections import defaultdict
from fractions import Fraction
from hashlib import sha256
from itertools import accumulate

from matmul.submissions.search_64431 import core


def _best(start, existing, mandatory, optional, fees, denom, idle):
    """Minimum adjusted fee across all subsets and all positive tiers."""
    best = idle
    possible = sorted(mandatory | optional.keys())
    after = max(mandatory, default=start)
    for end in possible:
        if end < after:
            continue
        required = len(mandatory) + int(end not in mandatory)
        last_price = optional.get(end, 0)
        earlier = [price for t, price in optional.items() if t < end]
        for z, row in enumerate(fees, 1):
            unit = z * denom
            total = required * unit + last_price + row[end] - row[start]
            total += sum(min(0, unit + price) for price in earlier)
            if best is None or total < best:
                best = total
    if best is None or best > existing:
        raise ValueError("Invalid input pricing witness")
    return best


def check(body, cert):
    """Return the possible loss of the original lower bound under rerouting.

    The caller checks the ordinary price bound for the fixed lifetimes and
    the independent difference inequalities for changed addition edges.
    """
    if sha256(body).hexdigest() != cert.get("ir_sha256"):
        raise ValueError("Input prices cover a different program")
    p = core.parse_ir(body.decode())
    lives = core.lifetimes(p)
    route = cert["input_routing"]
    mode = route["mode"]
    if mode not in ("Products", "Relink", "Erase"):
        raise ValueError("Unknown carrier policy")
    first, count = route["first"], route["count"]
    if not 0 <= first < 512 or not 1 <= count <= 512:
        raise ValueError("Invalid input scope")
    active = {(first + i) % 512 for i in range(count)}
    origin = list(p.inputs)
    providers = [[r] for r in p.inputs]
    events = defaultdict(list)
    for t, op in enumerate(p.ops, 1):
        transfer = op.code == "copy"
        if transfer or op.code == "mul":
            for v in op.src:
                r = origin[v]
                if r is None:
                    raise ValueError("Unexpected shared partial")
                events[r].append((t, v, transfer))
        if transfer:
            r = origin[op.src[0]]
            origin.append(r)
            providers[r].append(op.dest)
        else:
            origin.append(None)
    rows = cert["capacity_prices"]
    coupons = route["read_prices"]
    if any(len(row) != 4 or any(type(x) is not int for x in row) or row[3] <= 0 for row in coupons):
        raise ValueError("Bad rational read price")
    denom = math.lcm(*(row[3] for row in rows + coupons))
    fees = [[0] * (len(p.ops) + 2) for _ in range(cert["modeled_tiers"] + 1)]
    for z, t, n, d in rows:
        fees[z - 1][t + 1] += n * (denom // d)
    fees = [list(accumulate(row)) for row in fees]
    prices = {}
    for r, j, n, d in coupons:
        if r not in active or not 0 <= j < len(events[r]) or (r, j) in prices:
            raise ValueError("Invalid or repeated input price")
        if mode == "Products" and events[r][j][2]:
            raise ValueError("Fixed transfers cannot carry a demand price")
        prices[r, j] = n * (denom // d)
    loss = 0
    witnesses = 0
    for r in sorted(active):
        uses = events[r]
        if len(uses) != 15 + len(providers[r]) or len({t for t, _, _ in uses}) != len(uses):
            raise ValueError("Unexpected events per input")
        for v in providers[r]:
            start, end, w = lives[v]
            if not w or w != sum(src == v for _, src, _ in uses):
                raise ValueError("Dead or invalid input provider")
            mandatory = set()
            optional = {}
            idle = None
            existing = min(
                w * z * denom + fee[end] - fee[start]
                for z, fee in enumerate(fees, 1)
            )
            for j, (time, src, is_copy) in enumerate(uses):
                price = prices.get((r, j), 0)
                if v == src:
                    existing += price
                if time <= start:
                    if time == start and mode == "Erase" and is_copy:
                        idle = price
                    continue
                if is_copy and mode == "Products":
                    if v == src:
                        mandatory.add(time)
                else:
                    optional[time] = price
            best = _best(start, existing, mandatory, optional, fees, denom, idle)
            loss += existing - best
            witnesses += best < existing
    return Fraction(loss, denom), witnesses
