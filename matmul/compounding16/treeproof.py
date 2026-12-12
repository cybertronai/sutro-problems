"""Independent, integer-only proof for optional input copies.

This verifier uses the original IR parser and scans from the *last*
product back to the inputs. Its frontier is a sorted tuple of tiers that
have future consumers but whose definitions have not yet been reached.
A retained copy consumes one member of that tuple and needs a supplier.
An erased copy does neither.

Fixing the nonnegative occupancy prices separates the inputs. For any one
input choose an optimum with the fewest active copies, breaking further
ties by lexicographically smallest tiers. Overlapping copies in one tier
could be merged, removing a positive-cost read. Any source other than
the cheapest available could be replaced by it, shortening or removing
the old source. Each lifetime therefore uses the least tier attaining
minimum adjusted cost for its own birth, last read and number of reads.
Reassigning that one tier alone is allowed in the price relaxation.
"""
from __future__ import annotations

import math
from collections import defaultdict
from fractions import Fraction
from hashlib import sha256
from itertools import accumulate

from matmul.submissions.search_64431 import core


def _reduce(events, fee, unit, incumbent, copy_fee=0):
    """Minimum adjusted fee, truncated at a feasible incumbent."""
    n = len(events)
    k = len(fee) - 1
    birth = [set() for _ in range(n + 1)]
    expire = [set() for _ in range(n)]
    possible = [set() for _ in range(n)]
    copies = [0]
    for _, optional in events:
        copies.append(copies[-1] + optional)
    for i in range(n):
        if i and not events[i - 1][1]:
            continue
        a = events[i - 1][0] if i else 0
        for j in range(i, n):
            b = events[j][0]
            base = [row[b] - row[a] for row in fee]
            choices = set()
            for reads in range(1, j + 2 - i):
                step = reads * unit
                z = min(range(1, k + 1), key=lambda tier: tier * step + base[tier])
                choices.add(z)
                if z == 1:  # Higher read counts only favor the cheapest tier.
                    break
            birth[i].update(choices)
            expire[j].update(choices)
            for x in range(i, j + 1):
                possible[x].update(choices)
    # Work backwards. At most one incarnation can expire on a read.
    frontier = {(): 0}
    for i in range(n - 1, -1, -1):
        if not frontier:
            return incumbent
        end, transfer = events[i]
        start = events[i - 1][0] if i else 0
        rent = [row[end] - row[start] for row in fee]
        # Eliminate a newly born value before pricing its source.
        active = {}
        if transfer:
            prev = frontier.copy()
            for tiers, cost in frontier.items():
                for j, z in enumerate(tiers):
                    if z in birth[i + 1]:
                        left = tiers[:j] + tiers[j + 1:]
                        if cost + copy_fee < active.get(left, incumbent):
                            active[left] = cost + copy_fee
        else:
            prev = {}
            active = frontier
        endings = sorted(expire[i])
        for live, cost in active.items():
            first = live[0] if live else k + 1
            if live:
                charge = cost + first * unit
                if charge < prev.get(live, incumbent):
                    prev[live] = charge
            if len(live) <= copies[i]:
                for z in endings:
                    if z >= first:
                        break
                    option = (z,) + live
                    charge = cost + z * unit
                    if charge < prev.get(option, incumbent):
                        prev[option] = charge
        before = {}
        prefix_products = i - copies[i]
        for live, cost in prev.items():
            if not live or len(live) > 1 + copies[i] or not possible[i].issuperset(live):
                continue
            cost += sum(rent[z] for z in live)
            # At least m-1 earlier transfers must create m survivors.
            if cost + (prefix_products + len(live) - 1) * unit < incumbent:
                before[live] = cost
        frontier = before
    return min((v for (z,), v in frontier.items() if z in birth[0]), default=incumbent)


def check(body, cert):
    """Loss relative to the ordinary bound at the same rational prices."""
    if sha256(body).hexdigest() != cert.get("ir_sha256"):
        raise ValueError("Tree prices cover a different program")
    spec = cert["input_trees"]
    first, count = spec["first"], spec["count"]
    if type(first) is not int or type(count) is not int or not 0 <= first < 512 or not 1 <= count <= 512:
        raise ValueError("Invalid tree scope")
    if "input_routing" in cert:
        raise ValueError("Ambiguous input proof")
    p = core.parse_ir(body.decode())
    lives = core.lifetimes(p)
    origin = list(p.inputs)
    providers = [[r] for r in p.inputs]
    events = [[] for _ in p.inputs]
    for t, op in enumerate(p.ops, 1):
        copy = op.code == "copy"
        if copy or op.code == "mul":
            for v in op.src:
                r = origin[v]
                if r is None:
                    raise ValueError("Unexpected shared partial")
                events[r].append((t, copy))
        if copy:
            r = origin[op.src[0]]
            origin.append(r)
            providers[r].append(op.dest)
        else:
            origin.append(None)
    sites = spec.get("sites", [])
    rows = cert["capacity_prices"]
    lift = list(range(len(p.ops)+2))
    if sites:
        base = {}
        for z,t,n,d in rows:
            base[z,t]=Fraction(n,d)
        extended = spec["expanded_prices"]
        project = [0]
        added=[[] for _ in range(512)]
        j=0
        for t in range(len(p.ops)):
            while j<len(sites) and sites[j][0]==t:
                gap,r=sites[j]
                if type(gap) is not int or type(r) is not int or not 0<=r<512 or (r-first)%512>=count:
                    raise ValueError("Invalid input site")
                if gap>=events[r][-1][0]:
                    raise ValueError("Site cannot serve any product")
                added[r].append((len(project),True))
                project.append(t)
                j+=1
            lift[t+1]=len(project)
            project.append(t+1)
        if j!=len(sites):
            raise ValueError("Unsorted or out-of-range copy slots")
        lift[-1]=len(project)
        collapse=defaultdict(Fraction)
        seen=set()
        for row in extended:
            if len(row)!=4 or any(type(v) is not int for v in row):
                raise ValueError("Non-integer expanded price")
            z,t,n,d=row
            if (z,t) in seen or not 1<=z<=cert["modeled_tiers"] or not 0<=t<len(project) or n<0 or d<=0:
                raise ValueError("Invalid expanded price")
            seen.add((z,t))
            collapse[z,project[t]]+=Fraction(n,d)
        if collapse!=base:
            raise ValueError("Price projection mismatch")
        for r in range(512):
            events[r]=sorted(added[r]+[(lift[t],copy) for t,copy in events[r]])
        rows=extended
    unit = math.lcm(*(row[3] for row in rows))
    fee = [[0] * (len(p.ops) + len(sites) + 2) for _ in range(cert["modeled_tiers"] + 2)]
    for z, t, n, d in rows:
        fee[z][t + 1] += n * (unit // d)
    fee = [list(accumulate(row)) for row in fee]
    loss = witnesses = 0
    for i in range(count):
        r = (first + i) % 512
        seen = events[r]
        if sum(not copy for _,copy in seen)!=16 or len(set(seen)) != len(seen) or seen[-1][1]:
            raise ValueError("Invalid input schedule")
        old = 0
        for v in providers[r]:
            a,b,w = lives[v]
            a,b=lift[a],lift[b]
            if not w or b <= a:
                raise ValueError("Unused carrier")
            old += min(w * z * unit + fee[z][b] - fee[z][a] for z in range(1, len(fee)))
        new = _reduce(seen, fee, unit, old)
        loss += old - new
        witnesses += old > new
    return Fraction(loss, unit), witnesses
