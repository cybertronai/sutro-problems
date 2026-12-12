"""Exact lower bounds for every assignment of a few product moves.

Rust uses bucket elimination. This check enumerates legal choices in
connected components. Two choices interact if they belong to the same
output or if either input is shared. At a fixed price vector nothing
else couples components. A bit is shared by the two input trees and
the entire output reduction, so port prices cancel identically.
"""

from __future__ import annotations

from collections import defaultdict
from fractions import Fraction
from bisect import bisect_left
from itertools import combinations

from . import timedproof, treeproof


def combine(moves, keep, base, terms, conflicts):
    """Minimize each component, then combine the selected bit costs."""
    graph = {v: set() for v in moves}
    for keys, _ in terms:
        for i, j in combinations(keys, 2):
            graph[i].add(j)
            graph[j].add(i)
    for i, j in conflicts:
        graph[i].add(j)
        graph[j].add(i)
    costs = [base] * (1 << len(keep))
    sizes = []
    feasible = 1
    while graph:
        pending = [min(graph)]
        group = set()
        while pending:
            i = pending.pop()
            if i not in group:
                group.add(i)
                pending.extend(graph.pop(i))
        sizes.append(len(group))
        if len(group) > 19:
            raise ValueError("Large shift component requires a different exact check")
        weights = {v: 1 << i for i, v in enumerate(sorted(group))}
        forbid = [weights[i] + weights[j] for i, j in conflicts if i in group]
        factors = [
            ([weights[v] for v in keys], cost)
            for keys, cost in terms
            if keys[0] in group
        ]
        shared = [(weights[v], 1 << i) for i, v in enumerate(keep) if v in group]
        project = sum(x for _, x in shared)
        exact = {}
        count = 0
        for selection in range(1 << len(group)):
            if any(selection & pair == pair for pair in forbid):
                continue
            count += 1
            r = sum(x for m, x in shared if selection & m)
            fee = 0
            for ids, values in factors:
                code = sum(1 << j for j, v in enumerate(ids) if v & selection)
                if values[code] is None:break
                fee += values[code]
            else:
                exact[r] = min(exact.get(r, fee), fee)
                continue
            count-=1
        feasible *= count
        for i, score in enumerate(costs):
            if score is not None:
                low = exact.get(i & project)
                costs[i] = None if low is None else score + low
    return costs, feasible, sorted(sizes, reverse=True)


def table(p, slots, keep, permitted, unit, lift, rules, additions, price, fee, base,*,sites=(),limit=1):
    """The operation indices in keep are one-based in the contracted IR."""
    moves = {a for _, a in slots[::2]}
    if (
        len(moves) * 2 != len(slots)
        or len(keep) > 16
        or len(keep) != len(set(keep))
        or set(keep) - moves
        or any(len(permitted[t]) != 2 for _, t in slots)
    ):
        raise ValueError("Require one alternative per distinct product")
    terms = []
    conflicts = set()
    original = [[] for _ in p.inputs]
    options = defaultdict(list)
    owner = list(p.inputs)
    for t, op in enumerate(p.ops, 1):
        if op.code == "copy":
            tag = owner[op.src[0]]
            original[tag].append((lift[t], True))
            owner.append(tag)
        else:
            owner.append(None)
            if op.code == "mul":
                for v in op.src:
                    tag = owner[v]
                    if t in moves:
                        options[tag].append((t, len(original[tag])))
                    original[tag].append((lift[t], False))
    if sum(map(len, options.values())) != 2 * len(moves):
        raise ValueError("Missing operand in movement table")

    def tree(events):
        # The input may remain in the first unpriced tier until its
        # sixteenth product read. Erasing every copy is always feasible.
        if sum(not copy for _, copy in events) != 16:
            raise ValueError("Missing input use")
        return treeproof._reduce(events, fee, unit, 16 * (len(fee) - 1) * unit)

    # The raw choices precede any arithmetic shifts in the same gap.
    moving_gaps=[g for g,_ in slots]
    proposed=defaultdict(list)
    for j,(gap,tag) in enumerate(sites,1):
        t=gap+j+bisect_left(moving_gaps,gap)
        if not lift[gap]<t<lift[gap+1]:
            raise ValueError("Invalid copy site")
        proposed[tag].append((t,True))
    for tag in p.inputs:
        common=original[tag]+proposed[tag]
        if max(common)[1]:
            raise ValueError("Input can only be copied before its final use")
        ordinary=tree(sorted(common))
        base+=ordinary
        opts=options[tag]
        if not opts:continue
        if limit==1:
            for (u,_),(v,_) in combinations(opts,2):
                conflicts.add(tuple(sorted((u,v))))
        values=[None]*(1<<len(opts))
        values[0]=0
        for n in range(1,min(limit,len(opts))+1):
            for chosen in combinations(range(len(opts)),n):
                event=common.copy()
                for j in chosen:
                    t,idx=opts[j]
                    (alt,)=set(permitted[t])-{lift[t]}
                    event[idx]=(alt,False)
                event.sort()
                while event[-1][1]:event.pop()
                values[sum(1<<j for j in chosen)]=tree(event)-ordinary
        terms.append(([t for t,_ in opts],values))
    credits = [0] * (lift[-1] + 1)
    for row in rules:
        ids = [t for t, *_ in row if t in moves]
        costs = []
        if len(ids) > 8:
            raise ValueError("Output table too large")
        for selection in range(1 << len(ids)):
            fixed = set()
            for j, t in enumerate(ids):
                if selection & (1 << j):
                    fixed.update([t, t + 1])
            one = []
            for a, b, depth, choices in row:
                if a in fixed:
                    (when,) = set(choices) - {lift[a]}
                else:
                    when = lift[a]
                one.append((a, b, depth, [when]))
            costs.append(
                timedproof.reverse_price(one, lift, additions, False, price, credits)
            )
        if ids:
            terms.append((ids, costs))
        else:
            base += costs[0]
    scores, count, sizes = combine(moves, keep, base, terms, conflicts)
    return dict(
        cost=[None if x is None else Fraction(x, unit) for x in scores],
        conflicts=len(conflicts),
        count=count,
        components=sizes,
        original=Fraction(base + sum(values[0] for _, values in terms), unit),
    )
