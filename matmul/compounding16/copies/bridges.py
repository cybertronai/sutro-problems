"""Resupply distant product groups from a capture in an earlier group."""

import itertools

from matmul.constructive16.panel_search.donors import UNIT, Plan
from matmul.constructive16.tree_pricing.catalogue import compact


def bridge(raw, plan, requests):
    """Reconnect all later descendants crossing a gap to a fresh or retained copy.

    A short-lived cheap stage early in a cluster can capture the input for a
    much later cluster, even as the earlier cluster continues to read another
    copy. This can avoid a second or third read at the root's expensive tier.
    """
    birth, parents, edges, tiers = plan.births, plan.parent, plan.edges, plan.tiers
    reads = [[] for _ in birth]
    for i, t in zip(parents, birth[1:], strict=True):
        reads[i].append(t)
    for i, t in zip(edges, requests, strict=True):
        reads[i].append(t)
    for k, (left, right) in enumerate(itertools.pairwise(requests), 1):
        if right - left < 40 * UNIT:
            continue
        middle = (left + right) // 2
        for cut in sorted({left, middle}):
            later = [
                j
                for j, t in enumerate(birth[1:])
                if t > cut and birth[parents[j]] <= cut
            ]
            future = [j for j in range(k, len(requests)) if birth[edges[j]] <= cut]
            if not (later or future):
                continue

            def connect(target, *, later=later, future=future):
                ps = list(parents)
                rs = list(edges)
                for j in later:
                    ps[j] = target
                for j in future:
                    rs[j] = target
                return tuple(ps), tuple(rs)

            p, e = connect(len(birth))
            for src, a in enumerate(birth):
                if a > left:
                    continue
                ps, rs = connect(src)
                yield "bridge", compact(Plan(birth, ps, rs, tiers))
                end = max([a] + [t for t in reads[src] if t <= left])
                for point in sorted({a, end - UNIT, end, left - UNIT, left}):
                    t = point + 1 + 64 * raw + 41
                    if t <= a or t >= right or (later and t >= birth[later[0] + 1]):
                        continue
                    births = birth + (t,)
                    srcs = p + (src,)
                    order = sorted(range(len(births)), key=births.__getitem__)
                    idx = {old: new for new, old in enumerate(order)}
                    q = Plan(
                        tuple(births[i] for i in order),
                        tuple(idx[srcs[i - 1]] for i in order[1:]),
                        tuple(idx[v] for v in e),
                        tuple((tiers + (1,))[i] for i in order),
                    )
                    yield "bridge", compact(q)


def fold(raw, plan, requests):
    """Move a capture onto an earlier source and bypass its former parent.

    This composes two edits at once. In particular a cheap short-lived stage
    near the start of one cluster can stage the next cluster too, replacing
    a second short-lived stage near the cluster's final product.
    """
    birth, parents, edges, tiers = plan.births, plan.parent, plan.edges, plan.tiers
    reads = [[] for _ in birth]
    for i, t in zip(parents, birth[1:], strict=True):
        reads[i].append(t)
    for i, t in zip(edges, requests, strict=True):
        reads[i].append(t)
    for j, p in enumerate(parents, 1):
        if not p:
            continue
        side = [t for t in reads[p] if t != birth[j]]
        if not side:
            continue
        first = min(side)
        for src, a in enumerate(birth):
            if src == p or a >= birth[j] or tiers[src] > tiers[p] + 2:
                continue
            end = max([a] + [x for x in reads[src] if x < birth[j]])
            for target, b in enumerate(birth):
                if target in (p, j) or b >= first or tiers[target] > tiers[p] + 5:
                    continue
                ps = list(parents)
                ps[j - 1] = src
                ps = tuple(target if v == p else v for v in ps)
                rs = tuple(target if v == p else v for v in edges)
                for pos in sorted({a, end - UNIT, end, birth[j] - UNIT}):
                    t = pos + 1 + 64 * raw + 47
                    if t <= a or t >= min(reads[j]):
                        continue
                    births = list(birth)
                    births[j] = t
                    order = sorted(range(len(birth)), key=births.__getitem__)
                    idx = {old: new for new, old in enumerate(order)}
                    q = Plan(
                        tuple(births[i] for i in order),
                        tuple(idx[ps[i - 1]] for i in order[1:]),
                        tuple(idx[v] for v in rs),
                        tuple(tiers[i] for i in order),
                    )
                    yield "fold", compact(q)
