"""Verify optimality over address choices and all legal addition regroupings.

All products keep their slots and inputs. Each addition keeps its slot and
output coordinate. The proof permits changing both operands of every add.
This verifier is separate from the Rust assignment solver and its Hungarian
algorithm. It uses exact integer difference constraints on consumption times.
"""
from __future__ import annotations

import math
from hashlib import sha256
from itertools import accumulate

from matmul.submissions.search_64431 import core


def _groups(program):
    origin = list(program.inputs)
    groups = [[] for _ in range(256)]
    tags = {}
    if len(origin) != 512 or len(program.outputs) != 256:
        raise ValueError("Expected a complete 16×16 program")
    for op in program.ops:
        if op.code == "copy":
            parent = origin[op.src[0]]
            if parent is None:
                raise ValueError("Cannot copy partials in this proof")
            origin.append(parent)
            continue
        if op.code == "mul":
            left, right = (origin[v] for v in op.src)
            if left is None or right is None:
                raise ValueError("Products must use inputs or their copies")
            a, b = sorted((left, right))
            if not (a < 256 <= b and a % 16 == (b - 256) // 16):
                raise ValueError("Mismatched product indices")
            group, terms = a // 16 * 16 + b % 16, 1 << (a % 16)
        elif op.code == "add":
            (group, s), (other, t) = (tags[v] for v in op.src)
            if group != other or s & t:
                raise ValueError("Nonclassical reduction")
            terms = s | t
        else:
            raise ValueError("Unsupported instruction in reduction certificate")
        tags[op.dest] = group, terms
        groups[group].append(op.dest)
        origin.append(None)
    for group, value in enumerate(program.outputs):
        if tags[value] != (group, 65535) or len(groups[group]) != 31:
            raise ValueError("Missing or repeated reduction term")
    return groups


def _potential(ends, arcs):
    # For every possible reassignment b -> c of a consumed token, require
    # h[c] - h[b] <= adjusted_price(c) - adjusted_price(b). The potentials
    # cancel in any full matching, including two users at one addition.
    h = dict.fromkeys(ends, 0)
    for _ in range(len(h)):
        moved = False
        for b, c, delta in arcs:
            if h[c] > h[b] + delta:
                h[c] = h[b] + delta
                moved = True
        if not moved:
            break
    if any(h[c] - h[b] > delta for b, c, delta in arcs):
        raise ValueError("Prices do not support all regroupings")
    return h


def check(body, cert):
    """Check that the fixed-lifetime price bound also covers all 256 matchings.

    Call after the ordinary rational price check, which validates the price
    indices, signs, multiplicities and the bound for the original lifetimes.
    """
    if sha256(body).hexdigest() != cert.get("ir_sha256"):
        raise ValueError("Regrouping proof covers a different program")
    program = core.parse_ir(body.decode())
    life = core.lifetimes(program)
    groups = _groups(program)
    k = cert["modeled_tiers"]
    denom = math.lcm(*(row[3] for row in cert["capacity_prices"]))
    costs = [[0] * (len(program.ops) + 2) for _ in range(k)]
    for z, t, n, d in cert["capacity_prices"]:
        costs[z - 1][t + 1] += n * (denom // d)
    fees = [list(accumulate(row)) for row in costs]

    def price(a, b):
        # The next tier has no charge for occupying space and dominates
        # all larger unmodeled tiers for a single read.
        return min((k + 1) * denom, min(
            z * denom + row[b] - row[a] for z, row in enumerate(fees, 1)
        ))

    edges = 0
    for group in groups:
        ends = sorted({life[v][1] for v in group})
        arcs = []
        for v in group:
            a, b, w = life[v]
            if w != 1 or a >= b:
                raise ValueError("All partial sums must be consumed once")
            old = price(a, b)
            for c in ends:
                if c > a and c != b:
                    arcs.append((b, c, price(a, c) - old))
        _potential(ends, arcs)
        edges += len(arcs)
    return dict(groups=len(groups), alternatives=edges)
