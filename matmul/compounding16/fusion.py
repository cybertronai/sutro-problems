"""Independently recover the aligned donor graph and every selected read.

Only the selected lifetime at each position is recorded. Replaying a
recombination needs the ordered donors but no optimization library.
"""

from __future__ import annotations

from collections import defaultdict
from functools import lru_cache
import json

from matmul.submissions.search_64431 import core


def check_sources(data, programs):
    recipes = {r["child"]: r for r in data.get("fusions", ())}
    assert len(recipes) == len(data.get("fusions", ()))
    donors = defaultdict(list)
    for row in data.get("fusion_sources", ()):
        target = row["child"]
        assert target in recipes and len(donors[target]) == row["part"]
        donor = row["donor"]
        assert donor not in donors[target]
        assert programs[donor]["seq"] < programs[target]["seq"]
        donors[target].append(donor)
    for target, r in recipes.items():
        src = donors[target]
        assert 2 <= len(src) <= 26 and src[0] == programs[target]["parent"]
        assert 0 <= r["alignment"] < 16
        assert set(r["choices"]) <= set(".*" + "ABCDEFGHIJKLMNOPQRSTUVWXYZ"[: len(src)])
        assert len(json.loads(r["changes"])) == r["choices"].count("*")
        assert len(r["choices"]) - r["choices"].count(".") == 512 + sum(
            programs[target]["operations"].values()
        )
    assert all(
        r["sha"] in recipes for r in programs.values() if r["lane"] == "rust_fusion"
    )
    return donors


@lru_cache(maxsize=6)
def script(body):
    p = core.parse_ir(body.decode())
    keys = []
    owner = list(range(512))
    uses = [[] for _ in p.assignment]
    for op in p.ops:
        a = owner[op.src[0]]
        if op.code == "mul":
            b = owner[op.src[1]]
            assert 0 <= a < 256 <= b < 512 and a % 16 == b // 16 - 16
            target = a // 16 * 16 + b % 16
            owner.append(target + 512)
            keys.append(target * 16 + a % 16)
        elif op.code == "add":
            assert a == owner[op.src[1]] and a >= 512
            owner.append(a)
            keys.append(4864 + a - 512)
        else:
            assert op.code == "copy"
            owner.append(a)
            keys.append(4096 + a)
        for i, k in enumerate(op.src):
            uses[k].append((op.dest, i if op.code == "mul" else 0))
    for g, v in enumerate(p.outputs):
        uses[v].append((-1 - g, 0))
    plans = [(core.cost(p.assignment[i]), links) for i, links in enumerate(uses)]
    return keys, plans


def anchors(left, right, mode):
    """Longest common subsequence by weight with a sparse range maximum."""
    # A range tree stores (total match weight, order of last update)
    # so a tied predecessor is the latest one in the same scan order.
    size = 1 << len(right).bit_length()
    best = [(0, 0)] * (2 * size)
    linked = [None]
    locations = defaultdict(list)
    for j, key in enumerate(right):
        locations[key].append(j)
    w = [(15, 4, 2), (4, 4, 4), (12, 3, 7), (32, 2, 1)][mode % 4]
    for i, key in enumerate(left):
        gain = w[0 if key < 4096 else 1 if key >= 4864 else 2]
        for j in reversed(locations[key]):
            high = (0, 0)
            k = size + j
            while k > 1:
                if k % 2:
                    high = max(high, best[k - 1])
                k //= 2
            value = (high[0] + gain, len(linked))
            linked.append((i, j, high[1]))
            k = size + j
            while k and value > best[k]:
                best[k] = value
                k //= 2
    pairs = []
    ref = best[1][1]
    while ref:
        i, j, ref = linked[ref]
        pairs.append((i, j))
    return list(reversed(pairs))


def align(scripts, mode):
    keys = []
    paths = []
    for nxt, _ in scripts:
        before = []
        after = []
        output = []
        a = b = 0
        for stop, end in [*anchors(keys, nxt, mode), (len(keys), len(nxt))]:
            # Order the unshared events by their normalized positions.
            def order(i, n, side):
                if mode // 4 < 2:
                    return (side ^ (mode // 4), i)
                return (i * n, side ^ int(mode // 4 == 3))

            gap = [(order(i - a + 1, end - b + 1, 0), 0, i) for i in range(a, stop)]
            gap += [(order(j - b + 1, stop - a + 1, 1), 1, j) for j in range(b, end)]
            for _, side, i in sorted(gap):
                (after if side else before).append(len(output))
                output.append((nxt if side else keys)[i])
            if stop < len(keys):
                assert keys[stop] == nxt[end]
                before.append(len(output))
                after.append(len(output))
                output.append(keys[stop])
            a, b = stop + 1, end + 1
        paths = [[before[i] for i in path] for path in paths] + [after]
        keys = output
    return keys, [[*range(512), *(512 + i for i in p)] for p in paths]


def recover(recipe, donors):
    scripts = [script(body) for body in donors]
    keys, paths = align(scripts, recipe["alignment"])
    size = len(keys) + 512
    assert len(recipe["choices"]) == size
    changes = iter(json.loads(recipe["changes"]))
    inputs = [[] for _ in range(size + 256)]
    tiers = {}
    for d, ((_, plans), path) in enumerate(zip(scripts, paths, strict=True)):
        for t, (tier, links) in zip(path, plans, strict=True):
            if recipe["choices"][t] == chr(65 + d):
                assert t not in tiers
                tiers[t] = tier
                for pos, port in links:
                    u = path[pos] if pos >= 0 else size - 1 - pos
                    assert u > t
                    inputs[u].append((port, t))
    for t, code in enumerate(recipe["choices"]):
        if code == "*":
            pos, tier, links = next(changes)
            assert t == pos and t not in tiers and 1 <= tier <= 68 and links
            tiers[t] = tier
            for u, port in links:
                assert t < u < len(inputs) and port in (0, 1)
                inputs[u].append((port, t))
        assert (code == ".") == (t not in tiers)
    assert next(changes, None) is None
    ids = {i: i for i in range(512)}
    ops = []
    price = [tiers[i] for i in range(512)]
    for t, key in enumerate(keys, 512):
        if t not in tiers:
            assert not inputs[t]
            continue
        args = sorted(inputs[t])
        if key < 4096:
            code = "mul"
            assert [v[0] for v in args] == [0, 1]
        elif key < 4864:
            code = "copy"
            assert [v[0] for v in args] == [0]
        else:
            code = "add"
            assert [v[0] for v in args] == [0, 0]
        ids[t] = len(price)
        price.append(tiers[t])
        ops.append(core.Op(ids[t], code, tuple(ids[k] for _, k in args)))
    assert all(len(pool) == 1 and pool[0][0] == 0 for pool in inputs[size:])
    p = core.Program(
        tuple(range(512)), ops, tuple(ids[pool[0][1]] for pool in inputs[size:]), {}
    )
    return core.emit(p, core.color_tiers(p, price)).encode()


def replay(data, bodies):
    sources = defaultdict(list)
    for row in data.get("fusion_sources", ()):
        sources[row["child"]].append(row["donor"])
    count = 0
    for recipe in data.get("fusions", ()):
        key = recipe["child"]
        if key in bodies:
            raw = recover(recipe, [bodies[k] for k in sources[key]])
            if raw != bodies[key]:
                raise ValueError(f"Incorrect lifetime selection for {key}")
            count += 1
    return count
