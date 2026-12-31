"""A fixed 23-feature digit recognizer for the Model 3 spatial computer.

The instruction generator, numerical interpreter and grid accounting share one
set of v4 instruction templates. RadarAI developed this with OpenAI Codex.
"""

from collections import Counter
from dataclasses import dataclass
import time
import numpy as np


HUB = 124
COLUMNS = 250
N = 10_000
DIGITS = range(10)
PATCH = [(r, c) for r in range(-2, 3) for c in range(-2, 3)]
KEEP = [i for i, (r, c) in enumerate(PATCH) if r * c != 4]
D = len(KEEP)
BOX = [(r, c) for r in range(-3, 4) for c in range(-3, 4)]


@dataclass
class Program:
    count: int
    sections: dict
    inputs: dict
    label: int
    output: int
    sums: list

    def trace(self):
        """Static executable template. Routing and multiplicities come from schedule()."""
        return dict(
            count=self.count,
            sections=self.sections,
            inputs=self.inputs,
            label=self.label,
            output=self.output,
            sums=self.sums,
        )


def build():
    """Allocate logical words. Each arithmetic instruction has an explicit output."""
    sections = {name: [] for name in ("setup", "shape", "learn", "fit", "vote")}
    code = sections["setup"]
    next_cell = 0

    def cell():
        nonlocal next_cell
        address = next_cell
        next_cell += 1
        return address

    def emit(op, dst, *args):
        code.append((op, dst, *args))
        return dst

    def tmp(op, *args):
        return emit(op, cell(), *args)

    def add(a, b):
        return tmp("add", a, b)

    def sub(a, b):
        return tmp("sub", a, b)

    def mul(a, b):
        return tmp("mul", a, b)

    def div(a, b):
        return tmp("div", a, b)

    def reduce_add(terms):
        values = iter(terms)
        acc = next(values)
        for v in values:
            acc = add(acc, v)
        return acc

    constants = {}

    def K(num, den=1):
        key = (num, den)
        if key not in constants:
            target = cell()
            if den == 1:
                sections["setup"].append(("set", target, num))
            else:
                sections["setup"].append(("div", target, K(num), K(den)))
            constants[key] = target
        return constants[key]

    zero, one = K(0), K(1)
    inputs = {(r + 4) * 9 + c + 4: cell() for r, c in BOX}
    pixels = {(r, c): inputs[(r + 4) * 9 + c + 4] for r, c in BOX}
    label, output = cell(), cell()
    sums = []

    def moment():
        address = emit("set", cell(), 0)
        sums.append(address)
        return address

    counts = [moment() for _ in DIGITS]
    means = [[moment() for _ in range(D)] for _ in DIGITS]
    matrices = [{(i, j): moment() for i in range(D) for j in range(i, D)} for _ in DIGITS]
    logterms = [cell() for _ in DIGITS]

    # Image moments and a local correction for translation, slant and scale.
    code = sections["shape"]
    coords = range(-3, 4)
    rows = {r: reduce_add(pixels[r, c] for c in coords) for r in coords}
    cols = {c: reduce_add(pixels[r, c] for r in coords) for c in coords}

    def moment1(values):
        return reduce_add(mul(K(i), sub(values[i], values[-i])) for i in (1, 2, 3))

    def moment2(values):
        return reduce_add(mul(K(i * i), add(values[i], values[-i])) for i in (1, 2, 3))

    mass = add(reduce_add(rows.values()), K(1, 1000))
    mx, my = div(moment1(cols), mass), div(moment1(rows), mass)
    xx, yy = moment2(cols), moment2(rows)
    xy = moment1({r: moment1({c: pixels[r, c] for c in coords}) for r in coords if r})
    shear = div(sub(xy, mul(mul(mx, my), mass)), add(yy, K(3)))
    sx = mul(K(1, 8), sub(div(add(xx, K(3)), add(mass, one)), K(39, 20)))
    sy = mul(K(1, 8), sub(div(add(yy, K(3)), add(mass, one)), K(27, 10)))
    dx = {i: sub(K(i), mx) for i in range(-2, 3)}
    dy = {i: sub(K(i), my) for i in range(-2, 3)}
    lateral = {i: add(mul(mul(dy[i], shear), K(13, 20)), mul(K(3, 5), mx)) for i in dy}
    vertical = {i: add(mul(K(3, 5), my), mul(sy, dy[i])) for i in dy}
    scaled = {i: mul(sx, dx[i]) for i in dx}
    patch = []
    for r, c in PATCH:
        center = pixels[r, c]
        left, right = pixels[r, c - 1], pixels[r, c + 1]
        above, below = pixels[r - 1, c], pixels[r + 1, c]
        ux, uy = add(lateral[r], scaled[c]), vertical[r]
        z = add(add(center, mul(sub(right, left), ux)), mul(sub(below, above), uy))
        twice = add(center, center)
        bend_x = mul(sub(add(right, left), twice), tmp("abs", ux))
        bend_y = mul(sub(add(below, above), twice), tmp("abs", uy))
        patch.append(add(z, mul(K(1, 2), add(bend_x, bend_y))))
    norm = add(div(reduce_add(patch), K(25)), K(19, 100))
    norm = tmp("select", tmp("gt", norm, K(1, 20)), norm, K(1, 20))
    x = [mul(div(patch[i], norm), K(11, 20)) for i in KEEP]

    # Accumulate every class without indirect addressing or data-dependent branches.
    code = sections["learn"]
    t = cell()
    product = cell()
    masks = [tmp("eq", label, K(k)) for k in DIGITS]
    for k in DIGITS:
        emit("add", counts[k], counts[k], masks[k])
    for i in range(D):
        for k in DIGITS:
            emit("mul", t, masks[k], x[i])
            emit("add", means[k][i], means[k][i], t)
        for j in range(i, D):
            emit("mul", product, x[i], x[j])
            for k in DIGITS:
                emit("mul", t, masks[k], product)
                target = matrices[k][i, j]
                emit("add", target, target, t)

    # In-place symmetric sweep. The final matrix is the negative inverse.
    code = sections["fit"]
    a, b, c, v = cell(), cell(), cell(), cell()
    ratios = [cell() for i in range(D)]
    for k in DIGITS:
        mu, matrix = means[k], matrices[k]

        def at(i, j):
            return matrix[min(i, j), max(i, j)]

        emit("select", counts[k], tmp("gt", counts[k], zero), counts[k], one)
        for i in range(D):
            emit("div", mu[i], mu[i], counts[k])
        for i in range(D):
            for j in range(i, D):
                z = at(i, j)
                emit("div", z, z, counts[k])
                emit("mul", a, mu[i], mu[j])
                emit("sub", z, z, a)
                if i == j:
                    emit("add", z, z, K(1, 200))

        emit("set", logterms[k], 0)
        for pivot in range(D):
            diagonal = at(pivot, pivot)
            # Subtract 0.7 times an odd-series approximation to log(32*pivot).
            emit("mul", a, diagonal, K(32))
            emit("sub", b, a, one)
            emit("add", c, a, one)
            emit("div", b, b, c)
            emit("mul", c, b, b)
            emit("copy", v, K(1, 9))
            for n in (7, 5, 3, 1):
                emit("mul", v, v, c)
                emit("add", v, v, K(1, n))
            emit("mul", a, v, b)
            emit("mul", a, a, K(7, 5))
            emit("sub", logterms[k], logterms[k], a)
            rest = [i for i in range(D) if i != pivot]
            for i in rest:
                emit("div", ratios[i], at(i, pivot), diagonal)
            for pos, i in enumerate(rest):
                for j in rest[pos:]:
                    emit("mul", a, ratios[i], at(pivot, j))
                    emit("sub", at(i, j), at(i, j), a)
            for i in rest:
                emit("copy", at(i, pivot), ratios[i])
            emit("div", diagonal, K(-1), diagonal)
        for i in range(D):
            for j in range(i + 1, D):
                emit("add", at(i, j), at(i, j), at(i, j))

    code = sections["vote"]
    diff = [cell() for _ in range(D)]
    best = cell()
    for k in DIGITS:
        mu, matrix = means[k], matrices[k]
        for i in range(D):
            emit("sub", diff[i], x[i], mu[i])
        emit("copy", v, logterms[k])
        for i in range(D):
            emit("mul", b, matrix[i, i], diff[i])
            for j in range(i + 1, D):
                emit("mul", a, matrix[i, j], diff[j])
                emit("add", b, b, a)
            emit("mul", a, b, diff[i])
            emit("add", v, v, a)
        if k == 0:
            emit("copy", best, v)
            emit("copy", output, zero)
        else:
            emit("gt", a, v, best)
            emit("select", best, a, v, best)
            emit("select", output, a, K(k), output)
    return Program(next_cell, sections, inputs, label, output, sums)


OPS = {
    "add": np.add,
    "sub": np.subtract,
    "mul": np.multiply,
    "div": np.divide,
    "abs": np.abs,
    "eq": np.equal,
    "gt": np.greater,
    "select": np.where,
}


def execute(code, memory, reductions=frozenset()):
    """Run a v4 block. Ordered prefix sums preserve binary32 sample order."""
    for op, d, *args in code:
        if op == "set":
            memory[d] = np.float32(args[0])
        elif op == "copy":
            memory[d] = memory[args[0]]
        elif d in reductions:
            assert op == "add" and args[0] == d and memory[d] == 0
            source = memory[args[1]]
            values = np.empty(len(source) + 1, dtype=np.float32)
            values[0] = memory[d]
            values[1:] = source
            memory[d] = np.add.accumulate(values, dtype=np.float32)[-1]
        else:
            operands = [memory[i] for i in args]
            value = OPS[op](*operands)
            memory[d] = np.float32(value) if op in ("eq", "gt") else value


def recognize(p, train_images, train_labels, test_images):
    """Map each record to a lane of an exact host-side vectorized replay."""

    def ingest(images):
        words = np.asarray(images, dtype=np.float32).reshape(len(images), 81)
        for offset, d in p.inputs.items():
            memory[d] = words[:, offset]

    memory = [None] * p.count
    with np.errstate(invalid="raise", divide="raise", over="raise"):
        execute(p.sections["setup"], memory)
        ingest(train_images)
        memory[p.label] = np.asarray(train_labels, dtype=np.float32)
        execute(p.sections["shape"], memory)
        execute(p.sections["learn"], memory, frozenset(p.sums))
        execute(p.sections["fit"], memory)
        ingest(test_images)
        execute(p.sections["shape"], memory)
        execute(p.sections["vote"], memory)
    return memory[p.output].astype(np.int64)


def uses(code):
    """Access counts including repeated operands and both arms of select."""
    counts = Counter()
    for op, d, *args in code:
        counts[d] += 1
        if op != "set":
            counts.update(args)
    return counts


def layout(p, n=N):
    frequencies = Counter()
    reps = dict(setup=1, shape=2 * n, learn=n, fit=1, vote=n)
    for stage, block in p.sections.items():
        for key, count in uses(block).items():
            frequencies[key] += count * reps[stage]
    for dst in p.inputs.values():
        frequencies[dst] += 2 * n
    frequencies[p.label] += n
    frequencies[p.output] += n
    assert len(frequencies) == p.count
    points = sorted(
        (abs(u - 64) + abs(v - 63), u, v)
        for u in range(128)
        for v in range(128)
        if not (32 <= u <= 95 and 32 <= v <= 95)
    )
    # The nearest word in each bottom tile is reserved for tape staging.
    scratch = [None] * p.count
    for a, point in zip(sorted(frequencies, key=lambda a: (-frequencies[a], a)), points[1:]):
        scratch[a] = point
    assert points[0][0] == 32 and len(set(scratch)) == len(scratch) and None not in scratch
    return points[0], scratch


def schedule(p, n=N):
    """Globally serial schedule. All transfers complete before the next instruction."""
    started = time.perf_counter()
    staging, words = layout(p, n)
    d0 = staging[0]
    dist = [s[0] for s in words]
    counts = Counter()
    parts = {}
    reps = dict(setup=1, shape=2 * n, learn=n, fit=1, vote=n)
    operations = Counter()
    for stage, block in p.sections.items():
        accesses = uses(block)
        copies = reps[stage]
        local = sum(2 * dist[k] * v for k, v in accesses.items()) * copies
        cyc = sum(accesses.values()) * copies
        parts[stage] = dict(energy_fJ=local, cycles=cyc)
        counts["compute_local"] += local
        for op, d, *args in block:
            operations[op] += copies

    # Each incoming image has 81 words and a training record has one label.
    # k indexes the concatenated input, with the prescribed k mod 250 striping.
    def transfers(fields, width, offset, outgoing=False):
        union = Counter()
        # A period of 250 records works for either record width.
        for j in range(min(n, COLUMNS)):
            multiplicity = (n - 1 - j) // COLUMNS + 1
            first = offset + j * width
            for pos, a in fields.items():
                port = (first + pos) % COLUMNS
                hops = abs(port - HUB)
                if hops:
                    union["remote_writes"] += multiplicity
                    union["horizontal_links"] += multiplicity * hops
                union["hub_access"] += multiplicity * 2 * dist[a]
        tapes = width * n
        copies = len(fields) * n
        operations["send" if outgoing else "recv"] += tapes
        operations["copy"] += copies
        counts["bottom_links"] += tapes * 64
        counts["tape_local"] += tapes * 2 * d0
        counts["copy_local"] += copies * 2 * d0 + union["hub_access"]
        counts["copy_links"] += union["horizontal_links"] * 256
        energy = (
            tapes * (64 + 2 * d0)
            + copies * 2 * d0
            + union["hub_access"]
            + union["horizontal_links"] * 256
        )
        # A remote write is L+2 cycles replacing one local write cycle.
        cycles = tapes * 2 + copies * 2 + union["horizontal_links"] + union["remote_writes"]
        return dict(
            energy_fJ=energy,
            cycles=cycles,
            word_count=tapes,
            copies=copies,
            remote_writes=union["remote_writes"],
            link_distance=union["horizontal_links"],
        )

    parts["train_tapes"] = transfers({**p.inputs, 81: p.label}, 82, 0)
    parts["test_tapes"] = transfers(p.inputs, 81, 82 * n)
    parts["output_tapes"] = transfers({0: p.output}, 1, 0, True)
    energy = sum(v["energy_fJ"] for v in parts.values())
    cycles = sum(v["cycles"] for v in parts.values())
    assert energy == sum(counts.values())
    return dict(
        energy_fJ=energy,
        word_node_hops=energy,
        time_ns=cycles,
        grid_mJ=energy / 1e12,
        grid_ms=cycles / 1e6,
        active_processors=COLUMNS,
        peak_scratch_bytes=4 * (COLUMNS + p.count),
        hub_words=p.count + 1,
        staging=staging,
        sections=parts,
        energy_components=dict(counts),
        instructions=dict(operations),
        time_to_score_s=time.perf_counter() - started,
    )
