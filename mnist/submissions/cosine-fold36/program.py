"""Generate straight-line, data-independent ISA v4 blocks. All cell IDs are 1-based."""

from collections import Counter
from math import cos, pi, sqrt
from pathlib import Path
from struct import pack

N, D, CLASSES = 10_000, 36, 10
HUB, COLS, PITCH, CAP = 124, 250, 128, 12_288
OPS = ("set", "copy", "add", "sub", "mul", "div", "eq", "lt", "ge", "select")
ARITY = (0, 1, 2, 2, 2, 2, 2, 2, 2, 3)
REPEATS = {"setup": 1, "project": 2 * N, "learn": N, "fit": 1, "classify": N}
MAGIC = 0x43463336


class Program:
    """A counted static store, with immediates materialized in setup."""

    def __init__(self):
        self.n = 0
        self.blocks = {name: [] for name in REPEATS}
        self.constants = {}
        self.current = "setup"

    def cells(self, size):
        base = self.n + 1
        self.n += size
        return list(range(base, base + size))

    def cell(self):
        return self.cells(1)[0]

    def emit(self, op, dst, *args):
        code = OPS.index(op)
        if len(args) != (1 if op == "set" else ARITY[code]):
            raise ValueError(op)
        self.blocks[self.current].append((code, dst, *args, *([0] * (3 - len(args)))))

    def k(self, numerator, denominator=1):
        key = numerator, denominator
        if key not in self.constants:
            saved, self.current = self.current, "setup"
            dst = self.constants[key] = self.cell()
            if denominator == 1:
                self.emit("set", dst, numerator)
            else:
                self.emit("div", dst, self.k(numerator), self.k(denominator))
            self.current = saved
        return self.constants[key]

    def generate(self):
        self.pixels, self.label = self.cells(81), self.cell()
        self.z, self.winner = self.cells(D), self.cell()
        self.nclass = self.cells(CLASSES)
        self.means = [self.cells(D) for _ in range(CLASSES)]
        self.scatter = [[self.cells(i + 1) for i in range(D)] for _ in range(CLASSES)]
        self.offset = self.cells(CLASSES)
        for c in range(CLASSES):
            self.emit("set", self.nclass[c], 0)
            for slot in self.means[c]:
                self.emit("set", slot, 0)
            for row in self.scatter[c]:
                for slot in row:
                    self.emit("set", slot, 0)
        self.tmp = self.cells(13)
        self.delta, self.ratio = self.cells(D), [0] + self.cells(D - 1)
        self.current = "project"
        self.project()
        self.current = "learn"
        self.learn()
        self.current = "fit"
        self.fit()
        self.current = "classify"
        self.classify()
        if self.n >= CAP:
            raise ValueError("hub overflows reserved ingress")
        return self

    def project(self):
        emit, k = self.emit, self.k
        temp = [self.cells(6) for _ in range(9)]
        paired, product, total, gain = self.tmp[:4], *self.tmp[4:7]

        def line(src, dst, row=None):
            # Round only the left half, then reflect with known parity.
            for parity, op in enumerate(("add", "sub")):
                for j in range(4):
                    emit(op, paired[j], src[j], src[8 - j])
                terms = paired if parity else [*paired, src[4]]
                for f in range(parity, 6, 2):
                    if f == 0:
                        emit("add", dst[f], terms[0], terms[1])
                        for term in terms[2:]:
                            emit("add", dst[f], dst[f], term)
                        if row is not None:
                            if row == 0:
                                emit("copy", total, dst[f])
                            else:
                                emit("add", total, total, dst[f])
                        emit("mul", dst[f], dst[f], k(round(32768 / 3), 32768))
                        continue
                    first = True
                    for j, term in enumerate(terms):
                        w = round(32768 * sqrt(2 / 9) * cos((2 * j + 1) * f * pi / 18))
                        if w:
                            emit("mul", dst[f] if first else product, term, k(w, 32768))
                            if not first:
                                emit("add", dst[f], dst[f], product)
                            first = False

        for row in range(9):
            line(self.pixels[row * 9 : (row + 1) * 9], temp[row], row)
        for col in range(6):
            line([r[col] for r in temp], self.z[col::6])
        emit("add", gain, total, k(6))
        emit("div", gain, k(16), gain)
        for slot in self.z:
            emit("mul", slot, slot, gain)

    def safe_count(self, c):
        positive, den = self.tmp[11:13]
        self.emit("ge", positive, self.nclass[c], self.k(1))
        self.emit("select", den, positive, self.nclass[c], self.k(1))
        return den

    def learn(self):
        emit, k = self.emit, self.k
        gate, a, b, scaled, product = self.tmp[:5]
        v = self.delta
        for c in range(CLASSES):
            emit("eq", gate, self.label, k(c))
            emit("add", self.nclass[c], self.nclass[c], gate)
            emit("div", a, gate, self.safe_count(c))
            emit("sub", b, gate, a)
            for i, mu in enumerate(self.means[c]):
                emit("sub", v[i], self.z[i], mu)
                emit("mul", product, v[i], a)
                emit("add", mu, mu, product)
                emit("mul", scaled, v[i], b)
                for j, cell in enumerate(self.scatter[c][i]):
                    emit("mul", product, scaled, v[j])
                    emit("add", cell, cell, product)

    def logarithm(self, dst, src):
        # tmp[0:4], tmp[11:13] and src survive. Natural log on [1, 65536).
        emit, k = self.emit, self.k
        u, exponent, flag, div, step, x, x2 = self.tmp[4:11]
        emit("copy", u, src)
        emit("set", exponent, 0)
        for s in (8, 4, 2, 1):
            emit("ge", flag, u, k(1 << s))
            emit("div", div, u, k(1 << s))
            emit("select", u, flag, div, u)
            emit("mul", step, flag, k(s))
            emit("add", exponent, exponent, step)
        emit("sub", x, u, k(1))
        emit("add", div, u, k(1))
        emit("div", x, x, div)
        emit("mul", x2, x, x)
        emit("copy", dst, k(1, 13))
        for odd in range(11, 0, -2):
            emit("mul", dst, dst, x2)
            emit("add", dst, dst, k(1, odd))
        emit("mul", dst, dst, x)
        emit("add", dst, dst, dst)
        emit("mul", step, exponent, k(11629080, 16777216))
        emit("add", dst, dst, step)

    def fit(self):
        emit, k = self.emit, self.k
        pool, product, scaled, log = self.tmp[:4]
        # Preserve the old value for every class until the common sum is known.
        scales = self.cells(CLASSES)
        for c, scale in enumerate(scales):
            emit("div", scale, k(31, 32), self.safe_count(c))
        for i in range(D):
            for j in range(i + 1):
                entries = [a[i][j] for a in self.scatter]
                emit("add", pool, entries[0], entries[1])
                for value in entries[2:]:
                    emit("add", pool, pool, value)
                emit("mul", pool, pool, k(1, 32 * N))
                if i == j:
                    emit("add", pool, pool, k(1, 256))
                for scale, value in zip(scales, entries):
                    emit("mul", value, value, scale)
                    emit("add", value, value, pool)

        for c, mat in enumerate(self.scatter):
            off = self.offset[c]
            self.logarithm(log, self.safe_count(c))
            emit("mul", off, log, k(-2))
            for p in range(D):
                diag = mat[p][p]
                emit("mul", scaled, diag, k(256))
                self.logarithm(log, scaled)
                emit("add", off, off, log)
                # Keep the original column for the rank-one update on each row.
                for i in range(p + 1, D):
                    emit("div", self.ratio[i], mat[i][p], diag)
                for i in range(p + 1, D):
                    for j in range(p + 1, i + 1):
                        emit("mul", product, mat[i][p], self.ratio[j])
                        emit("sub", mat[i][j], mat[i][j], product)
                    emit("copy", mat[i][p], self.ratio[i])

    def classify(self):
        emit, k = self.emit, self.k
        score, product, valid, best, update = self.tmp[:5]
        v = self.delta
        emit("set", best, 1 << 30)
        emit("set", self.winner, 0)
        for c, mat in enumerate(self.scatter):
            emit("copy", score, self.offset[c])
            for i, mu in enumerate(self.means[c]):
                emit("sub", v[i], self.z[i], mu)
                for j in range(i):
                    emit("mul", product, mat[i][j], v[j])
                    emit("sub", v[i], v[i], product)
                emit("mul", product, v[i], v[i])
                emit("div", product, product, mat[i][i])
                emit("add", score, score, product)
            emit("ge", valid, self.nclass[c], k(1))
            emit("select", score, valid, score, k(1 << 30))
            emit("lt", update, score, best)
            emit("select", best, update, score, best)
            emit("select", self.winner, update, k(c), self.winner)

    def check_blocks(self):
        """Count repeated sources. Check each phase from only its guaranteed inputs."""
        state = set()
        by_op, frequencies, operations = {}, Counter(), Counter()
        for name, times in REPEATS.items():
            inputs = {
                "setup": [],
                "project": self.pixels,
                "learn": self.z + [self.label],
                "fit": [],
                "classify": self.z,
            }[name]
            ready = state.union(inputs)
            ops = Counter()
            for op, dst, a, b, c in self.blocks[name]:
                for src in (a, b, c)[: ARITY[op]]:
                    if src not in ready:
                        raise ValueError(f"{name} uses unwritten %{src}")
                    frequencies[src] += times
                if not 1 <= dst <= self.n:
                    raise ValueError("destination")
                ready.add(dst)
                frequencies[dst] += times
                ops[OPS[op]] += 1
            if name in ("setup", "fit"):
                state = ready
            if name == "project" and not ready.issuperset(self.z):
                raise ValueError("incomplete feature vector")
            if name == "classify" and self.winner not in ready:
                raise ValueError("no digit")
            by_op[name] = dict(ops)
            operations.update({op: n * times for op, n in ops.items()})

        for cell in self.pixels + self.z:
            frequencies[cell] += 2 * N
        frequencies[self.label] += N
        frequencies[self.winner] += N
        if set(frequencies) != set(range(1, self.n + 1)):
            raise ValueError("unused ID")
        return frequencies, by_op, operations

    def write(self, path: Path, slots):
        """Little endian. Operands are statically placed physical hub slot numbers."""

        def translated(row):
            op, dst, a, b, c = row
            return pack("<5i", op, slots[dst], a if op == 0 else slots[a], slots[b], slots[c])

        with path.open("wb") as out:
            header = [
                MAGIC,
                self.n,
                slots[self.label],
                slots[self.winner],
                *(slots[i] for i in self.pixels + self.z),
            ]
            out.write(pack(f"<{len(header)}i", *header))
            for name in REPEATS:
                block = self.blocks[name]
                out.write(pack("<i", len(block)))
                out.writelines(map(translated, block))
