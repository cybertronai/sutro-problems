"""Generate and audit the projected static-IS MASK32 circuit for the 40% target.

Exploits four properties of the MASK32 (n=32, k=5, m=18) sparse-parity task
and the simplified Bill Dally read-cost model (cost(a) = ceil(sqrt(a))):

1. Odd-parity projection: because k=5 is odd, w_31 = 1 XOR parity(w_0..w_30).
   XORing column 31 into columns 0..30 and y eliminates coordinate 31 and leaves
   a 31-column system with 13 free coordinates.
2. Uncorrupted 18-column static partial RREF: eliminating columns 0..17 while
   storing each pivot row in one byte (bank | row_mask) yields row_mask = 0 on
   any column that fails to pivot. On rank-17 or rank-16 draws of the 18x18
   static submatrix where the unpivoted column(s) have w_c = 0, the remaining
   pivots stay uncorrupted without any free-column routing network.
3. Base-anchored 1-flip walk over all 92 weight-<=2 free-coordinate masks
   (1 weight-0 + 13 weight-1 + 78 weight-2) using constant-free bit-clearing
   weight predicates, Horner input packing interleaved with the first pivot
   pass, and short-lived register staging for multi-read column cells.
4. Single-phase exact weighted-interval peeling register allocation followed by
   exact rearrangement-inequality frequency renumbering.
"""
from __future__ import annotations

import argparse
import bisect
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import heapq
import json
from pathlib import Path
import sys
from typing import Dict, List, Sequence, Set, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
SPARSE_PARITY = HERE.parent
if str(SPARSE_PARITY) not in sys.path:
    sys.path.insert(0, str(SPARSE_PARITY))

import mask_sparse_parity as mp  # noqa: E402

N_BITS = 32
M_TRAIN = 18
K_SECRET = 5
N_INPUTS = N_BITS * M_TRAIN + M_TRAIN  # 594
N_PIVOTS = 18
N_FREE = 13  # 31 projected columns - 18 pivoted columns

_BINARY_OPS = {"add", "sub", "mul", "div", "and", "or", "xor"}
_UNARY_OPS = {"copy", "not", "abs"}
_CMP_PREDICATES = {"eq", "ne", "lt", "le", "gt", "ge"}


class _Circuit:
    """Straight-line v3 IR builder allocating one virtual cell per operation."""

    def __init__(self, n_inputs: int = N_INPUTS) -> None:
        self.last = n_inputs
        self.lines: List[str] = [",".join(map(str, range(1, n_inputs + 1)))]
        self.constants: Dict[int, int] = {}

    def op(self, name: str, *args: int | str) -> int:
        self.last += 1
        self.lines.append(f"{name} {self.last}," + ",".join(map(str, args)))
        return self.last

    def const(self, value: int) -> int:
        if value not in self.constants:
            self.constants[value] = self.op("set", value)
        return self.constants[value]

    def fresh_const(self, value: int) -> int:
        return self.op("set", value)

    def or3(self, a: int, b: int, c: int) -> int:
        return self.op("or", self.op("or", a, b), c)

    def clear_lowest(self, value: int) -> int:
        return self.op("and", value, self.op("sub", value, self.const(1)))

    def equal(self, a: int, b: int) -> int:
        return self.op("cmp", a, b, "eq")

    def nonzero(self, value: int) -> int:
        return self.op("cmp", value, self.const(0), "ne")


def _col_bits(col: int, chunk: int) -> List[int]:
    rows = range(6 * chunk, 6 * chunk + 6)
    if col == N_BITS:
        return [1 + N_BITS * M_TRAIN + r for r in rows]
    return [1 + N_BITS * r + col for r in rows]


def _pack_chunk_horner(c: _Circuit, bits: Sequence[int]) -> int:
    """Pack six 0/1 input bits [b0..b5] into an unsigned 6-bit integer."""
    v = c.op("copy", bits[5])
    for i in (4, 3, 2, 1, 0):
        v = c.op("add", v, v)
        v = c.op("add", v, bits[i])
    return v


def _pack_projected_col(c: _Circuit, col: int, anchor: Sequence[int]) -> List[int]:
    return [
        c.op("xor", _pack_chunk_horner(c, _col_bits(col, q)), anchor[q])
        for q in range(3)
    ]


def weight_test_pair(c: _Circuit, parts: Sequence[int], target: int) -> Tuple[int, bool]:
    """Test whether the total popcount of three 6-bit cells is target-1 or target.

    Uses only constants 0 and 1 (no popcount lookup masks). Returns
    ``(cell, inverted)`` where ``inverted=True`` means zero indicates a match.
    """
    a, b, d = parts
    zero = c.const(0)
    if target == 0:
        return c.or3(a, b, d), True
    if target == 1:
        union = c.or3(a, b, d)
        total = c.op("add", c.op("add", a, b), d)
        bad = c.op("or", c.clear_lowest(union), c.op("xor", union, total))
        return bad, True

    ab = c.op("xor", a, b)
    parity = c.op("xor", ab, d)
    majority = c.op("or", c.op("and", a, b), c.op("and", ab, d))
    p1 = c.clear_lowest(parity)
    m1 = c.clear_lowest(majority)

    if target == 2:
        p2 = c.clear_lowest(p1)
        no_carry = c.op("select", p2, zero, parity)
        one_carry = c.equal(c.op("or", parity, m1), zero)
        return c.op("select", majority, one_carry, no_carry), False

    if target == 3:
        p2 = c.clear_lowest(p1)
        p3 = c.clear_lowest(p2)
        no_carry = c.op("select", p3, zero, p1)
        one_carry = c.equal(c.op("or", p1, m1), zero)
        return c.op("select", majority, one_carry, no_carry), False

    if target == 4:
        p2 = c.clear_lowest(p1)
        p3 = c.clear_lowest(p2)
        p4 = c.clear_lowest(p3)
        m2 = c.clear_lowest(m1)
        c0 = c.op("select", p4, zero, p2)
        c1 = c.op("select", p2, zero, parity)
        c2 = c.equal(c.op("or", parity, m2), zero)
        res = c.op("select", m1, c2, c1)
        return c.op("select", majority, res, c0), False

    if target == 5:
        p2 = c.clear_lowest(p1)
        p3 = c.clear_lowest(p2)
        p4 = c.clear_lowest(p3)
        p5 = c.clear_lowest(p4)
        m2 = c.clear_lowest(m1)
        c0 = c.op("select", p5, zero, p3)
        c1 = c.op("select", p3, zero, p1)
        c2 = c.equal(c.op("or", p1, m2), zero)
        res = c.op("select", m1, c2, c1)
        return c.op("select", majority, res, c0), False

    raise ValueError(f"unsupported target weight: {target}")


def build_raw_ir() -> str:
    """Emit the unallocated SSA straight-line IR."""
    c = _Circuit(N_INPUTS)
    n_cols = N_BITS  # 31 projected feature columns (0..30) + projected y (index 31)

    cols: List[List[int] | None] = [None] * n_cols
    anchor = [_pack_chunk_horner(c, _col_bits(31, q)) for q in range(3)]
    cols[0] = _pack_projected_col(c, 0, anchor)

    zero = c.const(0)
    unused = [c.fresh_const(63) for _ in range(3)]
    pivots: List[int] = []

    for col in range(N_PIVOTS):
        x = cols[col]
        assert x is not None
        eligible = (
            x if col == 0 else [c.op("and", part, mask) for part, mask in zip(x, unused)]
        )
        lows = [c.op("and", e, c.op("sub", zero, e)) for e in eligible]
        first_two = c.op("or", eligible[0], eligible[1])
        pivot = [
            lows[0],
            c.op("select", eligible[0], zero, lows[1]),
            c.op("select", first_two, zero, lows[2]),
        ]
        if col + 1 < N_PIVOTS:
            unused = [c.op("xor", u, p) for u, p in zip(unused, pivot)]
        elim = [c.op("xor", v, p) for v, p in zip(x, pivot)]
        row_mask = c.or3(*pivot)
        bank = c.op("select", eligible[1], c.fresh_const(64), c.fresh_const(128))
        bank = c.op("select", eligible[0], zero, bank)
        pivots.append(c.op("or", bank, row_mask))

        # Reverse j so column col+1 is updated last and consumed right away on the next pass.
        for j in range(n_cols - 1, col, -1):
            if col == 0:
                src_col = N_BITS if j == 31 else j
                v = _pack_projected_col(c, src_col, anchor)
            else:
                prev = cols[j]
                assert prev is not None
                v = [c.op("copy", p) for p in prev]
            chosen = c.op("select", eligible[1], v[1], v[2])
            chosen = c.op("select", eligible[0], v[0], chosen)
            bit = c.op("cmp", c.op("and", chosen, row_mask), zero, "ne")
            cols[j] = [c.op("xor", a, c.op("mul", b, bit)) for a, b in zip(v, elim)]

    base = cols[31]
    basis = [cols[N_PIVOTS + j] for j in range(N_FREE)]
    assert base is not None and all(vec is not None for vec in basis)

    # Complete cap-2 walk: 1 weight-0 + 13 weight-1 + 78 weight-2 = 92 states,
    # using exactly 1 basis-vector XOR per nonzero state.
    # Encoding:
    #   best_b == 0: no match
    #   best_b == 14, best_a == 0: weight-0 match
    #   best_b == b+1, best_a == 0: weight-1 match at free column b
    #   best_b == b+1, best_a == a+1: weight-2 match at free columns (a < b)
    cond0, _ = weight_test_pair(c, base, 5)
    best_b = c.op("select", cond0, c.fresh_const(14), zero)
    best_a = zero

    for b in range(N_FREE):
        vb = [c.op("xor", x, y) for x, y in zip(base, basis[b])]  # type: ignore[arg-type]
        cond1, _ = weight_test_pair(c, vb, 4)
        hit_a = zero
        for a in range(b):
            vab = [c.op("xor", x, y) for x, y in zip(vb, basis[a])]  # type: ignore[arg-type]
            cond2, _ = weight_test_pair(c, vab, 3)
            hit_a = c.op("select", cond2, c.fresh_const(a + 1), hit_a)
        hit_any = c.op("or", cond1, hit_a) if b > 0 else cond1
        best_b = c.op("select", hit_any, c.fresh_const(b + 1), best_b)
        best_a = c.op("select", hit_any, hit_a, best_a)

    # Unpack the captured candidate.
    free_bits: List[int] = []
    residual = base
    for j in range(N_FREE):
        cj = c.fresh_const(j + 1)
        is_b = c.equal(best_b, cj)
        if j < N_FREE - 1:
            is_a = c.equal(best_a, cj)
            enabled = c.op("or", is_a, is_b)
        else:
            enabled = is_b
        free_bits.append(enabled)
        residual = [
            c.op("xor", v, c.op("mul", t, enabled))
            for v, t in zip(residual, basis[j])  # type: ignore[arg-type]
        ]

    residual = [c.op("select", best_b, v, zero) for v in residual]

    outputs: List[int] = []
    for row in pivots:
        r = c.op("copy", row)
        bank12 = c.op("select", c.op("and", r, c.fresh_const(64)), residual[1], residual[0])
        bank = c.op("select", c.op("and", r, c.fresh_const(128)), residual[2], bank12)
        outputs.append(c.nonzero(c.op("and", bank, r)))

    outputs.extend(free_bits)

    anchor_bit = c.const(1)
    for bit in outputs:
        anchor_bit = c.op("xor", anchor_bit, bit)
    outputs.append(c.op("select", best_b, anchor_bit, zero))

    c.lines.append(",".join(map(str, outputs)))
    return "\n".join(c.lines)


# ---------------------------------------------------------------------------
# Self-contained SSA, exact weighted-interval peeling, and frequency layout
# ---------------------------------------------------------------------------

def _parse_instruction(line: str) -> Tuple[str, List[str]]:
    op, sep, rest = line.partition(" ")
    if not sep:
        raise ValueError(f"malformed instruction: {line!r}")
    return op, [part.strip() for part in rest.split(",")]


def _source_addresses(op: str, args: Sequence[str]) -> List[int]:
    if op == "set":
        return []
    if op == "cmp":
        if len(args) != 4 or args[3] not in _CMP_PREDICATES:
            raise ValueError(f"malformed cmp operands: {args!r}")
        return [int(args[1]), int(args[2])]
    if op == "select":
        if len(args) != 4:
            raise ValueError(f"malformed select operands: {args!r}")
        return [int(args[1]), int(args[2]), int(args[3])]
    if op in _UNARY_OPS:
        if len(args) != 2:
            raise ValueError(f"malformed unary operands: {args!r}")
        return [int(args[1])]
    if op in _BINARY_OPS:
        if len(args) == 3:
            return [int(args[1]), int(args[2])]
        if len(args) == 2:
            return [int(args[0]), int(args[1])]
    raise ValueError(f"unknown instruction: {op} {args!r}")


@dataclass
class _SSAValue:
    identifier: int
    start: int
    end: int
    reads: int = 0
    defining_instruction: int | None = None


@dataclass
class _SSAInstruction:
    op: str
    destination: int
    sources: List[int]
    extra: str | None = None


def _to_ssa(ir: str):
    lines = [line.strip() for line in ir.splitlines() if line.strip()]
    input_addresses = [int(x) for x in lines[0].split(",")]
    output_addresses = [int(x) for x in lines[-1].split(",")]

    values: List[_SSAValue] = []
    current: Dict[int, int] = {}
    for address in input_addresses:
        vid = len(values)
        values.append(_SSAValue(vid, start=0, end=0))
        current[address] = vid

    instructions: List[_SSAInstruction] = []
    for idx, line in enumerate(lines[1:-1]):
        op, args = _parse_instruction(line)
        rt = 2 * idx + 1
        wt = rt + 1
        src_ids: List[int] = []
        for address in _source_addresses(op, args):
            vid = current[address]
            src_ids.append(vid)
            values[vid].end = max(values[vid].end, rt)
            values[vid].reads += 1
        dest_addr = int(args[0])
        dest_id = len(values)
        values.append(_SSAValue(dest_id, start=wt, end=wt, defining_instruction=len(instructions)))
        current[dest_addr] = dest_id
        extra = args[1] if op == "set" else (args[3] if op == "cmp" else None)
        instructions.append(_SSAInstruction(op, dest_id, src_ids, extra))

    out_time = 2 * len(instructions) + 1
    out_ids: List[int] = []
    for address in output_addresses:
        vid = current[address]
        out_ids.append(vid)
        values[vid].end = max(values[vid].end, out_time)
        values[vid].reads += 1

    return input_addresses, values, instructions, out_ids


def _live_ssa_instructions(
    instructions: Sequence[_SSAInstruction], out_ids: Sequence[int]
) -> Set[int]:
    defining = {ins.destination: i for i, ins in enumerate(instructions)}
    needed_vals = set(out_ids)
    needed_ins: Set[int] = set()
    stack = list(out_ids)
    while stack:
        vid = stack.pop()
        idx = defining.get(vid)
        if idx is None or idx in needed_ins:
            continue
        needed_ins.add(idx)
        for src in instructions[idx].sources:
            if src not in needed_vals:
                needed_vals.add(src)
                stack.append(src)
    return needed_ins


def _max_weight_independent_intervals(
    intervals: Sequence[Tuple[int, int, int, int]]
) -> List[int]:
    """Exact O(N log N) weighted interval scheduling.

    Each entry is ``(start, end, weight, vid)``; two intervals conflict iff
    their closed ranges intersect, so interval j precedes i iff ``end[j] < start[i]``.
    """
    if not intervals:
        return []
    arr = sorted(intervals, key=lambda x: (x[1], x[0], x[3]))
    n = len(arr)
    ends = [x[1] for x in arr]
    dp = [0] * (n + 1)
    take = [False] * n
    prev_idx = [0] * n
    for i in range(n):
        s, _e, w, _vid = arr[i]
        p = bisect.bisect_left(ends, s, 0, i)
        prev_idx[i] = p
        val_take = dp[p] + w
        if val_take > dp[i]:
            dp[i + 1] = val_take
            take[i] = True
        else:
            dp[i + 1] = dp[i]
    chosen: List[int] = []
    i = n - 1
    while i >= 0:
        if take[i]:
            chosen.append(arr[i][3])
            i = prev_idx[i] - 1
        else:
            i -= 1
    return chosen


def _emit_ssa_instruction(ins: _SSAInstruction, slot_for: Dict[int, int]) -> str:
    dest = slot_for[ins.destination]
    srcs = [slot_for[s] for s in ins.sources]
    if ins.op == "set":
        return f"set {dest},{ins.extra}"
    if ins.op == "cmp":
        return f"cmp {dest},{srcs[0]},{srcs[1]},{ins.extra}"
    if ins.op == "select":
        return f"select {dest},{srcs[0]},{srcs[1]},{srcs[2]}"
    if ins.op in _UNARY_OPS:
        return f"{ins.op} {dest},{srcs[0]}"
    return f"{ins.op} {dest},{srcs[0]},{srcs[1]}"


def _global_frequency_layout(ir: str) -> str:
    """Exact rearrangement-inequality optimal address assignment for a fixed trace."""
    lines = [line.strip() for line in ir.splitlines() if line.strip()]
    input_addrs = [int(x) for x in lines[0].split(",")]
    output_addrs = [int(x) for x in lines[-1].split(",")]
    reads: Counter[int] = Counter()
    universe: Set[int] = set(input_addrs) | set(output_addrs)
    for line in lines[1:-1]:
        op, args = _parse_instruction(line)
        universe.add(int(args[0]))
        for src in _source_addresses(op, args):
            universe.add(src)
            reads[src] += 1
    for addr in output_addrs:
        reads[addr] += 1

    order = sorted(universe, key=lambda a: (-reads[a], a))
    mapping = {old: new for new, old in enumerate(order, start=1)}

    out_lines = [",".join(str(mapping[a]) for a in input_addrs)]
    for line in lines[1:-1]:
        op, args = _parse_instruction(line)
        dest = mapping[int(args[0])]
        if op == "set":
            out_lines.append(f"set {dest},{args[1]}")
            continue
        suffix = f",{args[-1]}" if op == "cmp" else ""
        srcs = args[1:-1] if op == "cmp" else args[1:]
        remapped = ",".join(str(mapping[int(s)]) for s in srcs)
        out_lines.append(f"{op} {dest},{remapped}{suffix}")
    out_lines.append(",".join(str(mapping[a]) for a in output_addrs))
    return "\n".join(out_lines)


def allocate_peeled(raw_ir: str, n_peel: int = 120) -> str:
    """DCE + single-phase exact weighted-interval peeling + frequency layout."""
    input_addrs, values, instructions, out_ids = _to_ssa(raw_ir)
    needed = _live_ssa_instructions(instructions, out_ids)
    all_indices = [i for i in range(len(instructions)) if i in needed]
    input_count = len(input_addrs)

    include: Set[int] = set(range(input_count))
    for idx in all_indices:
        ins = instructions[idx]
        include.add(ins.destination)
        include.update(ins.sources)

    local_pos = {idx: pos for pos, idx in enumerate(all_indices)}
    starts: Dict[int, int] = {}
    ends: Dict[int, int] = {}
    for vid in include:
        if vid < input_count:
            starts[vid] = 0
            ends[vid] = 0
        else:
            defining = values[vid].defining_instruction
            assert defining is not None
            pos = local_pos[defining]
            starts[vid] = 2 * pos + 2
            ends[vid] = starts[vid]

    reads: Counter[int] = Counter()
    for pos, idx in enumerate(all_indices):
        rt = 2 * pos + 1
        for src in instructions[idx].sources:
            ends[src] = max(ends[src], rt)
            reads[src] += 1

    final_time = 2 * len(all_indices) + 1
    for vid in out_ids:
        ends[vid] = max(ends[vid], final_time)
        reads[vid] += 1

    remaining = set(include)
    remaining_inputs = sorted(range(input_count), key=lambda vid: (ends[vid], vid))
    slot_for: Dict[int, int] = {}
    next_slot = 1

    for _ in range(n_peel):
        if not remaining:
            break
        intervals = [
            (starts[vid], ends[vid], reads[vid], vid)
            for vid in remaining
            if reads[vid] > 0
        ]
        chosen = _max_weight_independent_intervals(intervals)
        if not chosen:
            break
        if not any(vid < input_count for vid in chosen) and remaining_inputs:
            min_s = min(starts[vid] for vid in chosen)
            for inp in remaining_inputs:
                if ends[inp] < min_s:
                    chosen.append(inp)
                    break
        slot = next_slot
        next_slot += 1
        for vid in chosen:
            slot_for[vid] = slot
            remaining.remove(vid)
            if vid < input_count:
                remaining_inputs.remove(vid)

    by_start: Dict[int, List[int]] = defaultdict(list)
    for vid in remaining:
        by_start[starts[vid]].append(vid)

    active: List[Tuple[int, int]] = []
    free_slots: Set[int] = set()
    for st in sorted(by_start):
        while active and active[0][0] < st:
            _e, sl = heapq.heappop(active)
            free_slots.add(sl)
        ordered = sorted(
            by_start[st],
            key=lambda vid: ((ends[vid] - starts[vid]) / (reads[vid] + 1), vid),
        )
        for vid in ordered:
            if free_slots:
                sl = min(free_slots)
                free_slots.remove(sl)
            else:
                sl = next_slot
                next_slot += 1
            slot_for[vid] = sl
            heapq.heappush(active, (ends[vid], sl))

    lines = [",".join(str(slot_for[i]) for i in range(input_count))]
    lines.extend(_emit_ssa_instruction(instructions[i], slot_for) for i in all_indices)
    lines.append(",".join(str(slot_for[i]) for i in out_ids))

    compact = [
        ln
        for ln in lines
        if not (ln.startswith("copy ") and len(set(ln[5:].split(","))) == 1)
    ]
    return _global_frequency_layout("\n".join(compact))


def generate() -> str:
    """Generate the complete 40%-target MASK32 IR program."""
    ir = allocate_peeled(build_raw_ir(), n_peel=120)
    if len(ir.splitlines()) > mp.OP_CAP:
        raise ValueError(f"IR exceeds {mp.OP_CAP:,} line cap")
    return ir


# ---------------------------------------------------------------------------
# Official audit suite keys (16 historical/merge-gate suites + 4 held-out)
# ---------------------------------------------------------------------------

OFFICIAL_FRONTIER_SUITES = (
    "packed-record-audit-v1-00",
    "packed-record-audit-v1-01",
    "packed-record-audit-v1-02",
    "packed-record-audit-v1-03",
    "packed-record-audit-v1-04",
    "packed-record-audit-v1-05",
    "packed-record-audit-v1-06",
    "packed-record-audit-v1-07",
    "packed-record-audit-v1-08",
    "packed-record-audit-v1-09",
    "npow-packed-frontier-a-20260901",
    "npow-packed-frontier-b-20260901",
    "arbor-packed-merge-v1-00",
    "arbor-packed-merge-v1-01",
    "arbor-packed-merge-v1-02",
    "arbor-packed-merge-v1-03",
)

HELDOUT_SUITES = (
    "projected-static40-heldout-v1-00",
    "projected-static40-heldout-v1-01",
    "projected-static40-heldout-v1-02",
    "projected-static40-heldout-v1-03",
)


def _suite_hash(inputs: np.ndarray, masks: np.ndarray, metadata: Sequence) -> str:
    return hashlib.sha256(
        inputs.tobytes() + masks.tobytes() + repr(metadata).encode()
    ).hexdigest()


def verify_predicates_exhaustive() -> None:
    """Exhaustively verify all 6 weight_test_pair predicates over 64^3 triples."""
    pop = np.array([bin(i).count("1") for i in range(64)], dtype=np.int16)
    grid = np.array(
        [[a, b, d] for a in range(64) for b in range(64) for d in range(64)],
        dtype=np.int16,
    )
    w = pop[grid[:, 0]] + pop[grid[:, 1]] + pop[grid[:, 2]]
    for target in range(6):
        c = _Circuit(n_inputs=3)
        cond, inv = weight_test_pair(c, [1, 2, 3], target)
        c.lines.append(str(cond))
        run, _, _ = mp._compile_vector("\n".join(c.lines), mp.OP_CAP)
        out = run(grid)[:, 0]
        got = (out == 0) if inv else (out != 0)
        want = (w == target) | (w == target - 1)
        if not bool((got == want).all()):
            raise AssertionError(f"weight_test_pair failed for target={target}")


def run_audit(ir_path: Path, audit_path: Path, fresh_draws: int = 2) -> dict:
    ir_a = generate()
    ir_b = generate()
    if ir_a != ir_b:
        raise AssertionError("generator is not deterministic")
    ir_text = ir_a + "\n"
    ir_path.write_text(ir_text, encoding="utf-8")
    ir_sha256 = hashlib.sha256(ir_text.encode("utf-8")).hexdigest()

    # Verify both scalar and vectorized official evaluators agree on static cost and outputs
    sim_scalar, scalar_cost, scalar_n_in = mp._compile_ir(ir_a, mp.OP_CAP)
    run_vec, vec_cost, vec_n_in = mp._compile_vector(ir_a, mp.OP_CAP)
    if scalar_cost != vec_cost or scalar_n_in != vec_n_in or scalar_n_in != N_INPUTS:
        raise AssertionError((scalar_cost, vec_cost, scalar_n_in, vec_n_in))

    # Exhaustive check of all 6 weight predicates
    verify_predicates_exhaustive()

    # Deterministic dev suite
    dev_inputs, dev_masks, dev_meta = mp.mask_suite()
    dev_out = run_vec(dev_inputs)
    dev_successes = int((dev_out == dev_masks).all(axis=1).sum())
    dev_result = mp.evaluate_mask(ir_a)
    if dev_result.cost != scalar_cost or dev_result.recovery != dev_successes / len(dev_masks):
        raise AssertionError((dev_result, scalar_cost, dev_successes))

    # Spot-check exact cell-by-cell agreement between scalar and vector simulators
    for idx in range(0, len(dev_inputs), 64):
        s_out = sim_scalar([int(v) for v in dev_inputs[idx]])
        v_out = [int(v) for v in dev_out[idx]]
        if s_out != v_out:
            raise AssertionError(f"scalar/vector mismatch at dev index {idx}")

    # Verify exact frequency optimality
    if _global_frequency_layout(ir_a) != ir_a:
        raise AssertionError("IR is not at its exact frequency-layout optimum")

    def eval_suite_list(keys: Sequence[str]) -> Tuple[List[dict], dict]:
        rows = []
        for key in keys:
            inputs, masks, meta = mp.mask_suite(
                suite_key=key,
                n_secrets=mp.FINAL_SECRETS,
                repetitions=mp.FINAL_REPS,
            )
            outputs = run_vec(inputs)
            succ = int((outputs == masks).all(axis=1).sum())
            rows.append({
                "key": key,
                "instances": len(masks),
                "sha256": _suite_hash(inputs, masks, meta),
                "successes": succ,
                "denominator": len(masks),
                "recovery": succ / len(masks),
            })
        tot_s = sum(r["successes"] for r in rows)
        tot_n = sum(r["denominator"] for r in rows)
        recs = [r["recovery"] for r in rows]
        summary = {
            "draws": len(rows),
            "instances_per_draw": rows[0]["denominator"],
            "total_successes": tot_s,
            "total_instances": tot_n,
            "min_recovery": min(recs),
            "mean_recovery": tot_s / tot_n,
            "max_recovery": max(recs),
        }
        return rows, summary

    frontier_rows, frontier_summary = eval_suite_list(OFFICIAL_FRONTIER_SUITES)
    heldout_rows, heldout_summary = eval_suite_list(HELDOUT_SUITES)

    fresh_rows = []
    for i in range(fresh_draws):
        res = mp.evaluate_mask(ir_a, suite_key=None)
        fresh_rows.append({
            "draw": i + 1,
            "instances": res.n_instances,
            "successes": int(round(res.recovery * res.n_instances)),
            "recovery": res.recovery,
        })

    payload = {
        "suite_version": mp.SUITE_VERSION,
        "ir_file": ir_path.name,
        "ir_sha256": ir_sha256,
        "cost": scalar_cost,
        "lines": len(ir_a.splitlines()),
        "n_inputs": scalar_n_in,
        "n_outputs": len(ir_a.splitlines()[-1].split(",")),
        "dev": {
            "key": mp.DEV_SUITE_KEY,
            "sha256": _suite_hash(dev_inputs, dev_masks, dev_meta),
            "successes": dev_successes,
            "denominator": len(dev_masks),
            "recovery": dev_successes / len(dev_masks),
        },
        "official_frontier_suites": frontier_rows,
        "official_frontier_summary": frontier_summary,
        "heldout_suites": heldout_rows,
        "heldout_summary": heldout_summary,
        "fresh_adjudication_draws": fresh_rows,
    }
    audit_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=HERE / "projected_static40_53998.ir",
        help="Path to write the generated IR file.",
    )
    parser.add_argument(
        "--audit",
        type=Path,
        default=HERE / "projected_static40_53998_audit.json",
        help="Path to write the audit JSON report.",
    )
    parser.add_argument(
        "--no-audit",
        action="store_true",
        help="Only generate and check dev score without running the 20-suite audit.",
    )
    args = parser.parse_args()

    if args.no_audit:
        ir = generate()
        args.output.write_text(ir + "\n", encoding="utf-8")
        res = mp.evaluate_mask(ir)
        digest = hashlib.sha256((ir + "\n").encode("utf-8")).hexdigest()
        print(
            f"cost={res.cost:,} lines={len(ir.splitlines()):,} "
            f"dev_recovery={res.recovery:.10f} sha256={digest}"
        )
        return

    payload = run_audit(args.output, args.audit)
    print(f"cost={payload['cost']:,} lines={payload['lines']:,} sha256={payload['ir_sha256']}")
    print(
        f"dev: {payload['dev']['successes']}/{payload['dev']['denominator']} "
        f"({payload['dev']['recovery']:.6f})"
    )
    fs = payload["official_frontier_summary"]
    print(
        f"16 official frontier suites: {fs['total_successes']}/{fs['total_instances']} "
        f"min={fs['min_recovery']:.6f} mean={fs['mean_recovery']:.6f} max={fs['max_recovery']:.6f}"
    )
    hs = payload["heldout_summary"]
    print(
        f"4 held-out suites: {hs['total_successes']}/{hs['total_instances']} "
        f"min={hs['min_recovery']:.6f} mean={hs['mean_recovery']:.6f} max={hs['max_recovery']:.6f}"
    )
    for fr in payload["fresh_adjudication_draws"]:
        print(f"fresh draw {fr['draw']}: {fr['successes']}/{fr['instances']} ({fr['recovery']:.6f})")


if __name__ == "__main__":
    main()
