"""Audit #161 on CPU from sparse-parity. Supply a temporary JSON output path.

The separate run_suites.py script replays the original and three new suites.
This script executes the inspected generator and uses NumPy and the trusted evaluator.
"""
from collections import Counter
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np

sys.path.insert(0, str(Path.cwd()))
import mask_sparse_parity as mp

folder = Path("submissions")
name = "prefix_route_187004"
source = folder / (name + ".py")
audit = json.loads((folder / (name + ".audit.json")).read_text())
ir = (folder / (name + ".ir")).read_bytes()
assert sha256(source.read_bytes()).hexdigest() == "64c5a0f223d3742373b24721b410880d3656e12400b5171ed9108fef20420ac2"
assert sha256(ir).hexdigest() == "b478e69d97278a69d76d5a2104eb34eff5e5b268779a55827b3160c37ebbd3cb"
assert sha256(Path(mp.__file__).read_bytes()).hexdigest() == "b033d43118bfe2efa1ad7641665c548d7c83efea42f266cab17e966d785f2019"
for file in [source, source.with_suffix(".ir"), Path(mp.__file__)]:
    assert sha256(file.read_bytes()).hexdigest() == audit["sha256"][file.name]
for _ in range(2):
    assert subprocess.check_output([sys.executable, "-I", "-S", "-B", str(source)], timeout=90) == ir
print("Regenerations pass", flush=True)
lines = ir.decode("ascii").splitlines()
assert len(lines) == 43298 == audit["lines_including_declarations"] <= mp.OP_CAP
inputs = list(map(int, lines[0].split(",")))
outputs = list(map(int, lines[-1].split(",")))
assert len(set(inputs)) == len(inputs) == 594 and len(outputs) == 32
initialized = set(inputs)
costs, count = Counter(), Counter()
literals = {}
for line in lines[1:-1]:
    op, operands = line.split(" ")
    args = operands.split(",")
    dest = int(args[0])
    assert 1 <= dest < 2**64
    if op == "set":
        assert len(args) == 2 and -128 <= int(args[1]) <= 255
        literals[dest] = int(args[1])
        count[op] += 1
        initialized.add(dest)
        continue
    if op == "cmp":
        assert args.pop() in ("eq", "ne")
    assert op in ("copy", "cmp", "xor", "and", "or", "select", "add", "sub", "div", "mul")
    src = list(map(int, args[1:]))
    assert len(src) == {"copy": 1, "select": 3}.get(op, 2)
    if op == "div":
        assert literals.get(src[-1]) in (2, 4, 16)
    assert all(v in initialized for v in src)
    costs[op] += sum(math.isqrt(v-1)+1 for v in src)
    initialized.add(dest)
    literals.pop(dest, None)
    count[op] += 1
assert all(v in initialized for v in outputs)
costs["out"] = sum(math.isqrt(v-1)+1 for v in outputs)
assert costs == audit["weighted_reads_by_operation"]
assert sum(costs.values()) == 187004 == audit["weighted_reads"]
scalar, scost, n = mp._compile_ir(ir.decode(), mp.OP_CAP)
vector, vcost, vn = mp._compile_vector(ir.decode(), mp.OP_CAP)
assert scost == vcost == 187004 and n == vn == 594
print("Independent static count and reference scalar/vector costs", scost, flush=True)

# Compile each weight predicate alone using the official signed 8-bit operation semantics.
spec = spec_from_file_location("candidate", source)
sub = module_from_spec(spec)
spec.loader.exec_module(sub)
values = np.arange(64**3, dtype=np.int64)
triples = np.stack((values & 63, (values >> 6) & 63, values >> 12), axis=1).astype(np.int16)
weights = np.array([int(i).bit_count() for i in values], dtype=np.int16)
for weight in range(6):
    sub.ops.clear()
    triple = [sub.ins("input") for _ in range(3)]
    result = sub.reject(triple, weight)
    rows = ["1,2,3"]
    for j, (op, operands, extra) in enumerate(sub.ops[3:], 4):
        args = [j] + [int(x)+1 for x in operands]
        if extra is not None:
            args.append(extra)
        rows.append(op + " " + ",".join(map(str, args)))
    rows.append(str(int(result)+1))
    test, _, _ = mp._compile_vector("\n".join(rows), mp.OP_CAP)
    assert np.array_equal(test(triples)[:, 0] == 0, np.isin(weights + weight, [4, 5]))
print("Exhaustive weight predicates pass", flush=True)

# Test rank-deficient projection as documented in the submission.
def rank(x):
    x = x.copy()
    n = 0
    for col in range(x.shape[1]):
        pivots = np.flatnonzero(x[n:, col])
        if not len(pivots):
            continue
        k = n + pivots[0]
        x[[k,n]] = x[[n,k]]
        x[n+1:] ^= x[n+1:,col,None] * x[n]
        n += 1
    return n

x = np.zeros((18,32), dtype=np.int16)
x[:17,:17] = np.eye(17, dtype=np.int16)
x[5:13,30] = 1
x[-1] = 1
truth = [0,1,2,3,30]
y = np.bitwise_xor.reduce(x[:,truth], axis=1)
case = np.r_[x.ravel(), y]
assert mp._unique_ksparse(x, y, mp._candidate_columns(32,5))
assert rank(x) == 18 and rank(x[:,:31]^x[:,31:]) == 17
assert scalar(case.tolist()) == [0]*32 and not vector(case[None,:]).any()
details = dict(lines=len(lines), operations=count, input_cells=len(inputs), output_cells=len(outputs),
               independent_weighted_reads=sum(costs.values()), breakdown=costs,
               trusted_scalar_cost=scost, trusted_vector_cost=vcost, max_address=max(initialized),
               byte_identical_regenerations=2, exhaustive_predicate_checks=6*len(values),
               unique_counterexample=dict(input_rank=18, projected_rank=17, true_support=truth,
                                          predicted_support=[], scalar_vector_agree=True))
print(json.dumps(details, indent=2))
Path(sys.argv[1]).write_text(json.dumps(details, indent=2) + "\n")
