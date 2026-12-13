"""Check the 61,565-read schedule from the repository root using only the standard library."""
from collections import Counter
from hashlib import sha256
import json
from math import isqrt
from pathlib import Path
import runpy
import sys

root = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
artifact = root / "matmul/submissions/best_61565.ir"
scorer = root / "matmul/matmul.py"
manifest = json.loads(artifact.with_suffix(".json").read_text())
assert sha256(scorer.read_bytes()).hexdigest() == manifest["scorer_sha256"]
assert sha256(artifact.read_bytes()).hexdigest() == manifest["sha256"]
score = runpy.run_path(str(scorer))["score_16x16"]
ir = artifact.read_text()
weighted = score(ir)
previous = score((artifact.parent / "best_63026.ir").read_text())
assert previous == 63026

# Every multiplication in this schedule uses two raw input symbols.
# Carry all terms, including duplicates, through copies and additions.
lines = ir.splitlines()
inputs = list(map(int, lines[0].split(",")))
outputs = list(map(int, lines[-1].split(",")))
assert len(inputs) == len(set(inputs)) == 512 and len(outputs) == 256
memory = {addr: index for index, addr in enumerate(inputs)}
counts, costs = Counter(), Counter()


def charge(addresses):
    return sum(isqrt(a - 1) + 1 for a in addresses)


for instruction in lines[1:-1]:
    op, args = instruction.split()
    dest, *src = map(int, args.split(","))
    assert dest > 0 and op in ("copy", "mul", "add")
    if op != "copy" and len(src) == 1:
        src.insert(0, dest)
    counts[op] += 1
    costs[op] += charge(src)
    if op == "copy":
        x, = src
        memory[dest] = memory[x]
    elif op == "mul":
        x, y = sorted(memory[a] for a in src)
        assert 0 <= x < 256 <= y < 512
        memory[dest] = [(x, y - 256)]
    else:
        x, y = (memory[a] for a in src)
        assert isinstance(x, list) and isinstance(y, list)
        memory[dest] = x + y
for index, addr in enumerate(outputs):
    i, j = divmod(index, 16)
    assert sorted(memory[addr]) == [(16*i+k, 16*k+j) for k in range(16)]
costs["output"] = charge(outputs)
assert weighted == sum(costs.values()) == manifest["score"] == 61565
assert counts == {"copy": 2536, "mul": 4096, "add": 3840}
assert costs == {"copy": 20050, "mul": 17950, "add": 19350, "output": 4215}
print(json.dumps(dict(verified_outputs=len(outputs), operations=counts, read_costs=costs,
                      score=weighted, previous_score=previous, **{"ir_sha256": manifest["sha256"]}), indent=2))
