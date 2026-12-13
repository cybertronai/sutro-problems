"""Replay MASK32 development, keyed author and fresh reviewer suites on both exact programs.

Run from sparse-parity with Python 3.10+ and NumPy. Supply a temporary output path.
"""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path.cwd()))
import mask_sparse_parity as mp

suite_file = Path(sys.argv[1])
folder = Path("submissions")
name = "prefix_route_187004"
audit = json.loads((folder / (name + ".audit.json")).read_text())
sha = lambda b: hashlib.sha256(b).hexdigest()
assert sha(Path(mp.__file__).read_bytes()) == "b033d43118bfe2efa1ad7641665c548d7c83efea42f266cab17e966d785f2019"
ir = (folder / (name + ".ir")).read_bytes()
assert sha(ir) == "b478e69d97278a69d76d5a2104eb34eff5e5b268779a55827b3160c37ebbd3cb"
old = (folder / "fixed_weight_256734.ir").read_bytes()
assert sha(old) == "f3fcc148c931aa560562667838c98896bc89f5cd1e057003552a8da10c3b9685"
scalar, cost, n = mp._compile_ir(ir.decode(), mp.OP_CAP)
vector, vcost, vn = mp._compile_vector(ir.decode(), mp.OP_CAP)
baseline, old_cost, old_n = mp._compile_vector(old.decode(), mp.OP_CAP)
assert cost == vcost == 187004 and old_cost == 256734 and n == vn == old_n == 594
rows = [a for a in audit["suites"] if a["suite_key"] is not None]
assert [a["suite_key"] for a in rows] == ["mask-dev", "panels-32-a-117", "panels-32-b-942"]
for i in range(1, 4):
    rows.append(dict(suite_key=f"sutro-maintainer-20261212-pr161-{i:02d}", n_secrets=256, repetitions=8))
data = []
for i, row in enumerate(rows):
    key = row["suite_key"]
    args = dict(suite_key=key, n_secrets=128 if i == 0 else 256, repetitions=8)
    assert all(row[k] == value for k, value in args.items())
    x, truth, _ = mp.mask_suite(**args)
    y = vector(x)
    control = baseline(x)
    assert y.shape == truth.shape and np.all((y == 0) | (y == 1))
    assert len(y) == args["n_secrets"] * args["repetitions"]
    cases = list(range(0, len(y), 128))
    for ix in cases:
        assert scalar(x[ix].tolist()) == y[ix].tolist()
    failures = np.flatnonzero(np.any(y != truth, axis=1)).tolist()
    prev_failures = np.flatnonzero(np.any(control != truth, axis=1)).tolist()
    got = dict(**args, inputs_sha256=sha(x.astype("<i2").tobytes()), targets_sha256=sha(truth.astype("<i2").tobytes()),
               correct=len(y)-len(failures), total=len(y), miss_indices=failures,
               baseline_correct=len(y)-len(prev_failures), baseline_miss_indices=prev_failures,
               scalar_cross_checks=len(cases), phase="author_keyed" if i < 3 else "reviewer")
    if i < 3:
        assert all(got[k] == val for k, val in row.items())
        assert not prev_failures
    print(key, got["correct"], len(y), got["baseline_correct"], flush=True)
    data.append(got)
    suite_file.write_text(json.dumps(data, indent=2) + "\n")
