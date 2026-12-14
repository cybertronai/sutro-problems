"""Additional paired fits for PRs 163 and 164 on the same public MNIST pool."""
import hashlib
import json
from pathlib import Path
import platform
import statistics
import subprocess
import sys

import numpy as np

if not __debug__:
    raise RuntimeError("Verification needs Python assertions enabled")

root, raw, work = (Path(s).resolve() for s in sys.argv[1:])
sys.path.insert(0, str(root))
from mnist.code import data, evaluate

sub = root / "mnist/submissions"
cosine = sub / "cosine-fold36/results"
oculus = sub / "oculus31"
cf = json.loads((cosine / "manifest.json").read_bytes())
oc = json.loads((oculus / "predictions.json").read_bytes())
assert data.file_hash(work / "cf36.bin") == cf["bytecode_sha256"]
assert data.file_hash(work / "run.bin") == oc["bytecode"]


def load(kind):
    filename, md5 = data.SOURCES["train_" + kind]
    path = raw / filename
    assert data.file_hash(path, "md5") == md5
    assert data.file_hash(path) == cf["train_" + kind + "_gz_sha256"] == oc["raw_" + kind]
    return data.read_idx(path, 60000, kind == "images")


pixels, labels = load("images"), load("labels")
profile = "medium-error-targets-v1"
tier = data.PROFILES[profile]["medium"]
assert tier["train_count"] == tier["test_count"] == tier["test_offset"] == 10000
assert tier["train_offset"] == 0 and tier["size"] == 9
assert tier["train_source"] == tier["test_source"] == "train"
runs, predictions = [], []
for i in range(11):
    key = f"sutro-problems/{cf['bytecode_sha256']}/{oc['bytecode']}/{i}"
    seed = int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big")
    assert str(seed) not in oc["draws"] and str(seed) not in {d["seed_decimal"] for d in cf["draws"]}
    ids = data.source_permutations(seed=seed)[0][:20000]
    assert len(np.unique(ids)) == 20000
    images = data.area_resize(pixels[ids].astype("f") / np.float32(255), 9)
    images = np.clip(images, 0, 1)
    train, test = images[:10000], images[10000:]
    y = labels[ids[:10000]]
    row = {"seed": str(seed), "indices_sha256": data.array_hash(ids),
           "images_sha256": data.array_hash(images), "train_labels_sha256": data.array_hash(y)}
    pair = {}
    for name, dtype, exe, out in [
        ("cosine-fold36", "<f4", ["cf36"], "out.f32"),
        ("oculus31", "<u4", ["replay", "run.bin", "tape.f32", "out.u32"], "out.u32"),
    ]:
        tape = work / "tape.f32"
        tape.write_bytes(train.tobytes() + y.astype(dtype).tobytes() + test.tobytes())
        assert tape.stat().st_size == 1630000 * 4
        (work / out).unlink(missing_ok=True)
        cmd = [work / exe[0], *exe[1:]]
        subprocess.run(cmd, cwd=work, check=True, timeout=60, stdout=subprocess.PIPE)
        result = np.fromfile(work / out, dtype=dtype)
        assert result.shape == (10000,) and np.isin(result, np.arange(10)).all()
        pair[name] = result.astype("<i8")
        row[name] = {"prediction_sha256": data.array_hash(pair[name])}
    predictions.append((pair, ids[10000:]))
    runs.append(row)

summary = {}
for name in ("cosine-fold36", "oculus31"):
    counts = []
    for row, (pair, ids) in zip(runs, predictions, strict=True):
        score = evaluate.score_predictions(pair[name], labels[ids])
        assert score["total"] == 10000
        row[name]["correct"] = score["correct"]
        counts.append(score["correct"])
    summary[name] = dict(correct=sum(counts), total=110000, mean_percent=sum(counts) / 1100,
                         sample_sd_pp=statistics.stdev(counts) / 100)
print(json.dumps({"profile": profile, "python": platform.python_version(), "numpy": np.__version__,
                  "summary": summary, "draws": runs}, indent=2))
