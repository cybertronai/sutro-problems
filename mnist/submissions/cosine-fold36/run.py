"""Blind generation and separate evaluation, driven by the frozen protocol."""

import argparse
import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path
from statistics import stdev
from time import perf_counter

import numpy as np

from program import N

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from mnist.code import data, evaluate

DRAWS = 11
PROFILE = "medium-error-targets-v1"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def seed(i):
    key = f"cosine-fold36/lyjlcbhtq/medium-v1/{i}".encode("ascii")
    return int.from_bytes(hashlib.sha256(key).digest()[:8], "big")


def indices(i):
    order = data.source_permutations(seed=seed(i))[0]
    train, test = order[:N], order[N : 2 * N]
    require(len(np.unique(order[: 2 * N])) == 2 * N, "disjointness")
    return train, test


def source(raw, name):
    return data.download_source(raw, *data.SOURCES["train_" + name])


def resized(images, rows):
    # Independent image operations. Use the upstream float32 expression throughout.
    pixels = images[rows].astype(np.float32)
    pixels /= np.float32(255)
    x = data.area_resize(pixels, 9)
    np.clip(x, 0.0, 1.0, out=x)
    return x[:, None, :, :]


def json_file(path, value):
    with path.open("x", encoding="ascii", newline="\n") as stream:
        json.dump(value, stream, indent=2)
        stream.write("\n")


def interpret(exe, work, train_x, train_y, test_x, audit=False):
    """The child receives only the v4 blocks and the three-array input tape."""
    require(train_x.shape == test_x.shape == (N, 1, 9, 9), "images")
    require(train_y.shape == (N,) and np.all((train_y >= 0) & (train_y <= 9)), "labels")
    with (work / "tape.f32").open("wb") as f:
        for a in (train_x, train_y, test_x):
            a.astype("<f4", copy=False).tofile(f)
    t0 = perf_counter()
    subprocess.run([str(exe.resolve())] + (["audit"] if audit else []), cwd=work, check=True)
    seconds = perf_counter() - t0
    y = np.fromfile(work / "out.f32", dtype="<f4")
    require(y.shape == (N,) and np.isfinite(y).all(), "malformed output")
    require(np.isin(y, np.arange(10)).all(), "non-digit output")
    if audit:
        expected = json.loads((work / "grid.json").read_text(encoding="ascii"))
        require(
            data.file_hash(work / "accesses.u64") == expected["hub_access_vector_sha256"],
            "measured per-slot access counts disagree with grid score",
        )
    return y.astype(np.int64), seconds


def predict(raw, work, results, exe):
    results.mkdir(parents=True, exist_ok=False)
    image_path, label_path = source(raw, "images"), source(raw, "labels")
    images = data.read_idx(image_path, 60000, True)
    # The source file is shared by all draws. Decode its training rows only on demand.
    # Its official train labels can be test labels on another draw. No cross-draw state.
    import gzip
    import struct

    with gzip.open(label_path, "rb") as f:
        require(struct.unpack(">II", f.read(8)) == (2049, 60000), "bad label header")
        label_bytes = f.read()
    require(len(label_bytes) == 60000, "label count")
    grid = json.loads((work / "grid.json").read_text(encoding="ascii"))
    require(data.file_hash(work / "cf36.bin") == grid["bytecode_sha256"], "stale bytecode")
    experiment = {
        "profile": PROFILE,
        "learner_seed": None,
        "numpy": np.__version__,
        "python": platform.python_version(),
        "machine": platform.machine(),
        "train_images_gz_sha256": data.file_hash(image_path),
        "train_labels_gz_sha256": data.file_hash(label_path),
        "exe_sha256": data.file_hash(exe),
        "bytecode_sha256": grid["bytecode_sha256"],
        "draws": [],
    }
    json_file(results / "grid.json", grid)
    combined = hashlib.sha256()
    for i in range(DRAWS):
        train, test = indices(i)
        tx, vx = resized(images, train), resized(images, test)
        ty = np.fromiter((label_bytes[k] for k in train), dtype=np.int64, count=N)
        pred, seconds = interpret(exe, work, tx, ty, vx, audit=(i == 0))
        archive = results / f"draw-{i:02}.npz"
        np.savez_compressed(archive, predictions=pred)
        combined.update(pred.astype("<i8", copy=False).tobytes())
        record = {
            "npz_sha256": data.file_hash(archive),
            "draw": i,
            "seed_decimal": str(seed(i)),
            "train_indices": data.array_hash(train),
            "test_indices": data.array_hash(test),
            "train_images": data.array_hash(tx),
            "train_labels": data.array_hash(ty),
            "test_images": data.array_hash(vx),
            "predictions": data.array_hash(pred),
            "input_tape": data.file_hash(work / "tape.f32"),
            "output_tape": data.file_hash(work / "out.f32"),
            "checked_dynamic_slot_counts": i == 0,
            "interpreter_seconds": seconds,
        }
        experiment["draws"].append(record)
        print(i, record["predictions"], flush=True)
    experiment["digits_sha256"] = combined.hexdigest()
    json_file(results / "manifest.json", experiment)


def frozen_predictions(results):
    doc = json.loads((results / "manifest.json").read_text(encoding="ascii"))
    require(len(doc["draws"]) == DRAWS, "incomplete experiment")
    predictions = []
    for i, row in enumerate(doc["draws"]):
        path = results / f"draw-{i:02}.npz"
        require(data.file_hash(path) == row["npz_sha256"], "prediction file changed")
        pred = evaluate.load_predictions(path)
        require(pred.shape == (N,) and pred.dtype == np.int64, "prediction format")
        require(row["predictions"] == data.array_hash(pred), "prediction hash")
        require(row["seed_decimal"] == str(seed(i)) and row["draw"] == i, "draw order")
        train, test = indices(i)
        require(row["train_indices"] == data.array_hash(train), "train index hash")
        require(row["test_indices"] == data.array_hash(test), "test index hash")
        require(row["output_tape"] == data.array_hash(pred.astype(np.float32)), "output hash")
        predictions.append(pred)
    require(data.array_hash(np.concatenate(predictions)) == doc["digits_sha256"], "digits hash")
    return doc, predictions


def assess(raw, results):
    doc, predictions = frozen_predictions(results)
    label_path = source(raw, "labels")
    require(data.file_hash(label_path) == doc["train_labels_gz_sha256"], "label file changed")
    labels = data.read_idx(label_path, 60000, False)
    counts, rows = [], []
    for i, pred in enumerate(predictions):
        train, test = indices(i)
        require(
            data.array_hash(labels[train]) == doc["draws"][i]["train_labels"], "train label hash"
        )
        y = labels[test]
        official = evaluate.score_predictions(pred, y)
        correct = int(np.count_nonzero(pred == y))
        require(official["correct"] == correct and official["total"] == N, "upstream mismatch")
        rows.append({"draw": i, "correct": correct, "total": N, "test_labels": data.array_hash(y)})
        counts.append(correct)
    total, correct = DRAWS * N, sum(counts)
    out = {
        "digits_sha256": doc["digits_sha256"],
        "draws": rows,
        "correct": correct,
        "total": total,
        "mean_percent": 100 * correct / total,
        "sample_sd_pp": stdev(100 * n / N for n in counts),
        "bands": {
            str(e): evaluate.accuracy_target_status(correct, total, str(100 - e))
            for e in (2, 3, 5, 8, 12)
        },
    }
    target = results / "accuracy.json"
    if target.exists():
        require(json.loads(target.read_text(encoding="ascii")) == out, "saved score changed")
    else:
        json_file(target, out)
    print("correct:", counts)
    print(correct, "/", total, out["mean_percent"], "+/-", out["sample_sd_pp"], "pp")
    print(
        "passing error bands:", [e for e, v in out["bands"].items() if v["meets_accuracy_target"]]
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="action", required=True)
    for name in ("predict", "assess"):
        part = sub.add_parser(name)
        part.add_argument("raw", type=Path)
        part.add_argument("results", type=Path)
        if name == "predict":
            part.add_argument("work", type=Path)
            part.add_argument("exe", type=Path)
    args = ap.parse_args()
    profile = data.PROFILES[PROFILE]["medium"]
    require(
        profile
        == {
            "size": 9,
            "train_count": N,
            "test_count": N,
            "train_source": "train",
            "test_source": "train",
            "train_offset": 0,
            "test_offset": N,
        },
        "profile drift",
    )
    if args.action == "predict":
        predict(args.raw, args.work, args.results, args.exe)
    else:
        assess(args.raw, args.results)


if __name__ == "__main__":
    main()
