"""Reproduce the 11 MNIST-medium draws and verify two independent execution paths."""

import argparse
import hashlib
import importlib.util
import json
import platform
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import patch23


HERE = Path(__file__).resolve().parent
SEEDS = (
    3998477591,
    234120107,
    402507367,
    1535691196,
    3084694120,
    1312580067,
    2068597798,
    1556837007,
    2351975188,
    458420173,
    4250865381,
)
PROFILE = "medium-error-targets-v1"
SUTRO = "166268348f366cdeaa23b0c71f4a1004f6ada3b9"
GRID = "5803d89ff799126e5203c451fd436a4ab62f38d4"
OFFICIAL = {
    "data.py": "982bedbc56d928760f47f78017102652fe5492c57e3160e410514ded445744fa",
    "evaluate.py": "b2d9842f4539947cc3a192e8aa29e0490cfd7271c633838b7c81b5e1bff9f697",
}
OPS = ("set", "copy", "add", "sub", "mul", "div", "abs", "eq", "gt", "select")
FLAGS = ("-std=c11", "-O3", "-fno-fast-math", "-ffp-contract=off")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dump(path, contents):
    with path.open("x") as out:
        json.dump(contents, out, indent=2, allow_nan=False)
        out.write("\n")


def load_official(code):
    for file, expected in OFFICIAL.items():
        if sha(code / file) != expected:
            raise ValueError(f"Need {file} at Sutro revision {SUTRO}")
    spec = importlib.util.spec_from_file_location("sutro_data", code / "data.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sources(data, raw):
    arrays = {}
    checksums = {}
    for key in ("train_images", "train_labels"):
        name, expected = data.SOURCES[key]
        source = raw / name
        if data.file_hash(source, "md5") != expected:
            raise ValueError(f"Invalid MNIST source checksum for {name}")
        arrays[key] = data.read_idx(source, 60000, key == "train_images")
        checksums[name] = sha(source)
    return arrays, checksums


def draw(data, arrays, seed, smoke):
    """Use only the official train IDX and the medium profile's two consecutive ranges."""
    params = data.PROFILES[PROFILE]["medium"]
    order = data.source_permutations(seed=seed)[0]
    result = {}
    for split in ("train", "test"):
        if smoke and split == "test":
            # No holdout draw. Mirror reference training images for the tape check.
            result["test_images"] = result["train_images"][:, :, :, ::-1].copy()
            continue
        assert params[split + "_source"] == "train"
        start = params[split + "_offset"]
        n = params[split + "_count"]
        assert n == patch23.N and start == (0 if split == "train" else n)
        ids = order[start : start + n].copy()
        pixels = arrays["train_images"][ids].astype(np.float32)
        pixels /= np.float32(255)
        x = data.area_resize(pixels, params["size"])
        np.clip(x, 0, 1, out=x)
        result[split + "_indices"] = ids
        result[split + "_images"] = x[:, None, :, :]
        result[split + "_labels"] = arrays["train_labels"][ids]
    if not smoke:
        assert len(np.unique(order[: 2 * patch23.N])) == 2 * patch23.N
    return result


def pack(program, path):
    """Transmit the five blocks and explicit (u,v) positions to the C checker."""
    staging, positions = patch23.layout(program)
    assert staging == (32, 64, 31)
    stream = [program.count, program.label, program.output]
    stream.extend(program.inputs.get(j, -1) for j in range(81))
    for _, u, v in positions:
        stream.extend((u, v))
    for name in ("setup", "shape", "learn", "fit", "vote"):
        code = program.sections[name]
        stream.append(len(code))
        for op, d, *args in code:
            stream.extend((OPS.index(op), d, *args, *([-1] * (3 - len(args)))))
    np.asarray(stream, dtype=np.int32).tofile(path)


def independent_replay(exe, program, work, tx, ty, vx):
    """The checker sees exactly the fixed input tape, never test labels."""
    path = work / "input.f32"
    out = work / "output.f32"
    with path.open("wb") as file:
        np.column_stack([tx.reshape(len(tx), 81), ty]).astype(np.float32).tofile(file)
        vx.astype(np.float32, copy=False).tofile(file)
    start = time.perf_counter()
    check = subprocess.run(
        [exe, str(len(tx)), str(len(vx)), program, path, out],
        check=True,
        text=True,
        capture_output=True,
    )
    stamp = json.loads(check.stdout)
    stamp["host_seconds"] = time.perf_counter() - start
    stamp["input_sha256"] = sha(path)
    return np.fromfile(out, dtype=np.float32), stamp


def evaluate(code, work, folder, labels):
    # Render the public evaluator's label field only after both predictions agree.
    np.savez(work / "medium.npz", test_labels=labels)
    path = folder / "official.json"
    cmd = [
        sys.executable,
        "-B",
        code / "evaluate.py",
        "--tier",
        "medium",
        "--data-dir",
        work,
        "--error-target",
        "8",
        "--predictions",
        folder / "predictions.npy",
        "--output",
        path,
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
    record = json.loads(path.read_text())
    return dict(
        correct=record["correct"], total=record["total"], official_accuracy=record["accuracy"]
    )


def run(args):
    args.out.mkdir(parents=True)
    data = load_official(args.code)
    raw, hashes = sources(data, args.raw)
    exe = args.out / "audit"
    subprocess.run([args.cc, *FLAGS, HERE / "patch23_replay.c", "-o", exe], check=True)
    started = time.perf_counter()
    model = patch23.build()
    setup_seconds = time.perf_counter() - started
    score = patch23.schedule(model)
    file = args.out / "program.i32"
    pack(model, file)
    summary = {
        "smoke_test_only": args.smoke,
        "task": "MNIST-medium",
        "profile": PROFILE,
        "primary_error_target_percent": 8,
        "learner": "deterministic, no seed, initialized independently per draw",
        "sutro": SUTRO,
        "grid_model": GRID,
        "isa": "v4",
        "python": platform.python_version(),
        "numpy": np.__version__,
        "platform": [platform.system(), platform.release(), platform.machine()],
        "compiler": subprocess.check_output([args.cc, "--version"], text=True).splitlines()[0],
        "flags": FLAGS,
        "mnist_source_sha256": hashes,
        "official_sha256": OFFICIAL,
        "submission_sha256": {
            name: sha(HERE / name) for name in ("patch23.py", "patch23_run.py", "patch23_replay.c")
        },
        "program_sha256_native": sha(file),
        "program_generation_s": setup_seconds,
        "model_grid_score_per_draw": score,
        "A100": None,
        "draws": [],
    }
    for seed in (data.DEFAULT_SEED,) if args.smoke else SEEDS:
        folder = args.out / str(seed)
        folder.mkdir()
        arrays = draw(data, raw, seed, args.smoke)
        ins = [arrays[key] for key in ("train_images", "train_labels", "test_images")]
        started = time.perf_counter()
        predictions = patch23.recognize(model, *ins)
        elapsed = time.perf_counter() - started
        with tempfile.TemporaryDirectory(dir=folder) as temp:
            replay, receipt = independent_replay(exe, file, Path(temp), *ins)
            np.testing.assert_array_equal(predictions, replay)
            assert receipt["energy_fJ"] == score["energy_fJ"]
            assert receipt["time_ns"] == score["time_ns"]
            assert receipt["input_words"] == 1630000 and receipt["output_words"] == 10000
            for term in ("copy_local", "copy_links"):
                assert receipt[term] == score["energy_components"][term]
            stages = (
                "setup",
                "shape",
                "learn",
                "fit",
                "vote",
                "train_tapes",
                "test_tapes",
                "output_tapes",
            )
            for stage, (energy, cycles) in zip(stages, receipt.pop("by_stage"), strict=True):
                section = score["sections"][stage]
                assert energy == section["energy_fJ"] and cycles == section["cycles"]
            receipt["all_stage_counters_verified"] = True
            np.save(folder / "predictions.npy", predictions)
            entry = dict(
                seed=seed,
                array_sha256={key: data.array_hash(val) for key, val in arrays.items()},
                predictions_sha256=data.array_hash(predictions),
                vector_host_seconds=elapsed,
                scalar_check=receipt,
            )
            if not args.smoke:
                entry.update(evaluate(args.code, Path(temp), folder, arrays["test_labels"]))
            dump(folder / "receipt.json", entry)
            summary["draws"].append(entry)
            print(
                seed,
                entry.get("correct", "smoke"),
                receipt["energy_fJ"],
                receipt["time_ns"],
                flush=True,
            )
    if not args.smoke:
        total = sum(r["total"] for r in summary["draws"])
        correct = sum(r["correct"] for r in summary["draws"])
        assert total == 110000 and len(summary["draws"]) == 11
        summary["overall"] = dict(
            correct=correct,
            total=total,
            mean_percent=100 * correct / total,
            sample_std_pp=statistics.stdev(r["official_accuracy"] * 100 for r in summary["draws"]),
            qualifying_error_bands=[
                b for b in (2, 3, 5, 8, 12) if correct * 100 >= total * (100 - b)
            ],
        )
        print(summary["overall"])
    dump(args.out / "results.json", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--code", type=Path, default=HERE.parents[1] / "code")
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cc", default="cc")
    parser.add_argument("--smoke", action="store_true")
    run(parser.parse_args())
