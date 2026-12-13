"""Freeze bytes first. Generate one unfiltered group of five fresh, paired releases.
The in-process comparison runs the two entrants separately with distinct graph state.
Each method gets *only* train_x, train_y and test_x. No test labels enter its code.
"""

import datetime, secrets, sys, hashlib, json, pathlib, statistics, importlib.util
import numpy as np
import torch as t

M = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(M))
import mnist

SEED = 20261212
D5 = M / "submissions/wd-ladder-w480-s240-d5-20261025/submission.py"


def load(path, name="learner"):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def main():
    src = pathlib.Path(sys.argv[1]).resolve()
    rdir = pathlib.Path(sys.argv[2]).resolve()
    m = rdir / "freeze.json"
    run = rdir / "result.json"
    entrants = {"proposed": (src, "metric_d5"), "record": (D5, "ladder_kernel")}
    verify = {}
    for ident, (f, fn) in entrants.items():
        mnist.check_source(f.read_bytes(), fn)
        verify[ident] = dict(
            sha256=digest(f),
            function=fn,
            bytes=f.stat().st_size,
            review_flags=mnist.review_flags(f.read_bytes()),
        )
    assert digest(D5) == "132a5e02097ae2d8a776d0e5dd9706bb935a3d5a39ae27ffe025e299511f7b44"
    rdir.mkdir(exist_ok=True, parents=True)
    assert not run.exists(), "group already recorded"
    if m.exists():
        raise RuntimeError("use the original saved seeds for a documented harness failure")
    copy = rdir / "submission.py"
    if copy.exists():
        raise FileExistsError(copy)
    copy.write_bytes(src.read_bytes())
    assert digest(copy) == digest(src)
    write(
        m,
        dict(
            frozen_at=now(),
            sources=verify,
            script=digest(pathlib.Path(__file__)),
            scorer=digest(M / "mnist.py"),
            scope="five independent fresh mnist.draw inputs; first predictions counted, no exclusions; local unsandboxed, no energy. Repeated pairs for timing only, L2 flushed, each full refit is timed by CUDA events. Same device and preferred linalg backend. Each call starts from scratch on its current data.",
            repeats=5,
        ),
    )
    meta = json.loads(m.read_text())
    assert meta["sources"] == verify
    t.backends.cuda.preferred_linalg_library("cusolver")
    t.manual_seed(SEED)
    result = dict(
        started_at=now(),
        gpu=t.cuda.get_device_name(),
        torch=t.__version__,
        cuda=t.version.cuda,
        entrants=verify,
        draws=[],
    )
    funcs = {k: getattr(load(path, "learner_" + k), fn) for k, (path, fn) in entrants.items()}
    flush = t.empty(mnist.L2_FLUSH_BYTES // 4, device="cuda", dtype=t.int32)
    warm = mnist.draw("fashion", SEED)
    xyz = [t.from_numpy(a).cuda() for a in warm[:3]]
    for k, f in funcs.items():
        f(*xyz)
        t.cuda.synchronize()
    a, b = t.cuda.Event(enable_timing=True), t.cuda.Event(enable_timing=True)
    seeds = (
        [secrets.randbits(128) for i in range(5)]
        if len(sys.argv) == 3
        else json.loads(pathlib.Path(sys.argv[3]).read_text())["seeds"]
    )
    assert len(set(seeds)) == len(seeds) == 5
    write(rdir / "seeds.json", dict(created_at=now(), seeds=seeds, replay=len(sys.argv) > 3))
    for i, seed in enumerate(seeds):
        data = mnist.draw("mnist", seed)
        inputs = [t.from_numpy(v).cuda() for v in data[:3]]
        row = dict(
            seed=seed,
            input_sha256=hashlib.sha256(b"".join(v.tobytes() for v in data[:3])).hexdigest(),
            **{k: dict(ms=[], errors=[], hashes=[]) for k in funcs}
        )
        for j in range(meta["repeats"]):
            for k in list(funcs)[:: 1 if (i + j) % 2 == 0 else -1]:
                for x, v in zip(xyz, inputs):
                    x.copy_(v)
                flush.zero_()
                t.cuda.synchronize()
                a.record()
                pred = funcs[k](*xyz)
                b.record()
                t.cuda.synchronize()
                assert (
                    type(pred) == t.Tensor
                    and pred.shape == (10000,)
                    and pred.device == xyz[0].device
                    and pred.dtype in (t.int8, t.uint8, t.int16, t.int32, t.int64)
                )
                v = pred.cpu().numpy()
                assert v.min() >= 0 and v.max() <= 9
                row[k]["ms"].append(a.elapsed_time(b))
                row[k]["errors"].append(int((v != data[3]).sum()))
                row[k]["hashes"].append(hashlib.sha256(v.astype(np.uint8).tobytes()).hexdigest())
        result["draws"].append(row)
        print(
            i,
            [(k, row[k]["errors"], round(statistics.median(row[k]["ms"]), 4)) for k in funcs],
            flush=True,
        )
        write(run, result)
    for k in funcs:
        times = [v for r in result["draws"] for v in r[k]["ms"]]
        err = [r[k]["errors"][0] / 100 for r in result["draws"]]
        result[k] = dict(
            median_ms=statistics.median(times),
            mean_ms=statistics.mean(times),
            errors_pct=err,
            passed=sum(v <= 1.90 for v in err),
            median_error_pct=statistics.median(err),
            worst_error_pct=max(err),
        )
    result["speedup"] = result["record"]["median_ms"] / result["proposed"]["median_ms"]
    result["ended_at"] = now()
    write(run, result)
    print({k: v for k, v in result.items() if k not in ("draws", "entrants")})


if __name__ == "__main__":
    main()
