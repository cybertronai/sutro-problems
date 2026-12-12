"""Offline comparison on a captured Rust sweep. Never launches a search."""

from __future__ import annotations

import argparse
import json
from hashlib import sha256
from pathlib import Path
from random import Random
from statistics import median
from time import perf_counter

from matmul.compounding16 import archive
from matmul.compounding16.windows.search import pack, select
from matmul.submissions.search_64431 import core

from . import bridges, deadlines
from .crossing import build
from .groups import symbol_table


def benchmark(tag, source=None):
    directory = archive.WORK / "schedule" / "rust" / tag
    command = json.loads((directory / "command.json").read_text())
    row = json.loads((directory / "runs.jsonl").read_text().splitlines()[0])
    stem = directory / "step-0000"
    request = stem.with_suffix(".input").read_text()
    raw = stem.with_suffix(".raw").read_text()
    expected = stem.with_suffix(".ir").read_text()
    if source is not None:
        body = Path(source).read_text()
    elif Path(command[1]).is_file():
        body = Path(command[1]).read_text()
    else:
        body = archive.fetch(row["parent"]).decode()
    assert sha256(body.encode()).hexdigest() == row["parent"]
    assert sha256(expected.encode()).hexdigest() == row["child"]

    def option(key, default):
        return (
            command[command.index("--" + key) + 1] if "--" + key in command else default
        )

    def number(key, default):
        return int(option(key, default))

    engine = option("engine", "bridges")
    if engine not in ("bridges", "deadlines"):
        raise ValueError("unsupported comparison")
    seed = number("seed", 721)
    width = number("width", 39)
    sample = number("sample", 0)
    neutral = number("neutral", 0)
    config = (
        number("budget", 47000),
        number("band", 22),
        number("scratch", 3),
        number("top", 7),
        number("mode", 1903),
        number("eager", 1),
        seed,
        number("extra", -1 if engine == "deadlines" else 3),
    )

    def control():
        start = perf_counter()
        p = core.parse_ir(body)
        symbol_table(p)
        before = core.assignment_score(p)
        rng = Random(seed)
        packed = pack(p) + " ".join(map(str, config)) + "\n"
        if engine == "deadlines":
            starts = list(
                range(
                    512 + number("offset", 0),
                    len(p.assignment) - width + 1,
                    number("stride", 5),
                )
            )
            rng.shuffle(starts)
            if sample:
                starts = starts[:sample]
            packed += f"{len(starts)}\n" + "".join(f"{l} {l + width}\n" for l in starts)
            opts = list(deadlines.unpack(raw, p))
            render = build
        else:
            args = (
                width,
                number("radius", 4),
                number("minimum", 1),
                number("span", 50),
                number("family", 7),
                sample,
                number("maxloss", 3),
                number("jitter", 0),
                number("arity", 2),
                number("drift", 0),
            )
            packed += " ".join(map(str, args[:-1])) + "\n" + str(args[-1]) + "\n"
            opts = list(bridges.unpack(raw, p))
            render = bridges.build
        chosen = select(opts, rng, limit=neutral)
        ir = render(p, chosen)
        final = core.parse_ir(ir)
        symbol_table(final)
        score = core.assignment_score(final)
        elapsed = perf_counter() - start
        assert before == row["before"] and score == row["score"]
        assert len(opts) == row["found"] and len(chosen) == row["selected"]
        assert ir == expected and packed == request
        return elapsed

    control()
    rounds = row["benchmark"]["driver_repeats"]
    times = [control() for _ in range(rounds)]
    py = median(times)
    rust = row["benchmark"]["median_seconds"]
    kernel = row["kernel_seconds"]
    report = dict(
        tag=tag,
        command=command,
        parent=row["parent"],
        child=row["child"],
        before=row["before"],
        score=row["score"],
        proposals=row["proposals"],
        found=row["found"],
        selected=row["selected"],
        rounds=rounds,
        request_sha=sha256(request.encode()).hexdigest(),
        stream_sha=sha256(raw.encode()).hexdigest(),
        python_median_seconds=py,
        rust_median_seconds=rust,
        driver_ratio=py / rust,
        kernel_seconds=kernel,
        estimated_total_ratio=(py + kernel) / (rust + kernel),
    )
    (directory / "driver.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        tag,
        rounds,
        row["score"],
        f"Python {1000 * py:.2f} ms, Rust {1000 * rust:.2f} ms, "
        f"driver {py / rust:.2f}x, kernel {kernel * 1000:.2f} ms, "
        f"estimated whole sweep {(py + kernel) / (rust + kernel):.3f}x",
        flush=True,
    )
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tags", nargs="+")
    p.add_argument("--source")
    cfg = p.parse_args()
    for tag in cfg.tags:
        benchmark(tag, cfg.source)
