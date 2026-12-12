"""Verify the frozen copy-tree experiment, optionally regenerating the search."""

import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path

from matmul.submissions.search_64431 import core

from ..verify import DEFAULT, load

START = "646e27ac62532157"
CYCLE = "eab38b2740e2631a"
FOLD = "af743f0317c009be"
CONTROLS = {
    CYCLE: ("rtsbg", None, 10, 61792),
    FOLD: ("h", 0, 1, 61793),
    "f47e61a151cc8a9f": ("rts", 0, 10, 61817),
    "c7da140d7f103639": ("rtsg", 0, 10, 61817),
    "510fa8b35d25411d": ("rtsb", 0, 10, 61799),
    "a29f47bb2af3ddab": ("rtsbg", 0, 10, 61793),
    "1a87e0541bb7925c": ("rtsbg", 1, 10, 61792),
    "98e4ca2e66bc0454": ("rtsbg", -1, 10, 61793),
}


def collapse(body):
    """Erase input copies and measure the cost attributable to each input."""
    p = core.parse_ir(body)
    labels = list(range(512))
    costs = [0] * 512
    ops = []
    for op in p.ops:
        args = tuple(labels[s] for s in op.src)
        for src, raw in zip(op.src, args):
            if raw < 512:
                costs[raw] += core.cost(p.assignment[src])
        if op.code == "copy":
            assert args[0] < 512
            labels.append(args[0])
        else:
            labels.append(512 + len(ops))
            ops.append((op.code, args))
    return (ops, tuple(labels[v] for v in p.outputs)), costs


MOVE_START = "46e8798a99b698e9"
MOVES = (
    ("bef9738a4bf56e21", 343747, "end", 1200, 0.85, 0, 0, 9, 2, 323, (10, 23)),
    ("3554a3bbd8968696", 2819334, "later", 2300, 1.0, -1, 1, 5, 1, 239, (13, 29)),
)


def dependencies(body):
    """Expand the ordered arithmetic operands of every output, erasing copies."""
    p = core.parse_ir(body)
    expr = list(p.inputs)
    for op in p.ops:
        args = tuple(expr[v] for v in op.src)
        expr.append(args[0] if op.code == "copy" else (op.code, *args))
    return [expr[v] for v in p.outputs]


def check_moves(bodies, index, native):
    body = bodies[MOVE_START]
    assert core.verify_ir(body)["score"] == 61742
    graph = dependencies(body)
    for step, (
        key,
        seed,
        method,
        count,
        neutral,
        pref,
        mode,
        limit,
        trials,
        n,
        move,
    ) in enumerate(MOVES, 1):
        assert index[key]["parent"] == sha256(body.encode()).hexdigest()
        expected = bodies[key]
        item = core.verify_ir(expected)
        assert item["score"] == 61742 - step
        assert dependencies(expected) == graph
        if native:
            from .displace import sweep

            child, score, stats, events = sweep(
                body, seed, method, 5, count, neutral, pref, mode, limit, trials
            )
            assert child == expected and score == item["score"]
            assert len(events) == n and stats["gain"] == 1
            assert [(t, u) for t, u, _, gain in events if gain] == [move]
        print(
            key, item["score"], item["operations"]["copy"], "copies", item["read_costs"]
        )
        body = expected


def check(folder=DEFAULT, native=False):
    _, data, bodies = load(folder)
    by_short = {h[:16]: b.decode() for h, b in bodies.items()}
    parent = by_short[START]
    start = core.verify_ir(parent)
    assert start["score"] == 61817
    old, initial = collapse(parent)
    print(
        START,
        start["score"],
        start["operations"]["copy"],
        "copies",
        start["read_costs"],
    )
    for key in (CYCLE, FOLD):
        body = by_short[key]
        item = core.verify_ir(body)
        score = CONTROLS[key][-1]
        assert item["score"] == score
        new, final = collapse(body)
        assert old == new
        saved = [u - v for u, v in zip(initial, final)]
        counts = Counter(saved)
        assert counts == {0: 512 - (61817 - score), 1: 61817 - score}
        assert sum(saved[256:]) == 0
        print(
            key,
            score,
            item["operations"]["copy"],
            "copies",
            item["read_costs"],
            counts[1],
            "cheaper left inputs",
        )
    index = {p["sha"][:16]: p for p in data["programs"]}
    for key, (_, _, n, score) in CONTROLS.items():
        assert index[key]["score"] == score
        for _ in range(n):
            key = index[key]["parent"][:16]
        assert key == START
    check_moves(by_short, index, native)
    return parent, index


def regenerate(parent, index, controls=False):
    from matmul.constructive16.panel_search.donors import Library

    from .direct import sweep

    for key, (modes, preference, n, target) in CONTROLS.items():
        if not controls and key not in (CYCLE, FOLD):
            continue
        ancestors = []
        q = key
        for _ in range(n):
            ancestors.append(index[q]["sha"])
            q = index[q]["parent"][:16]
        body = parent
        for i, expected in enumerate(reversed(ancestors)):
            pref = i % 3 - 1 if preference is None else preference
            body, score, _ = sweep(Library(body), 2201 + 119 * i, modes, 0, pref)
            digest = sha256(body.encode()).hexdigest()
            assert digest == expected, (digest, expected)
            assert core.verify_ir(body)["score"] == score
            print(modes, pref, i + 1, score, digest[:16], flush=True)
        assert score == target


def benchmark(folder, binary):
    """Time the two archived product shifts against their original Python driver."""
    import json
    import subprocess
    from statistics import median
    from time import perf_counter

    from .displace import sweep

    _, _, programs = load(folder)
    bodies = {h[:16]: b.decode() for h, b in programs.items()}
    cases = json.loads(
        Path(__file__).with_name("rust").joinpath("benchmark.json").read_text()
    )["cases"]
    totals = [0.0, 0.0]
    for (
        key,
        seed,
        method,
        count,
        neutral,
        pref,
        mode,
        limit,
        trials,
        n,
        _,
    ), case in zip(MOVES, cases, strict=True):
        body = bodies[case["parent"]]
        assert case["child"] == key
        path = (
            Path(__file__).resolve().parents[1]
            / "work"
            / "copies"
            / "rust"
            / f"fixture-{case['parent']}.ir"
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(body)
        times = [[], []]
        for i in range(3):
            for rust in (i % 2, 1 - i % 2):
                if rust:
                    cli = [
                        binary,
                        "--file",
                        path,
                        "--expect",
                        key,
                        *case["args"].split(),
                    ]
                    stats = json.loads(subprocess.check_output(cli))
                    assert stats["sha"] == sha256(bodies[key].encode()).hexdigest()
                    assert stats["moves"] == n and stats["score"] == case["score"]
                    elapsed = stats["seconds"]
                else:
                    start = perf_counter()
                    child, score, stats, events = sweep(
                        body, seed, method, 5, count, neutral, pref, mode, limit, trials
                    )
                    elapsed = perf_counter() - start
                    assert (
                        child == bodies[key]
                        and score == case["score"]
                        and len(events) == n
                    )
                assert all(
                    stats[k] == case[k]
                    for k in ("tested", "placements", "solves", "nodes")
                )
                times[rust].append(elapsed)
        for k in (0, 1):
            totals[k] += median(times[k])
        print(
            json.dumps(
                {"child": key, "python_seconds": times[0], "rust_seconds": times[1]}
            )
        )
    print(
        f"Sum of medians was {totals[0]:.3f}s for Python and {totals[1]:.3f}s for Rust, a {totals[0] / totals[1]:.2f}× speedup."
    )


def benchmark_fold(folder, binary):
    """Compare the archived 24-point fold without using a live archive."""
    import json
    import subprocess
    from statistics import median
    from time import perf_counter

    from matmul.constructive16.panel_search.donors import Library

    from .direct import sweep

    _, _, programs = load(folder)
    bodies = {h[:16]: b.decode() for h, b in programs.items()}
    path = (
        Path(__file__).resolve().parents[1]
        / "work"
        / "copies"
        / "rust"
        / f"fixture-{START}.ir"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(bodies[START])
    times = [[], []]
    for i in range(7):
        for rust in (i % 2, 1 - i % 2):
            if rust:
                cli = [
                    binary,
                    "--file",
                    path,
                    "--expect",
                    FOLD,
                    "--seed",
                    "2201",
                    "--direction",
                    "fold",
                    "--neutral",
                    "1",
                ]
                stats = json.loads(subprocess.check_output(cli))
                assert stats["sha"] == sha256(bodies[FOLD].encode()).hexdigest()
                assert (
                    stats["score"] == 61793
                    and stats["moves"] == 42
                    and stats["placements"] == 34823
                )
                elapsed = stats["seconds"]
            else:
                start = perf_counter()
                child, score, stats = sweep(Library(bodies[START]), 2201, "h", 0, 0)
                elapsed = perf_counter() - start
                assert child == bodies[FOLD] and score == 61793 and stats["fold"] == 42
            assert stats["offers"] == 98
            times[rust].append(elapsed)
    print(
        json.dumps(
            {"child": FOLD, "python_seconds": times[0], "rust_seconds": times[1]}
        )
    )
    print(
        f"Fold medians were {median(times[0]):.3f}s for Python and {median(times[1]):.3f}s for Rust, a {median(times[0]) / median(times[1]):.2f}× speedup."
    )


def benchmark_trees(parent, index, binary):
    """Compare ten complete legacy tree sweeps, checking each intermediate hash."""
    import json
    import subprocess
    from statistics import median
    from time import perf_counter

    from matmul.constructive16.panel_search.donors import Library

    from .direct import sweep

    expected = []
    key = CYCLE
    while key != START:
        expected.append(index[key]["sha"])
        key = index[key]["parent"][:16]
    expected.reverse()
    assert len(expected) == 10
    path = (
        Path(__file__).resolve().parents[1]
        / "work"
        / "copies"
        / "rust"
        / f"fixture-{START}.ir"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(parent)
    times = [[], []]
    for i in range(3):
        for rust in (i % 2, 1 - i % 2):
            if rust:
                cli = [
                    binary,
                    "--file",
                    path,
                    "--seed",
                    "2201",
                    "--direction",
                    "legacy",
                    "--neutral",
                    "1",
                    "--rounds",
                    "10",
                    "--restart",
                    "0",
                    "--cycle",
                ]
                rows = [
                    json.loads(line)
                    for line in subprocess.check_output(cli).splitlines()
                ]
                assert [r["sha"] for r in rows] == expected
                assert rows[-1]["score"] == 61792
                elapsed = sum(r["seconds"] for r in rows)
            else:
                body = parent
                elapsed = 0.0
                for j, digest in enumerate(expected):
                    start = perf_counter()
                    body, score, _ = sweep(
                        Library(body), 2201 + 119 * j, "rtsbg", 0, j % 3 - 1
                    )
                    elapsed += perf_counter() - start
                    assert sha256(body.encode()).hexdigest() == digest
                assert score == 61792
            times[rust].append(elapsed)
    print(
        json.dumps(
            {"child": CYCLE, "python_seconds": times[0], "rust_seconds": times[1]}
        )
    )
    print(
        f"Ten-pass medians were {median(times[0]):.3f}s for Python and {median(times[1]):.3f}s for Rust, a {median(times[0]) / median(times[1]):.2f}× speedup."
    )


def matched_repairs(folder, binary):
    """Run the native movement and window solver on the frozen archive records."""
    import json
    import subprocess

    _, _, programs = load(folder)
    bodies = {h[:16]: b for h, b in programs.items()}
    cases = json.loads(
        Path(__file__).with_name("rust").joinpath("repair-cases.json").read_text()
    )
    base = Path(__file__).resolve().parents[1] / "work" / "copies" / "rust"
    base.mkdir(parents=True, exist_ok=True)
    for case in cases:
        key = case["parent"]
        path = base / f"fixture-{key}.ir"
        path.write_bytes(bodies[key])
        out = base / f"replay-{key}"
        cli = [
            binary,
            "--file",
            path,
            "--expect",
            case["child"],
            "--expect-repair",
            case["repair"],
            "--control",
            "--out",
            out,
            *case["args"].split(),
        ]
        stats = json.loads(subprocess.check_output(cli))
        assert stats["control_score"] == case["control_score"]
        assert stats["repaired"] == case["score"]
        for suffix, field in [("", "child"), ("-repair", "repair")]:
            content = (out / f"pass-0000{suffix}.ir").read_bytes()
            assert content == bodies[case[field]]
            assert (
                core.verify_ir(content.decode())["score"]
                == stats["score" if not suffix else "repaired"]
            )
        if "control_sha" in stats:
            control = (out / "pass-0000-control.ir").read_text()
            assert core.verify_ir(control)["score"] == case["control_score"]
        print(
            case["repair"],
            stats["moves"],
            "shifts, original",
            stats["control_score"],
            "shifted",
            stats["repaired"],
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=DEFAULT)
    p.add_argument(
        "--regenerate", action="store_true", help="Recreate both winning experiments"
    )
    p.add_argument("--controls", action="store_true", help="Also recreate six variants")
    p.add_argument(
        "--moves",
        action="store_true",
        help="Recreate two relocations with the native relay solver",
    )
    p.add_argument(
        "--timings",
        type=Path,
        metavar="BINARY",
        help="Compare two archived sweeps against a Rust copy-search binary",
    )
    p.add_argument(
        "--fold-timings",
        type=Path,
        metavar="BINARY",
        help="Compare the folded capture sweep with Rust",
    )
    p.add_argument(
        "--trees-timings",
        type=Path,
        metavar="BINARY",
        help="Compare all ten archived copy-tree sweeps with Rust",
    )
    p.add_argument(
        "--repairs",
        type=Path,
        metavar="BINARY",
        help="Replay Rust product shifts and matched window repairs",
    )
    opt = p.parse_args()
    parent, index = check(opt.folder, opt.moves)
    if opt.regenerate or opt.controls:
        regenerate(parent, index, opt.controls)
    if opt.timings:
        benchmark(opt.folder, opt.timings.resolve())
    if opt.fold_timings:
        benchmark_fold(opt.folder, opt.fold_timings.resolve())
    if opt.trees_timings:
        benchmark_trees(parent, index, opt.trees_timings.resolve())
    if opt.repairs:
        matched_repairs(opt.folder, opt.repairs.resolve())
