"""Regenerate two costly moves followed by repairs from the frozen archive."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import tempfile
from pathlib import Path

from matmul.submissions.search_64431 import core

from ..verify import DEFAULT, load
from . import search

CASES = (
    (
        23204,
        18,
        2,
        15,
        "25/44000/220",
        (
            (61734, "5bd0deefa021c5b16abafadf9ac67967066810c4f4041a510ef7c617c504a719"),
            (61736, "b5acea556177a99254c61937b3957663852a4599ac02b55bb0469f7b3591cf7b"),
            (61733, "47f41ae6b669f6c39eaad74b9e96b659b3255eb3a67a5bdfaf01dadbdde8ce8b"),
        ),
    ),
    (
        23313,
        20,
        3,
        31,
        "24/37000/240,33/72000/96",
        (
            (61732, "285039c6b7222bf6c4b4b3af7300a86b6150d60f86a01c086ffe5240e323fa43"),
            (61735, "fe663f38fa4a8ab887b9f153241838d1f24ae90fc4f7917e83fd5e68a78bc869"),
            (61732, "52eaca0513bdd46a9d6ef697bd620a1c6e630ec5e7102b20b10ca9ca85a5c063"),
            (61731, "64d8e7aafbc6af10e11dffbb8ab3c0dafffca30b48836a5e2e674b858119a62c"),
        ),
    ),
)


def invoke(exe, mode, parent, folder, *flags):
    out = subprocess.run(
        [exe, mode, "--parent", parent, "--output", folder, *map(str, flags)],
        text=True,
        capture_output=True,
        check=True,
    )
    return [json.loads(line) for line in out.stdout.splitlines()][:-1]


def regenerate(case, bodies, folder, exe):
    seed, width, limit, distance, repair, path = case
    root = bodies[path[0][1]]
    parent = folder / f"parent-{seed}.ir"
    parent.write_bytes(root)
    assert core.verify_ir(root.decode())["score"] == path[0][0]
    rows = invoke(
        exe,
        "chain",
        parent,
        folder,
        "--seed",
        seed,
        "--width",
        width,
        "--limit",
        limit,
        "--distance",
        distance,
        "--budget",
        19500,
        "--stride",
        4,
        "--extra",
        1,
        "--uphill-only",
        "--kind",
        "input",
        "--jitter",
        3,
        "--repair",
        repair,
    )
    for row, (score, digest) in zip(rows, path[1:], strict=True):
        assert row["score"] == score and row["sha"] == digest
        replay = (folder / f"{digest}.ir").read_bytes()
        assert replay == bodies[digest]
        assert core.verify_ir(replay.decode())["score"] == score
    print(f"Seed {seed} regenerated", [score for score, _ in path])
    if seed == 23204:
        assert rows[1]["stats"]["tested"] == 118
        assert rows[1]["stats"]["winners"] == 28
        # The region was selected after observing the repaired program.
        # It covers the two costly changes and the remote improvement.
        cfg = rows[1]["settings"]
        [direct] = invoke(
            exe,
            "sweep",
            parent,
            folder,
            "--offset",
            3560 - 512,
            "--stop",
            4270,
            "--width",
            25,
            "--seed",
            cfg["seed"],
            "--budget",
            cfg["budget"],
            "--extra",
            -1,
            "--policy",
            cfg["policy"],
        )
        stats = direct["stats"]
        assert (stats["tested"], stats["winners"], stats["truncated"]) == (710, 0, 63)
        print(
            "Directly from 61,734 the 25-operation repair had no strict hit among 710 starts. 63 reached the cap."
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=DEFAULT)
    parser.add_argument(
        "--exe",
        type=Path,
        default=Path(__file__).parent / "rust/target/release/sutro-windows",
    )
    args = parser.parse_args()
    os.environ.pop("SUTRO_WINDOW_ORIGINAL_BOUND", None)
    _, _, bodies = load(args.folder)
    search.WORK.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=search.WORK) as d:
        for case in CASES:
            regenerate(case, bodies, Path(d), args.exe)


if __name__ == "__main__":
    main()
