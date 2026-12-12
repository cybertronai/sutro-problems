"""One fixed neutral rewrite versus its parent under matched window search."""

import gzip
import json
import os
from argparse import ArgumentParser, Namespace
from pathlib import Path

from matmul.compounding16 import archive

from .search import WORK, run

HERE = Path(__file__).parent
PARENTS = {
    "direct": "420b22e41015eed77692c92fe38b76438147a2bab9d04032dd6e370a656e6c21",
    "neutral": "08e33c7b4e9f237add86bbec2e29c329c33996cc374b9252e87dddeb5c874283",
}
SEEDS = (731, 732, 733)
WIDTHS = (16, 19, 23, 25)


def one(arm, seed, args):
    key = PARENTS[arm]
    parent = args.output / f"{arm}.ir"
    if not parent.exists():
        refs = HERE / "control_programs.json.gz"
        if refs.exists():
            parent.write_text(json.loads(gzip.decompress(refs.read_bytes()))[key])
        else:
            parent.write_bytes(archive.fetch(key))
    rows = []
    for width in WIDTHS:
        settings = Namespace(
            parent=parent,
            output=args.output / f"{arm}-{seed}-{width}",
            width=width,
            stride=1,
            offset=0,
            count=0,
            seed=seed,
            budget=25000,
            extra=0,
            neutral=0,
            scratch=3,
            jitter=0,
            exe=args.exe,
            jobs=args.jobs,
            submit=args.submit,
            label=f"Paired control from the {arm} 61,943 program, seed {seed}",
        )
        if args.resume and settings.output.with_suffix(".json").exists():
            rec = json.loads(settings.output.with_suffix(".json").read_text())
        else:
            rec = run(settings)
        assert rec["parent"]["sha256"] == key
        if "winner" in rec:
            parent = settings.output.with_suffix(".ir")
            key = rec["winner"]["sha256"]
        score = rec.get("winner", rec["parent"])["score"]
        data = {
            k: sum(w[k] for w in rec["workers"])
            for k in ("tested", "truncated", "nodes", "expanded", "winners")
        }
        rows.append(
            dict(
                width=width,
                score=score,
                sha256=key,
                seconds=round(rec["seconds"], 3),
                **data,
            )
        )
    return dict(
        arm=arm,
        seed=seed,
        score=score,
        gain=61943 - score,
        passes=rows,
        seconds=round(sum(x["seconds"] for x in rows), 3),
        **{k: sum(x[k] for x in rows) for k in data},
    )


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path, default=WORK / "search")
    parser.add_argument("--output", type=Path, default=WORK / "paired")
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--submit", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    os.environ["SUTRO_WINDOW_ORIGINAL_BOUND"] = "1"
    results = []
    for i, seed in enumerate(args.seeds):
        for arm in ("direct", "neutral") if i % 2 == 0 else ("neutral", "direct"):
            r = one(arm, seed, args)
            results.append(r)
            print("PAIR", json.dumps(r), flush=True)
            (args.output / "results.json").write_text(
                json.dumps(results, indent=2) + "\n"
            )


if __name__ == "__main__":
    main()
