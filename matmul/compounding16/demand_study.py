"""Cross-check the archived forward and backward retiming bounds."""

from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

from . import archive, relayproof
from .paired_study import _digest

ROOT = archive.HERE / "packing/permute"


def cases():
    return sorted(
        int(p.name) for p in ROOT.iterdir() if p.is_dir() and p.name.isdigit()
    )


def files():
    return [p for r in cases() for p in sorted((ROOT / str(r)).glob("*.json"))]


def read(radius):
    return json.loads((ROOT / str(radius) / "checks.json").read_bytes())


def violations(row, radius):
    items = row["violations"]
    if (
        any(
            type(row[name]) is not int
            for name in (
                "radius",
                "roots",
                "clipped",
                "peak",
                "limit",
                "states",
                "unit",
                "negative",
                "change",
            )
        )
        or row["states"] < row["peak"]
        or row["radius"] != radius
        or row["roots"] != 512
        or row["clipped"]
        or not 1 <= row["peak"] <= row["limit"]
        or row["negative"] != len(items)
        or row["change"] != sum(v["delta"] for v in items)
        or len({v["root"] for v in items}) != len(items)
    ):
        raise ValueError("Incomplete input price check")
    for v in items:
        r = v["root"]
        edits = v["edits"]
        if (
            type(v["delta"]) is not int
            or v["delta"] >= 0
            or type(r) is not int
            or not 0 <= r < 512
            or not 1 <= len(edits) <= radius
            or any(
                type(t) is not list or len(t) != 3 or any(type(x) is not int for x in t)
                for t in edits
            )
            or len({t[0] for t in edits}) != len(edits)
        ):
            raise ValueError("Invalid input price residual")
        for c, k, d in edits:
            if (
                not 0 <= c < 256
                or not 0 <= k < 16
                or not 0 <= d < 16
                or k == d
                or (16 * (c // 16) + k if r < 256 else 256 + 16 * k + c % 16) != r
            ):
                raise ValueError("Wrong input for read move")
    return {v["root"]: v["delta"] for v in items}


def validate(obj, radius, key, score):
    if not 3 <= radius <= 16:
        raise ValueError("Invalid read limit")
    folder = ROOT / str(radius)
    prices = (folder / (key[:16] + ".relay.json")).read_bytes()
    charge = (folder / "charge.json").read_bytes()
    tariff = json.loads(prices)
    fees = json.loads(charge)
    base = obj["base"]
    single = obj["singles"]
    forward = obj["forward"]
    reverse = obj["reverse"]
    digest = _digest(tariff)
    assignment = _digest(fees)
    unit = base["unit"]
    scale = fees["scale"]
    spec = tariff["relay_paths"]
    if (
        type(unit) is not int
        or not 0 < unit <= 1_000_000
        or type(scale) is not int
        or not 0 < scale <= 10_000_000
        or any(x["sha"] != key for x in (base, single, fees, forward, reverse))
        or any(x["prices"] != digest for x in (fees, forward, reverse))
        or any(
            x["charge"] != assignment or x["unit"] != unit * scale
            for x in (forward, reverse)
        )
        or any(x["unit"] != unit for x in (fees, single))
        or fees["axis"] != 3
        or fees["trees"] != 512
        or len(fees["alpha"]) != 65536
        or len(fees["potential"]) != 4096
        or any(
            type(x) is not int for name in ("alpha", "potential") for x in fees[name]
        )
        or tariff["ir_sha256"] != key
        or tariff["input_trees"] != {"first": 0, "count": 512}
        or set(spec) != {"owners", "scope", "stripped_ops", "expanded_prices"}
        or spec["scope"] != "sums"
        or spec["owners"]
        or base["scope"] != "sums"
        or base["charge"]
        or base["branch"]
        or any(base[x] for x in ("forks", "motion_slots", "owners", "sites"))
        or base["tight"] is not True
        or base["conditional"]
        or base["bound"] != unit * score
        or base["adjusted_deltas"] != [0, 0, 0]
        or base["score"] != score
        or single["score"] != score
        or forward["direction"] != "full-dates"
        or reverse["direction"] != "demand"
        or violations(forward, radius) != violations(reverse, radius)
    ):
        raise ValueError("Input timing certificates disagree")
    slack = -reverse["change"]
    if not 0 <= slack < unit * scale:
        raise ValueError("Residual exceeds the integer gap")
    return dict(
        radius=radius,
        base=score,
        slack=slack,
        unit=unit * scale,
        inputs=reverse["negative"],
        prices=sha256(prices).hexdigest(),
        charge=sha256(charge).hexdigest(),
        checks=sha256((folder / "checks.json").read_bytes()).hexdigest(),
    )


def replay(binaries, jobs, both=False):
    for radius in cases():
        folder = ROOT / str(radius)
        obj = read(radius)
        key, score = obj["base"]["sha"], obj["base"]["score"]
        data = validate(obj, radius, key, score)
        price = folder / (key[:16] + ".relay.json")
        if (
            relayproof.check(archive.fetch(key), json.loads(price.read_bytes()))
            != score
        ):
            raise ValueError("Base program has a different transfer bound")
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            shutil.copyfile(folder / "charge.json", directory / "charge.json")
            singles = json.loads(
                subprocess.check_output(
                    [
                        binaries / "backcheck",
                        str(jobs),
                        "--singles",
                        directory / "singles.json",
                        price,
                    ]
                )
            )
            if any(
                singles[k] != v
                for k, v in obj["singles"].items()
                if k not in ("states", "seconds")
            ):
                raise ValueError("Unexpected single change prices")
            for name in ("reverse", "forward") if both else ("reverse",):
                old = obj[name]
                row = json.loads(
                    subprocess.check_output(
                        [
                            binaries / "leases",
                            price,
                            directory,
                            old["direction"],
                            "all",
                            str(radius),
                            str(old["limit"]),
                        ]
                    )
                )
                roots = row.pop("rows")
                if any(
                    i != r["root"] or r["clipped"] or r["delta"] > 0
                    for i, r in enumerate(roots)
                ):
                    raise ValueError("Incomplete read verification")
                row["roots"] = len(roots)
                row["violations"] = [r for r in roots if r["delta"] < 0]
                obj[name] = row
                validate(obj, radius, key, score)
                print(
                    key[:16],
                    score,
                    name,
                    radius,
                    "changed reads per input",
                    data["slack"],
                    "/",
                    data["unit"],
                    "residual",
                    flush=True,
                )
