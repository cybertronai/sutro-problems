"""Cross-check receipts for a joint bound on retiming two reads per input."""

import json
import shutil
import subprocess
import tempfile
from hashlib import sha256
from pathlib import Path

from . import archive, relayproof

ROOT = archive.HERE / "packing/paired"
TOTAL = 512 * 120 * 15 * 15
SINGLES = 512 * 16 * 15


def _digest(obj):
    return sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _validate_demand(data, key, prices, charge, unit):
    if (
        data["sha"] != key
        or data["charge"] != charge
        or data["prices"] != prices
        or data["radius"] != 2
        or data["unit"] != unit
        or data["change"] != 0
        or data["negative"] != 0
        or data["clipped"] != 0
        or data["roots"] != 512
        or not 1 <= data["peak"] <= data["limit"]
    ):
        raise ValueError("Incomplete demand check")


def validate(result, key, score):
    f = result["forward"]
    p = f["paired"]
    rev = result["reverse"]
    table = result["checked"]
    demand = result["demand"]
    proof = (ROOT / (key[:16] + ".relay.json")).read_bytes()
    prices = json.loads(proof)
    digest = _digest(prices)
    charge = (ROOT / "charge.json").read_bytes()
    fees = json.loads(charge)
    charge_hash = sha256(charge).hexdigest()
    scale = fees["scale"]
    unit = fees["unit"]
    if (
        not 0 < scale <= 10_000_000
        or not 0 < unit <= 1_000_000
        or fees["axis"] != 3
        or fees["trees"] != 512
        or len(fees["alpha"]) != 65536
        or len(fees["potential"]) != 4096
        or any(
            type(x) is not int for array in ("alpha", "potential") for x in fees[array]
        )
        or prices["ir_sha256"] != key
        or prices["input_trees"] != {"first": 0, "count": 512}
        or prices["relay_paths"]["scope"] != "sums"
        or prices["relay_paths"]["owners"]
        or set(prices["relay_paths"])
        != {"scope", "owners", "stripped_ops", "expanded_prices"}
        or any(d["sha"] != key or d["unit"] != unit for d in (fees, f, rev, table))
        or any(d["prices"] != digest or d["scale"] != scale for d in (fees, p, table))
        or any(
            f[k] != rev[k]
            for k in ("score", "inputs", "capacity", "arc_sha256", "tied_pairs")
        )
        or f["score"] != score
        or f["base"] != f["inputs"] + f["outputs"] - f["capacity"]
        or f["lower"] != f["base"]
        or f["base"] != score * unit
        or f["ceiling"] != score
        or f["negative_cells"]
        or f["negative_pairs"]
        or f["pairs"]
        or f["permutations"]
        or f["raw_changes"] != SINGLES
        or p["checked"] != TOTAL
        or table["pairs"] != [TOTAL // 2] * 2
        or table["singles"] != [SINGLES // 2] * 2
        or p["single_equal"] != table["single_equal"]
        or any(
            len(table[tight]) != 2
            or any(x < 0 or x > limit for x, limit in zip(table[tight], table[tests]))
            for tight, tests in (("single_equal", "singles"), ("pair_equal", "pairs"))
        )
    ):
        raise ValueError("Inconsistent two-read certificates")
    _validate_demand(demand, key, digest, charge_hash, unit * scale)
    old = json.loads((ROOT.parent / "twists" / (key[:16] + ".relay.json")).read_bytes())
    for name, parent in (("initial", _digest(old)), ("final", digest)):
        run = result[name]
        totals = [460800, 12902400, 1728000]
        if (
            run["sha"] != key
            or run["unit"] != unit
            or run["prices"] != parent
            or run["exact"] is not True
            or run["trees"] != 512
            or [t[0] for t in run["tested"]] != totals
            or any(min(b, c) < 0 or b + c > a for a, b, c in run["tested"])
            or any(v >= 0 or idx not in range(3) for v, idx, _ in run["proposals"])
            or any(
                sum(idx == group for _, idx, _ in run["proposals"]) != b
                for group, (_, b, _) in enumerate(run["tested"])
            )
        ):
            raise ValueError("Invalid linked swap counts")
    if result["final"]["proposals"]:
        raise ValueError("Unresolved paired proposal")
    return {
        "checked": TOTAL,
        "singles": SINGLES,
        "tied": table["pair_equal"],
        "proposed": len(result["initial"]["proposals"]),
        "tested": sum(t[0] for t in result["initial"]["tested"]),
        "base": f["base"],
        "unit": unit,
        "prices": sha256(proof).hexdigest(),
        "charge": charge_hash,
        "checks": sha256((ROOT / "checks.json").read_bytes()).hexdigest(),
    }


def read():
    return json.loads((ROOT / "checks.json").read_bytes())


def replay(binaries, jobs, exhaustive=False):
    """Derive every single fee afresh, then search for a double violation."""
    result = read()
    key = result["forward"]["sha"]
    score = result["forward"]["score"]
    validate(result, key, score)
    prices = ROOT / (key[:16] + ".relay.json")
    charge = ROOT / "charge.json"
    if relayproof.check(archive.fetch(key), json.loads(prices.read_bytes())) != score:
        raise ValueError("Wrong base bound for two-read certificate")
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        shutil.copyfile(charge, folder / charge.name)
        recalc = json.loads(
            subprocess.check_output(
                [
                    binaries / "backcheck",
                    str(jobs),
                    "--singles",
                    folder / "singles.json",
                    prices,
                ]
            )
        )
        if any(
            recalc[k] != v
            for k, v in result["reverse"].items()
            if k not in ("states", "seconds")
        ):
            raise ValueError("Two-read single price digest changed")
        record = result["demand"]
        check = json.loads(
            subprocess.check_output(
                [
                    binaries / "leases",
                    prices,
                    folder,
                    "demand",
                    "all",
                    "2",
                    str(record["limit"]),
                ]
            )
        )
        rows = check.pop("rows")
        check["roots"] = len(rows)
        _validate_demand(check, key, record["prices"], record["charge"], record["unit"])
        if any(
            n != row["root"] or row["clipped"] or row["delta"] or row["edits"]
            for n, row in enumerate(rows)
        ):
            raise ValueError("A two-read input has not been verified")
    if exhaustive:
        forward = json.loads(
            subprocess.check_output(
                [binaries / "twist", key, prices, str(jobs), "--pairs", charge]
            )
        )
        for name in ("seconds", "states"):
            forward["paired"].pop(name, None)
            result["forward"]["paired"].pop(name, None)
            forward.pop(name, None)
            result["forward"].pop(name, None)
        if forward != result["forward"]:
            raise ValueError("Forward exhaustive two-read replay changed")
    print(
        key[:16], score, TOTAL, "two-read configurations", record["charge"], flush=True
    )
