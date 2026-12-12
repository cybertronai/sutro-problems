"""Validate and present parent selection measurements made in Rust."""

import json
import random
import re
from collections import defaultdict
from functools import lru_cache
from hashlib import sha256

from . import archive as A
from . import twist_study

ROOT = A.HERE / "lab/panels"
SCORES = (61572, 61573, 61574, 61576, 61584, 61586)
POLICIES = ("recent", "random", "short", "coverage")
SEEDS = (717217147, 502216549, 810347093, 121090439)
THROUGH = 180886
SAMPLE_SEED = 273191204


def pool_files():
    return sorted(
        (A.HERE / "rust").glob("pool[0-9]*.json"),
        key=lambda p: int(p.stem[4:]),
    )


def pooled(study, tier, original):
    """Check completed negative experiments against the exact donor scans."""
    path = study["chain"]
    decreases = path["decreases"]
    if (
        tier != study["tier"]
        or not 2 <= tier <= 31
        or any(
            study[key] != original[key]
            for key in ("band", "score", "through", "programs", "digest", "boundaries")
        )
        or not 0 < study["programs"] < study["limit"]
        or not original["shared_hits"] <= study["shared_hits"] <= study["boundaries"]
        or study["shared_hits"] < 2 * study["repeated"]
        or not 0 <= study["different_prefix"] <= study["common"] <= study["allocations"]
        or not study["shared_hits"]
        <= study["choices"]
        <= 2 * tier * study["shared_hits"]
        or not study["common"] + study["allocations"] <= study["choices"]
        or path["vertices"] != study["common"]
        or len(decreases) != path["passes"]
        or not decreases
        or decreases[-1] != 0
        or any(x <= 0 for x in decreases[:-1])
        or path["updates"] != sum(decreases)
        or path["best"] != study["score"]
        or study["single_best"] != study["score"]
        or study["combined"] != study["score"]
        or study["cheaper"]
        or study["singles"]
        or study["winner"] is not None
    ):
        raise ValueError("Invalid pooled boundary counts")


def version():
    return tuple(
        (name, (ROOT / name).stat().st_mtime_ns)
        for score in SCORES
        for name in (f"{score}.json", f"{score}.jsonl")
        if (ROOT / name).is_file()
    ) + tuple(
        (p.name, p.stat().st_mtime_ns)
        for p in compact_files()
        + pool_files()
        + [A.HERE / "rust/positive.json", A.HERE / "rust/symmetry.json"]
        + twist_study.files()
    )


def equivalent(rows, originals):
    """Check all four label choices on three cohorts and a positive control."""
    axes = ("none", "k", "j", "i")
    groups = defaultdict(dict)
    for r in rows:
        key = (r["through"], r["band"])
        axis = r["symmetry"]
        if axis not in axes or axis in groups[key]:
            raise ValueError("Missing or repeated matrix index")
        groups[key][axis] = r
    full = (215279, 4)
    if set(groups) != {(885, 3), (THROUGH, 0), (THROUGH, 4), full}:
        raise ValueError("Wrong set of symmetry experiments")
    for (through, band), studies in groups.items():
        if set(studies) != set(axes):
            raise ValueError("Incomplete matrix index experiment")
        ref = originals[band] if through == THROUGH else studies["none"]
        for r in studies.values():
            path = r["chain"]
            if (
                any(
                    r[k] != ref[k]
                    for k in ("score", "programs", "digest", "boundaries", "limit")
                )
                or not 0 < r["programs"] < r["limit"]
                or r["boundaries"] - r["shared_hits"] != r["signatures"] - r["shared"]
                or not 0 <= r["different_prefix"] <= r["shared"] <= r["signatures"]
                or r["shared"] != r["repeated"]
                or not 2*r["shared"] <= r["shared_hits"] <= r["boundaries"]
                or r["shared_hits"] < ref["shared_hits"]
                or r["shared_hits"] < studies["none"]["shared_hits"]
                or r["cheaper"]
                or not 0 <= path["changed"] <= path["updates"]
                or path["changed"] > r["shared"]
                or path["passes"] < (2 if path["updates"] else 1)
            ):
                raise ValueError("Inconsistent equivalent boundary counts")
            if through == 885:
                winner = r["winner"]
                if (
                    r["programs"] != 8
                    or r["score"] != 61833
                    or path["gain"] != 2
                    or not winner
                    or winner["score"] != 61831
                    or len(winner["sections"]) < 2
                    or not re.fullmatch(r"[a-f0-9]{64}", winner["sha"])
                ):
                    raise ValueError("Symmetry positive control did not improve")
            elif r["score"] != 61572 or r["winner"] is not None or path["gain"]:
                raise ValueError("Unexpected symmetry path")
    return [groups[full][axis] for axis in axes]


def scans(group):
    reports = []
    for band, file in [(0, "census.json"), (4, "chains.json")]:
        study = json.loads((A.HERE / "rust" / file).read_bytes())
        if (
            study["band"] != band
            or study["score"] != group["score"]
            or study["through"] != group["through"]
            or not group["programs"] <= study["programs"] < study["limit"]
            or study["boundaries"] - study["shared_hits"]
            != study["signatures"] - study["shared"]
            or not 0
            <= study["different_prefix"]
            <= study["repeated"]
            <= study["signatures"]
            or study["shared"] != study["repeated"]
            or study["shared_hits"] < 2 * study["shared"]
            or study["cheaper"]
            or study["winner"] is not None
        ):
            raise ValueError("Invalid shared boundary counts")
        if band:
            if study["chain"] != {"gain": 0, "updates": 0, "passes": 1, "changed": 0}:
                raise ValueError("Unexpected multi-donor path")
        elif (
            study["different_prefix"]
            or study["programs"] != group["programs"]
            or study["digest"] != group["digest"]
        ):
            raise ValueError("Equal-cost donors differ from the parent sample")
        reports.append(study)
    originals = {r["band"]: r for r in reports}
    for path in pool_files():
        study = json.loads(path.read_bytes())
        pooled(study, int(path.stem[4:]), originals[study["band"]])
        reports.append(study)
    reports.extend(equivalent(json.loads((A.HERE / "rust/symmetry.json").read_bytes()), originals))
    return reports


def example():
    row = json.loads((A.HERE / "rust/positive.json").read_bytes())
    change = row["winner"]
    path = row["chain"]
    if (
        row["programs"] != 8
        or row["tier"] != 2
        or row["score"] != 61833
        or row["combined"] != row["score"]
        or row["single_best"] != row["score"]
        or path["best"] != 61831
        or path["best"] != change["score"]
        or path["decreases"][-1]
        or sum(path["decreases"]) != path["updates"]
        or len(change["sections"]) != 7
        or len({key for key, _, _ in change["sections"]}) != 6
        or not re.fullmatch(r"[a-f0-9]{64}", change["sha"])
    ):
        raise ValueError("Invalid historical switching experiment")
    return row


def compact_files():
    return sorted((A.HERE / "packing/compact").glob("*.compact.json"))


def compact_report(path):
    body = path.read_bytes()
    cert = json.loads(body)
    key, r = cert["ir_sha256"], cert["result"]
    weight, ticks = cert["energy_weight"], cert["ticks_per_copy"]
    if (
        not re.fullmatch(r"[a-f0-9]{64}", key)
        or path.name != key[:16] + ".compact.json"
        or weight != 8000
        or ticks != 1_000_000
        or r["copies"] >= weight
        or r["lower_ticks"] != r["fixed_ticks"] + r["input_ticks"] - r["capacity_ticks"]
        or r["ceiling"] != -(-r["lower_ticks"] // ticks)
        or r["minimum_copies_at_score"] != max(0, r["ceiling"] - weight * r["score"])
        or not 0 <= r["minimum_copies_at_score"] <= r["copies"]
        or r["energy_bound"] != max(0, -((r["copies"] - r["ceiling"]) // weight))
    ):
        raise ValueError("Invalid compact result")
    return {
        **r,
        "sha": key,
        "proof": sha256(body).hexdigest(),
        "prices": len(cert["ticks"]),
    }


def download(digest):
    for path in compact_files():
        data = path.read_bytes()
        if sha256(data).hexdigest() == digest:
            return data
    return None


def validate(group):
    score = group["score"]
    if (
        score not in SCORES
        or group["seed"] != SAMPLE_SEED
        or group["through"] != THROUGH
        or group["size"] != 32
        or group["width"] != 4
        or not 1 <= group["orders"] <= group["programs"]
        or not 4093 <= group["distinct_windows"] <= 4093 * group["orders"]
        or not re.fullmatch(r"[a-f0-9]{64}", group["digest"])
        or [r["method"] for r in group["panels"]] != list(POLICIES)
    ):
        raise ValueError("Invalid archive population")
    members = defaultdict(list)
    for i, panel in enumerate(group["panels"]):
        rows = panel["parents"]
        if (
            len(rows) != 32
            or len({p["sha"] for p in rows}) != 32
            or not 1 <= panel["orders"] <= 32
            or rows[0] != group["panels"][0]["parents"][0]
            or rows[0]["new_windows"] != 4093
            or rows[0]["new_tiers"] != 4096
            or sum(r["new_windows"] for r in rows) != panel["windows"]
            or sum(r["new_tiers"] for r in rows) != panel["tiers"]
            or panel["windows"] > min(group["distinct_windows"], panel["orders"] * 4093)
        ):
            raise ValueError("Invalid panel totals")
        for j, r in enumerate(rows):
            members[r["sha"]].append(i)
            if (
                not re.fullmatch(r"[a-f0-9]{64}", r["sha"])
                or not 0 <= r["new_windows"] <= 4093
                or not 0 <= r["new_tiers"] <= 4096
                or (i == 3 and j and r["new_windows"] > rows[j - 1]["new_windows"])
            ):
                raise ValueError("Invalid marginal coverage")
    return members


def outcomes(group, rows):
    members = validate(group)
    if len(rows) != len(members) * len(SEEDS) or len({r["seq"] for r in rows}) != len(
        rows
    ):
        raise ValueError("Missing or repeated expansion")
    wins = [[0] * len(SEEDS) for _ in POLICIES]
    saved = [0] * len(POLICIES)
    for r, (seed, k) in zip(
        rows, ((s, k) for s in SEEDS for k in sorted(members)), strict=True
    ):
        if (
            r["seed"] != seed
            or r["parent"] != k
            or members[k] != r["panels"]
            or r["score"] != group["score"]
            or r["end"] > r["score"]
            or r["seq"] <= 0
            or r["arm"] != "turns_plain"
            or r["moves"] != 320
            or not 1 <= r["steps"] <= 16
            or not re.fullmatch(r"[a-f0-9]{64}", r["sha"])
        ):
            raise ValueError("Invalid parent expansion")
        for index in members[k]:
            if r["end"] < r["score"]:
                wins[index][SEEDS.index(seed)] += 1
                saved[index] += r["score"] - r["end"]
    return {
        "count": len(rows),
        "wins": wins,
        "saved": saved,
        "per_policy": len(SEEDS) * group["size"],
    }


@lru_cache(maxsize=3)
def read(revision):
    names = {f for f, _ in revision}
    result = []
    for score in SCORES:
        if f"{score}.json" not in names:
            continue
        data = json.loads((ROOT / f"{score}.json").read_bytes())
        if score != data["score"]:
            raise ValueError("Unexpected cost group")
        data["evaluations"] = len(validate(data)) * len(SEEDS)
        trials = []
        if f"{score}.jsonl" in names:
            trials = [
                json.loads(line)
                for line in (ROOT / f"{score}.jsonl").read_bytes().splitlines()
            ]
            data["results"] = outcomes(data, trials)
        if score == 61572:
            data["scans"] = scans(data)
            data["example"] = example()
            data["twists"] = twist_study.read(revision)
        data["compact"] = [
            c
            for path in compact_files()
            if (c := compact_report(path))["score"] == score
        ]
        result.append((data, trials))
    return result


def keys():
    return {
        key
        for group, trials in read(version())
        for key in [
            *validate(group),
            *(r["sha"] for r in trials),
            *(r["sha"] for r in group["compact"]),
            *(r["sha"] for r in group.get("twists", [])),
        ]
    }


def check(programs, attempts):
    if not programs or max(r["seq"] for r in programs.values()) < THROUGH:
        return
    by_score = defaultdict(list)
    for p in programs.values():
        if p["score"] in SCORES and p["seq"] <= THROUGH:
            by_score[p["score"]].append(p)
    receipts = {a["seq"]: a for a in attempts if a["lane"].startswith("rust_parents_")}
    last = max((a["seq"] for a in attempts), default=0)
    for group, trials in read(version()):
        score = group["score"]
        pool = sorted(by_score[score], key=lambda p: p["seq"])
        if (
            len(pool) != group["programs"]
            or sha256("\n".join(p["sha"] for p in pool).encode()).hexdigest()
            != group["digest"]
        ):
            raise ValueError("Population differs from the ledger")
        for study in group.get("scans", []):
            donors = sorted(
                (
                    p
                    for p in programs.values()
                    if score <= p["score"] <= score + study["band"]
                    and p["seq"] <= study["through"]
                ),
                key=lambda p: (p["score"], p["seq"]),
            )
            if (
                len(donors) != study["programs"]
                or sha256("\n".join(p["sha"] for p in donors).encode()).hexdigest()
                != study["digest"]
                or sum(1 + sum(p["operations"].values()) for p in donors)
                != study["boundaries"]
            ):
                raise ValueError("Wrong boundary scan population")
        for r in group["compact"]:
            p = programs.get(r["sha"])
            if p is not None and (
                p["score"] != score or p["operations"]["copy"] != r["copies"]
            ):
                raise ValueError("Wrong compact witness")
        latest = [pool[0], *reversed(pool[-31:])]
        short = [
            pool[0],
            *sorted(pool[1:], key=lambda p: (p["operations"]["copy"], p["seq"]))[:31],
        ]
        draw = random.Random(SAMPLE_SEED)
        uniform = pool.copy()
        for i in range(1, 32):
            j = draw.randrange(i, len(pool))
            uniform[i], uniform[j] = uniform[j], uniform[i]
        for i, panel in enumerate(group["panels"]):
            rows = panel["parents"]
            if i < 3 and [r["sha"] for r in rows] != [
                r["sha"] for r in (latest, uniform[:32], short)[i]
            ]:
                raise ValueError("Wrong baseline sample")
            for r in rows:
                p = programs[r["sha"]]
                if (
                    p["score"] != score
                    or p["seq"] > THROUGH
                    or p["operations"]["copy"] != r["copies"]
                ):
                    raise ValueError("Parent does not match the archive")
        for r in trials:
            if r["seq"] > last:
                continue
            receipt = receipts.get(r["seq"])
            if (
                not receipt
                or receipt["lane"] != f"rust_parents_{score}"
                or receipt["child"] != r["sha"]
                or receipt["parent"] != r["parent"]
                or programs[r["sha"]]["score"] != r["end"]
            ):
                raise ValueError("Inconsistent panel receipt")
