"""Read the inspection tables built by the Rust calendar audits."""
from functools import lru_cache
from hashlib import sha256
from itertools import permutations
import json
import re
import time

from . import archive as A

ROOT = A.HERE / "packing"
PAIRS = ("cross", "within", "cross4", "within4")


def _sources(n):
    if n not in (3, 4, 5):
        raise ValueError("Unsupported window width")
    return [f"adjacent/{p}" for p in PAIRS] + [
        f"rotations/local{w}" for w in range(3, n+1)
    ]


def _stamp(path):
    stat = path.stat()
    return stat.st_mtime_ns, stat.st_size


def validate_report(n, row, doc):
    if any(row[k] != doc[k] for k in ("sha", "score", "unit", "prices", "open")):
        raise ValueError("Different parents or prices")
    unit, score = row["unit"], row["score"]
    target = (score-1)*unit
    if (doc["width"] != (2 if n == 3 else n) or row["open"]
            or row["legal"] != row["closed"] or unit <= 0 or score <= 0
            or not target < row["base"] <= score*unit
            or not re.fullmatch("[a-f0-9]{64}", row["prices"])):
        raise ValueError("Incomplete window report")
    if n == 3:
        if row["neighbors"] != 2*(7936-2) or row["legal"]+row["repeated"]+row["illegal"] != row["neighbors"]:
            raise ValueError("Rotation coverage")
    elif n in (4, 5):
        if (row["total"] != (24 if n==4 else 120)*(7937-n) or
                sum(row[k] for k in ("duplicate", "shorter", "swaps", "illegal", "legal")) != row["total"]):
            raise ValueError("Permutation coverage")
    else:
        raise ValueError("Unsupported window width")
    needed, seen = {}, set()
    floor = row["base"]
    for seq, (lo, hi) in row["bounds"]:
        key = tuple(seq)
        if (len(seq) != n or len(set(seq)) != n or key in seen
                or min(seq) < 1 or max(seq) > 7936 or max(seq)-min(seq) != n-1
                or n == 3 and seq[0] != min(seq)
                or not lo < row["base"] or not lo <= hi or not hi > target
                or lo > target and lo != hi):
            raise ValueError("Invalid change or bound")
        if lo <= target:
            needed[key] = hi
        floor = min(floor, hi)
        seen.add(key)
    if (row["cheaper"] != len(seen) or row["eligible"] != len(needed)
            or row["revised"] != len(needed) or row["floor"] != floor):
        raise ValueError("Inconsistent check totals")
    for item in doc["witnesses"]:
        ranks = item["case"]["ranks" if n == 3 else "sources"]
        if needed.pop(tuple(ranks), None) != item["best"]:
            raise ValueError("Invalid price reference")
    if needed:
        raise ValueError("Missing new prices")


@lru_cache(maxsize=3)
def _load(n, revision):
    path = ROOT / "rotations"
    table = (path / f"orders{n}.json").read_bytes()
    view = json.loads(table)
    detail = (path / f"local{n}.report.json").read_bytes()
    prices = (path / f"local{n}.json").read_bytes()
    row = json.loads(detail)
    validate_report(n, row, json.loads(prices))
    for k in ("sha", "score", "prices", "base", "unit"):
        if view[k] != row[k]:
            raise ValueError("Inspection table is stale")
    sources = _sources(n)
    if set(view["studies"]) != set(sources):
        raise ValueError("Missing study")
    for source in sources:
        data = (ROOT / (source + ".report.json")).read_bytes()
        if sha256(data).hexdigest() != view["studies"][source]:
            raise ValueError("Inspection table no longer matches an audit")
        if json.loads(data)["open"]:
            raise ValueError("An included study is still open")
    choices = list(permutations(range(n)))
    matrix, costs = view["matrix"], view["prices_by_move"]
    if (view["width"] != n or len(view["order"]) != 7936
            or [tuple(p) for p in view["perms"]] != choices
            or len(matrix) != 7937-n or any(len(m) != len(choices) for m in matrix)):
        raise ValueError("Incomplete set of orders")
    codes = [k for line in matrix for k in line]
    if (set(codes) != set(range(-1, 2+len(costs)))
            or view["unchanged"] != codes.count(0) or view["impossible"] != codes.count(-1)
            or view["valid"] + view["impossible"] + view["unchanged"] != len(codes)
            or any(hi <= (row["score"]-1)*row["unit"] or hi < lo for lo,hi in costs)):
        raise ValueError("Incorrect bounds table")
    compact = {k:v for k,v in row.items() if k != "bounds"}
    compact.update(width=n, windows=len(matrix), unique=view["unique"],
                   digest=sha256(table).hexdigest())
    return compact, table, detail, prices


def load(n):
    files = [ROOT / f"{s}.report.json" for s in _sources(n)]
    files += [ROOT / f"rotations/{name}{n}.json" for name in ("local", "orders")]
    return _load(n, tuple(_stamp(p) for p in files))


def overview(parent):
    rows = []
    for n in (3, 4, 5):
        try:
            row = load(n)[0]
            if row["sha"] != parent["sha"] or row["score"] != parent["score"]:
                break
            rows.append(row)
        except (OSError, KeyError, ValueError, TypeError, IndexError):
            break
    return rows


@lru_cache(maxsize=2)
def _queue(n,revision):
    src = A.WORK / "calendar"
    plan = json.loads((src / f"perm{n}.json").read_bytes())
    spec = json.loads((src / f"p{n}-main.input.json").read_bytes())
    needs = [r for r,lb in plan["negative"] if lb <= (plan["score"]-1)*plan["unit"]]
    if n==5:
        needs.sort(key=min)
    if spec["permutations"] != needs or len(needs) != plan["eligible"]:
        raise ValueError("Stale search inputs")
    return {k:plan[k] for k in ("sha", "score", "width", "legal", "eligible")}


def progress(parent,n=4):
    """Count searches only. A replayed report separately establishes the bounds."""
    try:
        log = A.WORK / f"prices-p{n}-main.stderr"
        src = A.WORK / "calendar"
        plan = _queue(n,tuple(_stamp(src / f) for f in (f"perm{n}.json", f"p{n}-main.input.json")))
        if plan["sha"] != parent["sha"] or plan["score"] != parent["score"]:
            return None
        stat = log.stat()
        with log.open("rb") as f:
            f.seek(max(0, stat.st_size-65536))
            runs = re.findall(rb"([0-9.]+)s (\d+)/(\d+) attempted, (\d+) closed\n", f.read())
        if not runs:
            return None
        elapsed,done,total,priced = runs[-1]
        if not 0 <= int(priced) <= int(done) <= int(total) == plan["eligible"]:
            return None
        return dict(**plan, done=int(done), priced=int(priced), total=int(total),
                    active=time.time()-stat.st_mtime < 180 and int(done)<int(total),
                    started=stat.st_mtime-float(elapsed))
    except (OSError, ValueError, TypeError, KeyError, IndexError):
        return None
