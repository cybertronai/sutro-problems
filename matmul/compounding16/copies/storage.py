"""Refit unseen storage layouts from the best verified archive programs."""

import argparse
import json
from hashlib import sha256
from time import perf_counter

import numpy as np

from matmul.compounding16 import archive, pricefit
from matmul.submissions.search_64431 import core

from .menus import BASE, WORK


def prices():
    files = [BASE.with_suffix(".certificate.json")]
    for area in ("certs", "schedule"):
        files.extend((WORK.parent / area).glob("*.certificate.json"))
    file = max(files, key=lambda p: p.stat().st_mtime)
    data = json.loads(file.read_text())
    return (
        data["ir_sha256"],
        core.parse_ir(archive.fetch(data["ir_sha256"]).decode()),
        data["capacity_prices"],
    )


def refit(sha, tol=0.2, seconds=10, target=None, source_data=None):
    start = perf_counter()
    if target is None:
        target = core.parse_ir(archive.fetch(sha).decode())
    source, src, cert = source_data or prices()
    score = core.assignment_score(target)
    K = max(28, max(core.cost(v) for v in target.assignment.values()) + 1)
    rent = pricefit.transfer(src, target, cert, K)
    master = pricefit.Master(target, K)
    x = master.solve(rent, tol, 0.00005, seconds, False)
    rec = {"sha": sha, "score": score, "source": source, "tol": tol}
    if x is not None:
        rec["lp"] = float(master.cost @ x)
        if rec["lp"] < score - 0.9:
            for body in master.round(x, seconds):
                result = archive.submit(
                    body,
                    sha,
                    "copies",
                    "Reassign storage only, keeping every instruction and dependency.",
                    seconds=perf_counter() - start,
                )
                if result["score"] is None:
                    raise ValueError(result)
                rec["receipt"] = result
    rec["elapsed"] = perf_counter() - start
    return rec


def run(a):
    t0 = perf_counter()
    d = WORK / "storage"
    d.mkdir(exist_ok=True, parents=True)
    tried = set()
    signatures = set()
    for path in d.glob("*.jsonl"):
        for line in path.read_text().splitlines():
            item = json.loads(line)
            tried.add(item["sha"])
            signatures.add(item["signature"])
    with (d / f"{a.tag}.jsonl").open("x") as log:
        for i in range(a.count):
            if perf_counter() - t0 >= a.budget:
                break
            source, src, cert = prices()
            with archive.connect(True) as db:
                rows = db.execute(
                    """SELECT sha,score FROM programs WHERE score <=
                    (SELECT min(score) FROM programs)+? ORDER BY score,seq DESC LIMIT 400""",
                    (a.slack,),
                ).fetchall()
            for sha, score in rows:
                if sha in tried or sha == source:
                    continue
                tried.add(sha)
                target = core.parse_ir(archive.fetch(sha).decode())
                trace = np.asarray(
                    list(core.lifetimes(target).values()), dtype=np.int32
                )
                signature = sha256(trace.tobytes()).hexdigest()
                if signature not in signatures:
                    signatures.add(signature)
                    break
            else:
                break
            rec = refit(sha, a.tol, a.seconds, target, (source, src, cert))
            rec.update(index=i, signature=signature)
            print(json.dumps(rec), file=log, flush=True)
            print(i, score, sha[:16], rec.get("lp"), rec.get("receipt"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tag")
    p.add_argument("--count", type=int, default=20)
    p.add_argument("--slack", type=int, default=0)
    p.add_argument("--tol", type=float, default=0.2)
    p.add_argument("--seconds", type=int, default=10)
    p.add_argument("--budget", type=int, default=90)
    run(p.parse_args())
