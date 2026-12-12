"""Append-only, externally verified program archive. The dashboard reads snapshots."""

from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import re
import sqlite3
import time
from hashlib import sha256
from pathlib import Path

from matmul.submissions.search_64431 import core

HERE = Path(__file__).resolve().parent
WORK = Path(os.environ.get("SUTRO16_WORK", HERE / "work"))
SEED = HERE / "seeds/best_62036.ir"
SEED_ID = "f975e0d3ef376c5aa64fc362032da0a1f88f22a055e0c58c5fa1e4fe99f3aa26"
SCORER_ID = "cb701af7e34aa330492a76e43483c7953bb55a883c95398524bcc551a15fd4d9"
SCHEMA = (HERE / "schema.sql").read_text()

def connect(readonly=False):
    db = (WORK / "archive.sqlite3").resolve()
    if readonly:
        con = sqlite3.connect(db.as_uri() + "?mode=ro", uri=True, timeout=30)
        con.execute("PRAGMA query_only=ON")
    else:
        db.parent.mkdir(exist_ok=True, parents=True)
        con = sqlite3.connect(db, timeout=30)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys=ON")
    return con


def check_scorer():
    if not __debug__:
        raise RuntimeError("Run the checker with assertions enabled")
    if sha256((HERE.parent / "matmul.py").read_bytes()).hexdigest() != SCORER_ID:
        raise RuntimeError("Scorer differs from the pinned Sutro version")


def initialize():
    check_scorer()
    with connect() as db:
        db.execute("PRAGMA journal_mode=WAL")
        db.executescript(SCHEMA)
        if db.execute("SELECT 1 FROM programs WHERE sha=?", (SEED_ID,)).fetchone():
            return
    body = SEED.read_bytes()
    if sha256(body).hexdigest() != SEED_ID:
        raise ValueError("Unexpected seed digest")
    submit(body, None, "import", "8+8 panels from server-sm120, December 4", kind="seed")


def identify(db, parent):
    if parent is None:
        return None
    if isinstance(parent, Path) or not re.fullmatch(r"[a-f0-9]{8,64}", str(parent)):
        parent = sha256(Path(parent).read_bytes()).hexdigest()
    rows = db.execute("SELECT sha FROM programs WHERE sha GLOB ? LIMIT 2", (str(parent)+"*",)).fetchall()
    if len(rows) != 1:
        raise ValueError(f"Unknown or ambiguous parent {parent}. Submit it first.")
    return rows[0][0]


def fetch(sha):
    with connect(True) as db:
        digest = identify(db, sha)
        data = db.execute("SELECT ir FROM programs WHERE sha=?", (digest,)).fetchone()[0]
    body = gzip.decompress(data)
    if sha256(body).hexdigest() != digest:
        raise ValueError("Archive digest mismatch")
    return body


def check_text(lane, note):
    if not re.fullmatch("[a-z][a-z0-9_-]{0,39}", lane):
        raise ValueError("Expected a short lane name")
    if not note.strip() or len(note) > 1024:
        raise ValueError("A direction of 1–1,024 characters is required")


def submit(body, parent, lane, note, seconds=None, kind="trial"):
    """Verify exact outputs before opening the short, serial write transaction."""
    check_scorer()
    check_text(lane,note)
    if kind not in {"trial","seed","design","reference"} or (kind=="trial") != (parent is not None):
        raise ValueError("Only a trial has a parent")
    if seconds is not None and (not math.isfinite(seconds) or seconds < 0):
        raise ValueError("Invalid elapsed time")
    if isinstance(body, str):
        body = body.encode()
    with connect(True) as db:
        parent = identify(db, parent)
    start = time.perf_counter()
    error = None
    try:
        ir = body.decode("utf8")
        v = core.verify_ir(ir)
        key = sha256(body).hexdigest()
        if v["sha256"] != key or v["score"] != sum(v["read_costs"].values()):
            raise ValueError("Checker mismatch")
        peak = max(core.parse_ir(ir).assignment.values())
        packed = gzip.compress(body, compresslevel=3, mtime=0)
    except (ValueError, KeyError, IndexError, AssertionError, RuntimeError, TypeError, OverflowError) as exc:
        error = (type(exc).__name__ + " " + str(exc))[:280]
        v = key = None
    elapsed = time.perf_counter() - start
    with connect() as db:
        db.execute("BEGIN IMMEDIATE")
        now = time.time()
        previous = db.execute("SELECT min(score) FROM programs").fetchone()[0]
        if error is not None:
            status = "rejected"
        else:
            depth = 1 + db.execute("SELECT depth FROM programs WHERE sha=?", (parent,)).fetchone()[0] if parent else 0
            inserted = db.execute("""INSERT INTO programs
                 (sha,ts,kind,parent,lane,note,score,operations,costs,peak,depth,ir)
                 VALUES (?,?,?,?,?,?,?,?,?,?,?,?) ON CONFLICT(sha) DO NOTHING""",
                 (key,now,kind,parent,lane,note,v["score"],json.dumps(v["operations"]),
                  json.dumps(v["read_costs"]),peak,depth,packed)).rowcount
            status = "duplicate" if not inserted else (
                "record" if previous is not None and v["score"] < previous else "accepted")
        seq = db.execute("""INSERT INTO attempts(ts,kind,parent,lane,note,status,child,seconds,verify_s,error)
                        VALUES (?,?,?,?,?,?,?,?,?,?)""",
                        (now,kind,parent,lane,note,status,key,seconds,elapsed,error)).lastrowid
    return dict(seq=seq,status=status,sha=key,score=v["score"] if v else None,
                previous=previous,parent=parent,error=error)


def brief(lane, status, note, parent=None):
    check_text(lane,note)
    if status not in {"active","paused","complete","queued"}:
        raise ValueError("Unknown brief status")
    with connect() as db:
        key=identify(db,parent)
        db.execute("INSERT INTO briefs(ts,lane,status,parent,note) VALUES (?,?,?,?,?)",
                   (time.time(),lane,status,key,note))


def sections(receipt):
    """Keep ordered half-open operation ranges for an archived multi-parent program."""
    data=receipt.get("receipt")
    if not data or data["status"] in ("duplicate", "rejected"):
        return
    with connect() as db:
        db.execute("BEGIN IMMEDIATE")
        child=identify(db,data["sha"])
        for i,(k,l,r) in enumerate(receipt["parts"]):
            donor=identify(db,receipt["donors"][k])
            if db.execute("SELECT a.seq <= b.seq FROM programs a,programs b WHERE a.sha=? AND b.sha=?",(child,donor)).fetchone()[0]:
                raise ValueError("Expected an older donor")
            db.execute("INSERT OR IGNORE INTO sections VALUES (?,?,?,?,?)",(child,i,donor,l,r))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("init")
    for action in ("submit", "brief"):
        p=sub.add_parser(action)
        p.add_argument("--lane",required=True)
        p.add_argument("--parent")
        p.add_argument("--note",required=True)
        if action=="brief":
            p.add_argument("--status",default="active")
        else:
            p.add_argument("--ir",required=True,type=Path)
            p.add_argument("--seconds",type=float)
            p.add_argument("--kind",default="trial",choices=["trial","design","reference"])
    p=sub.add_parser("extract")
    p.add_argument("key")
    p.add_argument("output",type=Path)
    p=sub.add_parser("top")
    p.add_argument("--count",type=int,default=10)
    args=parser.parse_args()
    if args.cmd=="init":
        initialize()
    elif args.cmd=="submit":
        res=submit(args.ir.read_bytes(),args.parent,args.lane,args.note,args.seconds,args.kind)
        print(json.dumps(res))
        if res["error"]:
            raise SystemExit(1)
    elif args.cmd=="brief":
        brief(args.lane,args.status,args.note,args.parent)
    elif args.cmd=="extract":
        with args.output.open("xb") as file:
            file.write(fetch(args.key))
    elif args.cmd=="top":
        with connect(True) as db:
            for r in db.execute("SELECT score,sha,parent,lane,note FROM programs ORDER BY score,seq LIMIT ?",(args.count,)):
                print(r["score"],r["sha"][:16],(r["parent"] or "")[:12],r["lane"],r["note"])


if __name__=="__main__":
    main()
