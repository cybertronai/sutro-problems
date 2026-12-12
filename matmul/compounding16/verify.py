"""Replay a frozen search snapshot with stock Python. No live database needed."""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path

from matmul.submissions.best_63639 import _trace, _dual_bound
from matmul.submissions.search_64431 import core
from . import archive as A, receipts, snapshot, studies
from .freeze import DEFAULT, metrics, selection, study_seeds
from .stitch import Trace, materialize, assemble
from .splice import Loose


def certificate(body, proof):
    cert = json.loads(proof.read_bytes())
    if sha256(body).hexdigest() != cert["ir_sha256"]:
        raise ValueError(f"{proof.name} covers a different program")
    if "relay_paths" in cert:
        from . import relayproof

        return relayproof.check(body, cert)
    intervals, _, gaps = _trace(body.decode())
    bound = _dual_bound(intervals, gaps, cert)
    if "addition_timing" in cert:
        from . import timedproof

        bound -= timedproof.check(body, cert)
    if cert.get("regrouping"):
        from . import sumproof

        sumproof.check(body, cert)
    if "input_trees" in cert:
        from . import treeproof

        loss, _ = treeproof.check(body, cert)
        bound -= loss
    if "input_routing" in cert:
        from . import routeproof

        loss, _ = routeproof.check(body, cert)
        bound -= loss
    return bound


def load(folder):
    A.check_scorer()
    summary = json.loads((folder / "summary.json").read_bytes())
    assert summary["seed"] == A.SEED_ID and summary["scorer"] == A.SCORER_ID
    files = {*snapshot.body_files(summary), *receipts.files(summary), "leader.ir"}
    if summary["leader_certificate"]:
        files.add("leader.certificate.json")
    assert set(summary["checksums"]) == files
    for name in files:
        assert (
            sha256((folder / name).read_bytes()).hexdigest()
            == summary["checksums"][name]
        ), name
    data = receipts.read(folder/"ledger.json.gz",summary)
    for name, value in metrics(data).items():
        assert value == summary[name], name
    selected, lanes, desc = selection(data)
    assert lanes == summary["lane_best"] and desc == summary["root_best"]
    bodies = snapshot.bodies(folder, summary)
    assert len(bodies) == summary["included"] and selected <= bodies.keys()
    if "study_programs" in data:
        assert data["study_programs"] == sorted(set(data["study_programs"]))
        expected = {p["sha"] for p in data["programs"]} if summary["full"] else selected
        assert bodies.keys() == expected, "Snapshot contains unexpected program bodies"
    assert bodies[A.SEED_ID] == A.SEED.read_bytes()
    assert bodies[summary["leader"]["sha"]] == (folder / "leader.ir").read_bytes()
    return summary, data, bodies


def check_ledger(data):
    programs = {}
    attempts = data["attempts"]
    seqs = [a["seq"] for a in attempts]
    assert seqs == sorted(set(seqs))
    for p in data["programs"]:
        assert p["sha"] not in programs
        assert p["score"] == sum(p["costs"].values())
        assert (p["kind"] == "trial") == (p["parent"] is not None)
        if p["parent"]:
            parent = programs[p["parent"]]
            assert p["depth"] == parent["depth"] + 1 and p["seq"] > parent["seq"]
        else:
            assert p["depth"] == 0
        programs[p["sha"]] = p
    best = math.inf
    known = set()
    for a in attempts:
        c = a["child"]
        if a["parent"]:
            assert a["parent"] in known
        assert a["verify_s"] >= 0
        if a["status"] == "rejected":
            assert not c and a["error"]
            continue
        p = programs[c]
        assert a["error"] is None
        if c in known:
            assert a["status"] == "duplicate"
        else:
            assert all(p[k] == a[k] for k in ("kind", "note", "lane", "ts", "parent"))
            assert a["status"] == (
                "record" if known and p["score"] < best else "accepted"
            )
            known.add(c)
            best = min(best, p["score"])
    assert known == programs.keys()
    for s in data["sections"]:
        assert programs[s["donor"]]["seq"] < programs[s["child"]]["seq"]
        assert (
            0
            <= s["first"]
            < s["stop"]
            <= sum(programs[s["donor"]]["operations"].values())
        )
    seen = set()
    for m in data.get("mixtures", ()):
        child = programs[m["child"]]
        assert m["child"] not in seen
        seen.add(m["child"])
        donors = (m["donor0"], m["donor1"])
        assert child["parent"] in donors and donors[0] != donors[1]
        assert all(programs[k]["seq"] < child["seq"] for k in donors)
        assert 0 <= m["alignment"] < 4 and 0 <= m["rotation"] < 768
        assert len(m["picked"]) == 768 and set(m["picked"]) <= {"0", "1"}
    assert all(p["sha"] in seen for p in data["programs"] if p["lane"] == "rust_weave")
    from . import fusion

    fusion.check_sources(data, programs)
    return programs


def replay(job):
    p, body = job
    text = body.decode()
    check = core.verify_ir(text)
    assert p["sha"] == check["sha256"]
    assert (
        p["score"] == check["score"]
        and p["costs"] == check["read_costs"]
        and p["operations"] == check["operations"]
    )
    prog = core.parse_ir(text)
    assert core.check_assignment(prog) and max(prog.assignment.values()) == p["peak"]
    assert p["score"] == core.assignment_score(prog)
    return p["score"]


def mixture_replay(m, bodies):
    """Rebuild the multiplication order and both sets of trees from the stored choices."""
    from itertools import groupby

    pair = [core.parse_ir(bodies[m[k]].decode()) for k in ("donor0", "donor1")]
    mode, rotation = m["alignment"], m["rotation"]
    pick = list(map(int, m["picked"]))
    owners = [list(range(512)) for _ in pair]
    demands = [[], []]
    remap = [{}, {}]
    tiers = {i: core.cost(pair[pick[i]].assignment[i]) for i in range(512)}
    for i in range(512):
        remap[pick[i]][i] = i
    queue = []
    for j, p in enumerate(pair):
        idx = 0
        for product, group in groupby(p.ops, key=lambda op: op.code == "mul"):
            group = list(group)
            for pos, op in enumerate(group, 1):
                src = [owners[j][k] for k in op.src]
                if product:
                    a, b = sorted(src)
                    assert a < 256 <= b < 512 and a % 16 == b // 16 - 16
                    owner = 512 + (a // 16) * 16 + b % 16
                    demands[j].append(dict(zip(src, op.src)))
                    idx += 1
                    slot = 0
                else:
                    assert len(set(src)) == 1 and op.code in ("add", "copy")
                    owner = src[0]
                    early, late = pos, 16383 - len(group) + pos
                    slot = [
                        early,
                        late,
                        16384 * pos // (len(group) + 1),
                        late if idx % 2 else early,
                    ][mode]
                assert op.dest == len(owners[j])
                owners[j].append(owner)
                if pick[owner] == j:
                    queue.append(((idx, slot, (owner + rotation) % 768), j, op))
        assert idx == 4096
    ops = []
    previous = None
    for stamp, j, op in sorted(queue, key=lambda row: row[0]):
        assert stamp != previous
        previous = stamp
        if op.code == "mul":
            # A product can change k while keeping the same output. Use
            # the selected input trees at this rank, preserving A/B order.
            rank = stamp[0] - 1
            src = []
            for k in op.src:
                side = min if owners[j][k] < 256 else max
                a, b = (side(trace[rank]) for trace in demands)
                assert pick[a] == pick[b]
                donor = pick[a]
                src.append(remap[donor][demands[donor][rank][(a, b)[donor]]])
            src = tuple(src)
        else:
            src = tuple(remap[j][k] for k in op.src)
        dest = 512 + len(ops)
        remap[j][op.dest] = dest
        tiers[dest] = core.cost(pair[j].assignment[op.dest])
        ops.append(core.Op(dest, op.code, src))
    outputs = tuple(remap[j][pair[j].outputs[i]] for i, j in enumerate(pick[512:]))
    rebuilt = core.Program(pair[0].inputs, ops, outputs, {})
    rebuilt.assignment = core.color_tiers(rebuilt, tiers)
    assert core.emit(rebuilt).encode() == bodies[m["child"]], m["child"]


def join_replay(data, bodies):
    groups = defaultdict(list)
    relaxed = {
        r["sha"] for r in data["programs"] if r["lane"] in ("splice", "rust_bridge")
    }
    for s in data["sections"]:
        if s["child"] in bodies:
            groups[s["child"]].append(s)
    for child, rows in groups.items():
        donors = list(dict.fromkeys(r["donor"] for r in rows))
        cls = Loose if child in relaxed else Trace
        traces = [cls(key, bodies[key]) for key in donors]
        parts = [(donors.index(r["donor"]), r["first"], r["stop"]) for r in rows]
        assert [r["part"] for r in rows] == list(range(len(rows)))
        if child in relaxed:
            p, _ = assemble(traces, parts)
            q = core.parse_ir(bodies[child].decode())
            assert (p.inputs, p.ops, p.outputs) == (q.inputs, q.ops, q.outputs), child
        else:
            assert materialize(traces, parts).encode() == bodies[child], child
    count = len(groups)
    for m in data.get("mixtures", ()):
        if m["child"] in bodies:
            mixture_replay(m, bodies)
            count += 1
    from . import fusion

    return count + fusion.replay(data, bodies)


def leader_bound(folder,meta,body):
    leader=meta["leader"]
    if meta["leader_certificate"]:
        lower = certificate(body, folder / "leader.certificate.json")
        assert lower <= leader["score"]
        proof = json.loads((folder / "leader.certificate.json").read_bytes())
        scope = (
            "including all addition regroupings"
            if proof.get("regrouping")
            else "for the fixed graph"
        )
        if "relay_paths" in proof:
            spec = proof["relay_paths"]
            scope = "including all addition regroupings and " + {"sums":"partial-sum", "both":"input and partial-sum","raw":"input"}[spec["scope"]] + " transfers"
            if spec["owners"]:
                scope += f" on {len(spec['owners'])} selected coordinates"
            forks = spec.get("fork_inputs", [])
            if spec.get("unlimited"):
                scope += f" with arbitrary copy times and counts on {len(forks)} inputs"
            elif forks:
                scope += f" with two live carriers available on {len(forks)} inputs"
            if spec.get("sites"):
                scope += f" with {len(spec['sites'])} additional input copy times"
            if spec.get("input_paths"):
                scope += " with relocatable input paths"
        if "input_trees" in proof:
            tree = proof["input_trees"]
            scope += (
                f" and optional copy removal and rerouting for {tree['count']} inputs"
            )
            if tree.get("sites"):
                scope += f" with {len(tree['sites'])} additional copy sites"
        if "input_routing" in proof:
            network = proof["input_routing"]
            scope += (
                f" and {network['mode']} reassignment for {network['count']} inputs"
            )
        print(
            "Leader lower bound", str(lower), scope, "integer bound", math.ceil(lower)
        )


def quick(folder=DEFAULT,proof=False):
    """Both symbolic interpreters, counts and placement, without the ledger."""
    A.check_scorer()
    meta=json.loads((folder/"summary.json").read_bytes())
    leader=meta["leader"]
    assert meta["seed"]==A.SEED_ID and meta["scorer"]==A.SCORER_ID
    body=(folder/"leader.ir").read_bytes()
    assert sha256(body).hexdigest()==meta["checksums"]["leader.ir"]==leader["sha"]
    replay((leader,body))
    seed=core.verify_ir(A.SEED.read_text())
    assert seed["sha256"]==A.SEED_ID and seed["score"]==62036
    print(f"{leader['score']:,} weighted reads · {leader['sha']}")
    print(leader["operations"],leader["costs"])
    print(f"Saved {seed['score']-leader['score']:,} from the verified {seed['score']:,} start.")
    if proof:
        if not meta["leader_certificate"]:raise ValueError("No frozen certificate")
        f="leader.certificate.json"
        assert sha256((folder/f).read_bytes()).hexdigest()==meta["checksums"][f]
        leader_bound(folder,meta,body)
    return leader


def verify(folder=DEFAULT, all_programs=False, jobs=1, current_studies=False):
    return verify_loaded(folder, load(folder), all_programs, jobs, current_studies)


def verify_loaded(folder, loaded, all_programs=False, jobs=1, current_studies=False):
    meta, data, bodies = loaded
    if current_studies:
        missing = study_seeds({p["sha"] for p in data["programs"]}) - bodies.keys()
        if missing:
            raise ValueError(
                f"{len(missing)} study inputs were added after this snapshot"
            )
    programs = check_ledger(data)
    studies.check(programs, data["attempts"])
    assert len(programs) == meta["total_programs"]
    assert bodies.keys() <= programs.keys()
    if meta["full"]:
        assert programs.keys() == bodies.keys()
    leader = meta["leader"]
    key = leader["sha"]
    required = (
        bodies if all_programs else {A.SEED_ID: bodies[A.SEED_ID], key: bodies[key]}
    )
    batch = [(programs[k], v) for k, v in required.items()]
    if jobs > 1:
        with ProcessPoolExecutor(jobs) as pool:
            list(pool.map(replay, batch, chunksize=4))
    else:
        for j in batch:
            replay(j)
    assert (
        certificate(bodies[A.SEED_ID], A.SEED.with_suffix(".certificate.json")) == 62036
    )
    print("Seed verified at 62,036 with a matching fixed-trace lower bound.")
    leader_bound(folder,meta,bodies[key])
    if all_programs:
        n = join_replay(data, bodies)
        print(
            f"Reconstructed {n} multi-program joins, including recolored operation graphs."
        )
    print(
        f"Replayed {len(required)} bodies. Checked {len(data['attempts'])} ledger entries and {len(meta['records'])} record improvements."
    )
    print(f"{leader['score']:,} weighted reads · {leader['sha']}")
    print(leader["operations"], leader["costs"])
    return meta


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=DEFAULT)
    p.add_argument("--all", dest="all_programs", action="store_true")
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument(
        "--current-studies",
        action="store_true",
        help="Also require the current study inputs",
    )
    p.add_argument("--quick",action="store_true",help="Score only the leader and recovered seed")
    p.add_argument("--proof",action="store_true",help="Also check the price certificate in quick mode")
    args=p.parse_args()
    if args.quick:
        if args.all_programs or args.current_studies:
            p.error("--quick excludes --all and --current-studies")
        quick(args.folder,args.proof)
    else:
        if args.proof: p.error("Full verification already checks any available proof. Use --quick --proof to skip the ledger.")
        verify(args.folder,args.all_programs,args.jobs,args.current_studies)
