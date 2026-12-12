"""Frozen Rust walk results for the browser and the offline audit."""
from __future__ import annotations

import json
import re
from functools import lru_cache

from . import archive as A

LAB = A.HERE / "lab"
ARMS = ("hunt_late", "hunt_earlier", "hunt_all")
EARLY = "294fc3e7eae581e9db777ee0e13e9bb676f2c12153e036d0709bc8d79e12eb06"
KEY = re.compile(r"[0-9a-f]{64}")
OMITTED = {
    "none", "parity", "parity flow", "ordinary", "tier exchanges", "neutral carry",
    "secondary score", "terminal pricing", "ranked assignment", "sum relays", "final tier pass",
}


def matched(rows, seeds, fresh):
    if len(rows) != 192 or len(seeds) != len(rows):
        raise ValueError("Incomplete set of matched regions")
    offset,stride = (86133742,32563) if fresh else (62578832,25937)
    parents = [r["parent"] for r in rows[:12]]
    if len(set(parents)) != 12:
        raise ValueError("Expected 12 different starting programs")
    for i, (row, seed) in enumerate(zip(rows,seeds,strict=True)):
        cost = 61583 - (i%12)//2 if fresh else 61594 - i%12
        if (row["seed"] != offset + stride*i or row["cost"] != cost
            or row["parent"] != parents[i%12] or row["family"] != "bands" or row["size"] != 760
            or set(seed) != {"parent","family","size","seed","cost"}
            or any(row[k]!=v for k,v in seed.items())):
            raise ValueError("Invalid matched seed or parent")
        a,b,c = row["arms"]
        lo,hi = b["region"]
        if ([x["arm"] for x in row["arms"]] != list(ARMS)
            or a["region"]!=[3328,4096] or c["region"]!=[0,4096]
            or hi-lo!=768 or not 0<=lo<=2560 or row["end"]!=a["score"]
            or row["expected"]!=a["sha"]):
            raise ValueError("Invalid target regions")
        for arm in row["arms"]:
            if (not KEY.fullmatch(arm["sha"]) or not 0<arm["passes"]<=38
                or not 0<=arm["windows"]<=115*arm["passes"]
                or not 0<=arm["carried"]<=arm["windows"] or not 0<arm["score"]<=cost):
                raise ValueError("Invalid repair result or budget")
    return rows


@lru_cache(maxsize=1)
def batches():
    series=[]
    for suffix in ("","-fresh"):
        path=LAB/f"regions{suffix}.jsonl"
        if path.is_file():
            seeds=LAB/f"regions{suffix}-seeds.jsonl"
            def read(f):
                return [json.loads(v) for v in f.read_bytes().splitlines()]
            series.append(matched(read(path),read(seeds),bool(suffix)))
    return series


def validate_repairs(rows):
    if len(rows)!=6 or len({r["summary"]["seed"] for r in rows})!=len(rows):
        raise ValueError("Wrong number of selected walks")
    for r in rows:
        meta=r["summary"]
        stats=r["stats"]
        if (stats["seed"]!=meta["seed"] or not 0<stats["steps"]<=r["config"]["steps"]
            or stats["focused"]>stats["steps"]*r["config"]["targets"]
            or meta["frames"]!=sum(stats["accepted"]) or sum(stats["proposals"])!=stats["steps"]
            or not KEY.fullmatch(meta["digest"]) or not KEY.fullmatch(r["before_last"])):
            raise ValueError("Inconsistent walk summary")
        results=meta["omitted"]
        if (set(results)!=OMITTED or results["none"]!=meta["score"]
            or len(r["matched"])!=len(OMITTED)
            or {x["omitted"]:x["score"] for x in r["matched"]}!=results
            or not any(x["omitted"]=="none" and x["child"]==r["child"] for x in r["matched"])
            or results["neutral carry"]!=r["cost"]):
            raise ValueError("Inconsistent ablation results")
        [outcome]=meta["outcomes"]
        start,end=outcome["products"]
        pricing=outcome["pricing"]
        initial=pricing["stages"][0]
        if (not 0<=start<end<=4096 or end-start!=10 or outcome["gain"]!=1
            or sum(outcome["before"])!=r["cost"] or sum(outcome["after"])!=meta["score"]
            or r["cost"]-meta["score"]!=1 or pricing["beam"]!=16384 or pricing["span"]!=0
            or initial["gain"]!=1 or initial["phase"]!="before" or initial["limited"]!=0):
            raise ValueError("Mismatch in isolated repair")
    return rows


@lru_cache(maxsize=1)
def repairs():
    path=LAB/"repairs.json"
    return validate_repairs(json.loads(path.read_bytes())) if path.is_file() else []


RECHECKS=("walk","rescan","rescan_even","rescan_flat","rescan_first","rescan_carry")
RECHECK_LANE="rust_recheck_controls"

def validate_rechecks(rows,seeds):
    if len(rows)!=300 or len(seeds)!=len(rows):
        raise ValueError("Incomplete paired rechecks")
    parents=[x["parent"] for x in seeds[:15]]
    if len(set(parents))!=15 or not all(KEY.fullmatch(x) for x in parents):
        raise ValueError("Repeated or invalid recheck parent")
    for i,(r,seed) in enumerate(zip(rows,seeds,strict=True)):
        start=61590-i%15
        spec=dict(family="rescan",size=420,parent=parents[i%15],seed=181511309+17573*i,cost=start)
        if seed!=spec or {k:v for k,v in r.items() if k!="arms"}!=spec:
            raise ValueError("Changed recheck schedule")
        entries=r["arms"]
        if tuple(e["arm"] for e in entries)!=RECHECKS:
            raise ValueError("Missing or repeated arm")
        base=entries[0]
        w=base["stats"]
        if not (0<base["score"]<=start and KEY.fullmatch(base["sha"]) and
                0<w["passes"]<=21 and 0<=w["carried"]<=w["focused"]<=115*w["passes"]):
            raise ValueError("Invalid shared walk")
        for a in entries[1:]:
            m=a["stats"]
            h=m["hit"]
            if not (KEY.fullmatch(a["sha"]) and 0<a["score"]<=base["score"]==m["original"]
                and m["gain"]==base["score"]-a["score"] and bool(h)==(m["gain"]>0)
                and m["beam"]==220 and m["limit"]==46
                and 0<=m["clipped"]<=m["probes"]<=w["passes"]*m["limit"]
                and 0<=m["priced"]<=m["probes"]<=m["sampled"]
                and m["expanded"]>=0 and 0<=m["repeats"]<=m["sampled"]):
                raise ValueError("Invalid paired budget or score")
            if not h:
                if a["sha"]!=base["sha"]:
                    raise ValueError("Unexplained change to the shared endpoint")
                continue
            if (not KEY.fullmatch(h["precursor"]) or h["phase"] not in ("priced","after")
                or not 1<=h["pass"]<=w["passes"] or h["width"]!=12
                or not 3328<=h["start"]<=4096-h["width"] or h["gain"]<=0 or h["flow"]<0
                or h["gain"]+h["flow"]<m["gain"]
                or (a["arm"]=="rescan_first" and h["phase"]!="priced")
                or (a["arm"]=="rescan_carry" and h["phase"]!="after")):
                raise ValueError("Inconsistent recheck win")
    return rows

@lru_cache(maxsize=1)
def rechecks():
    path=LAB/"rescan.jsonl"
    def read(f):
        return [json.loads(v) for v in f.read_bytes().splitlines()]
    return validate_rechecks(read(path),read(LAB/"rescan-seeds.jsonl")) if path.is_file() else []

def compact_rechecks(rows):
    # The 64-bit search seeds for individual probes are deliberately
    # kept in JSON Lines. The browser only needs the exact walk seeds.
    result=[]
    for row in rows:
        entries=[]
        for a in row["arms"]:
            s=a["stats"]
            hit=s.get("hit")
            records=[hit[k] for k in ("pass","phase","start","width")] if hit else None
            entries.append([a["sha"],a["score"],s.get("probes",0),records])
        result.append(dict(parent=row["parent"],seed=row["seed"],cost=row["cost"],
                         steps=row["arms"][0]["stats"]["passes"],arms=entries))
    return result

def check_rechecks(programs,attempts):
    # For older checkpoints validate the exact receipts present in the
    # snapshot. After the last observation require the entire set.
    rows=rechecks()
    if not rows:return
    seen={}
    last=max((r["seq"] for r in attempts),default=0)
    for r in attempts:
        if r["lane"]==RECHECK_LANE:
            seen[r["note"]]=(r["parent"],r["child"])
    if not seen and last<228686:return
    for i,row in enumerate(rows,1):
        for a in row["arms"]:
            note=f"Group {i}. {a['arm']} on the same 21-step walk at seed {row['seed']}."
            if note not in seen and last<228686:continue
            if (seen.get(note)!=(row["parent"],a["sha"]) or programs[row["parent"]]["score"]!=row["cost"]
                    or programs[a["sha"]]["score"]!=a["score"]):
                raise ValueError("Missing or inconsistent paired recheck receipt")


FACTOR_LANE="rust_project_factors"
FACTOR_CUT=151910
# Populate from the final submitted comparison, independent of lane order.
FACTOR_END=278711
FACTORS=("hunt_all","plain_project","alias_lines","projected",
         "price_lines","projection_priced","aliases_priced","project_priced")

RAMP_LANE="rust_ramps_matched"
RAMP_CUT=170447
RAMP_END=309657
RAMPS=("project_priced","smooth","ramp")

def validate_factors(rows,seeds,ramps=False):
    variants=RAMPS if ramps else FACTORS
    nparents,expected,passes=(28,392,19) if ramps else (24,288,29)
    if len(rows)!=expected or len(seeds)!=len(rows):
        raise ValueError("Incomplete walk comparison")
    parents=[r["parent"] for r in rows[:nparents]]
    if len(set(parents))!=nparents or not all(KEY.fullmatch(k) for k in parents):
        raise ValueError("Invalid comparison parents")
    for i,(r,seed) in enumerate(zip(rows,seeds,strict=True)):
        cost=61585-(i%nparents)//2
        spec=dict(family="ramps" if ramps else "factors",parent=parents[i%nparents],cost=cost,
            seed=738457391+68041*i if ramps else 217077233+51307*i,size=passes*20)
        if seed!=spec or any(r[k]!=v for k,v in spec.items()):
            raise ValueError("Different seed, parent or budget in comparison")
        arms=r["arms"]
        if (len(arms)!=len(variants) or r["end"]!=arms[0]["score"] or r["expected"]!=arms[0]["sha"]):
            raise ValueError("Missing or inconsistent baseline arm")
        for j,(a,name) in enumerate(zip(arms,variants,strict=True)):
            k=7 if ramps else j
            mask=839151624 | (k&1)<<40 | (k&2)<<41 | (k&4)*3<<41 | (j<<60 if ramps else 0)
            counts=a["accepted"]
            if (a["arm"]!=name or a["mask"]!=mask or a["region"]!=[0,4096]
                or not KEY.fullmatch(a["sha"]) or not 0<a["passes"]<=passes
                or not 0<=a["carried"]<=a["windows"]<=115*a["passes"]
                or not 0<a["score"]<=cost or a["exchanges"]<0
                or not counts or any(type(k)!=int or k<0 for k in counts)
                or sum(counts)>a["passes"]):
                raise ValueError("Incorrect factor, region, or expansion budget")
            diff=cost-a["score"]
            save=a["savings"]
            if not diff:
                if save is not None or a["passes"]!=passes:
                    raise ValueError("Unexpected early stop with no change")
            elif (not save or not save.get("operator")
                    or sum(save[k] for k in ("mutation","exchange","follow_up","final_exchange"))!=diff):
                raise ValueError("Comparison gain disagrees with final cost")
    return rows

@lru_cache(maxsize=2)
def factors(ramps=False):
    name="ramps" if ramps else "factors"
    path=LAB/f"{name}.jsonl"
    def read(f):
        return [json.loads(v) for v in f.read_bytes().splitlines()]
    return validate_factors(read(path),read(LAB/f"{name}-seeds.jsonl"),ramps) if path.is_file() else []

def compact_factors(rows):
    return [dict(parent=r["parent"],cost=r["cost"],seed=r["seed"],arms=[
        [a["sha"],a["score"],a["passes"],a["windows"],a["carried"],a["exchanges"],
         a["savings"]["operator"] if a["savings"] else None]
        for a in r["arms"]]) for r in rows]

def check_factors(programs,attempts,ramps=False):
    rows=factors(ramps)
    lane,cut,end=(RAMP_LANE,RAMP_CUT,RAMP_END) if ramps else (FACTOR_LANE,FACTOR_CUT,FACTOR_END)
    first,nparents=(61572,28) if ramps else (61574,24)
    if not rows:return
    last=max((r["seq"] for r in attempts),default=0)
    by_note={r["note"]:(r["parent"],r["child"]) for r in attempts if r["lane"]==lane}
    if not by_note and last<end:return
    # More equally scoring programs can arrive later. Check only the
    # programs actually available when this cohort was selected.
    pool={}
    for p in programs.values():
        if p["seq"]<=cut and first<=p["score"]<=61585:
            pool.setdefault(p["score"],[]).append(p)
    for i,r in enumerate(rows[:nparents]):
        group=pool.get(r["cost"],[])
        if not group:raise ValueError("Missing frozen starting programs")
        expected=min(group,key=lambda p:(p["operations"]["copy"] if i%2 else 0,p["seq"]))
        if r["parent"]!=expected["sha"]:raise ValueError("Starting program did not match selection")
    for i,r in enumerate(rows,1):
        for a in r["arms"]:
            note=f"Trial {i}. Compare {a['arm']} with the same initial program and seed {r['seed']}. {a['passes']} steps."
            if note not in by_note and last<end:continue
            if (by_note.get(note)!=(r["parent"],a["sha"]) or programs[a["sha"]]["score"]!=a["score"]):
                raise ValueError("Inconsistent walk comparison receipt")


TURN_LANE="rust_turns_matched"
TURN_END=270260
TURN_ARMS=("project_priced","turns","turns_even","turns_edits","turns_edges")

ENDS_LANE="rust_ends_matched"
ENDS_ARMS=("project_priced","turns","turns_random","turns_edges","turns_edge_random")
ENDS_CUT=165368
ENDS_END=295380

def validate_turns(rows,seeds,ends=False):
    size,nparents=(640,32) if ends else (252,18)
    expected=ENDS_ARMS if ends else TURN_ARMS
    if len(rows)!=size or len(rows)!=len(seeds):
        raise ValueError("Incomplete trajectory comparison")
    parents=[r["parent"] for r in rows[:nparents]]
    if len(set(parents))!=nparents or not all(KEY.fullmatch(k) for k in parents):
        raise ValueError("Invalid trajectory comparison parents")
    for i,(r,seed) in enumerate(zip(rows,seeds,strict=True)):
        cost=61587-(i%32)//2 if ends else 61591-i%18
        spec=dict(family="ends" if ends else "turns",parent=parents[i%nparents],cost=cost,
                  seed=559301563+79757*i if ends else 336074869+91303*i,size=280)
        if seed!=spec or any(r[k]!=v for k,v in spec.items()):
            raise ValueError("Incorrect seed schedule")
        arms=r["arms"]
        if [a["arm"] for a in arms]!=list(expected) or not all(KEY.fullmatch(a["sha"]) for a in arms):
            raise ValueError("Wrong set of rechecks")
        b=arms[0]
        u=b["stats"]
        n=u["passes"]
        if not (0<b["score"]<=cost and 0<n<=14 and 0<=u["carried"]<=u["focused"]<=115*n):
            raise ValueError("Invalid reference walk")
        for a in arms[1:]:
            only=a["arm"]=="turns_edits"
            limit,beam=(52,340) if only else (18,271)
            v=a["stats"]
            hit=v.get("hit")
            g=b["score"]-a["score"]
            if (not 0<a["score"]<=b["score"] or v["original"]!=b["score"] or v["gain"]!=g
                or len(v["phases"])!=3 or len(v["frames"])!=3
                or v["limit"]!=limit or v["beam"]!=beam
                or v["probes"]!=sum(v["phases"]) or not 0<=v["clipped"]<=v["probes"]<=v["sampled"]
                or v["repeats"]<0 or v["expanded"]<0
                or any(not 0<=f<=n or not 0<=j<=f*limit for j,f in zip(v["phases"],v["frames"]))
                or (only and (any(v["frames"][1:]) or any(v["phases"][1:])))
                or bool(hit)!=bool(g) or (not g and b["sha"]!=a["sha"])):
                raise ValueError("Invalid trajectory result or budget")
            if hit:
                phase=hit["phase"]
                if (phase not in ("edited","priced","after") or (only and phase!="edited")
                    or not 1<=hit["pass"]<=n or not 10<=hit["width"]<=13
                    or not 0<=hit["start"]<=4096-hit["width"]
                    or (a["arm"] in ("turns_edges","turns_edge_random") and 800<=hit["start"] and hit["start"]+hit["width"]<=3296)
                    or not KEY.fullmatch(hit["precursor"]) or hit["gain"]<=0 or hit["flow"]<0):
                    raise ValueError("Invalid trajectory hit")
    return rows

@lru_cache(maxsize=2)
def turns(ends=False):
    name="ends" if ends else "turns"
    path=LAB/f"{name}.jsonl"
    def read(f):
        return [json.loads(v) for v in f.read_bytes().splitlines()]
    return validate_turns(read(path),read(LAB/f"{name}-seeds.jsonl"),ends) if path.is_file() else []

def check_turns(programs,attempts,ends=False):
    rows=turns(ends)
    if not rows:return
    end,lane=(ENDS_END,ENDS_LANE) if ends else (TURN_END,TURN_LANE)
    last=max((r["seq"] for r in attempts),default=0)
    ledger={r["note"]:(r["parent"],r["child"]) for r in attempts if r["lane"]==lane}
    if not ledger and last<end:return
    leaders={}
    for p in programs.values():
        if 61572<=p["score"]<=61591 and (not ends or p["seq"]<=ENDS_CUT):
            for sparse in (True,False) if ends else (False,):
                group=(p["score"],sparse)
                rank=(p["operations"]["copy"] if sparse else 0,p["seq"],p["sha"])
                if group not in leaders or rank<leaders[group]:
                    leaders[group]=rank
    for i,r in enumerate(rows,1):
        if r["parent"]!=leaders.get((r["cost"],ends and i%2==0),(None,))[-1]:
            raise ValueError("Different reference trajectory")
        for a in r["arms"]:
            note=f"Group {i}. {a['arm']} on the same 14-step walk at seed {r['seed']}."
            if note not in ledger and last<end:continue
            if ledger.get(note)!=(r["parent"],a["sha"]) or programs[a["sha"]]["score"]!=a["score"]:
                raise ValueError("Invalid matched trajectory receipt")

def compact_turns(rows):
    results=[]
    for r in rows:
        entries=[]
        for a in r["arms"]:
            s=a["stats"]
            hit=s.get("hit")
            wins=[hit[k] for k in ("pass","phase","start","width")] if hit else None
            entries.append([a["sha"],a["score"],s.get("phases",[0,0,0]),wins])
        results.append(dict(parent=r["parent"],cost=r["cost"],seed=r["seed"],steps=r["arms"][0]["stats"]["passes"],arms=entries))
    return results

def validate_edits(data):
    programs=data["programs"]
    if len(data["trials"])!=3 or not all(KEY.fullmatch(k) for k in programs):
        raise ValueError("Invalid isolated repair evidence")
    def bill(rows):
        totals={"mul":0,"add":0,"copy":0}
        products=[]
        for code,out,x,y in rows:
            if (code not in totals or (code=="copy")!=(y is None) or
                any(not 1<=u[1]<=31 or type(u[1])!=int for u in (out,x,y) if u is not None)):
                raise ValueError("Malformed instructions")
            totals[code]+=x[1]+(y[1] if y else 0)
            if code=="mul":products.append((out[0],x[0],y[0]))
        return totals,sorted(products)
    for i,r in enumerate(data["trials"]):
        source=programs[r["precursor"]]
        target=programs[r["child"]]
        for name in ("parent","precursor","baseline","child"):
            report=programs[r[name]]
            if report["score"]!=61574+i-(name=="child") or sum(report["read_costs"].values())!=report["score"]:
                raise ValueError("Incorrect isolated scores")
        win=r["recheck"]["hit"]
        if (win["precursor"]!=r["precursor"] or win["gain"]!=1 or win["flow"]
            or r["pass"]!=win["pass"] or r["pass"]>r["steps"]
            or win["phase"] not in ("edited","priced")
            or win["precursor"]!=r["states"][1 if win["phase"]=="edited" else 2]
            or win["ops"]!=[r["start"],r["start"]+len(r["before"])]):
            raise ValueError("Wrong stage in isolated repair")
        a,left=bill(r["before"])
        b,right=bill(r["after"])
        if (left!=right or len(left)!=win["width"]
            or source["read_costs"]["output"]!=target["read_costs"]["output"]
            or any(a[k]-b[k]!=source["read_costs"][k]-target["read_costs"][k] for k in a)
            or len(r["before"])-len(r["after"])!=source["operations"]["copy"]-target["operations"]["copy"]):
            raise ValueError("Window does not reproduce isolated cost")
    return data

@lru_cache(maxsize=1)
def edits():
    path=LAB/"after-edit.json"
    return validate_edits(json.loads(path.read_bytes())) if path.is_file() else None

def endpoints():
    for batch in batches():
        for row in batch:
            for a in row["arms"]:
                yield row["parent"],row["cost"],a["sha"],a["score"],"rust_region_controls"
    for r in repairs():
        yield r["parent"],r["cost"],r["child"],r["summary"]["score"],None
        if r["stats"]["seed"]==2252244:
            yield r["parent"],r["cost"],EARLY,61578,"rust_revisit_early"


def check(programs,attempts):
    """An older snapshot can predate an entire or partial study."""
    check_rechecks(programs,attempts)
    check_factors(programs,attempts)
    check_factors(programs,attempts,True)
    check_turns(programs,attempts)
    check_turns(programs,attempts,True)
    isolated=edits()
    if isolated:
        for key,row in isolated["programs"].items():
            if key in programs and (programs[key]["score"]!=row["score"] or programs[key]["costs"]!=row["read_costs"]):
                raise ValueError("Inconsistent isolated recheck program")
    receipts={(r["parent"],r["child"],r["lane"]) for r in attempts if r["lane"] in ("rust_region_controls","rust_revisit_early")}
    for p,c,q,d,lane in endpoints():
        if p in programs and programs[p]["score"]!=c:
            raise ValueError("Inconsistent walk parent")
        if q in programs and (programs[q]["score"]!=d or lane and (p,q,lane) not in receipts):
            raise ValueError("Inconsistent walk endpoint or receipt")


def data(db):
    @lru_cache(maxsize=None)
    def present(key,score):
        return db.execute("SELECT 1 FROM programs WHERE sha=? AND score=?",(key,score)).fetchone() is not None
    available=[]
    for group in batches():
        if not all(present(r["parent"],r["cost"]) and
                   all(present(x["sha"],x["score"]) for x in r["arms"]) for r in group):
            break
        available.append(group)
    if not available or not all(present(r["parent"],r["cost"]) and present(r["child"],r["summary"]["score"])
                                for r in repairs()) or not present(EARLY,61578):
        raise ValueError("Missing or unverified walk controls")
    window=layers()
    if window and not all(db.execute("SELECT 1 FROM programs WHERE sha=?",(k,)).fetchone() for k in window["programs"]):
        window=None
    scan=rechecks()
    if not all(present(k,n)
        for row in scan for k,n in [(row["parent"],row["cost"]),*[(a["sha"],a["score"]) for a in row["arms"]]]):
        scan=[]
    def available_factors(ramps):
        rows=factors(ramps)
        if not all(present(k,n) for row in rows for k,n in [
            (row["parent"],row["cost"]),*[(a["sha"],a["score"]) for a in row["arms"]]]):
            return []
        return compact_factors(rows)
    def available_turns(ends):
        rows=turns(ends)
        if not all(present(k,n) for row in rows for k,n in [
            (row["parent"],row["cost"]),*[(a["sha"],a["score"]) for a in row["arms"]]]):
            return []
        return compact_turns(rows)
    isolated=edits()
    if isolated and not all(present(r[k],isolated["programs"][r[k]]["score"])
        for r in isolated["trials"] for k in ("parent","child","precursor","baseline")):
        isolated=None
    return dict(batches=available,repairs=repairs(),early=EARLY,layers=window,rescan=compact_rechecks(scan),
                factors=available_factors(False),ramps=available_factors(True),turns=available_turns(False),ends=available_turns(True),edits=isolated)

def validate_layers(study):
    """Match every hash and bill before summarizing the two search widths."""
    programs=study["programs"]
    if not all(KEY.fullmatch(k) and v in (61576,61577) for k,v in programs.items()):
        raise ValueError("Unexpected replay score")
    goal=study["child"]
    start,end=study["products"]
    if programs[goal]!=61576 or (start,end)!=(3909,3921):
        raise ValueError("Wrong repair target")
    compact=[]
    rows={}
    all_programs=set()
    winner=None
    for series,beam,passes,maximum in (("rows",220,range(1,22),16),("deep",16384,(10,11,12,21),12)):
        phases=[(0,"start")]+[(n,x) for n in passes for x in ("priced","after")]
        for (n,phase),row in zip(phases,study[series],strict=True):
            sha=row["sha"]
            if (row["pass"]!=n or row["phase"]!=phase or row["beam"]!=beam
                or programs[sha]!=sum(row["before"]) or row["score"]!=programs[sha]
                or row["score"]!=61577 or rows.setdefault((n,phase),sha)!=sha):
                raise ValueError("Wrong step in recheck")
            all_programs.add(sha)
            values=[]
            for w,r in zip(range(5,maximum+1),row["widths"],strict=True):
                count=r["tested"]
                if (r["width"]!=w or not 0<=r["limited"]<=count<=w+end-start-1
                    or r["expanded"]<0 or len(r["hits"])>count
                    or len({h["start"] for h in r["hits"]})!=len(r["hits"])):
                    raise ValueError("Inconsistent window results")
                for hit in r["hits"]:
                    k=hit["child"]
                    if (not start-w<hit["start"]<end or programs[k]!=sum(hit["after"])
                        or hit["gain"]!=1 or programs[k]+hit["gain"]!=row["score"]):
                        raise ValueError("Mismatched winning window")
                    if n==11 and phase=="after" and w==12 and hit["start"]==start and beam==220 and k==goal:
                        winner=dict(before=row["before"],after=hit["after"],ops=hit["region"])
                    all_programs.add(k)
                values.append([w,count,r["limited"],len(r["hits"])])
            compact.append([n,phase,beam,values])
    if (not winner or rows[0,"start"]!=study["parent"] or rows[21,"after"]!=study["endpoint"]
        or rows[11,"after"]!=study["intermediate"] or all_programs!=set(programs)):
        raise ValueError("Replay does not contain the winning trace")
    return dict(rows=compact,count=len(all_programs),target=study["products"],winner=winner,
                programs=[study[k] for k in ("parent","intermediate","child","endpoint")])


@lru_cache(maxsize=1)
def layers():
    path=LAB/"layers.json"
    return validate_layers(json.loads(path.read_bytes())) if path.is_file() else None
