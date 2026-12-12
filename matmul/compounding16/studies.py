"""Small experiments with stable program IDs for replay and display."""
from __future__ import annotations

import json
import re
import math
from fractions import Fraction
from functools import lru_cache
from . import archive as A
from . import window_study

PANEL_FILE=A.HERE/'panel_trials.json'
ROUTE_PARENT='646e27ac62532157'
ROUTES=[
    ('Direct rewrite','af743f0317c009be'),
    ('Ten rewrites','eab38b2740e2631a'),
    ('Single input','842dad0e5b5487e3'),
    ('Input pairs','4f4f1bf1d17baf46'),
]


def panel_series():
    report=json.loads(PANEL_FILE.read_bytes())
    common=None
    for name in ('original','alternate','uneven'):
        branch=report[name]
        protocol=[(s['tag'],s['seed']) for s in branch['steps']]
        if common is None:common=protocol
        if protocol!=common or len(common)!=21:raise ValueError("Mismatched panel experiments")
        parent=branch['start']
        for s in branch['steps']:
            if s['parent']!=parent:raise ValueError('Interrupted panel chain')
            parent=s['sha']
        yield name,branch


def witness():
    return json.loads((A.HERE/'joint/witness.json').read_bytes())

ORDER_PARENTS=(("f975e0d3",62036),("94da8fbc",61671),("7347543d",61572),("a5d2ea64",61572))
RADII=(0,1,2,3,4,5,6,7,8,9,10,12,16,20,24)
ORDER_END=294152
ORDER_GRID="rust_order_grid"

def validate_orders(rows):
    if len(rows)!=2*len(ORDER_PARENTS)*len(RADII):
        raise ValueError("Incomplete instruction order comparison")
    groups=[]
    for i,(prefix,score) in enumerate(ORDER_PARENTS):
        n=2*len(RADII)
        subset=rows[i*n:(i+1)*n]
        parent=subset[0]["parent"]
        if not parent.startswith(prefix) or not re.fullmatch(r"[a-f0-9]{64}",parent):
            raise ValueError("Mismatched order study input")
        positions=sum(subset[0]["histogram"])
        previous=[score,score]
        for j,r in enumerate(subset):
            radius,terms=RADII[j//2],bool(j%2)
            hist=r["histogram"]
            size=r["counts"]
            copy=r["copies"]
            if (r["parent"]!=parent or r["before"]!=score or r["radius"]!=radius
                or r["terms"] is not terms or not re.fullmatch(r"[a-f0-9]{64}",r["child"])
                or not 0<r["seconds"]<math.inf or len(hist)!=radius+1
                or any(type(c)!=int or c<0 for c in hist) or sum(hist)!=positions
                or not 7936<=positions or sum(j*v for j,v in enumerate(hist))%2
                or not 0<r["score"]<=min(previous[0],previous[int(terms)])
                or r["score"]!=size["score"] or r["score"]!=copy["score"]
                or size["erased"]!=copy["removed"] or size["erased"]!=subset[0]["counts"]["erased"]
                or not 0<=copy["copies"] or not 0<=copy["forks"]
                or not positions<=size["order_states"]<=size["transitions"]
                or not size["state_visits"]>0 or not size["peak_orders"]>0
                or not terms and size["rebindings"]!=0):
                raise ValueError("Invalid instruction displacement result")
            previous[int(terms)]=r["score"]
        groups.append(dict(parent=parent,before=score,steps=subset))
    return groups

@lru_cache(maxsize=1)
def order_grid():
    path=A.HERE/"lab/displacement.jsonl"
    if not path.is_file():
        return []
    return validate_orders([json.loads(line) for line in path.read_bytes().splitlines()])

def confirmed_grid(db):
    for g in order_grid():
        for key,score in [(g["parent"],g["before"]),*((r["child"],r["score"]) for r in g["steps"])]:
            if not db.execute("SELECT 1 FROM programs WHERE sha=? AND score=?",(key,score)).fetchone():
                return []
    return order_grid()

def check_grid(programs,attempts):
    if not order_grid():
        return
    by_note={(r["parent"],r["note"]):r["child"] for r in attempts if r["lane"]==ORDER_GRID}
    finished=max((r["seq"] for r in attempts),default=0)>=ORDER_END
    for g in order_grid():
        for row in g["steps"]:
            p,q=g["parent"],row["child"]
            action="Regroup terms" if row["terms"] else "Keep the operands"
            note=f"Move instructions by at most {row['radius']} places on tiers 1 and 2. {action}."
            if not finished and (p,note) not in by_note:
                continue
            if (by_note.get((p,note))!=q or programs[p]["score"]!=row["before"]
                or programs[q]["score"]!=row["score"] or
                sum(row["histogram"])+row["counts"]["erased"]!=7936+programs[p]["operations"]["copy"]):
                raise ValueError("Invalid instruction comparison receipt")

@lru_cache(maxsize=1)
def order_sweeps():
    """Two forward sweeps plus two transfer tests. Keep only the solved steps in the UI."""
    data={s['name']:s for s in json.loads((A.HERE/'orders/studies.json').read_bytes())}
    out=[]
    for k in ('classicD','insertD','insertE','insertA'):
        s=data[k]['summary']
        if not (s['width']==15 and s['gap']==5 and s['radius']==1 and s['sums'] and s['drop']
                and s['start']==s['stride']==1 and s['cost']==-1 and s['outer']==0
                and s['insert']==(0 if k=='classicD' else 2) and s['capped']==s['skipped']==0
                and not s['shuffle'] and s['solutions']==len(data[k]['edits'])
                and s['infeasible']+s['solutions']==s['trials']):
            raise ValueError(f'Inconsistent width-15 study {k}')
        path=[dict(sha=s['parent'],score=s['before'],window=0)]
        for edit in data[k]['edits']:
            if not (s['chain'] and edit['parent']==path[-1]['sha'] and edit['before']==path[-1]['score']
                    and edit['score']<edit['before'] and path[-1]['window']<edit['first']<=s['trials']):
                raise ValueError('Broken copy sweep lineage')
            path.append(dict(sha=edit['sha'],score=edit['score'],window=edit['first']))
        if s['final']!=path[-1]['sha'] or s['best']!=path[-1]['score']:
            raise ValueError('Incorrect sweep endpoint')
        out.append(dict(path=path,count=s['trials'],slots=s['slots']))
    a,b=out[:2]
    if a['path'][0]!=b['path'][0] or a['count']!=b['count']:
        raise ValueError('Unmatched sweeps')
    return out

def order_study(db):
    sweeps=order_sweeps()
    for line in sweeps:
        for v in line['path']:
            if not db.execute("SELECT 1 FROM programs WHERE sha=? AND score=?",(v['sha'],v['score'])).fetchone():
                return []
    return sweeps

POLICIES=('plain_uniform','plain_cost','rotated_uniform','rotated_cost')


def paired_results(db,focus=False):
    """Include only complete groups whose parents match the frozen cohort."""
    meta=json.loads((A.HERE/'lab'/('map-cohort.json' if focus else 'cohort.json')).read_bytes())
    lane='rust_map_controls' if focus else 'rust_controls'
    methods=('rotated_uniform','rotated_cost','rotated_shared','rotated_capture') if focus else POLICIES
    rotation='hot' if focus else 'rotate'
    slots={}
    for r in db.execute("""SELECT a.note,a.parent,a.child,p.score FROM attempts a
                 JOIN programs p ON p.sha=a.child
                 WHERE a.lane=? AND a.note GLOB 'Group *' ORDER BY a.seq""",(lane,)):
        m=re.match(r"Group (\d+) • ([^.]+)\.",r['note'])
        if not m:continue
        idx=int(m[1])-1
        if not 0<=idx<len(meta['cases'])*meta['repeat']:continue
        slots.setdefault(idx,{}).setdefault(m[2],r)
    result=[]
    for i,group in sorted(slots.items()):
        src=meta['cases'][i//meta['repeat']]
        if rotation not in group or group[rotation]['parent']!=src['parent']:continue
        answers=[]
        for policy in methods:
            path=[group.get(policy.split('_')[0]+' joint'),group.get(policy+' pass 1'),group.get(policy+' pass 2')]
            key=src['parent'] if policy.startswith('plain') else group[rotation]['child']
            for step in path:
                if not step or step['parent']!=key:break
                key=step['child']
            else:
                answers.append([step['score'],key])
        if len(answers)==len(methods):
            root=group['rotated joint'] if focus else None
            result.append(dict(group=i+1,cost=root['score'] if root else src['cost'],
               parent=root['child'] if root else src['parent'],seed=meta['seed']+i*meta['step'],answers=answers))
    return result


@lru_cache(maxsize=1)
def priority():
    """Both batches use the 116 parents drawn in the original run."""
    batches=[]
    for suffix,count,seed,step in (("first",116,84450326,9517),("fresh",232,621145201,17747)):
        path=A.HERE/"lab"/f"priority-{suffix}.jsonl"
        if not path.is_file():
            return []
        rows=[json.loads(line) for line in path.read_text().splitlines()]
        if len(rows)!=count:
            raise ValueError("Incomplete priority comparison")
        for i,row in enumerate(rows):
            if (row["seed"]!=seed+i*step or row["size"]!=310
                or [x["arm"] for x in row["arms"]]!=["pressure","flat","opposite"]):
                raise ValueError("Incorrect matched seeds")
            if batches and batches[0][i%116]["parent"]!=row["parent"]:
                raise ValueError("Unmatched parent")
            a,b,c=row["arms"]
            if (a["sha"]!=row["expected"] or a["score"]!=row["end"]
                or not all(0<x["passes"]<=14 and x["windows"]<=x["passes"]*130
                           and x["score"]<=row["cost"] for x in row["arms"])):
                raise ValueError("Invalid repair result or budget")
            def settings(arm):
                m=re.fullmatch(r"(\d+)-(\d+) --boost (\d+) --beam (\d+)",arm["region"])
                if not m:
                    raise ValueError("Missing repair region")
                return tuple(map(int,m.groups()))
            lo,hi,boost,beam=settings(a)
            if (lo+hi!=2*1363 or boost<=1 or settings(b)!=(lo,hi,1,beam)
                or settings(c)!=(lo+2048,hi+2048,boost,beam)):
                raise ValueError("Inconsistent intervention")
        batches.append(rows)
    return batches


def check(programs,attempts):
    """Check all submitted parent-child pairs when this study is in the ledger."""
    from . import walksets, parent_study
    parent_study.check(programs,attempts)
    walksets.check(programs,attempts)
    check_grid(programs,attempts)
    transfer_matrix()
    for item in conflict()["programs"]:
        key=item["sha"]
        if key and key in programs and programs[key]["score"]!=item["score"]:
            raise ValueError("Inconsistent conflict example")
    if timing_report:=native_speed():
        for r in timing_report['cases']:
            if r["parent"] in programs and programs[r["parent"]]["score"]!=r["cost"]:
                raise ValueError("Mismatched timing parent")
    comparison=scaling()
    if comparison['parent'] in programs and programs[comparison['parent']]['score']!=comparison['score']:
        raise ValueError("Inconsistent scheduling parent")
    pairs={(r['parent'],r['child']) for r in attempts if r['child']}
    receipts={r["seq"]:(r["parent"],r["child"]) for r in attempts if r["lane"]=="rust_pair_cases"}
    if receipts:
        last=max((r["seq"] for r in attempts),default=0)
        for trials in movement_replays():
            for r in trials:
                for step in r["rows"]:
                    seq=step["seq"]
                    if (seq<=last and (receipts.get(seq)!=(step["parent"],step["sha"])
                        or programs[step["sha"]]["score"]!=step["score"])):
                        raise ValueError("Follow-up receipt mismatch")
    for cases in priority():
        for r in cases:
            if r["parent"] in programs:
                if programs[r["parent"]]["score"]!=r["cost"]:
                    raise ValueError("Priority cost mismatch")
                for arm in r["arms"]:
                    if arm["sha"] in programs and (programs[arm["sha"]]["score"]!=arm["score"]
                            or (r["parent"],arm["sha"]) not in pairs):
                        raise ValueError("Priority comparison and ledger disagree")
    for row in [*tight_cases(),*clock_cases(),*transfer_cases(),*movement_cases()]:
        for key,cost in ((row['parent'],row['score']),(row['child'],row['best'])):
            if key in programs and programs[key]["score"]!=cost:
                raise ValueError("Inconsistent scheduling study score")
    for row in timing_pairs():
        k,v=row["parent"],row["child"]
        if k in programs and v in programs:
            if k!=v and (k,v) not in pairs:
                raise ValueError("Missing paired run receipt")
            if programs[k]["score"]!=row["score"] or programs[v]["score"]!=row["best"]:
                raise ValueError("Paired run and ledger disagree")
    for row in timing():
        k,v=row["parent"],row["child"]
        if k in programs and v in programs:
            if k!=v and (k,v) not in pairs:
                raise ValueError("Missing tree solver receipt")
            if programs[k]["costs"]!=row["before"] or programs[v]["costs"]!=row["after"]:
                raise ValueError("Tree solver result and ledger disagree")
    expected=trajectories()[1]
    for r in attempts:
        if r["seq"] in expected:
            parent,child,cost,lane=expected[r["seq"]]
            if ((r["parent"],r["child"],r["lane"])!=(parent,child,lane) or
                programs[child]["score"]!=cost):
                raise ValueError(f"Layout trial and ledger disagree at receipt {r['seq']}")
    for design in layouts()["cases"]:
        steps=design["path"]
        if steps[-1][0] in programs and steps[0][0] in programs and all(k in programs for k,_ in steps):
            if any(programs[k]['score']!=cost for k,cost in steps):
                raise ValueError("Inconsistent layout cost")
            if any((a[0],b[0]) not in pairs for a,b in zip(steps,steps[1:])):
                raise ValueError("Missing layout receipt")
    for sweep in order_sweeps():
        path=sweep['path']
        if path[-1]['sha'] in programs:
            for step in path:
                assert step['score']==programs[step['sha']]['score']
            for a,b in zip(path,path[1:]):
                assert (a['sha'],b['sha']) in pairs
    study=witness()
    if study['chain'][-1]['sha'] in programs:
        parent=study['parent']
        assert study["subsets"]==[False]*15+[True]
        assert study["direct"] is False
        assert (parent,study["repeat"]["sha"]) in pairs
        assert programs[study["repeat"]["sha"]]["score"]==study["score"]
        assert (parent,study["control"]["sha"]) in pairs
        for i,event in enumerate(study['chain']):
            assert (parent,event['sha']) in pairs
            assert programs[event['sha']]['score']==event['score']
            assert programs[parent]['score']-event['score']==event['gain']==int(i==4)
            parent=event['sha']
    series=list(panel_series())
    if not all(b['steps'][-1]['sha'] in programs for n,b in series):
        return
    for name,branch in series:
        for step in branch['steps']:
            if (step['parent'],step['sha']) not in pairs:raise ValueError('Missing panel evaluation')
            if programs[step['sha']]['score']!=step['score']:raise ValueError('Mislabeled panel trial')


@lru_cache(maxsize=1)
def timing():
    path=A.HERE/"packing/timing/cases.json"
    if not path.is_file():
        return []
    rows=json.loads(path.read_bytes())
    for item in rows:
        if sum(item["before"].values())!=item["score"] or sum(item["after"].values())!=item["best"]:
            raise ValueError("Timing charges disagree with the program score")
        if not re.fullmatch(r"[a-f0-9]{64}",item["proof"]):
            raise ValueError("Invalid timing proof reference")
    return rows


@lru_cache(maxsize=1)
def timing_pairs():
    path=A.HERE/"packing/pairs/cases.json"
    if not path.is_file():
        return []
    rows=json.loads(path.read_bytes())
    for item in rows:
        bound=math.ceil(Fraction(item["lower"]))
        if (bound!=item["ceiling"] or not bound<=item["best"]<=item["score"]
            or not 0<=item["used"]<=item["sites"]<=item["tested"]
            or not all(re.fullmatch(r"[a-f0-9]{64}",item[k]) for k in ("parent","child","center","proof"))):
            raise ValueError("Inconsistent timing pair")
    if len(rows)%2:
        raise ValueError("Missing paired control")
    for a,b in zip(rows[::2],rows[1::2]):
        if not (a["seed"] is None and b["seed"] is not None
                and all(a[k]==b[k] for k in ("score","parent","center","tested","sites"))):
            raise ValueError("Mismatched copy placement trials")
    return rows

@lru_cache(maxsize=1)
def tight_cases():
    path=A.HERE/"orders/proofs/cases.json"
    if not path.is_file():
        return []
    rows=json.loads(path.read_bytes())
    for r in rows:
        possible="witness" in r
        r.setdefault("child",r.get("witness",r["parent"]))
        r.setdefault("minimum",r["best"])
        r.setdefault("bound",str(r["goal"]))
        fields=["parent","child","proof"]+(["witness"] if possible else ["lrat","pruned"])
        if (not all(re.fullmatch(r"[a-f0-9]{64}",r[k]) for k in fields)
                or not r["score"]>=r["best"]>=r["minimum"]==r["goal"]+int(not possible)
                or not Fraction(r["bound"])<=r["goal"]
                or possible and r["witness"]!=r["child"]
                or r["sites"]<0):
            raise ValueError("Incorrect tight bound")
        if not possible:
            for part in ("lrat_check","pruned_check"):
                a=r[part]
                if not (0<a["added"]<=a["steps"] and 0<a["sources"]<=a["clauses"] and
                     (part!="lrat_check" or a["removed"]==0)):
                    raise ValueError("Invalid LRAT counters")
    return rows

@lru_cache(maxsize=1)
def clock_cases():
    path=A.HERE/"packing/clock/cases.json"
    if not path.is_file():
        return []
    rows=json.loads(path.read_bytes())
    for item in rows:
        bound=Fraction(item["lower"])
        if (not Fraction(item["interval"])<=bound<=item["best"]<=item["score"]
                or math.ceil(bound)!=item["ceiling"]
                or not all(re.fullmatch(r"[a-f0-9]{64}",item[k]) for k in ("parent","child","proof"))
                or not 1<=item["depth"]<=16 or not item["sites"]>0):
            raise ValueError("Invalid execution time evidence")
        if "kind" in item and not (item["selected"]==len(item["ranks"])<=item["positive"]<=item["tested"]
            and item["top"] in item["ranks"] and all(0<=v<=4096 for v in item["ranks"])):
            raise ValueError("Invalid timing probe")
        if "crossing" in item:
            case=item["crossing"]
            if not any(r["proof"]==case["proof"] and r["parent"]==item["parent"] and
                "lrat" in r and r["minimum"]==item["best"] for r in tight_cases()):
                raise ValueError("Missing equivalent copy test")
    return rows


@lru_cache(maxsize=1)
def movement_replays():
    return [json.loads((A.HERE/f"lab/movement-{n}.json").read_bytes()) for n in range(4)]


def movement_followups(cases):
    """Match fixed seeds, solver budgets and stage order across all four starts."""
    common = None
    seen = set()
    for case,trials in zip(cases,movement_replays(),strict=True):
        if len(trials)!=116:
            raise ValueError("Incomplete paired follow-up")
        schedule=[]
        counts={}
        for i,r in enumerate(trials):
            steps=r["rows"]
            if (r["parent"]!=case["child"] or r["cost"]!=case["best"] or r["arm"]!="staged"
                or r["seed"]!=461239+i*9517 or len(steps) not in (2,3)):
                raise ValueError("Incorrect follow-up start")
            arm=steps[0]["params"]
            repair=steps[1]["params"]
            if (arm!=dict(arm="staged",loss=0,seed=r["seed"],size=295)
                or repair!=dict(budget=8000,focus="shared",seed=repair["seed"],starts=77,width=repair["width"])
                or not 17<=repair["width"]<=24
                or len(steps)>2 and steps[2]["params"]!=dict(arm="flow",seed=r["seed"],width=2)):
                raise ValueError("Incorrect paired repair settings")
            schedule.append((arm,repair))
            parent,score=r["parent"],r["cost"]
            for row in steps:
                if (row["parent"]!=parent or row["before"]!=score or row["score"]>score
                    or row["seq"] in seen or not re.fullmatch(r"[a-f0-9]{64}",row["sha"])):
                    raise ValueError("Invalid follow-up trajectory")
                seen.add(row["seq"])
                parent,score=row["sha"],row["score"]
            if r["child"]!=parent or r["end"]!=score:
                raise ValueError("Incorrect follow-up result")
            counts[score]=counts.get(score,0)+1
        if common is not None and schedule!=common:
            raise ValueError("Unmatched follow-up budgets")
        common=schedule
        case["follow"]=dict(runs=len(trials),scores=sorted(counts.items()))

@lru_cache(maxsize=1)
def movement_cases():
    path=A.HERE/"packing/movement/cases.json"
    if not path.is_file():
        return []
    from .movement import summarize
    data=summarize(json.loads(path.read_bytes()))
    if not all(re.fullmatch(r"[a-f0-9]{64}",item[k]) for item in data for k in ("parent","child","proof")):
        raise ValueError("Invalid movement study digest")
    movement_followups(data[3:7])
    return data

@lru_cache(maxsize=1)
def transfer_cases():
    path=A.HERE/"packing/transfers/cases.json"
    if not path.is_file():
        return []
    rows=json.loads(path.read_bytes())
    for item in rows:
        bound=Fraction(item["lower"])
        if (not bound<=item["best"]<=item["score"] or math.ceil(bound)!=item["ceiling"]
            or not all(re.fullmatch(r"[a-f0-9]{64}",item[k]) for k in ("parent","child","proof"))
            or item["scope"] not in ("raw","sums","both")
            or sum(item["delta"].values())!=item["best"]-item["score"]
            or len(item["moves"])!=item["counts"][1]):
            raise ValueError("Invalid transfer study")
        for move in item["moves"]:
            if not (0<=move["output"]<256 and 1<=move["terms"]<=16 and 1<=move["rank"]<=4096
                and 1<=move["source"]<64 and 1<=move["dest"]<64):
                raise ValueError("Invalid transfer at a reduction")
    return rows

@lru_cache(maxsize=1)
def transfer_matrix():
    """Only compare extra sites when their ordered lists are identical."""
    import gzip
    from hashlib import sha256
    base=next((x for x in timing() if x["name"]=="trees-62036"),None)
    prev=next((x for x in transfer_cases() if x["name"]=="seed-sums"),None)
    both=next((x for x in transfer_cases() if x["name"]=="sites-62036"),None)
    fixed=next((x for x in tight_cases() if x["score"]==62036 and x["goal"]==62000),None)
    if not all((base,prev,both,fixed)):
        return None
    data=[base,prev,fixed,both]
    if (len({x["parent"] for x in data})!=1 or base["sites"] or fixed["sites"]!=both["sites"]
        or base["best"]!=math.ceil(Fraction(base["lower"])) or fixed["minimum"]!=fixed["best"]
        or any(x["scope"]!="sums" or x["owners"] or x["best"]!=x["ceiling"]
               or x["forks"] or x["input_paths"] for x in (prev,both))):
        raise ValueError("Incorrect joint placement comparison")
    def read(record,folder):
        raw=gzip.decompress((A.HERE/folder/(record["proof"]+".json.gz")).read_bytes())
        if sha256(raw).hexdigest()!=record["proof"]:
            raise ValueError("Changed joint placement proof")
        return json.loads(raw)
    plain,relay,extra,joint=(read(r,d) for r,d in zip(data,("packing/timing","packing/transfers","orders/proofs","packing/transfers"),strict=True))
    for obj in (plain,relay,extra,joint):
        tree=obj["input_trees"]
        if (obj["ir_sha256"]!=base["parent"] or tree["first"]!=0 or tree["count"]!=512
            or not obj["allows_sums"] or "addition_timing" in obj):
            raise ValueError("Different input tree or output coverage")
    choices=joint["relay_paths"]["sites"]
    if (plain["input_trees"].get("sites") or relay["relay_paths"].get("sites") or
        "motion" in relay["relay_paths"] or "motion" in joint["relay_paths"] or
        "relay_paths" in plain or "relay_paths" in extra or
        extra["input_trees"]["sites"]!=choices or len(choices)!=both["sites"]):
        raise ValueError("Different positions in the input-copy comparison")
    return dict(parent=base["parent"],score=base["score"],sites=len(choices),
                cells=[dict(child=x["child"],score=x["best"],proof=x["proof"]) for x in data])


def lrat_path(digest):
    if any(digest in (row.get("lrat"),row.get("pruned")) for row in tight_cases()):
        return A.HERE/"orders/proofs"/(digest+".lrat.gz")
    return None

@lru_cache(maxsize=12)
def coverage(filename="cases.json"):
    path=A.HERE/"packing/cover"/filename
    if not path.is_file():
        return None
    from .cover_study import validate
    data=validate(json.loads(path.read_bytes()))
    tables=data.pop("tables")
    prices=[row["proof"] for row in tables]
    if not all(re.fullmatch(r"[a-f0-9]{64}",s) for s in [data["center"],*prices]):
        raise ValueError("Invalid coverage proof digest")
    first=tables[0]
    return dict(data,proofs=prices,initial=str(Fraction(min(c for c in first["cost"] if c is not None),first["unit"])))

def coverages():
    from .cover_study import SCOPES
    order=sorted(SCOPES.values(),key=lambda scope:(scope.score,-scope.length))
    return [r for scope in order if (r:=coverage(scope.filename))]

def study_path(digest):
    for cover in coverages():
        if cover and (digest==cover["center"] or digest in cover["proofs"]):
            return A.HERE/"packing/cover"/(digest+".json.gz")
    if any(row["proof"]==digest for row in tight_cases()):
        return A.HERE/"orders/proofs"/(digest+".json.gz")
    for folder,rows in [("timing",timing()),("pairs",timing_pairs()),("clock",clock_cases()),("transfers",transfer_cases()),("movement",movement_cases())]:
        if any(row["proof"]==digest for row in rows):
            return A.HERE/"packing"/folder/(digest+".json.gz")
    return None

@lru_cache(maxsize=1)
def conflict():
    """Only serve the checked example and its explicitly provisional trace."""
    from hashlib import sha256
    folder=A.HERE/"packing"
    data=json.loads((folder/"conflict.json").read_bytes())
    rows=data["programs"]
    if (len(rows)!=4 or data["source"]!=sha256((folder/"starts/92dbbedb.relaxed.json").read_bytes()).hexdigest()
        or data["positions"]!=[0,0,7,9] or [item["score"] for item in rows]!=[61567,61566,61566,61565]):
        raise ValueError("Unexpected serialization study")
    for pos,item in enumerate(rows):
        if (sum(item["cost"])!=item["score"] or len(item["cost"])!=4
            or (item["sha"] is None)!=(pos==1)
            or (pos!=1 and not re.fullmatch(r"[a-f0-9]{64}",item["sha"]))
            or [e["step"] for e in item["trace"]]!=list(range(data["start"],data["end"]+1))):
            raise ValueError("Invalid serialization timeline")
        bad=[[e["step"]-1,z] for e in item["trace"]
             for z,count in zip((1,17),e["slots"],strict=True) if count>2*z-1]
        if bad!=item["conflicts"] or bad!=([[data["step"]-1,1]] if pos==1 else []):
            raise ValueError("Incorrect storage violation")
    return data


@lru_cache(maxsize=1)
def swap_study():
    """Frozen counts from the Rust comparison of nearby arithmetic slots."""
    data=json.loads((A.HERE/"packing"/"slots.json").read_bytes())
    t=data["target"]
    for row in (data["parent"],data["after"]):
        if (not re.fullmatch(r"[a-f0-9]{64}",row["sha"]) or sum(row["reads"])!=row["score"]):
            raise ValueError("Mixed swap costs")
    if len(data["groups"])!=4 or any(len(group)!=3 or any(len(line)!=3 or
            any(type(n)is not int or n<0 for n in line) for line in group) for group in data["groups"]):
        raise ValueError("Mixed swap groups")
    if data["tested"]!=sum(sum(line) for group in data["groups"] for line in group):
        raise ValueError("Mixed swap totals")
    if (t["rank"]!=1 or t["input"]+t["sum"]!=t["ticks"] or t["ticks"]>=0 or data["unit"]<=0 or
            data["parent"]["score"]!=data["after"]["score"] or
            t["labels"]!=[[225,10],[228,16]] or t["arithmetic"]!=[3440,3441]):
        raise ValueError("Mixed swap result")
    return data

@lru_cache(maxsize=1)
def group_plan():
    data = json.loads((A.HERE/"packing"/"group-plan.json").read_bytes())
    parent = swap_study()["parent"]["sha"]
    width = data["width"]
    groups = data["groups"]
    if (width != 16 or data["distance"] != 4 or data["sha"] != parent
        or data["unit"] != swap_study()["unit"]
        or sum(r[1] for r in groups) != 3431
        or len({r[0] for r in groups}) != len(groups)
        or any(offset % width or not 0 <= offset < 7936 or n <= 0 or delta >= 0
               for offset, n, delta in groups)):
        raise ValueError("Swap group plan")
    return data


@lru_cache(maxsize=2)
def group_report(file, stamp):
    plan = group_plan()
    groups = [list(row) for row in plan["groups"]]
    if file.stat().st_size > 2_000_000:
        raise ValueError("Large group report")
    for line in file.read_bytes().splitlines(keepends=True):
        if not line.endswith(b"\n"):
            continue
        r = json.loads(line)
        i = r["trial"]
        if not 0 <= i < len(groups):
            raise ValueError("Group index")
        group = groups[i]
        if (len(group) != 3 or r["sha"] != plan["sha"] or r["width"] != plan["width"]
            or r["radius"] != 2 or not r["screen"] or group[:2] != [r["offset"], r["exchanges"]]):
            raise ValueError("Mismatched exchange results")
        screen = r.get("screen_estimate")
        if "failed" in r:
            group.extend([3, None, 0])
        else:
            estimate = screen if screen is not None else r["estimate"]
            if (not math.isfinite(estimate) or r["rounds"] <= 0
                or (screen is not None and (estimate >= .95 or r["estimate"] is not None
                                             or r["assignment"] is not None))):
                raise ValueError("Invalid group result")
            status = 1 if screen is not None else 2
            group.extend([status, round(estimate, 5), r["rounds"]])
            if "branches" in r:
                a, b = r["branches"]
                (slot, weight), = r["exchange_weights"]
                if (screen is not None or len(slot) != 2 or not 0 < weight < 1
                    or a["case"] != -b["case"] or not 1 <= a["case"] <= group[1]
                    or not all(0 < arm["charge"] <= 1000 and math.isfinite(arm["screen_estimate"])
                               and arm["screen_estimate"] < .95 for arm in (a, b))):
                    raise ValueError("Invalid pair branches")
                group.append([slot, round(weight, 5), a["screen_estimate"], b["screen_estimate"]])
            elif "original" in r:
                if not r["seeded"] or not r["original"]["limit"] > 0:
                    raise ValueError("Invalid retry")
                group.append(True)
    return dict(width=plan["width"], unit=plan["unit"], groups=groups)


def local_swaps():
    for path in (A.HERE/"packing"/"nearby.jsonl", A.WORK/"batch-near-all.stdout"):
        if path.is_file():
            try:
                return group_report(path, path.stat().st_mtime_ns)
            except (OSError, ValueError, KeyError, TypeError):
                continue
    return None


@lru_cache(maxsize=2)
def rotation_plan(tag):
    data=json.loads((A.HERE/"packing"/"rotations"/(tag+".json")).read_bytes())
    totals={"triples4":(4,35903,17449,9456), "outer8":(8,103199,25446,10626)}
    rows=data["groups"]
    top, slots, delta, labels, ranks=data["top"]
    if (tuple(data[k] for k in ("distance","tested","cheaper","tied")) != totals[tag]
        or data["sha"] != swap_study()["parent"]["sha"] or data["unit"] != swap_study()["unit"]
        or data["width"] != 4 or sum(r[1] for r in rows) != data["cheaper"]
        or len({r[0] for r in rows}) != len(rows)
        or any(start%4 or not 0<=start<7936 or n<=0 or price>=0 for start,n,price in rows)
        or rows[0][2]!=top or sum(delta)!=top or not rows[0][0]<ranks[0]<=rows[0][0]+4
        or any(len(set(seq))!=3 or len(seq)!=3 for seq in (slots,labels,ranks))
        or min(ranks)!=ranks[0] or max(ranks)>7936 or not all(0<=c<4352 for c in labels)):
        raise ValueError("Invalid rotation plan")
    return data


@lru_cache(maxsize=6)
def rotation_progress(tag, files):
    """Summarize complete Rust receipts. A capped group needs further work."""
    plan=rotation_plan(tag)
    seen=set()
    split=set()
    parts={}
    rechecked=set()
    rounds=0
    for path,modified,size in files:
        if size>4_000_000:
            raise ValueError("Large rotation report")
        for line in path.read_bytes().splitlines(keepends=True):
            if not line.endswith(b"\n"):
                continue
            row=json.loads(line)
            i=row["trial"]
            if type(i) is not int or not 0<=i<len(plan["groups"]):
                raise ValueError("Unknown group")
            start,n,_=plan["groups"][i]
            if (row["sha"]!=plan["sha"] or row["width"]!=4 or row["radius"]!=2
                or row.get("rotation") is not True or row["screen"] is not True
                or row["offset"]!=start or row["exchanges"]!=n):
                raise ValueError("Mismatched rotation")
            early=row.get("screen_estimate")
            value=row.get("estimate")
            if "failed" not in row:
                if ((early is None)==(value is None)
                    or (early is not None and not early<0.95)
                    or not math.isfinite(early if value is None else value)
                    or type(row["rounds"]) is not int or row["rounds"]<=0):
                    raise ValueError("Missing pricing result")
                rounds+=row["rounds"]
            unresolved="failed" in row or (value is not None and value>=.99999)
            if "first" in row:
                k=row["first"]
                if not 1<=k<=n or (i,k) in rechecked or not 1<=row["active"]<=n:
                    raise ValueError("Invalid rotation case")
                rechecked.add((i,k))
                if not unresolved:
                    parts[i]=parts.get(i,0)+1
            else:
                if i in seen:
                    raise ValueError("Duplicate group")
                seen.add(i)
                if unresolved:
                    split.add(i)
    sizes=[row[1] for row in plan["groups"]]
    done=sum(sizes[i] for i in seen if i not in split or parts.get(i,0)==sizes[i])
    return dict({k:v for k,v in plan.items() if k not in ("groups","sha")},
                groups=len(sizes), checked=len(seen), resolved=done, rounds=rounds,
                split=len(split), cases=len(rechecked))


def rotations():
    records=[]
    for tag in ("triples4","outer8"):
        folder=A.HERE/"packing"/"rotations"
        saved=folder/(tag+".jsonl")
        if saved.is_file():
            files=[saved]
        elif tag=="triples4":
            files=[A.WORK/f"batch-rot-{part}.stdout" for part in ("short","mid","tail")]
            files.extend(A.WORK/f"batch-parts-{case}.stdout" for case in ("0","225"))
            files.extend(A.WORK.glob("batch-parts-wave*.stdout"))
        else:
            files=list(A.WORK.glob("batch-rot-outer*.stdout"))
            files.extend(A.WORK.glob("batch-parts-wide-wave*.stdout"))
        try:
            stamps=tuple((p,st.st_mtime_ns,st.st_size) for p in sorted(files)
                         if p.is_file() and (st:=p.stat()))
            records.append(rotation_progress(tag,stamps))
        except (OSError,ValueError,TypeError,KeyError):
            continue
    return records


def validate_adjacent(report,doc,same):
    """Check that the two sides of one Rust audit agree before displaying it."""
    for name in ("sha","prices","score","unit","same","radius","open"):
        if report[name]!=doc[name]:
            raise ValueError("Mismatched adjacent receipts")
    if (report["same"] is not same or report["unit"]<=0 or report["score"]<=0 or
            not re.fullmatch("[a-f0-9]{64}",report["prices"])):
        raise ValueError("Invalid adjacent audit")
    target=(report["score"]-1)*report["unit"]
    if not target<report["base"]<=target+report["unit"]:
        raise ValueError("Invalid parent price")
    span=report.get("distance",[1,1])
    if span not in ([1,1],[2,4],[5,16]) or span!=doc.get("distance",[1,1]):
        raise ValueError("Invalid pair distance")
    first,last=span
    by_rank={}
    for pos,values in report["bounds"]:
        r,s=(pos,pos+1) if type(pos) is int else pos
        rank=(r,s)
        if (type(r) is not int or type(s) is not int or rank in by_rank
            or not 1<=r<s<=7936 or not first<=s-r<=last or len(values)!=4
            or not all(type(v) is int for v in values) or values!=sorted(values)
            or values[0]>=report["base"]):
            raise ValueError("Invalid bound progression")
        by_rank[rank]=values
    counts=[sum(row[i]<=target for row in by_rank.values()) for i in range(4)]
    if (report["neighbors"]!=report["illegal"]+report["unchanged"]+report["legal"]
        or report["closed"]+len(report["open"])!=report["legal"]
        or report["cheaper"]!=len(by_rank) or report["cheaper"]>report["legal"]
        or counts!=[report["eligible"],report["placed"],report["expanded"],len(report["open"])]
        or report["open"]!=[list(r) for r,row in by_rank.items() if row[-1]<=target]
        or report["floor"]!=min([report["base"]]+[row[-1] for row in by_rank.values() if row[-1]>target])):
        raise ValueError("Incorrect adjacent coverage")
    required={r:row[-1] for r,row in by_rank.items() if row[2]<=target<row[3]}
    if report["revised"]!=len(required) or len(doc["witnesses"])!=len(required):
        raise ValueError("Missing updated prices")
    for item in doc["witnesses"]:
        r,s=item["case"]["ranks"]
        if required.pop((r,s),None)!=item["best"] or not item["delta"]:
            raise ValueError("Invalid price reference")
    return report

@lru_cache(maxsize=8)
def adjacent_audit(tag,revision):
    if not re.fullmatch("(cross|within)(4|16)?",tag):
        raise ValueError("Unknown group")
    folder=A.HERE/"packing"/"adjacent"
    data=(folder/(tag+".report.json")).read_bytes()
    costs=(folder/(tag+".json")).read_bytes()
    row=validate_adjacent(json.loads(data),json.loads(costs),tag.startswith("within"))
    span=[5,16] if tag.endswith("16") else [2,4] if tag.endswith("4") else [1,1]
    if row.get("distance",[1,1])!=span:
        raise ValueError("Unexpected distance")
    return row,data,costs

def adjacent_data(tag):
    folder=A.HERE/"packing"/"adjacent"
    stamp=tuple((folder/(tag+suffix)).stat().st_mtime_ns for suffix in (".report.json",".json"))
    return adjacent_audit(tag,stamp)

def adjacent_overview(parent):
    rows=[]
    for suffix in ("","4","16"):
        try:
            group=[]
            for prefix in ("cross","within"):
                tag=prefix+suffix
                result=adjacent_data(tag)[0]
                if result["sha"]==parent["sha"] and result["score"]==parent["score"]:
                    group.append(dict({k:v for k,v in result.items() if k!="bounds"},tag=tag))
            lo,hi=group[0].get("distance",[1,1])
            if len(group)!=2 or sum(r["neighbors"] for r in group)!=sum(7936-n for n in range(lo,hi+1)):
                break
            rows.extend(group)
        except (OSError,ValueError,TypeError,KeyError,IndexError):
            break
    return rows

def visible_swap(db):
    data=swap_study()
    for item in (data["parent"],data["after"]):
        if not db.execute("SELECT 1 FROM programs WHERE sha=? AND score=?",
                           (item["sha"],item["score"])).fetchone():
            return None
    windows=window_study.overview(data["parent"])
    return dict(data, local=local_swaps(), rotations=rotations(), adjacent=adjacent_overview(data["parent"]),
                windows=windows, window_search=window_study.progress(data["parent"],5 if windows else 4) if len(windows)<3 else None)

def checked_conflict(db):
    data=conflict()
    for item in data["programs"]:
        if item["sha"] and not db.execute("SELECT 1 FROM programs WHERE sha=? AND score=?",
                                          (item["sha"],item["score"])).fetchone():
            return None
    return data

def available(db):
    series=[]
    for name,branch in panel_series():
        steps=branch['steps'][6::7]
        rows=[]
        for step in steps:
            r=db.execute('SELECT sha,score FROM programs WHERE sha=?',(step['sha'],)).fetchone()
            if r and r['score']==step['score']:rows.append(dict(r))
        if len(rows)==3:series.append(rows)
    routes=[]
    for name,prefix in [('Start',ROUTE_PARENT),*ROUTES]:
        r=db.execute('SELECT sha,score FROM programs WHERE sha GLOB ?',(prefix+'*',)).fetchone()
        if r:routes.append(dict(label=name,sha=r['sha'],score=r['score']))
    study=witness()
    if not all(db.execute('SELECT 1 FROM programs WHERE sha=? AND score=?',(x['sha'],x['score'])).fetchone()
               for x in [*study['chain'],study['repeat'],study['control']]):
        study=None
    prices=[s for s in timing() if all(db.execute("SELECT 1 FROM programs WHERE sha=? AND score=?",(s[k],s[c])).fetchone()
            for k,c in [("parent","score"),("child","best")])]
    copy_pairs=timing_pairs()
    if not all(db.execute("SELECT 1 FROM programs WHERE sha=? AND score=?",(s[k],s[c])).fetchone()
            for s in copy_pairs for k,c in [("parent","score"),("child","best")]):
        copy_pairs=[]
    tight=[x for x in tight_cases() if all(db.execute(
        "SELECT 1 FROM programs WHERE sha=? AND score=?",(x[k],x[c])).fetchone()
        for k,c in [("parent","score"),("child","best")])]
    clocks=[x for x in clock_cases() if all(db.execute(
        "SELECT 1 FROM programs WHERE sha=? AND score=?",(x[k],x[c])).fetchone()
        for k,c in [("parent","score"),("child","best")]) and
        ("crossing" not in x or any(r["proof"]==x["crossing"]["proof"] for r in tight))]
    transfers=[x for x in transfer_cases() if all(db.execute(
        "SELECT 1 FROM programs WHERE sha=? AND score=?",(x[k],x[c])).fetchone()
        for k,c in [("parent","score"),("child","best")])]
    movement=movement_cases()
    if any(not db.execute("SELECT 1 FROM programs WHERE sha=? AND score=?",
                           (x[k],x[c])).fetchone()
            for x in movement for k,c in [("parent","score"),("child","best")]):
        movement=[]
    if movement:
        # Don't mix replay results from later searches into older snapshots.
        n=db.execute("SELECT COUNT(*) FROM attempts WHERE lane='rust_pair_cases'").fetchone()[0]
        if n<sum(len(r['rows']) for batch in movement_replays() for r in batch):
            movement=[{k:v for k,v in x.items() if k!='follow'} for x in movement]
    covered=[r for r in coverages() if db.execute(
        "SELECT 1 FROM programs WHERE sha=? AND score=?",(r["parent"],r["score"])).fetchone()]
    grid=transfer_matrix()
    files={x["proof"] for group in (transfers,prices,tight) for x in group}
    if grid and any(x["proof"] not in files for x in grid["cells"]):
        grid=None
    return dict(swaps=visible_swap(db),conflict=checked_conflict(db),order_grid=confirmed_grid(db),placement_grid=grid,coverages=covered,movement=movement,transfers=transfers,clocks=clocks,tight=tight,copy_pairs=copy_pairs,timing=prices,series=series if len(series)==3 else [],routes=routes if len(routes)==1+len(ROUTES) else [],witness=study,policies=paired_results(db),sweeps=order_study(db),focus=paired_results(db,True))

@lru_cache(maxsize=1)
def layouts():
    """Merge longer reruns with the three-pass prefix they verified."""
    data={}
    common=None
    for line in (A.HERE/'lab/blueprints.jsonl').read_text().splitlines():
        case=json.loads(line)
        number=case['case']
        series=case['series']
        group=series[:-1]+dict(A='A',B='A',C='C',D='C')[series[-1]]
        rows=case['rows']
        long=series[-1] in 'BD'
        if len(rows)!=(19 if long else 4) or case["moves"]!=2048:
            raise ValueError('Incorrect layout search lengths')
        if long and case['starts']!=502:
            raise ValueError('Incorrect deeper repair budget')
        if rows[0]['score']!=case['before'] or rows[-1]['score']!=case['end']:
            raise ValueError('Incorrect construction endpoints')
        protocol=[(row.get('pass'),row.get('seed')) for row in rows]
        if common and common[:min(len(protocol),len(common))]!=protocol[:min(len(protocol),len(common))]:
            raise ValueError('Inconsistent comparison budget')
        if not common or len(protocol)>len(common):
            common=protocol
        if any(a["score"]<b["score"] for a,b in zip(rows,rows[1:])):
            raise ValueError("Unexpected uphill pass in layout comparison")
        key=(group,number)
        route=[(r["sha"],r["score"]) for r in rows]
        record=dict(group=group,number=number,design=case["design"],path=route)
        if long:
            old=data[key]
            if old['path']!=route[:4] or old['design']!=record["design"]:
                raise ValueError("Long run diverged from screening pass")
        elif key in data:
            raise ValueError("Repeated layout number")
        data[key]=record
    if len(data)!=770 or sum(len(s["path"])>4 for s in data.values())!=25:
        raise ValueError("Incomplete layout study")
    return dict(passes=[p[0] for p in common],cases=list(data.values()))

@lru_cache(maxsize=1)
def trajectories(revision=None):
    """Check descent from each layout, caching by the paired file revision."""
    paths={7:[],8:[]}
    known={n:{} for n in paths}
    elapsed={n:0. for n in paths}
    receipts={}
    phases=[]
    index=0
    catalog={c['number']:c for c in layouts()['cases'] if c['group']=="geometryC"}
    for n,number in [(7,24),(8,0)]:
        design=catalog[number]
        key,cost=design['path'][-1]
        if len(design['path'])!=19 or design["design"]["split"]!=n:
            raise ValueError("Invalid panel root")
        known[n][key]=cost
        paths[n].append((0,key,cost))
    for phase,trials,seed,flow,name in [
        ("A",320,263968432,1,"Mixed repairs"),
        ("B",420,11623850,1,"Products and sums"),
        ("C",510,81122683,2,"Storage transfers"),
        ("D",485,13462098,1,"Line exchanges"),
        ("E",660,76519241,2,"Combined moves"),
        ("F",465,27643383,2,"Priced moves"),
        ("G",285,36248534,1,"Mobile copies"),
        ("H",575,61578423,2,"Short-lived changes"),
        ("I",395,158419435,2,"Storage and order"),
        ("J",575,729332507,2,"Similar windows"),
        ("K",410,727337136,2,"Delayed additions"),
        ("L",484,17502586,2,"Extra storage near products"),
    ]:
        files={n:A.HERE/f'lab/trajectory-{n}{phase}.json' for n in paths}
        if not all(f.exists() for f in files.values()):
            if phase not in ("A","B"):break
            raise ValueError("Missing panel comparison")
        rows=[json.loads(path.read_bytes()) for path in files.values()]
        if any(len(side)!=trials for side in rows):
            raise ValueError("Missing layout trials")
        for i,pair in enumerate(zip(*rows,strict=True)):
            index+=1
            params=None
            for n,row in zip(paths,pair,strict=True):
                key,cost=row["parent"],row["cost"]
                if (known[n].get(key)!=cost or not paths[n][-1][2]<=cost<=paths[n][-1][2]+1
                    or row["seed"]!=seed+i*9517 or not 0<row["elapsed"]<1e6):
                    raise ValueError("Invalid panel trajectory origin")
                steps=row["rows"]
                if (steps[0]["params"]["seed"]!=row["seed"]
                    or steps[0]["params"]["arm"]!=row["arm"]):
                    raise ValueError("Invalid trial configuration")
                args=[]
                for step in steps:
                    k=step["seq"]
                    if (k in receipts or step["parent"]!=key or step["before"]!=cost or step["score"]>cost
                        or not re.fullmatch(r"[a-f0-9]{64}",step["sha"])):
                        raise ValueError("Incorrect layout trajectory")
                    lane=f"rust_layout{n}_lab" if phase=="A" else f"rust_layout{n}"
                    receipts[k]=(key,step["sha"],step["score"],lane)
                    key,cost=step["sha"],step["score"]
                    if known[n].setdefault(key,cost)!=cost:
                        raise ValueError("Inconsistent layout score")
                    if step["params"].get("arm")=="flow":
                        if step!=steps[-1] or step["params"]!=dict(arm="flow",seed=row["seed"],width=flow):
                            raise ValueError("Invalid optional flow")
                    else:
                        args.append(step["params"])
                if params is not None and params!=args:
                    raise ValueError("Mismatched trajectory settings")
                params=args
                if row["child"]!=key or row["end"]!=cost:
                    raise ValueError("Layout trial leaf mismatch")
                if cost<paths[n][-1][2]:
                    paths[n].append((index,key,cost))
                elapsed[n]+=row["elapsed"]
        phases.append(dict(name=name,stop=index))
    return dict(phases=phases,trials=index,series=[
        dict(split=n,path=paths[n],seconds=elapsed[n],distinct=len(known[n])) for n in paths
    ]),receipts


def scaling_data(data):
    """Check that both encodings saw the same disjoint regions in the same order."""
    rows=data['rows']
    batch=data['batch']
    repeat=data['stream_full']
    if not repeat['stream'] or not repeat['shuffle'] or repeat['chain'] or batch<=0:
        raise ValueError('Bad scaling protocol')
    additive={'trials','extended','extra','capped','infeasible','skipped','solutions','variables','clauses','slots','paths'}
    skip=additive|{'seconds','skip','stream','rss_kib'}
    def options(row):
        return {key:val for key,val in row.items() if key not in skip}
    def group(stream):
        cells=sorted((r for r in rows if r['stream'] is stream),key=lambda r:r['skip'])
        if [r['skip'] for r in cells]!=list(range(0,repeat['trials'],batch)):
            raise ValueError('Incomplete scaling batches')
        for r in cells:
            if (r['trials']!=batch or options(r)!=options(repeat)
                or r['rss_kib']<=0 or not math.isfinite(r['seconds']) or r['seconds']<=0
                or r['solutions'] or r['skipped'] or r['infeasible']+r['capped']!=batch
                or r['parent']!=r['final'] or r['best']!=r['before']
                or r['extra']!=batch*r['rent']):
                raise ValueError('Invalid scheduling comparison')
        sums={key:sum(r[key] for r in cells) for key in additive}
        if stream and any(sums[key]!=repeat[key] for key in sums):
            raise ValueError('One-shot replay differs from the seven batches')
        return dict(**sums,seconds=sum(r['seconds'] for r in cells),rss_kib=max(r['rss_kib'] for r in cells),
                    times=[r['seconds'] for r in cells])
    a,b=group(False),group(True)
    if a['trials']!=b['trials'] or a['trials']!=repeat['trials'] or a['trials']*2!=len(rows)*batch:
        raise ValueError('Mismatched batch sizes')
    return dict(past=a,stream=b,batch=batch,parent=repeat['parent'],score=repeat['before'],width=repeat['width'],
                rent=repeat['rent'],conflicts=repeat['conflicts'])

@lru_cache(maxsize=1)
def scaling():
    return scaling_data(json.loads((A.HERE/'orders/scaling.json').read_bytes()))
def native_timings(report):
    """Match each seed, input, full program digest and rotated build order."""
    rows=report["runs"]
    if len(rows)!=48 or len(report["builds"])!=3 or report["checks"]["total"]!=16384:
        raise ValueError("Incomplete Rust timings")
    tests=report["checks"]
    if (tests["reference"]!=tests["optimized"] or not re.fullmatch(r"[a-f0-9]{64}",tests["reference"])
        or not 0<tests["patches"]<=tests["extracted"]<=tests["total"]):
        raise ValueError("Disagreement on matched windows")
    if len(set(r["seed"] for r in rows[:12]))!=12:
        raise ValueError("Repeated timing seed")
    def spec(r):
        return [r[k] for k in ("parent","child","arm","seed","cost","score","case")]
    for j,r in enumerate(rows):
        run,case=divmod(j,12)
        order=[(case+run+(k if run%2==0 else 2-k))%3 for k in range(3)]
        if (r["pass"]!=run or r["case"]!=case or r["order"]!=order or spec(r)!=spec(rows[case])
            or not 0<r["score"]<=r["cost"]
            or not all(re.fullmatch(r"[a-f0-9]{64}",r[k]) for k in ("parent","child"))
            or len(r["native"])!=3 or len(r["checked"])!=3
            or not all(0<x<=y and math.isfinite(y) for x,y in zip(r["native"],r["checked"],strict=True))):
            raise ValueError("Unequal timing inputs or invalid timing")
    def totals(group):
        return {key:[sum(r[key][i] for r in group) for i in range(3)] for key in ("native","checked")}
    return dict(trials=48,repeat=4,checks=tests,builds=report["builds"],totals=totals(rows),
        cases=[dict(arm=r["arm"],parent=r["parent"],cost=r["cost"],seed=r["seed"],score=r["score"],
            **totals(rows[i::12])) for i,r in enumerate(rows[:12])])

@lru_cache(maxsize=1)
def native_speed():
    path=A.HERE/"lab/native.json"
    return native_timings(json.loads(path.read_bytes())) if path.is_file() else None
