"""Read-only Sutro 16×16 progress view. No file browser, compute or mutation routes."""
from __future__ import annotations

import argparse
import gzip
import json
import re
from statistics import median
import subprocess
import threading
import time
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

from . import archive as a,studies,walksets,parent_study,twist_study
from .progress import Progress

WEB = a.HERE / "web"
STATIC = {"/":("index.html","text/html"),"/app.js":("app.js","text/javascript"),"/maps.js":("maps.js","text/javascript"),"/layouts.js":("layouts.js","text/javascript"),"/path.js":("path.js","text/javascript"),"/walks.js":("walks.js","text/javascript"),
          "/parents.js":("parents.js","text/javascript"),"/transfers.js":("transfers.js","text/javascript"),"/styles.css":("styles.css","text/css"),"/mark.svg":("mark.svg","image/svg+xml")}
COLUMNS = "seq,sha,ts,kind,parent,lane,note,score,operations,costs,peak,depth"
LOCK = threading.Lock()
CACHE = {}
PROFILE=a.HERE/'rust/target/release/profile'
PROFILE_LOCK=threading.BoundedSemaphore(2)


@lru_cache(maxsize=24)
def breakdown(key):
    """Only pass an immutable, verified archive body to the native profiler."""
    with PROFILE_LOCK:
        body=a.fetch(key)
        with a.connect(True) as db:
            row=db.execute('SELECT score,costs FROM programs WHERE sha=?',(key,)).fetchone()
        data=subprocess.run([str(PROFILE)],input=body,capture_output=True,check=True,timeout=5).stdout
        meta=json.loads(data)
        ca,cb,ma,mb,add,out,other=meta['totals']
        parts=dict(copy=ca+cb+other,mul=ma+mb,add=add,output=out)
        fees=json.loads(row['costs'])
        if (meta['sha']!=key or meta['score']!=row['score']
            or any(v!=fees[k]*meta['unit'] for k,v in parts.items())):
            raise RuntimeError("The cost profile disagrees with the verified program")
        return data,gzip.compress(data,compresslevel=3,mtime=0)

def proofs(db):
    results=[]
    for path in (a.WORK/'proofs').glob('*.json'):
        if not re.fullmatch('[a-f0-9]{64}',path.stem):
            continue
        meta=json.loads(path.read_bytes())
        if path.stem!=meta['sha'] or not re.fullmatch('[a-f0-9]{64}',meta['proof']):
            continue
        if db.execute('SELECT 1 FROM programs WHERE sha=? AND score=?',(path.stem,meta['score'])).fetchone():
            results.append(meta)
    return sorted(results,key=lambda r:(r['score'],r['seq']))

@lru_cache(maxsize=3)
def _copy_limits(version):
    return [parent_study.compact_report(path) for path in parent_study.compact_files()]


def copy_limits(db, score):
    reports=[]
    for item in _copy_limits(parent_study.version()):
        if item["score"] != score:
            continue
        if not db.execute("SELECT 1 FROM programs WHERE sha=? AND score=? AND json_extract(operations,'$.copy')=?",
                          (item["sha"], score, item["copies"])).fetchone():
            continue
        achieved = None
        if item["minimum_copies_at_score"] == item["copies"]:
            achieved = item["sha"]
        else:
            child=db.execute("""SELECT sha FROM programs WHERE parent=? AND score=?
                AND lane='rust_compact' AND json_extract(operations,'$.copy')=?
                ORDER BY seq LIMIT 1""",(item["sha"],score,item["minimum_copies_at_score"])).fetchone()
            if child:
                achieved=child[0]
        reports.append(dict(item,achieved=achieved))
    return sorted(reports,key=lambda r:(r["minimum_copies_at_score"],r["sha"]))


def clean(row):
    d=dict(row)
    for k in ("operations","costs"):
        d[k]=json.loads(d[k])
    return d

def node(key):
    with a.connect(True) as db:
        db.execute("BEGIN")
        r=db.execute("SELECT "+COLUMNS+" FROM programs WHERE sha=?", (key,)).fetchone()
        if not r:
            return None
        result=clean(r)
        result['copy_limit']=next((x for x in copy_limits(db,r["score"]) if x["sha"]==key),None)
        result['proof']=next((x for x in proofs(db) if x['sha']==key),None)
        path=db.execute("""WITH RECURSIVE tree(sha,parent,seq,score,lane,note,ts,costs,operations) AS (
           SELECT sha,parent,seq,score,lane,note,ts,costs,operations FROM programs WHERE sha=?
           UNION ALL SELECT p.sha,p.parent,p.seq,p.score,p.lane,p.note,p.ts,p.costs,p.operations FROM programs p JOIN tree ON p.sha=tree.parent)
           SELECT *, EXISTS(SELECT 1 FROM sections WHERE child=tree.sha)
              OR EXISTS(SELECT 1 FROM mixtures WHERE child=tree.sha)
              OR EXISTS(SELECT 1 FROM fusions WHERE child=tree.sha) AS combined
           FROM tree ORDER BY seq DESC""",(key,))
        result['path']=[clean(x) for x in path]
        result['children']=[dict(x) for x in db.execute("""SELECT sha,seq,lane,score,note FROM programs
                           WHERE parent=? ORDER BY score,seq LIMIT 20""",(key,))]
        result['donors']=[dict(x) for x in db.execute("""SELECT p.sha,p.score,p.lane,
                           sum(s.stop-s.first) ops,count(*) parts FROM sections s
                           JOIN programs p ON p.sha=s.donor WHERE s.child=?
                           GROUP BY p.sha ORDER BY ops DESC""",(key,))]
        mix=db.execute("SELECT donor0,donor1,picked FROM mixtures WHERE child=?",(key,)).fetchone()
        f=db.execute("SELECT choices FROM fusions WHERE child=?",(key,)).fetchone()
        if f:
            choices=f['choices']
            result['fusion']={"new": choices.count('*'),"sources":[
                dict(sha=row['sha'],lane=row['lane'],score=row['score'],count=choices.count(chr(65+row['part'])))
                for row in db.execute("""SELECT p.sha,p.score,p.lane,f.part FROM fusion_sources f
                    JOIN programs p ON p.sha=f.donor WHERE f.child=? ORDER BY f.part""",(key,))]}
        result['components']=[]
        if mix:
            for i,donor in enumerate(mix[:2]):
                part=dict(db.execute("SELECT sha,score,lane FROM programs WHERE sha=?",(donor,)).fetchone())
                part.update(inputs=mix['picked'][:512].count(str(i)),outputs=mix['picked'][512:].count(str(i)))
                result['components'].append(part)
        return result

JOIN = """ FROM attempts a LEFT JOIN programs c ON a.child=c.sha
          LEFT JOIN programs p ON a.parent=p.sha WHERE a.kind IN ('trial','design')"""
FIELDS = """SELECT a.seq,a.ts,a.lane,a.status,a.note,a.parent,a.child,a.seconds,
            a.verify_s,a.error,p.score prior,c.score"""


def history(q):
    """Keep the same snapshot across page turns even if newer attempts arrive."""
    params=parse_qs(q,strict_parsing=True,max_num_fields=6)
    if params.keys()-{'page','lane','state','q','asof'} or any(len(v)!=1 for v in params.values()):
        raise ValueError("Invalid request")
    args={k:v[0] for k,v in params.items()}
    page=int(args.get('page','1'))
    asof=int(args.get('asof','0'))
    size=30
    if not (1<=page<=1000000 and 0<=asof<2**63):
        raise ValueError("Invalid page")
    filters=JOIN
    values=[]
    if lane:=args.get('lane'):
        if not re.fullmatch('[a-z][a-z0-9_-]{0,39}',lane):
            raise ValueError("Invalid lane")
        filters+=" AND a.lane=?"
        values.append(lane)
    if outcome:=args.get('state'):
        if outcome=='improved':
            filters+=" AND c.score<p.score"
        elif outcome=='equal':
            filters+=" AND c.score=p.score AND a.status!='duplicate'"
        elif outcome=='slower':
            filters+=" AND c.score>p.score"
        elif outcome in ('accepted','duplicate','record','rejected'):
            filters+=" AND a.status=?"
            values.append(outcome)
        else:
            raise ValueError("Invalid outcome")
    if term:=args.get('q','').strip():
        if len(term)>80:
            raise ValueError("Search too long")
        filters+=" AND (instr(lower(a.note),lower(?)) OR instr(a.child,lower(?))=1 OR CAST(c.score AS TEXT)=replace(?,',',''))"
        values.extend([term]*3)
    if asof:
        filters+=" AND a.seq<=?"
        values.append(asof)
    with a.connect(True) as db:
        db.execute("BEGIN")
        total=db.execute("SELECT COUNT(*)"+filters,values).fetchone()[0]
        rows=db.execute(FIELDS+filters+" ORDER BY a.seq DESC LIMIT ? OFFSET ?",[*values,size,(page-1)*size])
        return dict(total=total,page=page,size=size,rows=[dict(r) for r in rows])


def controls(db):
    panels=[]
    for r in db.execute("""SELECT a.note,a.child,c.score,p.score prior,a.seq,a.parent
                         FROM attempts a JOIN programs c ON a.child=c.sha JOIN programs p ON a.parent=p.sha
                         WHERE a.lane='panels' ORDER BY a.seq"""):
        panels.append(dict(r))
    runs=[]
    report=a.HERE/'windows'/'paired.json'
    if report.exists():
        control=json.loads(report.read_bytes())
        for x in control['runs']:
            sha=x['passes'][-1]['sha256']
            if db.execute('SELECT 1 FROM programs WHERE sha=?',(sha,)).fetchone():
                runs.append(dict(arm=x['arm'],seed=x['seed'],sha=sha,score=x['score'],parent=control['parents'][x['arm']]))
    example={}
    for key in ('f13c9cc1','2ab98665','5ab0aee8','1865fd77','dc5f8b8c','4af86824','1f0a3492'):
        hit=db.execute('SELECT score,sha FROM programs WHERE sha GLOB ?',(key+'*',)).fetchone()
        if hit:example[key]=dict(hit)
    trials=[]
    for row in db.execute("""SELECT a.note,a.child,c.score FROM attempts a
              JOIN programs c ON a.child=c.sha WHERE a.lane='controls' ORDER BY a.seq"""):
        if m:=re.match(r"Matched (strict|neutral|uphill) arm, seed (\d+), pass 4\.",row['note']):
            trials.append(dict(arm=m[1],seed=int(m[2]),sha=row['child'],score=row['score']))
    independent=db.execute("""WITH RECURSIVE tree(sha,root) AS (
          SELECT sha,sha FROM programs WHERE kind='design'
          UNION ALL SELECT p.sha,t.root FROM programs p JOIN tree t ON p.parent=t.sha
          WHERE NOT EXISTS (SELECT 1 FROM sections WHERE child=p.sha)
            AND NOT EXISTS (SELECT 1 FROM mixtures WHERE child=p.sha)
            AND NOT EXISTS (SELECT 1 FROM fusions WHERE child=p.sha))
          SELECT p.sha,p.score,p.depth,t.root,r.score start FROM tree t
          JOIN programs r ON r.sha=t.root JOIN programs p ON p.sha=t.sha
          ORDER BY p.score,p.seq LIMIT 1""").fetchone()
    return dict(**studies.available(db),panels=panels,runs=runs,example=example,trials=trials,
                independent=dict(independent) if independent else None)

def speed(trials):
    samples=[]
    win=a.HERE/'windows'/'rust'/'benchmark.jsonl'
    if win.exists():
        for line in win.read_text().splitlines():
            case=json.loads(line)
            samples.append([f"Width {case['config']['width']}",case['python_mean'],case['rust_mean']])
    shifts=a.HERE/'copies'/'rust'/'benchmark.json'
    if shifts.exists():
        cases=json.loads(shifts.read_bytes())['cases']
        samples.append([f"{sum(x['tested'] for x in cases):,} moves",
                        sum(median(x['python_seconds']) for x in cases),
                        sum(median(x['rust_seconds']) for x in cases)])
    fold=a.HERE/'copies'/'rust'/'fold-benchmark.json'
    if fold.exists():
        case=json.loads(fold.read_bytes())
        samples.append([f"{case['trial_trees']:,} trees",median(case['python_seconds']),median(case['rust_seconds'])])
    sweeps=a.HERE/'copies'/'rust'/'trees-benchmark.json'
    if sweeps.exists():
        case=json.loads(sweeps.read_bytes())
        samples.append([f"{case['sweeps']} passes",median(case['python_seconds']),median(case['rust_seconds'])])
    joins=a.HERE/'rust'/'bench_stitch.json'
    if joins.exists():
        bench=json.loads(joins.read_bytes())
        if bench['hash_matches']==bench['runs']:
            totals=bench['total_seconds']['elapsed']
            samples.append([f"{bench['cases']} joins",totals['python']/bench['repeats'],totals['rust']/bench['repeats']])
    path=a.HERE/'packing'/'twist-speed.json'
    twist=json.loads(path.read_bytes()) if path.is_file() else None
    return dict(**trials,samples=samples,scaling=studies.scaling(),native=studies.native_speed(),twist=twist)

def paired_revision():
    """Publish a new chart only after both panels have a complete file."""
    revisions = []
    for path in sorted((a.HERE / "lab").glob("trajectory-7?.json")):
        other = path.with_name(path.name.replace("trajectory-7", "trajectory-8"))
        try:
            revisions.append((path.name, path.stat().st_mtime_ns, other.stat().st_mtime_ns))
        except FileNotFoundError:
            continue
    return sha256(repr(revisions).encode()).hexdigest()[:16]

@lru_cache(maxsize=3)
def parent_data(device,inode,revision):
    present=[]
    with a.connect(True) as db:
        db.execute("BEGIN")
        for study,rows in parent_study.read(revision):
            cost=study["score"]
            unique={r["sha"] for panel in study["panels"] for r in panel["parents"]}
            if not all(db.execute("SELECT 1 FROM programs WHERE sha=? AND score=?",
                       (key,cost)).fetchone() for key in unique):
                continue
            if rows and not all(db.execute("""SELECT 1 FROM attempts a JOIN programs p
                ON a.child=p.sha WHERE a.seq=? AND a.parent=? AND a.child=? AND p.score=?
                AND a.lane=?""",(row["seq"],row["parent"],row["sha"],row["end"],
                           f"rust_parents_{cost}")).fetchone() for row in rows):
                study={k:v for k,v in study.items() if k!="results"}
            compact=[r for r in study.get("compact",[]) if db.execute(
                "SELECT 1 FROM programs WHERE sha=? AND score=? AND json_extract(operations,'$.copy')=?",
                (r["sha"],cost,r["copies"])).fetchone()]
            if "example" in study:
                winner=study["example"]["winner"]
                if not db.execute("SELECT 1 FROM programs WHERE sha=? AND score=?",
                                  (winner["sha"],winner["score"])).fetchone():
                    study={k:v for k,v in study.items() if k!="example"}
            twists=[r for r in study.get("twists",[]) if db.execute(
                "SELECT 1 FROM programs WHERE sha=? AND score=?",(r["sha"],r["score"])).fetchone()]
            present.append(dict(study,compact=compact,twists=twists))
    raw=json.dumps(present,separators=(',',':'),allow_nan=False).encode()
    return raw,gzip.compress(raw,compresslevel=4,mtime=0)

@lru_cache(maxsize=2)
def layout_data(device,inode,revision=None):
    study=studies.layouts().copy()
    with a.connect(True) as db:
        db.execute("BEGIN")
        for key,cost in {item for case in study["cases"] for item in case["path"]}:
            row=db.execute('SELECT score FROM programs WHERE sha=?',(key,)).fetchone()
            if row is None or row["score"]!=cost:
                raise ValueError("Incomplete layout archive")
        comparison=studies.trajectories(revision)[0]
        study["revision"]=revision
        if all(db.execute("SELECT 1 FROM programs WHERE sha=? AND score=?",(key,cost)).fetchone()
            for series in comparison["series"] for _,key,cost in series["path"]):
            study["comparison"]=comparison
    raw=json.dumps(study,separators=(',',':'),allow_nan=False).encode()
    return raw,gzip.compress(raw,compresslevel=4,mtime=0)

@lru_cache(maxsize=2)
def priority_data(device,inode):
    batches=studies.priority()
    if not batches:
        raise ValueError("No priority study")
    with a.connect(True) as db:
        db.execute("BEGIN")
        for group in batches:
            for r in group:
                for key,score in [(r["parent"],r["cost"]),*[(x["sha"],x["score"]) for x in r["arms"]]]:
                    if not db.execute("SELECT 1 FROM programs WHERE sha=? AND score=?",(key,score)).fetchone():
                        raise ValueError("Unverified priority endpoint")
    raw=json.dumps(batches,separators=(',',':'),allow_nan=False).encode()
    return raw,gzip.compress(raw,compresslevel=4,mtime=0)

@lru_cache(maxsize=2)
def walk_data(device,inode):
    with a.connect(True) as db:
        db.execute("BEGIN")
        study=walksets.data(db)
    raw=json.dumps(study,separators=(',',':'),allow_nan=False).encode()
    return raw,gzip.compress(raw,compresslevel=4,mtime=0)

def _live_solver(pid):
    # A single simplex round can take several minutes. Only trust older
    # counters while the corresponding native solver is still running.
    try:
        exe=(Path("/proc")/pid/"exe").readlink()
    except OSError:
        return False
    return str(exe).removesuffix(" (deleted)")==str(a.HERE/"packing/target/release/rent")

def live_verifications(db,now):
    """Report progress from known native search tools with a verified parent."""
    jobs=[]
    kinds={"forward":"twist","reverse":"backcheck","refresh":"backcheck",
           "calendar":"calendar","shuffle":"shuffle","singles":"twist",
           "pricing":"calendar","windows":"calendar",
           "demand":"leases","full-dates":"leases","compressed":"leases"}
    batches={"swaps","rotations","insertions","branches"}
    kinds.update(dict.fromkeys(batches,"neighborhoods"))
    variable=batches|{"calendar","shuffle","singles","pricing","windows"}
    for path in (a.WORK/"inflight").glob("checks-*.json"):
        match=re.fullmatch(r"checks-([0-9]+)\.json",path.name)
        if not match:continue
        try:
            if path.stat().st_size>1024:continue
            data=json.loads(path.read_bytes())
            key,kind,started=data["sha"],data["kind"],data["started"]
            if kind not in kinds or not re.fullmatch(r"[a-f0-9]{64}",key):continue
            if type(started) not in (int,float) or not 0<=now-started<=172800:continue
            if Path("/proc").is_dir():
                exe=(Path("/proc")/match[1]/"exe").readlink()
                name=str(exe).removesuffix(" (deleted)")
                if name!=str(a.HERE/"packing/target/release"/kinds[kind]):continue
            done=data["done"]
            total=data["total"] if kind in variable else 512
            if type(total)is not int or not 1<=total<=50_000_000:continue
            if type(done)is not int or not 0<=done<=total:continue
            row=db.execute("SELECT score FROM programs WHERE sha=?",(key,)).fetchone()
            if row:
                job=dict(sha=key,kind=kind,started=started,done=done,score=row[0])
                # Keep the original fixed 512-input response unchanged.
                if kind in variable:
                    job["total"]=total
                if kinds[kind]=="leases":
                    radius=data["radius"]
                    if type(radius)is not int or not 0<=radius<=16:continue
                    job["radius"]=radius
                jobs.append(job)
        except (OSError,ValueError,TypeError,KeyError):continue
    return sorted(jobs,key=lambda r:r["started"],reverse=True)[:12]

def in_progress(db,now):
    """Expose counters for current native jobs only, excluding estimates."""
    jobs=[]
    kinds={'permutations','mixed_arithmetic','many_pair','many_product','site_relay','site_fork','many_relay','relays','sum_relay','product_relay','pair_relay','fork_relay','input_relay','product_motion','sum_motion','selected','before','after','around','mid','slide','left','right','tree','route','sum','tier'}
    counts=('sites','round','moves','cuts','states','score')
    for path in (a.WORK/'inflight').glob('allocation-*.json'):
        process=re.fullmatch(r'allocation-([0-9]+)\.json',path.name)
        if not process:continue
        if Path('/proc').is_dir() and not (Path('/proc')/process[1]).exists():continue
        try:
            meta=path.stat()
            if meta.st_size>1024:continue
            long_round=now-meta.st_mtime>150
            if long_round and not _live_solver(process[1]):continue
            data=json.loads(path.read_bytes())
            if not isinstance(data,dict) or data['kind'] not in kinds or data['phase'] not in {'integer','pricing'}:
                continue
            if any(type(data[k])is not int or data[k]<0 for k in counts):continue
            if not isinstance(data['started'],(int,float)) or not 0<=now-data['started']<=86400:continue
            key=data['sha']
            if re.fullmatch(r'[a-f0-9]{64}',key) and db.execute("SELECT 1 FROM programs WHERE sha=? AND score=?",(key,data['score'])).fetchone():
                job={k:data[k] for k in ('sha','kind','phase','started',*counts)}
                if long_round:job["last_update"]=meta.st_mtime
                jobs.append(job)
        except (OSError,ValueError,TypeError,KeyError):continue
    return sorted(jobs,key=lambda r:r['started'],reverse=True)[:32]

def state(progress=None):
    with a.connect(True) as db:
        db.execute("BEGIN")
        def query(sql):
            return [dict(x) for x in db.execute(sql)]
        best=clean(db.execute("SELECT "+COLUMNS+" FROM programs ORDER BY score,seq LIMIT 1").fetchone())
        seed=clean(db.execute("SELECT "+COLUMNS+" FROM programs WHERE kind='seed'").fetchone())
        refs=[clean(x) for x in db.execute("SELECT "+COLUMNS+" FROM programs WHERE kind='reference' ORDER BY score")]
        lanes=query("""SELECT b.* FROM briefs b JOIN (SELECT lane,max(seq) last FROM briefs GROUP BY lane) t
                    ON b.seq=t.last ORDER BY b.lane""")
        rows=query(FIELDS+JOIN+" ORDER BY a.seq DESC LIMIT 8")
        podium=query("""SELECT seq,ts,lane,sha,score,note,depth FROM programs WHERE kind IN ('trial','design')
                       ORDER BY score ASC, seq DESC LIMIT 20""")
        restored=a.WORK/'restored.json'
        now=time.time()
        if progress is None:progress=Progress()
        progress.update(db,now)
        stats=[progress.lanes[k].copy() for k in sorted(progress.lanes)]
        has_priority=bool(studies.priority()) and db.execute("SELECT 1 FROM programs WHERE sha=?",
            (studies.priority()[-1][-1]["arms"][-1]["sha"],)).fetchone() is not None
        has_walks=bool(walksets.batches()) and all(
            db.execute("SELECT 1 FROM programs WHERE sha=?",(key,)).fetchone() is not None
            for key in (walksets.EARLY,walksets.batches()[0][-1]["arms"][-1]["sha"]))
        return dict(now=now,parent_revision=sha256(repr(parent_study.version()).encode()).hexdigest()[:16],layout_revision=paired_revision(),walks=has_walks,priority=has_priority,inflight=in_progress(db,now),checking=live_verifications(db,now),profiles=PROFILE.is_file(),speed=speed(progress.speed(now)),restored=json.loads(restored.read_bytes()) if restored.is_file() else None,seed=seed,best=best,refs=refs,lanes=lanes,stats=stats,
                    rows=rows,points=progress.points(),ties=progress.ties(db,best["score"]),top=podium,step=progress.step,scorer=a.SCORER_ID,
                    controls=controls(db),proofs=proofs(db),copy_limits=copy_limits(db,best["score"]),asof=progress.asof,
                    briefs=query('SELECT * FROM briefs ORDER BY seq DESC LIMIT 40'))

def snapshot():
    with LOCK:
        db=(a.WORK/'archive.sqlite3').stat()
        identity=(db.st_dev,db.st_ino)
        if identity!=CACHE.get("identity"):
            CACHE.update(identity=identity,progress=Progress(),expires=0)
        if time.monotonic() >= CACHE.get("expires",0):
            data=json.dumps(state(CACHE["progress"]),separators=(',',':'),allow_nan=False).encode()
            CACHE.update(raw=data,gz=gzip.compress(data,compresslevel=2,mtime=0),expires=time.monotonic()+1)
        return CACHE['raw'],CACHE['gz']

class Handler(BaseHTTPRequestHandler):
    server_version = "Sutro16"
    protocol_version = "HTTP/1.1"

    def setup(self):
        super().setup()
        self.connection.settimeout(20)

    def do_GET(self):
        # The API is read-only. Never leave a request body unread on
        # a persistent connection that may carry the next poll.
        if self.headers.get("Transfer-Encoding") or self.headers.get("Content-Length","0")!="0":
            self.close_connection=True
            self.send_error(400)
            return
        try:
            self.serve()
        except (BrokenPipeError,ConnectionResetError):
            return
    do_HEAD=do_GET
    def serve(self):
        url=urlsplit(self.path)
        route=url.path
        typ='application/json'
        gz=None
        name=None
        if route in STATIC:
            file,typ=STATIC[route]
            data=(WEB/file).read_bytes()
        elif route=="/api/state":
            data,gz=snapshot()
        elif route=="/api/history":
            try:
                data=json.dumps(history(url.query),allow_nan=False).encode()
            except ValueError:
                self.send_error(400)
                return
        elif route=="/api/parents":
            db=(a.WORK/'archive.sqlite3').stat()
            try:
                data,gz=parent_data(db.st_dev,db.st_ino,parent_study.version())
            except ValueError:
                self.send_error(404)
                return
        elif route in ("/api/layouts","/api/priority","/api/walks"):
            db=(a.WORK/'archive.sqlite3').stat()
            try:
                lookup={"/api/layouts":layout_data,"/api/priority":priority_data,"/api/walks":walk_data}[route]
                data,gz=lookup(db.st_dev,db.st_ino,paired_revision()) if route=="/api/layouts" else lookup(db.st_dev,db.st_ino)
            except ValueError:
                self.send_error(404)
                return
        elif route=="/api/health":
            data=b'{"ok":true}'
            snapshot()
        elif m:=re.fullmatch(r"/api/profile/([0-9a-f]{64})",route):
            try:
                data,gz=breakdown(m[1])
            except ValueError:
                self.send_error(404)
                return
            except (OSError,RuntimeError,subprocess.SubprocessError):
                self.send_error(503)
                return
        elif m:=re.fullmatch(r"/api/node/([0-9a-f]{64})",route):
            obj=node(m[1])
            if not obj:
                self.send_error(404)
                return
            data=json.dumps(obj,allow_nan=False).encode()
        elif m:=re.fullmatch(r"/ir/([0-9a-f]{64}|best)\.ir",route):
            key=m[1]
            if key=='best':
                with a.connect(True) as db:
                    key=db.execute('SELECT sha FROM programs ORDER BY score,seq LIMIT 1').fetchone()[0]
            try:
                data=a.fetch(key)
            except ValueError:
                self.send_error(404)
                return
            name="sutro16-"+key[:16]+".ir"
            typ="text/plain"
        elif m:=re.fullmatch(r"/permutation/([0-9a-f]{64})\.json",route):
            data=twist_study.download(m[1])
            if data is None:
                self.send_error(404)
                return
            name="sutro16-permutations-"+m[1][:16]+".json"
        elif m:=re.fullmatch(r"/orders/([345])/(table|report|prices)\.json",route):
            try:
                entry=studies.window_study.load(int(m[1]))
                data=entry[{"table":1,"report":2,"prices":3}[m[2]]]
            except (OSError,ValueError,TypeError,KeyError,IndexError):
                self.send_error(404)
                return
            gz=gzip.compress(data,compresslevel=3,mtime=0)
            if m[2]!="table":
                name="sutro16-orders-"+m[1]+"-"+m[2]+".json"
        elif m:=re.fullmatch(r"/adjacent/((?:cross|within)(?:4|16)?)(\.report)?\.json",route):
            try:
                _,report,prices=studies.adjacent_data(m[1])
            except (OSError,ValueError,TypeError,KeyError,IndexError):
                self.send_error(404)
                return
            data=report if m[2] else prices
            if m[2]:
                gz=gzip.compress(data,compresslevel=3,mtime=0)
            else:
                name="sutro16-adjacent-"+m[1]+".json"
        elif m:=re.fullmatch(r"/compact/([0-9a-f]{64})\.json",route):
            data=parent_study.download(m[1])
            if data is None:
                self.send_error(404)
                return
            name="sutro16-copies-"+m[1][:16]+".json"
        elif m:=re.fullmatch(r"/study/([0-9a-f]{64})\.json",route):
            file=studies.study_path(m[1])
            if file is None:
                self.send_error(404)
                return
            gz=file.read_bytes()
            data=gzip.decompress(gz)
            if sha256(data).hexdigest()!=m[1]:
                self.send_error(500)
                return
            name="sutro16-timing-"+m[1][:16]+".json"
        elif m:=re.fullmatch(r"/lrat/([0-9a-f]{64})\.lrat\.gz",route):
            file=studies.lrat_path(m[1])
            if not file or not file.is_file():
                self.send_error(404)
                return
            data=file.read_bytes()
            if sha256(data).hexdigest()!=m[1]:
                self.send_error(500)
                return
            typ="application/gzip"
            name="sutro16-"+m[1][:16]+".lrat.gz"
        elif route=="/proof/62036.json":
            name="best_62036.certificate.json"
            data=a.SEED.with_suffix(".certificate.json").read_bytes()
        elif m:=re.fullmatch(r"/proof/([0-9a-f]{64})\.json",route):
            with a.connect(True) as db:
                item=next((x for x in proofs(db) if x['sha']==m[1]),None)
            if item is None:
                self.send_error(404)
                return
            data=(a.WORK/'proofs'/(item['proof']+'.proof')).read_bytes()
            if sha256(data).hexdigest()!=item['proof']:
                self.send_error(500)
                return
            name="sutro16-"+m[1][:16]+".certificate.json"
        else:
            self.send_error(404)
            return
        self.send_response(200)
        if gz is not None and 'gzip' in self.headers.get("Accept-Encoding",""):
            self.send_header("Content-Encoding","gzip")
            self.send_header("Vary","Accept-Encoding")
            data=gz
        self.send_header("Content-Type",typ if typ=="application/gzip" else typ+"; charset=utf-8")
        self.send_header("Content-Length",str(len(data)))
        self.send_header("Cache-Control","no-store")
        self.send_header("X-Content-Type-Options","nosniff")
        self.send_header("Referrer-Policy","no-referrer")
        self.send_header("Content-Security-Policy","default-src 'self'; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'; base-uri 'none'; object-src 'none'; form-action 'none'")
        if name:
            self.send_header('Content-Disposition',f'attachment; filename="{name}"')
        self.end_headers()
        if self.command!='HEAD':
            self.wfile.write(data)

    def log_request(self,code='-',size='-'):
        if str(code).startswith('5'):
            super().log_request(code,size)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bind",default="tailscale")
    parser.add_argument("--port",default=8766,type=int)
    args=parser.parse_args()
    if args.bind!="127.0.0.1":
        address=subprocess.check_output(['tailscale','ip','-4'],text=True).strip()
        if not address or args.bind not in ('tailscale',address):
            parser.error("Bind to the Tailscale IPv4 address or 127.0.0.1")
        args.bind=address
    snapshot()
    print(f"http://{args.bind}:{args.port}/",flush=True)
    ThreadingHTTPServer((args.bind,args.port),Handler).serve_forever()
if __name__=="__main__":
    main()
