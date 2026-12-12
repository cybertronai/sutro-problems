"""Matched follow-up trials for strict, equal-cost and uphill exploration.

Interleave the three arms. All use the same starting program for each block,
the same search policy and the same per-window budget. Only the acceptance
threshold of the first pass differs. The parents differ by neutral index
permutations, so this is a local study with correlated starting points.
"""
from argparse import ArgumentParser
import json
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

from . import archive as A
from .expand import expand

PARENTS=['1865fd77d97b03fb','badba4ef977e9c8f','33154e98af71f3ed']
SEEDS=[307,659,983]
ARMS=['strict','neutral','uphill']


def trial(job):
    start=perf_counter()
    parent,arm,seed,path=job
    out=path/(parent[:16]+'-'+arm+'-'+str(seed)+'.json')
    if out.exists():return json.loads(out.read_bytes())
    spec=[(16,5500,4,"0,1,150,1,8,12,1000"),(22,7500,8,"0,1,25,1,11,0,200"),
          (31,24000,13,"0,1,40,1,14,0,600"),(42,53000,16,"0,1,65,1,17,0,200")]
    current=parent
    passes=[]
    for j,(width,budget,stride,policy) in enumerate(spec):
        extra=ARMS.index(arm)-1 if j==0 else -1
        limit=260 if extra>=0 else 0
        key=expand(current,'controls',f"Matched {arm} arm, seed {seed}, pass {j+1}.",width,budget,seed+7*j,
                 neutral=limit,extra=extra,jitter=2 if j==0 else 0,stride=stride,
                 offset=(seed+7*j)%stride,exe=A.WORK/'perturb',policy=policy)
        with A.connect(True) as db:
            row=db.execute("""SELECT a.seq,c.score FROM attempts a JOIN programs c ON a.child=c.sha
                  WHERE a.lane='controls' AND a.parent=? AND a.child=? AND a.note LIKE ? ORDER BY a.seq DESC LIMIT 1""",
                (current,key,f"Matched {arm} arm, seed {seed}, pass {j+1}.%")).fetchone()
        stats=json.loads((A.WORK/'expand'/f"{row['seq']}.json").read_bytes())['stats'][0]
        passes.append(dict(key=key,width=width,budget=budget,stride=stride,score=row['score'],**stats))
        current=key
    result=dict(parent=parent,arm=arm,seed=seed,passes=passes,elapsed=perf_counter()-start)
    out.write_text(json.dumps(result,indent=2)+'\n')
    return result


def compare(jobs,tag):
    w=A.WORK/'controls'/tag
    w.mkdir(exist_ok=True,parents=True)
    with A.connect(True) as db:
        roots=[A.identify(db,p) for p in PARENTS]
    results=[]
    for i,seed in enumerate(SEEDS):
        A.brief("controls","active",f"Compare strict improvements, equal-cost edits and temporary losses from three parents at 61,831. Seed {i+1} of {len(SEEDS)}.",roots[i])
        todo=[(p,ARMS[(i+j+k)%3],seed,w) for j,p in enumerate(roots) for k in range(3)]
        with ThreadPoolExecutor(jobs) as ex:results.extend(ex.map(trial,todo))
        for arm in ARMS:
            print(arm,[r['passes'][-1]['score'] for r in results if r['arm']==arm],flush=True)
        (w/'trials.json').write_text(json.dumps(results,indent=2)+'\n')
    means={k:sum(r['passes'][-1]['score'] for r in results if r['arm']==k)/9 for k in ARMS}
    A.brief("controls","complete","From 61,831, mean final costs across nine related trials per arm were "+", ".join(f"{means[k]:,.2f} for {k}" for k in ARMS)+".")

if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument('--jobs',type=int,default=3)
    p.add_argument('--tag',default='matched')
    compare(**vars(p.parse_args()))
