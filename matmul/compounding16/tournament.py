"""Apply the same route, exchange and deadline searches to different lineages."""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from random import Random
from time import perf_counter

from . import archive as A
from .expand import expand
from .relay import sweep as singles
from .team import sweep as pairs
from .trade import sweep as trade

ROOTS={'original':'dd35df70bfaa','alternate':'c5cd2575d41f','uneven':'586461825dcb'}
ROUNDS=[(20,8000,2,14,4),(29,28000,5,16,6),(37,45000,7,18,6),(46,65000,10,19,7)]


def branch(name,key,seed,folder,rounds,jobs):
    state=folder/(name+'.json')
    rng=Random(seed)
    with A.connect(True) as db:key=A.identify(db,key)
    result=[]
    saved=json.loads(state.read_bytes()) if state.exists() else None
    if saved and (saved['start']!=key or saved['seed']!=seed):
        raise ValueError(f"{name} already contains a different experiment")
    path=dict(start=key,seed=seed,steps=result)
    def step(tag,fn):
        nonlocal key
        s=rng.randrange(1<<28)
        start=perf_counter()
        if saved and len(saved['steps'])>len(result):
            r=saved['steps'][len(result)]
            if (r['tag'],r['seed'],r['parent'])!=(tag,s,key):raise ValueError('Mismatched saved step')
        else:
            child=fn(s)
            with A.connect(True) as db:
                got=db.execute('SELECT score FROM programs WHERE sha=?',(child,)).fetchone()[0]
            r=dict(tag=tag,seed=s,sha=child,score=got,parent=key,seconds=perf_counter()-start)
        key=r['sha']
        result.append(r)
        if not saved or len(result)>len(saved['steps']):
            state.with_suffix('.tmp').write_text(json.dumps(path,indent=2)+'\n')
            state.with_suffix('.tmp').replace(state)
        print(name,len(result),tag,r['score'],key[:12],flush=True)

    for i in range(rounds):
        pref=1 if i%2==0 else -1
        step(f'{i}-route',lambda s:singles(key,s,4,4,pref,1.)['sha'])
        step(f'{i}-pairs',lambda s:pairs(key,s,limit=20,width=15,mode=2,pref=pref,neutral=(.07 if i else 0))['sha'])
        step(f'{i}-trade',lambda s:trade(key,s,width=2,pref=pref,neutral=.15)['sha'])
        for width,budget,stride,span,z in ROUNDS:
            step(f'{i}-window-{width}',lambda s:expand(key,'portfolio',f"Matched refinement of the {name} panel branch.",
                width,budget,s,extra=-1,stride=stride,offset=s%stride,jobs=jobs,exe=A.WORK/'adaptive',
                policy=f'0,1,{30+i*15},1,{span},0,400,0,0,0,0,0,0,{z},6'))
    return result[-1]['score']


def run(tag,rounds=3,seed=67811,jobs=1):
    folder=A.WORK/'tournament'/tag
    folder.mkdir(exist_ok=True,parents=True)
    A.brief("portfolio","active",f"Revisit three lineages with identical input moves, exchanges and window limits. Run {rounds} rounds per branch.")
    with ThreadPoolExecutor(len(ROOTS)) as ex:
        trials={n:ex.submit(branch,n,k,seed,folder,rounds,jobs) for n,k in ROOTS.items()}
        final={n:x.result() for n,x in trials.items()}
    desc=', '.join(f"{n} {x:,}" for n,x in final.items())
    A.brief("portfolio","complete","Matched refinement finished with "+desc+'.')
    print(final)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('tag')
    p.add_argument('--seed',type=int,default=67811)
    p.add_argument('--rounds',type=int,default=3)
    p.add_argument('--jobs',type=int,default=1)
    run(**vars(p.parse_args()))
