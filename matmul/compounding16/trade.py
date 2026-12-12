"""Replan an input together with a nearby arithmetic live interval."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from random import Random
from time import perf_counter

import numpy as np
from matmul.constructive16.panel_search.donors import Library, UNIT
from matmul.submissions.search_64431 import core
from . import archive as A
from .relay import Availability,book,solve
from .team import reservations


def blockers(room,route,z,a,b):
    # Exclude an intersection only if our request would have to use
    # the last available address at this tier and gap.
    for tier,start,stop in route:
        if tier!=z:continue
        i,j=max(start,a),min(stop,b)
        if i>=j:continue
        hit=np.flatnonzero(room[i:j,z]<2)
        if len(hit):return i+int(hit[len(hit)//2]),z


def pair(room,lib,raw,v,stats,pref,rng,av,limit,neutral=False):
    a,b,w=lib.lives[v]
    assert w==1
    old=lib.z[v]
    free=room[a:b,1:].min(0)
    candidates=[int(i)+1 for i in np.flatnonzero(free>0)]
    # Forbid the incumbent tier here. A single-input pass already covers it.
    candidates.remove(old)
    if not candidates:return None
    budget=lib.cost[raw]+old-int(not neutral)
    cap=budget-candidates[0]

    def option(blocked,price):
        stats['solves']+=1
        path,r=solve(room,lib.requests[raw],raw,price,4,4,pref,rng.randrange(1<<32),availability=av,blocked=blocked)
        if path:
            cells=path.intervals(lib.requests[raw])
            return r['cost'],path,cells,reservations(cells)

    root=option([],cap)
    if not root:return None
    stats['promising']+=1
    winner=None
    for z in candidates:
        if root[0]+z>budget:break
        path=root
        blocked=[]
        for _ in range(limit+1):
            conflict=blockers(room,path[3],z,a,b)
            if conflict is None:
                winner=z,path
                budget=path[0]+z-1
                break
            if len(blocked)>=limit:break
            stats['conflicts']+=1
            blocked.append(conflict)
            path=option(blocked,budget-z)
            if path is None:break
    return winner


def targets(lib,width,short,long,group):
    # Collect nearby values, including ones whose lifetime crosses a request.
    touch=[[] for _ in range(len(lib.p.ops)+3)]
    for v,(a,b,w) in lib.lives.items():
        if lib.owner[v]>=0 or not short<=b-a<=long:continue
        if w!=1:continue
        if group=='add' and lib.p.ops[v-512].code!='add':continue
        if group=='mul' and lib.p.ops[v-512].code!='mul':continue
        for t in range(max(a-width,0),min(b+width,len(touch))):
            touch[t].append(v)
    return [[*sorted({v for t in req for v in touch[t//UNIT-1]})] for req in lib.requests]


def sweep(key,seed=217,width=1,short=1,long=24,count=0,group='all',pref=1,limit=2,neutral=0.,maxby=0):
    start=perf_counter()
    rng=Random(seed)
    lib=Library(A.fetch(key).decode())
    room=np.ascontiguousarray(lib.free,dtype=np.int16)
    av=Availability(room)
    items=targets(lib,width,short,long,group)
    stats=Counter()
    changes={}
    tiers={}
    events=[]
    before=core.assignment_score(lib.p)
    raws=list(range(512))
    rng.shuffle(raws)
    for i in raws[:count or None]:
        groupvals=items[i]
        rng.shuffle(groupvals)
        book(room,lib.cells[i],1)
        for v in groupvals[:maxby or None]:
            old=lib.z[v]
            a,b,w=lib.lives[v]
            allow=rng.random()<neutral
            stats['pairs']+=1
            av.release(reservations(lib.cells[i])+[(old,a,b)])
            room[a:b,old]+=1
            result=pair(room,lib,i,v,stats,pref,rng,av,limit,allow)
            if result:
                z,(cost,plan,cells,_)=result
                dg=lib.cost[i]-cost
                gain=dg+old-z
                assert gain>=0
                changes[i]=plan
                lib.cells[i]=cells
                lib.cost[i]=cost
                tiers[v]=lib.z[v]=z
                stats['gain']+=gain
                stats['cheaper' if gain else 'tied']+=1
                events.append([i,v,b-a,dg,old,z])
                if gain:print('gain',events[-1],stats['pairs'],round(perf_counter()-start,2),flush=True)
            room[a:b,lib.z[v]]-=1
            if result:
                book(room,lib.cells[i],-1)
                av.refresh(room)
                book(room,lib.cells[i],1)
        book(room,lib.cells[i],-1)
    if room[:,1:].min()<0:raise ValueError("Overcommitted slots")
    body=lib.build(changes,tiers) if changes else lib.body
    assert before-stats['gain']==core.assignment_score(core.parse_ir(body))
    note=f"Trade slots between an input and a nearby arithmetic result held for {short} to {long} instructions. Tested {stats['pairs']:,} options, improved {stats['cheaper']} and tied on {stats['tied']}. Seed {seed}."
    rec=A.submit(body,key,'trade',note,perf_counter()-start)
    summary=dict(receipt=rec,seed=seed,short=short,long=long,pref=pref,width=width,maxby=maxby,
             group=group,neutral=neutral,limit=limit,count=count,stats=dict(stats),events=events,before=before,elapsed=perf_counter()-start)
    w=A.WORK/'trade'
    w.mkdir(exist_ok=True,parents=True)
    (w/f"{rec['seq']}.json").write_text(json.dumps(summary,indent=2)+'\n')
    print(rec['status'],rec['score'],(rec.get('sha') or '')[:16],dict(stats),round(summary['elapsed'],3),flush=True)
    if rec['error']:raise ValueError(rec)
    return rec


def run(key,rounds,follow,seed,**opts):
    for i in range(rounds):
        if not key or (i>0 and follow):
            with A.connect(True) as db:key=db.execute('SELECT sha FROM programs ORDER BY score,seq DESC LIMIT 1').fetchone()[0]
        A.brief("trade","active",f"Find storage trades between inputs and arithmetic results. Pass {i+1} of {rounds}.",key)
        receipt=sweep(key,seed+231*i,**opts)
        key=receipt['sha']
    A.brief("trade","complete",f"Completed {rounds} passes of arithmetic and input trades. Final cost {receipt['score']:,}.",key)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--key')
    p.add_argument('--rounds',type=int,default=1)
    p.add_argument('--seed',type=int,default=22305)
    p.add_argument('--pref',type=int,default=1,choices=[-1,0,1])
    p.add_argument('--width',type=int,default=1)
    p.add_argument('--short',type=int,default=1)
    p.add_argument('--long',type=int,default=24)
    p.add_argument('--limit',type=int,default=2)
    p.add_argument('--neutral',type=float,default=0)
    p.add_argument('--count',type=int,default=0)
    p.add_argument('--maxby',type=int,default=0)
    p.add_argument('--group',choices=['all','add','mul'],default='all')
    p.add_argument('--follow',action='store_true')
    run(**vars(p.parse_args()))
