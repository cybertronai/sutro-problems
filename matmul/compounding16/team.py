"""Plan two input trees jointly by splitting contested memory reservations.

Each low level search prices one input with the other input's slots released.
If both paths need the last slot of a tier, at least one path must change. We
branch on which path to reroute. The iteration cap, time discretization and
restricted moves on a single path make this a heuristic.
"""
from __future__ import annotations

import argparse
from collections import Counter
import heapq
import itertools
import json
from random import Random
from time import perf_counter

import numpy as np
from matmul.constructive16.panel_search.donors import Library, UNIT
from matmul.submissions.search_64431 import core
from . import archive as A
from .relay import Availability,book,solve


def reservations(cells):
    return [(z,a//UNIT,(b+UNIT-1)//UNIT) for a,b,z,w in cells]


def intersection(room,paths,mode):
    """Choose one conflict, charging no extra capacity for a terminal gap."""
    candidates=[]
    for z,a,b in paths[0]:
        for q,j,k in paths[1]:
            if z!=q:continue
            i,h=max(a,j),min(b,k)
            if i>=h:continue
            conflicts=room[i:h,z]<2
            if not conflicts.any():continue
            if mode==0:return (i+int(conflicts.argmax()),z)
            if mode==1:return (h-1-int(conflicts[::-1].argmax()),z)
            index=np.flatnonzero(conflicts)
            candidates.append((len(index),i+int(index[len(index)//2]),z))
    if candidates:return max(candidates)[1:]
    return None


def route(room,lib,raws,stats,limit,pref,mode,rng,live=4,add=4,neutral=False,availability=None):
    """Return a conflict-free pair of plans within the specified total cost."""
    costs=tuple(lib.cost[i] for i in raws)
    budget=sum(costs)-int(not neutral)
    cache={}
    counter=itertools.count()
    queue=[]
    seen=set()

    def plan(j,blocked,maxcost):
        raw=raws[j]
        code=(raw,blocked)
        if code in cache and cache[code] is not None:
            return cache[code] if cache[code][0]<=maxcost else None
        stats['solves']+=1
        save=[(u,room[u]) for u in blocked] if availability is None else []
        try:
            for u,_ in save:room[u]=0
            path,r=solve(room,lib.requests[raw],raw,maxcost,live,add,pref,rng.randrange(1<<32),
                         availability=availability,blocked=blocked if availability is not None else ())
        finally:
            for u,z in save:room[u]=z
        if not path:return None
        cells=path.intervals(lib.requests[raw])
        item=(r['cost'],path,cells,reservations(cells))
        cache[code]=item
        return item

    # A strict improvement requires one plan cheaper than its current cost.
    # In the oriented pass favor the first raw, then reverse roles if needed.
    root=(frozenset(),frozenset())
    for j in (0,1):
        a=plan(j,root[j],costs[j]-int(not neutral))
        if a is None:continue
        b=plan(1-j,root[1-j],budget-a[0])
        if b is None:return
        paths=(a,b) if j==0 else (b,a)
        queue.append((a[0]+b[0],next(counter),paths,root))
        stats['promising']+=1
        break
    if not queue:return
    while queue and limit>0:
        total,_,paths,blocks=heapq.heappop(queue)
        stats['nodes']+=1
        limit-=1
        conflict=intersection(room,[p[3] for p in paths],mode)
        if not conflict:return paths
        for j in (0,1):
            other=paths[1-j]
            newblocks=list(blocks)
            newblocks[j]=blocks[j]|{conflict}
            b=tuple(newblocks)
            if b in seen:continue
            seen.add(b)
            new=plan(j,b[j],budget-other[0])
            if not new:continue
            pair=list(paths)
            pair[j]=new
            heapq.heappush(queue,(new[0]+other[0],next(counter),tuple(pair),b))
    stats['capped']+=int(bool(queue))


def neighborhoods(c,width,group):
    ids=np.repeat(np.arange(len(c.requests)),16)
    times=np.array(c.requests).ravel()//UNIT
    ix=np.argsort(times)
    near={}
    for d in range(1,2*width+2):
        a=ix[:-d]
        b=ix[d:]
        ok=(times[b]-times[a]<=width)&(ids[a]!=ids[b])
        if not ok.any():break
        for i,j in zip(ids[a[ok]].tolist(),ids[b[ok]].tolist()):
            key=min(i,j),max(i,j)
            near[key]=near.get(key,0)+1
    if group=='adjacent':return list(near)
    if group=='stages':
        starts=np.argsort([q[0] for q in c.requests]).tolist()
        return list(dict.fromkeys((min(k,j),max(k,j)) for d in range(1,width+1) for k,j in zip(starts,starts[d:])))
    if group=='left':return [r for r in near if r[1]<256]
    if group=='right':return [r for r in near if r[0]>=256]
    if group=='mixed':return [r for r in near if r[0]<256<=r[1]]
    if group=='all':return list(itertools.combinations(range(512),2))
    raise ValueError(group)


def sweep(key,seed=217,limit=9,width=16,count=0,group='adjacent',pref=1,mode=0,neutral=0.,live=4,add=4):
    start=perf_counter()
    rng=Random(seed)
    lib=Library(A.fetch(key).decode())
    room=np.ascontiguousarray(lib.free,dtype=np.int16)
    availability=Availability(room)
    pairs=neighborhoods(lib,width,group)
    rng.shuffle(pairs)
    stats=Counter()
    changes={}
    events=[]
    before=core.assignment_score(lib.p)
    for i,j in pairs[:count or None]:
        if rng.random()<.5:i,j=j,i
        allow=rng.random()<neutral
        raws=(i,j)
        stats['pairs']+=1
        availability.release(reservations(lib.cells[i])+reservations(lib.cells[j]))
        for r in raws:book(room,lib.cells[r],1)
        result=route(room,lib,raws,stats,limit,pref,mode,rng,live,add,allow,availability)
        if result:
            diffs=[]
            for r,(cost,p,cells,res) in zip(raws,result,strict=True):
                diffs.append(lib.cost[r]-cost)
                changes[r]=p
                lib.cells[r]=cells
                lib.cost[r]=cost
            gain=sum(diffs)
            stats['gain']+=gain
            stats['cheaper' if gain else 'tied']+=1
            if gain:
                events.append([i,j,*diffs])
                print('gain',events[-1],stats['pairs'],round(perf_counter()-start,2),flush=True)
        for r in raws:book(room,lib.cells[r],-1)
        if result:availability.refresh(room)
    if room[:,1:].min()<0:raise ValueError("Overcommitted slots")
    body=lib.build(changes) if changes else lib.body
    assert before-stats['gain']==core.assignment_score(core.parse_ir(body))
    note=f"Replan pairs of input trees. Split contested slots up to {limit} times. Tested {stats['pairs']:,} pairs, improved {stats['cheaper']} and tied on {stats['tied']}. Seed {seed}."
    rec=A.submit(body,key,'team',note,perf_counter()-start)
    summary=dict(receipt=rec,seed=seed,live=live,add=add,limit=limit,pref=pref,mode=mode,width=width,
             group=group,neutral=neutral,count=count,stats=dict(stats),events=events,before=before,elapsed=perf_counter()-start)
    w=A.WORK/'team'
    w.mkdir(exist_ok=True,parents=True)
    (w/f"{rec['seq']}.json").write_text(json.dumps(summary,indent=2)+'\n')
    print(rec['status'],rec['score'],(rec.get('sha') or '')[:16],dict(stats),round(summary['elapsed'],3),flush=True)
    if rec['error']:raise ValueError(rec)
    return rec


def run(key,rounds,follow,seed,**opts):
    for i in range(rounds):
        if not key or (i>0 and follow):
            with A.connect(True) as db:key=db.execute('SELECT sha FROM programs ORDER BY score,seq DESC LIMIT 1').fetchone()[0]
        A.brief("team","active",f"Replan pairs of inputs and resolve competing claims for the same slot. Pass {i+1} of {rounds}.",key)
        receipt=sweep(key,seed+231*i,**opts)
        key=receipt['sha']
    A.brief("team","complete",f"Completed {rounds} passes through input pairs. Final cost {receipt['score']:,}.",key)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--key')
    p.add_argument('--rounds',type=int,default=1)
    p.add_argument('--seed',type=int,default=22305)
    p.add_argument('--live',type=int,default=4)
    p.add_argument('--add',type=int,default=4)
    p.add_argument('--pref',type=int,default=1,choices=[-1,0,1])
    p.add_argument('--mode',type=int,default=0,choices=[0,1,2])
    p.add_argument('--neutral',type=float,default=0)
    p.add_argument('--count',type=int,default=0)
    p.add_argument('--limit',type=int,default=9)
    p.add_argument('--width',type=int,default=16)
    p.add_argument('--group',choices=['adjacent','all','left','right','mixed','stages'],default='adjacent')
    p.add_argument('--follow',action='store_true')
    run(**vars(p.parse_args()))
