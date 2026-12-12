"""Replan one input's entire lifetime and one output's fifteen additions.

A conflict requires either barring a carrier at one tier and gap or leaving
one more slot at that tier and gap available to it in a new reduction. Split
on both possibilities. Beams, timing choices and branch caps are heuristic.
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
from matmul.constructive16.panel_search.donors import Library,UNIT
from matmul.constructive16.tree_pricing.dots import OutputSpace
from matmul.submissions.search_64431 import core
from . import archive as A, dotsearch as D, relay as R
from .team import reservations


def conflicts(room,plan,cells,exit_time,mode,extra=0):
    """Report a contested point from the same conservative peak model as reclaim."""
    # The interval of each input carrier is rounded out to full gaps. For
    # reduction trees only peak concurrent demand within that gap is charged.
    lookup={}
    for a,b,z,w in plan.intervals(exit_time*UNIT):
        lookup.setdefault(z,[]).extend(((a,1),(b,-1)))
    conflicts=[]
    for z,lo,hi in reservations(cells):
        if z not in lookup:continue
        n=0
        prev=0
        for t,change in sorted(lookup[z]):
            # A write can overwrite a value read for the last time.
            if t>prev and n and t>lo*UNIT and prev<hi*UNIT:
                i=max(lo,prev//UNIT)
                j=min(hi,(t+UNIT-1)//UNIT)
                hit=np.flatnonzero(room[i:j,z]<=n+extra)
                if len(hit):
                    if mode==0:return (i+int(hit[0]),z)
                    if mode==1:return (i+int(hit[-1]),z)
                    conflicts.append((len(hit),i+int(hit[len(hit)//2]),z))
            n+=change
            prev=t
    if conflicts:return max(conflicts)[1:]
    return None


def plan_pair(c,d,raw,g,room,end,av,rng,stats,limit=15,maximum=4,breadth=12,choices=3,span=1,pref=1,mode=2,ties=False):
    old=d.plans[g]
    budget=c.cost[raw]+sum(old.tiers)-int(not ties)
    prepared=D.prepare(room,old,end,span)
    cache={}
    def plan(j,blocked,upper):
        if (j,blocked) in cache:
            path=cache[j,blocked]
            return path if path[0]<=upper else None
        seed=rng.randrange(1<<32)
        if j==0:
            stats['raw']+=1
            q,s=R.solve(room,c.requests[raw],raw,upper,4,4,pref,seed,availability=av,blocked=blocked)
            if not q:return None
            answer=s['cost'],q,q.intervals(c.requests[raw])
        else:
            stats['dot']+=1
            q,s=D.solve(room,old,g,end,upper,maximum,breadth,choices,span,seed,prepared=prepared,blocked=blocked)
            if not q:return None
            answer=sum(q.tiers),q
        cache[j,blocked]=answer
        return answer

    empty=frozenset()
    first=plan(0,empty,c.cost[raw])
    if not first:
        first=(c.cost[raw],c.plans[raw],c.cells[raw])
    second=plan(1,empty,budget-first[0])
    if not second and first[0]+sum(old.tiers)<=budget:
        second=(sum(old.tiers),old)
    if not second:return
    stats['promising']+=1
    queue=[(first[0]+second[0],0,(first,second),(empty,empty))]
    seen=set()
    serial=itertools.count(1)
    for it in range(limit):
        if not queue:return
        total,index,paths,forbidden=heapq.heappop(queue)
        stats['branches']+=1
        clash=conflicts(room,paths[1][1],paths[0][2],end,mode)
        if not clash:return paths
        for j in (0,1):
            rules=list(forbidden)
            if clash in rules[j]:raise RuntimeError('Conflict survived a reservation')
            rules[j]=rules[j]|{clash}
            rules=tuple(rules)
            if rules in seen:continue
            seen.add(rules)
            alt=plan(j,rules[j],budget-paths[1-j][0])
            if not alt:continue
            pair=list(paths)
            pair[j]=alt
            heapq.heappush(queue,(alt[0]+paths[1-j][0],next(serial),tuple(pair),rules))
    stats['capped']+=int(bool(queue))


def combine(c,d,raws,dots,moved=None,scale=1):
    p=c.p
    moved=moved or {}
    def stamp(t):
        return moved.get(t,scale*t)
    z=dict(enumerate(c.z))
    outputs=list(p.outputs)
    next_id=itertools.count(len(z))
    actions=[]
    ports={}
    for raw,plan in raws.items():
        ids=[raw]
        z[raw]=plan.tiers[0]
        for t,source,tier in zip(plan.births[1:],plan.parent,plan.tiers[1:],strict=True):
            i=next(next_id)
            actions.append((t,core.Op(i,'copy',(ids[source],))))
            ids.append(i)
            z[i]=tier
        order=sorted(c.ports[raw],key=lambda item:stamp(item[0]))
        for k,pos in zip(order,plan.edges,strict=True):ports[k]=ids[pos]
    for g,plan in dots.items():
        ids=sorted(d.ids[g][:16],key=lambda v:stamp(v-511))+[next(next_id) for _ in range(15)]
        z.update(zip(ids,plan.tiers,strict=True))
        for i,kids in enumerate(plan.children,16):
            actions.append((plan.births[i],core.Op(ids[i],'add',tuple(ids[j] for j in kids))))
        outputs[g]=ids[-1]
    for t,op in enumerate(p.ops,1):
        if op.code=='copy' and c.owner[op.dest] in raws:continue
        if op.code=='add' and d.owner[op.dest] in dots:continue
        args=tuple(ports.get((t,i),v) for i,v in enumerate(op.src))
        actions.append((stamp(t)*UNIT,core.Op(op.dest,op.code,args)))
    actions.sort(key=lambda x:x[0])
    assert len(set(t for t,x in actions))==len(actions)
    q=core.Program(p.inputs,[op for t,op in actions],tuple(outputs),{})
    q.assignment=core.color_tiers(q,z)
    return core.emit(q)


def pairs(c,d,width):
    products=[(t,d.owner[o.dest],[c.owner[v] for v in o.src]) for t,o in enumerate(c.p.ops,1) if o.code=='mul']
    result=set()
    for i,(t,g,inputs) in enumerate(products):
        for j in range(max(0,i-width),min(i+width+1,len(products))):
            for r in products[j][2]:
                result.add((r,g))
    return sorted(result)


def sweep(key,seed=37641,count=0,neutral=0.,width=0,**params):
    start=perf_counter()
    c=Library(A.fetch(key).decode())
    d=OutputSpace(c)
    end=len(c.p.ops)+1
    room=np.ascontiguousarray(d.free,dtype=np.int16)
    av=R.Availability(room)
    options=pairs(c,d,width)
    rng=Random(seed)
    rng.shuffle(options)
    dots={}
    raws={}
    gains=[]
    stats=Counter()
    for r,g in options[:count or None]:
        if r in raws or g in dots:continue
        stats['pairs']+=1
        left,right=c.cells[r],d.plans[g].intervals(end*UNIT)
        R.book(room,left,1)
        R.book(room,right,1)
        av.release(reservations(left)+reservations(right))
        result=plan_pair(c,d,r,g,room,end,av,rng,stats,ties=rng.random()<neutral,**params)
        if result is None:
            R.book(room,left,-1)
            R.book(room,right,-1)
            continue
        (a,p,cells),(b,q)=result
        raw_delta=c.cost[r]-a
        dot_delta=sum(d.plans[g].tiers)-b
        gain=raw_delta+dot_delta
        raws[r]=p;dots[g]=q
        assert gain>=0
        stats['gain']+=gain
        stats['cheaper' if gain else 'tied']+=1
        if gain:
            gains.append([r,g,raw_delta,dot_delta])
            print('gain',gains[-1],stats['pairs'],round(perf_counter()-start,2),flush=True)
        R.book(room,cells,-1)
        if q is d.plans[g]:R.book(room,right,-1)
        else:D.reclaim(room,q,end)
        av.refresh(room)
    if room[:,1:].min()<0:raise ValueError('Capacity overload')
    body=combine(c,d,raws,dots) if raws else c.body
    before=core.assignment_score(c.p)
    assert before-stats['gain']==core.assignment_score(core.parse_ir(body))
    desc=f"Plan an input and a full dot product together. Resolve conflicts in either tree. Tested {stats['pairs']:,} pairs, improved {stats['cheaper']} and tied on {stats['tied']}. Seed {seed}."
    rec=A.submit(body,key,'coupled',desc,perf_counter()-start)
    summary=dict(receipt=rec,before=before,seed=seed,count=count,neutral=neutral,width=width,
                 params=params,stats=dict(stats),gains=gains,elapsed=perf_counter()-start)
    folder=A.WORK/'coupled'
    folder.mkdir(exist_ok=True,parents=True)
    (folder/(str(rec['seq'])+'.json')).write_text(json.dumps(summary,indent=2)+'\n')
    print(rec['status'],rec['score'],(rec.get('sha') or '')[:16],dict(stats),round(summary['elapsed'],3),flush=True)
    if rec['error']:raise ValueError(rec)
    return rec


def run(key,rounds,follow,seed,**opts):
    for i in range(rounds):
        if not key or (i>0 and follow):
            with A.connect(True) as db:key=db.execute('SELECT sha FROM programs ORDER BY score,seq DESC LIMIT 1').fetchone()[0]
        A.brief("coupled","active",f"Replan both a complete dot product and the route of an input. Pass {i+1} of {rounds}.",key)
        receipt=sweep(key,seed+231*i,**opts)
        key=receipt['sha']
    A.brief("coupled","complete",f"Completed {rounds} passes of joint input and output routing. Final cost {receipt['score']:,}.",key)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--key')
    p.add_argument('--rounds',type=int,default=1)
    p.add_argument('--seed',type=int,default=87110)
    p.add_argument('--maximum',type=int,default=4)
    p.add_argument('--breadth',type=int,default=8)
    p.add_argument('--choices',type=int,default=3)
    p.add_argument('--span',type=int,default=1)
    p.add_argument('--pref',type=int,default=1,choices=[-1,0,1])
    p.add_argument('--mode',type=int,default=2,choices=[0,1,2])
    p.add_argument('--neutral',type=float,default=0.)
    p.add_argument('--count',type=int,default=0)
    p.add_argument('--limit',type=int,default=15)
    p.add_argument('--width',type=int,default=0)
    p.add_argument('--follow',action='store_true')
    run(**vars(p.parse_args()))
