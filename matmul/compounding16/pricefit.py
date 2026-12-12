"""Warm price transfer and sparse column/constraint generation for fixed traces.

Start with inexpensive tier choices under previously measured storage prices.
Separate capacity violations, then reprice EVERY value over all tiers and
insert any missing choices. Floating point LP results only guide the search.
Before reporting a lower bound, verify a rational certificate independently.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from fractions import Fraction
from hashlib import sha256
from time import perf_counter

import highspy
import numpy as np
from matmul.submissions.search_64431 import core
from matmul.submissions.best_63639 import _trace,_dual_bound
from . import archive as A
from . import estimate
from .copies.project import checkpoints


def transfer(src,dst,prices,K):
    """Match gaps by arithmetic rank. Terminating copies can change timestamps."""
    old=checkpoints(src)
    new=checkpoints(dst)
    if len(old)!=len(new):raise ValueError("Programs use different arithmetic counts")
    out=np.zeros((len(dst.ops)+1,K))
    for k,t,n,d in prices:
        i=np.searchsorted(old,t,'right')-1
        g=min(int(new[i+1])-1,int(new[i]+t-old[i]))
        if k<=K:out[g,k-1]+=n/d
    return out


class Master:
    def __init__(self,p,K):
        self.p=p
        self.s,self.e,self.w=np.asarray(list(core.lifetimes(p).values()),dtype=np.int32).T
        self.z=np.asarray([core.cost(p.assignment[i]) for i in range(len(self.s))],dtype=np.int32)-1
        self.n=len(self.z)
        self.T=len(p.ops)+1
        self.K=K
        self.cap=np.arange(1,2*K+1,2)
        assert np.all(self.z<K)
        h=self.h=highspy.Highs()
        h.setOptionValue('output_flag',False)
        h.setOptionValue('threads',1)
        h.setOptionValue('solver','simplex')
        h.setOptionValue('presolve','off')
        self.rows=[]
        self.covered=np.zeros((self.T,K),bool)
        self.where=np.full((self.n,K),-1,np.int32)
        self.v=np.zeros(0,np.int32)
        self.k=np.zeros(0,np.int32)
        self.cost=np.zeros(0)
        self.start=perf_counter()
        self.cnt=0
        self.history=[]
        self.last=None
        h.addRows(self.n,np.ones(self.n),np.ones(self.n),0,np.zeros(self.n+1,np.int32),[],[])

    def cost_matrix(self,rent):
        prefix=np.pad(np.cumsum(rent,axis=0),((1,0),(0,0)))
        cost=self.w[:,None]*np.arange(1,self.K+1)+prefix[self.e]-prefix[self.s]
        return cost

    def add(self,mask):
        v,k=np.where(mask&(self.where==-1))
        n=len(v)
        if not n:return 0
        costs=self.w[v]*(k+1)
        indices=v
        starts=np.arange(n+1,dtype=np.int32)
        if self.rows:
            t,tiers=np.asarray(self.rows).T
            indexes=[np.flatnonzero(tiers==ki) for ki in range(self.K)]
            data=[]
            for i,j,z in zip(v,self.e[v],k):
                ix=indexes[z]
                hit=ix[(t[ix]>=self.s[i])&(t[ix]<j)]
                data.append(np.r_[i,self.n+hit])
            indices=np.concatenate(data)
            starts=np.r_[0,np.cumsum([len(x) for x in data])]
        ok=self.h.addCols(n,costs,np.zeros(n),np.full(n,highspy.kHighsInf),len(indices),starts,indices,np.ones(len(indices)))
        assert ok==highspy.HighsStatus.kOk
        self.where[v,k]=len(self.v)+np.arange(n)
        self.v=np.r_[self.v,v.astype(np.int32)]
        self.k=np.r_[self.k,k.astype(np.int32)]
        self.cost=np.r_[self.cost,costs]
        self.a=self.s[self.v]; self.b=self.e[self.v]
        self.by=[np.flatnonzero(self.k==j) for j in range(self.K)]
        self.old=self.where[np.arange(self.n),self.z]
        return n

    def cuts(self,points):
        bounds=[]; indices=[]; ptr=[0]
        for t,k in points:
            if self.covered[t,k]:continue
            self.covered[t,k]=True
            ix=self.by[k]
            active=ix[(self.a[ix]<=t)&(t<self.b[ix])]
            if len(active)<=self.cap[k] and not self.rows:
                # A nonviolable row can become relevant after more columns.
                self.covered[t,k]=False
                continue
            bounds.append(self.cap[k]); indices.append(active)
            ptr.append(ptr[-1]+len(active))
            self.rows.append((int(t),int(k)))
        n=len(bounds)
        if n:
            status=self.h.addRows(n,np.full(n,-highspy.kHighsInf),bounds,ptr[-1],ptr,np.concatenate(indices),np.ones(ptr[-1]))
            assert status==highspy.HighsStatus.kOk
        return n

    def separate(self,x):
        bad=[]
        for k,ix in enumerate(self.by):
            freq=np.bincount(self.a[ix],weights=x[ix],minlength=self.T+1)-np.bincount(self.b[ix],weights=x[ix],minlength=self.T+1)
            use=freq.cumsum()[:self.T]
            hit=np.flatnonzero((use>self.cap[k]+1.e-6)&(~self.covered[:,k]))
            if len(hit):
                groups=np.split(hit,np.flatnonzero(np.diff(hit)>1)+1)
                for g in groups:
                    loc=g[use[g].argmax()]
                    bad.append((loc,k))
                    if len(g)>=100:bad.extend((t,k) for t in g[::max(100,len(g)//4)])
        return self.cuts(bad)

    def solve(self,rent,tol,penalty,limit,full):
        costs=self.cost_matrix(rent)
        allow=(costs<=costs.min(1,keepdims=True)+tol+1.e-7)
        allow[np.arange(self.n),self.z]=True
        self.add(allow)
        # One or more cuts for every positively priced congestion peak.
        peaks=rent>1e-8
        if peaks.sum()>13000:
            peaks &= (rent>=np.roll(rent,1,axis=0))&(rent>=np.roll(rent,-1,axis=0))
            if peaks.sum()>13000:
                r=np.where(peaks,rent,0)
                peaks &= r>=np.partition(r.ravel(),-12000)[-12000]
        self.cuts(zip(*np.where(peaks)))
        return self.optimize(penalty,limit,full)

    def optimize(self,penalty,limit,full):
        prev=-1
        h=self.h
        for it in range(160):
            if prev!=len(self.cost):
                h.changeColsCost(len(self.cost),np.arange(len(self.cost)),self.cost+penalty*(self.z[self.v]!=self.k))
                prev=len(self.cost)
            remaining=limit-(perf_counter()-self.start)
            if remaining<=0:break
            h.setOptionValue('time_limit',h.getRunTime()+remaining)
            h.run()
            if h.getModelStatus()!=highspy.HighsModelStatus.kOptimal:
                print(h.getModelStatus(),flush=True)
                break
            sol=h.getSolution()
            x=np.asarray(sol.col_value)
            bad=self.separate(x)
            added=0
            frac=int(((x>1.e-6)&(x<1-1.e-6)).sum())
            if not bad:
                dual=np.asarray(sol.row_dual)
                prices=np.zeros((self.T,self.K))
                if self.rows:
                    times,tiers=np.asarray(self.rows).T
                    prices[times,tiers]=np.maximum(0,-dual[self.n:])
                self.last=prices
                if full:
                    mat=self.cost_matrix(prices)+penalty*(np.arange(self.K)!=self.z[:,None])
                    add=mat<dual[:self.n,None]-1.e-6
                    added=self.add(add)
            info=dict(seconds=round(perf_counter()-self.start,4),lp=float(self.cost[:len(x)]@x),
                columns=len(self.v),rows=len(self.rows),violations=bad,added=added,frac=frac)
            self.history.append(info)
            if it%10==0 or (not bad and not added):print(info,flush=True)
            if not bad and not added:return x
        return None

    def round(self,x,limit):
        if x is None:return
        if not np.any((x>1.e-6)&(x<1-1.e-6)):
            yield self.realize(x)
            return
        prev=self.last
        for step in range(80):
            mask=(x>1.e-6)&(x<1-1.e-6)&(self.k!=self.z[self.v])
            if not mask.any():break
            candidates=np.flatnonzero(mask)
            remove=candidates[np.argsort(x[candidates])[:max(1,len(candidates)//12)]]
            self.h.changeColsBounds(len(remove),remove,np.zeros(len(remove)),np.zeros(len(remove)))
            x=self.optimize(.00005,limit,False)
            self.last=prev
            if x is None:break
            if not np.any((x>1.e-6)&(x<1-1.e-6)):
                yield self.realize(x)
                return

    def realize(self,x):
        active=x>.5
        z=self.z.copy()
        z[self.v[active]]=self.k[active]
        assert int(active.sum())==self.n and int(self.w@(z+1))==round(self.cost@x)
        p=self.p.clone()
        p.assignment=core.color_tiers(p,z+1)
        return core.emit(p)

def certify(body,prices,base):
    digest=sha256(body).hexdigest()
    items=[]
    for t,k in zip(*np.where(prices>1e-8)):
        frac=Fraction(float(prices[t,k])).limit_denominator(10000)
        if frac:items.append([int(k+1),int(t),frac.numerator,frac.denominator])
    cert={'ir_sha256':digest,'modeled_tiers':int(prices.shape[1]),'capacity_prices':items}
    text=body.decode()
    intervals,_,gaps=_trace(text)
    lower=_dual_bound(intervals,gaps,cert)
    actual=core.verify_ir(text)['score']
    if lower>actual:raise AssertionError('Invalid bound')
    print('Exact lower bound',str(lower),'for',actual,flush=True)
    base.mkdir(exist_ok=True,parents=True)
    (base/(digest[:16]+".certificate.json")).write_text(json.dumps(cert,separators=(',',':'))+'\n')
    (base/(digest[:16]+".rents")).write_text("".join(f"{z} {t} {n/d:.12g}\n" for z,t,n,d in items))
    return lower

def fit(key,source,tag,tol,penalty,limit,full,rounding,write):
    start=perf_counter()
    with A.connect(True) as db:
        parent=A.identify(db,key)
        source=A.identify(db,source or parent)
    raw=A.fetch(parent)
    p=core.parse_ir(raw.decode())
    K=max(28,max(core.cost(a) for a in p.assignment.values())+1)
    w=A.WORK/'pricefit'/tag
    w.mkdir(exist_ok=True,parents=True)
    path=A.WORK/'certs'/(source[:16]+'.certificate.json')
    if source==A.SEED_ID:path=A.SEED.with_suffix('.certificate.json')
    if path.exists():
        rent=transfer(core.parse_ir(A.fetch(source).decode()),p,json.loads(path.read_bytes())['capacity_prices'],K)
    else:
        approx=estimate.predict(p,750,.0016)
        rent=np.pad(approx,((0,0),(0,K-approx.shape[1])))
    m=Master(p,K)
    x=m.solve(rent,tol,penalty,limit,full)
    receipt=None
    lp=None if x is None else float(x@m.cost)
    if x is not None and rounding:
        for body in m.round(x,limit):
            receipt=A.submit(body,parent,'allocation','Refit the entire program using prices from a nearby trace. Recheck every lifetime against physical capacity.',perf_counter()-start)
            print(receipt,flush=True)
    if write and m.last is not None:
        certify(raw,m.last,w)
        if receipt and receipt['sha']!=parent:certify(A.fetch(receipt['sha']),m.last,w)
    (w/'steps.json').write_text(json.dumps(dict(parent=parent,source=source,receipt=receipt,lp=lp,steps=m.history),indent=2)+'\n')
    return receipt

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument('key')
    p.add_argument('tag')
    p.add_argument('--source')
    p.add_argument('--tol',type=float,default=0.)
    p.add_argument('--penalty',type=float,default=0.)
    p.add_argument('--limit',type=float,default=100.)
    p.add_argument('--full',action='store_true')
    p.add_argument('--rounding',action='store_true')
    p.add_argument('--write',action='store_true')
    fit(**vars(p.parse_args()))
