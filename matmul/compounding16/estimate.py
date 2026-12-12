"""Generate approximate capacity prices for fast comparison of new layouts."""
import argparse
import subprocess
import tempfile
from pathlib import Path
import numpy as np
from matmul.submissions.search_64431 import core
from . import archive as A

def predict(p,iterations,scale,verbose=False):
    lives=core.lifetimes(p)
    T=len(p.ops)+1
    with tempfile.TemporaryDirectory() as d:
        src,out=Path(d)/'ranges',Path(d)/'costs'
        src.write_text(f'{len(lives)} {T}\n'+''.join(f'{a} {b} {w}\n' for a,b,w in lives.values()))
        res=subprocess.run([A.WORK/'estimate',str(iterations),str(scale),src,out],capture_output=True,check=True)
        if verbose:print(res.stderr.decode())
        prices=np.fromfile(out,dtype=np.float64).reshape(T,28)
    return prices

def reduced(p,prices):
    prefix=np.pad(prices.cumsum(0),((1,0),(0,0)))
    s,e,w=np.asarray(list(core.lifetimes(p).values())).T
    k=np.arange(1,prices.shape[1]+1)
    cost=w[:,None]*k+prefix[e]-prefix[s]
    low=cost.min(1)
    return float(low.sum()-prefix[-1]@(2*k-1)),cost-low[:,None]

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("key")
    parser.add_argument("--steps",type=int,default=300)
    parser.add_argument("--scale",type=float,default=.001)
    args=parser.parse_args()
    p=core.parse_ir(A.fetch(args.key).decode())
    q=predict(p,args.steps,args.scale,True)
    bound,rc=reduced(p,q)
    z=[core.cost(i) for i in p.assignment.values()]
    print(bound,np.sum(rc<=.2),np.sum(rc<=1.5),np.sum(rc[np.arange(len(z)),np.array(z)-1]>.5),np.sum(q>1e-5),np.sum(q>.1))
