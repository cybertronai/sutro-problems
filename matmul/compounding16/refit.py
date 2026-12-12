"""Refit tiers on a parent even when its copy tree or arithmetic has changed."""
from pathlib import Path
import argparse
import time
from . import archive as A

def refit(key,lo,width,seconds):
    from matmul.constructive16.panel_search.prices import optimize
    with A.connect(True) as db:
        parent=A.identify(db,key)
    w=A.WORK/'refit'
    w.mkdir(exist_ok=True,parents=True)
    tag=w/f'{parent[:16]}-{lo}-{width}'
    b=A.fetch(parent).decode()
    A.brief("allocation","active",f"Reprice the new trace, allowing live values to change tiers by up to {width}.",parent)
    t=time.monotonic()
    optimize(b,list(range(lo,27)),width,seconds,str(tag))
    res=A.submit(tag.with_suffix('.ir').read_bytes(),parent,'allocation',f'Reassign live values across tiers {lo}–26, radius {width}.',time.monotonic()-t)
    print(res,flush=True)
    return res

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument('key')
    p.add_argument('--lo',default=1,type=int)
    p.add_argument('--width',default=5,type=int)
    p.add_argument('--seconds',default=5.,type=float)
    a=p.parse_args()
    refit(**vars(a))
