"""Generate index permutations, keep verified children, then refit a diverse subset."""
from __future__ import annotations
import argparse
import json
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from . import archive as A

def refit(job):
    from matmul.constructive16.panel_search.iterate import fit
    source, target, lo, width, parent=job
    start=time.monotonic()
    res=fit((source,target,lo,26,width,1.5))
    result=A.submit(target.with_suffix('.ir').read_bytes(),parent,'boundary',
                    f'Refit address tiers {lo}–26, allowing a move of up to {width} tiers.',
                    time.monotonic()-start)
    return dict(result=result,lp=res['lp'],cpu=res['cpu_s'])

def run(key,stride,offset,count,jobs,refits):
    from matmul.constructive16.product_matching.islands import signature
    with A.connect(True) as db:
        parent=A.identify(db,key)
    w=A.WORK / 'cuts' / f'{parent[:12]}-{stride}-{offset}-{time.time_ns()}'
    w.mkdir(parents=True)
    source=w/'parent.ir'
    source.write_bytes(A.fetch(parent))
    menu=w/'menu'
    clock=time.monotonic()
    probe=subprocess.run([A.WORK/'boundary_match',source,menu,str(stride),str(offset),'9',str(count),A.SEED.with_suffix('.rents')],text=True,check=True,capture_output=True)
    print('scan',probe.stdout.strip(),flush=True)
    rows=[]
    for line in (menu/'offers.tsv').read_text().splitlines():
        row=line.split()
        f=menu/(row[0]+'.ir')
        cut,axis=int(row[2]),int(row[3])
        note=f"Match {['row','column','inner'][axis]} indices across instruction {cut:,} and reassign addresses."
        res=A.submit(f.read_bytes(),parent,'boundary',note)
        if res['score']!=int(row[1]):
            raise ValueError(f'Native mismatch {res}')
        rows.append((res['score'],float(row[-1]),cut,axis,f,res['sha']))
        print('child',row[0],res['score'],res['status'],res['sha'][:10],flush=True)
    seen={signature(source.read_text())}
    todo=[]
    for score,price,cut,axis,f,h in sorted(rows,key=lambda a:a[0]+1.25*a[1]):
        sig=signature(f.read_text())
        if sig in seen:continue
        seen.add(sig)
        todo.append((f,w/('fit-'+f.stem),6,7,h))
        if len(todo)>=refits:break
    print('refits',len(todo),flush=True)
    with ProcessPoolExecutor(jobs) as ex:
        for i,rec in enumerate(ex.map(refit,todo)):
            print('refit',i,rec,flush=True)
    print('seconds',time.monotonic()-clock,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--parent',default=A.SEED_ID)
    p.add_argument('--stride',type=int,default=21)
    p.add_argument('--offset',type=int,default=3)
    p.add_argument('--count',type=int,default=90)
    p.add_argument('--jobs',type=int,default=4)
    p.add_argument('--refits',type=int,default=24)
    a=p.parse_args()
    run(a.parent,a.stride,a.offset,a.count,a.jobs,a.refits)
