"""Compare scalar and row replay on a 50-train, 10-probe plan using training archives only."""
import os
for k in ('OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[k]='1'
import argparse,json,subprocess
from pathlib import Path
import numpy as np
from draws import load
from program import Run,count,digest,OPS
from check_batch import compile_probe,compare
HERE=Path(__file__).resolve().parent

def run(sources,d):
    d.mkdir(parents=True)
    n,t=50,10
    plan=Run(n,t)
    arch=d/'program.bin'
    layout=d/'layout.bin'
    exe=d/'trace'
    inp=d/'tape.f32'
    out=d/'prediction.f32'
    plan.save(arch)
    bill=count(plan,layout)
    source_index=np.arange(60000)
    x=load(sources,'train_images',source_index)[:n+t]
    y=load(sources,'train_labels',source_index)[:n]
    np.concatenate([x[:n].ravel(),y,x[n:].ravel()]).astype('<f4').tofile(inp)
    subprocess.run([os.environ.get('CXX','c++'),'-std=c++17','-O3','-ffp-contract=off',
                    HERE/'trace.cpp','-o',exe],check=True)
    audit=json.loads(subprocess.check_output([exe,'bill',arch,layout]))
    if audit.pop('by_op')!=[bill['op_counts'][k] for k in OPS] or any(v!=bill[k]for k,v in audit.items()):
        raise ValueError('audit mismatch')
    report=subprocess.check_output([exe,'compare',arch,inp,out],text=True).strip()
    if report!=f"exact float words {bill['reserved_words']}, predictions {t}":
        raise ValueError('unexpected scalar comparison report')
    fields=compare(compile_probe(d),arch,inp,d/'fields.f32',n)
    result=dict(source='official training split in IDX order',train=n,probe=t,grid=bill,report=report,
                trace_sha256=digest(arch),layout_sha256=digest(layout),prediction_sha256=digest(out),
                tape_sha256=digest(inp),first_step_sha256=fields)
    with (d/'preflight.json').open('x')as f:
        json.dump(result,f,indent=2,sort_keys=True)
        f.write('\n')
    print(report,fields)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('sources',type=Path)
    parser.add_argument('out',type=Path)
    args=parser.parse_args()
    run(args.sources,args.out.resolve())
