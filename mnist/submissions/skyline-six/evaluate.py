"""Reproduce all eleven small-tier draws and score a fresh Skyline Six model on each."""
import os
for key in ['OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ[key]='1'
import argparse,hashlib,json,platform,statistics,subprocess,time
from pathlib import Path
from datetime import datetime,timezone
from draws import RAW,SEEDS,raw,indices,reduce_area,digest,np
from skyline import Program

HERE=Path(__file__).resolve().parent
ARTIFACTS=['skyline.py','grid.cpp','draws.py','evaluate.py','audit.py']

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def dump(path,value):
    with path.open('x') as f:
        json.dump(value,f,indent=2,sort_keys=True,allow_nan=False)
        f.write('\n')

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('sources',type=Path,help='path containing the two MNIST training .gz files')
    parser.add_argument('out',type=Path,help='new directory for the trace, maps and detailed results')
    args=parser.parse_args()
    folder=args.out.resolve()
    folder.mkdir(parents=True)
    trace=folder/'program.bin'
    grid=folder/'grid'
    flags=['-std=c++17','-O2','-ffp-contract=off']
    cc=os.environ.get('CXX','c++')
    compiler=subprocess.check_output([cc,'--version'],text=True).splitlines()[0]
    stamp=time.perf_counter()
    subprocess.run([cc,*flags,HERE/'grid.cpp','-o',grid],check=True)
    built=time.perf_counter()
    trace.write_bytes(Program().emit())
    generated=time.perf_counter()
    images,labels=raw(args.sources)
    rows=[]
    timings=[]
    common=None
    for seed in SEEDS:
        idx=indices(seed)
        tr=idx[:1000]
        te=idx[1000:]
        if len(set(idx))!=2000:
            raise ValueError('overlap within draw')
        data=reduce_area(images[idx])
        # The input contains only two pixel arrays and one training-label array.
        tape=np.concatenate([data.ravel(),labels[tr]]).astype('<f4')
        directory=folder/str(seed)
        directory.mkdir()
        inp=directory/'tape.f32'
        pred=directory/'prediction.f32'
        mapping=directory/'placement.csv'
        tape.tofile(inp)
        before=time.perf_counter()
        dumped=subprocess.check_output([grid,trace,inp,pred,mapping],cwd=directory)
        wall=time.perf_counter()-before
        info=json.loads(dumped)
        timings.append(info.pop('host_score_s'))
        info['placement_sha256']=sha(mapping)
        if common is None:
            common=info
        if common!=info:
            raise RuntimeError('data-dependent cost or placement')
        p=np.fromfile(pred,dtype='<f4')
        if p.shape!=(1000,) or not np.isin(p,np.arange(10)).all():
            raise ValueError('bad labels')
        rows.append(dict(seed=seed,train_index_sha256=digest(tr),test_index_sha256=digest(te),
            train_x_sha256=digest(data[:1000]),test_x_sha256=digest(data[1000:]),
            train_labels_sha256=digest(labels[tr]),tape_sha256=sha(inp),
            prediction_sha256=sha(pred),score_s=timings[-1],process_s=wall))
    # Look up test labels only for scoring after all eleven prediction files exist.
    for row in rows:
        seed=row['seed']
        target=labels[indices(seed)[1000:]]
        prediction=np.fromfile(folder/str(seed)/'prediction.f32',dtype='<f4')
        row.update(total=len(target),correct=int((prediction==target).sum()),test_labels_sha256=digest(target))
    correct=sum(d['correct'] for d in rows)
    total=sum(d['total'] for d in rows)
    secs=time.perf_counter()-stamp
    result=dict(method='Skyline Six',tier='MNIST-small',model='Model 3, pitch 128, ISA v4',
        measured_at_utc=datetime.now(timezone.utc).isoformat(),source_archive_sha256=RAW,
        learner_seed=None,dataset_seeds=SEEDS,grid=common,
        grid_energy_mJ=common['energy_fJ']/1e12,grid_time_ms=common['cycles']/1e6,
        a100_energy_mJ=None,a100_time_ms=None,correct=correct,total=total,
        mean_accuracy_pct=100*correct/total,sample_sd_pp=statistics.stdev(100*d['correct']/d['total'] for d in rows),
        required=7370,qualified=correct>=7370 and total==11000 and len(rows)==11,
        trace_sha256=sha(trace),source_sha256={n:sha(HERE/n) for n in ARTIFACTS},
        host=dict(arch=platform.machine(),os=platform.system(),release=platform.release(),
            python=platform.python_version(),numpy=np.__version__,compiler=compiler,flags=flags,
            compile_s=built-stamp,trace_generation_s=generated-built,score_mean_s=statistics.mean(timings),full_run_s=secs),
        draws=rows)
    dump(folder/'score.json',result)
    print('Correct by draw',[d['correct'] for d in rows])
    print(f"{correct} / {total}, {result['mean_accuracy_pct']:.5f}% +/- {result['sample_sd_pp']:.5f} pp")
    print('Per complete run',result['grid_energy_mJ'],'mJ',result['grid_time_ms'],'ms')
if __name__=='__main__':
    main()
