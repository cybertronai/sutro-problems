"""Rebuild OrbitNet and run fresh v4 learners for all eleven MNIST-medium draws."""
import os
for k in ('OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[k]='1'
import argparse,platform,statistics,subprocess,time
from datetime import datetime,timezone
from draws import indices,raw,reduce_area,digest,RAW,SEEDS
from program import Run,count,OPS,SEED,EPOCHS,BATCH,digest as sha,Path,json,np
HERE=Path(__file__).resolve().parent
ARTIFACTS=['network.py','program.py','trace.cpp','draws.py','evaluate.py']

def write(path,data):
    with Path(path).open('x') as f:
        json.dump(data,f,ensure_ascii=False,allow_nan=False,sort_keys=True,indent=2)
        f.write('\n')

def build(folder):
    trace=folder/'program.bin'
    layout=folder/'layout.bin'
    grid=folder/'trace'
    flags=['-std=c++17','-O3','-ffp-contract=off']
    cc=os.environ.get('CXX','c++')
    compiler=subprocess.check_output([cc,'--version'],text=True).splitlines()[0]
    start=time.perf_counter()
    subprocess.run([cc,*flags,HERE/'trace.cpp','-o',grid],check=True)
    compiled=time.perf_counter()
    run=Run()
    run.save(trace)
    generated=time.perf_counter()
    bill=count(run,layout)
    scored=time.perf_counter()
    audit=json.loads(subprocess.check_output([grid,'bill',trace,layout]))
    if audit.pop('by_op')!=[bill['op_counts'][k]for k in OPS]:
        raise RuntimeError('instruction counts differ')
    if not all(bill[k]==v for k,v in audit.items()):
        raise RuntimeError('independent address and schedule audit differs')
    verified=time.perf_counter()
    return dict(grid=bill,wire_audit_match=True,trace_sha256=sha(trace),layout_sha256=sha(layout),
        source_sha256={k:sha(HERE/k)for k in ARTIFACTS},
        host=dict(arch=platform.machine(),os=platform.system(),release=platform.release(),
            python=platform.python_version(),numpy=np.__version__,compiler=compiler,flags=flags,
            compile_s=compiled-start,generate_s=generated-compiled,score_s=scored-generated,
            independent_audit_s=verified-scored,build_and_score_s=verified-start))

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('sources',type=Path,help='Directory containing the two MNIST training .gz archives')
    parser.add_argument('out',type=Path,help='New reproduction directory')
    args=parser.parse_args()
    folder=args.out.resolve()
    folder.mkdir(parents=True)
    start=time.perf_counter()
    evidence=build(folder)
    write(folder/'bill.json',evidence)
    images,labels=raw(args.sources)
    rows=[]
    for seed in SEEDS:
        ids=indices(seed)
        tr,te=ids[:10000],ids[10000:]
        if np.unique(ids).size!=20000:
            raise ValueError('draw contains repeated source indices')
        pixels=reduce_area(images[ids])
        tape=np.concatenate([pixels[:10000].ravel(),labels[tr],pixels[10000:].ravel()]).astype('<f4')
        d=folder/str(seed)
        d.mkdir()
        inp=d/'tape.f32'
        out=d/'prediction.f32'
        tape.tofile(inp)
        stamp=time.perf_counter()
        subprocess.run([folder/'trace','run',folder/'program.bin',inp,out],cwd=d,check=True)
        wall=time.perf_counter()-stamp
        preds=np.fromfile(out,dtype='<f4')
        if preds.shape!=(10000,) or not np.isin(preds,np.arange(10)).all():
            raise ValueError('invalid predictions')
        row=dict(seed=seed,train_index_sha256=digest(tr),test_index_sha256=digest(te),
             train_x_sha256=digest(pixels[:10000]),test_x_sha256=digest(pixels[10000:]),
             train_labels_sha256=digest(labels[tr]),tape_sha256=sha(inp),
             prediction_sha256=sha(out),scalar_replay_s=wall)
        rows.append(row)
        write(d/'run.json',row)
        print(f'Draw {seed} completed in {wall:.2f} s',flush=True)
    # Hold all test-label lookups until every prediction file exists.
    for row in rows:
        seed=row['seed']
        target=labels[indices(seed)[10000:]]
        pred=np.fromfile(folder/str(seed)/'prediction.f32',dtype='<f4')
        row.update(total=len(target),correct=int((pred==target).sum()),test_labels_sha256=digest(target))
    correct=sum(d['correct']for d in rows)
    total=sum(d['total']for d in rows)
    evidence['host']['full_run_s']=time.perf_counter()-start
    result=dict(method='OrbitNet',tier='MNIST-medium',error_target_pct=3,
        measured_at_utc=datetime.now(timezone.utc).isoformat(),source_archive_sha256=RAW,
        dataset_seeds=SEEDS,learner_seeds=dict(weights=SEED,shuffle_and_augmentation=44001,transforms=44002),
        epochs=EPOCHS,batch=BATCH,model='Model 3, pitch 128, ISA v4',a100_energy_mJ=None,a100_time_ms=None,
        correct=correct,total=total,mean_accuracy_pct=100*correct/total,
        sample_sd_pp=statistics.stdev(100*d['correct']/d['total'] for d in rows),
        required=106700,qualified=correct>=106700 and total==110000 and len(rows)==11,draws=rows,**evidence)
    write(folder/'score.json',result)
    print('Correct by draw',[d['correct'] for d in rows])
    print(f"{correct} / {total}, {result['mean_accuracy_pct']:.5f}% +/- {result['sample_sd_pp']:.5f} pp")
    print('Per complete run',result['grid']['energy_mJ'],'mJ',result['grid']['elapsed_ms'],'ms')
if __name__=='__main__':
    main()
