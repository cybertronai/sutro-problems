"""Rebuild OrbitAtlas, predict the official original split and score the sealed prediction file."""
import os
for k in ('OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[k]='1'
import argparse,platform,subprocess,time
from datetime import datetime,timezone
from draws import DATA_SEED,FILES,order,load,digest
from program import Run,count,OPS,SEED,EPOCHS,BATCH,digest as sha,Path,json,np
HERE=Path(__file__).resolve().parent
from setup_model import VIEWS
ARTIFACTS=['setup_model.py','rows.hpp','network.py','program.py','trace.cpp','draws.py','evaluate.py','check_batch.py','verify_upstream.py']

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
        runner_sha256=sha(grid),source_sha256={k:sha(HERE/k)for k in ARTIFACTS},
        host=dict(arch=platform.machine(),os=platform.system(),release=platform.release(),
            python=platform.python_version(),numpy=np.__version__,compiler=compiler,flags=flags,
            compile_s=compiled-start,generate_s=generated-compiled,score_s=scored-generated,
            independent_audit_s=verified-scored,build_and_score_s=verified-start))

def prepare(folder):
    folder.mkdir(parents=True)
    evidence=build(folder)
    evidence.update(dataset_seed=DATA_SEED,frozen_utc=datetime.now(timezone.utc).isoformat())
    write(folder/'bill.json',evidence)

def verify(folder):
    evidence=json.loads((folder/'bill.json').read_text())
    for key,name in [('trace','program.bin'),('layout','layout.bin'),('runner','trace')]:
        if evidence[key+'_sha256']!=sha(folder/name):
            raise ValueError('artifact changed: '+name)
    if evidence['source_sha256']!={k:sha(HERE/k) for k in ARTIFACTS} or evidence['dataset_seed']!=DATA_SEED:
        raise ValueError('configuration differs from build')
    return evidence

def predict(folder,sources):
    verify(folder)
    tr,te=order()
    raw={}
    inp=folder/'tape.f32'
    out=folder/'prediction.f32'
    tape_info={}
    with inp.open('xb') as f:
        for kind,idx in [('train_images',tr),('train_labels',tr),('test_images',te)]:
            name,_=FILES[kind]
            raw[name]=sha(sources/name)
            x=load(sources,kind,idx).astype('<f4',copy=False)
            tape_info[kind]=digest(x)
            x.tofile(f)
            del x
    if inp.stat().st_size!=4*(785*60000+784*10000):raise ValueError('tape length')
    stamp=time.perf_counter()
    subprocess.run([folder/'trace','rows',folder/'program.bin',inp,out],cwd=folder,check=True)
    wall=time.perf_counter()-stamp
    preds=np.fromfile(out,dtype='<f4')
    if preds.shape!=(10000,) or not np.isin(preds,np.arange(10)).all():
        raise ValueError('invalid prediction array')
    ledger=dict(train_index_sha256=digest(tr),test_index_sha256=digest(te),inputs_sha256=tape_info,
                tape_sha256=sha(inp),prediction_sha256=sha(out),batched_replay_s=wall,
                source_archive_sha256=raw,committed_utc=datetime.now(timezone.utc).isoformat())
    write(folder/'predictions.json',ledger)
    print('All 10,000 predictions recorded',ledger['prediction_sha256'],flush=True)
def reveal(folder,sources):
    evidence=verify(folder)
    row=json.loads((folder/'predictions.json').read_text())
    if row['tape_sha256']!=sha(folder/'tape.f32') or row['prediction_sha256']!=sha(folder/'prediction.f32'):
        raise ValueError('sealed input or prediction changed')
    tr,te=order()
    if row['train_index_sha256']!=digest(tr) or row['test_index_sha256']!=digest(te):
        raise ValueError('source order changed')
    for name,value in row['source_archive_sha256'].items():
        if sha(sources/name)!=value:raise ValueError('archive changed '+name)
    preds=np.fromfile(folder/'prediction.f32',dtype='<f4')
    if preds.shape!=(10000,) or not np.isin(preds,np.arange(10)).all():
        raise ValueError('prediction vector')
    target=load(sources,'test_labels',te)
    name=FILES['test_labels'][0]
    row['source_archive_sha256'][name]=sha(sources/name)
    correct=int((preds==target).sum())
    result=dict(method='OrbitAtlas',tier='MNIST-original',error_target_pct=1,
        measured_at_utc=datetime.now(timezone.utc).isoformat(),test_labels_sha256=digest(target),
        learner_seeds=dict(weights=[v.seed for v in VIEWS],shuffle_and_augmentation=SEED,
                           transforms=[v.seed+201 for v in VIEWS]),
        epochs=EPOCHS,batch=BATCH,model='Model 3, pitch 128, ISA v4',a100_energy_mJ=None,a100_time_ms=None,
        correct=correct,total=len(target),accuracy_pct=100*correct/len(target),
        required=9900,qualified=correct>=9900 and len(target)==10000,ledger=row,**evidence)
    write(folder/'score.json',result)
    print(f"{correct} / 10000, {result['accuracy_pct']:.2f}%")
    print('Complete run',result['grid']['energy_mJ'],'mJ',result['grid']['elapsed_ms'],'ms')
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('sources',type=Path,help='Directory of original MNIST .gz archives')
    parser.add_argument('out',type=Path,help='Fresh run directory')
    g=parser.add_mutually_exclusive_group()
    g.add_argument('--prepare',action='store_true')
    g.add_argument('--predict',action='store_true')
    g.add_argument('--score',action='store_true')
    args=parser.parse_args()
    folder=args.out.resolve()
    if args.prepare:return prepare(folder)
    if args.predict:return predict(folder,args.sources)
    if args.score:return reveal(folder,args.sources)
    prepare(folder)
    predict(folder,args.sources)
    reveal(folder,args.sources)
if __name__=='__main__':main()
