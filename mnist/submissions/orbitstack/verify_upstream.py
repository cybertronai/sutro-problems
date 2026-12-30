"""After all draws finish, replay the official medium data and score helpers."""
import os
for k in ('OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[k]='1'
import argparse,hashlib,importlib.util,json,statistics
from pathlib import Path
import numpy as np

def load_module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('sources',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('upstream_data',type=Path)
    parser.add_argument('upstream_evaluator',type=Path)
    args=parser.parse_args()
    data=load_module('sutro_data',args.upstream_data)
    score=load_module('sutro_evaluator',args.upstream_evaluator)
    profile=data.PROFILES['medium-error-targets-v1']['medium']
    for key,v in dict(train_count=10000,test_count=10000,train_offset=0,test_offset=10000,
                      train_source='train',test_source='train',size=9).items():
        if profile[key]!=v:raise ValueError('unexpected upstream profile setting '+key)
    bill=json.loads((args.out/'score.json').read_text())
    sel=json.loads(Path(__file__).with_name('selection.json').read_text())
    if sel['source_sha256']!=bill['source_sha256']:raise ValueError('source changed after selection')
    for filename,checksum in sel['source_sha256'].items():
        if sha(Path(__file__).with_name(filename))!=checksum:raise ValueError('source mismatch '+filename)
    for key in ('trace','layout'):
        if bill[key+'_sha256']!=sel[key+'_sha256']:raise ValueError('generated schedule differs')
    rows=bill['draws']
    if [r['seed'] for r in rows]!=[q['seed'] for q in sel['formal_draws']]:raise ValueError('draw schedule mismatch')
    x=data.read_idx(args.sources/'train-images-idx3-ubyte.gz',60000,True)
    y=data.read_idx(args.sources/'train-labels-idx1-ubyte.gz',60000,False)
    previous=[data.source_permutations(seed=j)[0][10000:20000] for j in range(20261230301,20261230312)]
    dev=np.random.default_rng(20261230313).permutation(np.setdiff1d(np.arange(60000),np.concatenate(previous)))
    if len(dev)!=sel['dev_pool_size'] or data.array_hash(dev)!=sel['dev_pool_sha256']:
        raise ValueError('development pool mismatch')
    blocked=set();results=[]
    for item,plan in zip(rows,sel['formal_draws']):
        seed=item['seed'];d=args.out/str(seed)
        perm=data.source_permutations(seed=seed)[0]
        tr=perm[:10000];te=perm[10000:20000]
        blocked.update(te.tolist())
        checks={'prior_dev_in_train':int(np.intersect1d(dev,tr).size),
                'prior_dev_in_test':int(np.intersect1d(dev,te).size),
                'train_test_overlap':int(np.intersect1d(tr,te).size),
                'train_index_sha256':data.array_hash(tr),
                'test_index_sha256':data.array_hash(te)}
        if any(plan[k]!=v for k,v in checks.items()):
            raise ValueError('draw differs from prespecified overlap or checksum')
        if len(set(tr)|set(te))!=20000:raise ValueError('non-disjoint draw')
        tx,vx=[np.clip(data.area_resize(x[idx].astype(np.float32)/np.float32(255),9),0,1)for idx in (tr,te)]
        tape=np.concatenate((tx.ravel(),y[tr],vx.ravel())).astype('<f4')
        if tape.tobytes()!=(d/'tape.f32').read_bytes():raise ValueError('tape mismatch')
        pair={'train_index':tr,'test_index':te,'train_x':tx,'test_x':vx,'train_labels':y[tr],'test_labels':y[te]}
        for k,arr in pair.items():
            # Original labels occupy one byte. The official IDX helper returns int64.
            a=arr.astype(np.uint8)if k.endswith('_labels')else arr
            if data.array_hash(a)!=item[k+'_sha256']:raise ValueError('draw checksum mismatch '+k)
        pred=np.fromfile(d/'prediction.f32',dtype='<f4')
        if not np.isin(pred,np.arange(10)).all():raise ValueError('invalid prediction')
        if data.array_hash(pred)!=item['prediction_sha256'] or sha(d/'tape.f32')!=item['tape_sha256']:
            raise ValueError('archive digest mismatch')
        val=score.score_predictions(pred.astype(np.int64),y[te])
        if (val['correct'],val['total'])!=(item['correct'],item['total']):raise ValueError('score mismatch')
        results.append(dict(**checks,seed=seed,correct=val['correct'],total=val['total'],
            train_labels_i64_sha256=data.array_hash(y[tr]),test_labels_i64_sha256=data.array_hash(y[te])))
    ids=np.array(sorted(blocked),dtype=np.int64)
    if len(ids)!=sel['formal_test_union'] or np.intersect1d(dev,ids).size!=sel['dev_intersection_with_formal_test_union']:
        raise ValueError('unexpected test union')
    correct=sum(r['correct']for r in results)
    total=sum(r['total']for r in results)
    if len(results)!=11 or total!=110000 or len({r['seed'] for r in results})!=11:
        raise ValueError('expected eleven draws with 10000 predictions each')
    report=dict(correct=correct,total=total,draws=results,unique_test_examples=len(ids),
          development_pool=len(dev),dev_test_overlap=int(np.intersect1d(dev,ids).size),
          sample_sd_pp=statistics.stdev(100*r['correct']/r['total']for r in results),
          tapes_byte_identical=True,upstream_data_sha256=sha(args.upstream_data),
          upstream_eval_sha256=sha(args.upstream_evaluator),
          threshold=score.accuracy_target_status(correct,total,'98'))
    with (args.out/'upstream.json').open('x') as f:
        json.dump(report,f,indent=2,sort_keys=True)
        f.write('\n')
    print(correct,total,report['threshold'])
if __name__=='__main__':
    main()
