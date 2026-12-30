"""Recheck a completed run with Sutro's unmodified dataset and scoring helpers."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import numpy as np


def load_module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('sources',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('upstream_data',type=Path)
    parser.add_argument('upstream_evaluator',type=Path)
    args=parser.parse_args()
    data=load_module('sutro_data',args.upstream_data)
    score=load_module('sutro_evaluator',args.upstream_evaluator)
    rows=json.loads((args.out/'score.json').read_text())['draws']
    x=data.read_idx(args.sources/'train-images-idx3-ubyte.gz',60000,True)
    y=data.read_idx(args.sources/'train-labels-idx1-ubyte.gz',60000,False)
    union=set()
    results=[]
    for item in rows:
        seed=item['seed']
        d=args.out/str(seed)
        perm=data.source_permutations(seed=seed)[0][:2000]
        union.update(perm.tolist())
        if len(set(perm))!=2000:
            raise ValueError('non-disjoint draw')
        pixels=data.area_resize(x[perm].astype(np.float32)/np.float32(255),3)
        tape=np.r_[pixels.ravel(),y[perm[:1000]]].astype('<f4')
        if tape.tobytes()!=(d/'tape.f32').read_bytes():
            raise ValueError('input mismatch against upstream')
        pair={'train_index':perm[:1000],'test_index':perm[1000:],
              'train_x':pixels[:1000],'test_x':pixels[1000:],
              'train_labels':y[perm[:1000]],'test_labels':y[perm[1000:]]}
        for k,arr in pair.items():
            # The source IDX digest in score.json uses one unsigned byte per label.
            # Sutro's reader widens labels to int64. Preserve the wider digest too.
            checked=arr.astype(np.uint8) if k.endswith('_labels') else arr
            if data.array_hash(checked)!=item[k+'_sha256']:
                raise ValueError('draw checksum mismatch: '+k)
        pred=np.fromfile(d/'prediction.f32',dtype='<f4')
        if not np.isin(pred,np.arange(10)).all():
            raise ValueError('invalid prediction')
        val=score.score_predictions(pred.astype(np.int64),y[perm[1000:]])
        if (val['correct'],val['total'])!=(item['correct'],item['total']):
            raise ValueError('score mismatch')
        results.append(dict(seed=seed,correct=val['correct'],total=val['total'],
            train_labels_i64_sha256=data.array_hash(y[perm[:1000]]),
            test_labels_i64_sha256=data.array_hash(y[perm[1000:]])))
    correct=sum(r['correct'] for r in results)
    total=sum(r['total'] for r in results)
    if len(results)!=11 or total!=11000 or len({r['seed'] for r in results})!=11:
        raise ValueError('expected eleven independent draws of 1000 predictions')
    report=dict(correct=correct,total=total,draws=results,unique_examples_across_draws=len(union),
                tapes_byte_identical=True,upstream_data_sha256=hashlib.sha256(args.upstream_data.read_bytes()).hexdigest(),
                upstream_evaluate_sha256=hashlib.sha256(args.upstream_evaluator.read_bytes()).hexdigest(),
                threshold=score.accuracy_target_status(correct,total,'67'))
    with (args.out/'upstream.json').open('x') as f:
        json.dump(report,f,indent=2,sort_keys=True)
        f.write('\n')
    print(correct,total,report['threshold'])
if __name__=='__main__':
    main()
