"""Verify the complete original tape and result with the official data and accuracy helpers."""
import os
for k in ('OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[k]='1'
import argparse,hashlib,importlib.util,json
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
    profile=data.PROFILES['competition-v2']['large']
    for k,v in dict(train_count=60000,test_count=10000,train_offset=0,test_offset=0,
                    train_source='train',test_source='test',size=28).items():
        if profile[k]!=v:raise ValueError('unexpected upstream tier '+k)
    bill=json.loads((args.out/'score.json').read_text())
    sel=json.loads(Path(__file__).with_name('selection.json').read_text())
    if sel['source_sha256']!=bill['source_sha256']:raise ValueError('frozen file list changed')
    for filename,checksum in sel['source_sha256'].items():
        if sha(Path(__file__).with_name(filename))!=checksum:raise ValueError('source mismatch '+filename)
    for key,name in [('trace','program.bin'),('layout','layout.bin')]:
        h=sha(args.out/name)
        if h!=bill[key+'_sha256'] or h!=sel[key+'_sha256']:raise ValueError('schedule differs '+name)
    ledger=bill['ledger']
    tr,te=data.source_permutations(seed=bill['dataset_seed'])
    for name,n,idx in (('train',60000,tr),('test',10000,te)):
        if not np.array_equal(np.sort(idx),np.arange(n)):raise ValueError('incomplete source split')
        if data.array_hash(idx)!=ledger[name+'_index_sha256']:raise ValueError('index hash')
    tape=np.memmap(args.out/'tape.f32',mode='r',dtype='<f4')
    if sha(args.out/'tape.f32')!=ledger['tape_sha256']:raise ValueError('tape file digest')
    offset=0
    for kind in ['train_images','train_labels','test_images','test_labels']:
        name,md5=data.SOURCES[kind]
        p=args.sources/name
        idx=tr if kind.startswith('train')else te
        if data.file_hash(p,'md5')!=md5 or sha(p)!=ledger['source_archive_sha256'][name]:
            raise ValueError('source mismatch '+kind)
        images=kind.endswith('images')
        x=data.read_idx(p,len(idx),images)[idx]
        if kind=='test_labels':
            labels=x
            if data.array_hash(labels.astype(np.uint8))!=bill['test_labels_sha256']:
                raise ValueError('reference label digest')
            continue
        x=x.astype(np.float32)
        if images:x=data.area_resize(x/np.float32(255),28)
        end=offset+x.size
        if not np.array_equal(tape[offset:end].view('<u4'),x.ravel().view('<u4')):
            raise ValueError('input bits differ for '+kind)
        if data.array_hash(x)!=ledger['inputs_sha256'][kind]:raise ValueError('tape segment digest')
        offset=end
    if offset!=len(tape):raise ValueError('input suffix')
    p=args.out/'prediction.f32'
    if sha(p)!=ledger['prediction_sha256']:raise ValueError('prediction digest')
    pred=np.fromfile(p,dtype='<f4')
    if not np.isin(pred,np.arange(10)).all():raise ValueError('invalid output')
    result=score.score_predictions(pred.astype(np.int64),labels)
    correct,total=result['correct'],result['total']
    if (correct,total)!=(bill['correct'],bill['total']) or total!=10000:
        raise ValueError('reference score mismatch')
    threshold=score.accuracy_target_status(correct,total,'99')
    if threshold['meets_accuracy_target']!=bill['qualified']:raise ValueError('qualification mismatch')
    report=dict(correct=correct,total=total,threshold=threshold,
                tape_identical=True,tape_words=offset,
                official_splits=['train','test'],development_source='train',
                upstream_data_sha256=sha(args.upstream_data),
                upstream_eval_sha256=sha(args.upstream_evaluator))
    with (args.out/'upstream.json').open('x')as f:
        json.dump(report,f,indent=2,sort_keys=True)
        f.write('\n')
    print(correct,total,threshold)
if __name__=='__main__':main()
