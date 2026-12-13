"""Generate prediction tapes before scoring. Run from this submission's directory."""
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from reference import predict
from traffic import verify


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def write(p, x):
    p.write_text(json.dumps(x, indent=2, allow_nan=False)+'\n', encoding='ascii', newline='\n')


def main():
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['predict','score','controls'])
    p.add_argument('source',type=Path,help='mnist/code directory')
    p.add_argument('raw',type=Path,help='directory with the original MNIST train gzip files')
    p.add_argument('out',type=Path,help='directory with program.json, grid.json and run.bin')
    p.add_argument('vm',type=Path)
    args=p.parse_args()
    sys.path.insert(0,str(args.source.resolve()))
    import data
    out=args.out
    grid=json.loads((out/'grid.json').read_bytes())
    assert grid['program_sha256']==hashlib.sha256(json.dumps(
        json.loads((out/'program.json').read_bytes()),sort_keys=True,separators=(',',':')).encode()).hexdigest()
    assert grid['energy_fj']<186854673900 and grid['cycles']<2047716289
    profile=data.PROFILES['medium-error-targets-v1']['medium']
    assert profile==dict(size=9,train_count=10000,test_count=10000,train_source='train',
                         test_source='train',train_offset=0,test_offset=10000)
    def source(which):
        name,md5=data.SOURCES[which]
        file=args.raw/name
        assert data.file_hash(file,'md5')==md5
        return data.read_idx(file,60000,which=='train_images')
    labels=source('train_labels')
    if args.action!='score':
        pixels=source('train_images')
    def images(index):
        x=data.area_resize(pixels[index].astype('f')/np.float32(255),9)
        return np.clip(x,0,1)
    def vm(x,y,q,trace=False):
        tape=out/'scratch.in'
        pred=out/'scratch.out'
        tape.write_bytes(x.astype('<f4').tobytes()+y.astype('<u4').tobytes()+q.astype('<f4').tobytes())
        cmd=[args.vm.resolve(),out/'run.bin',tape,pred]
        if trace:
            cmd.append(out/'visits.bin')
        subprocess.run(cmd,check=True)
        g=np.fromfile(pred,dtype='<u4')
        assert g.shape==(10000,) and g.max()<10
        alt=predict(x,y,q)
        assert np.array_equal(alt,g)
        if trace:
            write(out/'independent-cost.json',verify(grid,out/'visits.bin'))
        return g

    partition=np.random.default_rng(831074).permutation(60000)
    development=partition[:20000]
    reserved=partition[20000:40000]
    assert np.intersect1d(development,reserved).size==0
    draws={'holdout':reserved}
    for seed in range(6184901,6184912):
        order,_=data.source_permutations(seed=seed)
        draws[str(seed)]=order[:20000]

    if args.action=='controls':
        x=images(development[:10000])
        y=labels[development[:10000]]
        q=images(development[10000:])
        orig=vm(x,y,q)
        shifted=vm(x,(y+1)%10,q)
        assert np.array_equal((orig+1)%10,shifted)
        constant=vm(x,np.full_like(y,7),q)
        assert np.all(constant==7)
        blank=vm(np.zeros_like(x),np.arange(10000)%10,np.zeros_like(q))
        assert np.all(blank==0)
        write(out/'controls.json',dict(development_correct=int((orig==labels[development[10000:]]).sum()),
              rotated_agreement=int((shifted==(orig+1)%10).sum()),single_class_7=int((constant==7).sum()),
              first_tie=int((blank==0).sum()),size=10000))
        return

    if args.action=='predict':
        manifest={'program':grid['program_sha256'],'bytecode':digest(out/'run.bin'),
                  'raw_images':digest(args.raw/data.SOURCES['train_images'][0]),
                  'raw_labels':digest(args.raw/data.SOURCES['train_labels'][0]),
                  'learner_seed':None,'draws':{}}
        for key,ids in draws.items():
            assert np.unique(ids).size==20000
            fit,query=ids[:10000],ids[10000:]
            x,y,q=images(fit),labels[fit],images(query)
            g=vm(x,y,q,trace=key=='6184901')
            np.save(out/(key+'.npy'),g)
            manifest['draws'][key]={'matches':len(g),'hashes':{
                k:data.array_hash(v) for k,v in dict(train_indices=fit, test_indices=query,
                    train_images=x,train_labels=y,test_images=q,predictions=g).items()}}
            print(key,'matched',len(g),flush=True)
        write(out/'predictions.json',manifest)
        return

    frozen=json.loads((out/'predictions.json').read_bytes())
    assert frozen['program']==grid['program_sha256'] and frozen['bytecode']==digest(out/'run.bin')
    assert list(frozen['draws'])==list(draws)
    for key in draws:
        pred=np.load(out/(key+'.npy'),allow_pickle=False)
        assert data.array_hash(pred)==frozen['draws'][key]['hashes']['predictions']
    records={}
    for key,ids in draws.items():
        query=ids[10000:]
        assert data.array_hash(query)==frozen['draws'][key]['hashes']['test_indices']
        gold=labels[query]
        np.savez(out/'medium.npz',test_labels=gold)
        got=json.loads(subprocess.check_output([sys.executable,'-B',args.source/'evaluate.py','--tier','medium',
                '--error-target','5','--data-dir',out,'--predictions',out/(key+'.npy')]))
        correct=int((np.load(out/(key+'.npy'),allow_pickle=False)==gold).sum())
        assert got['correct']==correct and got['total']==10000
        records[key]=correct
        write(out/(key+'.score.json'),got)
    hits=[v for k,v in records.items() if k!='holdout']
    assert len(hits)==11
    result=dict(manifest_sha256=digest(out/'predictions.json'),correct=records,qualifying_correct=sum(hits),
                total=110000,mean_percent=sum(hits)/1100,sample_sd_pp=float(np.std(hits,ddof=1)/100),
                independent_holdout_pass=records['holdout']>=9500,band_pass=sum(hits)>=104500)
    write(out/'results.json',result)
    print(result)

if __name__=='__main__':
    main()
