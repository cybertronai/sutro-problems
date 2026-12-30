"""Score all 11 frozen OrbitStack prediction files. Does not run or change the learner."""
from evaluate import (verify,write,json,sha,Path,SEEDS,indices,digest,raw,np,RAW,
                      SEED,VIEWS,EPOCHS,BATCH,statistics,datetime,timezone,argparse)
def score(folder,sources):
    evidence=verify(folder)
    rows=[]
    for seed in SEEDS:
        d=folder/str(seed)
        row=json.loads((d/'run.json').read_text())
        if (row['seed']!=seed or row['tape_sha256']!=sha(d/'tape.f32') or
            row['prediction_sha256']!=sha(d/'prediction.f32')):
            raise ValueError('draw mismatch')
        pred=np.fromfile(d/'prediction.f32',dtype='<f4')
        if pred.shape!=(10000,) or not np.isin(pred,np.arange(10)).all():
            raise ValueError('invalid predictions')
        rows.append(row)
    ledger=folder/'predictions.json'
    if ledger.exists():
        if json.loads(ledger.read_text())!=rows:raise ValueError('ledger mismatch')
    else:write(ledger,rows)
    _,labels=raw(sources)
    for row in rows:
        seed=row['seed'];target=labels[indices(seed)[10000:]]
        pred=np.fromfile(folder/str(seed)/'prediction.f32',dtype='<f4')
        row.update(total=len(target),correct=int((pred==target).sum()),test_labels_sha256=digest(target))
    correct=sum(d['correct']for d in rows)
    total=sum(d['total']for d in rows)
    evidence['host']['total_replay_s']=sum(d['batched_replay_s']for d in rows)
    # dataset_seeds is already a checked entry in the frozen bill.
    result=dict(method='OrbitStack',tier='MNIST-medium',error_target_pct=2,
        measured_at_utc=datetime.now(timezone.utc).isoformat(),source_archive_sha256=RAW,
        learner_seeds=dict(weights=[v.seed for v in VIEWS],shuffle_and_augmentation=SEED,
                           transforms=[v.seed+201 for v in VIEWS]),
        epochs=EPOCHS,batch=BATCH,model='Model 3, pitch 128, ISA v4',a100_energy_mJ=None,a100_time_ms=None,
        correct=correct,total=total,mean_accuracy_pct=100*correct/total,
        sample_sd_pp=statistics.stdev(100*d['correct']/d['total']for d in rows),
        required=107800,qualified=correct>=107800 and total==110000 and len(rows)==11,draws=rows,**evidence)
    write(folder/'score.json',result)
    print('Correct by draw',[d['correct'] for d in rows])
    print(f"{correct} / {total}, {result['mean_accuracy_pct']:.5f}% +/- {result['sample_sd_pp']:.5f} pp")
    print('Per complete run',result['grid']['energy_mJ'],'mJ',result['grid']['elapsed_ms'],'ms')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('sources',type=Path);p.add_argument('out',type=Path)
    args=p.parse_args()
    score(args.out.resolve(),args.sources)
