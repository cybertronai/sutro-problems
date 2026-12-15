"""Precommit inputs, predict without test labels, then score completed sets."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import numpy as np

ROOT = Path(__file__).resolve().parent
UPSTREAM = Path(sys.argv[2]).resolve()
RAW, RUN = Path(sys.argv[3]), Path(sys.argv[4])
sys.path.insert(0, str(UPSTREAM/'code'))
import data
import evaluate

PARTITION = 391215
PROFILE = 'medium-error-targets-v1'
SEEDS = dict(holdout=['reserved'], qualifying=list(range(7153001, 7153012)),
             fresh=list(range(8153001, 8153012)))
N = 10000
ORDER = np.random.Generator(np.random.PCG64(PARTITION)).permutation(60000)
DEV = ORDER[:2*N]
RESERVED = ORDER[2*N:4*N]
assert not np.intersect1d(DEV, RESERVED).size
assert data.PROFILES[PROFILE]['medium'] == dict(
    size=9, train_count=N, test_count=N, train_source='train',
    test_source='train', train_offset=0, test_offset=N)
assert __debug__, 'Run with assertions enabled'


def hash_bytes(value):
    return hashlib.sha256(value).hexdigest()


def sha(path):
    return hash_bytes(path.read_bytes())


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n', encoding='ascii', newline='\n')


def read(path):
    return json.loads(path.read_bytes())


def source(name):
    fn, md5 = data.SOURCES['train_'+name]
    file = RAW/fn
    assert data.file_hash(file, 'md5') == md5
    return file


def ids(seed):
    if seed == 'reserved':
        a = RESERVED
    else:
        a = data.source_permutations(seed=seed)[0][:2*N]
        child = np.random.SeedSequence(seed).spawn(1)[0]
        assert np.array_equal(a, np.random.default_rng(child).permutation(60000)[:2*N])
    assert len(np.unique(a)) == 2*N
    return a


def split_hashes(order):
    return {name: hash_bytes(v.astype('<i8').tobytes())
            for name, v in [('train', order[:N]), ('test', order[N:])]}


def freeze():
    grid = read(RUN/'grid.json')
    raw_program = json.dumps(read(RUN/'program.json'), sort_keys=True, separators=(',', ':')).encode()
    assert grid['program_sha256'] == hash_bytes(raw_program)
    assert grid['energy_fj'] < 1533903647390828 and grid['cycles'] < 12423113281675
    shared = UPSTREAM/'submissions'/'grid-mlp-scoring-20260912'
    return dict(profile=PROFILE, partition=PARTITION, development=split_hashes(DEV),
                target=3, minimum=[9700, 106700, 106700], seeds=SEEDS,
                learner=grid['configuration'], program_sha256=grid['program_sha256'],
                version=np.__version__, sources={source(k).name: sha(source(k)) for k in ('images', 'labels')},
                code={name: sha(ROOT/name) for name in
                      ['eval_runs.py', 'grid.py', 'audit.py', 'emit.py', 'reference.cpp']},
                upstream={p.name: sha(p) for p in [UPSTREAM/'code'/'data.py', UPSTREAM/'code'/'evaluate.py',
                                                   shared/'score.py', shared/'affine.py']},
                order={str(seed): split_hashes(ids(seed)) for group in SEEDS.values() for seed in group})


def execute(train, labels, test):
    tape = RUN/'input.bin'
    assert len(labels) == len(train) == len(test) == N
    tape.write_bytes(train.astype('<f4').tobytes()+labels.astype('<u4').tobytes()+test.astype('<f4').tobytes())
    assert tape.stat().st_size == 1630000*4
    for name in ('replay', 'ref'):
        subprocess.run([Path(sys.argv[5 if name == 'replay' else 6]).resolve(),
                        tape, RUN/(name+'.pred'), RUN/(name+'.weights')], check=True)
    for suffix, length in [('.pred', N), ('.weights', 10*N)]:
        p = RUN/('replay'+suffix)
        assert p.stat().st_size == 4*length
        assert p.read_bytes() == (RUN/('ref'+suffix)).read_bytes()
    pred = np.fromfile(RUN/'replay.pred', dtype='<u4')
    assert np.max(pred)<10
    return pred, dict(input=sha(tape), predictions=sha(RUN/'replay.pred'),
                      coefficients=sha(RUN/'replay.weights'))


def labels():
    return data.read_idx(source('labels'), 60000, False)


def images():
    return data.read_idx(source('images'), 60000, True)


def resize(raw, indices):
    x = raw[indices].astype(np.float32)/np.float32(255)
    return np.clip(data.area_resize(x, 9), 0, 1)


def controls():
    x, y = images(), labels()
    tr, te = resize(x, DEV[:N]), resize(x, DEV[N:])
    train_labels = y[DEV[:N]]
    checks = {}
    for key, lab in [('regular', train_labels), ('shuffled', np.random.default_rng(413).permutation(train_labels))]:
        prediction, digests = execute(tr, lab, te)
        correct = int((prediction == y[DEV[N:]]).sum())
        checks[key] = dict(correct=correct, **digests)
    assert checks['regular']['correct'] >= 9725 and checks['shuffled']['correct'] < 1500
    assert not evaluate.accuracy_target_status(106699, 110000, '97')['meets_accuracy_target']
    assert evaluate.accuracy_target_status(106700, 110000, '97')['meets_accuracy_target']
    write(RUN/'controls.json', checks)
    print({k: v['correct'] for k, v in checks.items()})


def predict(group):
    k = list(SEEDS).index(group)
    if k:
        assert read(RUN/(list(SEEDS)[k-1]+'.json'))['pass']
    raw, y = images(), labels()
    info = {}
    for seed in SEEDS[group]:
        index = ids(seed)
        tr, te = resize(raw, index[:N]), resize(raw, index[N:])
        lab = y[index[:N]]
        pred, hashes = execute(tr, lab, te)
        np.save(RUN/(str(seed)+'.npy'), pred)
        info[str(seed)] = dict(train_images=data.array_hash(tr), test_images=data.array_hash(te),
                               train_labels=data.array_hash(lab), **hashes)
        print(group, seed, 'all weights and predictions agree', flush=True)
    write(RUN/(group+'-predictions.json'), info)


def score(group):
    infos = read(RUN/(group+'-predictions.json'))
    assert list(infos) == [str(s) for s in SEEDS[group]]
    for key, info in infos.items():
        assert hash_bytes(np.load(RUN/(key+'.npy')).astype('<u4').tobytes()) == info['predictions']
    counts = []
    draws = []
    y = labels()
    for seed in SEEDS[group]:
        order = ids(seed)
        truth = y[order[N:]]
        np.savez(RUN/'medium.npz', test_labels=truth)
        path = RUN/(str(seed)+'.npy')
        completed = subprocess.run([sys.executable, '-B', UPSTREAM/'code'/'evaluate.py',
                                    '--tier', 'medium', '--error-target', '3', '--data-dir', RUN,
                                    '--predictions', path], check=True, stdout=subprocess.PIPE)
        official = json.loads(completed.stdout)
        count = int(np.count_nonzero(np.load(path) == truth))
        assert official['correct'] == count and official['total'] == N and official['required_correct'] == 9700
        counts.append(count)
        draws.append(dict(seed=seed, correct=count, test_labels=data.array_hash(truth), **infos[str(seed)]))
    total = len(counts)*N
    status = evaluate.accuracy_target_status(sum(counts), total, '97')
    res = dict(draws=draws, total=total, correct=sum(counts), mean_percent=100*sum(counts)/total,
               sample_sd_pp=float(np.std(counts, ddof=1)*100/N) if len(counts)>1 else None, **status)
    res['pass'] = status['meets_accuracy_target'] and sum(counts) >= (9700 if group=='holdout' else 106700)
    write(RUN/(group+'.json'), res)
    print(group, counts, res['correct'], res['mean_percent'], res['sample_sd_pp'], res['pass'])
    assert res['pass']


def overlap():
    groups = [('development', DEV)] + [(seed, ids(seed)) for group in SEEDS.values() for seed in group]
    def table(a, b):
        am = np.zeros((len(groups), 60000), 'i4')
        bm = np.zeros_like(am)
        for i, (_, ix) in enumerate(groups):
            am[i, ix[a*N:(a+1)*N]] = 1
            bm[i, ix[b*N:(b+1)*N]] = 1
        return (am@bm.T).tolist()
    rows = dict(order=[seed for seed, _ in groups], train_train=table(0, 0),
                test_test=table(1, 1), train_test=table(0, 1))
    assert not any(np.diag(rows['train_test']))
    write(RUN/'overlap.json', rows)


if __name__ == '__main__':
    action = sys.argv[1]
    lock = RUN/'freeze.json'
    if action == 'controls':
        controls()
    elif action == 'freeze':
        assert not lock.exists()
        write(lock, freeze())
        overlap()
        print('locked', sha(lock))
    else:
        assert freeze() == read(lock)
        op, group = action.split('-')
        {'predict': predict, 'score': score}[op](group)

