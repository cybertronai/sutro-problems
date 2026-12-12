"""Time historical joins offline. No new archive trials or search decisions."""
import argparse
import hashlib
import json
import platform
import statistics
import subprocess
from time import perf_counter

from matmul.submissions.search_64431 import core
from . import archive as A, stitch

class FixedOrder:
    @staticmethod
    def shuffle(order):
        """Keep trace order the same as Rust."""
        return None

def python(keys):
    t=perf_counter()
    traces=[stitch.Trace(key) for key in keys]
    score,parts,stats=stitch.shortest(traces,FixedOrder())
    ir=stitch.materialize(traces,parts)
    search=perf_counter()-t
    assert core.verify_ir(ir)['score']==score
    elapsed=perf_counter()-t
    return dict(search=search,elapsed=elapsed,sha=hashlib.sha256(ir.encode()).hexdigest(),
             score=score,states=stats["states"],parts=len(parts),passes=stats['sweeps'])

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repeat',type=int,default=3)
    parser.add_argument('--out',type=str,default=str(A.WORK/'bench_stitch.json'))
    args=parser.parse_args()
    cases=json.loads((A.HERE/'rust/stitch_cases.json').read_bytes())
    rows=[]
    with subprocess.Popen([A.HERE/'rust/target/release/stitch','--replay'],stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,text=True) as worker:
        def rust(keys):
            print(json.dumps(keys),file=worker.stdin,flush=True)
            return json.loads(worker.stdout.readline())
        for run in (python,rust):
            run(cases[0]['donors'])
        for repeat in range(args.repeat):
            for i,case in enumerate(cases):
                order=(python,rust) if (repeat+i)%2==0 else (rust,python)
                results={fn.__name__:fn(case['donors']) for fn in order}
                for v in results.values():
                    assert v['score']==case['after'],(case['id'],v)
                py,rs=results['python'],results['rust']
                assert py['states']==rs['states']
                rows.append(dict(id=case['id'],repeat=repeat,order=order[0].__name__,**results))
                print(case['id'],py['score'],round(py['elapsed'],3),round(rs['elapsed'],3),py['sha']==rs['sha'],flush=True)
        worker.stdin.close()
        if worker.wait(): raise RuntimeError("Rust replay failed")
    totals={k:{lang:sum(row[lang][k] for row in rows) for lang in ('python','rust')} for k in ('search','elapsed')}
    report=dict(cases=len(cases),runs=len(rows),python=platform.python_version(),donors=sum(len(x['donors']) for x in cases),
        repeats=args.repeat,hash_matches=sum(r['python']['sha']==r['rust']['sha'] for r in rows),
        total_seconds=totals,ratio={k:t['python']/t['rust'] for k,t in totals.items()},
        median_ratio={k:statistics.median(r['python'][k]/r['rust'][k] for r in rows) for k in totals})
    print(report)
    with open(args.out,'w') as f:json.dump(dict(**report,rows=rows),f,indent=2)

if __name__=="__main__":
    main()
