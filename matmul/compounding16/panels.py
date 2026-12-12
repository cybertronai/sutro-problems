"""Follow-up to the matched panel comparison. Give each branch the same larger windows."""
from concurrent.futures import ThreadPoolExecutor
import argparse
from . import archive as A
from .expand import expand
from matmul.submissions.search_64431 import core

PARENTS={"7+9":"e4701959ba2bc41f", "alternate 8+8":"5ccb627421a73a","original 8+8":"0e00a66b895536"}

def run(jobs,resume=False):
    A.brief("panels","active","Continue the same three trials with wider regions and priority given to early sum completion.")
    def one(spec):
        name,parent=spec
        for width,stride,budget in [(32,5,95000),(36,7,150000),(40,11,220000),(35,5,140000),(29,3,75000)]:
            if resume:
                with A.connect(True) as db:
                    prior=db.execute("SELECT child FROM attempts WHERE lane='panels' AND parent=? AND child IS NOT NULL AND note LIKE ? ORDER BY seq LIMIT 1",
                             (A.identify(db,parent),f"Extend the {name} panel search. Use {width} instructions%")).fetchone()
                if prior:
                    parent=prior[0]
                    continue
            parent=expand(parent,"panels",f"Extend the {name} panel search.",width,budget,
                 712+width,extra=-1,stride=stride,offset=width%stride,
                 jobs=jobs,exe=A.WORK/'wide_search',policy='0,1,55,1')
        return parent
    with ThreadPoolExecutor(len(PARENTS)) as pool:
        out=list(pool.map(one,PARENTS.items()))
    scores=[core.verify_ir(A.fetch(key).decode())['score'] for key in out]
    A.brief("panels","complete","Matched wide passes reached "+", ".join(f"{n:,} on {name}" for name,n in zip(PARENTS,scores))+".",out[scores.index(min(scores))])

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--jobs",default=1,type=int)
    p.add_argument("--resume",action="store_true")
    run(**vars(p.parse_args()))
