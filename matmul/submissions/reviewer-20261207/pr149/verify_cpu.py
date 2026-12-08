from pathlib import Path
import sys,hashlib,json,math,collections,random,datetime
E=Path(__file__).resolve().parent;run=E/'run';sys.path.insert(0,str(run));import matmul
p=run/'matmul/submissions/best_659.ir';b=p.read_bytes();ir=b.decode();lines=ir.splitlines();inputs=list(map(int,lines[0].split(',')));outputs=list(map(int,lines[-1].split(',')))
assert len(inputs)==32 and len(set(inputs))==32 and len(outputs)==16
assert hashlib.sha256(b).hexdigest()=='df56133a2fd8a2a9fdbf4ddafb28b67ab4f4108824b6bb14169d53c21b387658'
# Independent polynomial map and weighted-read arithmetic, without submission verifier.
mem={a:{(v,):1}for v,a in enumerate(inputs)};counts=collections.Counter();costs=collections.Counter()
for line in lines[1:-1]:
 op,rest=line.split(' ',1);v=list(map(int,rest.split(',')));dest=v[0];src=v[1:]if len(v)==3 or op=='copy'else v
 counts[op]+=1;costs[op]+=sum(math.isqrt(x-1)+1 for x in src)
 if op=='copy':value=dict(mem[src[0]])
 elif op in ('add','sub'):
  value=dict(mem[src[0]])
  for k,z in mem[src[1]].items():
   value[k]=value.get(k,0)+(z if op=='add'else-z)
   if value[k]==0:del value[k]
 elif op=='mul':
  value={}
  for ka,va in mem[src[0]].items():
   for kb,vb in mem[src[1]].items():
    k=tuple(sorted(ka+kb));assert len(k)<=2;value[k]=value.get(k,0)+va*vb
 else:raise AssertionError(op)
 mem[dest]=value
costs['output']=sum(math.isqrt(x-1)+1 for x in outputs)
for i in range(4):
 for j in range(4):assert mem[outputs[4*i+j]]=={(4*i+k,16+4*k+j):1 for k in range(4)}
assert dict(counts)=={'mul':64,'copy':25,'add':48};assert dict(costs)=={'mul':227,'copy':121,'add':260,'output':51};assert sum(costs.values())==659
assert matmul.score_4x4(ir)==659
basis=0
for u in range(16):
 for v in range(16):
  a=[int(i==u)for i in range(16)];bb=[int(i==v)for i in range(16)];want=[sum(a[4*i+k]*bb[4*k+j]for k in range(4))for i in range(4)for j in range(4)];got,cost=matmul._simulate(ir,a+bb);assert got==want and cost==659;basis+=1
rng=random.Random(20261207149)
for _ in range(100):
 a=[rng.randrange(-1000,1001)for _ in range(16)];bb=[rng.randrange(-1000,1001)for _ in range(16)];want=[sum(a[4*i+k]*bb[4*k+j]for k in range(4))for i in range(4)for j in range(4)];assert matmul._simulate(ir,a+bb)==(want,659)
old=matmul.score_4x4((run/'matmul/submissions/best_667.ir').read_text());assert old==667
out={'status':'PASS','pr':149,'reviewed_head':'d6c1074d801109abd7c635f8a9541485c43bf4ce','base':'2e7514dbf44f3c290f50ca043bc85e8ab117adf8','ir_sha256':hashlib.sha256(b).hexdigest(),'independent_exact_polynomial_outputs':16,'trusted_main_symbolic_scorer_cost':659,'independent_weighted_cost':659,'counts':dict(counts),'cost_breakdown':dict(costs),'basis_pairs':basis,'additional_signed_integer_cases':100,'prior_record_recomputed':old,'limitations':'v0 exact integer polynomial semantics and static read-cost model; no measured physical energy claim.','created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()}
(E/'verification.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
