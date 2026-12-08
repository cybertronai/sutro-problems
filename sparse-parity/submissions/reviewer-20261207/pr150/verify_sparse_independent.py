"""Independent trusted-main MASK32 verification. Runs only in an isolated, network-denied CPU process."""
from pathlib import Path
import sys,ast,collections,datetime,hashlib,importlib.util,json,math,resource,time
import numpy as np
PR=int(sys.argv[1]);E=Path(sys.argv[2]).resolve();SP=E/'run/sparse-parity';sys.path.insert(0,str(SP));sys.dont_write_bytecode=True
resource.setrlimit(resource.RLIMIT_CPU,(900,900))
import mask_sparse_parity as mp
NAME='fixed_weight_256734'if PR==150 else'projected_static40_53998';expectedcost=256734 if PR==150 else 53998;expectedlines=34922 if PR==150 else 9264
plan=json.loads((E/'verification-plan.json').read_text());src=SP/'submissions'/f'{NAME}.py';irpath=src.with_suffix('.ir');b=irpath.read_bytes();ir=b.decode('ascii');lines=ir.splitlines();start=time.monotonic()
def digest(x):return hashlib.sha256(x).hexdigest()
def save(obj):
 (E/'verification.json').write_text(json.dumps(obj,indent=2)+'\n')
# Independently reconstruct initialization, static read operands, line cap and address histogram.
inputs=list(map(int,lines[0].split(',')));outputs=list(map(int,lines[-1].split(',')));assert len(inputs)==594 and len(set(inputs))==594 and len(outputs)==32
init=set(inputs);reads=collections.Counter();ops=collections.Counter();costs=collections.Counter()
for ln in lines[1:-1]:
 op,rest=ln.split(' ',1);args=[x.strip()for x in rest.split(',')];dest=int(args[0]);assert dest>0
 if op=='set':assert -128<=int(args[1])<=255;ss=[]
 elif op=='cmp':assert args[3]in('eq','ne','lt','le','gt','ge');ss=list(map(int,args[1:3]))
 elif op=='select':ss=list(map(int,args[1:]))
 elif op in('copy','not','abs'):ss=[int(args[1])]
 elif op in('add','sub','mul','div','and','or','xor'):ss=list(map(int,args[1:]))if len(args)==3 else[dest,int(args[1])]
 else:raise AssertionError(op)
 assert all(x in init for x in ss);init.add(dest);ops[op]+=1;reads.update(ss);costs[op]+=sum(math.isqrt(x-1)+1 for x in ss)
assert all(x in init for x in outputs);reads.update(outputs);costs['output']=sum(math.isqrt(x-1)+1 for x in outputs)
assert sum(costs.values())==expectedcost and len(lines)==expectedlines and len(lines)<=mp.OP_CAP
scalar,scalarcost,nin=mp._compile_ir(ir,mp.OP_CAP);vector,vectorcost,vnin=mp._compile_vector(ir,mp.OP_CAP);assert scalarcost==vectorcost==expectedcost and nin==vnin==594
baseline_name='packedscan_beat382794_mask32'if PR==150 else'packedfrontier40_mask32';baseline=(SP/'submissions'/f'{baseline_name}.ir').read_text();basevec,basecost,_=mp._compile_vector(baseline,mp.OP_CAP);assert basecost==(382794 if PR==150 else 141218)
# Import the fully statically reviewed generator only inside sandbox. Disable suite/scoring access during regeneration.
spec=importlib.util.spec_from_file_location('candidate_generator',src);sub=importlib.util.module_from_spec(spec);sys.modules[spec.name]=sub;spec.loader.exec_module(sub)
old_suite,old_evaluate=mp.mask_suite,mp.evaluate_mask
def forbidden(*a,**kw):raise AssertionError('Generation consulted evaluation data')
mp.mask_suite=mp.evaluate_mask=forbidden
r1=(sub.generate()+'\n').encode('ascii');r2=(sub.generate()+'\n').encode('ascii');assert r1==r2==b
mp.mask_suite,mp.evaluate_mask=old_suite,old_evaluate
# Exhaustive predicate semantics via trusted signed-8-bit vector engine, independently formed popcount truth.
grid=np.stack(np.meshgrid(np.arange(64,dtype=np.int16),np.arange(64,dtype=np.int16),np.arange(64,dtype=np.int16),indexing='ij'),axis=-1).reshape(-1,3);pop=np.array([x.bit_count()for x in range(64)],dtype=np.int16);w=pop[grid].sum(axis=1)
for target in range(6):
 c=sub.Circuit()if PR==150 else sub._Circuit(n_inputs=3)
 if PR==150:c.lines=['1,2,3'];c.last=3
 cond,inv=(sub.weight_test(c,[1,2,3],target)if PR==150 else sub.weight_test_pair(c,[1,2,3],target));c.lines.append(str(cond));pred,_,_=mp._compile_vector('\n'.join(c.lines),mp.OP_CAP);out=pred(grid)[:,0];assert np.array_equal(out==0 if inv else out!=0,(w==target)|(w==target-1))
report={'status':'RUNNING_FIXED_SUITE_PLAN','pr':PR,'reviewed_head':plan['reviewed_head'],'base':plan['base'],'ir_sha256':digest(b),'generator_sha256':digest(src.read_bytes()),'harness_sha256':digest((SP/'mask_sparse_parity.py').read_bytes()),'independent_weighted_reads':expectedcost,'trusted_scalar_cost':scalarcost,'trusted_vector_cost':vectorcost,'lines':len(lines),'inputs':nin,'outputs':len(outputs),'max_address':max(init),'operand_and_exit_reads':sum(reads.values()),'counts':dict(ops),'read_cost_breakdown':dict(costs),'generation_without_suite_access_byte_identical_twice':True,'exhaustive_predicates':{'targets':6,'triples_per_target':len(grid),'all_pass':True},'suites':[],'diagnostics':[],'scope':'Static-model CPU verification only; exact-match MASK32 recovery, not physical GPU energy; deterministic new reviewer keys fixed before evaluation.','commands':'commands.json'}
save(report);print('REGEN+PREDICATES PASS',PR,flush=True)
for row in plan['suites']:
 key=row['key'];ins,masks,meta=mp.mask_suite(suite_key=key,n_secrets=row['n_secrets'],repetitions=8);out=vector(ins);old=basevec(ins);hits=np.all(out==masks,axis=1);bhits=np.all(old==masks,axis=1);miss=np.flatnonzero(~hits).tolist();bhmiss=np.flatnonzero(~bhits).tolist();assert out.shape==masks.shape and np.all((out==0)|(out==1))
 si={'key':key,'n':len(ins),'successes':int(hits.sum()),'recovery':float(hits.mean()),'miss_indices_zero_based':miss,'baseline_successes':int(bhits.sum()),'baseline_miss_indices_zero_based':bhmiss,'inputs_sha256_int16_le':digest(ins.astype('<i2').tobytes()),'masks_sha256_int16_le':digest(masks.astype('<i2').tobytes()),'suite_sha256':digest(ins.tobytes()+masks.tobytes()+repr(meta).encode()),'phase':row['phase']}
 if 'author_successes'in row:assert si['successes']==row['author_successes']
 if 'author_suite_sha256'in row:assert si['suite_sha256']==row['author_suite_sha256']
 if 'author_baseline_successes'in row:assert si['baseline_successes']==row['author_baseline_successes']
 if 'author_input_sha'in row:assert si['inputs_sha256_int16_le']==row['author_input_sha'] and si['masks_sha256_int16_le']==row['author_mask_sha']
 if 'author_misses'in row:assert miss==row['author_misses']and bhmiss==row['author_baseline_misses']
 if key=='mask-dev':
  for i in list(range(16))+list(range(64,len(ins),64)):
   assert scalar(ins[i].astype(int).tolist())==out[i].astype(int).tolist()
  si['scalar_vector_cases_checked']=len(list(range(16))+list(range(64,len(ins),64)))
  si['all_zero_outputs']=int(np.all(out==0,axis=1).sum());si['wrong_nonzero_outputs']=int(np.sum(~hits&~np.all(out==0,axis=1)))
 report['suites'].append(si);save(report);print(key,si['successes'],si['n'],'baseline',si['baseline_successes'],flush=True)
# Independently reproduce the disclosed uniquely identifiable projected-rank17 miss, and ambiguous input behavior.
X=np.zeros((18,32),dtype=np.int16);X[:17,:17]=np.eye(17,dtype=np.int16);X[4:11,30]=1;X[-1,:]=1;support=[0,1,2,3,30];y=np.bitwise_xor.reduce(X[:,support],axis=1);mask=np.zeros(32,dtype=np.int16);mask[support]=1;inp=np.concatenate([X.ravel(),y]);assert mp._unique_ksparse(X,y,mp._candidate_columns(32,5))
for label,xx,mm in [('unique_projected_rank17',inp,mask),('ambiguous_zero',np.zeros(594,dtype=np.int16),None)]:
 out=vector(xx[None,:])[0];baseout=basevec(xx[None,:])[0];assert scalar(xx.astype(int).tolist())==out.astype(int).tolist();report['diagnostics'].append({'name':label,'output_support':np.flatnonzero(out).tolist(),'baseline_support':np.flatnonzero(baseout).tolist(),'candidate_correct':bool(np.array_equal(out,mm))if mm is not None else None,'input_sha256_uint8':digest(xx.astype('u1').tobytes())})
 if PR==150 and label=='unique_projected_rank17':assert not np.any(out)and np.array_equal(baseout,mask)
report['status']='PASS';report['elapsed_seconds']=time.monotonic()-start;report['all_initial_suite_outcomes_retained']=True;report['new_reviewer_suite_count']=sum(x['phase']=='new_reviewer'for x in report['suites']);report['created_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat();save(report);print('PASS',PR,report['elapsed_seconds'],flush=True)
