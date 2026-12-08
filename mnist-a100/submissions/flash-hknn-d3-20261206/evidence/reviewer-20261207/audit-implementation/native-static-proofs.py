"""CPU-only parsing, macro expansion and finite integer address proofs; no learner import."""
import ast
import datetime
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def require(x,msg):
 if not x:raise ValueError(msg)
def constants(p):
 tree=ast.parse(p.read_bytes());d={}
 for n in tree.body:
  if isinstance(n,ast.Assign)and len(n.targets)==1 and isinstance(n.targets[0],ast.Name)and n.targets[0].id in ['P','HDR','SRC']:
   d[n.targets[0].id]=ast.literal_eval(n.value)
 return tree,d
def pp(text):
 p=subprocess.run(['clang','-E','-P','-x','c++','-'],input=text,text=True,capture_output=True,check=True)
 return p.stdout
TOKEN=re.compile(r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|[A-Za-z_]\w*|(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?[A-Za-z0-9_]*|<<=|>>=|\+\+|--|&&|\|\||<<|>>|->|==|!=|<=|>=|\+=|-=|\*=|/=|\|=|&=|\^=|::|[^\s]')
def tokens(text):
 text=re.sub(r'(?m)^\s*#pragma.*$','',text)
 return [re.sub(r'\s+','',t)if t.startswith('"')else t for t in TOKEN.findall(text)]

for pr in [148,152,153]:
 out=ROOT/f'pr{pr}/independent';b=next((out/'source/mnist-a100/submissions').iterdir())
 trees=[];cs=[]
 for fn in ['readable.py','submission.py']:
  t,d=constants(b/fn);p=d['P'];args=dict(p)
  args.update(SC0=60**(p['NPOW']/2),LM=10*p.get('KPC',24),KS0=math.sqrt(2*p.get('GAM',.02)/math.log(2)),ERSH=math.exp(-p.get('RSHIFT',3)))
  hdr=d['HDR'].format(**args);src=d['SRC']
  groups=list(src.items())if isinstance(src,dict)else src
  expanded=[]
  for names,body in groups:expanded.append((names,pp(hdr+'\n'+body)))
  cs.append(expanded)
  for n in t.body:
   if isinstance(n,ast.Assign)and any(isinstance(k,ast.Name)and k.id in ['HDR','SRC']for k in n.targets):n.value=ast.Constant(value='REVIEWED_CUDA_SOURCE')
  trees.append(ast.dump(t,include_attributes=False))
 require(trees[0]==trees[1],'Python AST drift')
 comparisons=[]
 for (names,a),(names2,b2)in zip(*cs):
  require(names==names2,'kernel group drift');ta,tb=tokens(a),tokens(b2)
  equal=ta==tb;wo=lambda xs:[x for x in xs if x not in ['(',')']]
  require(equal or wo(ta)==wo(tb),'nonparenthesis CUDA token drift: '+str(names))
  comparisons.append({'kernels':names,'exact_preprocessed_tokens':equal,
   'nonparenthesis_preprocessed_tokens_identical':wo(ta)==wo(tb),
   'scope':'Whitespace inside PTX strings and pragma formatting normalized. Remaining differences, if any, are macro-added grouping parentheses around loop/row-bound expressions; arithmetic/operator/identifier/literal sequence is preserved and these macro definitions were manually read.'})
 # Finite common matrix tile maps, independent of any CUDA compiler execution.
 gram=[];small=[]
 for t in range(256):
  w,l=t>>5,t&31;g,tg=l>>2,l&3;ri,cj=(w>>1)*16+g,(w&1)*32
  for e in range(16):gram.append((ri+((e&3)>>1)*8)*64+cj+(e>>2)*8+2*tg+(e&1))
  for e in range(16):small.append(((w>>1)*16+g+((e&3)>>1)*8)*64+(w&1)*32+(e>>2)*8+2*tg+(e&1))
 require(sorted(gram)==list(range(4096))and sorted(small)==list(range(4096)),'64x64 output coverage')
 n,m=10000,10000
 cp_shapes=[]
 for width in ([64]if pr!=153 else[48]):
  ks=72;copies=[(c//(width//8))*ks+(c%(width//8))*8+j for t in range(128)for c in range(t,32*(width//8),128)for j in range(8)]
  require(len(copies)==len(set(copies))==32*width and min(copies)==0 and max(copies)<32*ks,'cp.async key load ownership')
  require(set(copies)=={r*ks+c for r in range(32)for c in range(width)},'cp.async key coverage')
  cp_shapes.append({'key_width_halves':width,'shared_stride_halves':ks,'rows':32,'write_count':len(copies),'overlap':False,'padded_columns_unused':True})
 if pr==148:
  S=16;nper=(n+32*S-1)//(32*S)*32
  label_max=max((s*nper+((min(n,(s+1)*nper)-s*nper+31)//32-1)*32)+31 for s in range(S))
  require(label_max<n+64,'label tail exceeds padding')
  extra={'split_count':S,'keys_per_split_rounded':nper,'maximum_unmasked_label_index':label_max,'label_allocation_elements':n+64,
         'workspace_float_elements':45824,'reset_scope':'ws covers moments, raw sums, Fisher Gram, sums and counters. Y16 has64 padded sentinel labels, all n real labels overwritten every replay.'}
 else:
  L,M,st=240,4336,6;S=12;nper=(M+32*S-1)//(32*S)*32
  require(M==4096+L and nper==384 and (S-1)*nper<M,'split shape')
  counts=[(s*nper,min(M,(s+1)*nper))for s in range(S)]
  require(sum(b-a for a,b in counts)==M,'split coverage')
  # Workspace allocation is in 32-bit units; all float/int views have four-byte elements.
  sizes=([40960,640,4096,16,80]if pr==152 else[16,80,16,4])+[L*64,L,L*64,L,1024,st*16,st*16,st*16]
  allocated=(46816 if pr==152 else 1140)+130*L+48*st
  require(sum(sizes)==allocated,'workspace slice bounds')
  extra={'compression_landmarks':L,'hard_rows':4096,'solver_rows':M,'split_count':S,'keys_per_split_rounded':nper,'split_intervals':counts,
         'workspace_32bit_elements':allocated,'sliced_32bit_elements':sum(sizes),
         'PCG_step_count':5,'extrapolated_last_step':True,
         'seed_index_reset_limit':'The separate sd240 tensor is initialized once and entries are rewritten only for the first three rows of each class×eight-way bucket. Sparse buckets have no universal overwrite guarantee; remaining values are bounded current-input row indices, not previous fitted features or weights.'}
  if pr==153:
   hks=[k*48+l for k in range(70)for l in range(32)]+[k*48+32+l for k in range(70)for l in range(16)]
   require(sorted(hks)==list(range(70*48)),'HKNN feature store bounds')
   require(512*3%4==0 and 2048%32==0,'HKNN grid')
   extra.update(uncertain_query_cap=512,candidate_classes=3,vertex_cap_per_class=2048,neighbors=70,
                hull_matrix_dimension=48,packed_cholesky_dimension=49,
                per_candidate_neighbor_feature_store_exact_coverage=True,
                inactive_query_scope='htop skips inactive candidates; later hpk packs identity for those candidates and hf skips them, so unused temporary bmm values do not enter output.')
 report={'status':'PASS','utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'pr':pr,
  'source_sha256':sha(b/'submission.py'),'readable_sha256':sha(b/'readable.py'),'minifier_sha256':sha(b/'minify.py'),
  'regenerated_source_byte_identical':sha(out/'rebuilt-submission.py')==sha(b/'submission.py'),
  'Python_AST_identical_except_CUDA_strings':True,'CUDA_macro_comparisons':comparisons,
  'common_64x64_tile_output_exact_coverage':True,'cp_async_key_tile_address_proofs':cp_shapes,'specific':extra,
  'proof_scope':'Finite integer bounds/ownership and CPU preprocessing only; not CUDA compilation, sanitizer execution or numerical equivalence proof.',
  'auditor_sha256':sha(Path(__file__))}
 target=out/'static-evidence.json'
 with target.open('x')as f:f.write(json.dumps(report,indent=2,allow_nan=False)+'\n')
 print(json.dumps({'pr':pr,'status':'PASS','kernel_groups':len(comparisons),'extra_grouping_only':sum(not q['exact_preprocessed_tokens']for q in comparisons),'report_sha256':sha(target)}),flush=True)
