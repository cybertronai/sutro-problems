"""Independent CPU arithmetic for Dec7 NVRTC records; no learner, Torch or Modal import."""
import datetime
import hashlib
import importlib.util
import json
from pathlib import Path
import statistics
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
REPO=ROOT.parents[1]
HEADS={148:'1b5889aecc0fba076cad8bfc21c28346450fbfb0',152:'6a9ae7543f531525fe0cb680c0b9510ae15d4f73',153:'7e37fd96894b0e6a680696d56a9f71d06efb6710'}
SCORER='1bc6d8d96a776565bc70f3ccdb91be7de57187d4495b2b0437fac98f5e120064'
RUNNER='1180b843cf6c32414774da90c835a8b7298d2db8719989237a793ca1c62a10ab'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p):return json.loads(Path(p).read_bytes())
def require(x,msg):
 if not x:raise ValueError(msg)
def module(n,p):
 s=importlib.util.spec_from_file_location(n,p);m=importlib.util.module_from_spec(s);sys.modules[n]=m;s.loader.exec_module(m);return m
require(sha(HERE/'canonical/mnist.py')==SCORER and sha(HERE/'canonical/run_modal.py')==RUNNER,'canonical drift')
c=module('dec7_canonical_independent_records',HERE/'canonical/mnist.py')
literalpath=REPO/'output/pr-review-20261025/pr140/independently_audit_fresh.py'
lit=module('dec7_literal_independent_records',literalpath)

def reconstruct(path,band,source_sha,function,filename,declared):
 d=load(path);r=d.get('record',d);wrapped='record'in d
 checks={'source':r['source_sha256']==source_sha,'function':r['function']==function,'filename':r['file']==filename,
         'version':r['version']==c.VERSION,'band':r['band_bp']==band,'sandboxed':r['sandboxed']is True,
         'A100_40GB':r['device']=='NVIDIA A100-SXM4-40GB'}
 if wrapped:checks['returncode']=d['returncode']==0
 s=lit.literal_score(r['calls'],band,r['holdout']);calls=[c.Call(**x)for x in r['calls']]
 problems,ranked,summary=c.judge(calls,band)
 parity={'literal_rank':lit.close(s['unqualified_ranked_ms'],ranked),'stored_rank':r['ranked_ms']==ranked,
         'stored_problems':r['problems']==problems,'stored_summary':r['summary']==summary,
         'literal_acceptance':all(s['checks'].values())==(not problems),'manifest_rank':declared['ranked_ms']==ranked}
 energy=r.get('energy');e=None;ev=False
 if energy:
  e=lit.literal_energy(energy,band,statistics.median(x.ms for x in calls if x.dataset=='mnist'))
  ce=c.energy_summary(energy['windows'],energy['device'],band,statistics.median(x.ms for x in calls if x.dataset=='mnist'))
  ep={'stored_canonical_energy':json.loads(json.dumps(ce))==energy,'literal_mj':lit.close(e['rebuilt_mj_per_call'],ce['net_mj_before_control']-ce['control_mj_per_call']),
      'literal_validity':e['valid']==(not ce['problems']and ce['mj_per_call']is not None)}
  if 'mj_per_call'in declared:ep['manifest_energy']=lit.close(declared['mj_per_call'],e['rebuilt_mj_per_call'])
  e.pop('GPU_device',None);e.update(parity_checks=ep,canonical_problems=ce['problems'])
  ev=e['valid']and all(ep.values())
 return {'file':path.name,'raw_sha256':sha(path),'source_sha256':source_sha,'function':function,'recorded_filename':filename,
         'device':r['device'],'torch':r['torch'],'subprocess_returncode':d['returncode']if wrapped else None,
         'process_status_scope':'Saved subprocess wrapper has return code.'if wrapped else'Scorer record only; no subprocess return code/stdout/stderr supplied.',
         'header_checks':checks,'literal_checks':s['checks'],'parity_checks':parity,'canonical_problems':problems,
         'score_passed':all(checks.values())and all(s['checks'].values())and all(parity.values())and not problems,
         'ranked_ms':ranked,'groups':s['groups'],'literal_calls':s['literal_calls'],'energy_valid':ev,'energy':e}

for pr in HEADS:
 out=ROOT/f'pr{pr}';b=next((out/'independent/source/mnist-a100/submissions').iterdir());mf=b/'evidence/colab-a100/manifest.json';m=load(mf)
 difficulty={148:1,152:2,153:3}[pr];band=c.DIFFICULTY[difficulty][0];function={148:'parzen_d1',152:'flash_pcg_d2',153:'flash_hknn_d3'}[pr]
 source=b/'submission.py';s=sha(source)
 require(m['source']==dict(file='submission.py',sha256=s,bytes=source.stat().st_size,function=function),'manifest source')
 c.check_source(source.read_bytes(),function,'submission.py')
 for k in ['readable','minify']:require(sha(b/m[k]['file'])==m[k]['sha256'],'supporting source hash')
 require(m['difficulty']==difficulty and len(m['runs'])==3,'three-run manifest')
 rows=[]
 for i,d in enumerate(m['runs'],1):
  p=b/d['file'];require(p.name==f'run-{i}.json'and sha(p)==d['sha256']and d['source_sha256']==s,'raw/source hash')
  row=reconstruct(p,band,s,function,d['file_as_run'],d);row['run']=i;rows.append(row)
 passed=sum(x['score_passed']for x in rows);ev=sum(x['energy_valid']for x in rows)
 median=statistics.median(x['ranked_ms']for x in rows)if passed==3 else None
 em=statistics.median(x['energy']['rebuilt_mj_per_call']for x in rows)if ev==passed==3 else None
 require(m['median_ranked_ms']==median and lit.close(m['median_mj_per_call'],em),'manifest medians')
 decl=m['same_vm_record_run'];p=b/decl['file'];require(sha(p)==decl['sha256'],'comparison raw hash')
 upstream=HERE/f'upstream/d{difficulty}.py';require(sha(upstream)==decl['source_sha256'],'comparison source equals accepted source')
 r=load(p);r=r.get('record',r)
 comparator=reconstruct(p,band,decl['source_sha256'],r['function'],r['file'],decl)
 result={'format':'sutro-dec7-independent-author-record-audit-v1','status':'PASS'if passed==3 else'FAIL',
  'checked_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'pr':pr,'reviewed_head':HEADS[pr],
  'base_head':'2e7514dbf44f3c290f50ca043bc85e8ab117adf8','source_sha256':s,'source_bytes':source.stat().st_size,
  'function':function,'difficulty':difficulty,'scorer_sha256':SCORER,'stock_runner_sha256':RUNNER,
  'author_manifest_sha256':sha(mf),'passed_runs':passed,'required_passed_runs':3,'timed_calls':sum(len(x['literal_calls'])for x in rows),
  'median_ranked_ms':median,'energy_valid_runs':ev,'median_energy_mj':em,'energy_optional_separate_from_score':True,
  'energy_window_calls':sum(x['energy']['energy_calls']for x in rows),'runs':rows,'same_VM_comparator':comparator,
  'scope':'Literal independent integer accuracy, all call clocks, dispersion and parent-clock-floor arithmetic; independent seven-window idle/reference/control/method energy reconstruction, with parity against the unchanged pinned canonical functions. All original author raw files, including the single same-VM prior-method comparison, are audited. No PR verifier, learner/Torch/Modal import, paid call, replacement or evidence mutation.',
  'limits':['All three candidate records are author Colab A100-SXM4-40GB evidence, not fresh Modal A100-80GB reviewer qualification.',
            'Saved records bind source bytes/scorer version but do not authenticate execution or supply the scorer binary/source hash; exact current canonical arithmetic is replayed independently.',
            'The advertised 24-split development summaries have no corresponding per-split raw archive in this PR; they remain unverified author claims and are separate from the three saved qualification-style runs.',
            'A same-VM comparison record matches accepted prior learner bytes, but matching device model text alone does not authenticate physical-host pairing or causal hardware-normalized speed/energy gains.'],
  'blockers':[],'auditor_sha256':sha(Path(__file__)),'literal_helper_sha256':sha(literalpath)}
 if pr in [152,153]:result['limits'].append('Author uses Torch2.14.1+cu130; the unchanged stock reviewer image uses Torch2.12.0+cu130. Fresh execution, not these author records, determines compatibility there.')
 target=out/'author-audit.json'
 with target.open('x')as f:f.write(json.dumps(result,indent=2,allow_nan=False)+'\n')
 print(json.dumps({'pr':pr,'status':result['status'],'passed_runs':passed,'energy_valid_runs':ev,'median_ranked_ms':median,'median_energy_mj':em,'margins':[x['groups']['mnist']['accuracy_margin_labels']for x in rows],'energy_calls':result['energy_window_calls'],'report_sha256':sha(target)}),flush=True)
