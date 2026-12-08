"""One-shot independent audit of completed Dec7 groups; never polls or calls Modal."""
import argparse,datetime,hashlib,importlib.util,json,re,statistics,subprocess,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
REPO=ROOT.parents[1]
BASE='2e7514dbf44f3c290f50ca043bc85e8ab117adf8'
HEAD={148:'1b5889aecc0fba076cad8bfc21c28346450fbfb0',152:'6a9ae7543f531525fe0cb680c0b9510ae15d4f73',153:'7e37fd96894b0e6a680696d56a9f71d06efb6710'}
FN={148:'parzen_d1',152:'flash_pcg_d2',153:'flash_hknn_d3'}
SC='1bc6d8d96a776565bc70f3ccdb91be7de57187d4495b2b0437fac98f5e120064'
RN='1180b843cf6c32414774da90c835a8b7298d2db8719989237a793ca1c62a10ab'
GUARD='9adb34a1e6d677adfd1a02c7832de9292f614c85402973cb6f4c3ce10057e137'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p):return json.loads(Path(p).read_bytes())
def require(x,msg):
 if not x:raise ValueError(msg)
def module(n,p):
 s=importlib.util.spec_from_file_location(n,p);m=importlib.util.module_from_spec(s);sys.modules[n]=m;s.loader.exec_module(m);return m
def gitraw(ref,p):return subprocess.run(['git','show',ref+':'+p],cwd=REPO,check=True,capture_output=True).stdout
require(sha(ROOT/'canonical/mnist.py')==SC and sha(ROOT/'canonical/run_modal.py')==RN,'harness drift')
c=module('dec7_fresh_canonical',ROOT/'canonical/mnist.py')
lp=REPO/'output/pr-review-20261025/pr140/independently_audit_fresh.py';lit=module('dec7_fresh_literal',lp)
p=argparse.ArgumentParser();p.add_argument('prs',nargs='+',type=int,choices=HEAD);args=p.parse_args()
for pr in args.prs:
 out=ROOT/f'pr{pr}';planpath=out/'measurement-plan.json';plan=load(planpath);status=load(out/'modal/controller-status.json');proof=load(out/'modal/app-provenance.json')
 source=Path(plan['source_path']);sourcehash=sha(source);snapshot=load(out/'independent/snapshot-manifest.json');difficulty={148:1,152:2,153:3}[pr];band=c.DIFFICULTY[difficulty][0]
 checks={'head':plan['reviewed_head']==status['reviewed_head']==snapshot['head']==HEAD[pr],
  'base':plan['base']==BASE,'source_identity':sourcehash==plan['source_sha256']==status['source_sha256'],
  'independent_source_snapshot':sha(out/'independent/source'/source.relative_to(out/'source'))==sourcehash,
  'source_Git_blob':hashlib.sha256(gitraw(HEAD[pr],str(source.relative_to(out/'source')))).hexdigest()==sourcehash,
  'scorer_Git_blob':hashlib.sha256(gitraw(BASE,'mnist-a100/mnist.py')).hexdigest()==SC,
  'runner_Git_blob':hashlib.sha256(gitraw(BASE,'mnist-a100/run_modal.py')).hexdigest()==RN,
  'launch_guard':sha(ROOT/'launch_frozen_review.py')==GUARD,
  'plan_pin':status['measurement_plan_sha256']==sha(planpath),
  'plan_before_launch':datetime.datetime.fromisoformat(plan['created_utc']).timestamp()<status['started_epoch'],
  'controller_normal_terminal':status['running']is False and status['returncode']==0 and not status.get('error'),
  'external_deadline_not_reached':status['deadline_reached']is False and proof['deadline_reached']is False,
  'frozen_initial_group':plan['source_frozen_before_launch']is True and plan['required_runs']==3 and plan['stock_runner']is True and plan['energy_enabled']is True,
  'no_recipe_tuning_or_replacement':plan['failed_runs_will_not_be_replaced']is True and plan['all_outcomes_retained']is True and plan['no_recipe_edits_or_tuning']is True,
  'all_three_files_retained':status['retained_run_files']==sorted(p.name for p in(out/'modal').glob('run-*.json'))==['run-1.json','run-2.json','run-3.json']}
 expected=[str(ROOT/'controller-env/bin/python'),'-u','canonical/run_modal.py',str(source)+':'+FN[pr],'--difficulty',str(difficulty),'--runs','3','--json',str(out/'modal')]
 checks['exact_stock_command']=status['command']==plan['command']==expected
 for path,h in plan['input_sha256'].items():checks['input_pin:'+str(Path(path).relative_to(ROOT))]=sha(path)==h
 log=(out/'modal/controller.log').read_text(errors='replace');pattern=r'(?:Initialized\. View run at|App completed\. View run at)\s+https://modal\.com/apps/[^/\s]+/[^/\s]+/(ap-[A-Za-z0-9]+)'
 ids=sorted(set(re.findall(pattern,log)));before=load(out/'modal/apps-before.private.json');beforeids={x.get('App ID',x.get('AppID',x.get('app_id')))for x in before}
 checks.update(owned_log_ids=bool(ids)and ids==proof['owned_app_ids']and not(set(ids)&beforeids),
  owned_rows_exact=sorted(x['app_id']for x in proof['owned_rows'])==ids,
  owned_app_stopped_zero=proof['status']=='PASS'and proof['all_owned_apps_stopped_zero']is True and all(x['state']=='stopped'and str(x['tasks'])=='0'and x['description']=='mnist-a100'for x in proof['owned_rows']),
  within_wall_limit=0<status['elapsed_seconds']<1140<status['wall_limit_seconds']==1200)
 require(all(checks.values()),'preflight failed: '+repr([k for k,v in checks.items()if not v]))
 c.check_source(source.read_bytes(),FN[pr],'submission.py');rows=[];uuids=[];hardware=[]
 for i in range(1,4):
  rp=out/f'modal/run-{i}.json';d=load(rp);r=d['record'];calls=[c.Call(**x)for x in r['calls']]
  hc={'successful_return':d['returncode']==0,'source':r['source_sha256']==sourcehash,'entry':r['file']=='submission.py'and r['function']==FN[pr],
      'band':r['band_bp']==band,'canonical_version':r['version']==c.VERSION,'sandbox':r['sandboxed']is True,
      'stock_torch':r['torch']=='2.12.0+cu130','A100_80GB':str(r['device']).startswith('NVIDIA A100')and'80GB'in r['device']}
  s=lit.literal_score(r['calls'],band,r['holdout']);problems,ranked,summary=c.judge(calls,band)
  pc={'literal_rank':lit.close(s['unqualified_ranked_ms'],ranked),'stored_rank':r['ranked_ms']==ranked,'stored_summary':r['summary']==summary,
      'stored_problems':r['problems']==problems,'literal_acceptance':all(s['checks'].values())==(not problems)}
  energy=r['energy'];e=lit.literal_energy(energy,band,statistics.median(x.ms for x in calls if x.dataset=='mnist'))
  ce=c.energy_summary(energy['windows'],energy['device'],band,statistics.median(x.ms for x in calls if x.dataset=='mnist'))
  ec={'stored_canonical':json.loads(json.dumps(ce))==energy,'literal_mj':lit.close(e['rebuilt_mj_per_call'],ce['mj_per_call']),
      'literal_validity':e['valid']==(not ce['problems']and ce['mj_per_call']is not None)}
  uuids.append(energy['device']['uuid']);hardware.append({'model':energy['device']['name'],'power_limit_w':energy['device'].get('power_limit_w')})
  e.pop('GPU_device',None);e.update(parity_checks=ec,canonical_problems=ce['problems'])
  rows.append({'run':i,'raw_sha256':sha(rp),'returncode':d['returncode'],'header_checks':hc,'score_passed':all(hc.values())and all(s['checks'].values())and all(pc.values())and not problems,
   'literal_checks':s['checks'],'parity_checks':pc,'canonical_problems':problems,'ranked_ms':ranked,'groups':s['groups'],'literal_calls':s['literal_calls'],
   'energy_valid':e['valid']and all(ec.values()),'energy':e,'stdout_sha256':hashlib.sha256(d['stdout'].encode()).hexdigest(),'stderr_sha256':hashlib.sha256(d['stderr'].encode()).hexdigest()})
 passed=sum(x['score_passed']for x in rows);ev=sum(x['energy_valid']for x in rows);median=statistics.median(x['ranked_ms']for x in rows)if passed==3 else None
 em=statistics.median(x['energy']['rebuilt_mj_per_call']for x in rows)if passed==ev==3 else None
 correct=sum(x['groups']['mnist']['correct']for x in rows);total=sum(x['groups']['mnist']['total']for x in rows)
 parent=load(out/'parent-verification.json');parentchecks={'source':parent['source_sha256']==sourcehash,'pass_count':parent['passed_runs']==passed,'energy_count':parent['energy_valid_runs']==ev,
  'time':parent['median_ranked_ms']==median,'energy':lit.close(parent['median_energy_mj'],em),'counts':parent['mnist_correct']==correct and parent['mnist_total']==total,
  'raw_hashes':[x['raw_sha256']for x in rows]==[x['raw_sha256']for x in parent['runs']]}
 require(all(parentchecks.values()),'parent mismatch')
 bp=load(ROOT/'accepted-baseline-pins.json')[str(pr)];base_raw=gitraw(BASE,bp['path']);baseline=json.loads(base_raw)
 require(hashlib.sha256(base_raw).hexdigest()==bp['sha256']and baseline==bp['data']and baseline['passed_runs']==3,'baseline pin')
 result={'format':'sutro-dec7-independent-fresh-record-audit-v1','status':'PASS'if passed==3 else'FAIL','checked_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
  'pr':pr,'reviewed_head':HEAD[pr],'base_head':BASE,'source_sha256':sourcehash,'function':FN[pr],'difficulty':difficulty,
  'scorer_sha256':SC,'runner_sha256':RN,'guard_sha256':GUARD,'measurement_plan_sha256':sha(planpath),'preflight_checks':checks,
  'passed_runs':passed,'required_passed_runs':3,'timed_calls':sum(len(x['literal_calls'])for x in rows),'median_ranked_ms':median,
  'energy_valid_runs':ev,'median_energy_mj':em,'energy_optional_separate_from_score':True,'runs':rows,
  'mnist_correct':correct,'mnist_total':total,'pooled_mnist_error_pct_descriptive':100*(total-correct)/total,
  'pooled_scope':'Descriptive only; every full run qualifies separately, with no pooling to replace failed or incomplete outcomes.',
  'hardware_per_run':hardware,'distinct_energy_device_ids':len(set(uuids)),
  'baseline':{'path':bp['path'],'sha256':bp['sha256'],'median_ranked_ms':baseline['median_ranked_ms'],'median_energy_mj':baseline['median_energy_mj'],
   'candidate_faster':median<baseline['median_ranked_ms'],'speedup_ratio':baseline['median_ranked_ms']/median,
   'scope':'Separate retained groups with different hardware/draw mix; not a paired hardware-normalized causal comparison.'},
  'controller_status_sha256':sha(out/'modal/controller-status.json'),'controller_log_sha256':sha(out/'modal/controller.log'),
  'owned_app_provenance_sha256':sha(out/'modal/app-provenance.json'),'owned_app_count':len(ids),'owned_apps_stopped_zero':True,
  'controller_elapsed_seconds':status['elapsed_seconds'],'CUDA_startup_banner_count':len(re.findall('== CUDA ==',log)),
  'explicit_preemption_lines':[line for line in log.splitlines()if re.search('preempt',line,re.I)],
  'execution_limit':'All first returned logical outcomes were retained; no maintainer-launched replacement is recorded. Startup banners alone cannot establish container attempt mapping/cause or prove the absence of platform restarts/retries.',
  'parent_parity_checks':parentchecks,'parent_verification_sha256':sha(out/'parent-verification.json'),
  'blockers':[],'audit_scope':'All45 timed calls reconstructed with independent literal integer/count/timing-floor/dispersion arithmetic and pinned canonical replay; every idle/reference/control/method energy window independently rebuilt. Exact head/source/harness/plan/guard pins, owned app identity and stopped-zero proof verified locally. No learner/Torch/Modal import, API/GPU call, replacement or evidence mutation.',
  'auditor_sha256':sha(Path(__file__)),'literal_helper_sha256':sha(lp)}
 require(result['status']=='PASS'and ev==3,'group did not fully validate')
 with(out/'fresh-independent-audit.json').open('x')as f:f.write(json.dumps(result,indent=2,allow_nan=False)+'\n')
 print(json.dumps({'pr':pr,'status':result['status'],'passed_runs':passed,'energy_valid_runs':ev,'median_ranked_ms':median,'median_energy_mj':em,
  'margins':[r['groups']['mnist']['accuracy_margin_labels']for r in rows],'CUDA_banners':result['CUDA_startup_banner_count'],'report_sha256':sha(out/'fresh-independent-audit.json')}),flush=True)
