"""Independent scalar NVML arithmetic and immutable Git provenance audit."""
from pathlib import Path
import hashlib,json,math,statistics,subprocess
ROOT=Path(__file__).resolve().parent;S=ROOT/'head/mnist/submissions/revnet4-lift-20261123'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest(); load=lambda p:json.loads(p.read_text())
head='851ea37ec28f9e767b667fa6875fcc5d076550fd';prefix='mnist/submissions/revnet4-lift-20261123'
def blob(rev,path):return subprocess.check_output(['git','show',f'{rev}:{path}'])
protocol=load(S/'protocol.json'); energy=load(S/'evidence/energy.json'); draw0=load(S/'results/draw-00.json')
assert energy['context']['protocol_sha256']==sha(S/'protocol.json') and energy['context']['draw_index']==0 and energy['context']['dataset_seed']==2026112300
assert energy['context']['input_sha256']==draw0['input_sha256'] and energy['context']['frozen_predictions_sha256']==draw0['predictions_sha256']
assert energy['reversible_predictions_match_frozen_fit'] is True
outputs={}; intervals=[]; close=lambda a,b:math.isclose(a,b,rel_tol=2e-13,abs_tol=1e-8)
last_end=None
for name in ('reversible','cnn_control'):
 result=energy[name]; hw=result['hardware']; rows=result['trials']; rebuilt=[]
 assert hw['nvml_handle_selected_by_cuda_pci_bus_id'] is True and 'A100' in hw['gpu'] and hw['power_limit_w']==400
 assert int(hw['cuda_pci_bus_id'].split(':')[0],16)==int(hw['nvml_pci_bus_id'].split(':')[0],16) and hw['cuda_pci_bus_id'].split(':')[1:]==hw['nvml_pci_bus_id'].split(':')[1:]
 assert len(rows)==3 and result['repeats_per_trial']==max(1,min(1000,math.ceil(5000/result['calibration_ms'])))==1
 assert result['repeat_predictions_equal'] is True and result['repeat_state_hashes_equal'] is True and result['before_metadata']==result['after_metadata']
 assert result['state_hash_keys_checked']==['predictions_sha256','ensemble_logits_sha256','member_logits_sha256']
 for i,row in enumerate(rows):
  assert row['trial']==i and row['invocations']==1
  for key in ('idle_before','active','idle_after'):
   w=row[key];a=w['start'];b=w['end'];dt=b['time_s']-a['time_s'];j=(b['energy_mj']-a['energy_mj'])/1000
   assert type(a['energy_mj']) is int and type(b['energy_mj']) is int and b['energy_mj']>a['energy_mj'] and math.isfinite(dt) and dt>0
   assert close(dt,w['duration_s']) and close(j,w['energy_j']) and close(j/dt,w['average_power_w'])
   assert all(math.isfinite(v['query_latency_s']) and 0<=v['query_latency_s']<.1 for v in (a,b))
   if key.startswith('idle'): assert dt>=3 and w['settle_seconds']==3
   assert last_end is None or a['time_s']>=last_end['time_s']
   assert last_end is None or a['energy_mj']>=last_end['energy_mj']
   last_end=b
   intervals.append({'method':name,'trial':i,'kind':key,'seconds':dt,'joules':j,'watts':j/dt})
  idle=(row['idle_before']['average_power_w']+row['idle_after']['average_power_w'])/2
  adjusted=(row['active']['energy_j']-idle*row['active']['duration_s'])*1000/row['invocations']
  gross=row['active']['energy_j']*1000/row['invocations'];wall=row['active']['duration_s']*1000/row['invocations']
  assert adjusted>0 and close(idle,row['paired_idle_w']) and close(adjusted,row['idle_adjusted_mj_per_task']) and close(gross,row['unadjusted_mj_per_task']) and close(wall,row['wall_ms_per_task'])
  assert math.isfinite(row['cuda_ms_per_task']) and row['cuda_ms_per_task']>0 and abs(row['cuda_ms_per_task']-wall)<20
  rebuilt.append({'idle_adjusted_mj_per_task':adjusted,'unadjusted_mj_per_task':gross,'cuda_ms_per_task':row['cuda_ms_per_task'],'wall_ms_per_task':wall})
 for key in rebuilt[0]:
  vals=[r[key] for r in rebuilt];s=result['summary'][key]
  assert all(close(a,b) for a,b in zip(s['values'],vals)) and close(s['mean'],statistics.mean(vals)) and close(s['sample_sd'],statistics.stdev(vals))
 outputs[name]={'trials':rebuilt,'mean_idle_adjusted_mj':statistics.mean(x['idle_adjusted_mj_per_task'] for x in rebuilt),'sample_sd_idle_adjusted_mj':statistics.stdev(x['idle_adjusted_mj_per_task'] for x in rebuilt),'mean_cuda_ms':statistics.mean(x['cuda_ms_per_task'] for x in rebuilt),'hardware':{k:v for k,v in hw.items() if k!='uuid'},'software':result['software'],'state_hash_scope':'Before/after hashes cover predictions, ensemble logits and member logits; not every parameter/velocity tensor.'}
assert energy['reversible']['hardware']==energy['cnn_control']['hardware']
meta=energy['reversible']['after_metadata'];assert meta['predictions_sha256']==draw0['predictions_sha256'] and meta['ensemble_logits_sha256']==draw0['ensemble_logits_sha256'] and meta['member_logits_sha256']==[m['logits_sha256'] for m in draw0['members']]
# Git carries predeclared protocol/source, then unscored predictions, then scores.
commits=subprocess.check_output(['git','log','--reverse','--format=%H',head,'--',prefix],text=True).splitlines()
assert commits==['24e2cf93adfcd830ab79c0345a11e10400f3f146','fc93a9128882d3a580c4fffc048fd2288f681603',head]
paths=[set(subprocess.check_output(['git','ls-tree','-r','--name-only',rev,'--',prefix],text=True).splitlines()) for rev in commits]
assert prefix+'/protocol.json' in paths[0] and not any('/results/' in p or '/predictions/' in p or '/draws/' in p or '/scores/' in p or p.endswith('/accuracy.json') for p in paths[0])
assert prefix+'/prediction-freeze.json' in paths[1] and not any('/scores/' in p or p.endswith('/accuracy.json') for p in paths[1])
for n in protocol['source_sha256']:
 assert blob(commits[0],prefix+'/source/'+n)==(S/'source'/n).read_bytes()
for n in ('protocol.json','run.py','nvml_energy.py'): assert blob(commits[0],prefix+'/'+n)==(S/n).read_bytes()
freeze=load(S/'prediction-freeze.json')
assert blob(commits[1],prefix+'/prediction-freeze.json')==(S/'prediction-freeze.json').read_bytes()
for n in freeze['sha256']: assert blob(commits[1],prefix+'/'+n)==(S/n).read_bytes()
# Independent exact original commit checks, rather than trusting prose provenance.
ref=load(S/'source/procedure-transfer/reference/provenance.json')
for name,digest in ref['files'].items():
 original=blob(ref['source_commit'],ref['source_directory']+'/'+name)
 assert hashlib.sha256(original).hexdigest()==digest==sha(S/'source/procedure-transfer/reference'/name)
assert hashlib.sha256(blob('2e7514dbf44f3c290f50ca043bc85e8ab117adf8','mnist/submissions/rev88-20260914/energy.py')).hexdigest()==sha(S/'nvml_energy.py')
history=load(S/'history/reconstruction-protocol.json')
for n in ('ordered_models.py','ordered_learner.py'): assert history['source_sha256'][n]==sha(S/'source/reversible-memory'/n)
for name in ('models.py','extra_ops.py','protocol.json'): assert history['source_sha256']['../reversible-refinement/'+name]==sha(S/'source/reversible-refinement'/name)
out={'status':'PASS','reviewed_head':head,'energy_records_sha256':sha(S/'evidence/energy.json'),'all18_counter_intervals_exact':True,'counter_time_and_energy_chronology_across_same_board_methods':True,'same_board_control':True,'methods':outputs,'energy_ratio_reversible_over_control':outputs['reversible']['mean_idle_adjusted_mj']/outputs['cnn_control']['mean_idle_adjusted_mj'],'cuda_time_ratio_reversible_over_control':outputs['reversible']['mean_cuda_ms']/outputs['cnn_control']['mean_cuda_ms'],'intervals':intervals,'provenance':{'predeclare_commit':commits[0],'prediction_freeze_commit':commits[1],'score_commit':head,'source_and_runner_unchanged_since_predeclare':True,'prediction_records_unchanged_since_unscored_freeze':True,'scores_absent_before_prediction_freeze':True,'reference8files_original_commit_exact':True,'energy_helper_byte_identical_to_accepted_rev88':True,'reconstruction_source_matches_history_protocol':True},'limits':['Energy is one existing draw on one A100-SXM4-40GB, three repeated complete tasks; not11 independent energy draws or a hardware population estimate.','Costs exclude preparation/schedule upload/JIT/graph capture, transfers and verification; GPU-resident normalization, reset, training, inference and ensemble are included.','This inherited medium energy contract has no telemetry-reference assay; arithmetic/device/chronology and plausible matched-control evidence were checked, not a newly imposed energy assay.','Raw per-member/ensemble logits are hashes only, so saved FP32 ensemble addition cannot be numerically rebuilt from payloads; predictions and their independent truth scores can.','Git order corroborates committed freeze-before-scoring; it cannot prove every uncommitted historical attempt was absent.','The $0.61 historical cost is author-reported; no billing ledger is supplied.'],'blockers':[]}
(ROOT/'author-energy-provenance-reconstruction.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps({k:v for k,v in out.items() if k not in ['methods','intervals']},indent=2))
