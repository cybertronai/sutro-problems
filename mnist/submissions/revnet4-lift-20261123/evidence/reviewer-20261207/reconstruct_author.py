"""Read-only CPU reconstruction using only frozen trusted-main generator/evaluator."""
from pathlib import Path
import datetime,hashlib,importlib.util,json,math,statistics,subprocess
import numpy as np
ROOT=Path(__file__).resolve().parent
S=ROOT/'head/mnist/submissions/revnet4-lift-20261123'
B=ROOT/'base/mnist/code'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
load=lambda p:json.loads(p.read_text())
def module(n,p):
 spec=importlib.util.spec_from_file_location(n,p);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
data=module('trusted_current_data',B/'data.py'); evaluate=module('trusted_current_evaluate',B/'evaluate.py')
protocol=load(S/'protocol.json'); freeze=load(S/'prediction-freeze.json'); draw_manifest=load(S/'draws/draw-manifest.json')
assert protocol['dataset_generator']['generator_sha256']==sha(B/'data.py')
for n,v in protocol['source_sha256'].items(): assert sha(S/'source'/n)==v,n
for n,v in protocol['runner_sha256'].items(): assert sha(S/n)==v,n
assert set(freeze['sha256'])=={f'{kind}/draw-{i:02d}.{ext}' for i in range(11) for kind,ext in [('results','json'),('predictions','npy')]}
for n,v in freeze['sha256'].items(): assert sha(S/n)==v,n
assert freeze['protocol_sha256']==sha(S/'protocol.json') and freeze['test_labels_read_before_freeze'] is False
raw_dir=ROOT/'raw'; raw={}
for name in ('train_images','train_labels'):
 filename,md5=data.SOURCES[name]; path=data.download_source(raw_dir,filename,md5)
 raw[name]=data.read_idx(path,60000,images=name=='train_images')
 expected=load(S/'draws/draw-00-manifest.json')['sources'][name]
 assert sha(path)==expected['sha256'] and path.stat().st_size==expected['bytes']
rows=[]; whole_files={}; members_count=0; init_byseed={}; schedule_byseed={}; final_byseed={}; ptx_maps=[]
for i,seed in enumerate(range(2026112300,2026112311)):
 manifest=load(S/f'draws/draw-{i:02d}-manifest.json'); tier=manifest['tiers']['medium']; rec=load(S/f'results/draw-{i:02d}.json'); saved=load(S/f'scores/draw-{i:02d}.json'); pred=np.load(S/f'predictions/draw-{i:02d}.npy',allow_pickle=False)
 assert manifest['seed']==seed and manifest['profile']=='medium-error-targets-v1'
 assert [tier[k] for k in ['train_count','test_count','size','train_source','test_source','train_offset','test_offset']]==[10000,10000,9,'train','train',0,10000]
 order,_=data.source_permutations(seed=seed); indices={'train':order[:10000],'test':order[10000:20000]}
 assert len(set(indices['train'].tolist())&set(indices['test'].tolist()))==0
 arrays={}
 for split in ('train','test'):
  idx=indices[split]; arrays[split+'_indices']=idx; arrays[split+'_labels']=raw['train_labels'][idx]
  pixels=raw['train_images'][idx].astype(np.float32)/np.float32(255)
  resized=data.area_resize(pixels,9); np.clip(resized,0,1,out=resized); arrays[split+'_images']=resized[:,None,:,:]
  assert np.bincount(arrays[split+'_labels'],minlength=10).tolist()==tier['class_histograms'][split]
 ah={k:data.array_hash(v) for k,v in arrays.items()}
 for k,v in arrays.items():
  assert list(v.shape)==tier['arrays'][k]['shape'] and str(v.dtype)==tier['arrays'][k]['dtype'],(i,k,'schema')
  assert ah[k]==tier['arrays'][k]['sha256_c_order_little_endian'],(i,k,'payload')
 assert type(seed) is int and rec['status']=='completed' and rec['draw_seed']==seed and rec['context']['dataset_seed']==seed and rec['context']['draw_index']==i
 assert rec['context']['protocol_sha256']==sha(S/'protocol.json')
 assert rec['input_sha256']==rec['context']['input_sha256']=={k:ah[k] for k in ('train_images','train_labels','test_images')}
 assert rec['predictions_sha256']==data.array_hash(pred) and rec['prediction_file_sha256']==sha(S/f'predictions/draw-{i:02d}.npy')
 assert rec['training_examples']==rec['test_examples']==10000 and rec['member_seeds']==[11,22,33] and rec['fresh_state_per_member'] is True and rec['checkpoint_loaded'] is False and rec['test_labels_supplied'] is False
 assert rec['architecture']=='rev32_b4_lift_relu' and rec['backpropagation']=='ordered_reconstruction'
 for k in ('ptx_has_fp32_fma','ptx_has_ftz','ptx_has_tensorcore'): assert rec[k] is False
 assert rec['source_sha256']=={n:protocol['source_sha256']['reversible-memory/'+n] for n in ('ordered_models.py','ordered_learner.py')}
 assert rec['selected_stored_source_sha256']=={n:protocol['source_sha256']['reversible-refinement/'+n] for n in ('models.py','extra_ops.py')}
 assert rec['selected_stored_protocol_sha256']==protocol['source_sha256']['reversible-refinement/protocol.json']
 assert rec['reference_sha256']==load(S/'source/procedure-transfer/reference/provenance.json')['files']
 assert len(rec['members'])==3 and [m['seed'] for m in rec['members']]==[11,22,33]
 assert rec['config']==load(S/'source/reversible-refinement/protocol.json')['architecture_configs']['rev32_b4_lift_relu'] | {'n_train':10000,'n_test':10000}
 for member in rec['members']:
  seed_m=member['seed'];members_count+=1
  assert member['fresh_state'] is True and member['epochs']==8 and member['parameter_count']==351905 and member['minibatches_per_epoch']==79 and member['final_batch_size']==16
  assert len(member['schedule_manifests'])==8 and [m['epoch'] for m in member['schedule_manifests']]==list(range(1,9))
  assert member['training_prediction_seconds']>0 and math.isfinite(member['training_prediction_seconds'])
  if seed_m in init_byseed:
   assert member['initial_parameter_sha256']==init_byseed[seed_m] and member['schedule_manifests']==schedule_byseed[seed_m]
  else: init_byseed[seed_m]=member['initial_parameter_sha256'];schedule_byseed[seed_m]=member['schedule_manifests']
  final_byseed.setdefault(seed_m,[]).append(member['final_parameter_sha256'])
  inv=member['trained_inverse']; assert inv['all_finite'] is True and inv['input_recoverable'] is True and math.isfinite(inv['max_abs_error']) and inv['max_abs_error']>=0
  assert member['memory']['measured_before_diagnostics'] is True
 assert math.isclose(sum(m['training_prediction_seconds'] for m in rec['members']),rec['training_seconds'],rel_tol=1e-14)
 ptx_maps.append(rec['ptx_sha256'])
 expected={'tier':'medium',**evaluate.score_predictions(pred,arrays['test_labels']),**evaluate.accuracy_target_status(int(np.count_nonzero(pred==arrays['test_labels'])),10000,'97'),'error_target_percent':3.0,'error_rate_percent':100*(10000-int(np.count_nonzero(pred==arrays['test_labels'])))/10000}
 assert saved==expected,(i,'trusted evaluator differs')
 assert len(pred)==10000 and pred.dtype==np.int64
 pooled=load(S/'accuracy.json')['draws'][i]
 assert pooled=={'draw_index':i,'dataset_seed':seed,'member_seeds':[11,22,33],'correct':saved['correct'],'total':10000,'accuracy_percent':100*saved['correct']/10000,'training_and_prediction_seconds':rec['training_seconds']}
 dm=draw_manifest['draws'][i]
 assert dm['draw_index']==i and dm['dataset_seed']==seed and dm['medium_npz_sha256']==tier['sha256'] and dm['input_sha256']==rec['input_sha256'] and dm['train_indices_sha256']==ah['train_indices'] and dm['test_indices_sha256']==ah['test_indices'] and dm['class_histograms']==tier['class_histograms']
 rows.append({'draw_index':i,'dataset_seed':seed,'correct':saved['correct'],'total':10000,'accuracy_percent':100*saved['correct']/10000,'source_and_inputs_match':True,'all_six_array_payloads_reconstructed':True,'prediction_file_sha256':sha(S/f'predictions/draw-{i:02d}.npy'),'fit_record_sha256':sha(S/f'results/draw-{i:02d}.json'),'score_sha256':sha(S/f'scores/draw-{i:02d}.json'),'input_sha256':ah,'training_seconds':rec['training_seconds'],'ptx_kernels_recorded':len(rec['ptx_sha256'])})
 print('draw',i,saved['correct'],'all arrays and evaluator exact',flush=True)
correct=sum(r['correct'] for r in rows); acc=[r['accuracy_percent'] for r in rows]; author=load(S/'accuracy.json')
assert correct==107081 and author['correct']==correct and author['total']==110000 and author['required_correct']==106700 and author['meets_target'] is True
assert math.isclose(author['aggregate_accuracy_percent'],100*correct/110000,abs_tol=1e-13) and math.isclose(author['mean_accuracy_percent'],statistics.mean(acc),abs_tol=1e-13) and math.isclose(author['sample_sd_pp'],statistics.stdev(acc),abs_tol=1e-13)
for seed_m, finals in final_byseed.items(): assert len({json.dumps(x,sort_keys=True) for x in finals})==11
out={'status':'PASS','scope':'Independent CPU reconstruction from current trusted-main generator and evaluator, canonical MNIST gzip sources and committed prediction payloads; no PR-authored runner/learner/verifier imported or executed, no GPU/Modal/API calls for model execution. Compressed NPZ archive identities remain author metadata; all six actual array payloads including labels/images/indices have been independently reconstructed and matched.', 'reviewed_head':'851ea37ec28f9e767b667fa6875fcc5d076550fd','trusted_base':'2e7514dbf44f3c290f50ca043bc85e8ab117adf8','trusted_generator_sha256':sha(B/'data.py'),'trusted_evaluator_sha256':sha(B/'evaluate.py'),'numpy_version':np.__version__,'draws':rows,'members':members_count,'correct':correct,'total':110000,'mean_accuracy_percent':100*correct/110000,'sample_sd_pp':statistics.stdev(acc),'accuracy_gate_margin_labels':correct-106700,'meets_3_percent_band':True,'meets_bands':{str(x):correct>=n for x,n in [(2,107800),(3,106700),(5,104500),(8,101200),(12,96800)]},'identical_seed_initialization_and_schedules_across_draws':True,'distinct_trained_states_for_each_member_across_11_draws':True,'prediction_freeze_exact22files':True,'ptx_map_identical_across_draws':all(p==ptx_maps[0] for p in ptx_maps),'blockers':[]}
(ROOT/'author-accuracy-reconstruction.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps({k:v for k,v in out.items() if k!='draws'},indent=2))
