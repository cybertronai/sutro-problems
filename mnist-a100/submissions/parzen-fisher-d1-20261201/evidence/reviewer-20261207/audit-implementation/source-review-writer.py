"""Seal bounded, portable human source reviews after static source inspection."""
import ast,datetime,hashlib,importlib.util,json
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):return json.loads(p.read_bytes())
s=importlib.util.spec_from_file_location('dec7_review_flags',HERE/'canonical/mnist.py');c=importlib.util.module_from_spec(s);sys.modules[s.name]=c;s.loader.exec_module(c)
HEAD={148:'1b5889aecc0fba076cad8bfc21c28346450fbfb0',152:'6a9ae7543f531525fe0cb680c0b9510ae15d4f73',153:'7e37fd96894b0e6a680696d56a9f71d06efb6710'}
FN={148:'parzen_d1',152:'flash_pcg_d2',153:'flash_hknn_d3'}
DETAILS={
148:{'method':'Closed-form LDA/QDA Fisher metric, coupled Newton-Schulz matrix roots and a full training-set Parzen readout; no backprop.',
 'native_kernels':['prep','gram','small1','fisher','small2','feat1','feat2','parzen','vote'],
 'bounds':[
  'prep uses eight full warps per block and guards each row; lane accesses cover60 input features, pad to64, and route true training labels to80 class/segment counters. XS is80×192×128; a segment slot is stored only below192, and gram caps reads by min(counter,192).',
  'The45824-float workspace is zeroed at the beginning of every replay, including moments, raw sums, Fisher Gram, feature sums and all80 counters. All real Y16 labels are overwritten;64 padded labels stay sentinel−1.',
  'gram shared32×72 tiles use masked32-row loads; the256-thread output map covers each64×64 element once per segment. small1 has1024 threads over64×16 four-value tiles; shared accesses, class indices0..9 and64×640 precision output are bounded. All shared matrices and ten used LD/MU classes are written before use.',
  'fisher reads2048 training rows and writes exactly11×R padded64-feature rows in JB/AB. The128 Gram segments of176 rows cover all22528 rows. small2 swizzled half2 addresses stay within each2048-word tile; it rewrites all64×64 U entries.',
  'feat1/feat2 rewrite KH/QH/LQ from current data, with sums contributed only by training rows. parzen uses16 splits of640 keys, masked query rows and zero-filled cp.async tails. Y16 allocation10064 safely covers the unmasked final label-pair fetch through index10015. ACC/MX are fully written for every real query/split.',
  'vote reduces16 splits inside each warp, ignores padded rows, writes one int64 class0..9 per real query, and resolves equal finite scores toward the lowest class index.'
 ],
 'credits':'README/source explicitly credit sigkillme0 PR125 and spartanhaden Fisher-HKNN D3 for the Fisher/LDA/QDA metric. The new Parzen readout and NVRTC implementation are attributed to brunosag; no missing inherited implementation credit was identified.',
 'limits':['Metric class/segment moments cap each bucket at192 rows; the Parzen readout still uses every training row. This is a recipe detail, not a claim of exact identity to the inherited metric implementation.',
  'The deliberately short parallel no-cache warm-up reduces compiler/cache/staging contention; no scorer timer mutation, clock reads, workload suppression or data-label oracle was found. Warm-up duration remains an empirical harness gate.']},
152:{'method':'Fisher metric plus class compression/FITC preconditioning and five matrix-free Flash-RBF PCG steps with one extrapolated final step; no backprop.',
 'native_kernels':['prep','fisher','gram','small1','f1','f2','ly1','cf','mh','ht','cp','fp','zr','dm','pv','dg','rx','fr'],
 'bounds':[
  'The inherited prep/gram/small1/fisher kernels have bounded60→64-feature rows,80 class buckets capped at208 rows, ten64×64 class matrices, and2048-row Fisher evaluation. All accumulation counters/matrices in the78304-element32-bit workspace are reset by ws.zero_ every replay.',
  'Compression uses240 landmarks and a1024-bin bounded margin histogram. ht computes the threshold and remaining tie quota; cp selects exactly4096 hard rows and assigns the remainder to bounded class centroids. Atomic hard-row slots are0..4095; centroid slots4096..4335. Empty centroids fall back to valid current-call seeds/centres.',
  'The FP32 preconditioner forms4336×240 and240×240 matrices from current features. FP32 means TF32 is disabled for this stage; it is not a mathematical exact-arithmetic claim. R padded columns are initialized, reductions rho/G/vm are zeroed, and first PCG step overwrites all used DV/X entries.',
  'fr uses4336 solver rows,12 key intervals of384 positions (last clipped at4336), and128-query tiles with row guards. The64-feature key and16-value shared loads have disjoint copy ownership and valid16-byte alignment. Source-size0 tails are zero-filled; clamped source pointers stay in their allocated final row.',
  'Three rotating shared buffers are waited with wait_group1/0 and a full-block barrier before consumption/reuse. ldmatrix/mma loops are warp-uniform. AP is zeroed before split atomics; ridge is added only in split0. Every real row/class0..9 gets its required contribution; padded lanes do not read uninitialized DV/X values.',
  'Final readout has one full key interval, computes all candidate class scores, applies deterministic low-class tie-breaking and writes every int64 query prediction. No kernel matrix is materialized, but the full prescribed RBF matvec work is performed.'
 ],
 'credits':'README/source name spartanhaden PR136, sigkillme0 PR125, sjbaebae, islamborghini and brunosag PR148. Fisher kernels/parallel NVRTC compilation directly inherit PR148; solver/compression lineage is identified. No missing material upstream credit was identified.',
 'limits':['SEG208 caps metric buckets; nonfinite numerical factorization outcomes and Torch2.12 compatibility require fresh empirical execution rather than a static guarantee.']},
153:{'method':'Rank47 natural-gradient Fisher projection,48D features including log radius, compressed matrix-free PCG and a capped transductive HKNN readout.',
 'native_kernels':['f1','f2','ly1','cf','mh','ht','cp','fp','zr','dm','pv','dg','rx','fr','gu','htop','hpk','hf'],
 'bounds':[
  'Metric, natural-gradient and FP64 rank47 projection are recomputed from current data every replay. Side-stream covariance/E/Fi operations have explicit main/side waits before use. The32628-element32-bit workspace resets feature sums, counters, centroid accumulations, histogram, PCG reductions and uncertain-query counters every replay.',
  'f1/f2 write47 projected coordinates plus log-radius and zero padding in64-wide rows. They populate current training labels and capped per-class vertex slots. Compression uses240 landmarks,4096 hard rows and4336 solver rows, with the same histogram/quota and PCG reset reasoning as PR152.',
  'Flash-RBF uses three16-feature k-steps (48 active features),12 clipped384-key splits,128-query tiles, disjoint shared copies and guarded outputs. Padded coordinates are not used as an extra feature. Native class-score routing exposes only self-generated pseudo-labels, never query truth.',
  'The readout stores predictions for all10000 queries, appends confident current-query vertices only below CAP2048, and writes uncertain-query UI/CL/SU arrays only below NU512. NC/VC are reset. All used vertex indices are current training/query rows0..19999.',
  'gu fills all512 query buffers using a valid fallback query for inactive slots. htop performs warp-uniform early exits, masks vertex count by min(VC,CAP), and uses bounded15-bit nonnegative FP16 distance codes. Ballot ranks store at most70 neighbors; each70×48 centered feature block has exact store coverage. Canonical class populations provide well over70 training examples per class.',
  'Local Gram matrices are48×48; hpk writes every49×49 packed matrix and substitutes identity for inactive candidates. hf reads only active candidate triples and writes current PR[UI[q]]. Unused uninitialized htop temporaries may be read by the full-shape bmm, but its inactive results are ignored/replaced by hpk and do not enter predictions.'
 ],
 'credits':'README credits spartanhaden PR137/136, sigkillme0 PR125, sjbaebae/islamborghini hull/kernel lineage, brunosag PR148 and Vincent/Bengio HKNN. The compact source doc omits brunosag but the accompanying report explicitly names that NVRTC-pattern lineage. No missing material upstream credit remains.',
 'limits':['The native routing selects the first up-to512 atomic arrivals with margin<0.20, rather than globally selecting the512 lowest-margin queries. Rank47, cap/threshold routing and the new kernel arithmetic are recipe changes; this is not proved numerically equivalent to the prior D3 source.',
  'Top70 selection assumes a populated class (true for ordinary canonical draws); it is not a robust arbitrary-label/shape API. No guarantee is made for inputs outside the published data contract.']}
}
for pr in HEAD:
 out=ROOT/f'pr{pr}';i=out/'independent';b=next((i/'source/mnist-a100/submissions').iterdir());source=b/'submission.py';raw=source.read_bytes()
 c.check_source(raw,FN[pr],'submission.py');tree=ast.parse(raw);fn=next(x for x in tree.body if isinstance(x,ast.FunctionDef)and x.name==FN[pr])
 assert len(fn.args.args)==3 and not(fn.args.defaults or fn.args.vararg or fn.args.kwarg or fn.args.kwonlyargs)
 proof=load(i/'static-evidence.json');assert proof['status']=='PASS'and proof['source_sha256']==sha(source)
 d=DETAILS[pr];sparse=[]
 if pr in [152,153]:sparse=[
  'The separate sd240 seed-index tensor is initialized once, then each class×eight-way bucket overwrites only its first three seed entries. If a bucket has fewer than three rows, an older bounded row index can remain and influence an empty-centroid fallback. No universal sd overwrite/reset guarantee is claimed.',
  'Those retained integers index CURRENT-call features; they are not cached old features, weights, predictions or labels. This is a sparse-bucket initialization robustness caveat, not a demonstrated canonical-score/sandbox blocker. Do not silently add sd.zero_ to frozen source; that would require new source identity/review.',
  'The author evidence uses Torch2.14.1; stock reviewer compatibility is determined separately on the unchanged Torch2.12 image.']
 result={'format':'sutro-dec7-independent-native-source-review-v1','status':'PASS','checked_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
  'pr':pr,'reviewed_head':HEAD[pr],'base_head':'2e7514dbf44f3c290f50ca043bc85e8ab117adf8',
  'source_path':str(source.relative_to(i/'source')),'source_sha256':sha(source),'source_bytes':len(raw),'function':FN[pr],
  'source_limit_bytes':20480,'headroom_bytes':20480-len(raw),'canonical_source_gate':'PASS','review_flags':c.review_flags(raw),
  'flags_resolution':'High-entropy literals are the reviewed minified CUDA source, not embedded dataset/weights. Exact source regeneration, Python AST parity outside CUDA strings, and independent C preprocessing/token checks bind the readable review to submitted bytes.',
  'method':d['method'],'native_kernels_reviewed':d['native_kernels'],'native_memory_and_dataflow':d['bounds'],
  'native_boundary':[
   'The submitted Python has no custom ctypes, host C/C++ library loader, process-memory read, network/file access, arbitrary integer-as-pointer injection or scorerside API. The only native entry points are fixed reviewed CUDA sources through torch.cuda._utils._nvrtc_compile/_cuda_load_module.',
   'Official Torch2.12 implementation was read: NVRTC compiles the static character strings to CUBIN; module loading resolves named GPU kernels; launch arguments are CUDA tensor data pointers and bounded Python integers on the current CUDA stream. No opaque binary or offline compiled module is supplied.',
   'Inline PTX is limited to numeric conversion, matrix multiply, exponentiation, shared-memory loading and asynchronous copies. No clock/globaltimer, process/device-memory scan, arbitrary external/global symbol or host syscall logic was found.',
   'All reviewed shared allocations are below48KiB per block and thread counts are at most1024. The async-copy protocol has valid16/4-byte sizes and zero-tail semantics, disjoint per-tile destinations, waited groups and barriers before reuse. Full warp participation is preserved for mma/ldmatrix/ballot/shuffle operations.'
  ],
  'call_state_and_contract':[
   'Literal entry point accepts exactly three arguments. It returns a10000-element CUDA int64 label vector; no query truth or scorer internals are passed into the model.',
   'Pointer-key fast path always calls graph.replay. The shape/device cache retains graph, original input tensor objects, prediction and workspaces; new-pointer same-shape calls copy all three current input tensors into captured buffers before replay.',
   'Every replay recomputes the metric/features/labels/solver or Parzen readout from current input values. Accumulation workspaces reset before native kernels. Infrastructure kernel/stream/graph caches are separate from fitted outputs; graph replay is not skipped on repeated pointers.',
   'Captured static tensors and explicit buffers are strongly rooted by the cache tuple; compiled kernel objects retain their loaded CUDA module handles. gc.collect/freeze occurs after ownership is installed. All compiler work and extra warm-up replays are confined to initialization, followed by synchronization.',
   'The output tensor is reused across calls, as permitted by immediate scorer serialization; no caller-visible snapshot/clone guarantee is claimed. No input-dependent recognition of MNIST versus foreign data, timing manipulation or cross-process persistence was found.'
  ],'lineage_and_credit':d['credits'],'robustness_and_evidence_limits':d['limits']+sparse,
  'CPU_evidence':{'static_evidence_sha256':sha(i/'static-evidence.json'),'snapshot_manifest_sha256':sha(i/'snapshot-manifest.json'),
                  'readable_sha256':sha(b/'readable.py'),'minifier_sha256':sha(b/'minify.py'),'regenerated_source_sha256':sha(i/'rebuilt-submission.py')},
  'primary_implementation_references':[
   {'url':'https://raw.githubusercontent.com/pytorch/pytorch/v2.12.0/torch/cuda/_utils.py','lines':'164-295,325-423,463-505','supports':'String compilation, CUBIN/module loading, tensor-pointer argument conversion and current-stream kernel launch.'},
   {'url':'https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cp-async','supports':'Source-size-short copies zero-fill the tail; committed groups require explicit waits.'},
   {'url':'https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#warp-level-matrix-instructions-ldmatrix','supports':'ldmatrix aligned/sync requires uniform participating warp control flow.'}],
  'remote_activity':{n:len(load(i/f'{n}.json'))for n in ['discussion','inline','reviews']},
  'blockers':[],'disposition':'Approve native static gate for one unchanged initial canonical sandboxed reviewer group. Passing saved author records or static inspection alone does not establish the official Modal80GB score.',
  'scope':'Full submitted Python/CUDA/PTX source read, bounded address/state reasoning and CPU-only macro/index proofs. No learner/Torch/Modal import or GPU execution by this reviewer. No formal all-input memory-safety/numerical proof or independent authentication of author execution is claimed.',
  'auditor_sha256':sha(Path(__file__))}
 with (out/'source-review.json').open('x')as f:f.write(json.dumps(result,indent=2,allow_nan=False)+'\n')
 print(json.dumps({'pr':pr,'status':'PASS','source_sha256':sha(source),'report_sha256':sha(out/'source-review.json')}),flush=True)
