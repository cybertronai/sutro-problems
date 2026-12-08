from pathlib import Path
import sys,importlib.util,inspect,json,hashlib,datetime,time
E=Path(__file__).resolve().parent;SP=E/'run/sparse-parity';sys.path.insert(0,str(SP));sys.dont_write_bytecode=True
p=SP/'test_projected_static40_53998.py';spec=importlib.util.spec_from_file_location('review_authored_tests',p);m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m)
rows=[]
for name,f in sorted(vars(m).items()):
 if name.startswith('test_')and inspect.isfunction(f):
  assert not inspect.signature(f).parameters;start=time.monotonic();f();rows.append({'test':name,'status':'PASS','seconds':time.monotonic()-start});print('PASS',name,flush=True)
assert len(rows)==4
(E/'authored-test-replay.json').write_text(json.dumps({'status':'PASS','methods':4,'results':rows,'execution':'Direct invocation of statically reviewed no-fixture plain-assert test functions; pytest runner unavailable and not installed.','test_source_sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()},indent=2)+'\n')
