"""Publish an allocation bound only after exact replay on its own program."""
from __future__ import annotations

import argparse
import json
import math
import os
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile

from . import archive as A
from .verify import certificate


def publish(file, regroup=False):
    A.check_scorer()
    payload=file.read_bytes()
    cert=json.loads(payload)
    key=cert['ir_sha256']
    body=A.fetch(key)
    with A.connect(True) as db:
        row=db.execute('SELECT score,seq FROM programs WHERE sha=?',(key,)).fetchone()
    lower=certificate(body,file)
    if regroup and 'relay_paths' in cert:
        raise ValueError("A path certificate already covers regrouping")
    if regroup or cert.get('regrouping'):
        from . import sumproof
        sumproof.check(body, cert)
        cert['regrouping']=True
        payload=(json.dumps(cert,sort_keys=True,separators=(',',':'))+'\n').encode()
    if lower>row['score']:
        raise ValueError('The certificate exceeds the verified program cost')
    name=sha256(payload).hexdigest()
    item=dict(sha=key,score=row['score'],lower=math.ceil(lower),seq=row['seq'],proof=name,
              prices=len(cert['capacity_prices']))
    if 'input_trees' in cert:
        scope=cert['input_trees']
        item['routing']='Sites' if scope.get('sites') else 'Erase'
        if scope.get('sites'):
            item['sites']=len(scope['sites'])
        item['inputs']=scope['count']
    if 'input_routing' in cert:
        scope=cert['input_routing']
        item['routing']=scope['mode']
        item['inputs']=scope['count']
    if cert.get('regrouping'):
        item['regrouping']=True
    if 'relay_paths' in cert:
        spec=cert['relay_paths']
        item['regrouping']=True
        if spec.get("motion"):
            raise ValueError("Publish variable timing in the motion study with its full scope")
        if spec.get("sites"):
            item["sites"]=len(spec["sites"])
            item["routing"]="Sites"
        item['relays']=spec['scope']
        item['relay_owners']=len(spec['owners'])
        item['input_paths']=spec.get('input_paths',False)
        item['forks']=len(spec.get('fork_inputs',[]))
        if spec.get('unlimited'):
            item['unlimited']=True
    folder=A.WORK/'proofs'
    folder.mkdir(exist_ok=True,parents=True)
    previous=folder/(key+'.json')
    def quality(m):
        access={None:0,'Products':1,'Relink':2,'Erase':3,'Sites':4}
        return (m['lower'],m.get('regrouping',False),m.get('inputs',0),access[m.get('routing')], 1+int(m.get('relays')=='both') if m.get('relays') else 0, m.get('relay_owners') or 768,m.get('input_paths',False) or m.get('forks',0)==512,m.get('forks',0),m.get('unlimited',False),m.get('sites',0))
    if previous.is_file():
        old=json.loads(previous.read_bytes())
        if quality(old)>quality(item):
            return old
    if cert.get('regrouping'):
        root=A.WORK/'certs'
        root.mkdir(exist_ok=True,parents=True)
        with NamedTemporaryFile(dir=root,delete=False) as f:
            f.write(payload)
            scratch=Path(f.name)
        ext= '.routing.json' if 'input_routing' in cert else '.regroup.json'
        if 'input_trees' in cert:
            ext='.sites.json' if 'sites' in item else '.trees.json'
        os.replace(scratch,root/(key[:16]+ext))
    if 'relay_paths' in cert:
        root=A.WORK/'certs'
        root.mkdir(exist_ok=True,parents=True)
        with NamedTemporaryFile(dir=root,delete=False) as f:
            f.write(payload)
            scratch=Path(f.name)
        ext=".relay-sites.json" if 'sites' in item else ".relay.json"
        os.replace(scratch,root/(key[:16]+ext))
    (folder/(name+'.proof')).write_bytes(payload)
    with NamedTemporaryFile(dir=folder,delete=False) as f:
        f.write((json.dumps(item,sort_keys=True)+'\n').encode())
        path=Path(f.name)
    os.replace(path,folder/(key+'.json'))
    return item

def rebind_relay(path,target):
    """Reuse prices on an identical contracted graph, checked on the actual IR."""
    from . import relayproof
    from matmul.submissions.search_64431 import core
    cert=json.loads(path.read_bytes())
    with A.connect(True) as db:
        key=A.identify(db,target)
    p,q=(relayproof.flatten(core.parse_ir(A.fetch(h).decode()))[0] for h in (cert['ir_sha256'],key))
    if (p.inputs,p.ops,p.outputs)!=(q.inputs,q.ops,q.outputs):
        raise ValueError("Contracted graphs differ")
    cert['ir_sha256']=key
    cert['relay_paths']['stripped_ops']=len(p.ops)
    with NamedTemporaryFile() as f:
        f.write((json.dumps(cert,sort_keys=True,separators=(',',':'))+'\n').encode())
        f.flush()
        return publish(Path(f.name))


def rebind(source,target):
    """Recheck a price table after changing only the physical addresses."""
    from matmul.submissions.search_64431 import core
    with A.connect(True) as db:
        original=A.identify(db,source)
        key=A.identify(db,target)
    a,b=(core.parse_ir(A.fetch(x).decode()) for x in (original,key))
    if (a.inputs,a.ops,a.outputs)!=(b.inputs,b.ops,b.outputs):
        raise ValueError("The operation graphs differ")
    root=A.WORK/'certs'
    cert=json.loads((root/(original[:16]+'.certificate.json')).read_bytes())
    if cert["ir_sha256"]!=original:raise ValueError("Mismatched certificate")
    cert["ir_sha256"]=key
    path=root/(key[:16]+'.certificate.json')
    raw=(json.dumps(cert,separators=(',',':'))+'\n').encode()
    with NamedTemporaryFile(dir=root,delete=False) as f:
        f.write(raw)
        tmp=Path(f.name)
    try:
        item=publish(tmp)
        os.replace(tmp,path)
    finally:
        tmp.unlink(missing_ok=True)
    return item


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('paths',nargs='*',type=Path)
    p.add_argument('--regroup',action='store_true',help='Also verify every single-use addition matching')
    args=p.parse_args()
    files=args.paths or [A.SEED.with_suffix('.certificate.json'),*sorted((A.WORK/'certs').glob('*.certificate.json'))]
    for file in files:
        r=publish(file,args.regroup)
        print(r['sha'][:16],r['lower'],r['score'],r['prices'],flush=True)
