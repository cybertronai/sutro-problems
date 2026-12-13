"""Lower affine loops to a small sequential VM. Compression only on the outer repeats."""
from pathlib import Path
import json, sys, struct

OPS = ['set','recv','send','copy','add','sub','mul','div','lt','eq','select']

def lower(doc,dest):
    pointers={}
    limit=0
    for region in doc['regions']:
        pointers[region['name']]=limit
        limit+=region['words']
    def leaves(items,idx):
        def ref(arg):
            q=pointers[arg['region']]+arg['offset']
            for var,s in arg['coefficients'].items():
                q+=s*idx[var]
            if q<0 or q>=limit:raise ValueError(q)
            return q
        for it in items:
            if 'loop' in it:
                for k in range(it['start'],it['start']+it['count']):
                    yield from leaves(it['body'],dict(idx,**{it['loop']:k}))
            else:
                kind=it['op']
                if kind=='cmp':
                    kind=it.get('predicate','lt')
                args=[ref(it['dst'])] if kind!='send' else [0]
                if kind=='set':
                    args.append(it['imm'])
                else:
                    args.extend(map(ref,it['src']))
                yield [OPS.index(kind),*args,*([0]*(4-len(args)))]
    # A reference in an outer iteration is affine in its index. Save the slope
    # with that operand so the replay need not implement grid loop variables.
    with open(dest,'wb') as f:
        f.write(struct.pack('<2I',limit,len(doc['body'])))
        for node in doc['body']:
            if 'loop' not in node:
                a,=leaves([node],{})
                f.write(struct.pack('<12I',1,1,*a,*([0]*5)))
                continue
            count=node['count']
            start=node['start']
            header=f.tell()
            f.write(bytes(8))
            def unfold(i):
                return leaves(node['body'],{node['loop']:start+i})
            num=0
            for a,b in zip(unfold(0),unfold(int(count>1)),strict=True):
                inc=[v-u for u,v in zip(a,b)]
                f.write(struct.pack('<5I5i',*a,*inc))
                num+=1
            pos=f.tell()
            f.seek(header)
            f.write(struct.pack('<2I',count,num))
            f.seek(pos)
if __name__=='__main__':
    lower(json.loads(Path(sys.argv[1]).read_bytes()),sys.argv[2])
