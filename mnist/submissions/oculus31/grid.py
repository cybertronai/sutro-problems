"""Oculus 31. Build the complete fixed-schedule FP32 learner, including both tapes."""
import sys
import struct
import json
import math
from pathlib import Path

D = 31
K = 10
P = D*(D+1)//2
KEEP = [9*r+c for r in range(9) for c in range(9)
        if (r-4)**2*10+(c-4)**2*17 <= 108]
assert len(KEEP) == D
def pack(i):
    return i*D-i*(i-1)//2
def bits(v):
    return struct.unpack('<I',struct.pack('<f',v))[0]

def generate(n=10000,m=10000):
    from affine import ref as r, ins as op, loop, make_program
    buffers = dict(tmp=20, x=D, e=D, key=K, count=K, bias=K,
                   mu=D*K, tri=P*K, frame=81, cache=D*n)
    root = [loop('z',length,[op('set',r(tag,z=1),0)]) for tag,length in buffers.items()]
    for j in range(K):
        root.append(op('set',r('key',j),j))
    constants = {}
    def f(x):
        if x not in constants:
            constants[x]=r('fixed',len(constants))
        return constants[x]
    u,v,w,b,lab,gate,den,tr,inv,acc,best,digit,logx,ln,a,y,p,t,h,sp = [r('tmp',j) for j in range(20)]
    def load():
        seq = [loop('inpix',81,[op('recv',r('frame',inpix=1))])]
        # Monotone two-knee contrast map, no roots or learned literals.
        for j,i in enumerate(KEEP):
            x = r('frame',i)
            seq += [op('add',u,x,f(.02)),op('div',u,x,u),
                    op('add',v,x,f(.25)),op('mul',w,x,f(1.5)),op('div',v,w,v),
                    op('add',u,u,v),op('mul',w,x,f(3)),op('add',r('x',j),u,w)]
        return seq
    root.append(loop('row',n,load()+[loop('i',D,[op('copy',r('cache',row=D,i=1),r('x',i=1))])]))
    key=r('key',c=1)
    count=r('count',c=1)
    bias=r('bias',c=1)
    def mu(i=0,**more):return r('mu',i,c=D,**more)
    def C(i,row,**more):return r('tri',pack(i)+row-i,c=P,**more)
    one=f(1)
    zero=f(0)
    fit=[op('cmp',b,lab,key,predicate='eq'),op('select',gate,b,one,zero),op('add',count,count,gate)]
    for i in range(D):
        fit += [op('mul',u,r('x',i),gate),op('add',mu(i),mu(i),u),
                loop('j',D-i,[op('mul',v,u,r('x',i,j=1)),
                               op('add',C(i,i,j=1),C(i,i,j=1),v)])]
    root.append(loop('row',n,[op('recv',lab),loop('i',D,[op('copy',r('x',i=1),r('cache',row=D,i=1))]),loop('c',K,fit)]))

    # For x in [0.5,2], use the odd series of atanh through degree 13.
    def logarithm():
        return [op('set',ln,0),loop('scale',24,[
            op('cmp',b,logx,f(.5)),op('mul',t,logx,f(2)),op('select',logx,b,t,logx),
            op('sub',t,ln,f(math.log(2))),op('select',ln,b,t,ln),
            op('cmp',b,f(2),logx),op('mul',t,logx,f(.5)),op('select',logx,b,t,logx),
            op('add',t,ln,f(math.log(2))),op('select',ln,b,t,ln)]),
            op('sub',a,logx,one),op('add',t,logx,one),op('div',a,a,t),
            op('mul',y,a,a),op('copy',p,a),op('copy',h,a)]+[
            z for i in range(3,14,2) for z in (op('mul',p,p,y),op('div',t,p,f(i)),op('add',h,h,t))
        ]+[op('mul',h,h,f(2)),op('add',ln,ln,h)]

    solve=[op('cmp',b,count,one),op('select',den,b,one,count),
           op('copy',logx,den)]+logarithm()+[
           op('mul',bias,ln,f(-2)),op('set',tr,0),
           loop('ix',D,[op('div',mu(ix=1),mu(ix=1),den)])]
    for i in range(D):
        solve += [loop('j',D-i,[op('div',v,C(i,i,j=1),den),op('mul',w,mu(i),mu(i,j=1)),
                                 op('sub',C(i,i,j=1),v,w)]),op('add',tr,tr,C(i,i))]
    solve += [op('mul',tr,tr,f(.05/D)),op('add',tr,tr,f(1e-4))]
    for i in range(D):
        solve.append(op('add',C(i,i),C(i,i),tr))
    # In-place LDL^T. Each lower column is consumed in ascending row order.
    for i in range(D):
        solve += [op('copy',logx,C(i,i))]+logarithm()+[op('add',bias,bias,ln)]
        for j in range(i+1,D):
            solve += [op('div',v,C(i,j),C(i,i)),
                      loop('k',D-j,[op('mul',w,v,C(i,j,k=1)),
                                    op('sub',C(j,j,k=1),C(j,j,k=1),w)]),
                      op('copy',C(i,j),v)]
        solve.append(op('div',C(i,i),one,C(i,i)))
    solve += [op('cmp',b,count,one),op('select',bias,b,f(1.e20),bias)]
    root.append(loop('c',K,solve))

    classify=[op('copy',acc,bias),
              loop('j',D,[op('sub',r('e',j=1),r('x',j=1),mu(j=1))])]
    for i in range(D):
        z=r('e',i)
        classify.extend([op('mul',v,z,z),op('mul',w,v,C(i,i)),op('add',acc,acc,w)])
        if i+1<D:
            q=r('e',i+1,j=1)
            classify.append(loop('j',D-i-1,[op('mul',u,z,C(i,i+1,j=1)),op('sub',q,q,u)]))
    classify += [op('cmp',b,acc,best),op('select',digit,b,key,digit),op('select',best,b,acc,best)]
    root.append(loop('query',m,load()+[op('copy',best,f(1.e30)),op('set',digit,0),
                                    loop('c',K,classify),op('send',digit)]))
    setup=[op('set',addr,bits(x)) for x,addr in constants.items()]
    return make_program([('fixed',len(setup)),*buffers.items()],setup+root,
                        dict(algorithm='Oculus 31, two-knee intensity map and packed LDL Gaussian discriminants',
                             train=n,test=m,features=KEEP,learner_seed=None,shrink=.05,diagonal_floor=.0001))

if __name__=='__main__':
    sys.path.insert(0,sys.argv[1])
    from score import score
    target=Path(sys.argv[2])
    target.mkdir(exist_ok=True,parents=True)
    doc=generate()
    out=score(doc)
    (target/'program.json').write_text(json.dumps(doc,separators=(',',':')),encoding='ascii')
    (target/'grid.json').write_text(json.dumps(out,indent=2),encoding='ascii')
    print({k:out[k] for k in ('energy_fj','cycles','peak_allocated_scratch_bytes','program_sha256','time_to_score_seconds')})
