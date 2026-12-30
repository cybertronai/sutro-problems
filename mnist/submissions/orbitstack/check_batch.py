"""Independent direct tensor equations for all 36,522 parameters after one batch.
The probe uses training words to check the first update on each supplied tape.
"""
import os
for k in ('VECLIB_MAXIMUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[k]='1'
from pathlib import Path
import argparse,subprocess,json,hashlib
import numpy as np
HERE=Path(__file__).resolve().parent
PROBE=r"""
int main(int argc,char** argv){
    if(argc!=4)return 1;
    Plan q(argv[1]);VM v(q,argv[2]);
    auto h=q.h;
    v.fragment(0);
    for(int i=0;i<h.n;i++){
        for(int j=0;j<81;j++)v.mem[h.store+i*82+j]=v.tape[i*81+j];
        v.mem[h.store+i*82+81]=v.tape[81*h.n+i];
    }
    for(int b=0;b<h.batch;b++){
        auto [i,m]=q.order[b];
        for(int j=0;j<82;j++)v.op({COPY,h.center,h.raw+j,h.store+i*82+j});
        v.fragment(5+m);v.fragment(1);v.fragment(2);
    }
    for(auto [p,addr,den]:q.slots){
        v.op({SET,p,addr,q.lr[0]});
        v.op({DIV,p,addr,addr,den});
    }
    v.fragment(3);
    ofstream f(argv[3],ios::binary);
    const auto& step=q.block[3];
    check(step.size()==q.grad.size()*14,"unexpected update");
    for(size_t j=0;j<step.size();j+=14){
        int addrs[4]={step[j+12].d,step[j+3].d,step[j+8].d,step[j+13].d};
        for(int r:addrs)f.write((char*)&v.mem.at(r),sizeof(float));
    }
    return f.good()?0:1;
}
"""
F=np.float32
def frac(x):
    return np.asarray(np.rint(np.asarray(x)*(1<<23)),np.float32)/F(1<<23)
def accumulate(x):
    y=np.zeros_like(x[0])
    for v in x:y+=v
    return y
def one(tape,n,seed,s,p,shift,shear,width):
    rng=np.random.Generator(np.random.PCG64(8119))
    chosen=rng.permutation(n)[:50]
    modes=rng.integers(1,193,n)[:50]-1
    transform=np.random.Generator(np.random.PCG64(seed+201)).uniform(-1,1,(192,6))
    x=tape[:81*n].reshape(n,81)[chosen]
    y=tape[81*n:82*n][chosen].astype(int)
    pix=np.zeros((50,9,9),np.float32)
    for b,mode in enumerate(modes):
        a,c,f,g,h,k=transform[mode]*np.array([shear,shear,shift,shear,shear,shift])
        for i in range(9):
            for j in range(9):
                u=min(8,max(0,i+a*(i-4)+c*(j-4)+f))
                v=min(8,max(0,j+g*(j-4)+h*(i-4)+k))
                row,col=min(7,int(u)),min(7,int(v))
                u,v=u-row,v-col
                w=np.rint(np.array([(1-u)*(1-v),(1-u)*v,u*(1-v)])*65536).astype(int)
                if w.sum()>65536:w[w.argmax()]-=w.sum()-65536
                w=np.append(w,65536-w.sum())
                ix=row*9+col+np.array([0,1,9,10])
                pix[b,i,j]=accumulate(x[b,ix]*w.astype(np.float32))/F(65536)-frac(.1)

    gen=np.random.default_rng(seed)
    def init(i,j,r=1):
        return frac(gen.standard_normal((i,j))*np.sqrt(2/i)*r)
    a=init(s*s,8,.7)
    w=init(p*p*8,16)
    v=np.concatenate([init(256,8)for _ in range(3)],1)
    g=init(24,10)
    m=10-s
    u=m+1-p
    q=np.arange(u)[:,None]-np.linspace(0,u-1,4)
    q=np.maximum(0,1-np.abs(q)/width)
    q=frac(q/q.sum(0))
    first=np.lib.stride_tricks.sliding_window_view(pix,(s,s),axis=(1,2)).reshape(50,m,m,s*s)
    x=np.zeros((50,m,m,8),np.float32)
    for j in range(s*s):x+=first[:,:,:,j:j+1]*a[j]
    slope1=np.where(x>0,F(1),frac(.1))
    x*=slope1
    patches=np.lib.stride_tricks.sliding_window_view(x,(p,p),axis=(1,2))
    patches=patches.transpose(0,1,2,4,5,3).reshape(50,u,u,p*p*8)
    z=np.zeros((50,16,u,u),np.float32)
    for j in range(p*p*8):
        z+=patches[:,None,:,:,j]*w[None,j,:,None,None]
    d=np.where(z>0,F(1),frac(.1))
    z*=d
    side=u
    u=np.zeros((50,16,4,side),np.float32)
    for i in range(side):
        u+=z[:,:,i:i+1,:]*q[i,:,None]
    r=np.zeros((50,16,4,4),np.float32)
    for j in range(side):
        r+=u[:,:,:,j:j+1]*q[j,:]
    r=r.reshape(50,256)
    hidden=np.zeros((50,24),np.float32)
    for j in range(256):hidden+=r[:,j:j+1]*v[j]
    slope=np.where(hidden>0,F(1),frac(.1))
    hidden*=slope
    scores=np.zeros((50,10),np.float32)
    for j in range(24):scores+=hidden[:,j:j+1]*g[j]
    pos=np.maximum(0,1+(scores-scores.max(1,keepdims=True))/64)
    for _ in range(6):pos*=pos
    err=np.eye(10,dtype=np.float32)[y]-pos/accumulate(pos.T)[:,None]
    dg=accumulate(hidden[:,:,None]*err[:,None,:])
    dh=np.zeros_like(hidden)
    for j in range(10):dh+=err[:,j:j+1]*g[None,:,j]
    dh*=slope
    dv=accumulate(r[:,:,None]*dh[:,None,:])
    dr=np.zeros_like(r)
    for block in range(3):
        tmp=np.zeros_like(r)
        for j in range(block*8,block*8+8):tmp+=dh[:,j:j+1]*v[None,:,j]
        dr+=tmp
    dr=dr.reshape(50,16,4,4)
    du=np.zeros_like(u)
    for j in range(4):du+=dr[:,:,:,j:j+1]*q[:,j]
    dz=np.zeros_like(z)
    for i in range(4):dz+=du[:,:,i:i+1,:]*q[:,i,None]
    dz*=d

    dx=np.zeros_like(x)
    wb=w.reshape(p,p,8,16)
    for c in range(16):
        for i in range(side):
            for j in range(side):
                dx[:,i:i+p,j:j+p,:]+=wb[:,:,:,c]*dz[:,c,i,j,None,None,None]
    dx*=slope1
    state=[];grad=[]
    def convolution(patches,signal,w0):
        grads=np.zeros((50,*w0.shape),np.float32)
        biases=np.zeros((50,w0.shape[1]),np.float32)
        for i in range(patches.shape[1]):
            for j in range(patches.shape[2]):
                grads+=patches[:,i,j,:,None]*signal[:,i,j,None,:]
                biases+=signal[:,i,j,:]
        state.extend([w0.ravel(),np.zeros(w0.shape[1],np.float32)])
        grad.extend([accumulate(grads).ravel(),accumulate(biases)])
    convolution(first,dx,a)
    convolution(patches,dz.transpose(0,2,3,1),w)
    for s in (0,8,16):
        state.extend([v[:,s:s+8].ravel(),np.zeros(8,np.float32)])
        grad.extend([dv[:,s:s+8].ravel(),accumulate(dh[:,s:s+8])])
    state.extend([g.ravel(),np.zeros(10,np.float32)])
    grad.extend([dg.ravel(),accumulate(err)])
    w0=np.concatenate(state)
    s=np.concatenate(grad)/F(50)
    mu=s*frac(.1)
    scale=frac(.001)
    scale=scale+(s*s/scale-scale)*frac(.0025)
    step=frac(.0075/3*np.sqrt(1-.995)/(1-.9))
    updated=w0+mu*step/(scale+F(1)/F(1e6))
    return np.column_stack([updated,mu,scale,np.zeros_like(s)]).astype('<f4')

def direct(tape,n):
    # The model generator is never imported. Constants mirror the locked specification.
    variants=[(91,3,2,.26,.11,1.72),(64,4,2,.32,.16,1.65),(77,3,3,.28,.115,1.55),
              (133,4,2,.30,.135,1.41),(84,3,3,.32,.165,1.56)]
    return np.vstack([one(tape,n,*cfg) for cfg in variants])
def compile_probe(folder):
    path=folder/'probe.cpp'
    source=(HERE/'trace.cpp').read_text().split('int main(int argc,char** argv)')[0]
    path.write_text(source+PROBE)
    exe=folder/'probe'
    subprocess.run([os.environ.get('CXX','c++'),'-O3','-std=c++17','-ffp-contract=off','-I',str(HERE),path,'-o',exe],check=True)
    return exe

def compare(exe,trace,tape,out,n):
    subprocess.run([exe,trace,tape,out],check=True)
    ref=direct(np.fromfile(tape,dtype='<f4',count=82*n),n)
    got=np.fromfile(out,dtype='<f4').reshape(-1,4)
    if ref.shape!=(36522,4) or got.shape!=ref.shape or ref.tobytes()!=got.tobytes():
        raise ValueError('first update mismatch: '+str(np.count_nonzero(ref.view('<u4')!=got.view('<u4'))))
    return hashlib.sha256(ref.tobytes()).hexdigest()

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    folder=parser.parse_args().run.resolve()
    seeds=json.loads((folder/'score.json').read_text())['dataset_seeds']
    dst=folder/'first_steps'
    dst.mkdir()
    exe=compile_probe(dst)
    logs=[]
    for seed in seeds:
        digest=compare(exe,folder/'program.bin',folder/str(seed)/'tape.f32',dst/f'{seed}.bin',10000)
        logs.append(dict(seed=seed,state_sha256=digest))
    record=dict(parameters=36522,words_compared_per_draw=146088,
                fields=['weights','first moment','adaptive scale','reset gradient'],
                identical_binary32=True,draws=logs)
    (folder/'first_steps.json').write_text(json.dumps(record,indent=2)+'\n')
    print(f'First-update binary32 agreement on all {len(logs)} datasets')
