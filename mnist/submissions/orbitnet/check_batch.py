"""Independent direct tensor equations for all 6,690 parameters after one batch.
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
def direct(tape,n):
    rng=np.random.Generator(np.random.PCG64(44001))
    chosen=rng.permutation(n)[:50]
    modes=rng.integers(1,193,n)[:50]-1
    transform=np.random.Generator(np.random.PCG64(44002)).uniform(-1,1,(192,6))
    x=tape[:81*n].reshape(n,81)[chosen]
    y=tape[81*n:82*n][chosen].astype(int)
    pix=np.zeros((50,9,9),np.float32)
    for b,mode in enumerate(modes):
        a,c,f,g,h,k=transform[mode]*np.array([.125,.125,.28,.125,.125,.28])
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
    gen=np.random.default_rng(44)
    def init(i,j,r=1):
        return frac(gen.standard_normal((i,j))*np.sqrt(2/i)*r)
    w=init(16,16,.7)
    v=np.concatenate([init(256,8)for _ in range(3)],1)
    g=init(24,10)
    q=np.arange(6)[:,None]-np.linspace(0,5,4)
    q=np.maximum(0,1-np.abs(q)*.5)
    q=frac(q/q.sum(0))
    patches=np.lib.stride_tricks.sliding_window_view(pix,(4,4),axis=(1,2)).reshape(50,6,6,16)
    z=np.zeros((50,16,6,6),np.float32)
    for j in range(16):
        z+=patches[:,None,:,:,j]*w[None,j,:,None,None]
    d=np.where(z>0,F(1),frac(.08))
    z*=d
    u=np.zeros((50,16,4,6),np.float32)
    for i in range(6):
        u+=z[:,:,i:i+1,:]*q[i,:,None]
    r=np.zeros((50,16,4,4),np.float32)
    for j in range(6):
        r+=u[:,:,:,j:j+1]*q[j,:]
    r=r.reshape(50,256)
    hidden=np.zeros((50,24),np.float32)
    for j in range(256):hidden+=r[:,j:j+1]*v[j]
    slope=np.where(hidden>0,F(1),frac(.08))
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
    dw_each=np.zeros((50,16,16),np.float32)
    db_each=np.zeros((50,16),np.float32)
    for i in range(6):
        for j in range(6):
            dw_each+=patches[:,i,j,:,None]*dz[:,None,:,i,j]
            db_each+=dz[:,:,i,j]
    state=[w.ravel(),np.zeros(16,np.float32)]
    grad=[accumulate(dw_each).ravel(),accumulate(db_each)]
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
    step=frac(.011/3*np.sqrt(1-.995)/(1-.9))
    updated=w0+mu*step/(scale+F(1)/F(1e6))
    return np.column_stack([updated,mu,scale,np.zeros_like(s)]).astype('<f4')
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
    if ref.shape!=(6690,4) or got.shape!=ref.shape or ref.tobytes()!=got.tobytes():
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
    record=dict(parameters=6690,words_compared_per_draw=26760,
                fields=['weights','first moment','adaptive scale','reset gradient'],
                identical_binary32=True,draws=logs)
    (folder/'first_steps.json').write_text(json.dumps(record,indent=2)+'\n')
    print(f'First-update binary32 agreement on all {len(logs)} datasets')
