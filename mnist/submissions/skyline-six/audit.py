"""Independent checks for a Skyline Six run. Reads the completed trace and data files."""
import argparse,time
import json
from evaluate import np,sha,dump,Path,digest,HERE,ARTIFACTS

def require(value,msg):
    if not value:
        raise ValueError(msg)

def check_grid(folder,record):
    verify=record['grid']
    trace=folder/'program.bin'
    require(sha(trace)==record['trace_sha256'],'trace digest changed')
    op,p,d,a,b,c=np.fromfile(trace,dtype='<i4').reshape(-1,6).T
    layout=folder/str(record['dataset_seeds'][0])/'placement.csv'
    require(sha(layout)==verify['placement_sha256'],'placement digest changed')
    addr,owner,row,u,v,dist,hits=np.loadtxt(layout,dtype=np.int64,delimiter=',',skiprows=1).T
    require((owner==addr//512).all() and not row.any(),'owner mismatch')
    require(len(set(addr))==len(addr)==len(set(zip(owner,u,v))),'duplicate scratch assignment')
    require((np.maximum(u,v)<128).all() and (np.minimum(u,v)>=0).all(),'out of bounds')
    require(((u<32)|(u>95)|(v<32)|(v>95)).all(),'reserved scratch')
    require(np.array_equal(abs(u-64)+abs(v-63),dist),'placement distance')
    count=np.zeros(512*250,np.int64)
    min_write=np.full_like(count,len(op))
    min_read=np.full_like(count,len(op))
    mesh=cyc=nr=nw=0
    for role,live,write in [(a,(op!=0)&(op!=9),False),(b,(op>=2)&(op<=8),False),(c,op==8,False),(d,op!=10,True)]:
        q=role[live]
        require((q>=0).all() and (q<len(count)).all(),'invalid operand')
        count+=np.bincount(q,minlength=len(count))
        np.minimum.at(min_write if write else min_read,q,np.flatnonzero(live))
        hops=abs(q//512-p[live]).astype(np.int64)
        mesh+=int(hops.sum()*256)
        cyc+=int(len(q)+hops.sum()+(np.count_nonzero(hops) if write else hops.sum()))
        if write:
            nw+=int(np.count_nonzero(hops))
        else:
            nr+=int(np.count_nonzero(hops))
    require(np.array_equal(count[addr],hits) and count.sum()==hits.sum(),'operand frequency mismatch')
    require((min_read[addr]>min_write[addr]).all(),'uninitialized read')
    require(np.array_equal(p[op==9],np.arange(19000)%250),'input port order')
    require(np.array_equal(p[op==10],np.arange(1000)%250),'output port order')
    require((d[op==9]//512==p[op==9]).all() and (a[op==10]//512==p[op==10]).all(),'nonlocal tape')
    local=int(hits@np.maximum(50,2*dist))
    tape=int(np.count_nonzero(op>=9)*64)
    total=local+mesh+tape
    cyc+=tape//64
    calculated=dict(local_word_hops=local,tape_word_hops=tape,mesh_word_hops=mesh,
        energy_fJ=total,cycles=cyc,peak_scratch_bytes=4*len(addr),
        max_scratch_bytes_one_tile=4*int(np.bincount(owner).max()),
        active_processors=len(set(p)),remote_reads=nr,remote_writes=nw)
    for k,val in calculated.items():
        require(val==verify[k],'score mismatch '+k)
    calculated.update(instructions=len(op),addresses=len(addr),local_min_distance=int(dist.min()),
                      local_max_distance=int(dist.max()),sources_initialized=True)
    return calculated

def independent(tape):
    # Dense double-precision centered covariances, direct solves and NumPy logdet.
    # The scored program uses a binary32 affine sweep and approximate pivot logs.
    pixels=tape[:18000].astype(np.float64).reshape(2000,9)
    y=tape[18000:].astype(int)
    v=12*pixels
    u=v+v/(v+1/64)
    a=(u[:,3]+u[:,5]-3*u[:,4])/8
    f=np.column_stack([u[:,0]-u[:,3],u[:,2]-u[:,5],u[:,6]-u[:,3],u[:,8]-u[:,5],
                       u[:,1]+a,u[:,7]+a])
    costs=[]
    for k in range(10):
        group=f[:1000][y==k]
        require(len(group)>0,'empty reference group')
        center=group.mean(axis=0)
        diff=group-center
        cov=diff.T@diff/len(group)+np.eye(6)/64
        residual=f[1000:]-center
        distance=(np.linalg.solve(cov,residual.T).T*residual).sum(axis=1)
        costs.append(distance+np.linalg.slogdet(cov)[1])
    return np.column_stack(costs)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    folder=parser.parse_args().out
    start=time.perf_counter()
    record=json.loads((folder/'score.json').read_text())
    require(record['source_sha256']=={n:sha(HERE/n) for n in ARTIFACTS},'source changed')
    bill=check_grid(folder,record)
    rows=[]
    for row in record['draws']:
        d=folder/str(row['seed'])
        require(sha(d/'tape.f32')==row['tape_sha256'],'input changed')
        require(sha(d/'prediction.f32')==row['prediction_sha256'],'prediction changed')
        require(sha(d/'placement.csv')==record['grid']['placement_sha256'],'map changed')
        tape=np.fromfile(d/'tape.f32',dtype='<f4')
        y=np.fromfile(d/'prediction.f32',dtype='<f4').astype(int)
        require(digest(tape[:9000])==row['train_x_sha256'],'training data')
        require(digest(tape[9000:18000])==row['test_x_sha256'],'test data')
        require(digest(tape[18000:].astype(np.uint8))==row['train_labels_sha256'],'training labels')
        costs=independent(tape)
        ref=costs.argmin(1)
        margins=costs[np.arange(1000),y]-costs.min(axis=1)
        rows.append(dict(seed=row['seed'],matched=int((y==ref).sum()),
                         mismatch_indices=np.flatnonzero(y!=ref).tolist(),max_reference_gap=float(margins.max())))
    report=dict(grid=bill,reference_comparisons=rows,matched=sum(x['matched'] for x in rows),
                total=1000*len(rows),seconds=time.perf_counter()-start)
    dump(folder/'audit.json',report)
    print('Repriced',bill['energy_fJ'],'fJ and',bill['cycles'],'cycles')
    print('Independent float64 reference agreement',report['matched'],'/',report['total'])
if __name__=='__main__':
    main()
