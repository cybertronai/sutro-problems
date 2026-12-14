"""Price VM addresses independently of the affine scorer and its placement code."""
import numpy as np
import json,sys
from pathlib import Path

def verify(grid,trace):
    counts=np.fromfile(trace,dtype='<u8').astype(np.int64).reshape(4,-1)
    assert counts.shape[1]==grid['program_scratch_words']
    # Only distance matters within a tile. Enumerate concentric shells.
    dist=np.zeros(129,dtype=np.int64)
    for x in range(-64,64):
        for y in range(-63,65):
            if -32<=x<=31 and -31<=y<=32:continue
            dist[abs(x)+abs(y)]+=1
    shell=np.repeat(np.arange(len(dist)),dist)
    assert shell.shape==(12288,) and shell[0]==32
    by_kind=np.zeros((4,3),dtype=np.int64)
    used=0
    for ring in range(500):
        for row in range(min(124,ring)+1):
            for col in sorted({125+ring-row,125-ring+row}):
                if not 0<=col<250 or used>=counts.shape[1]:continue
                radii=shell[int(row==0):][:counts.shape[1]-used]
                hits=counts[:,used:used+len(radii)]
                hitsum=hits.sum(1)
                by_kind[:,0]+=hitsum
                by_kind[:,1]+=hits@(2*radii+256*ring)
                by_kind[:,2]+=hitsum*np.array([2*ring+1,(ring+2 if ring else 1),
                                             (ring+2 if ring else 1),2*ring+1])
                used+=len(radii)
        if used==counts.shape[1]:break
    assert used==counts.shape[1]
    out={}
    for name,(n,e,t) in zip(['reads','writes','input_destinations','output_sources'],by_kind):
        out[name]=dict(scratch_accesses=int(n),energy_fj=int(e),cycles=int(t))
    for k,name in enumerate(['input','output']):
        n=int(by_kind[2+k,0])
        assert n==grid[name+'_tape_words']
        r=np.abs(np.arange(n)%250-125)
        out[name+'_stage_and_tape']=dict(stage_scratch_accesses=n,tape_instructions=n,
            energy_fj=int((192+256*r).sum()),cycles=int((2+np.where(r==0,1,(r+2 if k else 2*r+1))).sum()))
    assert grid['components']==out
    assert sum(x['energy_fj'] for x in out.values())==grid['energy_fj']
    assert sum(x['cycles'] for x in out.values())==grid['cycles']
    assert 4*(used+250)==grid['peak_allocated_scratch_bytes']
    return out
if __name__=='__main__':
    print(json.dumps(verify(json.loads(Path(sys.argv[1]).read_bytes()),sys.argv[2]),indent=2))
