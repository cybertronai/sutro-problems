"""Find nonnegative capacity prices certifying the best allocation for the given fixed SSA trace."""
from pathlib import Path
import time, json, math, argparse
from fractions import Fraction
import numpy as np
import highspy
from matmul.submissions.search_64431 import core
from matmul.submissions.best_63639 import _trace, _dual_bound
from . import archive as A

def prove(key, base, radius, limit):
 with A.connect(True) as db:
  digest=A.identify(db,key)
 ir=A.fetch(digest).decode()
 base.mkdir(parents=True,exist_ok=True)

 result=core.verify_ir(ir)
 p=core.parse_ir(ir)
 assert core.check_assignment(p)
 lives=core.lifetimes(p)
 tier=np.array([core.cost(p.assignment[i]) for i in lives])
 s,e,w=np.array(list(lives.values())).T
 count=len(w)
 K=int(tier.max())
 assert result["score"]==int(tier@w) and min(w)>0
 K+=1
 T=int(e.max())
 start=time.time()
 def stats(*a):
  print('elapsed %.3fs'%(time.time()-start),*a,flush=True)
 cap=2*np.arange(K+1)-1
 occ=np.zeros((K+1,T+1),dtype=np.int32)
 np.add.at(occ,(tier,s),1)
 np.add.at(occ,(tier,e),-1)
 occ=np.cumsum(occ,axis=1)[:,:-1]
 full=occ==cap[:,None]
 assert not np.any(full[K])
 assert np.all(occ[1:]<=cap[1:,None])
 which,when=np.where(full)
 m=len(which)
 # Each variable is a cumulative price after a gap at full occupancy.
 at=np.zeros((K+1,T+1),dtype=np.int32)
 at[which,when+1]=np.arange(1,m+1,dtype=np.int32)
 at=np.maximum.accumulate(at,axis=1)
 # variable 0 is fixed at zero. Other cumulative prices are nonnegative and monotonic.
 model=highspy.Highs()
 model.setOptionValue('output_flag',False)
 model.setOptionValue('threads',1)
 model.setOptionValue('solver','simplex')
 model.setOptionValue('time_limit',limit)
 inf=highspy.kHighsInf
 ub=np.full(m+1+count,inf)
 ub[0]=0
 model.addCols(len(ub),np.r_[np.zeros(m+1),np.ones(count)],np.zeros_like(ub),ub,0,np.zeros(len(ub)+1,np.int32),[],[])
 def add(rows,values,bounds):
  h=len(rows); idx=np.argsort(rows,axis=1)
  rows=np.take_along_axis(rows,idx,axis=1)
  values=np.take_along_axis(np.broadcast_to(values,rows.shape),idx,axis=1)
  # Aggregate repeated variable indices then discard zeros.
  for col in range(rows.shape[1]-1):
   mask=rows[:,col]==rows[:,col+1]
   values[mask,col+1]+=values[mask,col]
   values[mask,col]=0
  ok=(rows>0)&(values!=0)
  nn=np.r_[0,np.cumsum(ok.sum(axis=1))].astype(np.int32)
  status=model.addRows(h,np.full(h,-inf),np.asarray(bounds,dtype=float),int(nn[-1]),nn,rows[ok].astype(np.int32),values[ok].astype(float))
  assert status==highspy.HighsStatus.kOk,status
 v=np.arange(count)
 a,b=at[tier,s],at[tier,e]
 add(np.column_stack([at[which,when],at[which,when+1]]),[1,-1],np.zeros(m))
 def add_alt(v,k):
  add(np.column_stack([b[v],a[v],at[k,e[v]],at[k,s[v]],m+1+v]),[1,-1,-1,1,-1],(k-tier[v])*w[v])
 # The first unused tier and all higher tiers have zero rent.
 k=np.arange(1,K+1)
 vi,ki=np.where((tier[:,None]!=k)&(np.abs(tier[:,None]-k)<=radius))
 add_alt(vi,ki+1)
 stats('dimensions',len(ub),model.getNumRow())
 for i in range(50):
  model.run()
  st=model.getModelStatus()
  stats('round',i,st,'slack',model.getObjectiveValue(),'rows',model.getNumRow())
  assert st==highspy.HighsModelStatus.kOptimal
  y=np.asarray(model.getSolution().col_value)
  yy=y[at]
  cost=(yy[:,e]-yy[:,s])[1:]+w[None,:]*k[:,None]
  diff=cost[tier-1,v]-cost-y[m+1:]
  ki,vi=np.where(diff>1e-6)
  if len(vi)==0:break
  stats('add constraints',len(vi),'max violation',diff.max())
  add_alt(vi,ki+1)
 else:raise RuntimeError('did not converge')
 prices=yy[which,when+1]-yy[which,when]
 stats('positive prices',np.sum(prices>1e-8),'max',prices.max(),'fractional',np.sum(np.abs(prices-np.round(prices))>1.e-7))
 intervals,_,gaps=_trace(ir)
 for denom in [10000,10000000]:
  price_list=[]
  for j in np.flatnonzero(prices>1e-9):
   x=Fraction(float(prices[j])).limit_denominator(denom)
   if x>0:price_list.append([int(which[j]),int(when[j]),x.numerator,x.denominator])
  cert={'ir_sha256':result['sha256'],'modeled_tiers':K,'capacity_prices':price_list}
  lb=_dual_bound(intervals,gaps,cert)
  stats('exact lower bound',str(lb)[:120],float(lb),'integer bound',math.ceil(lb))
  if math.ceil(lb)==result["score"] or denom==10000000:
   (base/(digest[:16]+".certificate.json")).write_text(json.dumps(cert,separators=(',',':'))+'\n')
   (base/(digest[:16]+".rents")).write_text("".join(f"{z} {t} {n/d:.12g}\n" for z,t,n,d in price_list))
   if base==A.WORK/"certs":
    from .proofs import publish
    publish(base/(digest[:16]+".certificate.json"))
   return lb

if __name__=='__main__':
 p=argparse.ArgumentParser()
 p.add_argument("key",nargs="?",default=A.SEED_ID)
 p.add_argument("--base",type=Path,default=A.WORK/'certs')
 p.add_argument("--limit",type=float,default=300)
 p.add_argument("--radius",type=int,default=2)
 prove(**vars(p.parse_args()))
