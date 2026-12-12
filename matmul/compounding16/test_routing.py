"""Small independent reference checks for native routing and pricing."""
import ctypes
from pathlib import Path
from random import Random
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from matmul.constructive16.panel_search.donors import Library,UNIT
from matmul.submissions.search_64431 import core
from . import archive as A,relay,pricetree as PT
from . import pricefit,trade,team

def brute(room, req):
    k=room.shape[1]-1
    space=[sum(1<<l for l in range(1,k+1) if row[l]) for row in room]
    current={1<<l:0 for l in range(1,k+1) if room[0,l]}
    for t,bits in enumerate(space):
        nxt={}
        for mask,cost in current.items():
            mask &= bits
            if not mask:continue
            rem=bits&~mask
            add=rem
            while True:
                fee=cost
                holds=mask
                pending=add
                while pending:
                    fee+=(holds&-holds).bit_length()-1
                    holds|=pending&-pending
                    pending&=pending-1
                if t in req:fee+=(holds&-holds).bit_length()-1
                nxt[holds]=min(nxt.get(holds,999),fee)
                if not add:break
                add=(add-1)&rem
        current=nxt
    return min(current.values(),default=None)


class RoutingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp=tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.folder=Path(tmp.name)
        mock=patch.object(A,'WORK',cls.folder)
        mock.start()
        cls.addClassCleanup(mock.stop)
        for fn in (relay.native,relay.fast_functions,PT.native):
            fn.cache_clear()
            cls.addClassCleanup(fn.cache_clear)
        for name in ('relay','pricetree'):
            subprocess.run(['g++','-std=c++17','-Wall','-Wextra','-O2','-fPIC','-shared',str(A.HERE/(name+'.cpp')),'-o',str(cls.folder/(name+'.so'))],check=True)
        cls.lib=Library(A.SEED.read_text())

    def test_compare_every_small_state(self):
        # The reference visits every subset of available tiers on every tick.
        # It makes no dominance or event skipping assumptions.
        r=Random(76)
        count=0
        for n in range(1,11):
            for k in range(1,6):
                for _ in range(400):
                    times=sorted(set([n-1]+r.sample(range(n),r.randint(0,n))))
                    room=np.array([[0]+[r.randint(0,1) for i in range(k)] for t in range(n)],dtype=np.int16)
                    req=[(t+1)*UNIT for t in times]
                    target=brute(room,times)
                    p,stats=relay.solve(room,req,0,500,live=6,add=6,pref=1,seed=12+count)
                    result=stats['cost'] if p is not None else None
                    self.assertEqual(result,target)
                    if p:
                        relay.book(room,p.intervals(req),-1)
                        self.assertGreaterEqual(room[:,1:].min(),0)
                    count+=1
        self.assertEqual(count,20000)

    def test_availability_matches_fresh_scan(self):
        lib=self.lib
        room=np.ascontiguousarray(lib.free,dtype=np.int16)
        av=relay.Availability(room)
        rng=Random(81)
        items=rng.sample(team.neighborhoods(lib,16,'adjacent'),60)
        from collections import Counter
        for i,j in items:
            av.release(team.reservations(lib.cells[i])+team.reservations(lib.cells[j]))
            for r in (i,j):relay.book(room,lib.cells[r],1)
            outcomes=[]
            for method in (None,av):
                stats=Counter()
                paths=team.route(room,lib,(i,j),stats,30,1,2,Random(1117+i),4,4,True,method)
                outcomes.append((paths,stats))
            self.assertEqual(*outcomes)
            for r in (i,j):relay.book(room,lib.cells[r],-1)
        np.testing.assert_array_equal(room,lib.free)

    def test_endpoints_and_conflicts(self):
        room=np.ones((5,4),dtype=np.int16)
        room[1,2]=2
        a=[(2,0,2)]
        b=[(2,1,3)]
        self.assertIsNone(team.intersection(room,[a,b],0))
        self.assertIsNone(trade.blockers(room,a,2,1,3))
        room[1,2]=1
        for mode in range(3):self.assertEqual(team.intersection(room,[a,b],mode),(1,2))
        self.assertEqual(trade.blockers(room,a,2,1,3),(1,2))
        self.assertIsNone(team.intersection(room,[a,[(2,2,3)]],0))

    def test_price_tree(self):
        c=self.lib
        price=PT.load_rent(c,A.SEED.with_suffix('.rents'))
        for scale in [0.,1.]:
            rent,events=PT.integer_rents(price*scale)
            for raw in [0,1,77,211,255,424,511]:
                previous=None
                for look in (1,3,16):
                    q,fee,_=PT.price(c,raw,rent,events,look)
                    if not scale:
                        self.assertEqual(fee,16*PT.SCALE)
                        self.assertEqual(q.tiers,(1,))
                    self.assertTrue(all(x<j+1 for j,x in enumerate(q.parent)))
                    self.assertTrue(all(q.births[i]<t for i,t in zip(q.edges,c.requests[raw])))
                    self.assertLessEqual(PT.cost(q.intervals(c.requests[raw]),rent),fee)
                    if previous is not None:self.assertLessEqual(fee,previous)
                    previous=fee

    def test_ssa_address_index(self):
        p=self.lib.p.clone()
        p.assignment=dict(reversed(list(p.assignment.items())))
        m=pricefit.Master(p,28)
        self.assertEqual(int(m.w@(m.z+1)),62036)
        self.assertEqual(core.assignment_score(p),62036)


if __name__=="__main__":unittest.main()
