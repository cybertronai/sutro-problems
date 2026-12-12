"""Small independent oracles for the path certificate checker."""
from random import Random
import unittest

from . import forkproof,relayproof

def tiny(n,k,unit,rows,a,reads,width):
    """Enumerate all active sets. Use explicit copy edges to close each gap."""
    price={(z,t):c for z,t,c,_ in rows}
    states=dict.fromkeys([(z,) for z in range(1,k+2)],0)
    for t in range(a,reads[-1]+1):
        if t in reads:
            after={}
            for live,cost in states.items():
                for z in live:
                    value=cost+z*unit
                    for rest in (live,tuple(x for x in live if x!=z)):
                        if rest:
                            after[rest]=min(after.get(rest,value),value)
            states=after
            if t==reads[-1]:
                return min(after.values())
        for live in states:
            states[live]+=sum(price.get((z,2*t),0) for z in live)
        if t==n:
            continue
        while True:
            new=states.copy()
            for live,cost in states.items():
                for z in live:
                    for y in range(1,k+2):
                        if y in live:continue
                        for drop in (False,True):
                            rest=tuple(sorted([y]+[x for x in live if x!=z or not drop]))
                            if len(rest)>width:continue
                            value=cost+z*unit
                            new[rest]=min(new.get(rest,value),value)
            if new==states:break
            states=new
        for live in states:
            states[live]+=sum(price.get((z,2*t+1),0) for z in live)
    raise AssertionError("no consumer")


class Paths(unittest.TestCase):
    def test_short_lived_fork(self):
        # The input starts in tier 5 and moves to 1 in the first gap.
        # It then forks to 3 and 4, with no charge on the temporary slot.
        n,k=8,4
        rows=[(z,t,50,1) for t in range(2*n) for z in range(1,k+1)
              if z<3 or t==0 or (z==3 and t>8)]
        demands=list(range(1,n+1))
        self.assertEqual(tiny(n,k,1,rows,0,demands,2),35)
        self.assertEqual(forkproof.price(relayproof.Paths(n,k,1,rows),demands),35)

    def test_exact_prices(self):
        random=Random(13842)
        for _ in range(1200):
            k=random.randrange(1,5)
            n=random.randrange(2,13)
            unit=random.randrange(1,6)
            freq=random.randrange(1,7)
            rows=[(z,t,random.randrange(1,27),unit) for t in range(2*n+1)
                  for z in range(1,k+1) if not random.randrange(freq)]
            paths=relayproof.Paths(n,k,unit,rows)
            a=random.randrange(n+1)
            reads=[t for t in range(a+1,n+1) if not random.randrange(4)]
            if not reads or random.randrange(2):
                reads.append(n+1)
            # Output reads are unique in the real problem.
            if reads[-1]==n+1:
                reads=[n+1]
            self.assertEqual(paths.price(a,reads),tiny(n,k,unit,rows,a,reads,1))
            demands=[t for t in range(1,n+1) if not random.randrange(3)] or [n]
            self.assertEqual(forkproof.price(paths,demands),tiny(n,k,unit,rows,0,demands,2))
    def test_extra_sites(self):
        from . import archive as A
        from hashlib import sha256
        body=A.SEED.read_bytes()
        spec=dict(owners=[], scope="sums", expanded_prices=[], sites=[[0,3],[0,2],[5,1]])
        certificate=dict(ir_sha256=sha256(body).hexdigest(), allows_sums=True,
                  modeled_tiers=1, capacity_prices=[], input_trees=dict(first=0,count=512),relay_paths=spec)
        # With no capacity charges every read can use tier one independently.
        self.assertEqual(relayproof.check(body,certificate),4096*2+4096+3840)
        spec["expanded_prices"]=[[1,4,1,1]]
        certificate["capacity_prices"]=[[1,1,1,1]]
        with self.assertRaisesRegex(ValueError,"Projection"):
            relayproof.check(body,certificate)
        certificate["capacity_prices"]=[]
        spec["expanded_prices"]=[]
        for bad in ([],[[0,False]],[[1,512]],[[1,-1]],[[2,0],[1,1]],[[20000,1]],[[0,3],[10499,1]]):
            spec["sites"]=bad
            with self.assertRaises(ValueError):
                relayproof.check(body,certificate)
        spec["sites"]=[[0,3]]
        certificate["input_trees"]["count"]=3
        with self.assertRaisesRegex(ValueError,"optional copy"):
            relayproof.check(body,certificate)

    def test_joint_positions_and_read_limits(self):
        from . import archive as A
        from hashlib import sha256
        body=A.SEED.read_bytes()
        # The second port of products 2 and 6 uses the same raw B[1,0].
        # Their times account for two new copies at gap 0 and one at gap 5.
        moving=dict(products=True,carry=False,slots=[[0,2],[5,6]],
                    traffic=[[3,1,-1,1],[10,1,-2,1]])
        spec=dict(owners=[], scope="sums", expanded_prices=[], sites=[[0,272],[0,0],[5,256]],motion=moving)
        cert=dict(ir_sha256=sha256(body).hexdigest(), allows_sums=True,
                  modeled_tiers=1, capacity_prices=[], input_trees=dict(first=0,count=512),relay_paths=spec)
        self.assertEqual(relayproof.check(body,cert),16128-2)
        moving["moves_per_input"]=2
        self.assertEqual(relayproof.check(body,cert),16128-3)
        moving["traffic"]=[[3,1,1,1],[10,1,2,1]]
        self.assertEqual(relayproof.check(body,cert),16128-3)
        for bad in (True,0,17,"2",2.0):
            moving["moves_per_input"]=bad
            with self.assertRaisesRegex(ValueError,"request limit"):
                relayproof.check(body,cert)
        moving["moves_per_input"]=2
        moving["traffic"]=[[2,1,-1,1]]
        with self.assertRaisesRegex(ValueError,"moved operand"):
            relayproof.check(body,cert)
        # A raw copy in the original gap between this product and its
        # addition does not break their common private execution option.
        spec["sites"]=[[3,256],[3,272]]
        moving.update(carry=True,slots=[[4,3],[4,4]],traffic=[])
        self.assertEqual(relayproof.check(body,cert),16128)

    def test_bad_rows(self):
        row=(2,0,1,1)
        for rows in ([row,row],[(0,1,1,1)],[(1,12,1,1)],[(3,1,1,1)],[(1,0,0,1)],
                     [(1,0,1,0)],[(1,1,1.0,1)],[(True,1,1,1)]):
            with self.assertRaises(ValueError):
                relayproof._prices(rows,2,11)

if __name__=="__main__":
    unittest.main()
