"""Independent reverse pricing for at most two carriers of a raw input.

A live set can drop unused copies. To turn a nonempty set S into U in
one gap, only tiers in U minus S need buying. One costs min(S). Two cost
min(S) plus min(min(S union U), 2). We can use the first new carrier
for the second, or create a temporary tier-one copy and serve both from
it. This latter case takes three copies but only ever holds two carriers.
Keeping both copies through a charged cut pays both rents.
There are no charges inside the gap except the reads creating copies.

The Rust search follows a forward dynamic program over births and deaths.
Here we propagate backward over the required set of future copies. The
calculation uses Python integers and no optimization software.
"""
from __future__ import annotations


def price(paths,requests):
    """Minimum adjusted fee to serve a whole input starting with one carrier."""
    unit=paths.read
    size=len(unit)
    last=requests[-1]
    if not 0<last<=paths.n:
        raise ValueError("Invalid input demand")
    # Row and column indices are zero-based, tier charges start at one.
    inf=unit[-1]*(1+len(requests))+1+2*sum(c for r in paths.mid for _,c in r)
    singles=unit.copy()
    pairs=[[min(x,y) if i!=j else inf for j,y in enumerate(unit)] for i,x in enumerate(unit)]
    all_tiers=range(size)

    def pay(charges):
        for i,c in charges:
            singles[i]+=c
            for j in all_tiers:
                if i!=j:
                    pairs[i][j]+=c
                    pairs[j][i]+=c

    def transfers(changes):
        # The operator is idempotent. Higher prices cannot lower any
        # minimum. If no demand has occurred, only sets charged since
        # the previous closure can benefit from a different successor.
        h=[min(row) for row in pairs]
        two=min(h)
        any_one=min(min(singles),min(x+y for x,y in zip(unit,h)))
        for i in changes:
            m=unit[i]
            singles[i]=min(singles[i],m+min(any_one,h[i],min(m,2*unit[0])+two))
        for i in changes:
            for j in all_tiers:
                if j==i:
                    continue
                total=min(pairs[i][j],singles[i],singles[j],unit[i]+h[j],unit[j]+h[i])
                pairs[i][j]=pairs[j][i]=total

    pay(paths.post[last-1])
    transfers(all_tiers)
    reads=set(requests[:-1])
    for t in range(last-1,0,-1):
        if t in reads:
            pay(paths.pre[t])
            # Use the cheaper carrier. It may expire at the read.
            for j,y in enumerate(unit):
                for i in range(j):
                    best=unit[i]+min(pairs[i][j],singles[i],singles[j])
                    pairs[i][j]=pairs[j][i]=best
            for i in all_tiers:
                singles[i]+=unit[i]
            pay(paths.post[t-1])
            transfers(all_tiers)
        elif paths.mid[t]:
            pay(paths.mid[t])
            transfers({i for i,_ in paths.mid[t]})
    for i,c in paths.pre[0]:
        singles[i]+=c
    return min(singles)
