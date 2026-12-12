"""Independent bound for choosing the execution times of additions.

An addition consumes two intervals and produces one. At any proposed
addition time t, add a price h[t] to intervals ending at t and subtract
2 h[t] for the interval born at t. These prices cancel on every feasible
schedule, including one where t goes unused.

Use this check after the full fixed-assignment bound. Reprice the 31
single-use intervals per output jointly over their allowed start and stop
times. The check is exact, with no dependency on the LP solver.
"""
from __future__ import annotations

import math
from functools import lru_cache
from collections import defaultdict
from fractions import Fraction
from hashlib import sha256
from itertools import accumulate

from matmul.submissions.search_64431 import core

from .sumproof import _groups


def schedule(program,slots,products=False,carry=False,*,sites=()):
    """Expand the original timeline. Reject choices crossing any other
    event of the same output, where the order argument would fail.
    """
    permitted=defaultdict(list)
    lift=[0]
    project=[0]
    j=q=0
    for gap,op in enumerate(program.ops):
        while q<len(sites) and sites[q][0]==gap:
            project.append(gap)
            q+=1
        while j<len(slots) and slots[j][0]==gap:
            a,b=slots[j]
            if (type(a) is not int or type(b) is not int or
                not 1<=b<=len(program.ops) or program.ops[b-1].code not in (("mul","add") if products else ("add",))):
                raise ValueError("Invalid owner for alternate addition time")
            permitted[b].append(len(project))
            project.append(gap)
            j+=1
        lift.append(len(project))
        project.append(gap+1)
        if op.code in ("add","mul"):
            permitted[gap+1].append(lift[-1])
    if j!=len(slots) or q!=len(sites):
        raise ValueError("Invalid gap order")
    lift.append(len(project))
    life=core.lifetimes(program)
    if carry:
        if not products or len(slots)%2:
            raise ValueError("Invalid pair count")
        for (gap,a),(other,b) in zip(slots[::2],slots[1::2]):
            if (other!=gap or b!=a+1 or program.ops[a-1].code!="mul"
                or program.ops[b-1].code!="add"):
                raise ValueError("Invalid paired operations")
    rules=[]
    for group in _groups(program):
        row=[]
        last=depth=0
        for v in group:
            a,b,w=life[v]
            options=permitted.get(a,[lift[a]])
            paired=carry and program.ops[a-1].code=="add" and len(options)>1
            if paired and (not row or row[-1][0]!=a-1):
                raise ValueError("Paired operations have different outputs")
            if (not paired and last>=min(options)) or w!=1:
                raise ValueError("Addition timing crosses another event or has a shared value")
            last=max(options)
            depth+=-1 if program.ops[a-1].code=="add" else 1
            if depth<1:
                raise ValueError("Invalid addition order")
            row.append((a,b,depth,options))
        if depth!=1:
            raise ValueError("Incomplete reduction")
        rules.append(row)
    return rules,permitted,project,lift


def check(body,cert):
    if sha256(body).hexdigest()!=cert["ir_sha256"]:
        raise ValueError("Addition timing proof covers the wrong program")
    if (cert.get("regrouping") or "input_routing" in cert or
            cert.get("input_trees",{}).get("sites")):
        raise ValueError("Overlapping certificate scopes")
    p=core.parse_ir(body.decode())
    spec=cert["addition_timing"]
    whole=spec.get("whole_dots",False)
    if type(whole) is not bool:
        raise ValueError("Invalid whole-output scope")
    products=spec.get("products",False)
    if type(products) is not bool or (products and cert.get("input_trees",{}).get("count")!=512):
        raise ValueError("Moving multiplication requires every input tree")
    carry=spec.get("carry",False)
    if type(carry) is not bool:
        raise ValueError("Unrecognized timing scope")
    rules,permitted,project,lift=schedule(p,spec["slots"],products,carry)
    prices=spec["expanded_prices"]
    balance=spec["balance"]
    additions={a for a in permitted if p.ops[a-1].code=="add"}
    legal={v for a in additions for v in permitted[a]}
    optional={v for a in permitted if a not in additions for v in permitted[a] if v!=lift[a]}
    seen=set()
    collapsed=defaultdict(Fraction)
    k=cert["modeled_tiers"]
    for row in prices:
        if len(row)!=4 or any(type(x) is not int for x in row):
            raise ValueError("Malformed expanded prices")
        z,t,n,d=row
        if not (1<=z<=k and 0<=t<len(project) and d>0 and n>=0) or (z,t) in seen:
            raise ValueError("Invalid expanded price")
        seen.add((z,t))
        collapsed[z,project[t]]+=Fraction(n,d)
    if collapsed!={(z,t):Fraction(n,d) for z,t,n,d in cert["capacity_prices"]}:
        raise ValueError("Expanded and original prices disagree")
    seen=set()
    for row in balance:
        if len(row)!=3 or any(type(x) is not int for x in row):
            raise ValueError("Malformed balance prices")
        t,n,d=row
        if d<=0 or t in seen or t not in legal:
            raise ValueError("Invalid addition balance price")
        seen.add(t)
    # For owner a and an optional addition t, the number of times a
    # supplies t is bounded by the activation of t. A nonnegative price
    # on this inequality contributes a nonpositive total.
    incidence=spec.get("incidence",[])
    owners={a for group in rules for a,_,_,_ in group}
    seen=set()
    for row in incidence:
        if len(row)!=4 or any(type(x) is not int for x in row):
            raise ValueError("Malformed incidence prices")
        a,t,n,d=row
        if d<=0 or n<0 or a not in owners or t not in legal or (a,t) in seen:
            raise ValueError("Invalid incidence price")
        seen.add((a,t))
    traffic=spec.get("traffic",[])
    seen=set()
    for row in traffic:
        if len(row)!=4 or any(type(x) is not int for x in row):
            raise ValueError("Malformed input linkage prices")
        t,port,n,d=row
        if d<=0 or t not in optional or port not in (0,1) or (t,port) in seen:
            raise ValueError("Invalid input linkage price")
        seen.add((t,port))
    pairs=spec.get("pairs",[])
    seen=set()
    for row in pairs:
        if len(row)!=3 or any(type(x) is not int for x in row):
            raise ValueError("Malformed paired shift prices")
        t,n,d=row
        if d<=0 or not carry or t not in optional or t in seen or t+1 not in legal:
            raise ValueError("Invalid paired shift price")
        seen.add(t)
    unit=math.lcm(*(row[-1] for rows in (prices,balance,incidence,traffic,pairs) for row in rows))
    source={}
    takes=[0]*(len(project)+1)
    for a,t,n,d in incidence:
        source[a,t]=n*(unit//d)
        takes[t]+=source[a,t]
    for t,n,d in pairs:
        takes[t]-=n*(unit//d)
        takes[t+1]+=n*(unit//d)
    link={}
    for t,port,n,d in traffic:
        link[t,port]=n*(unit//d)
        takes[t]+=link[t,port]
    bias=[0]*(len(project)+1)
    for t,n,d in balance:
        bias[t]=n*(unit//d)
    fees=[[0]*len(bias) for _ in range(k)]
    for z,t,n,d in prices:
        fees[z-1][t+1]+=n*(unit//d)
    fees=[list(accumulate(row)) for row in fees]

    @lru_cache(maxsize=131072)
    def read_cost(start,end):
        return min((k+1)*unit,min(z*unit+row[end]-row[start] for z,row in enumerate(fees,1)))

    loss=0
    for group in rules:
        if whole:
            if balance or incidence or pairs:
                raise ValueError("Unexpected interval prices on a complete reduction")
            fixed=sum(read_cost(lift[a],lift[b]) for a,b,_,_ in group)
            flexible=reverse_price(group,lift,additions,carry,read_cost,takes)
            if flexible>fixed:
                raise ValueError("The original reduction should be feasible")
            loss+=fixed-flexible
            continue
        fixed=flexible=0
        for i,(a,b,_,births) in enumerate(group):
            fixed+=read_cost(lift[a],lift[b])
            ends=[]
            for later,_,depth,times in group[i+1:]:
                if later in additions:
                    ends.extend(times)
                    # Only the just-produced result survives an addition
                    # leaving one token. All earlier tokens must end by it.
                    if depth==1:
                        break
            if not ends:
                if i!=len(group)-1:
                    raise ValueError("Missing later reduction")
                ends=[lift[-1]]
            coupled=carry and a not in additions and len(births)>1
            def admissible(x,y):
                if not coupled or y not in permitted[a+1]:
                    return x<y
                if x==lift[a]:
                    return y==lift[a+1]
                return y==x+1
            flexible+=min(read_cost(x,y)+bias[y]-2*bias[x]+source.get((a,y),0)-takes[x]
                          for x in births for y in ends if admissible(x,y))
        if flexible>fixed:
            raise ValueError("Invalid timing price difference")
        loss+=fixed-flexible
    if products:
        loss+=requests(p,lift,permitted,link,fees,unit)
    return Fraction(loss,unit)


def reverse_price(group,lift,additions,carry,read_cost,credit):
    """Match births to pending uses in reverse, independent of Rust.

    A state lists the deadlines of all unfilled operands, including
    multiplicity. A sum fills one deadline and opens two earlier ones.
    The preceding product of a carried pair sees its partner's time at
    the front of the list. This fixes the matching multiplication time.
    """
    states={(lift[-1],):0}
    for owner,_,_,times in reversed(group):
        add=owner in additions
        paired=carry and not add and len(times)>1
        earlier={}
        for ends,cost in states.items():
            if paired:
                chosen=lift[owner] if ends[0]==lift[owner+1] else ends[0]-1
                if chosen not in times:
                    raise ValueError("Unsynchronized product and addition times")
                choices=(chosen,)
            else:
                choices=times
            for t in choices:
                for i,stop in enumerate(ends):
                    if stop<=t or (i and stop==ends[i-1]):
                        continue
                    pending=ends[:i]+ends[i+1:]
                    if add:
                        pending=(t,t)+pending
                    total=cost+read_cost(t,stop)-(0 if add else credit[t])
                    if total<earlier.get(pending,total+1):
                        earlier[pending]=total
        states=earlier
    if set(states)!={()}:
        raise ValueError("Unfilled reduction operands")
    return states[()]


def requests(p,lift,permitted,link,fees,unit,*,copies=None,limit=1):
    """For each input allow up to limit distinct shifted product uses.

    A time t is specific to one product. Charge the corresponding link
    price to each shifted request. The product collects the two opposite
    credits. The ordinary input-tree check accounts for all unchanged
    request times, so return just the additional loss.
    """
    from .treeproof import _reduce
    life=core.lifetimes(p)
    origin=list(p.inputs)
    providers=[[v] for v in p.inputs]
    original=[[] for _ in providers]
    shifts=[[] for _ in providers]
    price=[[0]*len(fees[0]),*fees,[0]*len(fees[0])]
    for t,op in enumerate(p.ops,1):
        if op.code=="copy":
            r=origin[op.src[0]]
            origin.append(r)
            providers[r].append(op.dest)
            original[r].append((lift[t],True))
        else:
            origin.append(None)
            if op.code=="mul":
                for port,v in enumerate(op.src):
                    r=origin[v]
                    for slot in permitted[t]:
                        if slot!=lift[t]:
                            shifts[r].append((len(original[r]),slot,link.get((slot,port),0)))
                    original[r].append((lift[t],False))
    loss=0
    for r,choices in enumerate(shifts):
        if not choices:continue
        old=0
        for v in providers[r]:
            a,b,w=life[v]
            old+=min(w*z*unit+price[z][lift[b]]-price[z][lift[a]] for z in range(1,len(price)))
        # Indices in shifts refer to the unaugmented event list. Insert
        # optional copies after selecting the request to move, then sort.
        more=copies[r] if copies else []
        base=_reduce(sorted(original[r]+more),price,unit,old)
        best=base
        from itertools import combinations, product
        # A read may have several private times. Pick distinct reads first
        # and then take a Cartesian product over the selected times.
        by_read=defaultdict(list)
        for index,slot,cost in choices:
            by_read[index].append((index,slot,cost))
        for size in range(1,min(limit,len(by_read))+1):
            for reads in combinations(by_read.values(),size):
                for shifts_for_tree in product(*reads):
                    cost=sum(row[2] for row in shifts_for_tree)
                    if cost>=best:continue
                    events=original[r]+more
                    for index,slot,_ in shifts_for_tree:
                        events[index]=(slot,False)
                    events.sort()
                    while events[-1][1]:
                        events.pop()
                    best=min(best,cost+_reduce(events,price,unit,best-cost))
        loss+=base-best
    return loss
