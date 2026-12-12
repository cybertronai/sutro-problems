"""Incremental read-only dashboard summaries over an append-only ledger."""
from collections import deque
import json

class Progress:
    def __init__(self):
        self.ordinal=self.asof=0
        self.lanes={}
        self.sample={}
        self.step=1
        self.records={}
        self.highest=None
        self.tail=deque(maxlen=101)
        self.recent=deque()
        self.coincident=None
        self.rust=dict(total=0,records=0,distinct_programs=0)

    def update(self,db,now):
        # A restore can introduce non-contiguous sequence numbers. The plot
        # uses consecutive trial ordinals, history pagination uses actual IDs.
        for r in db.execute("""SELECT a.seq,a.ts,a.lane,c.score,a.status,a.child,p.score
                FROM attempts a LEFT JOIN programs c ON a.child=c.sha
                LEFT JOIN programs p ON a.parent=p.sha WHERE a.seq>?
                AND a.kind IN ('trial','design') ORDER BY a.seq""",(self.asof,)):
            self.push(r)
        while self.recent and self.recent[0][0]<now-600:
            self.recent.popleft()

    def push(self,row):
        seq,t,lane,cost,status,sha,prior=row
        if seq<=self.asof:raise ValueError("Non-increasing trial IDs")
        self.asof=seq
        self.ordinal+=1
        if lane not in self.lanes:
            self.lanes[lane]=dict(lane=lane,total=0,rejected=0,duplicates=0,records=0,better=0,best=None,last=t)
        s=self.lanes[lane]
        s['total']+=1
        s['duplicates']+=status=='duplicate'
        s['rejected']+=status=='rejected'
        s['records']+=status=='record'
        s['last']=max(t,s['last'])
        if cost is not None:
            s['better']+=prior is not None and cost<prior
            if s['best'] is None or s['best']>cost:s['best']=cost
        if lane.startswith('rust_') and status!='rejected':
            fresh=status in ('accepted','record')
            self.rust['total']+=1
            self.rust['records']+=status=='record'
            self.rust['distinct_programs']+=fresh
            self.recent.append((t,fresh))
        p=[self.ordinal,round(t,3),lane,cost,status,sha]
        self.tail.append(p)
        if cost is not None and (not self.highest or cost>self.highest[3]):self.highest=p
        if status=='record':self.records[self.ordinal]=p
        if self.ordinal>2400*self.step:
            self.step*=2
            self.sample={i:x for i,x in self.sample.items() if (i-1)%self.step==0}
        if (self.ordinal-1)%self.step==0:self.sample[self.ordinal]=p

    def points(self):
        data={**self.sample,**self.records}
        data.update((x[0],x) for x in self.tail)
        if self.highest:data[self.highest[0]]=self.highest
        return [data[i] for i in sorted(data)]

    def ties(self,db,best):
        """Read only new program hashes at the best cost, never duplicate trials."""
        if self.coincident!=best:
            self.coincident=best
            self.tie_seq=0
            self.n_ties=0
            self.copy_counts={}
            self.extremes={}
        # Snapshot values are replaced, so consumers may keep a previous result.
        for seq,sha,operations,costs in db.execute(
            "SELECT seq,sha,operations,costs FROM programs WHERE score=? AND seq>? ORDER BY seq",
            (best,self.tie_seq)):
            self.tie_seq=seq
            self.n_ties+=1
            copies=json.loads(operations)["copy"]
            self.copy_counts[copies]=self.copy_counts.get(copies,0)+1
            p=dict(sha=sha,copies=copies,**json.loads(costs))
            for key in ("copies","copy","mul","add","output"):
                lo,hi=self.extremes.get(key,(p,p))
                self.extremes[key]=(p if p[key]<lo[key] else lo,p if p[key]>hi[key] else hi)
        return dict(total=self.n_ties,score=best,by_count=sorted(self.copy_counts.items()),ranges=self.extremes.copy())

    def speed(self,now):
        minutes=[[0,0] for _ in range(10)]
        for ts,fresh in self.recent:
            offset=max(0,now-ts)
            if offset>=600:continue
            bucket=minutes[9-int(offset//60)]
            bucket[0]+=1
            bucket[1]+=fresh
        return dict(**self.rust,minutes=minutes,last_minute=minutes[-1][0],new_minute=minutes[-1][1])
