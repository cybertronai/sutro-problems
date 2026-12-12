//! Candidate windows centered on capacity violations. A residual path
//! would save reads if a named tier had room briefly. Let the sparse
//! scheduler move the producers and consumers near this deficit.
use super::*;
use crate::outside::gaps::{Gap, Scan, Stats};
use std::cmp::Reverse;
use targets::{intersects, Target};

#[derive(Clone, Debug)]
pub struct Params {
    pub low: usize,
    pub high: usize,
    pub distance: usize,
    pub length: usize,
    pub side: usize,
    pub role: usize,
    pub show: usize,
    pub plain: bool,
    pub min_gain: i32,
    pub life: usize,
    pub extend: usize,
    pub min_moves: usize,
}
impl Default for Params {
    fn default() -> Self {
        Self {
            low: 1,
            high: 16,
            distance: 2,
            length: 3,
            side: 3,
            role: 3,
            show: 0,
            plain: false,
            min_gain: 1,
            life: 0,
            extend: 0,
            min_moves: 1,
        }
    }
}
impl Params {
    pub fn valid(&self) -> bool {
        self.low > 0
            && self.low < self.high
            && self.high < K
            && self.distance < K
            && self.length > 0
            && self.length <= 128
            && self.side <= 3
            && self.role <= 3
            && self.show <= 10000
            && self.min_gain > 0
    }
}
#[derive(Default)]
pub(super) struct Pool {
    stats: Stats,
    pub gaps: Vec<Gap>,
}
impl Pool {
    pub fn data(&self, t: &Trace<'_>, ix: &Index, c: &Options) -> Value {
        let mut data = self.stats.json();
        data["kept"] = json!(self.gaps.len());
        if c.gates.show > 0 {
            data["top"]=Value::Array(self.gaps.iter().take(c.gates.show).map(|g|{
                let mut occupied=vec![];
                for (v,&(a,b,n)) in t.live.iter().enumerate(){
                    if a>=g.end||b<=g.start{continue}
                    let z=g.moves.iter().find(|x|x.0==v).map_or(t.p.tiers[v],|x|x.1);
                    if z==g.tier&&(a.abs_diff(g.start)<16||b.abs_diff(g.end)<16){
                        occupied.push((v,a,b,n));
                    }
                }
                json!({"start":g.start,"end":g.end,"rank":ix.rank[g.start],"tier":g.tier,"other":g.other,
                  "gain":g.gain,"occupants":occupied,"moves":g.moves})
            }).collect());
        }
        data
    }
    pub fn profile(&self, index: Option<usize>, plain: bool) -> profile::Profile {
        if !plain {
            if let Some(i) = index {
                let target = &self.gaps[i];
                return profile::Profile {
                    moves: target.moves.clone(),
                    penalty: -target.gain,
                    ..profile::Profile::default()
                };
            }
        }
        profile::Profile::default()
    }
    pub fn targets(&mut self, t: &Trace<'_>, ix: &Index, args: &Args, c: &Options) -> Vec<Target> {
        let p = &c.gates;
        let mut list = vec![];
        if args.from >= args.to || args.to > 4096 {
            return list;
        }
        let first = t.slots[args.from].saturating_sub(p.length + 4);
        let stop = t.slots.get(args.to).map_or(t.p.ops.len() + 1, |&i| {
            (i + p.length + 4).min(t.p.ops.len() + 1)
        });
        let scan = Scan {
            first,
            stop,
            length: p.length,
            life: p.life,
            side: p.side,
            budget: if args.reroute == 0 {
                1024
            } else {
                args.reroute
            },
        };
        for lo in p.low..p.high {
            for hi in lo + 1..=(lo + p.distance).min(p.high) {
                scan.pair(t, lo, hi, &mut self.stats, &mut self.gaps);
            }
        }
        self.gaps.retain(|g| {
            let (a, b) = (ix.rank[g.start], ix.rank[g.end.min(t.p.ops.len())]);
            g.moves.len() >= p.min_moves
                && (p.extend == 0
                    || g.moves.iter().any(|&(v, _)| {
                        let (l, r, _) = t.live[v];
                        g.start.saturating_sub(l).max(r.saturating_sub(g.end)) >= p.extend
                    }))
                && g.gain >= p.min_gain
                && a >= args.from
                && a < args.to
                && !intersects(a, b + 1, c)
        });
        self.gaps.sort_by_key(|g| {
            let span = g.end - g.start;
            (span * 100 / g.gain as usize, g.moves.len(), g.tier, g.start)
        });
        let mut r = Rng(args.cfg.seed);
        for (index, g) in self.gaps.iter().enumerate() {
            let first = ix.rank[g.start].saturating_sub(1);
            let last = (ix.rank[g.end.min(t.p.ops.len())] + 1).min(4096);
            if first >= last || intersects(first, last, c) {
                continue;
            }
            let radius = 3 * c.radius + 6;
            let left = g.start.saturating_sub(radius);
            let right = (g.end + radius).min(t.p.ops.len());
            let mut touching = vec![];
            for i in left..right {
                let op = t.p.ops[i];
                touching.extend([op.a, op.b, N + i]);
            }
            touching.sort_unstable();
            touching.dedup();
            let mut ideas = vec![];
            for v in touching {
                let (a, b, _) = t.live[v];
                if a >= g.end || b <= g.start {
                    continue;
                }
                let z = g
                    .moves
                    .iter()
                    .find(|u| u.0 == v)
                    .map_or(t.p.tiers[v], |u| u.1);
                if z != g.tier {
                    continue;
                }
                let mut labels = vec![];
                let near = a.abs_diff(g.start).min(b.abs_diff(g.end));
                let source = if t.tags[v] >> 31 == 0 {
                    if p.role & 1 == 0 {
                        continue;
                    }
                    let label = (t.tags[v] >> 16) as usize;
                    labels.push(label);
                    let u = t.slots[first..last]
                        .iter()
                        .copied()
                        .find(|&op| t.tags[N + op] >> 16 == label as u32)
                        .unwrap_or(t.slots[first]);
                    t.p.ops[u].a
                } else {
                    if p.role & 2 == 0 {
                        continue;
                    }
                    let symbol = t.tags[v] as usize & 511;
                    let mut found = vec![];
                    for &id in &ix.aliases[symbol] {
                        for &u in &ix.reads[id] {
                            if t.p.ops[u].code == Code::Mul && (left..right).contains(&u) {
                                let dist = u.abs_diff(g.start).min(u.abs_diff(g.end));
                                found.push((dist, (t.tags[N + u] >> 16) as usize));
                            }
                        }
                    }
                    found.sort_unstable();
                    for (_, label) in found.into_iter().take(2) {
                        labels.push(label)
                    }
                    if labels.is_empty() {
                        labels.push((t.tags[N + t.slots[first]] >> 16) as usize)
                    }
                    v
                };
                labels.sort_unstable();
                labels.dedup();
                let complete = a >= g.start && b <= g.end;
                let priority = 30 * usize::from(complete)
                    + 36usize.saturating_sub(near * 3)
                    + 12 * usize::from(t.tags[v] >> 31 == 0)
                    + r.draw(12);
                ideas.push((Reverse(priority), near, source, labels));
            }
            ideas.sort_unstable();
            let mut seen = std::collections::BTreeSet::new();
            for (_, near, v, labels) in ideas
                .into_iter()
                .filter(|x| seen.insert((x.2, x.3.clone())))
                .take(c.depth)
            {
                list.push(Target {
                    first,
                    last,
                    labels,
                    v,
                    near,
                    benefit: g.gain,
                    kind: "gate",
                    gate: Some(index),
                    pattern: slab::Pattern::default(),
                    anchor: None,
                });
            }
            if !c.shuffle && list.len() >= args.count {
                break;
            }
        }
        if c.shuffle {
            r.shuffle(&mut list)
        }
        list.truncate(args.count);
        list
    }
}
