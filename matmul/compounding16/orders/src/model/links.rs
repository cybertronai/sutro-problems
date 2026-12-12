//! Change reads and reassociate sums during the same solve. All raw
//! candidates have the same polynomial and are already live in the
//! region. A sum or product may go to any in-region addition for the
//! same output, provided each value is still consumed exactly once.
use super::*;

pub(super) struct Edge {
    pub at: usize,
    pub flag: Lit,
    pub port: usize,
    pub baseline: usize,
}
pub(super) struct Site {
    pub erase: Lit,
    pub extra: Vec<Edge>,
    pub fixed: Vec<usize>,
    pub work: usize,
    raw: bool,
    sum: bool,
}
impl Site {
    pub fn live(&self, f: &mut Formula, rel: &Relations, t: usize, born: usize) -> Lit {
        let ready = if born == t { YES } else { rel.before(born, t) };
        if ready == NO {
            return NO;
        }
        let mut later = NO;
        for &u in self.fixed.iter().rev() {
            later = f.or(later, rel.before(t, u));
            if later == YES {
                return ready;
            }
        }
        for e in &self.extra {
            let read = f.and(e.flag, rel.before(t, e.at));
            later = f.or(later, read);
            if later == YES {
                return ready;
            }
        }
        f.and(ready, later)
    }
    pub fn changed(&self, f: &Formula) -> usize {
        if self.raw {
            self.work + self.extra.iter().filter(|e| f.get(e.flag)).count()
        } else {
            self.work
        }
    }
    pub fn raw(&self) -> bool {
        self.raw
    }
}

pub(super) struct Wiring {
    pub sites: Vec<Site>,
    pub baseline: i32,
}
impl Wiring {
    pub fn new(
        f: &mut Formula,
        trace: &Trace,
        ids: &[usize],
        cfg: &Bounds,
        rel: &Relations,
    ) -> Self {
        let p = &trace.p;
        let l = rel.first;
        let r = rel.last;
        let inside = |t: usize| l <= t && t <= r;
        let mut rawset = BTreeMap::<u32, Vec<usize>>::new();
        let mut sumset = BTreeMap::<u32, Vec<usize>>::new();
        for (i, &v) in ids.iter().enumerate() {
            let (a, b, _) = trace.live[v];
            let tag = trace.tags[v];
            if tag >> 31 != 0 {
                if cfg.routes && a <= r && b >= l {
                    rawset.entry(tag).or_default().push(i)
                }
            } else if cfg.sums && inside(b) && p.ops[b - 1].code == Code::Add {
                sumset.entry(tag >> 16).or_default().push(i)
            }
        }
        let mut sites = Vec::with_capacity(ids.len());
        for &v in ids {
            let (a, b, w) = trace.live[v];
            let tag = trace.tags[v];
            let raw = cfg.routes && tag >> 31 != 0 && a <= r && b >= l;
            let sum = cfg.sums && tag >> 31 == 0 && inside(b) && p.ops[b - 1].code == Code::Add;
            let erase = if cfg.drop && raw && inside(a) && inside(b) {
                f.var()
            } else {
                NO
            };
            let mut fixed = vec![];
            for &t in &trace.uses[v] {
                if (raw || sum) && inside(t) {
                    continue;
                }
                f.clause(&[rel.before(a, t)]);
                fixed.push(t)
            }
            let work = if raw { fixed.len() } else { w };
            sites.push(Site {
                erase,
                extra: vec![],
                fixed,
                work,
                raw,
                sum,
            });
        }
        let mut baseline = 0;
        if cfg.routes || cfg.sums {
            for t in l..=r {
                let op = p.ops[t - 1];
                if op.code == Code::Add {
                    if !cfg.sums {
                        continue;
                    }
                    let mut group = vec![];
                    for &i in &sumset[&(trace.tags[op.a] >> 16)] {
                        let v = ids[i];
                        let before = rel.before(trace.live[v].0, t);
                        if before == NO {
                            continue;
                        }
                        let flag = if v == op.a || v == op.b {
                            -f.var()
                        } else {
                            f.var()
                        };
                        f.clause(&[-flag, before]);
                        group.push(flag);
                        sites[i].extra.push(Edge {
                            at: t,
                            port: 2,
                            flag,
                            baseline: 0,
                        });
                    }
                    f.at_most(&group, 2);
                    let complement = group.iter().map(|&x| -x).collect::<Vec<_>>();
                    f.at_most(&complement, group.len() as i32 - 2);
                    continue;
                }
                if !cfg.routes {
                    continue;
                }
                for (port, source) in [op.a, op.b]
                    .into_iter()
                    .enumerate()
                    .take(if op.code == Code::Copy { 1 } else { 2 })
                {
                    let dest = ids.binary_search(&(N + t - 1)).unwrap();
                    let erase = sites[dest].erase;
                    let group = &rawset[&trace.tags[source]];
                    let low = if erase == NO {
                        group
                            .iter()
                            .map(|&i| {
                                if trace.live[ids[i]].2 == 0 {
                                    1
                                } else {
                                    p.tiers[ids[i]].saturating_sub(cfg.radius).max(1)
                                }
                            })
                            .min()
                            .unwrap()
                    } else {
                        0
                    };
                    baseline += low as i32;
                    let mut edges = vec![];
                    if erase != NO {
                        edges.push(erase)
                    }
                    for &i in group {
                        let v = ids[i];
                        let before = rel.before(trace.live[v].0, t);
                        if before == NO {
                            continue;
                        }
                        let flag = if source == v { -f.var() } else { f.var() };
                        f.clause(&[-flag, before]);
                        f.clause(&[-flag, -sites[i].erase]);
                        edges.push(flag);
                        sites[i].extra.push(Edge {
                            at: t,
                            port,
                            flag,
                            baseline: low,
                        });
                    }
                    f.one_of(&edges);
                }
            }
            for (i, s) in sites.iter().enumerate() {
                if s.sum {
                    let edges = s.extra.iter().map(|e| e.flag).collect::<Vec<_>>();
                    f.one_of(&edges);
                } else if s.raw && trace.live[ids[i]].1 <= r {
                    let mut edges = s.extra.iter().map(|e| e.flag).collect::<Vec<_>>();
                    edges.push(s.erase);
                    f.clause(&edges);
                }
            }
        }
        Self { sites, baseline }
    }
    pub fn recipe(
        &self,
        p: &Program,
        f: &Formula,
        ids: &[usize],
    ) -> (Vec<(usize, usize, usize)>, Vec<usize>) {
        let mut edits = vec![];
        let mut drop = vec![];
        let mut sums = BTreeMap::<usize, Vec<usize>>::new();
        for (i, &v) in ids.iter().enumerate() {
            let site = &self.sites[i];
            if f.get(site.erase) {
                drop.push(v)
            }
            for e in &site.extra {
                if !f.get(e.flag) {
                    continue;
                }
                let op = p.ops[e.at - 1];
                if e.port == 2 {
                    sums.entry(e.at).or_default().push(v)
                } else if [op.a, op.b][e.port] != v {
                    edits.push((e.at, e.port, v))
                }
            }
        }
        for (t, row) in sums {
            assert_eq!(row.len(), 2);
            let op = p.ops[t - 1];
            if row.contains(&op.a) && row.contains(&op.b) {
                continue;
            }
            for (i, &v) in row.iter().enumerate() {
                if v != [op.a, op.b][i] {
                    edits.push((t, i, v))
                }
            }
        }
        (edits, drop)
    }
}
