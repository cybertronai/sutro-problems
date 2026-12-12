//! Permute equally shaped mathematical partial sums. All operations
//! stay in their instruction slots. In each cycle every subtree inherits
//! a neighbor's output label, raw-read obligations and external consumer.
//! The k-mask is identical around a cycle, so all untouched dependencies
//! still agree after the affected inputs and roots have been rebound.
use crate::calendar::Calendar;
use crate::sweep::Rng;
use crate::trace::Trace;
use crate::{K, N};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use sutro16::{Code, Program};

#[derive(Clone, Copy, Debug)]
pub struct Options {
    pub axes: usize,
    pub min_size: usize,
    pub max_size: usize,
    pub arity: usize,
    pub aliases: bool,
    pub tiers: bool,
    pub identity: bool,
    pub limit: usize,
    pub budget: usize,
}
#[derive(Default)]
struct Counts {
    groups: usize,
    cycles: usize,
    order: usize,
    possible: usize,
    bound: usize,
    assignments: usize,
    accepted: usize,
    gain: usize,
    products: usize,
}
impl Counts {
    fn json(&self) -> Value {
        json!({"groups":self.groups,"cycles":self.cycles,"ordered":self.order,"possible":self.possible,"within_bound":self.bound,"assignments":self.assignments,"accepted":self.accepted,"gain":self.gain,"products":self.products})
    }
}
#[derive(Clone, Copy, Debug, Default)]
struct Place {
    z: usize,
    a: usize,
    b: usize,
}
impl Place {
    fn allowed(self, c: &Calendar) -> bool {
        c.permits(self.z, self.a, self.b)
    }
    fn adjust(self, c: &mut Calendar, d: i8) {
        c.alter(self.z, self.a, self.b, d)
    }
}
#[derive(Clone, Copy, Debug, Default)]
struct Choice {
    place: Place,
    alias: usize,
}
struct Job {
    old: usize,
    at: usize,
    port: usize,
    options: Vec<Choice>,
}
#[derive(Clone, Copy, Debug)]
struct Root {
    v: usize,
    out: usize,
}
#[derive(Clone)]
struct Group {
    axis: usize,
    mask: u16,
    members: Vec<Root>,
}
#[derive(Clone, Copy, Debug, Default)]
struct Product {
    tick: usize,
    raw: [usize; 2],
    port: [usize; 2],
}
struct Info<'a> {
    tr: Trace<'a>,
    incoming: Vec<Vec<usize>>,
    groups: Vec<Group>,
    second: Vec<usize>,
    products: Vec<Product>,
}
impl<'a> Info<'a> {
    fn new(p: &'a Program, opts: Options) -> Result<Self, String> {
        let tr = Trace::new(p)?;
        let mut second = vec![0; tr.tags.len()];
        let mut products = vec![Product::default(); 4096];
        let mut incoming = vec![vec![]; N];
        let mut shape = BTreeMap::<(usize, usize, u16), Vec<Root>>::new();
        for (v, &tag) in tr.tags.iter().enumerate() {
            if tag >> 31 != 0 {
                incoming[tag as usize & 511].push(v)
            } else {
                let mask = tag as u16;
                let out = (tag >> 16) as usize;
                let size = mask.count_ones() as usize;
                if (opts.min_size..=opts.max_size).contains(&size) {
                    for (axis, line) in [out % 16, out / 16].into_iter().enumerate() {
                        if (opts.axes >> axis) & 1 != 0 {
                            shape
                                .entry((axis, line, mask))
                                .or_default()
                                .push(Root { v, out });
                        }
                    }
                }
            }
            if v < N {
                continue;
            }
            let op = p.ops[v - N];
            let tick = v - N + 1;
            for u in [op.a, op.b] {
                if tick < tr.live[u].1 {
                    second[u] = tick
                }
                if op.code == Code::Copy {
                    break;
                }
            }
            if op.code == Code::Mul {
                let j = ((tag >> 16) * 16 + tag.trailing_zeros()) as usize;
                let mut raw = [op.a, op.b];
                let mut port = [0, 1];
                if tr.tags[raw[0]] > tr.tags[raw[1]] {
                    raw.reverse();
                    port.reverse()
                }
                products[j] = Product { tick, raw, port }
            }
        }
        let groups = shape
            .into_iter()
            .filter(|(_, m)| m.len() >= opts.arity)
            .map(|((axis, _, mask), members)| Group {
                axis,
                mask,
                members,
            })
            .collect();
        Ok(Info {
            tr,
            incoming,
            groups,
            second,
            products,
        })
    }
}

struct Reassign<'a> {
    jobs: &'a [Job],
    calendar: &'a mut Calendar,
    best: i32,
    choice: Vec<Choice>,
    plan: Vec<Choice>,
    nodes: usize,
    limit: usize,
}
impl Reassign<'_> {
    fn dfs(&mut self, depth: usize, cost: i32) {
        if self.nodes >= self.limit || cost >= self.best {
            return;
        }
        self.nodes += 1;
        if depth == self.jobs.len() {
            self.best = cost;
            self.plan.clone_from(&self.choice);
            return;
        }
        let job = &self.jobs[depth];
        let base = job.options[0].place.z;
        for x in &job.options {
            let next = cost + (x.place.z - base) as i32;
            if next >= self.best || self.nodes >= self.limit {
                break;
            }
            if !x.place.allowed(self.calendar) {
                continue;
            }
            x.place.adjust(self.calendar, -1);
            self.choice.push(*x);
            self.dfs(depth + 1, next);
            self.choice.pop();
            x.place.adjust(self.calendar, 1)
        }
    }
}
struct Work<'a> {
    info: Info<'a>,
    opts: Options,
    room: Calendar,
    busy: Vec<bool>,
    used: [bool; 256],
    q: Program,
    stats: Counts,
    wins: Vec<Value>,
    strict: bool,
}
impl Work<'_> {
    /// Release the old reads and placements. Distinct destinations in one
    /// cycle consume distinct logical raw names, so their alias lifetimes
    /// vary independently except for tier capacity.
    fn stages(&self, g: &Group, cycle: &[Root]) -> Option<(Vec<Place>, Vec<Job>)> {
        let m = cycle.len();
        let mut rel = vec![];
        let mut jobs = vec![];
        let tr = &self.info.tr;
        for (i, &src) in cycle.iter().enumerate() {
            let dst = cycle[if self.opts.identity { i } else { (i + 1) % m }];
            let (a, b, _) = tr.live[src.v];
            let end = tr.live[dst.v].1;
            if a >= end {
                return None;
            }
            let z = tr.p.tiers[src.v];
            rel.push(Place { z, a, b });
            let mut options = vec![];
            let max = if self.opts.tiers { K - 1 } else { z };
            let min = if self.opts.tiers { 1 } else { z };
            for w in min..=max {
                options.push(Choice {
                    place: Place { z: w, a, b: end },
                    alias: src.v,
                })
            }
            jobs.push(Job {
                old: src.v,
                at: end,
                port: 2,
                options,
            });
            let mut bits = g.mask;
            while bits != 0 {
                let k = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let target = self.info.products[src.out * 16 + k];
                let old = self.info.products[dst.out * 16 + k];
                let x = old.raw[g.axis];
                let z = tr.p.tiers[x];
                if self.busy[x] {
                    return None;
                }
                let (lo, hi, reads) = tr.live[x];
                let raw = tr.tags[x] as usize & 511;
                let tail = if old.tick == hi {
                    self.info.second[x].max(lo)
                } else {
                    hi
                };
                let mut options = vec![];
                for &u in &self.info.incoming[raw] {
                    if u != x && (!self.opts.aliases || reads == 1) {
                        continue;
                    }
                    if self.busy[u] || tr.live[u].0 >= target.tick {
                        continue;
                    }
                    let a = if u == x { tail } else { tr.live[u].1 };
                    options.push(Choice {
                        place: Place {
                            z: tr.p.tiers[u],
                            a,
                            b: target.tick,
                        },
                        alias: u,
                    })
                }
                if options.is_empty() {
                    return None;
                }
                rel.push(Place { z, a: tail, b: hi });
                jobs.push(Job {
                    old: x,
                    at: target.tick,
                    port: target.port[g.axis],
                    options,
                });
            }
        }
        Some((rel, jobs))
    }
    fn visit(&mut self, g: &Group, cycle: &[Root]) -> bool {
        if cycle.iter().any(|r| self.used[r.out]) {
            return false;
        }
        self.stats.cycles += 1;
        let Some((release, mut jobs)) = self.stages(g, cycle) else {
            return false;
        };
        self.stats.order += 1;
        let mut maximum = if self.strict { 0 } else { 1 };
        for r in &release {
            r.adjust(&mut self.room, 1);
            maximum += r.z as i32
        }
        let mut lower = 0;
        let mut fit = true;
        for job in &mut jobs {
            job.options.retain(|x| x.place.allowed(&self.room));
            if job.options.is_empty() {
                fit = false;
                break;
            }
            job.options
                .sort_by_key(|x| (x.place.z, x.place.b.saturating_sub(x.place.a), x.alias));
            job.options.dedup_by_key(|x| x.place.z);
            if let Some(i) = job.options.iter().position(|x| x.place.a >= x.place.b) {
                job.options.truncate(i + 1)
            }
            lower += job.options[0].place.z as i32;
        }
        if fit {
            self.stats.possible += 1
        }
        if !fit || lower >= maximum {
            for r in &release {
                r.adjust(&mut self.room, -1)
            }
            return false;
        }
        self.stats.bound += 1;
        jobs.sort_unstable_by_key(|j| j.options.len());
        let mut search = Reassign {
            jobs: &jobs,
            calendar: &mut self.room,
            best: maximum,
            choice: vec![],
            plan: vec![],
            nodes: 0,
            limit: self.opts.budget,
        };
        search.dfs(0, lower);
        self.stats.assignments += search.nodes;
        if search.plan.is_empty() {
            for r in &release {
                r.adjust(&mut self.room, -1)
            }
            return false;
        }
        let gain = maximum - search.best - i32::from(!self.strict);
        let mut changes = vec![];
        for (job, x) in jobs.iter().zip(search.plan) {
            x.place.adjust(&mut self.room, -1);
            if job.port == 2 {
                self.q.tiers[job.old] = x.place.z;
                if x.place.z != self.info.tr.p.tiers[job.old] {
                    changes.push([job.old, x.place.z, 0])
                }
            } else {
                self.busy[job.old] = true;
                self.busy[x.alias] = true;
                let op = &mut self.q.ops[job.at - 1];
                if job.port == 0 {
                    op.a = x.alias
                } else {
                    op.b = x.alias
                }
                if job.old != x.alias {
                    changes.push([job.old, x.alias, job.at])
                }
            }
        }
        for (i, &root) in cycle.iter().enumerate() {
            let dst = cycle[if self.opts.identity {
                i
            } else {
                (i + 1) % cycle.len()
            }];
            let t = self.info.tr.live[dst.v].1;
            if t > self.q.ops.len() {
                self.q.outputs[dst.out] = root.v
            } else {
                let op = &mut self.q.ops[t - 1];
                if op.a == dst.v {
                    op.a = root.v
                } else {
                    assert_eq!(op.b, dst.v);
                    op.b = root.v
                }
            }
            self.used[root.out] = true;
        }
        self.stats.gain += gain as usize;
        self.stats.accepted += 1;
        if !self.opts.identity {
            self.stats.products += g.mask.count_ones() as usize * cycle.len()
        }
        self.wins.push(json!({"axis":g.axis,"mask":g.mask,"outputs":cycle.iter().map(|r|r.out).collect::<Vec<_>>(),"roots":cycle.iter().map(|r|r.v).collect::<Vec<_>>(),"gain":gain,"changed":changes}));
        true
    }
}

pub struct ResultSwap {
    pub q: Program,
    pub changes: Vec<Value>,
    pub data: Value,
}
pub fn search(p: &Program, opts: Options, r: &mut Rng, strict: bool) -> Result<ResultSwap, String> {
    let mut info = Info::new(p, opts)?;
    let room = Calendar::new(&info.tr.room);
    let mut groups = std::mem::take(&mut info.groups);
    r.shuffle(&mut groups);
    let mut w = Work {
        info,
        opts,
        room,
        busy: vec![false; p.tiers.len()],
        used: [false; 256],
        q: p.clone(),
        stats: Counts::default(),
        wins: vec![],
        strict,
    };
    'regions: for g in &mut groups {
        w.stats.groups += 1;
        r.shuffle(&mut g.members);
        for (i, &src) in g.members.iter().enumerate() {
            if w.used[src.out] {
                continue;
            }
            for (j, &dst) in g.members.iter().enumerate().skip(i + 1) {
                if w.used[dst.out] {
                    continue;
                }
                if opts.arity == 2 {
                    if w.visit(g, &[src, dst]) {
                        break;
                    }
                } else {
                    let mut found = false;
                    for (k, &end) in g.members.iter().enumerate().skip(i + 1) {
                        if k != j && !w.used[end.out] && w.visit(g, &[src, dst, end]) {
                            found = true;
                            break;
                        }
                    }
                    if found {
                        break;
                    }
                }
            }
            if w.stats.accepted >= opts.limit {
                break 'regions;
            }
        }
    }
    let cost = w.q.verify()?;
    if cost + w.stats.gain != p.score() {
        return Err("symmetry charge mismatch".into());
    }
    w.q.addresses()?;
    Ok(ResultSwap {
        q: w.q,
        changes: w.wins,
        data: w.stats.json(),
    })
}
