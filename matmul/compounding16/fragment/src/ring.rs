//! Price many editable fragments in one two-tier circulation.
//! A vertex is an oriented lifetime flip or a spare capacity across
//! a cut. An edge between two vertices says how much a local product
//! beam can save (or has to spend) for this combination of endpoints.
//! Nonlocal interactions are settled by rebuilding the selected cycle.
mod zero;
use crate::{apply, solve, Config, Fragment, Stats, Trace, N, NIL};
use serde_json::{json, Value};
use std::collections::{BTreeMap, VecDeque};
use sutro16::Program;

pub struct Layout {
    owner: Vec<usize>, // 0 input placements, 1..n operations, n+1 outputs
    zones: Vec<Option<Fragment>>,
    boundaries: Vec<usize>,
}
impl Layout {
    pub fn new(t: &Trace<'_>, width: usize, offset: usize) -> Self {
        let mut zones = vec![None];
        let mut boundaries = vec![0];
        let mut owner = vec![0; t.p.ops.len() + 2];
        let mut prev = 0;
        for i in (offset..t.mul.len()).step_by(width) {
            let Some(mut f) = t.extract(i, i + width) else {
                continue;
            };
            if f.lo < prev {
                let Some(g) = t.slice(prev, f.hi) else {
                    continue;
                };
                f = g;
            }
            for j in prev..f.lo {
                owner[j + 1] = zones.len();
                zones.push(None);
                boundaries.push(j + 1);
            }
            owner[f.lo + 1..=f.hi].fill(zones.len());
            prev = f.hi;
            zones.push(Some(f));
            boundaries.push(prev);
        }
        for j in prev..t.p.ops.len() {
            owner[j + 1] = zones.len();
            zones.push(None);
            boundaries.push(j + 1);
        }
        owner[t.p.ops.len() + 1] = zones.len();
        zones.push(None);
        Self {
            owner,
            zones,
            boundaries,
        }
    }
    pub fn regions(&self) -> usize {
        self.zones.iter().flatten().count()
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Options {
    pub low: usize,
    pub high: usize,
    pub slack: i32,
    pub feasible: usize,
    pub retries: usize,
    pub cfg: Config,
    pub through: bool,
    pub rotate: usize,
    pub flow: usize,
    pub polish: usize,
}
#[derive(Default, Debug)]
pub struct Counts {
    pub arcs: usize,
    pub transitions: usize,
    pub priced: usize,
    pub conflicts: usize,
    pub repaired: usize,
    pub neutral: usize,
    pub applied: usize,
    pub followed: usize,
    pub crossing: usize,
    pub boosted: usize,
    pub edges: usize,
    pub cheaper: usize,
    pub cycles: usize,
    pub failed: usize,
    pub work: Stats,
}
impl Counts {
    pub fn add(&mut self, c: Self) {
        self.neutral += c.neutral;
        self.applied += c.applied;
        self.followed += c.followed;
        self.crossing += c.crossing;
        self.boosted += c.boosted;
        self.arcs += c.arcs;
        self.transitions += c.transitions;
        self.priced += c.priced;
        self.conflicts += c.conflicts;
        self.repaired += c.repaired;
        self.edges += c.edges;
        self.cheaper += c.cheaper;
        self.cycles += c.cycles;
        self.failed += c.failed;
        self.work.add(c.work);
    }
    pub fn json(&self) -> Value {
        json!({"neutral":self.neutral,"applied":self.applied,"followed":self.followed,"crossing":self.crossing,"boosted":self.boosted,"arcs":self.arcs,"transitions":self.transitions,"priced":self.priced,
       "conflicts":self.conflicts,"repaired":self.repaired,"edges":self.edges,"cheaper":self.cheaper,
       "cycles":self.cycles,"failed":self.failed,"expanded":self.work.expanded,
       "generated":self.work.generated,"limited_layers":self.work.limited,"completed":self.work.completed})
    }
}
#[derive(Clone, Copy, Debug)]
struct Arc {
    from: usize,
    to: usize,
    id: usize,
    gain: i32,
}
impl Arc {
    fn spare(&self) -> bool {
        self.id == NIL
    }
}
#[derive(Clone, Copy)]
struct Edge {
    a: usize,
    b: usize,
    gain: i32,
    repair: bool,
    blocked: bool,
}
struct Network {
    arcs: Vec<Arc>,
    edges: Vec<Edge>,
    adjacent: Vec<Vec<usize>>,
    bonuses: Vec<Vec<(usize, i32)>>,
}
fn reprice(t: &Trace<'_>, f: &mut Fragment, c: Options, a: Arc) -> bool {
    if a.spare() {
        return true;
    }
    let id = a.id;
    let old = t.p.tiers[id] as i32;
    let new = (c.low + c.high) as i32 - old;
    let born = id >= N + f.lo;
    if t.tags[id] >> 31 == 0 {
        if born {
            let Some(g) = f.groups.iter_mut().find(|g| g.end == id) else {
                return false;
            };
            g.tier = new as u8;
            f.base += new - old;
            f.bill += new - old;
        } else {
            for g in &f.groups {
                if let Some(i) = g.inputs.iter().position(|&v| v == id) {
                    f.initial.parts[g.start + i] = new as u8;
                    return true;
                }
            }
            return false;
        }
    } else {
        let uses = t.reads[id]
            .iter()
            .filter(|&&k| k >= f.lo && k < f.hi)
            .count() as i32;
        for (i, x) in f.raw.iter_mut().enumerate() {
            if born && x.exit == id {
                x.out = new as u8
            } else if born && x.secondary == id {
                x.second = new as u8
            } else if !born && x.origin == id {
                if x.fixed == 0 {
                    f.initial.mobile[i] = new as u8
                } else {
                    x.fixed = new as u8
                }
            } else {
                continue;
            }
            if x.second != 0 && x.second < x.out {
                std::mem::swap(&mut x.exit, &mut x.secondary);
                std::mem::swap(&mut x.out, &mut x.second);
            }
            let delta = uses * (new - old);
            f.bill += delta;
            x.bill += delta;
            f.base -= x.minimum;
            f.base += x.prepare(f.initial.mobile[i]);
            return true;
        }
        return false;
    }
    true
}
/// Relative to the load at entry, each repriced endpoint changes
/// occupancy by +/-1. The temporal edges carry the remaining imbalance.
fn price(
    t: &Trace<'_>,
    f: &Fragment,
    c: Options,
    a: Arc,
    b: Arc,
    s: &mut Counts,
    active: bool,
) -> Result<Option<(i32, bool)>, String> {
    let delta0 = i8::from(b.spare() && b.to < b.from) - i8::from(a.spare() && a.from < a.to);
    // An arrival increases the expensive-tier demand at its endpoint.
    // A departure reverses that change, even for an interval whose
    // orientation runs backwards in physical time.
    let at = |arc: Arc, head: bool| {
        if arc.spare() {
            return NIL;
        }
        let (x, y, _) = t.live[arc.id];
        if head == (arc.to > arc.from) {
            y
        } else {
            x
        }
    };
    let x = at(a, true);
    let y = at(b, false);
    let mut valid = true;
    for k in f.lo..=f.hi {
        let d = delta0 - i8::from(k >= x) + i8::from(k >= y);
        if d > t.free[k][c.low] || -d > t.free[k][c.high] {
            valid = false;
            break;
        }
    }
    if !active {
        return Ok(valid.then_some((0, false)));
    }
    let raw_change = [a, b].iter().any(|v| !v.spare() && t.tags[v.id] >> 31 != 0);
    if valid && (c.feasible == 0 || c.feasible == 1 && !raw_change) {
        return Ok(Some((0, false)));
    }
    if !valid {
        s.conflicts += 1
    }
    let mut alt = f.clone();
    alt.free[c.low] -= delta0;
    alt.free[c.high] += delta0;
    if !reprice(t, &mut alt, c, a) || !reprice(t, &mut alt, c, b) {
        return Err("unknown crossed value".into());
    }
    // Incoming tiers can have changed their relative order.
    for g in &mut alt.groups {
        let mut tmp: Vec<_> = g
            .inputs
            .iter()
            .enumerate()
            .map(|(i, &v)| (alt.initial.parts[g.start + i], v))
            .collect();
        tmp.sort_unstable();
        for (i, (z, v)) in tmp.into_iter().enumerate() {
            g.inputs[i] = v;
            alt.initial.parts[g.start + i] = z
        }
    }
    s.priced += 1;
    let extra = if valid { -1 } else { c.slack };
    let (plan, stats) = solve(&alt, Config { extra, ..c.cfg })?;
    s.work.add(stats);
    if let Some(p) = plan {
        if !valid {
            s.repaired += 1
        }
        if p.gain > 0 {
            s.cheaper += 1
        }
        Ok(Some((p.gain, true)))
    } else if valid {
        Ok(Some((0, false)))
    } else {
        Ok(None)
    }
}
impl Network {
    fn build(t: &Trace<'_>, l: &Layout, c: Options, s: &mut Counts) -> Result<Self, String> {
        let mut arcs = vec![];
        let mut incoming = vec![vec![]; l.zones.len()];
        let mut outgoing = vec![vec![]; l.zones.len()];
        let mut push = |from: usize, to: usize, id: usize, gain: i32| {
            if from == to {
                return;
            }
            incoming[to].push(arcs.len());
            outgoing[from].push(arcs.len());
            arcs.push(Arc { from, to, id, gain })
        };
        for (id, &(a, b, w)) in t.live.iter().enumerate() {
            let z = t.p.tiers[id];
            let price = ((c.high - c.low) * w) as i32;
            if z == c.high {
                push(l.owner[a], l.owner[b], id, price)
            }
            if z == c.low {
                push(l.owner[b], l.owner[a], id, -price)
            }
        }
        for (i, &k) in l.boundaries.iter().enumerate() {
            if t.free[k][c.low] > 0 {
                push(i + 1, i, NIL, 0)
            }
            if t.free[k][c.high] > 0 {
                push(i, i + 1, NIL, 0)
            }
        }
        // A changed persistent source can lower a fragment bill even if
        // neither endpoint lands in it. Price this possibility on the arc.
        // The local estimate assumes a complementary through interval so
        // that entry capacity is unchanged. Settle replays the true load.
        let mut bonuses = vec![vec![]; arcs.len()];
        let active = l
            .zones
            .iter()
            .map(|z| {
                z.as_ref().is_some_and(|f| {
                    let start = t.mul.partition_point(|p| p.at < f.lo);
                    crate::walk::enabled(c.cfg, start)
                })
            })
            .collect::<Vec<_>>();
        if c.through {
            for (i, v) in arcs.iter_mut().enumerate() {
                if v.spare() || t.tags[v.id] >> 31 == 0 {
                    continue;
                }
                let mut last = NIL;
                for &k in &t.reads[v.id] {
                    let j = l.owner[k + 1];
                    if j == v.from || j == v.to || j == last {
                        continue;
                    }
                    last = j;
                    if !active[j] {
                        continue;
                    }
                    let Some(f) = &l.zones[j] else { continue };
                    let mut alt = f.clone();
                    if !reprice(t, &mut alt, c, *v) {
                        return Err("unknown crossing read".into());
                    }
                    s.crossing += 1;
                    let (plan, stats) = solve(&alt, Config { extra: -1, ..c.cfg })?;
                    s.work.add(stats);
                    if let Some(patch) = plan {
                        s.boosted += 1;
                        bonuses[i].push((j, patch.gain));
                        v.gain += patch.gain;
                    }
                }
            }
        }
        let mut edges = vec![];
        let mut adjacent = vec![vec![]; arcs.len()];
        for (j, zone) in l.zones.iter().enumerate() {
            for &a in &incoming[j] {
                for &b in &outgoing[j] {
                    let (u, v) = (arcs[a], arcs[b]);
                    if u.spare() && v.spare() && u.from == v.to {
                        continue;
                    }
                    s.transitions += 1;
                    let (gain, repair) = if let Some(f) = zone {
                        let Some(v) = price(t, f, c, u, v, s, active[j])? else {
                            continue;
                        };
                        v
                    } else {
                        (0, false)
                    };
                    adjacent[a].push(edges.len());
                    edges.push(Edge {
                        a,
                        b,
                        gain: gain + v.gain,
                        repair,
                        blocked: false,
                    });
                }
            }
        }
        s.arcs += arcs.len();
        s.edges += edges.len();
        Ok(Self {
            arcs,
            edges,
            adjacent,
            bonuses,
        })
    }
    fn loop_from(&self, prev: &[usize]) -> Option<Vec<usize>> {
        let mut marks = vec![NIL; prev.len()];
        for root in 0..prev.len() {
            let mut at = root;
            while prev[at] != NIL && marks[at] == NIL {
                marks[at] = root;
                at = self.edges[prev[at]].a;
            }
            if marks[at] != root {
                continue;
            }
            let first = at;
            let mut cycle = vec![];
            let mut gain = 0;
            loop {
                cycle.push(prev[at]);
                let edge = self.edges[prev[at]];
                gain += edge.gain;
                at = edge.a;
                if at == first {
                    break;
                }
            }
            if gain > 0 {
                return Some(cycle);
            }
        }
        None
    }
    fn find(&self) -> (Option<Vec<usize>>, Vec<i32>) {
        let n = self.arcs.len();
        let mut dist = vec![0i32; n];
        let mut prev = vec![NIL; n];
        let mut queue: VecDeque<_> = (0..n).collect();
        let mut busy = vec![true; n];
        let mut due = n;
        while let Some(i) = queue.pop_front() {
            busy[i] = false;
            for &k in &self.adjacent[i] {
                let e = self.edges[k];
                if e.blocked || dist[i] + e.gain <= dist[e.b] {
                    continue;
                }
                dist[e.b] = dist[i] + e.gain;
                prev[e.b] = k;
                if !busy[e.b] {
                    queue.push_back(e.b);
                    busy[e.b] = true
                }
                due -= 1;
                if due == 0 {
                    if let Some(c) = self.loop_from(&prev) {
                        return (Some(c), dist);
                    }
                    due = n;
                }
            }
        }
        (None, dist)
    }
    fn settle(
        &self,
        t: &Trace<'_>,
        l: &Layout,
        c: Options,
        cycle: &[usize],
        s: &mut Counts,
    ) -> Result<Option<(Program, Value)>, String> {
        let mut q = t.p.clone();
        let mut fixes = BTreeMap::<usize, i32>::new();
        let mut predicted = 0;
        let mut flips = vec![];
        for &i in cycle {
            let edge = self.edges[i];
            let v = self.arcs[edge.b];
            if !v.spare() {
                q.tiers[v.id] = c.low + c.high - q.tiers[v.id];
                flips.push(v.id)
            }
            for &(j, gain) in &self.bonuses[edge.b] {
                *fixes.entry(j).or_default() += gain
            }
            if edge.repair {
                *fixes.entry(v.from).or_default() += edge.gain - v.gain
            }
            predicted += edge.gain;
        }
        let altered = Trace::build(&q, false)?
            .with_delay(t.delay)
            .with_forks(t.forks)
            .with_late_exports(t.late)
            .with_alias_slots(t.alias_slots);
        // Two visits to one zone, or repricing across a distant read,
        // can invalidate a local prediction. Refit the exact joint state.
        let mut repairs = vec![];
        let mut windows = vec![];
        for (i, expected) in fixes {
            let old = l.zones[i].as_ref().unwrap();
            let Some(f) = altered.slice(old.lo, old.hi) else {
                return Ok(None);
            };
            if f.free.iter().any(|&v| v < 0) {
                return Ok(None);
            }
            let (p, a) = solve(
                &f,
                Config {
                    extra: -expected + predicted - i32::from(predicted > 0),
                    ..c.cfg
                },
            )?;
            s.work.add(a);
            let Some(p) = p else { return Ok(None) };
            windows.push((old.lo, old.hi, p.gain));
            repairs.push(p);
        }
        let Ok(result) = apply(&q, repairs.iter().collect()) else {
            return Ok(None);
        };
        let gain = t.p.score() as i32 - result.score() as i32;
        if gain < i32::from(predicted > 0) {
            return Ok(None);
        }
        Ok(Some((
            result,
            json!({"tiers":[c.low,c.high],"predicted":predicted,"gain":gain,
          "flips":flips,"windows":windows,"length":cycle.len()}),
        )))
    }
}
pub fn search(
    t: &Trace<'_>,
    l: &Layout,
    c: Options,
) -> Result<(Option<(Program, Value)>, Counts), String> {
    if c.low == 0 || c.low >= c.high || c.high >= 32 {
        return Err("invalid tier pair".into());
    }
    let mut s = Counts::default();
    let mut net = Network::build(t, l, c, &mut s)?;
    for _ in 0..c.retries {
        let (cycle, pot) = net.find();
        let Some(cycle) = cycle else {
            if c.rotate > 0 {
                let v = net.neutral(t, l, c, &mut s, &pot)?;
                return Ok((v, s));
            }
            break;
        };
        s.cycles += 1;
        if let Some(win) = net.settle(t, l, c, &cycle, &mut s)? {
            return Ok((Some(win), s));
        }
        s.failed += 1;
        let remove = *cycle
            .iter()
            .find(|&&i| !net.bonuses[net.edges[i].b].is_empty())
            .or_else(|| cycle.iter().find(|&&i| net.edges[i].repair))
            .unwrap_or(&cycle[0]);
        net.edges[remove].blocked = true;
    }
    Ok((None, s))
}
