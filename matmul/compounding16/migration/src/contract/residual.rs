//! A contraction into one of its two old tiers can create just one
//! interval of extra demand. A residual path pays for that interval by
//! reassigning live ranges between the same two tiers. Each path is
//! searched within a time band, with a work cap for negative cycles.
//! The caller independently checks occupancy before accepting a path.
use super::Slot;
use crate::trace::{Trace, N, X};
use std::collections::VecDeque;
use sutro16::Code;

struct Label {
    cost: i32,
    prev: usize,
    via: usize,
    queued: bool,
}
impl Default for Label {
    fn default() -> Self {
        Self {
            cost: i32::MAX,
            prev: X,
            via: X,
            queued: false,
        }
    }
}
#[derive(Clone, Copy)]
struct Route {
    first: Slot,
    other: usize,
    begin: usize,
    end: usize,
    overlap: (usize, usize),
}
impl Route {
    fn new(t: &Trace<'_>, x: usize, y: usize, z: usize) -> Option<Self> {
        let (a, b, _) = t.life[x];
        let (c, d, _) = t.life[y];
        if b > d || t.p.tiers[x] == t.p.tiers[y] {
            return None;
        }
        let (begin, end, other) = if z == t.p.tiers[x] {
            (b, d, t.p.tiers[y])
        } else {
            (a, c, t.p.tiers[x])
        };
        let first = Slot::new(t, x, y, z);
        if begin >= end || end - begin > 156 || first.gain < -5 || first.fits(t, None) {
            return None;
        }
        Some(Self {
            first,
            other,
            begin,
            end,
            overlap: (c, b),
        })
    }
}
/// Except for the first cut, a single operation starts at any cut.
/// There are at most two final reads at non-terminal cuts.
pub(super) struct Residual {
    retiring: Vec<Vec<usize>>,
    labels: Vec<Label>,
    queue: VecDeque<usize>,
    touched: Vec<usize>,
    pub trials: usize,
    pub cutoffs: usize,
}
impl Residual {
    pub fn new(t: &Trace<'_>) -> Self {
        let mut retiring = vec![vec![]; t.free.len()];
        for (v, &(_, b, _)) in t.life.iter().enumerate() {
            retiring[b].push(v);
        }
        Self {
            retiring,
            labels: (0..t.free.len()).map(|_| Label::default()).collect(),
            queue: VecDeque::new(),
            touched: vec![],
            trials: 0,
            cutoffs: 0,
        }
    }
    fn relax(&mut self, at: usize, next: usize, via: usize, cost: i32) {
        let item = &mut self.labels[next];
        if item.cost <= cost {
            return;
        }
        if item.cost == i32::MAX {
            self.touched.push(next)
        }
        item.cost = cost;
        item.prev = at;
        item.via = via;
        if !item.queued {
            item.queued = true;
            self.queue.push_back(next)
        }
    }
    fn trace(&self, t: &Trace<'_>, r: Route) -> Option<Vec<Slot>> {
        let mut at = r.end;
        if self.labels[at].cost > r.first.gain {
            return None;
        }
        let z = r.first.tier;
        let w = r.other;
        let mut path = vec![r.first];
        for _ in 0..self.touched.len() {
            let v = self.labels[at].via;
            if v != X {
                let target = if t.p.tiers[v] == z { w } else { z };
                path.push(Slot::new(t, v, X, target));
            }
            at = self.labels[at].prev;
            if at == r.begin {
                return (path.iter().map(|s| s.gain).sum::<i32>() >= 0).then_some(path);
            }
            if at == X {
                return None;
            }
        }
        None
    }
    fn solve(&mut self, t: &Trace<'_>, r: Route, pad: usize) -> Option<Vec<Slot>> {
        let lo = r.begin.saturating_sub(pad);
        let hi = (r.end + pad).min(t.free.len() - 1);
        let z = r.first.tier;
        let w = r.other;
        self.trials += 1;
        self.queue.clear();
        for v in self.touched.drain(..) {
            self.labels[v] = Label::default()
        }
        self.relax(X, r.begin, X, 0);
        let mut budget = (hi - lo) * 8;
        while let Some(at) = self.queue.pop_front() {
            if budget == 0 {
                self.cutoffs += 1;
                return None;
            }
            budget -= 1;
            self.labels[at].queued = false;
            let cost = self.labels[at].cost;
            // Advancing time uses one free active tier slot. Going back
            // uses one free donor slot. Where the old values overlapped,
            // contraction releases an additional donor slot.
            if at < hi && t.free[at][z] > 0 {
                self.relax(at, at + 1, X, cost)
            }
            if at > lo && (t.free[at - 1][w] > 0 || (r.overlap.0..r.overlap.1).contains(&(at - 1)))
            {
                self.relax(at, at - 1, X, cost)
            }
            let (l, h) = if at == 0 {
                (0, N)
            } else {
                (N + at - 1, (N + at).min(t.life.len()))
            };
            for v in l..h {
                if t.p.tiers[v] != z || r.first.contains(v) {
                    continue;
                }
                let (_, end, reads) = t.life[v];
                if end <= hi {
                    self.relax(at, end, v, cost + (w as i32 - z as i32) * reads as i32)
                }
            }
            for j in 0..self.retiring[at].len() {
                let v = self.retiring[at][j];
                if t.p.tiers[v] != w || r.first.contains(v) {
                    continue;
                }
                let (begin, _, reads) = t.life[v];
                if begin >= lo {
                    self.relax(at, begin, v, cost + (z as i32 - w as i32) * reads as i32)
                }
            }
        }
        self.trace(t, r)
    }
    pub fn choices(&mut self, t: &Trace<'_>, pad: usize) -> Vec<Vec<Slot>> {
        let mut out = Vec::new();
        for (i, op) in t.p.ops.iter().enumerate() {
            if op.code != Code::Copy {
                continue;
            }
            let x = op.a;
            let y = i + N;
            for z in [t.p.tiers[x], t.p.tiers[y]] {
                if let Some(r) = Route::new(t, x, y, z) {
                    if let Some(path) = self.solve(t, r, pad) {
                        out.push(path);
                    }
                }
            }
        }
        out
    }
}

/// Check the net occupancy of *all* moved ranges. Two slots on the same
/// path may exchange space, so checking each in isolation is incorrect.
fn occupancy(t: &mut Trace<'_>, path: &[Slot], apply: i8) -> bool {
    for s in path {
        for v in [s.src, s.drop] {
            if v == X {
                continue;
            }
            let (a, b, _) = t.life[v];
            for row in &mut t.free[a..b] {
                row[t.p.tiers[v]] += apply
            }
        }
        for row in &mut t.free[s.from..s.to] {
            row[s.tier] -= apply
        }
    }
    path.iter()
        .all(|s| t.free[s.from..s.to].iter().all(|r| r[s.tier] >= 0))
}
pub(super) fn run(
    p: &sutro16::Program,
    pad: usize,
    seed: u32,
    detail: bool,
) -> Result<(sutro16::Program, serde_json::Value), String> {
    use serde_json::json;
    use sutro_copy_search::Mt;
    let mut t = Trace::new(p)?;
    let mut sol = Residual::new(&t);
    let mut choices = sol.choices(&t, pad);
    let mut rng = Mt::native(seed ^ 0x7d8c3950);
    rng.shuffle(&mut choices);
    let gain = |path: &[Slot]| path.iter().map(|x| x.gain).sum::<i32>();
    choices.sort_by_key(|path| (-gain(path), path.len()));
    let mut taken = vec![false; t.life.len()];
    let mut tiers = p.tiers.clone();
    let mut redirect = vec![X; t.life.len()];
    let mut deleted = 0;
    let mut moved = 0;
    let mut saving = 0;
    let mut cases = Vec::new();
    for path in &choices {
        if path
            .iter()
            .any(|a| taken[a.src] || a.drop != X && taken[a.drop])
        {
            continue;
        }
        if !occupancy(&mut t, path, 1) {
            if !occupancy(&mut t, path, -1) {
                return Err("failed to restore contraction path".into());
            }
            continue;
        }
        for s in path {
            taken[s.src] = true;
            tiers[s.src] = s.tier;
            if s.drop == X {
                moved += 1
            } else {
                taken[s.drop] = true;
                redirect[s.drop] = s.src;
                deleted += 1;
            }
        }
        saving += gain(path);
        if detail || gain(path) > 0 {
            cases.push(json!({"copy":path[0].drop,"gain":gain(path),"tiers":path.iter().map(|s|(s.src,s.tier)).collect::<Vec<_>>()}));
        }
    }
    let out = if deleted > 0 {
        let q = super::emit(p, tiers, &redirect);
        if q.ops.len() + deleted != p.ops.len()
            || crate::trace::ordered(&q)? as i32 + saving != p.score() as i32
        {
            return Err("residual copy path accounting mismatch".into());
        }
        q.addresses()?;
        q
    } else {
        p.clone()
    };
    Ok((
        out,
        json!({"trials":sol.trials,"cutoffs":sol.cutoffs,"paths":choices.len(),"removed":deleted,"shifts":moved,"gain":saving,"cases":cases}),
    ))
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn path_prices_match_net_occupancy() {
        let p = sutro16::Program::parse(include_str!("../../../seeds/best_62036.ir")).unwrap();
        let mut t = Trace::new(&p).unwrap();
        let mut solver = Residual::new(&t);
        let paths = solver.choices(&t, 36);
        assert!(solver.trials > 0);
        let original = t.free.clone();
        for path in &paths {
            assert!(occupancy(&mut t, path, 1));
            assert!(occupancy(&mut t, path, -1));
        }
        assert_eq!(t.free, original);
        let (q, _) = run(&p, 36, 9801, true).unwrap();
        assert!(q.verify().unwrap() <= p.score());
    }
}
