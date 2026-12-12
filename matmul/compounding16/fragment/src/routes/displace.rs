//! Combine one improving, provisionally infeasible two-tier cycle with
//! a further transfer through a third tier. A displacement can incur a
//! surcharge and relocate a capacity violation. Reconstruct the full set
//! of violations before solving any mutable instruction ranges.
mod repair;
use super::{network::Relief, networks, unlock};
use crate::{splice::RangeMin, transfer::Hit, Stats, Trace, T};
pub(crate) use repair::Schedule;
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};

pub const DIRECT: usize = 4;
pub const PATHS: usize = 8;
pub const SWAP: usize = 16;
/// Adapt the split and size of each pressure repair.
pub const ADAPTIVE: usize = 32;
#[derive(Clone, Copy, Debug)]
pub struct Options {
    pub anchor: unlock::Options,
    pub cap: usize,
    pub depth: usize,
    pub slack: i32,
}
impl Default for Options {
    fn default() -> Self {
        Self {
            anchor: unlock::Options {
                mask: 3 | DIRECT | PATHS,
                hops: 2,
                delta: 2,
                ..Default::default()
            },
            cap: 6,
            depth: 1,
            slack: 0,
        }
    }
}
#[derive(Default, Debug)]
pub struct Counts {
    pub seeds: usize,
    pub visited: usize,
    pub profiles: usize,
    pub proposed: usize,
    pub feasible: usize,
    pub tested: usize,
    pub solves: usize,
    pub hits: [usize; 3],
    pub work: Stats,
}
impl Counts {
    pub fn json(&self) -> Value {
        json!({"seeds":self.seeds,"visited":self.visited,"profiles":self.profiles,"plans":self.proposed,
        "feasible":self.feasible,"tested":self.tested,"solves":self.solves,"hits":self.hits,"expanded":self.work.expanded,
        "generated":self.work.generated,"limited_layers":self.work.limited,"completed":self.work.completed})
    }
}
type Changes = Vec<(usize, usize)>;
type Excess = (usize, usize, usize);
#[derive(Clone, Debug)]
pub struct Proposal {
    pub changes: Changes,
    pub gain: i32,
    pub bad: Vec<Excess>,
    pub depth: usize,
    key: u64,
}
impl Proposal {
    fn initial(t: &Trace<'_>, u: &unlock::Cycle) -> Self {
        Self {
            changes: u
                .ids
                .iter()
                .map(|&v| (v, u.lo + u.hi - t.p.tiers[v]))
                .collect(),
            gain: u.gain,
            bad: u.bad.clone(),
            depth: 0,
            key: 0,
        }
    }
    fn score(&self) -> (usize, i32, u64) {
        (
            self.bad.len(),
            self.bad.iter().map(|v| (v.1 - v.0) as i32).sum::<i32>() - 2 * self.gain,
            self.key,
        )
    }
    fn price(&self, t: &Trace<'_>, id: usize) -> usize {
        match self.changes.binary_search_by_key(&id, |v| v.0) {
            Ok(i) => self.changes[i].1,
            Err(_) => t.p.tiers[id],
        }
    }
}
struct Index {
    groups: Vec<Vec<usize>>,
    networks: Vec<Relief>,
    range: RangeMin,
    eligible: Vec<Vec<usize>>,
    ends: Vec<Vec<usize>>,
    cache: BTreeMap<(usize, usize), Vec<Changes>>,
}
impl Index {
    fn new(t: &Trace<'_>, c: Options) -> Self {
        let a = c.anchor;
        let opts = super::Options {
            first: a.first,
            last: a.last,
            delta: a.delta,
            ..Default::default()
        };
        let mut groups = vec![vec![]; T];
        let mut all = vec![];
        if a.mask & PATHS != 0 {
            for g in networks(t, opts, &mut super::Counts::default()) {
                let r = Relief::new(g);
                for z in r.tiers() {
                    groups[z].push(all.len())
                }
                all.push(r)
            }
        }
        let mut eligible = vec![vec![]; T];
        for (i, &z) in t.p.tiers.iter().enumerate() {
            eligible[z].push(i)
        }
        let mut ends = eligible.clone();
        if a.mask & SWAP != 0 {
            for ids in &mut ends {
                ids.sort_unstable_by_key(|&u| t.live[u].1);
            }
        }
        Self {
            groups,
            networks: all,
            range: RangeMin::new(t.free.clone()),
            eligible,
            ends,
            cache: BTreeMap::new(),
        }
    }
    // Swaps require at least one pair of nearby lifetime endpoints.
    // Intersecting the event lists avoids scanning a whole tier.
    fn neighbors<'a>(
        &'a self,
        t: &Trace<'_>,
        z: usize,
        s: usize,
        e: usize,
        length: usize,
    ) -> impl Iterator<Item = usize> + 'a {
        let a = &self.eligible[z];
        let b = &self.ends[z];
        let p = a.partition_point(|&i| t.live[i].0 < s.saturating_sub(length));
        let q = a.partition_point(|&i| t.live[i].0 <= s.saturating_add(length));
        let r = b.partition_point(|&i| t.live[i].1 < e.saturating_sub(length));
        let m = b.partition_point(|&i| t.live[i].1 <= e.saturating_add(length));
        a[p..q].iter().chain(&b[r..m]).copied()
    }
    fn paths(&mut self, t: &Trace<'_>, cut: usize, z: usize, c: Options, n: &mut Counts) {
        if self.cache.contains_key(&(cut, z)) {
            return;
        }
        let mut list = vec![];
        for &i in &self.groups[z] {
            n.visited += self.networks[i].paths(t, cut, z, c.anchor, &mut list)
        }
        list.sort_unstable();
        list.dedup();
        n.profiles += list.len();
        self.cache.insert((cut, z), list);
    }
    fn check(&self, t: &Trace<'_>, changes: Changes, c: Options, depth: usize) -> Option<Proposal> {
        let mut events = Vec::with_capacity(changes.len() * 4);
        let mut gain = 0;
        let mut key = c.anchor.cfg.seed;
        let mut tiers = 0u32;
        for &(u, z) in &changes {
            let old = t.p.tiers[u];
            let (s, e, w) = t.live[u];
            gain += (old as i32 - z as i32) * w as i32;
            tiers |= 1 << z | 1 << old;
            events.extend([(old, s, -1i16), (old, e, 1), (z, s, 1), (z, e, -1)]);
            key = (key ^ (u * 32 + z) as u64).wrapping_mul(0x9e3779b97f4a7c15);
            key ^= key >> 31;
        }
        if tiers.count_ones() < 3 || gain + c.slack + c.anchor.cfg.extra < 0 {
            return None;
        }
        events.sort_unstable();
        let mut bad: Vec<Excess> = vec![];
        let mut demand = 0i16;
        let mut from = 0;
        for (z, until, d) in events {
            if demand > 0 && from < until && i16::from(self.range.min(from, until, z)) < demand {
                for at in from..until {
                    if i16::from(t.free[at][z]) >= demand {
                        continue;
                    }
                    if at == 0 || at >= t.p.ops.len() {
                        return None;
                    }
                    if let Some(last) = bad.last_mut().filter(|v| v.2 == z && v.1 == at) {
                        last.1 += 1;
                        if last.1 - last.0 > c.anchor.length {
                            return None;
                        }
                    } else {
                        if bad.len() >= if c.anchor.mask & ADAPTIVE != 0 { 32 } else { 8 } {
                            return None;
                        }
                        bad.push((at, at + 1, z))
                    }
                }
            }
            from = until;
            demand += d;
        }
        debug_assert_eq!(demand, 0);
        if bad.is_empty() {
            return None;
        }
        bad.sort_unstable();
        Some(Proposal {
            changes,
            gain,
            bad,
            depth,
            key,
        })
    }
}
fn extend(t: &Trace<'_>, p: &Proposal, mut next: Changes) -> Changes {
    for &(id, z) in &p.changes {
        if !next.iter().any(|v| v.0 == id) {
            next.push((id, z))
        }
    }
    next.retain(|&(u, z)| t.p.tiers[u] != z);
    next.sort_unstable();
    next
}
fn offers(
    t: &Trace<'_>,
    p: &Proposal,
    idx: &mut Index,
    c: Options,
    n: &mut Counts,
) -> Vec<Proposal> {
    let a = c.anchor;
    let mut plans = BTreeSet::new();
    for &(l, r, z) in &p.bad {
        let cut = (l + r - 1) / 2;
        if a.mask & PATHS != 0 {
            idx.paths(t, cut, z, c, n);
            for route in &idx.cache[&(cut, z)] {
                if route.iter().all(|&(i, _)| p.price(t, i) == t.p.tiers[i]) {
                    plans.insert(extend(t, p, route.clone()));
                }
            }
        }
        if a.mask & (DIRECT | SWAP) == 0 {
            continue;
        }
        let through = |i: usize| t.live[i].0 <= cut && t.live[i].1 > cut;
        for x in idx.eligible[z]
            .iter()
            .copied()
            .chain(p.changes.iter().map(|v| v.0))
        {
            if !through(x) || p.price(t, x) != z {
                continue;
            }
            let (s, e, w) = t.live[x];
            for y in z.saturating_sub(a.delta).max(a.first)..=a.last.min(z.saturating_add(a.delta))
            {
                if y == z {
                    continue;
                }
                if a.mask & DIRECT != 0
                    && p.gain + (z as i32 - y as i32) * w as i32 + c.slack + a.cfg.extra >= 0
                {
                    plans.insert(extend(t, p, vec![(x, y)]));
                }
                if a.mask & SWAP == 0 {
                    continue;
                }
                for v in idx.neighbors(t, y, s, e, a.length) {
                    if through(v) || p.price(t, v) != y {
                        continue;
                    }
                    let (u, f, _) = t.live[v];
                    if f <= s || e <= u {
                        continue;
                    }
                    plans.insert(extend(t, p, vec![(x, y), (v, z)]));
                }
            }
        }
    }
    n.proposed += plans.len();
    let mut out = plans
        .into_iter()
        .filter_map(|changes| idx.check(t, changes, c, p.depth + 1))
        .collect::<Vec<_>>();
    n.feasible += out.len();
    out.sort_unstable_by_key(|v| v.score());
    out.truncate(c.cap);
    out
}
pub fn collect(
    t: &Trace<'_>,
    c: Options,
    filter: Option<usize>,
    skip: usize,
    limit: usize,
    n: &mut Counts,
) -> Result<Vec<Proposal>, String> {
    if c.anchor.mask & (DIRECT | PATHS | SWAP) == 0
        || c.cap == 0
        || !(1..=3).contains(&c.depth)
        || !(0..=32).contains(&c.slack)
    {
        return Err("invalid displace settings".into());
    }
    let seeds = unlock::collect(t, c.anchor, &mut unlock::Counts::default())?;
    let band = crate::walk::interval(c.anchor.cfg).map(|(a, b)| (t.mul[a].at, t.mul[b - 1].at + 1));
    let mut idx = Index::new(t, c);
    let mut pool = vec![];
    let mut seen = BTreeSet::new();
    for initial in seeds
        .into_iter()
        .filter(|v| filter.is_none_or(|id| v.ids.contains(&id)))
        .filter(|v| band.is_none_or(|(a, b)| v.bad.iter().any(|&(s, e, _)| e > a && s <= b)))
        .skip(skip)
        .take(limit)
    {
        n.seeds += 1;
        let mut layer = vec![Proposal::initial(t, &initial)];
        for _ in 0..c.depth {
            let mut next = vec![];
            for q in &layer {
                for child in offers(t, q, &mut idx, c, n) {
                    if seen.insert(child.changes.clone()) {
                        next.push(child)
                    }
                }
            }
            if next.is_empty() {
                break;
            }
            next.sort_unstable_by_key(|v| v.score());
            next.truncate(c.cap);
            pool.extend(next.iter().cloned());
            layer = next;
        }
    }
    Ok(pool)
}

pub fn sweep(
    t: &Trace<'_>,
    c: Options,
    filter: Option<usize>,
    skip: usize,
    limit: usize,
    jobs: usize,
) -> Result<(Vec<Hit>, Counts), String> {
    let mut n = Counts::default();
    let pool = collect(t, c, filter, skip, limit, &mut n)?;
    let run = |offset: usize| -> Result<_, String> {
        let mut tmp = t.p.clone();
        let mut own = Counts::default();
        let mut hits = vec![];
        for p in pool.iter().skip(offset).step_by(jobs.max(1)) {
            if let Some(h) = p.repair(t, &mut tmp, c.anchor, &mut own)? {
                hits.push(h)
            }
        }
        Ok((hits, own))
    };
    let mut hits = vec![];
    let mut add = |(list, x): (Vec<Hit>, Counts)| {
        hits.extend(list);
        n.tested += x.tested;
        n.solves += x.solves;
        n.work.add(x.work);
        for k in 0..3 {
            n.hits[k] += x.hits[k]
        }
    };
    if jobs <= 1 {
        add(run(0)?)
    } else {
        std::thread::scope(|s| {
            let workers = (0..jobs)
                .map(|k| s.spawn(move || run(k)))
                .collect::<Vec<_>>();
            for entry in workers {
                add(entry.join().unwrap()?)
            }
            Ok::<_, String>(())
        })?;
    }
    hits.sort_by_key(|h| (h.lo, h.hi, h.rank));
    Ok((hits, n))
}

pub(crate) fn reschedule(
    t: &Trace<'_>,
    projection: &mut impl Schedule,
    bad: Vec<Excess>,
    c: unlock::Options,
    key: u64,
    n: &mut Counts,
) -> Result<Option<Hit>, String> {
    let p = Proposal {
        changes: vec![],
        gain: 0,
        bad,
        depth: 0,
        key,
    };
    p.run(t, projection, c, n)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn all_reported_deficits_match_the_full_capacity_trace() {
        let p = sutro16::Program::parse(include_str!("../../../seeds/best_62036.ir")).unwrap();
        let t = Trace::new(&p).unwrap();
        let c = Options {
            anchor: unlock::Options {
                last: 7,
                delta: 3,
                hops: 3,
                mask: 3 | DIRECT | PATHS | SWAP,
                budget: 64,
                ..Default::default()
            },
            depth: 2,
            slack: 1,
            ..Default::default()
        };
        let pool = collect(&t, c, None, 0, 500, &mut Counts::default()).unwrap();
        for depth in [1, 2] {
            let mut found = 0;
            for q in pool.iter().filter(|v| v.depth == depth).take(16) {
                let mut free = t.free.clone();
                let mut gain = 0;
                let mut touched = 0u32;
                for &(id, z) in &q.changes {
                    let old = t.p.tiers[id];
                    let (s, e, w) = t.live[id];
                    touched |= 1 << z | 1 << old;
                    gain += (old as i32 - z as i32) * w as i32;
                    for row in &mut free[s..e] {
                        row[old] += 1;
                        row[z] -= 1
                    }
                }
                assert!(touched.count_ones() >= 3);
                assert_eq!(gain, q.gain);
                let mut actual = vec![];
                for z in 1..T {
                    let mut start = None;
                    for (i, row) in free.iter().enumerate() {
                        if row[z] < 0 {
                            start.get_or_insert(i);
                        } else if let Some(a) = start.take() {
                            actual.push((a, i, z));
                        }
                    }
                }
                actual.sort_unstable();
                assert_eq!(actual, q.bad);
                found += 1;
            }
            assert!(found >= 10);
        }
    }
}
