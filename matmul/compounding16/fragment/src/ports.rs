//! Price a local write together with all cuts through its exterior
//! consumer. At the right boundary all carried sums are already live.
//! Number the slots of one tier in order of decreasing availability.
//! Slot k survives until the first exterior cut with fewer than k free
//! addresses after removing the incumbent sums. An assignment to these
//! slots is feasible exactly when every sum fits its slot's deadline.
//!
//! The remaining matching cost is inexpensive. Process latest retirements
//! first and give each one the cheapest compatible free slot. An exchange
//! with a shorter occupant of that slot cannot raise the total.
use crate::{
    bits, solve, splice::RangeMin, transfer::Hit, Config, Fragment, Mask, State, Stats, Trace, M, T,
};
use serde_json::{json, Value};
mod incoming;
pub mod releases;
pub use incoming::Incoming;

pub struct Index(RangeMin);

#[derive(Clone)]
pub(crate) struct Plan {
    order: Vec<usize>,
    allowed: [Mask; M],
    tier: [u8; M],
    full: Mask,
    minimum: i32,
    target: Option<usize>,
    potential: i32,
}
impl Plan {
    fn price(&self, remaining: Mask, mut available: Mask) -> Option<i32> {
        let mut total = 0;
        for &g in &self.order {
            if remaining & (1 << g) == 0 {
                continue;
            }
            let slots = self.allowed[g] & available;
            if slots == 0 {
                return None;
            }
            let v = slots.trailing_zeros() as usize;
            total += self.tier[v] as i32;
            available ^= 1 << v;
        }
        Some(total)
    }
    pub(crate) fn slots(&self) -> Mask {
        self.full
    }
    pub(crate) fn includes(&self, g: usize) -> bool {
        self.allowed[g] != 0
    }
    pub(crate) fn priority(&self, i: usize, z: u8) -> u8 {
        if self.target == Some(i) {
            return 0;
        }
        if self.includes(i) && self.tier[self.allowed[i].trailing_zeros() as usize] < z {
            1
        } else {
            2
        }
    }
    pub(crate) fn choices(
        &self,
        f: &Fragment,
        k: &State,
        write: usize,
        mut take: impl FnMut(u8, Mask, i32),
    ) {
        let mut pending = 0;
        for (i, g) in f.groups.iter().enumerate() {
            if i != write
                && (g.jobs & k.todo != 0 || k.tails & (1 << i) != 0 || k.parts[g.start] != 0)
            {
                pending |= 1 << i;
            }
        }
        let Some(now) = self.price(pending | (1 << write), k.pool) else {
            return;
        };
        let mut used = 0u32;
        let mut slots = self.allowed[write] & k.pool;
        while slots != 0 {
            let at = slots.trailing_zeros() as usize;
            slots &= slots - 1;
            let z = self.tier[at];
            // Within a tier, use the earliest permissible deadline.
            if used & (1 << z) != 0 {
                continue;
            }
            used |= 1 << z;
            let next = k.pool ^ (1 << at);
            if let Some(after) = self.price(pending, next) {
                let extra = z as i32 + after - now;
                debug_assert!(extra >= 0);
                take(z, next, extra);
            }
        }
    }
}

impl Index {
    pub fn new(t: &Trace<'_>) -> Self {
        Self(RangeMin::new(t.free.clone()))
    }

    pub(crate) fn available(&self, lo: usize, hi: usize, z: usize) -> i8 {
        self.0.min(lo, hi, z)
    }

    /// Attach exterior choices for the given incumbent live ranges.
    /// The index and slice have to describe the same program.
    pub(crate) fn attach(&self, t: &Trace<'_>, f: &mut Fragment, extra: usize) -> Option<()> {
        let end = |i: usize| t.live[f.groups[i].end].1;
        let mut order = (0..f.groups.len())
            .filter(|&i| end(i) > f.hi)
            .collect::<Vec<_>>();
        let n = order.len();
        if n == 0 || n > M {
            return None;
        }
        let mut held = [0usize; T];
        let mut old = 0;
        for &idx in &order {
            let g = &f.groups[idx];
            held[g.tier as usize] += 1;
            old += g.tier as i32;
        }
        order.sort_unstable_by_key(|&i| (std::cmp::Reverse(end(i)), i));
        let mut deadlines = [[0u16; M]; T];
        let mut prior = f.hi;
        let mut capacity = [n; T];
        for &i in order.iter().rev() {
            let stop = end(i);
            if prior < stop {
                for z in 1..T {
                    let free = self.0.min(prior, stop, z) as usize;
                    capacity[z] = capacity[z].min(free + held[z]);
                    deadlines[z][..capacity[z]].fill(stop.try_into().ok()?);
                }
                prior = stop;
            }
            held[f.groups[i].tier as usize] -= 1;
        }
        let mut slots = vec![];
        for (z, row) in deadlines.iter().enumerate().skip(1) {
            for &d in row.iter().rev() {
                if d != 0 {
                    slots.push((z as u8, d as usize));
                }
            }
        }
        let mut cheap = vec![false; slots.len()];
        let mut original = cheap.clone();
        let mut minimum = 0;
        for &i in &order {
            let e = end(i);
            let j = slots
                .iter()
                .enumerate()
                .position(|(j, &(_, d))| !cheap[j] && d >= e)?;
            cheap[j] = true;
            minimum += slots[j].0 as i32;
            let z = f.groups[i].tier;
            let j = slots
                .iter()
                .enumerate()
                .position(|(j, &(p, d))| !original[j] && p == z && d >= e)?;
            original[j] = true;
        }
        let mut left = extra.min(M - n);
        for keep_old in [true, false] {
            for (i, v) in cheap.iter_mut().enumerate() {
                if left != 0 && !*v && (!keep_old || original[i]) {
                    left -= 1;
                    *v = true;
                }
            }
        }
        let mut allowed = [0; M];
        let mut tier = [0; M];
        let mut m = 0;
        for ((z, d), include) in slots.into_iter().zip(cheap) {
            if !include {
                continue;
            }
            tier[m] = z;
            for &i in &order {
                if end(i) <= d {
                    allowed[i] |= 1 << m
                }
            }
            m += 1;
        }
        let plan = Plan {
            order,
            allowed,
            tier,
            full: bits(m),
            minimum,
            potential: old - minimum,
            target: None,
        };
        debug_assert_eq!(plan.price(u32::MAX, plan.full), Some(plan.minimum));
        f.base += minimum - old;
        f.destinations = Some(Box::new(plan));
        Some(())
    }

    /// The caller can apply a returned patch in isolation. If combining
    /// edits, use the packed sweep or check extended lifetimes explicitly.
    pub fn extract(
        &self,
        t: &Trace<'_>,
        a: usize,
        b: usize,
        mode: usize,
        alternatives: usize,
    ) -> Option<Fragment> {
        let mut f = t.extract_with(a, b, mode)?;
        self.attach(t, &mut f, alternatives)?;
        Some(f)
    }
}

#[derive(Clone, Copy)]
pub struct Options {
    pub width: usize,
    pub incoming: Incoming,
    pub gap: usize,
    pub right: usize,
    pub mask: usize,
    pub discounted: bool,
    pub alternatives: usize,
    pub cfg: Config,
}
impl Default for Options {
    fn default() -> Self {
        Self {
            width: 5,
            incoming: Incoming::default(),
            gap: 0,
            right: 5,
            mask: 3,
            discounted: false,
            alternatives: 2,
            cfg: Config::default(),
        }
    }
}

#[derive(Default)]
pub struct Counts {
    pub windows: usize,
    pub plans: usize,
    pub nodes: usize,
    pub solves: usize,
    pub discounted: usize,
    pub hits: usize,
    pub moved: usize,
    pub work: Stats,
}
impl Counts {
    pub fn json(&self) -> Value {
        json!({"windows":self.windows,"discounted":self.discounted,"plans":self.plans,"nodes":self.nodes,"solves":self.solves,"hits":self.hits,"moved":self.moved,"expanded":self.work.expanded,"generated":self.work.generated,"limited_layers":self.work.limited,"completed":self.work.completed})
    }
}

pub fn search_one(
    t: &Trace<'_>,
    idx: &Index,
    start: usize,
    c: Options,
    counts: &mut Counts,
) -> Result<Option<Hit>, String> {
    let f = if c.gap == 0 {
        idx.extract(
            t,
            start,
            start.saturating_add(c.width),
            c.cfg.mode,
            c.alternatives,
        )
    } else {
        t.disjoint(start, c.width, c.gap, c.right, c.mask, c.cfg.mode)
            .and_then(|mut f| {
                idx.attach(t, &mut f, c.alternatives)?;
                Some(f)
            })
    };
    let Some(f) = f else { return Ok(None) };
    solve_one(t, idx, f, start, c, counts)
}

fn solve_one(
    t: &Trace<'_>,
    idx: &Index,
    f: Fragment,
    start: usize,
    c: Options,
    counts: &mut Counts,
) -> Result<Option<Hit>, String> {
    let potential = f.destinations.as_ref().unwrap().potential;
    counts.windows += 1;
    counts.discounted += usize::from(potential > 0);
    if c.discounted && potential <= 0 {
        return Ok(None);
    }
    if c.incoming.choices != 0 {
        return incoming::search(t, idx, f, start, c, counts);
    }
    solve_named(t, f, start, c, counts, vec![])
}

fn solve_named(
    t: &Trace<'_>,
    f: Fragment,
    start: usize,
    c: Options,
    counts: &mut Counts,
    changes: Vec<(usize, usize)>,
) -> Result<Option<Hit>, String> {
    let potential = f.destinations.as_ref().unwrap().potential;
    counts.solves += 1;
    let (patch, stats) = solve(&f, c.cfg)?;
    counts.work.add(stats);
    let Some(mut p) = patch else { return Ok(None) };
    let lo = changes
        .iter()
        .map(|&(v, _)| t.live[v].0.saturating_sub(1))
        .min()
        .unwrap_or(p.lo);
    p.incoming = changes;
    let shift = p.outgoing(t);
    let mut hi = p.hi;
    let mut delta = [0i32; T];
    for &(_, old, z, end) in &shift {
        delta[old] += 1;
        delta[z] -= 1;
        if end <= t.p.ops.len() {
            hi = hi.max(end)
        }
    }
    if hi != p.hi || delta.iter().any(|&v| v != 0) {
        hi = hi.max(shift.iter().map(|&(_, _, _, e)| e).max().unwrap());
    }
    counts.hits += 1;
    counts.moved += usize::from(!shift.is_empty());
    let mut details = json!({"start":start,"window":[p.lo,p.hi],"ports":shift,"potential":potential,"gain":p.gain,"until":hi,"expanded":stats.expanded,"limited":stats.limited});
    if !p.incoming.is_empty() {
        details["incoming"] = json!(p
            .incoming
            .iter()
            .map(|&(v, z)| (v, t.p.tiers[v], z))
            .collect::<Vec<_>>());
        details["since"] = json!(lo);
    }
    if let Some(gap) = f.fixed_region() {
        details["frozen"] = json!(gap);
        details["recolored"] = json!(p.recolored);
    }
    let rank = (c.cfg.seed ^ start as u64).wrapping_mul(0x9e3779b97f4a7c15);
    Ok(Some(Hit {
        lo,
        hi,
        gain: p.gain,
        rank,
        edits: vec![p],
        details,
    }))
}

pub fn sweep(
    t: &Trace<'_>,
    c: Options,
    starts: &[usize],
    jobs: usize,
) -> Result<(Vec<Hit>, Counts), String> {
    let idx = Index::new(t);
    scan(jobs, |offset, own, out| {
        for &start in starts.iter().skip(offset).step_by(jobs.max(1)) {
            if let Some(q) = search_one(t, &idx, start, c, own)? {
                out.push(q)
            }
        }
        Ok(())
    })
}

fn scan(
    jobs: usize,
    work: impl Fn(usize, &mut Counts, &mut Vec<Hit>) -> Result<(), String> + Sync,
) -> Result<(Vec<Hit>, Counts), String> {
    let mut counts = Counts::default();
    let mut hits = vec![];
    let run = |offset: usize| -> Result<_, String> {
        let mut own = Counts::default();
        let mut list = vec![];
        work(offset, &mut own, &mut list)?;
        Ok((list, own))
    };
    if jobs <= 1 {
        return run(0);
    }
    std::thread::scope(|s| {
        let workers = (0..jobs)
            .map(|offset| s.spawn(move || run(offset)))
            .collect::<Vec<_>>();
        for entry in workers {
            let (own, c) = entry.join().unwrap()?;
            hits.extend(own);
            counts.work.add(c.work);
            counts.nodes += c.nodes;
            counts.plans += c.plans;
            counts.solves += c.solves;
            counts.windows += c.windows;
            counts.discounted += c.discounted;
            counts.hits += c.hits;
            counts.moved += c.moved;
        }
        Ok::<_, String>(())
    })?;
    hits.sort_by_key(|h| h.lo);
    Ok((hits, counts))
}
