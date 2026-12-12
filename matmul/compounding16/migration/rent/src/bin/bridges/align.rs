//! Permute contracted indices across an entire line of equal-support
//! raw trees. Each row or column of the selected rectangle gets exactly
//! one copy of every old term. Supplying the other operands from any
//! admissible old alias can change the charge, even at fixed tiers and
//! fixed product positions.
#[path = "align_chain.rs"]
mod align_chain;
#[path = "align_lines.rs"]
mod align_lines;
#[path = "align_screen.rs"]
mod align_screen;
#[path = "align_sweep.rs"]
mod align_sweep;
#[path = "cut_prices.rs"]
mod cut_prices;
use super::{json, Code, Config, Index, Patch, Plan, Value, N};
use align_screen::Screen;
use cut_prices::{Prices, SCALE};
use std::collections::{BTreeMap, BTreeSet};
use sutro16::{Op, Program};

fn slot([a, b]: [usize; 2], z: usize) -> usize {
    if z == b {
        a
    } else {
        z
    }
}
const SIZE: usize = 16;
const INF: i64 = 1 << 50;
const UNIT: i64 = 1 << 20;
type Fees = [[i64; SIZE]; SIZE];

/// Minimum cost square assignment. Missing edges cost INF. The identity
/// matching is required to be available, so every augmenting path exists.
fn match_rows(cost: &Fees, n: usize) -> [usize; SIZE] {
    let mut left = [0; SIZE + 1];
    let mut right = [0; SIZE + 1];
    let mut owner = [0; SIZE + 1];
    let mut via = [0; SIZE + 1];
    for start in 1..=n {
        owner[0] = start;
        let mut slack = [INF; SIZE + 1];
        let mut seen = [false; SIZE + 1];
        let mut slot = 0;
        loop {
            let from = owner[slot];
            seen[slot] = true;
            let mut gap = INF;
            let mut next = 0;
            for k in 1..=n {
                if seen[k] {
                    continue;
                }
                let fee = cost[from - 1][k - 1] - left[from] - right[k];
                if fee < slack[k] {
                    slack[k] = fee;
                    via[k] = slot;
                }
                if slack[k] < gap {
                    gap = slack[k];
                    next = k;
                }
            }
            assert!(gap < INF / 2);
            for k in 0..=n {
                if seen[k] {
                    left[owner[k]] += gap;
                    right[k] -= gap;
                } else {
                    slack[k] -= gap;
                }
            }
            slot = next;
            if owner[slot] == 0 {
                break;
            }
        }
        while slot != 0 {
            let prev = via[slot];
            owner[slot] = owner[prev];
            slot = prev;
        }
    }
    let mut map = [0; SIZE];
    for k in 1..=n {
        map[owner[k] - 1] = k - 1;
    }
    map
}
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
struct Port {
    /// Position of one operand of the other axis, and its original source.
    at: usize,
    src: usize,
}
#[derive(Debug)]
struct Site {
    at: usize,
    k: usize,
    ports: Vec<Port>,
}
impl Site {
    fn cost(&self, p: &Program) -> usize {
        self.ports.iter().map(|x| p.tiers[x.src]).sum()
    }
}
type Group = (usize, usize, u16);

/// A site's mask identifies its exact set of output lines. Multiple
/// unary copies above the same branch would generate duplicate sites.
fn sites(t: &Index<'_>, c: &Config) -> BTreeMap<Group, Vec<Site>> {
    let p = t.p;
    let mut uses = vec![Vec::<Port>::new(); p.tiers.len()];
    let mut groups = BTreeMap::<Group, Vec<Site>>::new();
    for (at, o) in p.ops.iter().enumerate().rev() {
        match o.code {
            Code::Mul => {
                uses[o.a].push(Port { at, src: o.b });
                uses[o.b].push(Port { at, src: o.a });
            }
            Code::Copy if t.tags[o.a] >> 31 != 0 => {
                let mut leaves = std::mem::take(&mut uses[N + at]);
                uses[o.a].extend_from_slice(&leaves);
                let name = t.tags[o.a] as usize % N;
                let (axis, line, k) = if name < 256 {
                    (1, name / 16, name % 16)
                } else {
                    (2, name % 16, name / 16 % 16)
                };
                if axis & c.axis == 0
                    || leaves.len() < c.align
                    || t.lives[N + at].2 == 1 && leaves.len() > 1
                    || !(c.low..c.high).contains(&t.rank[at])
                {
                    continue;
                }
                let port = |x: &Port| {
                    let term = t.tags[N + x.at] as usize >> 16;
                    if axis == 1 {
                        term % 16
                    } else {
                        term / 16
                    }
                };
                leaves.sort_unstable_by_key(&port);
                let mask = leaves.iter().fold(0u16, |m, x| m | 1 << port(x));
                debug_assert_eq!(mask.count_ones() as usize, leaves.len());
                let group = groups.entry((axis, line, mask)).or_default();
                if group.iter().any(|s| s.k == k) {
                    continue;
                }
                leaves.push(Port { at, src: o.a });
                group.push(Site {
                    at,
                    k,
                    ports: leaves,
                });
            }
            _ => {}
        }
    }
    groups.retain(|_, g| g.len() > 1);
    groups
}

pub(super) fn scramble(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e3779b97f4a7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}
#[derive(Default)]
struct Counts {
    groups: usize,
    slots: usize,
    tried: usize,
    eligible: usize,
    shifted: usize,
    saving: usize,
    failed: usize,
    rounds: usize,
    closed: usize,
    unresolved: usize,
    max_bound: i64,
    assignments: usize,
    recovered: usize,
}
#[derive(Clone, Copy)]
struct Edge {
    fee: usize,
    rent: i64,
    late: bool,
    inputs: [usize; SIZE + 1],
}

struct Run<'a, 'b> {
    t: &'a Index<'b>,
    c: &'a Config,
    aliases: Vec<Vec<usize>>,
    prior: Vec<usize>,
    screen: Screen,
    dual: Option<crate::pricing::Prices>,
    counts: Counts,
    best: Option<Patch>,
    best_move: Value,
    target: i32,
    tie: u64,
}
impl Run<'_, '_> {
    /// The donor contributes one read per raw identity. It is the only
    /// read of that identity that changes in a group. If an alias has
    /// no other read, retain it. No moved tree can supply its new root.
    fn pick(
        &self,
        src: Port,
        at: usize,
        limit: usize,
        prices: &Prices,
        same: bool,
    ) -> Option<(usize, i64)> {
        let t = self.t;
        let old = src.src;
        let name = t.tags[old] as usize % N;
        let extension = if self.c.align_mode & 16 != 0 && limit == usize::MAX {
            0
        } else {
            self.c.align_gap
        };
        let active = |&v: &usize| {
            let (lo, hi, _) = t.lives[v];
            v < limit
                && lo <= at
                && at < hi + extension
                && self
                    .screen
                    .permits(slot(self.c.align_pool, t.p.tiers[v]), hi, at)
        };
        let fee = |v: usize| {
            prices.price(t, &self.prior, src, at, v)
                + self.dual.as_ref().map_or(0, |r| {
                    SCALE * cut_prices::charge(t, &self.prior, src, at, v, r)
                })
        };
        if self.c.align_mode & 1 != 0 || t.lives[old].2 == 1 || same && self.c.align_mode & 8 != 0 {
            return active(&old).then(|| (old, fee(old)));
        }
        self.aliases[name]
            .iter()
            .copied()
            .filter(active)
            .map(|v| (v, fee(v)))
            .min_by_key(|&(v, r)| {
                (
                    t.p.tiers[v] as i64 * SCALE + r,
                    t.lives[v].1 <= at,
                    v != old,
                    v,
                )
            })
    }
    fn edge(&self, to: &Site, from: &Site, prices: &Prices) -> Option<Edge> {
        if self.c.align_mode & 2 != 0 && to.k != from.k {
            return None;
        }
        let mut e = Edge {
            fee: 0,
            rent: 0,
            late: false,
            inputs: [0; SIZE + 1],
        };
        for (i, (dst, src)) in to.ports.iter().zip(&from.ports).enumerate() {
            let cap = if dst.at == to.at {
                N + from.at
            } else {
                usize::MAX
            };
            let (v, r) = self.pick(*src, dst.at, cap, prices, to.k == from.k)?;
            e.fee += self.t.p.tiers[v];
            e.rent += r;
            e.late |= self.t.lives[v].1 <= dst.at;
            e.inputs[i] = v;
        }
        Some(e)
    }
    fn group(&mut self, key: Group, sites: &[Site]) -> Result<(), String> {
        let n = sites.len();
        self.counts.groups += 1;
        if self.c.align_prune > 0 {
            self.screen(sites);
        }
        self.counts.slots += n;
        let mut fees = [[INF; SIZE]; SIZE];
        let mut edges = vec![[None; SIZE]; n];
        let seed = self.c.stream.seed as u64;
        let mut prices = Prices::new(self.c.align_pool);
        let base = (sites.iter().map(|s| s.cost(self.t.p)).sum::<usize>() as i64
            + self.dual.as_ref().map_or(0, |d| i64::from(d.gap)))
            * SCALE;
        let mut bound = i64::MAX;
        for iteration in 0..=self.c.align_cuts {
            self.counts.rounds += 1;
            for (i, dst) in sites.iter().enumerate() {
                for (j, src) in sites.iter().enumerate() {
                    if self.screen.allowed[i] >> j & 1 == 0
                        || iteration != 0 && edges[i][j].is_none()
                    {
                        continue;
                    }
                    self.counts.tried += 1;
                    if let Some(e) = self.edge(dst, src, &prices) {
                        self.counts.eligible += 1;
                        let jitter =
                            scramble(seed ^ ((dst.at as u64) << 32) ^ (src.at as u64)) % 1024;
                        let tie = if self.c.align_mode & 4 != 0 {
                            i == j
                        } else {
                            i != j
                        };
                        fees[i][j] = (e.fee as i64 * SCALE + e.rent) * UNIT
                            + (i64::from(tie) << 12)
                            + jitter as i64;
                        edges[i][j] = Some(e);
                    }
                }
            }
            let order = match_rows(&fees, n);
            if self.c.align_cuts == 0 {
                return self.install(key, sites, &order, &edges, i64::MAX);
            }
            let priced = (0..n)
                .map(|i| fees[i][order[i]].div_euclid(UNIT))
                .sum::<i64>();
            let upper = base + prices.budget - priced;
            if upper < 0 {
                return Err("identity label assignment unexpectedly excluded".into());
            }
            bound = bound.min(upper / SCALE);
            if bound == 0 && !self.c.neutral {
                break;
            }
            if !prices.raise(self.t, &self.prior, sites, &order, &edges, iteration) {
                let failures = self.counts.failed;
                self.install(key, sites, &order, &edges, bound)?;
                if self.counts.failed != failures {
                    return Err("capacity delta disagrees with final slot check".into());
                }
                break;
            }
        }
        self.counts.closed += usize::from(bound == 0);
        self.counts.unresolved += usize::from(bound > 0);
        self.counts.max_bound = self.counts.max_bound.max(bound);
        Ok(())
    }
    fn install(
        &mut self,
        key: Group,
        sites: &[Site],
        order: &[usize; SIZE],
        edges: &[[Option<Edge>; SIZE]],
        bound: i64,
    ) -> Result<(), String> {
        let seed = self.c.stream.seed as u64;
        let mut charge = 0;
        let mut late = false;
        let mut delta = vec![];
        let mut perm = vec![];
        for (i, dst) in sites.iter().enumerate() {
            let j = order[i];
            let e = edges[i][j].as_ref().ok_or("forbidden contracted match")?;
            if i != j {
                perm.push([dst.at, dst.k, sites[j].k]);
            }
            charge += dst.cost(self.t.p) as i32 - e.fee as i32;
            late |= e.late;
            for (u, &v) in dst.ports.iter().zip(&e.inputs) {
                if u.src != v {
                    delta.push([u.at, u.src, v]);
                }
            }
        }
        if delta.is_empty() {
            return Ok(());
        }
        self.counts.shifted += 1;
        self.counts.saving += usize::from(charge > 0);
        let tie = scramble(seed ^ sites[0].at as u64);
        if bound < i64::from(self.target)
            || self.dual.is_none()
                && (charge < self.target || charge == self.target && tie < self.tie)
        {
            return Ok(());
        }
        let t = self.t;
        let lo = delta.iter().map(|d| d[0]).min().unwrap();
        let hi = delta.iter().map(|d| d[0]).max().unwrap() + 1;
        let mut ops = t.p.ops[lo..hi].to_vec();
        for &[at, x, y] in &delta {
            let o = &mut ops[at - lo];
            if o.code == Code::Copy {
                debug_assert_eq!(o.a, x);
                *o = Op {
                    code: Code::Copy,
                    a: y,
                    b: y,
                };
            } else if o.a == x {
                o.a = y;
            } else {
                debug_assert_eq!(o.b, x);
                o.b = y;
            }
        }
        let on_site = sites
            .iter()
            .filter(|x| x.ports.iter().any(|r| delta.iter().any(|d| d[0] == r.at)))
            .min_by_key(|x| x.at)
            .unwrap();
        let products = || {
            delta
                .iter()
                .map(|d| d[0])
                .filter(|&i| t.p.ops[i].code == Code::Mul)
        };
        let first = products().min().unwrap_or(on_site.ports[0].at);
        let last = products().max().unwrap_or(first);
        let plan = Plan {
            left: t.chain(first, 0),
            right: t.chain(last, 0),
            extra: None,
            double: None,
            source: t.p.ops[on_site.at].a,
            plain: true,
            rotate: false,
            closed: true,
            split: 148 + key.0,
            gap: on_site.at,
            invert: false,
            offset: 0,
        };
        let mut patch = Patch {
            plan,
            lo,
            hi,
            order: (lo..hi).collect(),
            ops,
            tiers: t.p.tiers[N + lo..N + hi].to_vec(),
            saving: charge,
            remote: 0,
            flips: vec![],
            balanced: vec![],
        };
        let nominal = charge;
        if let Some(dual) = &self.dual {
            let [a, b] = self.c.align_pool;
            let mut q = patch.draft(t.p);
            self.counts.assignments += 1;
            if self.c.loan.reflow > 0 {
                dual.recover(&mut q, &[], 0, 0, false)?;
            } else {
                crate::assign::assign(&mut q, a, b, 0, 0)?;
            }
            charge = t.p.score() as i32 - q.score() as i32;
            if i64::from(charge) > bound {
                return Err("contracted dual understates a recovered saving".into());
            }
            if charge < self.target || charge == self.target && tie < self.tie {
                return Ok(());
            }
            self.counts.recovered += 1;
            patch.saving = charge;
            patch.balanced = q
                .tiers
                .iter()
                .enumerate()
                .filter_map(|(i, &z)| (t.p.tiers[i] != z).then_some((i, z)))
                .collect();
        }
        if late && patch.draft(t.p).addresses().is_err() {
            self.counts.failed += 1;
            return Ok(());
        }
        self.tie = tie;
        self.target = charge;
        self.best_move = json!({"align":key,"cuts":[lo,hi],"rank":[t.rank[first]+1,t.rank[last]+1],"raw":t.tags[plan.source] as usize%N,"saving":charge,"permutation":perm,"changed":delta.len(),"late":late});
        if self.dual.is_some() {
            self.best_move["recovery"] = json!({"nominal":nominal,"upper":bound,"tiers":self.c.align_pool,"changed":patch.balanced.len()});
        }
        self.best = Some(patch);
        Ok(())
    }
}
pub(super) fn search(p: &Program, c: &Config) -> Result<(Option<Patch>, Value), String> {
    if c.align_sweep > 0 {
        return align_sweep::run(p, c);
    }
    if c.align_lines > 0 {
        return align_lines::run(p, c);
    }
    if c.align_chain > 0 {
        return align_chain::run(p, c);
    }
    excluding(p, c, &BTreeSet::new())
}
fn excluding(
    p: &Program,
    c: &Config,
    used: &BTreeSet<Group>,
) -> Result<(Option<Patch>, Value), String> {
    let mut t = Index::new(p)?;
    let [a, b] = c.align_pool;
    let dual = if a > 0 {
        for free in &mut t.free {
            free[a] += free[b];
        }
        Some(crate::pricing::Prices::select(p, a, b, c.loan.smooth))
    } else {
        None
    };
    let mut aliases = vec![vec![]; N];
    for (v, &tag) in t.tags.iter().enumerate() {
        if tag >> 31 != 0 {
            aliases[tag as usize % N].push(v);
        }
    }
    let mut run = Run {
        t: &t,
        c,
        aliases,
        prior: cut_prices::previous(&t),
        screen: Screen::new(&t, c.align_prune > 0),
        dual,
        counts: Counts::default(),
        best: None,
        best_move: Value::Null,
        target: i32::from(!c.neutral),
        tie: 0,
    };
    for (key, group) in sites(&t, c) {
        if !used.contains(&key) {
            run.group(key, &group)?;
        }
    }
    let n = run.counts;
    let mut stats = json!({"pairs":n.groups,"slots":n.slots,"tried":n.tried,"eligible":n.eligible,"shifted":n.shifted,"saving":n.saving,"failed":n.failed,"move":run.best_move});
    if c.align_cuts > 0 {
        stats["cuts"] = json!({"rounds":n.rounds,"closed":n.closed,"unresolved":n.unresolved,"max_possible":n.max_bound});
    }
    if let Some(dual) = run.dual {
        if c.loan.smooth > 0 {
            stats["smooth"] = json!([c.loan.smooth, dual.origin, dual.profile()]);
            if c.loan.smooth >= 7 {
                stats["smooth_steps"] = json!(dual.cuts);
            }
        }
        stats["pool"] = json!({"tiers":c.align_pool,"gap":dual.gap,"assignments":n.assignments,"recovered":n.recovered});
    }
    Ok((run.best, stats))
}

/// Construct a short neutral prefix without perturbing the walk's RNG.
/// Each pass changes one support group and excludes it from later passes.
pub(super) fn prepare(p: &Program, c: &Config, seed: u64) -> Result<(Program, Vec<Value>), String> {
    if c.align_sweep > 0 {
        return align_sweep::prepare(p, c, seed);
    }
    if c.align_lines > 0 {
        return align_lines::prepare(p, c, seed);
    }
    let mut study = c.clone();
    study.neutral = true;
    let mut q = p.clone();
    let mut plan = vec![];
    let mut used = BTreeSet::new();
    let pools = [
        [1, 2],
        [3, 4],
        [2, 3],
        [4, 5],
        [1, 3],
        [2, 4],
        [5, 6],
        [3, 5],
    ];
    let offset = scramble(seed) as usize % pools.len();
    for pass in 0..c.align_stage {
        if c.align_pool == [0, 0] {
            study.align_pool = pools[(pass + offset) % pools.len()];
        }
        study.stream.seed = scramble(seed ^ pass as u64) as usize;
        let (patch, mut stats) = excluding(&q, &study, &used)?;
        if let Some(patch) = patch {
            let code: Group = serde_json::from_value(stats["move"]["align"].clone())
                .map_err(|e| e.to_string())?;
            if !used.insert(code) {
                return Err("duplicate contracted stage".into());
            }
            q = patch.apply(&q)?;
            stats["move"]["pass"] = json!(pass + 1);
            plan.push(stats["move"].take());
            if patch.saving > 0 {
                break;
            }
        } else if c.align_pool != [0, 0] {
            break;
        }
    }
    Ok((q, plan))
}

#[cfg(test)]
#[path = "align_checks.rs"]
mod align_checks;

#[cfg(test)]
mod tests {
    use super::*;
    fn brute(cost: &Fees, n: usize, i: usize, seen: u32) -> i64 {
        if i == n {
            return 0;
        }
        (0..n)
            .filter(|j| seen >> j & 1 == 0 && cost[i][*j] != INF)
            .map(|j| cost[i][j] + brute(cost, n, i + 1, seen | 1 << j))
            .min()
            .unwrap_or(INF)
    }
    #[test]
    fn assignment_matches_enumeration() {
        for seed in 0..100u64 {
            let mut cost = [[INF; SIZE]; SIZE];
            let n = (seed % 7) as usize + 1;
            for (i, row) in cost.iter_mut().enumerate().take(n) {
                for (j, fee) in row.iter_mut().enumerate().take(n) {
                    let x = scramble(seed * 100 + i as u64 * 10 + j as u64);
                    if i == j || !x.is_multiple_of(4) {
                        *fee = (x % 500) as i64;
                    }
                }
            }
            let map = match_rows(&cost, n);
            let sum = (0..n).map(|i| cost[i][map[i]]).sum::<i64>();
            assert_eq!(sum, brute(&cost, n, 0, 0));
        }
    }
    #[test]
    fn whole_line_swaps_preserve_products_and_storage() {
        let p = Program::parse(include_str!("../../../../../seeds/best_62036.ir")).unwrap();
        let c = Config {
            axis: 3,
            align: 2,
            align_mode: 4,
            neutral: true,
            ..Config::default()
        };
        let (patch, stats) = search(&p, &c).unwrap();
        assert!(stats["shifted"].as_u64().unwrap() > 0);
        let q = patch.unwrap().apply(&p).unwrap();
        assert_eq!(q.tiers, p.tiers);
        assert!(q.verify().unwrap() <= p.score());
    }
}
