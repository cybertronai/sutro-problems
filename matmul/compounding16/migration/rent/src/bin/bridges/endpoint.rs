//! Compare the very same row and column permutations with fixed
//! exterior tiers and with candidate-specific disjoint pair assignments.
//! Coverage and fingerprints depend only on the proposed graph.
use super::{colour::Pool, json, pricing::Prices, Code, Index, Patch, Value, N, Z};
use std::collections::BTreeMap;
use sutro16::flow::pooled::assign;

#[derive(Clone, Copy)]
pub struct Params {
    pub tries: Option<usize>,
    pub pairs: usize,
    pub radius: usize,
    pub limit: usize,
    pub debt: usize,
    pub variants: usize,
    pub ration: usize,
    pub neutral: bool,
}
impl Default for Params {
    fn default() -> Self {
        Self {
            tries: None,
            pairs: 2,
            radius: 3,
            limit: 64,
            debt: 0,
            variants: 0,
            ration: 0,
            neutral: false,
        }
    }
}
impl Params {
    pub fn valid(self) -> bool {
        self.tries.is_none_or(|n| n <= 256)
            && (1..=4).contains(&self.pairs)
            && (1..Z).contains(&self.radius)
            && self.limit > 0
            && self.debt <= 12
            && self.variants <= 128
            && self.ration <= 4096
    }
}
#[derive(Default)]
pub struct Search {
    pub smooth: usize,
    pub reflow: usize,
    pub cfg: Params,
    pub nodes: usize,
    prices: BTreeMap<(usize, usize), Prices>,
    shapes: usize,
    hash: u64,
    fixed: usize,
    joint: usize,
    new: usize,
    blocked: usize,
    tried: usize,
    placed: usize,
    screened: usize,
    attempted: usize,
    calls: usize,
    extra: [usize; 3],
    best: Option<(i32, Vec<(usize, usize)>)>,
}
#[derive(Default)]
struct Profile {
    scarce: [u64; Z],
    released: [u64; Z],
    spare: [u64; Z],
    deficit: [u64; Z],
    must: u32,
    weight: [i32; Z],
}
impl Profile {
    fn change(&mut self, z: usize, a: usize, b: usize) {
        let range = |s: usize, e: usize| (u64::MAX >> (64 - (e - s))) << s;
        if a < b {
            self.scarce[z] |= range(a, b)
        }
        if a > b {
            self.released[z] |= range(b, a)
        }
    }
    fn new(t: &Index<'_>, q: &Patch, last: &[(usize, usize)], pool: &Pool) -> Self {
        let mut r = Self::default();
        for (z, line) in pool.differences().iter().enumerate().skip(1) {
            let mut value = 0;
            for (j, &d) in line[..q.order.len()].iter().enumerate() {
                value += d;
                if value > 0 {
                    r.spare[z] |= 1u64 << j
                }
                if value < 0 {
                    r.deficit[z] |= 1u64 << j;
                    r.must |= 1u32 << z
                }
            }
        }
        let p = t.p;
        // Align the old releases and births across the inserted raw alias.
        let inserted = q
            .order
            .iter()
            .position(|&i| i >= q.hi)
            .unwrap_or(usize::MAX);
        let map = |j| j + usize::from(j >= inserted);
        for (j, &i) in q.order.iter().enumerate() {
            let v = N + i;
            if i < q.hi && t.lives[v].1 > q.hi {
                r.change(p.tiers[v], j, map(i - q.lo));
            }
            let o = q.ops[j];
            for v in [o.a, o.b]
                .into_iter()
                .take(if o.code == Code::Copy { 1 } else { 2 })
            {
                if v >= N + q.lo {
                    continue;
                }
                let z = p.tiers[v];
                if t.lives[v].1 <= q.hi && last[v].1 == j {
                    r.change(z, map(t.lives[v].1 - q.lo - 1), j);
                }
                r.weight[z] += 1;
            }
        }
        for o in &p.ops[q.lo..q.hi] {
            for v in [o.a, o.b]
                .into_iter()
                .take(if o.code == Code::Copy { 1 } else { 2 })
            {
                if v < N + q.lo {
                    r.weight[p.tiers[v]] -= 1;
                }
            }
        }
        r
    }
}
type Group = Vec<(usize, usize)>;
impl Profile {
    fn groups(&self, cfg: Params) -> Vec<Group> {
        let limit = cfg.tries.unwrap_or(0);
        if limit == 0 || self.must.count_ones() > cfg.pairs as u32 * 2 {
            return vec![];
        }
        let mut edges = Vec::new();
        let count = |x: u64| x.count_ones() as i32;
        for z in 1..Z {
            for w in z + 1..(z + 1 + cfg.radius).min(Z) {
                if self.deficit[z] & !self.spare[w] != 0 || self.deficit[w] & !self.spare[z] != 0 {
                    continue;
                }
                let cover =
                    count(self.scarce[z] & self.spare[w]) + count(self.scarce[w] & self.spare[z]);
                let moves = count(self.scarce[z] & self.released[w])
                    + count(self.scarce[w] & self.released[z]);
                let affected = (self.weight[w] - self.weight[z]).abs()
                    + count(self.scarce[z] | self.scarce[w]);
                let priority =
                    cover * 12 + moves * 8 + affected + 2 * (10 - z as i32).max(0) - (w - z) as i32;
                let mask = (1u32 << z) | (1u32 << w);
                if priority > 0 || mask & self.must != 0 {
                    edges.push((priority, mask, (z, w)));
                }
            }
        }
        edges.sort_unstable_by_key(|&(priority, mask, pair)| {
            (
                std::cmp::Reverse((mask & self.must).count_ones()),
                -priority,
                pair,
            )
        });
        let width = (limit * 3).clamp(8, 128);
        let mut beam = vec![(0i32, 0u32, 0usize, vec![])];
        let mut complete = vec![];
        for depth in 1..=cfg.pairs {
            let mut next = vec![];
            for (score, taken, at, list) in beam {
                for (j, &(p, mask, pair)) in edges.iter().enumerate().skip(at) {
                    if taken & mask != 0 {
                        continue;
                    }
                    let occupied = taken | mask;
                    let need = self.must & !occupied;
                    if need.count_ones() as usize > 2 * (cfg.pairs - depth) {
                        continue;
                    }
                    let mut group = list.clone();
                    group.push(pair);
                    let rank = score + p;
                    if need == 0 {
                        complete.push((rank * 10 / depth as i32, group.clone()))
                    }
                    if depth < cfg.pairs {
                        next.push((rank, occupied, j + 1, group))
                    }
                }
            }
            next.sort_unstable_by_key(|(score, used, _, _)| {
                ((self.must & !used).count_ones(), -*score)
            });
            next.truncate(width.min(100));
            if next.is_empty() {
                break;
            }
            beam = next;
        }
        complete.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        complete.into_iter().take(limit).map(|p| p.1).collect()
    }
}
pub struct Trial<'a> {
    pub pool: &'a Pool,
    pub weights: &'a [usize],
    pub last: &'a [(usize, usize)],
    pub budget: i32,
    pub nodes: usize,
}
impl Search {
    fn trace(&mut self, q: &Patch) {
        self.shapes += 1;
        let mut h = self.hash;
        for v in [q.lo, q.hi, q.plan.split] {
            h = h.wrapping_mul(0x100000001b3).wrapping_add(v as u64);
        }
        for (&i, o) in q.order.iter().zip(&q.ops) {
            let code = match o.code {
                Code::Add => 1,
                Code::Mul => 2,
                Code::Copy => 3,
            };
            h = h.wrapping_mul(0x100000001b3).wrapping_add(
                i as u64 | ((o.a as u64) << 16) | ((o.b as u64) << 32) | (code << 48),
            );
        }
        self.hash = h;
    }
    pub fn report(&self) -> Value {
        let mut out = json!({"shapes":self.shapes,"fingerprint":format!("{:016x}",self.hash),"fixed":self.fixed,"adaptive":self.joint,"new":self.new,"blocked":self.blocked,"tried":self.tried,"placed":self.placed,"screened":self.screened,"attempted":self.attempted,"flows":self.calls,"best":self.best});
        if self.cfg.variants > 0 {
            out["variants"] = json!(self.extra);
        }
        out
    }
    fn recover(&mut self, t: &Index<'_>, q: &Patch, group: &Group, floor: i32) -> Option<Patch> {
        if self.attempted >= self.cfg.limit {
            return None;
        }
        self.attempted += 1;
        let mut actual = q.draft(t.p);
        let before = actual.tiers.clone();
        for &(z, w) in group {
            self.calls += 1;
            if self.reflow > 0 {
                self.prices[&(z, w)]
                    .recover(&mut actual, &[q], 0, 0, false)
                    .ok()?;
            } else {
                assign(&mut actual, z, w, 0, 0).ok()?;
            }
        }
        let savings = t.p.score() as i32 - actual.score() as i32;
        if savings < floor {
            return None;
        }
        let mut candidate = q.clone();
        candidate.saving = savings;
        candidate.balanced = actual
            .tiers
            .iter()
            .enumerate()
            .filter_map(|(i, &z)| (before[i] != z).then_some((i, z)))
            .collect();
        if self.best.as_ref().is_none_or(|(s, _)| *s < savings) {
            self.best = Some((savings, group.clone()))
        }
        Some(candidate)
    }
    fn alternatives(
        &mut self,
        t: &Index<'_>,
        q: &Patch,
        group: &Group,
        r: &Trial<'_>,
        floor: i32,
    ) -> Option<Patch> {
        if self.cfg.variants == 0 || self.attempted >= self.cfg.limit {
            return None;
        }
        let mut start = q.clone();
        let n = q.order.len();
        // Reserved outputs stay fixed in the template. Remove all internal
        // charges here so each selected interval can add its own dual fee.
        start.saving = 0;
        start.tiers.copy_from_slice(&r.pool.tiers[..n]);
        let mut search = r.pool.clone();
        let mut priced = r.budget - floor;
        let mut fees = Vec::with_capacity(group.len());
        for &(z, w) in group {
            search.combine(z, w);
            let d = &self.prices[&(z, w)];
            priced += d.replacement(t, &start, r.last, r.weights);
            fees.push((z, d));
        }
        let bounds = super::colour::Bounds {
            region: (q.lo, q.hi, n),
            nominal: r.budget - floor + self.cfg.debt as i32,
            priced,
            nodes: r.nodes,
            limit: self.cfg.variants + 1,
        };
        let layouts = search.variations(bounds, &fees);
        self.nodes += search.nodes;
        self.extra[0] += 1;
        let mut retries = 0;
        for layout in layouts {
            if layout == q.tiers {
                continue;
            }
            if retries == self.cfg.variants || self.attempted >= self.cfg.limit {
                break;
            }
            retries += 1;
            self.extra[1] += 1;
            start.tiers = layout;
            if let Some(candidate) = self.recover(t, &start, group, floor) {
                self.extra[2] += 1;
                return Some(candidate);
            }
        }
        None
    }
    pub fn evaluate(&mut self, t: &Index<'_>, mut q: Patch, r: Trial<'_>) -> Option<Patch> {
        self.trace(&q);
        let floor = if self.cfg.neutral { 0 } else { 1 };
        let n = q.order.len();
        let mut chosen = None;
        let mut fixed = r.pool.clone();
        let left = fixed.solve(n, r.nodes, r.budget - floor);
        self.nodes += fixed.nodes;
        if let Some(slack) = left {
            self.fixed += 1;
            q.saving = floor + slack;
            q.tiers.copy_from_slice(&fixed.tiers[..n]);
            chosen = Some(q.clone());
        }
        let ordinary = chosen.is_some();
        let global = self.cfg.limit;
        if self.cfg.ration > 0 {
            if self.attempted >= global {
                return chosen;
            }
            self.cfg.limit = global.min(self.attempted + self.cfg.ration);
        }
        let mut recovered = false;
        let groups = Profile::new(t, &q, r.last, r.pool).groups(self.cfg);
        if self.cfg.tries != Some(0) && groups.is_empty() {
            self.blocked += 1;
        }
        for group in groups {
            self.tried += 1;
            let mut pooled = r.pool.clone();
            for &(z, w) in &group {
                pooled.combine(z, w)
            }
            let budget = r.budget - floor + self.cfg.debt as i32;
            let ok = pooled.solve(n, r.nodes, budget);
            self.nodes += pooled.nodes;
            if ok.is_none() {
                continue;
            }
            self.placed += 1;
            q.saving = r.budget - pooled.nominal();
            q.tiers.copy_from_slice(&pooled.tiers[..n]);
            if self.attempted >= self.cfg.limit {
                break;
            }
            let mut upper = q.saving;
            for &(z, w) in &group {
                let prices = self
                    .prices
                    .entry((z, w))
                    .or_insert_with(|| Prices::select(t.p, z, w, self.smooth));
                upper += prices.replacement(t, &q, r.last, r.weights) - q.saving;
            }
            let first = if upper < floor {
                self.screened += 1;
                None
            } else {
                self.recover(t, &q, &group, floor)
            };
            let Some(candidate) = first.or_else(|| self.alternatives(t, &q, &group, &r, floor))
            else {
                continue;
            };
            recovered = true;
            if chosen.as_ref().is_none_or(|a| a.saving < candidate.saving) {
                chosen = Some(candidate);
            }
            break;
        }
        self.cfg.limit = global;
        if recovered {
            self.joint += 1;
            if !ordinary {
                self.new += 1;
            }
        }
        chosen
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn chosen_pairs_cover_every_deficit() {
        let mut p = Profile {
            must: (1 << 4) | (1 << 8),
            ..Default::default()
        };
        p.deficit[4] = 0b010;
        p.deficit[8] = 0b001;
        p.spare[5] = 0b010;
        p.spare[7] = 0b111;
        let mut c = Params {
            tries: Some(40),
            radius: 2,
            pairs: 1,
            ..Default::default()
        };
        assert!(p.groups(c).is_empty());
        c.pairs = 2;
        let choices = p.groups(c);
        assert!(!choices.is_empty());
        for g in choices {
            assert_eq!(g.len(), 2);
            assert!(g.contains(&(4, 5)) && g.contains(&(7, 8)));
        }
    }
}
