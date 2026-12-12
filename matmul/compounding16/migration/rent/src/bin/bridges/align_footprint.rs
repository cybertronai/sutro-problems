//! Price a complete set of requested reads for one logical input.
//! Demand times can move in both directions. Empty aliases can be
//! removed recursively in the optional deletion search.
use super::{slot, Code, Config, Index, Port, Prices, N, Z};

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(super) struct Demand {
    pub old: Port,
    pub new: Port,
    /// An anchor supplied by its own moved subtree changes the term twice.
    pub limit: usize,
}
#[derive(Clone, Copy, Debug, Ord, PartialOrd, Eq, PartialEq)]
pub(super) struct Shift {
    pub tier: usize,
    pub old: usize,
    pub new: usize,
}
#[derive(Default, Debug)]
pub(super) struct Alternative {
    pub nominal: i32,
    pub estimate: i32,
    pub edits: Vec<[usize; 3]>,
    pub shifts: Vec<Shift>,
    pub redirects: usize,
    pub removed: Vec<usize>,
}

pub(super) struct Catalog<'a, 'b> {
    t: &'a Index<'b>,
    c: &'a Config,
    pub prices: Option<Prices>,
    aliases: Vec<Vec<usize>>,
    readers: Vec<Vec<usize>>,
}
impl<'a, 'b> Catalog<'a, 'b> {
    pub fn new(t: &'a Index<'b>, c: &'a Config, prices: Option<Prices>) -> Self {
        let mut aliases = vec![vec![]; N];
        let mut readers = vec![vec![]; t.tags.len()];
        for (i, &tag) in t.tags.iter().enumerate() {
            if tag >> 31 != 0 {
                aliases[tag as usize % N].push(i);
            }
        }
        for (at, o) in t.p.ops.iter().enumerate() {
            readers[o.a].push(at);
            if o.code != Code::Copy {
                readers[o.b].push(at);
            }
        }
        Self {
            t,
            c,
            prices,
            aliases,
            readers,
        }
    }

    fn eligible(&self, x: usize, d: Demand) -> bool {
        let (lo, hi, _) = self.t.lives[x];
        let gap = if d.limit == usize::MAX && self.c.align_mode & 16 != 0 {
            0
        } else {
            self.c.align_gap
        };
        lo <= d.new.at
            && d.new.at < hi + gap
            && x < d.limit
            && (self.c.align_mode & 1 == 0 || x == d.old.src)
    }
    pub fn possible(&self, d: Demand) -> bool {
        let name = self.t.tags[d.old.src] as usize % N;
        self.aliases[name].iter().any(|&v| self.eligible(v, d))
    }

    /// All consumers of a dropped alias have moved. Remove its load
    /// and the corresponding parent read. Process from leaves to roots
    /// so that a newly empty parent is eligible in this same sweep.
    fn trim(
        &self,
        aliases: &[usize],
        demands: &[Demand],
        picked: &[usize],
        after: &mut [(usize, usize)],
        alt: &mut Alternative,
    ) -> bool {
        for j in (0..aliases.len()).rev() {
            if after[j].1 != 0 {
                continue;
            }
            let v = aliases[j];
            if v < N || alt.removed.len() >= self.c.align_drop {
                return false;
            }
            let at = v - N;
            let source = self.t.p.ops[at].a;
            let k = aliases.binary_search(&source).expect("raw parent missing");
            debug_assert!(k < j);
            alt.removed.push(at);
            alt.nominal += self.t.p.tiers[source] as i32;
            after[j].0 = self.t.lives[v].0;
            after[k].1 -= 1;
            if after[k].0 == at + 1 {
                let unchanged = self.readers[source]
                    .iter()
                    .rev()
                    .find(|&&i| !demands.iter().any(|d| d.old.at == i) && !alt.removed.contains(&i))
                    .map_or(0, |i| i + 1);
                let changed = demands
                    .iter()
                    .zip(picked)
                    .filter_map(|(d, &x)| (x == source).then_some(d.new.at + 1))
                    .max()
                    .unwrap_or(0);
                after[k].0 = unchanged.max(changed);
            }
            debug_assert_eq!(after[k].1 == 0, after[k].0 == 0);
        }
        true
    }
    pub fn options(&self, demands: &[Demand]) -> Vec<Alternative> {
        let tag = self.t.tags[demands[0].old.src];
        debug_assert!(tag >> 31 != 0 && demands.iter().all(|d| self.t.tags[d.old.src] == tag));
        let aliases = &self.aliases[tag as usize % N];
        let mut entry = Vec::with_capacity(aliases.len());
        let mut empty = 0;
        for &v in aliases {
            let end = self.readers[v]
                .iter()
                .rev()
                .find(|&&i| !demands.iter().any(|d| d.old.at == i))
                .map_or(0, |i| i + 1);
            let reads = self.t.lives[v].2 - demands.iter().filter(|d| d.old.src == v).count();
            empty += usize::from(reads == 0);
            debug_assert_eq!(end == 0, reads == 0);
            entry.push((end, reads));
        }
        let mut choices = Vec::with_capacity(demands.len());
        for &d in demands {
            let valid = aliases
                .iter()
                .enumerate()
                .filter_map(|(i, &v)| self.eligible(v, d).then_some(i))
                .collect::<Vec<_>>();
            if valid.is_empty() {
                return vec![];
            }
            choices.push(valid);
        }
        let mut picked = vec![];
        let mut results = vec![];
        struct Expand<'c, 'd, 'e> {
            ctx: &'c Catalog<'d, 'e>,
            demands: &'c [Demand],
            aliases: &'c [usize],
            choices: &'c [Vec<usize>],
            results: &'c mut Vec<Alternative>,
        }
        impl Expand<'_, '_, '_> {
            fn walk(
                &mut self,
                entry: &mut [(usize, usize)],
                picked: &mut Vec<usize>,
                empty: usize,
            ) {
                let k = picked.len();
                if empty > self.demands.len() - k + self.ctx.c.align_drop {
                    return;
                }
                if k == self.demands.len() {
                    let t = self.ctx.t;
                    let mut alt = Alternative::default();
                    for (d, &v) in self.demands.iter().zip(picked.iter()) {
                        alt.nominal += t.p.tiers[d.old.src] as i32 - t.p.tiers[v] as i32;
                        alt.edits.push([d.new.at, d.new.src, v]);
                        alt.redirects += usize::from(v != d.old.src);
                    }
                    let mut trimmed;
                    let after = if empty > 0 {
                        trimmed = entry.to_vec();
                        if !self.ctx.trim(
                            self.aliases,
                            self.demands,
                            picked,
                            &mut trimmed,
                            &mut alt,
                        ) {
                            return;
                        }
                        &trimmed[..]
                    } else {
                        &entry[..]
                    };
                    alt.estimate = alt.nominal;
                    for (&v, &(end, count)) in self.aliases.iter().zip(after.iter()) {
                        let (start, old, w) = t.lives[v];
                        let z = t.p.tiers[v];
                        if old != end {
                            alt.shifts.push(Shift {
                                tier: slot(self.ctx.c.align_pool, z),
                                old,
                                new: end,
                            });
                        }
                        if let Some(p) = &self.ctx.prices {
                            alt.estimate +=
                                p.extra(z, start, old, w) - p.extra(z, start, end, count);
                        }
                    }
                    self.results.push(alt);
                    return;
                }
                for &j in &self.choices[k] {
                    let prev = entry[j];
                    entry[j] = (prev.0.max(self.demands[k].new.at + 1), prev.1 + 1);
                    picked.push(self.aliases[j]);
                    self.walk(entry, picked, empty - usize::from(prev.1 == 0));
                    picked.pop();
                    entry[j] = prev;
                }
            }
        }
        Expand {
            ctx: self,
            demands,
            aliases,
            choices: &choices,
            results: &mut results,
        }
        .walk(&mut entry, &mut picked, empty);
        results.sort_by_key(|a| (-a.estimate, -a.nominal, a.shifts.len()));
        results
    }
}

pub(crate) struct RangeMin {
    cap: Vec<[i8; Z]>,
    base: usize,
}
impl RangeMin {
    pub fn new(t: &Index<'_>) -> Self {
        let base = t.free.len().next_power_of_two();
        let mut cap = vec![[i8::MAX; Z]; base * 2];
        cap[base..base + t.free.len()].copy_from_slice(&t.free);
        for i in (1..base).rev() {
            cap[i] = std::array::from_fn(|z| cap[2 * i][z].min(cap[2 * i + 1][z]));
        }
        Self { cap, base }
    }
    pub fn get(&self, z: usize, a: usize, b: usize) -> i16 {
        let mut result = i8::MAX;
        let mut i = a + self.base;
        let mut j = b + self.base;
        while i < j && result > 0 {
            if i & 1 != 0 {
                result = result.min(self.cap[i][z]);
                i += 1;
            }
            if j & 1 != 0 {
                j -= 1;
                result = result.min(self.cap[j][z]);
            }
            i /= 2;
            j /= 2;
        }
        i16::from(result)
    }
}

// For every interval of constant delta load, only the tightest old
// capacity can bind. Deduct each remaining group's best release on
// every such interval. A choice now consumes a nonnegative amount of
// each residual capacity, so an overdraw cannot be repaired later.
struct Step {
    debt: i32,
    over: Vec<(usize, i16)>,
}
pub(super) struct Solver {
    arms: Vec<Vec<Step>>,
    available: Vec<i16>,
    limit: usize,
    pub nodes: usize,
    pub clipped: bool,
}
impl Solver {
    pub fn new(min: &RangeMin, options: &[Vec<Alternative>], keys: &[usize], limit: usize) -> Self {
        let mut cuts = vec![];
        for &k in keys {
            for arm in &options[k] {
                for s in &arm.shifts {
                    cuts.push((s.tier, s.old));
                    cuts.push((s.tier, s.new));
                }
            }
        }
        cuts.sort_unstable();
        cuts.dedup();
        let mut available = vec![0; cuts.len()];
        for (i, p) in cuts.windows(2).enumerate() {
            let (z, lo) = p[0];
            let (w, hi) = p[1];
            if z == w {
                available[i] = min.get(z, lo, hi);
            }
        }
        let mut arms = Vec::with_capacity(keys.len());
        let mut loads = vec![];
        let mut lower = vec![0; cuts.len()];
        for &k in keys {
            let group = &options[k];
            loads.clear();
            loads.resize(group.len() * cuts.len(), 0i16);
            lower.fill(i16::MAX);
            for (j, a) in group.iter().enumerate() {
                let row = &mut loads[j * cuts.len()..(j + 1) * cuts.len()];
                for s in &a.shifts {
                    let start = cuts.binary_search(&(s.tier, s.old.min(s.new))).unwrap();
                    let end = cuts.binary_search(&(s.tier, s.old.max(s.new))).unwrap();
                    let delta = if s.new > s.old { 1 } else { -1 };
                    for v in &mut row[start..end] {
                        *v += delta;
                    }
                }
                for (l, &x) in lower.iter_mut().zip(row.iter()) {
                    *l = (*l).min(x);
                }
            }
            for (avail, &l) in available.iter_mut().zip(&lower) {
                *avail -= l;
            }
            let mut steps = Vec::with_capacity(group.len());
            for (j, a) in group.iter().enumerate() {
                let row = &loads[j * cuts.len()..(j + 1) * cuts.len()];
                let over = row
                    .iter()
                    .zip(&lower)
                    .enumerate()
                    .filter_map(|(i, (&x, &l))| (x > l).then_some((i, x - l)))
                    .collect();
                steps.push(Step {
                    debt: group[0].estimate - a.estimate,
                    over,
                });
            }
            arms.push(steps);
        }
        Self {
            arms,
            available,
            limit,
            nodes: 0,
            clipped: false,
        }
    }
    pub fn solve(
        &mut self,
        upper: i32,
        mut target: i32,
        mut leaf: impl FnMut(i32, &[usize]) -> Option<i32>,
    ) {
        if self.available.iter().any(|&v| v < 0) {
            return;
        }
        self.visit(
            upper,
            &mut target,
            &mut Vec::with_capacity(self.arms.len()),
            &mut leaf,
        );
    }
    fn visit(
        &mut self,
        upper: i32,
        target: &mut i32,
        picked: &mut Vec<usize>,
        leaf: &mut impl FnMut(i32, &[usize]) -> Option<i32>,
    ) -> bool {
        let k = picked.len();
        if self.nodes >= self.limit {
            self.clipped = true;
            return false;
        }
        self.nodes += 1;
        if k == self.arms.len() {
            let Some(v) = leaf(upper, picked) else {
                return false;
            };
            *target = v;
            return true;
        }
        for j in 0..self.arms[k].len() {
            let step = &self.arms[k][j];
            let after = upper - step.debt;
            if after < *target {
                break;
            }
            if step.over.iter().any(|&(i, d)| self.available[i] < d) {
                continue;
            }
            for &(i, d) in &step.over {
                self.available[i] -= d;
            }
            picked.push(j);
            let cont = self.visit(after, target, picked, leaf);
            picked.pop();
            for &(i, d) in &self.arms[k][j].over {
                self.available[i] += d;
            }
            if !cont {
                return false;
            }
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Program;

    #[test]
    fn release_constraints_match_all_joint_choices() {
        let mut cap = vec![[0i8; Z]; 32];
        let mut serial = 0u64;
        let mut draw = || {
            serial = super::super::super::scramble(serial);
            serial as usize
        };
        let (mut pass, mut blocked) = (0, 0);
        for _ in 0..128 {
            for cut in &mut cap[16..] {
                for k in &mut cut[1..4] {
                    *k = (draw() % 3) as i8;
                }
            }
            for i in (1..16).rev() {
                cap[i] = std::array::from_fn(|z| cap[2 * i][z].min(cap[2 * i + 1][z]));
            }
            let rmq = RangeMin {
                cap: cap.clone(),
                base: 16,
            };
            let mut opts = vec![];
            for _ in 0..4 {
                let mut arms = vec![];
                for n in 0..3 {
                    let shifts = (0..1 + draw() % 2)
                        .map(|_| Shift {
                            tier: 1 + draw() % 3,
                            old: draw() % 16,
                            new: draw() % 16,
                        })
                        .collect();
                    arms.push(Alternative {
                        estimate: 1 - n,
                        shifts,
                        ..Alternative::default()
                    });
                }
                opts.push(arms);
            }
            let mut solver = Solver::new(&rmq, &opts, &[0, 1, 2, 3], 1000);
            let mut found = vec![];
            solver.solve(4, 0, |score, row| {
                found.push((score, row.to_vec()));
                Some(0)
            });
            assert!(!solver.clipped);
            let mut exact = vec![];
            for mut x in 0..81 {
                let mut row = vec![0; 4];
                for v in row.iter_mut().rev() {
                    *v = x % 3;
                    x /= 3;
                }
                let mut free = cap[16..].to_vec();
                let mut score = 0;
                for (set, &index) in opts.iter().zip(&row) {
                    let a = &set[index];
                    score += a.estimate;
                    for s in &a.shifts {
                        for (i, c) in free.iter_mut().enumerate() {
                            c[s.tier] += i8::from(i < s.old) - i8::from(i < s.new);
                        }
                    }
                }
                if score >= 0 && free.iter().flatten().all(|&x| x >= 0) {
                    exact.push((score, row));
                    pass += 1;
                } else {
                    blocked += 1;
                }
            }
            assert_eq!(found, exact);
        }
        assert!(pass > 100 && blocked > 100);
    }

    #[test]
    fn charge_two_changed_reads_against_complete_lifetimes() {
        let p = Program::parse(include_str!("../../../../../seeds/best_62036.ir")).unwrap();
        let t = Index::new(&p).unwrap();
        let c = Config {
            align_pool: [1, 3],
            align_gap: 2048,
            ..Config::default()
        };
        let cat = Catalog::new(&t, &c, Some(Prices::select(&p, 1, 3, 2)));
        let prices = cat.prices.as_ref().unwrap();
        let mut examined = 0;
        for (raw, aliases) in cat.aliases.iter().enumerate() {
            let dest = (raw + 1) % N;
            let source = aliases
                .iter()
                .flat_map(|&v| cat.readers[v].iter().map(move |&at| Port { at, src: v }))
                .filter(|r| p.ops[r.at].code == Code::Mul)
                .take(2)
                .collect::<Vec<_>>();
            let to = cat.aliases[dest]
                .iter()
                .flat_map(|&v| cat.readers[v].iter().map(move |&at| Port { at, src: v }))
                .filter(|r| p.ops[r.at].code == Code::Mul)
                .take(2)
                .collect::<Vec<_>>();
            let demands = source
                .into_iter()
                .zip(to)
                .map(|(old, new)| Demand {
                    old,
                    new,
                    limit: usize::MAX,
                })
                .collect::<Vec<_>>();
            for opt in cat.options(&demands).into_iter().take(6) {
                let mut q = p.clone();
                for (d, &[at, x, v]) in demands.iter().zip(&opt.edits) {
                    let old = &mut q.ops[d.old.at];
                    if old.a == d.old.src {
                        old.a = dest;
                    } else {
                        old.b = dest;
                    }
                    let new = &mut q.ops[at];
                    if new.a == x {
                        new.a = v;
                    } else {
                        new.b = v;
                    }
                }
                let lives = q.lives();
                let mut nominal = 0;
                let mut extra = 0;
                let mut shifts = vec![];
                for &v in aliases {
                    let z = p.tiers[v];
                    let (s, e, w) = t.lives[v];
                    let (_, end, count) = lives[v];
                    assert!(count > 0);
                    nominal += (z * w) as i32 - (z * count) as i32;
                    extra += prices.extra(z, s, e, w) - prices.extra(z, s, end, count);
                    if e != end {
                        shifts.push((slot(c.align_pool, z), e, end));
                    }
                }
                assert_eq!((nominal, nominal + extra), (opt.nominal, opt.estimate));
                assert_eq!(
                    shifts,
                    opt.shifts
                        .iter()
                        .map(|s| (s.tier, s.old, s.new))
                        .collect::<Vec<_>>()
                );
                examined += 1;
            }
            if examined >= 128 {
                break;
            }
        }
        assert!(examined >= 128);
    }
}
