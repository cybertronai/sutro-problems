//! Raise or lower the price of one chosen operand by closing a minimum
//! residual cycle, then look for windows which change how often that
//! operand is read. Keep assignments provisional until a checked patch
//! or an explicitly requested witness is materialized.
mod finish;
mod graph;
pub mod ordered;
mod sites;
use super::mix;
use crate::{apply, solve, Config, Fragment, Patch, Stats, Trace, N, T};
use graph::Graph;
use serde_json::{json, Value};
use sites::{Index, Site};
use std::collections::BTreeSet;
use sutro16::Program;

#[derive(Clone, Copy, Debug)]
pub struct Settings {
    pub tiers: [usize; 2],
    /// 1 raise raw, 2 lower raw, 4 raise arithmetic, 8 lower arithmetic.
    pub mask: usize,
    /// 1 direct uses, 2 nearby cheaper aliases, 4 births and deaths,
    /// 8 also probe discounted reads, 16 any distinct alias.
    pub sites: usize,
    pub target: Option<usize>,
    pub window: Option<[usize; 2]>,
    pub min: usize,
    pub max: usize,
    pub seed: u64,
    pub probes: usize,
    /// Zero tests all distinct selected cycles.
    pub limit: usize,
    pub debt: usize,
    /// Recompute shortest cycles skipping this many distinct companion
    /// variables from the first return path, individually.
    pub branch: usize,
    /// 1 reassign the forced tier pair, 2 adjacent tier pairs,
    /// 4 displace low-tier operations near repayments.
    pub finish: usize,
    /// Maximum displacement after a strictly positive repayment.
    pub shift: usize,
    /// Maximum residual debt to send to finishing operations.
    pub allowance: usize,
    /// Retain the first checked paid move repaid to a distinct tie.
    pub accept_tie: bool,
    /// Return the first forced cycle even if no tested window saved.
    pub witness: bool,
    pub cfg: Config,
}
impl Default for Settings {
    fn default() -> Self {
        Self {
            tiers: [3, 4],
            mask: 1,
            sites: 3,
            target: None,
            window: None,
            min: 7,
            max: 13,
            seed: 1,
            probes: 10,
            limit: 0,
            debt: 0,
            branch: 0,
            finish: 0,
            shift: 5,
            allowance: 0,
            accept_tie: false,
            witness: false,
            cfg: Config::default(),
        }
    }
}
#[derive(Default)]
pub struct Counts {
    pub unresolved: usize,
    pub sources: usize,
    pub movable: usize,
    pub distinct: usize,
    pub tested: usize,
    pub paid: usize,
    pub probes: usize,
    pub improved: usize,
    pub tied: usize,
    pub branches: usize,
    pub polishes: usize,
    pub recoveries: usize,
    pub visits: usize,
    pub work: Stats,
}
impl Counts {
    pub fn json(&self) -> Value {
        json!({"unresolved":self.unresolved,"sources":self.sources,"movable":self.movable,
            "distinct":self.distinct,"tested":self.tested,"paid":self.paid,
            "probes":self.probes,"improved":self.improved,"tied":self.tied,
            "branches":self.branches,"polishes":self.polishes,"recoveries":self.recoveries,"visits":self.visits,
            "expanded":self.work.expanded,"limited":self.work.limited})
    }
}
#[derive(Clone, Debug)]
pub struct Cycle {
    pub target: usize,
    pub cost: usize,
    pub changed: Vec<usize>,
    key: u64,
}
impl Cycle {
    fn toggle(&self, t: &Trace<'_>, p: &mut Program, c: Settings) {
        let [a, b] = c.tiers;
        for &v in &self.changed {
            debug_assert!(c.tiers.contains(&t.p.tiers[v]));
            p.tiers[v] = a + b - p.tiers[v];
        }
    }
    fn extract(&self, t: &Trace<'_>, p: &Program, s: Site, mode: usize) -> Option<Fragment> {
        let (a, b) = (s.start, s.end);
        let left = if a == 0 { 0 } else { t.mul[a - 1].at + 1 };
        let right = t.mul.get(b).map_or(p.ops.len(), |x| x.at);
        let left_slack = t.mul[a].at - left;
        let right_slack = right - t.mul[b - 1].at - 1;
        for trim in 0..=left_slack + right_slack {
            for i in trim.saturating_sub(right_slack)..=left_slack.min(trim) {
                let lo = left + i;
                let hi = right - (trim - i);
                let mut free = t.free[lo];
                for &v in &self.changed {
                    let (l, r, _) = t.live[v];
                    if l <= lo && lo < r {
                        free[t.p.tiers[v]] += 1;
                        free[p.tiers[v]] -= 1;
                    }
                }
                if let Some(f) = t.slice_core::<false>(lo, hi, mode, 0, 0, Some((p, free))) {
                    return Some(f);
                }
            }
        }
        None
    }
}
pub struct Outcome {
    pub cycle: Cycle,
    pub details: Value,
    pub precursor: Program,
    pub program: Program,
}

fn options(t: &Trace<'_>, c: Settings) -> Result<(), String> {
    let [a, b] = c.tiers;
    if a == 0
        || a >= b
        || b >= T
        || c.mask == 0
        || c.mask > 15
        || c.sites == 0
        || c.sites > 31
        || c.target.is_some_and(|v| v >= t.live.len())
        || c.max > 32
        || c.min == 0
        || c.min > c.max
        || c.window
            .is_some_and(|[l, r]| l >= r || r - l > 32 || r > t.mul.len())
        || c.probes == 0
        || c.debt > 32
        || c.branch > 128
        || c.finish > 7
        || c.shift > 31
        || c.allowance > 32
    {
        return Err("unsupported force options".into());
    }
    Ok(())
}

pub fn cycles(t: &Trace<'_>, c: Settings, counts: &mut Counts) -> Result<Vec<Cycle>, String> {
    options(t, c)?;
    let Some(mut net) = Graph::new(t, c.tiers, c.seed)? else {
        counts.unresolved += 1;
        return Ok(vec![]);
    };
    let mut result = vec![];
    let mut seen = BTreeSet::new();
    for (v, &price) in t.p.tiers.iter().enumerate() {
        if !c.tiers.contains(&price) || c.target.is_some_and(|u| v != u) {
            continue;
        }
        let bit = usize::from(price == c.tiers[1]) + 2 * usize::from(t.tags[v] >> 31 == 0);
        if c.target.is_none() && c.mask & (1 << bit) == 0 {
            continue;
        }
        counts.sources += 1;
        let Some((cost, changed)) = net.force(v, c.debt, None) else {
            continue;
        };
        counts.movable += 1;
        let mut insert = |cost, changed: Vec<usize>| {
            if seen.insert(changed.clone()) {
                counts.distinct += 1;
                result.push(Cycle {
                    cost,
                    target: v,
                    key: mix(c.seed ^ v as u64),
                    changed,
                });
            }
        };
        let mut skip = vec![];
        if c.branch != 0 {
            skip = changed.iter().copied().filter(|&x| x != v).collect();
            skip.sort_unstable_by_key(|&x| mix(c.seed ^ (v as u64) << 32 ^ x as u64));
        }
        insert(cost, changed);
        for id in skip.into_iter().take(c.branch) {
            counts.branches += 1;
            if let Some((cost, changed)) = net.force(v, c.debt, Some(id)) {
                insert(cost, changed)
            }
        }
    }
    Ok(result)
}

fn disjoint(edits: &mut [(Site, Patch, u64)]) -> Vec<usize> {
    edits.sort_unstable_by_key(|(_, p, key)| (p.hi, p.lo, *key));
    let mut total = vec![0; edits.len() + 1];
    let mut back = vec![None; edits.len() + 1];
    for (i, (_, p, _)) in edits.iter().enumerate() {
        let j = edits[..i].partition_point(|(_, q, _)| q.hi <= p.lo);
        let price = total[j] + p.gain;
        if price > total[i] {
            total[i + 1] = price;
            back[i + 1] = Some(j);
        } else {
            total[i + 1] = total[i]
        }
    }
    let mut k = edits.len();
    let mut selected = vec![];
    while k > 0 {
        if let Some(j) = back[k] {
            selected.push(k - 1);
            k = j;
        } else {
            k -= 1
        }
    }
    selected.reverse();
    selected
}

pub fn search(t: &Trace<'_>, c: Settings, n: &mut Counts) -> Result<Option<Outcome>, String> {
    let d = cycles(t, c, n)?;
    let index = Index::new(t);
    let mut rows = d
        .into_iter()
        .filter_map(|cycle| {
            let windows = index.windows(t, &cycle, c);
            let key = windows.first().map_or(0, |s| s.priority);
            (key != 0 || c.witness).then_some((key, cycle, windows))
        })
        .collect::<Vec<_>>();
    rows.sort_unstable_by_key(|(priority, d, _)| std::cmp::Reverse((*priority, d.key)));
    let mut p = t.p.clone();
    for (i, (_, cycle, windows)) in rows.into_iter().enumerate() {
        if c.limit != 0 && i >= c.limit {
            break;
        }
        n.tested += 1;
        n.paid += usize::from(cycle.cost != 0);
        cycle.toggle(t, &mut p, c);
        let mut edits = vec![];
        for site in windows {
            let seed = if c.window.is_some() {
                c.cfg.seed
            } else {
                mix(c.cfg.seed ^ cycle.key ^ ((site.start as u64) << 32) ^ site.end as u64)
            };
            let cfg = Config { seed, ..c.cfg };
            let Some(f) = cycle.extract(t, &p, site, cfg.mode) else {
                continue;
            };
            let (edit, stats) = solve(&f, cfg)?;
            n.work.add(stats);
            n.probes += 1;
            if let Some(q) = edit {
                if q.gain > 0 {
                    n.improved += 1;
                    edits.push((site, q, seed))
                }
            }
        }
        let selected = disjoint(&mut edits);
        let gain = selected
            .iter()
            .map(|&j| edits[j].1.gain as usize)
            .sum::<usize>();
        n.tied += usize::from(gain == cycle.cost && gain != 0);
        let finishable = gain != 0
            && gain <= cycle.cost
            && gain + c.allowance >= cycle.cost
            && (c.finish != 0 || c.accept_tie);
        if gain > cycle.cost || c.witness || finishable {
            if p.score() != t.p.score() + cycle.cost {
                return Err("wrong residual charge".into());
            }
            p.addresses()?;
            let ops = selected.iter().map(|&j| &edits[j].1).collect::<Vec<_>>();
            let mut q = if ops.is_empty() {
                p.clone()
            } else {
                apply(&p, ops)?
            };
            if q.verify()? + gain != p.score() {
                return Err("wrong forced recovery bill".into());
            }
            let start = q.score();
            if finishable && c.finish != 0 {
                let windows = selected.iter().map(|&j| edits[j].0).collect::<Vec<_>>();
                finish::polish(&mut q, c, &windows, cycle.key, n)?;
            }
            let final_bill = q.verify()?;
            if !c.witness
                && (final_bill > t.p.score()
                    || final_bill == t.p.score() && (!c.accept_tie || &q == t.p))
            {
                cycle.toggle(t, &mut p, c);
                continue;
            }
            q.addresses()?;
            let repairs = selected
                .iter()
                .map(|&j| {
                    let (s, x, seed) = &edits[j];
                    json!({"products":[s.start,s.end],"ops":[x.lo,x.hi],"gain":x.gain,"seed":seed})
                })
                .collect::<Vec<_>>();
            let details = json!({"target":cycle.target,"variables":cycle.changed,"tiers":c.tiers,
                "debt":cycle.cost,"price":p.score(),"repairs":repairs,"polished":start-final_bill});
            return Ok(Some(Outcome {
                cycle,
                program: q,
                precursor: p,
                details,
            }));
        }
        cycle.toggle(t, &mut p, c);
    }
    Ok(None)
}
