//! Spend the focused schedule budget after all mandatory repairs, even
//! when a parity proposal had an overdraw. Keep overlapping starts until
//! exact bills are available, then select disjoint windows by savings.
use super::{projection, search, Config, Counts, Options, Patch, Plan, Trace, PROJECTION};
use crate::{solve, walk, N};
use serde_json::{json, Value};
use std::cmp::Reverse;
use std::collections::BTreeMap;
use sutro16::Code;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd)]
enum Source {
    Chain,
    Link,
    Impact,
    Product,
}
impl Source {
    fn name(self) -> &'static str {
        match self {
            Self::Chain => "chain",
            Self::Link => "link",
            Self::Impact => "interval",
            Self::Product => "product",
        }
    }
}
#[derive(Default)]
struct Candidates {
    starts: BTreeMap<(usize, usize), (usize, Source)>,
}
impl Candidates {
    fn add(&mut self, n: usize, a: usize, width: usize, weight: usize, from: Source) {
        let w = width.min(n).clamp(1, 32);
        let key = (a.min(n - w), w);
        let slot = self.starts.entry(key).or_insert((0, from));
        if weight > slot.0 {
            *slot = (weight, from)
        }
    }
    fn near(
        &mut self,
        t: &Trace<'_>,
        s: usize,
        e: usize,
        width: usize,
        weight: usize,
        from: Source,
    ) {
        let n = t.mul.len();
        let wanted = (e - s).max(width).clamp(3, 14);
        if e - s > wanted {
            return;
        }
        let slack = wanted - (e - s);
        self.add(n, s.saturating_sub(slack / 4), wanted, weight, from);
        self.add(
            n,
            s.saturating_sub(3 * slack / 4),
            wanted,
            weight * 3 / 4,
            from,
        );
        if s > 0 {
            self.add(n, s - 1, (wanted + 1).min(14), weight * 2 / 3, from)
        }
    }
    fn chains(&mut self, t: &Trace<'_>, marked: &[bool], width: usize) {
        let p = t.p;
        for (i, u) in p.ops.iter().enumerate() {
            let v = i + N;
            if u.code != Code::Copy || t.tags[v] >> 31 == 0 || u.a < N || t.reads[v].len() != 1 {
                continue;
            }
            let b = t.reads[v][0];
            if p.ops[b].code != Code::Copy || p.tiers[u.a] != p.tiers[b + N] {
                continue;
            }
            let lo = u.a - N;
            let hi = t.live[b + N].1.max(t.live[u.a].1);
            let start = t.mul.partition_point(|x| x.at < lo);
            let stop = t.mul.partition_point(|x| x.at < hi);
            if start >= stop || stop - start > 14 || !marked[start..stop].iter().any(|&x| x) {
                continue;
            }
            let reward = 800 + 8 * p.tiers[v] + (16 - p.tiers[u.a].min(16));
            self.add(
                t.mul.len(),
                start,
                (stop - start).max(width),
                reward,
                Source::Chain,
            );
            self.near(t, start, stop, width, reward - 40, Source::Chain);
        }
    }
    fn collect(plan: &Plan, old: &Trace<'_>, t: &Trace<'_>, c: Options) -> Self {
        let mut pool = Self::default();
        let w = (c.width + 2).clamp(6, 12);
        let n = t.mul.len();
        let mut marked = vec![false; n];
        for (i, u) in t.mul.iter().enumerate() {
            let a = old.mul[i].at;
            let b = u.at;
            let differs = old.tags[a + N] != t.tags[b + N];
            let charge = |x: &Trace<'_>, at: usize| {
                let p = x.p;
                let op = p.ops[at];
                p.tiers[op.a] + p.tiers[op.b] + p.tiers[at + N]
            };
            let rise = charge(t, b).saturating_sub(charge(old, a));
            if !differs && rise == 0 {
                continue;
            }
            marked[i] = true;
            let jitter = search::mix(plan.key ^ (i as u64));
            let priority = 32 + rise.min(10) * 10 + (jitter as usize & 7);
            pool.add(
                n,
                i.saturating_sub(jitter as usize % w),
                w,
                priority,
                Source::Product,
            )
        }
        pool.chains(t, &marked, w);
        if c.mask & PROJECTION != 0 {
            let mask = projection::mask(&plan.switches);
            for link in projection::Targets::new(old, plan.id, c).0 {
                if !link.crosses(mask) {
                    continue;
                }
                let [a, b] = link.rank;
                pool.near(t, a, b + 1, w, 128 + link.weight * 2, Source::Link);
            }
        }
        for &(lo, hi, _, _) in plan.switches.iter().filter_map(|s| s.impact.as_ref()) {
            let a = old.mul.partition_point(|p| p.at < lo);
            let b = old.mul.partition_point(|p| p.at < hi);
            if b - a <= w {
                pool.near(t, a, b, w, 194, Source::Impact)
            } else {
                for i in [a, b] {
                    pool.near(t, i, i, w, 169, Source::Impact)
                }
            }
        }
        pool
    }
    fn select(self, budget: usize, key: u64) -> Vec<(Source, usize, usize)> {
        let mut list = self
            .starts
            .into_iter()
            .map(|((a, w), (reward, src))| {
                let noise = search::mix(key ^ (a as u64) << 16 ^ w as u64);
                (Reverse(reward), src, noise, a, w)
            })
            .collect::<Vec<_>>();
        list.sort_unstable();
        let mut chosen: Vec<(Source, usize, usize)> = vec![];
        for spread in [3, 0] {
            for &(_, src, _, a, w) in &list {
                if chosen.len() >= budget {
                    return chosen;
                }
                if chosen
                    .iter()
                    .any(|&(_, i, s)| i == a && s == w || i.abs_diff(a) < spread)
                {
                    continue;
                }
                chosen.push((src, a, w))
            }
        }
        chosen
    }
}
pub(super) fn schedule(
    plan: &Plan,
    t: &Trace<'_>,
    new: &Trace<'_>,
    c: Options,
    n: &mut Counts,
) -> Result<(Vec<Patch>, Value), String> {
    let candidates = Candidates::collect(plan, t, new, c);
    let total = candidates.starts.len();
    let mut hits = vec![];
    let mut rows = vec![];
    let cfg = Config {
        extra: c.cfg.extra.min(0),
        jitter: c.cfg.jitter.min(19),
        pressure: c.cfg.pressure.max(50),
        ..c.cfg
    };
    for (source, a, w) in candidates.select(c.budget, plan.key) {
        let Some(f) = new.extract_with(a, a + w, cfg.mode) else {
            continue;
        };
        let (p, s) = solve(&f, cfg)?;
        n.focused += 1;
        n.work.add(s);
        rows.push(json!([
            source.name(),
            a,
            a + w,
            f.lo,
            f.hi,
            p.as_ref().map(|q| q.gain),
            s.limited
        ]));
        hits.extend(p);
    }
    let kept = walk::pack_repair(hits, plan.key);
    let report = json!({"candidates":total,"attempts":rows,
        "kept":kept.iter().map(|e|(e.lo,e.hi,e.gain)).collect::<Vec<_>>()});
    Ok((kept, report))
}
