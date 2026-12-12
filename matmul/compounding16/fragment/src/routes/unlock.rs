//! Two separate resyntheses can pay for one global storage change.
//! Start with a cycle that reduces the bill at the expense of one or
//! two full time intervals. Rebuild the products covering each excess.
//! The incumbent assignment between the two repairs is the same one
//! proposed by the cycle. All exterior demands are charged once.
use super::networks;
use crate::{reserve, solve, transfer::Hit, Config, Fragment, Patch, Stats, Trace, N, T};
use serde_json::{json, Value};
use sutro16::Program;

#[derive(Clone, Copy, Debug)]
pub struct Options {
    pub first: usize,
    pub last: usize,
    pub delta: usize,
    /// Number of visited time nodes per shortest path search.
    pub budget: usize,
    /// Maximum length of a single overdrawn interval in cuts.
    pub length: usize,
    /// Maximum number of compressed time edges spanned by one arc.
    pub hops: usize,
    /// Minimum separation of the two first overdrawn cuts.
    pub separation: usize,
    /// Bit one admits single repairs. Bit two admits two repairs.
    pub mask: usize,
    pub min_flips: usize,
    pub width: usize,
    /// Different placements per required interval.
    pub steps: usize,
    pub cfg: Config,
}
impl Default for Options {
    fn default() -> Self {
        Self {
            first: 1,
            last: 16,
            delta: 1,
            budget: 128,
            length: 32,
            hops: 1,
            separation: 1,
            mask: 3,
            min_flips: 1,
            width: 5,
            steps: 1,
            cfg: Config::default(),
        }
    }
}
#[derive(Default, Debug)]
pub struct Counts {
    pub pairs: usize,
    pub skipped: usize,
    pub anchors: usize,
    pub visited: usize,
    pub offers: [usize; 2],
    pub tested: usize,
    pub windows: [usize; 2],
    pub solves: usize,
    pub hits: [usize; 2],
    pub work: Stats,
}
impl Counts {
    pub fn json(&self) -> Value {
        json!({"pairs":self.pairs,"skipped":self.skipped,"anchors":self.anchors,"visited":self.visited,
          "offers":self.offers,"tested":self.tested,"windows":self.windows,"solves":self.solves,"hits":self.hits,
          "expanded":self.work.expanded,"generated":self.work.generated,"limited_layers":self.work.limited,"completed":self.work.completed})
    }
}

#[derive(Clone, Debug)]
pub struct Cycle {
    pub lo: usize,
    pub hi: usize,
    pub ids: Vec<usize>,
    pub gain: i32,
    /// Half-open range of overdrawn cuts and tier.
    pub bad: Vec<(usize, usize, usize)>,
}
impl Cycle {
    fn key(&self, seed: u64) -> u64 {
        let v = self.ids.iter().fold(seed, |x, &i| {
            (x ^ i as u64).wrapping_mul(0x9e3779b97f4a7c15)
        });
        v ^ (v >> 31)
    }
    fn price(&self, t: &Trace<'_>, id: usize) -> usize {
        self.lo + self.hi - t.p.tiers[id]
    }
    /// Total length of the ranges needing a capacity repair.
    pub fn excess(&self) -> usize {
        self.bad.iter().map(|(a, b, _)| b - a).sum()
    }
    fn regions(&self, t: &Trace<'_>, w: usize) -> Vec<(usize, usize)> {
        let at = |q| t.mul.partition_point(|p| p.at < q);
        let a = self.bad[0].0;
        let b = self.bad.last().unwrap().1;
        if self.bad.len() == 1 || at(b) - at(a - 1) <= w {
            vec![(a, b)]
        } else {
            vec![(a, self.bad[0].1), (self.bad[1].0, b)]
        }
    }
    fn windows(
        &self,
        t: &Trace<'_>,
        tmp: &Program,
        span: (usize, usize),
        c: Options,
    ) -> Vec<Fragment> {
        // Every crossing start and end instruction must be mutable.
        let (a, b) = span;
        let rank = |v| t.mul.partition_point(|p| p.at < v);
        let lo = rank(b).saturating_sub(c.width);
        let hi = rank(a - 1).min(t.mul.len() - c.width);
        if hi < lo {
            return vec![];
        }
        let mut candidates = (lo..=hi).collect::<Vec<_>>();
        let key = self.key(c.cfg.seed);
        candidates.sort_unstable_by_key(|&q| {
            let x = (key ^ q as u64).wrapping_mul(0x94d049bb133111eb);
            let center = (q * 2).abs_diff(lo + hi) <= 1;
            (!center, x)
        });
        let mut windows = vec![];
        for q in candidates {
            let Some(f) = t.extract_with(q, q + c.width, c.cfg.mode) else {
                continue;
            };
            if f.lo >= a || f.hi < b {
                continue;
            }
            // A repair may not split another overdraw at its boundary.
            if self.bad.iter().any(|&(first, stop, _)| {
                (first..stop).contains(&f.lo) || (first..stop).contains(&f.hi)
            }) {
                continue;
            }
            let mut free = t.free[f.lo];
            for &id in &self.ids {
                let (s, e, _) = t.live[id];
                if s <= f.lo && f.lo < e {
                    free[t.p.tiers[id]] += 1;
                    free[self.price(t, id)] -= 1;
                }
            }
            if free.iter().any(|&v| v < 0) {
                continue;
            }
            if let Some(f) = t.slice_core::<false>(f.lo, f.hi, c.cfg.mode, 0, 0, Some((tmp, free)))
            {
                windows.push(f)
            }
            if windows.len() >= c.steps {
                break;
            }
        }
        windows
    }
    fn compose(&self, t: &Trace<'_>, mut edits: Vec<Patch>, seed: u64, limited: usize) -> Hit {
        edits.sort_unstable_by_key(|e| e.lo);
        let mut lo = edits[0].lo;
        let mut hi = edits.last().unwrap().hi;
        let gain = edits.iter().map(|e| e.gain).sum::<i32>() + self.gain;
        let changes = edits
            .iter()
            .map(|e| (e.lo, e.hi, e.gain))
            .collect::<Vec<_>>();
        edits[0].gain += self.gain;
        for &id in &self.ids {
            let (s, e, _) = t.live[id];
            lo = lo.min(s.saturating_sub(1));
            hi = hi.max(e);
            let z = self.price(t, id);
            if id < N + edits[0].lo {
                edits[0].incoming.push((id, z))
            } else if !edits.iter().any(|p| (N + p.lo..N + p.hi).contains(&id)) {
                edits.push(Patch::replace(id, t.p.ops[id - N], z))
            }
        }
        edits.sort_unstable_by_key(|e| e.lo);
        let rank = self.key(seed);
        let details = json!({"windows":changes,"bad":self.bad,"tiers":[self.lo,self.hi],"flips":self.ids,
           "old_gain":self.gain,"gain":gain,"limited":limited,"since":lo,"until":hi});
        Hit {
            lo,
            hi,
            edits,
            rank,
            details,
            gain,
        }
    }
    fn attempt(
        &self,
        t: &Trace<'_>,
        order: &[&Fragment],
        c: Options,
        n: &mut Counts,
    ) -> Result<Option<Hit>, String> {
        n.windows[order.len() - 1] += 1;
        let mut rank = order
            .iter()
            .map(|&f| (f.bill - reserve::occupied(f, c.cfg), f))
            .collect::<Vec<_>>();
        rank.sort_unstable_by_key(|(space, _)| *space);
        let mut margin = self.gain + c.cfg.extra + rank.iter().map(|v| v.0).sum::<i32>();
        if margin < 0 {
            return Ok(None);
        }
        let mut edits = vec![];
        let mut limited = 0;
        for (estimate, f) in rank {
            margin -= estimate;
            n.solves += 1;
            let (hit, stats) = solve(
                f,
                Config {
                    extra: margin,
                    ..c.cfg
                },
            )?;
            n.work.add(stats);
            limited += stats.limited;
            let Some(p) = hit else { return Ok(None) };
            margin += p.gain;
            edits.push(p)
        }
        debug_assert!(margin >= 0);
        n.hits[edits.len() - 1] += 1;
        Ok(Some(self.compose(t, edits, c.cfg.seed, limited)))
    }
    fn repair(
        &self,
        t: &Trace<'_>,
        tmp: &mut Program,
        c: Options,
        n: &mut Counts,
    ) -> Result<Option<Hit>, String> {
        n.tested += 1;
        for &id in &self.ids {
            tmp.tiers[id] = self.price(t, id)
        }
        let areas = self.regions(t, c.width);
        let choices = areas
            .into_iter()
            .map(|span| self.windows(t, tmp, span, c))
            .collect::<Vec<_>>();
        for &id in &self.ids {
            tmp.tiers[id] = t.p.tiers[id]
        }
        for f in &choices[0] {
            if choices.len() == 1 {
                if let Some(h) = self.attempt(t, &[f], c, n)? {
                    return Ok(Some(h));
                }
                continue;
            }
            for g in &choices[1] {
                if f.hi > g.lo {
                    continue;
                }
                if let Some(h) = self.attempt(t, &[f, g], c, n)? {
                    return Ok(Some(h));
                }
            }
        }
        Ok(None)
    }
}

/// Return price changes with outstanding local capacity violations.
/// Applying the returned prices alone is infeasible.
pub fn collect(t: &Trace<'_>, c: Options, counts: &mut Counts) -> Result<Vec<Cycle>, String> {
    if c.first == 0
        || c.first >= c.last
        || c.last >= T
        || c.delta == 0
        || c.budget == 0
        || !(1..=32).contains(&c.hops)
        || c.steps == 0
        || !(1..=32.min(t.mul.len())).contains(&c.width)
        || c.mask & 3 == 0
    {
        return Err("invalid unlock search settings".into());
    }
    let opts = super::Options {
        first: c.first,
        last: c.last,
        delta: c.delta,
        ..Default::default()
    };
    let mut stats = super::Counts::default();
    let mut cycles = vec![];
    for graph in networks(t, opts, &mut stats) {
        graph.unlock(t, c, counts, &mut cycles);
    }
    counts.pairs = stats.pairs;
    counts.skipped = stats.skipped;
    cycles.sort_unstable_by_key(|v| (v.lo, v.hi, v.key(c.cfg.seed)));
    cycles.dedup_by(|a, b| a.lo == b.lo && a.hi == b.hi && a.ids == b.ids);
    for v in &cycles {
        counts.offers[v.bad.len() - 1] += 1
    }
    cycles.sort_unstable_by_key(|v| v.key(c.cfg.seed));
    Ok(cycles)
}

/// The optional filter selects cycles touching an SSA value. Sampling
/// uses a hash of the changed variables and the supplied seed.
pub fn sweep(
    t: &Trace<'_>,
    c: Options,
    filter: Option<usize>,
    skip: usize,
    limit: usize,
    jobs: usize,
) -> Result<(Vec<Hit>, Counts), String> {
    let mut counts = Counts::default();
    let cycles = collect(t, c, &mut counts)?
        .into_iter()
        .filter(|v| filter.is_none_or(|id| v.ids.contains(&id)))
        .skip(skip)
        .take(limit)
        .collect::<Vec<_>>();
    let run = |offset: usize| -> Result<_, String> {
        let mut n = Counts::default();
        let mut tmp = t.p.clone();
        let mut hits = vec![];
        for item in cycles.iter().skip(offset).step_by(jobs.max(1)) {
            if let Some(h) = item.repair(t, &mut tmp, c, &mut n)? {
                hits.push(h)
            }
        }
        Ok((n, hits))
    };
    let mut hits = vec![];
    let mut add = |(n, list): (Counts, Vec<Hit>)| {
        hits.extend(list);
        counts.work.add(n.work);
        counts.tested += n.tested;
        counts.solves += n.solves;
        for i in 0..2 {
            counts.windows[i] += n.windows[i];
            counts.hits[i] += n.hits[i];
        }
    };
    if jobs <= 1 {
        add(run(0)?)
    } else {
        std::thread::scope(|s| {
            let workers = (0..jobs)
                .map(|offset| s.spawn(move || run(offset)))
                .collect::<Vec<_>>();
            for entry in workers {
                add(entry.join().unwrap()?)
            }
            Ok::<_, String>(())
        })?;
    }
    hits.sort_by_key(|h| (h.lo, h.hi, h.rank));
    Ok((hits, counts))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn advertised_excesses_cover_every_violated_cut() {
        let p = Program::parse(include_str!("../../../seeds/best_62036.ir")).unwrap();
        let t = Trace::new(&p).unwrap();
        let settings = Options {
            first: 1,
            last: 7,
            hops: 3,
            budget: 66,
            ..Default::default()
        };
        let paths = collect(&t, settings, &mut Counts::default()).unwrap();
        for count in [1, 2] {
            let mut tried = 0;
            for path in paths.iter().filter(|v| v.bad.len() == count).take(100) {
                let mut actual = vec![0; t.free.len()];
                let mut gain = 0;
                for &id in &path.ids {
                    let (a, b, w) = t.live[id];
                    let d = if p.tiers[id] == path.hi { 1 } else { -1 };
                    gain += d * (path.hi - path.lo) as i32 * w as i32;
                    actual[a] += d;
                    actual[b] -= d;
                }
                assert_eq!(gain, path.gain);
                assert!(gain > 0);
                let mut live = 0;
                let mut seen = vec![false; count];
                for (i, &change) in actual.iter().enumerate() {
                    live += change;
                    if live <= t.free[i][path.lo] as i32 && -live <= t.free[i][path.hi] as i32 {
                        continue;
                    }
                    let z = if live > 0 { path.lo } else { path.hi };
                    let index = path
                        .bad
                        .iter()
                        .position(|&(a, b, p)| a <= i && i < b && p == z)
                        .unwrap();
                    seen[index] = true;
                }
                assert!(seen.iter().all(|&b| b));
                tried += 1;
            }
            assert!(tried >= 10);
        }
    }
}
