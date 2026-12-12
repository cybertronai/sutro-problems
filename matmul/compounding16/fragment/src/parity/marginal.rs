//! Shared dual-price construction for storage-pool proposals.
//! The queue ordering and visit budget match the migration tests.
use std::collections::VecDeque;
use sutro16::Program;
pub mod circulation;
pub mod frontier;
pub use circulation::smooth_circulation;
mod local;

/// Return prefix sums of nonnegative cut prices for the cheap tier z
/// and the dear tier w. A lifetime [s,e) pays prefix[e] - prefix[s].
/// The bounded relaxation can leave a duality gap. Subtract the two
/// capacity totals before interpreting an absolute dual bound.
pub fn marginal(p: &Program, z: usize, w: usize) -> (Vec<i32>, Vec<i32>) {
    dual(p, z, w, None, 0)
}

/// Try complementary prices with a bound on each adjacent height
/// difference. A useful slope to try is w - z. Infeasible bounds
/// can leave a duality gap after the iteration budget runs out.
pub fn marginal_smooth(p: &Program, z: usize, w: usize, slope: usize) -> (Vec<i32>, Vec<i32>) {
    marginal_ramp(p, z, w, slope, 0)
}

/// Limit the price of an occupied cut by w - z. Initialize with
/// the height range of the original unsmoothed solution.
pub fn smooth_span(p: &Program, z: usize, w: usize) -> (Vec<i32>, Vec<i32>) {
    let (a, b) = marginal(p, z, w);
    let mut lo = 0;
    let mut hi = 0;
    for (x, y) in a.into_iter().zip(b) {
        lo = lo.min(x - y);
        hi = hi.max(x - y);
    }
    marginal_ramp(p, z, w, w - z, hi - lo)
}

/// As in marginal_smooth, with a linear initial height ramp of
/// `rise` units across the whole schedule. The slope is an absolute
/// bound per cut and the ramp only affects the initial heights.
pub fn marginal_ramp(
    p: &Program,
    z: usize,
    w: usize,
    slope: usize,
    rise: i32,
) -> (Vec<i32>, Vec<i32>) {
    dual(
        p,
        z,
        w,
        Some(slope.min(1_000_000) as i32),
        rise.clamp(-1_000_000, 1_000_000),
    )
}

fn dual(p: &Program, z: usize, w: usize, slope: Option<i32>, rise: i32) -> (Vec<i32>, Vec<i32>) {
    assert!(z > 0 && z < w);
    let n = p.ops.len() + 2;
    let lives = p.lives();
    let mut lines = vec![vec![]; n];
    let mut dif = vec![[0i32; 2]; n];
    for (i, &v) in p.tiers.iter().enumerate() {
        if v != z && v != w {
            continue;
        }
        let (a, b, r) = lives[i];
        let j = usize::from(v == w);
        let d = ((w - z) * r) as i32;
        dif[a][j] += 1;
        dif[b][j] -= 1;
        if j == 0 {
            lines[a].push((b, d));
        } else {
            lines[b].push((a, -d));
        }
    }
    let (cz, cw) = ((2 * z - 1) as i32, (2 * w - 1) as i32);
    let (mut oz, mut ow) = (0, 0);
    for i in 0..n - 1 {
        oz += dif[i][0];
        ow += dif[i][1];
        if oz < cz {
            lines[i].push((i + 1, 0));
        } else if let Some(cap) = slope {
            lines[i].push((i + 1, cap));
        }
        if ow < cw {
            lines[i + 1].push((i, 0));
        } else if let Some(cap) = slope {
            lines[i + 1].push((i, cap));
        }
    }
    let mut h = vec![0i32; n];
    if rise != 0 {
        for (i, height) in h.iter_mut().enumerate() {
            *height = (i as i64 * rise as i64 / n as i64) as i32;
        }
    }
    let mut q = (0..n).rev().collect::<VecDeque<_>>();
    let mut queued = vec![true; n];
    let mut left = n * if slope.is_none() { 32 } else { 48 };
    // Any partial or complete set of heights gives nonnegative
    // prices. Complementary heights have zero gap at the parent.
    while let Some(u) = q.pop_front() {
        if left == 0 {
            break;
        }
        left -= 1;
        queued[u] = false;
        for &(v, c) in &lines[u] {
            let next = h[u] + c;
            if next >= h[v] {
                continue;
            }
            h[v] = next;
            if !queued[v] {
                queued[v] = true;
                if q.front().is_some_and(|&a| h[a] > next) {
                    q.push_front(v);
                } else {
                    q.push_back(v);
                }
            }
        }
    }
    let mut a = vec![0; n];
    let mut b = vec![0; n];
    for i in 1..n {
        a[i] = a[i - 1] + (h[i] - h[i - 1]).max(0);
        b[i] = b[i - 1] + (h[i - 1] - h[i]).max(0);
    }
    (a, b)
}

#[derive(Clone, Debug)]
pub struct Prices {
    pub tier: [usize; 2],
    pub low: Vec<i32>,
    pub high: Vec<i32>,
    pub gap: i32,
}
impl Prices {
    pub fn new(p: &Program, a: usize, b: usize) -> Result<Self, String> {
        Self::with_heights(p, a, b, marginal)
    }
    pub fn smooth_span(p: &Program, a: usize, b: usize) -> Result<Self, String> {
        Self::with_heights(p, a, b, smooth_span)
    }
    pub fn smooth_circulation(p: &Program, a: usize, b: usize) -> Result<Self, String> {
        Self::with_heights(p, a, b, smooth_circulation)
    }
    /// Minimize the duality gap, then the total variation of the
    /// heights, then their peak step. The original prices are also
    /// eligible. A tie keeps the earlier initialization.
    pub fn smooth_min(p: &Program, a: usize, b: usize) -> Result<Self, String> {
        let mut best = Self::new(p, a, b)?;
        let key = |s: &Self| {
            let total = s.low.last().unwrap() + s.high.last().unwrap();
            let peak = s
                .low
                .windows(2)
                .chain(s.high.windows(2))
                .map(|w| w[1] - w[0])
                .max()
                .unwrap_or(0);
            (s.gap, total, peak)
        };
        let mut lo = 0;
        let mut hi = 0;
        for (&x, &y) in best.low.iter().zip(&best.high) {
            lo = lo.min(x - y);
            hi = hi.max(x - y);
        }
        let span = hi - lo;
        for rise in [0, span, 5 * span / 4, 3 * span / 2, 2 * span] {
            let q = Self::smooth(p, a, b, b - a, rise)?;
            if key(&q) < key(&best) {
                best = q;
            }
        }
        Ok(best)
    }
    /// Slope-limited variant. Inspect gap before assuming that
    /// these prices are complementary to the original assignment.
    pub fn smooth(
        p: &Program,
        a: usize,
        b: usize,
        slope: usize,
        rise: i32,
    ) -> Result<Self, String> {
        Self::with_heights(p, a, b, |p, a, b| marginal_ramp(p, a, b, slope, rise))
    }
    fn with_heights(
        p: &Program,
        a: usize,
        b: usize,
        prices: impl FnOnce(&Program, usize, usize) -> (Vec<i32>, Vec<i32>),
    ) -> Result<Self, String> {
        if a == 0 || a >= b || b >= crate::T {
            return Err("invalid marginal tier pair".into());
        }
        let (low, high) = prices(p, a, b);
        let mut q = Self {
            tier: [a, b],
            low,
            high,
            gap: 0,
        };
        let end = p.ops.len() + 1;
        q.gap = q.low[end] * (2 * a - 1) as i32 + q.high[end] * (2 * b - 1) as i32;
        for (i, (s, e, w)) in p.lives().into_iter().enumerate() {
            q.gap -= q.extra(p.tiers[i], s, e, w);
        }
        Ok(q)
    }
    pub fn extra(&self, z: usize, s: usize, e: usize, w: usize) -> i32 {
        let [a, b] = self.tier;
        if z != a && z != b {
            return 0;
        }
        let cheap = self.low[e] - self.low[s] + (a * w) as i32;
        let dear = self.high[e] - self.high[s] + (b * w) as i32;
        cheap.min(dear) - (z * w) as i32
    }
}

use crate::{replay, Config, Patch, Stats, Trace};
#[derive(Clone, Copy, Debug)]
pub struct Options {
    pub width: usize,
    /// Number of slots a tier can provisionally borrow from its peer.
    pub slack: i8,
    /// Percentage of the cut-price adjustment used for ranking.
    pub scale: i32,
    /// Number of terminal paths eligible for local exact reassignment.
    pub completions: usize,
    /// Additional old instructions on either side available for reassignment.
    pub radius: usize,
    /// Bits 0 and 1 choose a tie policy. Bit 2 enables arithmetic
    /// reassignment, bit 3 enables arithmetic and raw reassignment.
    pub mask: usize,
    pub cfg: Config,
}
impl Default for Options {
    fn default() -> Self {
        Self {
            width: 7,
            slack: 1,
            scale: 100,
            completions: 1,
            radius: 0,
            mask: 8,
            cfg: Config {
                extra: 2,
                ..Default::default()
            },
        }
    }
}
impl Prices {
    /// The patch can temporarily overdraw one of the chosen tiers.
    /// Use recover to obtain a physical assignment.
    pub fn propose(
        &self,
        t: &Trace<'_>,
        at: usize,
        c: Options,
    ) -> Result<(Option<Patch>, Stats), String> {
        let (mut choices, stats) = self.alternatives(t, at, c)?;
        if choices.is_empty() {
            return Ok((None, stats));
        }
        let best = self.choice(t, &choices, c.radius);
        Ok((Some(choices.swap_remove(best)), stats))
    }
    pub(crate) fn choice(&self, t: &Trace<'_>, choices: &[Patch], radius: usize) -> usize {
        let mut best = 0;
        if choices.len() > 1 {
            let mut gain = i32::MIN;
            for (i, p) in choices.iter().enumerate() {
                if let Some(g) = self.local_gain(t, p, radius) {
                    if g > gain {
                        best = i;
                        gain = g;
                    }
                }
            }
        }
        best
    }
    /// Return distinct terminal paths in heuristic order. They can
    /// temporarily exceed either capacity. Use recover for each one.
    pub fn alternatives(
        &self,
        t: &Trace<'_>,
        at: usize,
        c: Options,
    ) -> Result<(Vec<Patch>, Stats), String> {
        if self.high.len() != t.free.len() || !(1..=32).contains(&c.width) || c.mask > 15 {
            return Err("invalid marginal window settings".into());
        }
        let Some(f) = t.extract_with(at, at.saturating_add(c.width), c.cfg.mode) else {
            return Ok((vec![], Stats::default()));
        };
        crate::search::priced(t, f, self, c)
    }
    /// Reassign a nonoverlapping set of patches from the same parent.
    pub fn recover(&self, p: &Program, edits: Vec<&Patch>, c: Options) -> Result<Program, String> {
        let mut q = replay::assemble_verified_graph(p, edits)?;
        self.assign(&mut q, c)?;
        q.verify()?;
        Ok(q)
    }
}

use crate::saddle::{reprice, Hit};
use serde_json::json;
use sutro16::sha256;
impl Prices {
    fn assign(&self, q: &mut Program, c: Options) -> Result<usize, String> {
        let [a, b] = self.tier;
        let assign = if c.mask & 8 != 0 {
            super::aliases::assign
        } else if c.mask & 4 != 0 {
            super::dots::assign
        } else {
            sutro16::flow::pooled::assign
        };
        assign(q, a, b, c.cfg.seed, c.mask & 3)
    }
    /// Run one provisional replacement at a time. Return the best
    /// physically valid schedule with the requested minimum gain.
    pub fn sweep(
        &self,
        t: &Trace<'_>,
        c: Options,
        starts: &[usize],
        ties: bool,
    ) -> Result<(Option<Hit>, reprice::Counts), String> {
        let mut n = reprice::Counts::default();
        let mut best = (i32::from(!ties), 0usize);
        let mut winner = None;
        for &at in starts {
            let (proposal, stats) = self.propose(t, at, c)?;
            n.anchors += 1;
            n.local.add(stats);
            let Some(patch) = proposal else { continue };
            n.installed += 1;
            let mut q = replay::assemble_verified_graph(t.p, vec![&patch])?;
            let changed = self.assign(&mut q, c)?;
            n.pairs += 1;
            let gain = t.p.score() as i32 - q.score() as i32;
            if gain < 0 {
                continue;
            }
            if q == *t.p {
                n.undone += 1;
                continue;
            }
            n.strict += usize::from(gain > 0);
            n.ties += usize::from(gain == 0);
            let rank = (gain, 1 + changed);
            if rank <= best {
                continue;
            }
            best = rank;
            let details = json!({"start":at,"window":[patch.lo,patch.hi],"nominal":patch.gain,
                "gain":gain,"pair":self.tier,"changes":changed,"order":patch.order});
            let mut isolated = vec![];
            if gain > 0 {
                let mut row = details.clone();
                row["isolated"] = json!(sha256(&q.emit()?));
                row["score"] = json!(q.score());
                isolated.push((row, q.clone()))
            }
            winner = Some(Hit {
                program: q,
                details,
                isolated,
            })
        }
        n.retained = usize::from(winner.is_some());
        Ok((winner, n))
    }
    /// Share a single assignment. Decompose the result into connected
    /// groups and undo the groups with negative savings.
    pub fn batch(
        &self,
        t: &Trace<'_>,
        c: Options,
        starts: &[usize],
        gap: usize,
        ties: bool,
    ) -> Result<(Option<Hit>, reprice::Counts), String> {
        self.batch_with(t, c, starts, gap, ties, |at| self.propose(t, at, c))
    }
    pub(crate) fn batch_with(
        &self,
        t: &Trace<'_>,
        c: Options,
        starts: &[usize],
        gap: usize,
        ties: bool,
        mut propose: impl FnMut(usize) -> Result<(Option<Patch>, Stats), String>,
    ) -> Result<(Option<Hit>, reprice::Counts), String> {
        let mut starts = starts.to_vec();
        starts.sort_unstable();
        starts.dedup();
        let mut n = reprice::Counts::default();
        let (mut begin, mut floor) = (0, 0);
        let mut edits = vec![];
        let mut positions = vec![];
        for at in starts {
            if at < begin {
                continue;
            }
            let (proposal, stats) = propose(at)?;
            n.anchors += 1;
            n.local.add(stats);
            let Some(patch) = proposal else { continue };
            if patch.lo < floor {
                continue;
            }
            n.installed += 1;
            floor = patch.hi;
            begin = (at + c.width).saturating_add(gap);
            positions.push(at);
            edits.push(patch)
        }
        if edits.is_empty() {
            return Ok((None, n));
        }
        let middle = replay::assemble_verified_graph(t.p, edits.iter().collect())?;
        let reverse = replay::inverses(t.p, &edits)?;
        let mut settled = middle.clone();
        self.assign(&mut settled, c)?;
        n.pairs += 1;
        reprice::select(
            t,
            i32::from(!ties),
            &positions,
            &middle,
            &settled,
            &reverse,
            n,
        )
    }
}
