//! Compress two tiers into one occupancy pool. A feasible dual bound
//! on their whole-program reassignment prevents expensive flow repairs
//! when the pooled placement can no longer pay for its extra cheap slots.
#[path = "reflow.rs"]
mod reflow;
#[path = "tight_price.rs"]
mod tight_price;
use super::{
    engine::{Index, Patch},
    Code, Program, N,
};
use sutro_fragment::parity::marginal::circulation;
pub(super) use tight_price::{Layer, Local};

pub struct Prices {
    cheap: usize,
    dear: usize,
    a: Vec<i32>,
    b: Vec<i32>,
    excess: Vec<i32>,
    pub gap: i32,
    pub origin: [i32; 3],
    pub cuts: Option<usize>,
}
impl Prices {
    fn from_fields(p: &Program, z: usize, w: usize, (a, b): (Vec<i32>, Vec<i32>)) -> Self {
        let n = p.ops.len() + 2;
        let lives = p.lives();
        let (cz, cw) = ((2 * z - 1) as i32, (2 * w - 1) as i32);
        let mut r = Self {
            cheap: z,
            dear: w,
            a,
            b,
            excess: vec![],
            gap: 0,
            origin: [0; 3],
            cuts: None,
        };
        r.excess = lives
            .iter()
            .enumerate()
            .map(|(i, &(s, e, k))| r.extra(p.tiers[i], s, e, k))
            .collect();
        r.gap = r.a[n - 1] * cz + r.b[n - 1] * cw - r.excess.iter().sum::<i32>();
        debug_assert!(r.gap >= 0);
        r
    }
    pub(super) fn recover(
        &self,
        q: &mut Program,
        plans: &[&Patch],
        seed: u64,
        tie: usize,
        retain: bool,
    ) -> Result<(usize, usize, Option<Self>), String> {
        reflow::recover(q, self, plans, seed, tie, retain)
    }
    pub fn new(p: &Program, z: usize, w: usize) -> Self {
        assert!(z > 0 && z < w);
        Self::from_fields(p, z, w, sutro_fragment::parity::marginal(p, z, w))
    }
    /// Objective gap, unsigned variation and the largest single price.
    pub fn profile(&self) -> [i32; 3] {
        let peak = |v: &[i32]| v.windows(2).map(|w| w[1] - w[0]).max().unwrap_or(0);
        [
            self.gap,
            self.a.last().unwrap() + self.b.last().unwrap(),
            peak(&self.a).max(peak(&self.b)),
        ]
    }
    /// Original potentials can make a short lifetime appear thousands
    /// of reads cheaper. Bound each height change and start the queue
    /// from a ramp over the original height span. Every candidate price
    /// field includes its own duality gap, even if the queue stops early.
    pub fn select(p: &Program, z: usize, w: usize, mode: usize) -> Self {
        if (7..=13).contains(&mode) {
            let mut r = Self::select(p, z, w, 2);
            if r.gap != 0 {
                r = Self::select(p, z, w, 6);
                if r.gap != 0 {
                    return r;
                }
            }
            let cap = (!matches!(mode, 8 | 10) && r.profile()[2] <= (w - z) as i32)
                .then_some((w - z) as i32);
            let steps = if mode >= 11 {
                circulation::compact_prices(p, z, w, cap, mode - 11, &mut r.a, &mut r.b)
            } else {
                circulation::minimize_prices(p, z, w, cap, mode >= 9, &mut r.a, &mut r.b)
            };
            let mut out = Self::from_fields(p, z, w, (r.a, r.b));
            debug_assert_eq!(out.gap, 0);
            out.origin = r.origin;
            out.cuts = Some(steps);
            return out;
        }
        let mut best = Self::new(p, z, w);
        if mode == 0 {
            return best;
        }
        let (mut lo, mut hi) = (0, 0);
        for (&a, &b) in best.a.iter().zip(&best.b) {
            lo = lo.min(a - b);
            hi = hi.max(a - b);
        }
        let span = hi - lo;
        let before = best.profile();
        let mut rank = before;
        let mut seen = vec![];
        for (i, rise) in [0, span, span * 5 / 4, span * 2, span * 3 / 2]
            .into_iter()
            .enumerate()
        {
            if mode != 6 && mode != i + 1 || seen.contains(&rise) {
                continue;
            }
            seen.push(rise);
            let fields = sutro_fragment::parity::marginal::marginal_ramp(p, z, w, w - z, rise);
            let candidate = Self::from_fields(p, z, w, fields);
            let quality = candidate.profile();
            if quality < rank {
                best = candidate;
                rank = quality;
            }
        }
        best.origin = before;
        best
    }
    pub(super) fn extra(&self, tier: usize, start: usize, end: usize, reads: usize) -> i32 {
        if tier != self.cheap && tier != self.dear {
            return 0;
        }
        let low = self.a[end] - self.a[start] + (self.cheap * reads) as i32;
        let high = self.b[end] - self.b[start] + (self.dear * reads) as i32;
        low.min(high) - (tier * reads) as i32
    }
    // Preserve all old cut prices, assigning zero to any additional
    // cuts at the end of the window. Exterior demand stays unchanged
    // except for the few source reads that now go through a new copy.
    /// A substitution may change the number of copies. Transfer every
    /// parent's cut-price increment to one surviving cut, and assign
    /// zero price to any new cuts. Recompute all local read weights.
    pub fn replacement(
        &self,
        t: &Index<'_>,
        q: &Patch,
        last: &[(usize, usize)],
        weights: &[usize],
    ) -> i32 {
        let (lo, hi) = (q.lo, q.hi);
        let map = |j: usize| {
            if j + 1 == q.order.len() {
                hi
            } else {
                (lo + j + 1).min(hi)
            }
        };
        // A rectangle can change the number of reads of any entering
        // alias, including a live-through version. Count those directly.
        let reads = |id: usize, r: usize| {
            if q.plan.split < 64 && (!q.plan.plain || q.plan.split == 0) {
                return r - usize::from(id == q.plan.source);
            }
            if t.p.tiers[id] != self.cheap && t.p.tiers[id] != self.dear {
                return r;
            }
            let count = |ops: &[sutro16::Op]| {
                ops.iter()
                    .map(|o| {
                        usize::from(o.a == id) + usize::from(o.b == id && o.code != Code::Copy)
                    })
                    .sum::<usize>()
            };
            r - count(&t.p.ops[lo..hi]) + count(&q.ops)
        };
        let mut gain = q.saving + self.gap + self.excess[N + lo..N + hi].iter().sum::<i32>();
        for (j, &i) in q.order.iter().enumerate() {
            let id = N + i;
            let (end, weight) = if i >= hi || t.lives[id].1 <= hi {
                (map(last[id].1), weights[i - lo])
            } else {
                let (_, end, r) = t.lives[id];
                (end, reads(id, r))
            };
            gain -= self.extra(q.tiers[j], map(j), end, weight);
            let op = q.ops[j];
            for v in [op.a, op.b]
                .into_iter()
                .take(if op.code == Code::Copy { 1 } else { 2 })
            {
                if v >= N + lo || last[v].1 != j {
                    continue;
                }
                let (a, b, r) = t.lives[v];
                let new = reads(v, r);
                if b <= hi || new != r {
                    gain += self.excess[v]
                        - self.extra(t.p.tiers[v], a, if b > hi { b } else { map(j) }, new);
                }
            }
        }
        gain
    }
    pub fn bound(&self, t: &Index<'_>, q: &Patch, last: &[(usize, usize)]) -> i32 {
        let (lo, hi) = (q.lo, q.hi);
        let mut gain = q.saving + self.gap;
        let delta = q.plan.split.max(1);
        let anchor = (!q.plan.plain).then_some(q.plan.source);
        let second = q.plan.double.map(|r| r.0);
        let loss = |v: usize| delta * usize::from(anchor == Some(v) || second == Some(v));
        let map = |a: usize| (lo + a + 1).min(hi);
        for (j, &i) in q.order.iter().enumerate() {
            let id = N + i;
            let (end, reads) = if i >= hi {
                (map(last[id].1), 1 + delta)
            } else {
                let (_, end, weight) = t.lives[id];
                gain += self.excess[id];
                (
                    if end > hi { end } else { map(last[id].1) },
                    weight - loss(id),
                )
            };
            gain -= self.extra(q.tiers[j], map(j), end, reads);
            let op = q.ops[j];
            for v in [op.a, op.b]
                .into_iter()
                .take(if op.code == Code::Copy { 1 } else { 2 })
            {
                if v >= N + lo || last[v].1 != j {
                    continue;
                }
                let (a, b, r) = t.lives[v];
                if b <= hi || loss(v) > 0 {
                    gain += self.excess[v]
                        - self.extra(
                            t.p.tiers[v],
                            a,
                            if b > hi { b } else { map(j) },
                            r - loss(v),
                        );
                }
            }
        }
        gain
    }
}
