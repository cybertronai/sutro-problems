//! Bound a proposed graph by retaining the dual on exterior cuts and
//! minimizing complementary slackness costs inside. Every crossing
//! lifetime may take either tier. Its full original reduced fee still
//! applies, including reads and rent on the exterior portion.
use super::{Index, Patch, Prices, Program, N};
use sutro16::{Code, Op};
use sutro_fragment::parity::marginal::circulation::Transport;

pub struct Layer {
    z: i32,
    w: i32,
    low: Vec<i32>,
    high: Vec<i32>,
}
impl Layer {
    pub fn tier(&self) -> usize {
        self.z as usize
    }
    pub fn charge(&self, s: usize, e: usize, n: i32) -> i32 {
        (self.z * n + self.low[e] - self.low[s]).min(self.w * n + self.high[e] - self.high[s])
    }
}

/// Precompute exactly which old lives enter each local subproblem.
/// A touched life born before the first cut is in this table.
pub struct Local {
    at: Vec<Vec<u16>>,
    pad: usize,
}
impl Local {
    pub fn new(p: &Program, z: usize, w: usize, pad: usize) -> Self {
        assert!(p.tiers.len() <= u16::MAX as usize);
        let mut at = vec![Vec::<u16>::new(); p.ops.len() + 1];
        for (i, (a, b, _)) in p.lives().into_iter().enumerate() {
            if p.tiers[i] == z || p.tiers[i] == w {
                for list in &mut at[a..b] {
                    list.push(i as u16);
                }
            }
        }
        Self { at, pad }
    }
    pub fn penalty(
        &self,
        r: &Prices,
        t: &Index<'_>,
        q: &Patch,
        capture: Option<&mut Vec<Layer>>,
    ) -> Option<i32> {
        if !q.flips.is_empty() || q.lo >= q.hi || q.order.is_empty() {
            return None;
        }
        let (lo, hi) = (q.lo, q.hi);
        let (a, b) = (
            lo.saturating_sub(self.pad),
            (hi + self.pad).min(t.p.ops.len()),
        );
        let len = q.order.len();
        let base = lo - a;
        let after = base + len;
        let n = after + b - hi + 1;
        let map = |j: usize| {
            if j >= after {
                hi + j - after
            } else {
                (a + j).min(hi)
            }
        };
        let height = |i: usize| r.a[i] - r.b[i];
        let cheap = (2 * r.cheap - 1) as i32;
        let total = cheap + (2 * r.dear - 1) as i32;
        let mut jobs = Vec::with_capacity(n + self.at[a].len());
        let mut occupancy = vec![0i32; n + 1];
        let count = |v: usize, ops: &[Op]| {
            let mut reads = 0;
            let mut end = 0;
            for (j, o) in ops.iter().enumerate() {
                if o.a == v || o.code != Code::Copy && o.b == v {
                    reads += 1;
                    end = j + 1;
                }
            }
            (reads, end)
        };
        let mut push =
            |v: usize, start: usize, birth: usize, new: bool, unchanged: bool| -> Option<()> {
                let (old_end, old_count) = if new {
                    (0, 0)
                } else {
                    (t.lives[v].1, t.lives[v].2)
                };
                let (added, last) = if unchanged { (0, 0) } else { count(v, &q.ops) };
                let before = if new || unchanged {
                    0
                } else {
                    count(v, &t.p.ops[lo..hi]).0
                };
                let reads = old_count.checked_sub(before)? + added;
                if reads == 0 {
                    return None;
                }
                let (last_use, stop) = if old_end > hi {
                    (old_end, (after + old_end - hi).min(n))
                } else if last > 0 {
                    (map(base + last), base + last)
                } else if !new && old_end <= lo {
                    (old_end, old_end.checked_sub(a)?)
                } else {
                    // This case can also shorten an interval before the
                    // opening cut. Keep the unrefined bound for it.
                    return None;
                };
                if start >= stop || stop > n {
                    return None;
                }
                let delta = height(last_use) - height(birth) - ((r.dear - r.cheap) * reads) as i32;
                jobs.push((start, stop, delta));
                occupancy[start] += 1;
                occupancy[stop] -= 1;
                Some(())
            };
        let pooled = |v: usize| t.p.tiers[v] == r.cheap || t.p.tiers[v] == r.dear;
        for &v in &self.at[a] {
            let v = usize::from(v);
            push(v, 0, t.lives[v].0, false, false)?;
        }
        for i in a..lo {
            if pooled(N + i) {
                push(N + i, i + 1 - a, i + 1, false, false)?;
            }
        }
        for (j, (&i, &z)) in q.order.iter().zip(&q.tiers).enumerate() {
            if z == r.cheap || z == r.dear {
                let s = base + j + 1;
                push(N + i, s, map(s), i >= hi, false)?;
            }
        }
        for i in hi..b {
            if pooled(N + i) {
                push(N + i, after + i + 1 - hi, i + 1, false, true)?;
            }
        }

        // A variable choosing the expensive tier pays the negative
        // part of delta. Choosing the cheap tier pays the positive
        // part. An idle path leaves one cheap slot unoccupied.
        let mut g = Transport::new(n + 1);
        let mut load = vec![0i32; n + 1];
        let mut penalty = 0;
        let mut terms = Vec::with_capacity(n + jobs.len());
        let mut add = |s: usize, e: usize, cap: i32, fee: i32| {
            let x = if fee < 0 { cap } else { 0 };
            load[s] -= x;
            load[e] += x;
            let edge = g.edge(s, e, cap - x, x, fee);
            if fee != 0 {
                terms.push((edge, cap - x, fee));
            }
        };
        for (s, e, cost) in jobs {
            add(s, e, 1, cost);
        }
        let mut used = 0;
        for (j, d) in occupancy[..n].iter().enumerate() {
            used += d;
            let room = total - used;
            if room < 0 {
                return None;
            }
            if room == 0 {
                continue;
            }
            let from = map(j);
            let to = map(j + 1);
            let da = r.a[to] - r.a[from];
            let db = r.b[to] - r.b[from];
            penalty += room * da.min(db);
            add(j, j + 1, room, da - db);
        }
        load[0] += cheap;
        load[n] -= cheap;
        let mut potential = vec![0i32; n + 1];
        let (spare, _) = g.settle(&mut potential, &load)?;
        if let Some(layers) = capture {
            let mut field = Layer {
                z: r.cheap as i32,
                w: r.dear as i32,
                low: vec![0; len],
                high: vec![0; len],
            };
            let local_height = |i: usize| height(map(i)) - potential[i];
            for j in 1..len {
                let i = base + j;
                let rise = local_height(i + 1) - local_height(i);
                field.low[j] = field.low[j - 1] + rise.max(0);
                field.high[j] = field.high[j - 1] + (-rise).max(0);
            }
            layers.push(field);
        }
        for (edge, initial, fee) in terms {
            penalty += (initial - spare[edge]) * fee;
        }
        debug_assert!(penalty >= 0);
        Some(penalty)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::Plan;
    fn whole(t: &Index<'_>, lo: usize, hi: usize) -> Patch {
        let plan = Plan {
            left: t.chain(lo, 0),
            right: t.chain(hi - 1, 0),
            extra: None,
            double: None,
            source: 0,
            plain: true,
            rotate: false,
            closed: true,
            split: 0,
            gap: lo,
            invert: false,
            offset: 0,
        };
        Patch {
            plan,
            lo,
            hi,
            order: (lo..hi).collect(),
            ops: t.p.ops[lo..hi].to_vec(),
            tiers: t.p.tiers[N + lo..N + hi].to_vec(),
            saving: 0,
            remote: 0,
            balanced: vec![],
            flips: vec![],
        }
    }
    #[test]
    fn enlarging_the_region_tightens_to_the_global_fee() {
        let p = Program::parse(include_str!("../../../../../seeds/best_62036.ir")).unwrap();
        let t = Index::new(&p).unwrap();
        let n = p.ops.len();
        let mut a = vec![0i32; n + 2];
        let mut b = vec![0i32; n + 2];
        for i in 1..n + 2 {
            a[i] = a[i - 1] + i32::from(i % 7 == 3);
            b[i] = b[i - 1] + i32::from(i % 11 == 4);
        }
        for (z, w) in [(1, 2), (4, 6)] {
            let r = Prices::from_fields(&p, z, w, (a.clone(), b.clone()));
            let mut end = p.clone();
            sutro16::flow::pooled::assign(&mut end, z, w, 0, 0).unwrap();
            let gap = r.gap + end.score() as i32 - p.score() as i32;
            let mut layer = Local::new(&p, z, w, 0);
            let q = whole(&t, n / 2, n / 2 + 21);
            let mut prev = 0;
            for step in [0, 4, 9, 24, 112, 700, n] {
                layer.pad = step;
                let v = layer.penalty(&r, &t, &q, None).unwrap();
                assert!((prev..=gap).contains(&v));
                prev = v;
            }
            assert_eq!(prev, gap);
        }
    }
}
