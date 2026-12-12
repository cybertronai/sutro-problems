//! Generate exact instruction intervals which include an existing
//! input move and every reader of its result. At least one nearby
//! product must be involved in a recent projection, higher cost or
//! repayment. Estimate the benefit of replacing an entire carrier,
//! then use the normal solver to price and validate the actual change.
use super::{mix, Layout, Options, Site, Targets, UNIT};
use std::cmp::Reverse;
use sutro16::{Code, Program};
use sutro_fragment::N;

struct Search<'a> {
    prog: &'a Program,
    live: Vec<(usize, usize, usize)>,
    ticks: Vec<usize>,
    sites: Vec<(Reverse<usize>, usize, usize, usize, usize)>,
    limit: usize,
    seed: u64,
}

impl Search<'_> {
    fn emit(&mut self, a: usize, b: usize, weight: usize) {
        let start = self.ticks.partition_point(|&t| t < a);
        let end = self.ticks.partition_point(|&t| t < b);
        if start >= end || end - start > self.limit || b > self.prog.ops.len() {
            return;
        }
        let key = mix(self.seed ^ ((a as u64) << 32) ^ b as u64);
        let value = weight * (48 + (key as usize & 255));
        self.sites.push((Reverse(value), a, b, start, end));
    }
    fn span(&mut self, lo: usize, hi: usize, weight: usize) {
        let first = self.ticks.partition_point(|&t| t < lo);
        let end = self.ticks.partition_point(|&t| t < hi);
        if first >= end || end - first > self.limit {
            return;
        }
        self.emit(lo, hi, weight);
        // Include all trailing reductions up to the nearest product.
        // Another alternative lets the next uses join the reshuffle.
        let left = if first == 0 {
            0
        } else {
            self.ticks[first - 1] + 1
        };
        let right = self.ticks.get(end).copied().unwrap_or(self.prog.ops.len());
        if (lo, hi) != (left, right) {
            self.emit(left, right, weight);
        }
        let pad = self.limit - (end - first);
        if pad == 0 {
            return;
        }
        let v = mix(self.seed ^ (lo as u64) << 16 ^ hi as u64);
        let width = 1 + v as usize % pad;
        let l = first.saturating_sub((v as usize >> 16) % (width + 1));
        let r = (l + width + end - first).min(4096);
        let a = if l == 0 { 0 } else { self.ticks[l - 1] + 1 };
        let b = self.ticks.get(r).copied().unwrap_or(self.prog.ops.len());
        self.emit(a, b, weight);
    }

    fn shared(&mut self, at: [usize; 2], alias: [usize; 2], weight: usize) {
        let [x, y] = alias;
        let [a, b] = at.map(|k| self.ticks[k]);
        if x == y {
            let fee = self.prog.tiers[x];
            if fee > 2 {
                self.span(a, b + 1, weight * fee.min(8));
            }
            return;
        }
        // Releasing either carrier may also release its source's last
        // read. Insist that the retired carrier's entire interval fits.
        for (u, v) in [(x, y), (y, x)] {
            if v < N {
                continue;
            }
            let make = v - N;
            let source = self.prog.ops[make].a;
            let (_, last, uses) = self.live[v];
            let old = self.prog.tiers[source] + uses * self.prog.tiers[v];
            let substitute = uses * self.prog.tiers[u];
            let bonus = 1 + old.saturating_sub(substitute).min(8);
            let scale = weight * (bonus + usize::from(self.live[source].1 == make + 1));
            self.span(a.min(make), (b + 1).max(last), scale);
            // The neighboring carrier can be made here as well. Unlike
            // the retired one, it may still be needed at the right cut.
            if u >= N && u - N < a.min(make) {
                self.span(u - N, (b + 1).max(last), scale);
            }
        }
        // Sharing a new low carrier between two expensive reads can
        // also win without retiring either old one.
        if self.prog.tiers[x] + self.prog.tiers[y] > 4 {
            self.span(a, b + 1, weight);
        }
    }

    fn reduction(&mut self, a: usize, b: usize, weight: usize) {
        let (x, y) = (self.ticks[a], self.ticks[b]);
        let end = self.live[x + N].1.max(self.live[y + N].1);
        self.span(x, end, weight);
        if end > y + 1 {
            self.span(x, y + 1, weight);
        }
    }
}

impl Targets {
    pub fn support(
        &self,
        p: &Program,
        base: &Layout,
        now: &Layout,
        c: Options,
        seed: u64,
    ) -> Result<Vec<Site>, String> {
        let mut focus = [0usize; 4096];
        for q in &self.active {
            for k in q.endpoints {
                let r = now.rank[k];
                focus[r] = focus[r].max(64 + q.weight.min(256));
            }
        }
        for &k in &self.recent {
            focus[now.rank[k]] = 400;
        }
        for k in 0..4096 {
            let add = now.price[k].saturating_sub(base.price[k]);
            if add != 0 {
                focus[now.rank[k]] += (8 + add * 24 / UNIT).min(200) as usize;
            }
        }
        let mut halo = focus;
        if c.reach > 0 {
            for (i, &w) in focus.iter().enumerate().filter(|&(_, w)| *w > 0) {
                let start = i.saturating_sub(c.reach);
                let end = (i + 1 + c.reach).min(4096);
                for w0 in &mut halo[start..end] {
                    *w0 = (*w0).max(w.div_ceil(4));
                }
            }
        }
        let tags = p.tags()?;
        let mut scan = Search {
            prog: p,
            live: p.lives(),
            ticks: p
                .ops
                .iter()
                .enumerate()
                .filter_map(|(i, op)| (op.code == Code::Mul).then_some(i))
                .collect(),
            sites: vec![],
            limit: c.max,
            seed,
        };
        let mut uses = vec![Vec::<(usize, usize)>::new(); N];
        let mut outputs = vec![Vec::<usize>::new(); 256];
        for i in 0..scan.ticks.len() {
            let op = p.ops[scan.ticks[i]];
            for u in [op.a, op.b] {
                let j = tags[u] as usize & (N - 1);
                for &(s, v) in uses[j].iter().rev() {
                    if i - s >= c.max {
                        break;
                    }
                    let pressure = halo[s] + halo[i];
                    if pressure != 0 {
                        scan.shared([s, i], [v, u], pressure);
                    }
                }
                uses[j].push((i, u));
            }
            let dot = now.key[i] / 16;
            for &s in outputs[dot].iter().rev() {
                if i - s >= c.max {
                    break;
                }
                let pressure = halo[s] + halo[i];
                if pressure != 0 {
                    scan.reduction(s, i, pressure);
                }
            }
            outputs[dot].push(i);
        }
        scan.sites.sort_unstable();
        let mut used = std::collections::BTreeSet::new();
        Ok(scan
            .sites
            .into_iter()
            .filter_map(|(Reverse(weight), a, b, start, end)| {
                used.insert((a, b)).then_some(Site {
                    start,
                    end,
                    weight,
                    ops: Some([a, b]),
                })
            })
            .take(c.support)
            .collect())
    }
}
