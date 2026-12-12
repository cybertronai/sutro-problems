//! Choose one exterior tier and expose a few of its old intervals
//! to the mobile tier pair. The old graph can be overfull. Favor
//! intervals which cover overdrawn cuts, then slots around endpoints.
use super::{mix, Plan, Trace, N, T};
use sutro16::{Code, Program};

#[derive(Clone, Copy, Debug)]
pub struct Lending {
    /// Up to three nonoverlapping paths through the chosen exterior tier.
    pub width: usize,
    /// Zero chooses a donor based on disputed cuts and switch endpoints.
    pub donor: usize,
    /// 1 products, 2 other arithmetic, 4 inputs, 8 favor switch endpoints,
    /// 16 restrict to overdrawn cuts and 32 prefer high read counts.
    pub mask: usize,
}
impl Default for Lending {
    fn default() -> Self {
        Self {
            width: 0,
            donor: 0,
            mask: 15,
        }
    }
}
impl Lending {
    pub(super) fn check(self) -> bool {
        self.width <= 3 && (self.donor == 0 || (3..T).contains(&self.donor)) && self.mask < 64
    }
    pub(super) fn priorities(self, t: &Trace<'_>, p: &Plan, count: usize) -> Vec<usize> {
        if self.donor != 0 {
            return vec![self.donor];
        }
        let mut rank = [0usize; T];
        for &(l, r, z) in &p.bad {
            rank[z] += (r - l) * 1024
        }
        for s in &p.switches {
            if s.gain != 0 || s.impact.is_some() {
                for v in [s.x, s.y] {
                    rank[t.p.tiers[v]] += 1 + s.gain.unsigned_abs() as usize
                }
            }
        }
        let mut candidates = (3..T)
            .filter(|&z| rank[z] != 0 || z <= 8)
            .collect::<Vec<_>>();
        candidates.sort_by_key(|&z| (std::cmp::Reverse(rank[z]), z));
        candidates.truncate(count);
        candidates
    }
    pub(super) fn prepare(
        self,
        t: &Trace<'_>,
        p: &Plan,
        z: usize,
    ) -> Result<(Program, usize, usize), String> {
        let mut q = t.p.clone();
        let label = (3..T)
            .rev()
            .find(|&v| v != z && !q.tiers.contains(&v))
            .ok_or("no unused loan label")?;
        let n = q.ops.len() + 1;
        let mut amount = vec![0u64; n + 1];
        for i in 0..n {
            let f = t.free[i];
            amount[i + 1] =
                amount[i] + u64::from(f[1] < 0 || f[2] < 0) + 1024 * u64::from(f[z] < 0);
        }
        let mut endpoints = vec![false; q.tiers.len()];
        if self.mask & 8 != 0 {
            for s in &p.switches {
                if s.gain != 0 || s.impact.is_some() {
                    endpoints[s.x] = true;
                    endpoints[s.y] = true;
                }
            }
        }
        let mut heads = vec![vec![]; n + 1];
        for (u, &(s, e, reads)) in t.live.iter().enumerate() {
            if q.tiers[u] != z {
                continue;
            }
            let kind = if t.tags[u] >> 31 != 0 {
                4
            } else if q.ops[u - N].code == Code::Mul {
                1
            } else {
                2
            };
            let points = amount[e] - amount[s];
            if self.mask & kind == 0 || self.mask & 16 != 0 && points == 0 && !endpoints[u] {
                continue;
            }
            let reward = 1
                + u64::from(endpoints[u]) * 100_000
                + points * 1000
                + (mix(p.key ^ u as u64) & 31)
                + if self.mask & 32 != 0 {
                    128 * reads as u64
                } else {
                    0
                };
            heads[s].push((e, u, reward));
        }
        let mut lifted = 0;
        for _ in 0..self.width {
            let mut value = vec![0; n + 1];
            let mut take = vec![None; n + 1];
            for i in 0..n {
                if value[i + 1] < value[i] {
                    value[i + 1] = value[i];
                    take[i + 1] = None;
                }
                for &(e, u, w) in &heads[i] {
                    if q.tiers[u] == z && value[e] < value[i] + w {
                        value[e] = value[i] + w;
                        take[e] = Some(u)
                    }
                }
            }
            let mut k = n;
            while k > 0 {
                if let Some(u) = take[k] {
                    q.tiers[u] = label;
                    lifted += 1;
                    k = t.live[u].0;
                } else {
                    k -= 1
                }
            }
        }
        Ok((q, label, lifted))
    }
}
