//! Prefer windows where a read just made dearer has a nearby
//! substitute. The source of a copy and the product reading the copy
//! can lie on different sides of either boundary.
use super::{mix, Cycle, Settings, Trace, N};
use std::cmp::Reverse;
use std::collections::BTreeSet;
use sutro16::Code;

pub(super) struct Index {
    rank: Vec<usize>,
    users: Vec<Vec<(usize, usize)>>,
}
impl Index {
    pub fn new(t: &Trace<'_>) -> Self {
        let mut rank = vec![0; t.p.ops.len() + 2];
        let mut users = vec![vec![]; N];
        let mut count = 0;
        for (i, op) in t.p.ops.iter().enumerate() {
            rank[i] = count;
            if op.code == Code::Mul {
                for u in [op.a, op.b] {
                    users[t.tags[u] as usize & (N - 1)].push((count, u))
                }
                count += 1;
            }
        }
        rank[t.p.ops.len()..].fill(count - 1);
        Self { rank, users }
    }
    pub fn windows(&self, t: &Trace<'_>, d: &Cycle, c: Settings) -> Vec<Site> {
        if let Some([start, end]) = c.window {
            return vec![Site {
                start,
                end,
                priority: 1,
            }];
        }
        let [z, w] = c.tiers;
        let mut links = vec![];
        for &v in &d.changed {
            let higher = t.p.tiers[v] == z;
            if !higher && c.sites & 8 == 0 {
                continue;
            }
            let raw = t.tags[v] >> 31 != 0;
            let (s, e, _) = t.live[v];
            if c.sites & 4 != 0 {
                links.push((self.rank[s].min(4095), self.rank[s].min(4095), 8));
                links.push((self.rank[e - 1].min(4095), self.rank[e - 1].min(4095), 8));
            }
            for &i in &t.reads[v] {
                let r = self.rank[i].min(4095);
                let op = t.p.ops[i];
                if c.sites & 1 != 0 {
                    links.push((r, r, if higher { 24 } else { 9 }));
                }
                if !raw || c.sites & 2 == 0 || op.code != Code::Mul {
                    continue;
                }
                let symbol = t.tags[v] as usize & (N - 1);
                for &(other, u) in &self.users[symbol] {
                    let gap = other.abs_diff(r);
                    if gap >= c.max || u == v {
                        continue;
                    }
                    let price = if d.changed.binary_search(&u).is_ok() {
                        z + w - t.p.tiers[u]
                    } else {
                        t.p.tiers[u]
                    };
                    let now = if higher { w } else { z };
                    if now <= price && c.sites & 16 == 0 {
                        continue;
                    }
                    let benefit = now.saturating_sub(price).min(16);
                    let weight = (benefit + 1) * (c.max + 4 - gap) * 6;
                    links.push((r.min(other), r.max(other), weight));
                }
            }
        }
        let mut candidates = vec![];
        for (a, b, weight) in links {
            for width in c.min.max(1 + b - a)..=c.max {
                let low = (b + 1).saturating_sub(width);
                let high = a.min(4096 - width);
                for start in low..=high {
                    let r = mix(c.seed ^ d.key ^ (start as u64) << 24 ^ width as u64);
                    let center = usize::from(start == low || start == high);
                    let value = weight * (96 + (r as usize & 255) + 32 * center);
                    candidates.push((Reverse(value), start, start + width));
                }
            }
        }
        candidates.sort_unstable();
        let mut used = BTreeSet::new();
        candidates
            .into_iter()
            .filter_map(|(Reverse(priority), start, end)| {
                used.insert((start, end)).then_some(Site {
                    start,
                    end,
                    priority,
                })
            })
            .take(c.probes)
            .collect()
    }
}
#[derive(Clone, Copy, Debug)]
pub(super) struct Site {
    pub start: usize,
    pub end: usize,
    pub priority: usize,
}
