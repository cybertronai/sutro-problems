//! After a feasible crossing, look for a saving near the edges of the
//! affected lifetimes, even if they are far from the cut itself.
use super::{mix, splice, Frame, Plan, Repair, Scanner, Vertex};
use crate::{apply, solve, Config, Trace, N};
use serde_json::{json, Value};
use std::collections::BTreeSet;
use sutro16::Program;

pub(super) fn preference(a: Vertex<'_>, b: Vertex<'_>, p: &Plan, seed: u64) -> u64 {
    let mut urgency = 0u64;
    let mut sides = 0u8;
    for (i, u) in p.ports.iter().enumerate() {
        let earlier = p.assignment & (1 << i) != 0;
        let gap = if earlier {
            a.cut - a.frame.live[u.left].0
        } else {
            b.frame.live[u.right].1 - b.cut
        };
        sides |= if earlier { 1 } else { 2 };
        let weight = 10u64.saturating_sub(u.a.min(u.b) as u64);
        urgency += (weight + 1) * (14 - (gap + 1).ilog2().min(13) as u64);
        urgency += u64::from(u.joined > 0) * 40;
    }
    urgency += u64::from(sides == 3) * 100;
    let noise = mix(seed ^ ((a.cut as u64) << 32) ^ b.cut as u64 ^ u64::from(p.reverse));
    u64::MAX - (urgency + 1) * (noise >> 20)
}

impl Scanner {
    pub(super) fn follow(
        &mut self,
        left: &Frame,
        right: &Frame,
        plan: Plan,
        c: Repair,
    ) -> Result<Option<(Program, Value)>, String> {
        let (a, b) = if plan.reverse {
            (right, left)
        } else {
            (left, right)
        };
        let (l, r) = plan.cuts;
        let fee = plan.fee;
        let mut pairs = BTreeSet::new();
        let mut changed = Vec::new();
        for p in &plan.ports {
            changed.push(p.left);
            let low = p.a.min(p.b);
            let high = p.a.max(p.b);
            if low != high {
                pairs.insert((low, high));
            }
            for z in [low, high] {
                if z > 1 {
                    pairs.insert((z - 1, z));
                }
                if z < 31 {
                    pairs.insert((z, z + 1));
                }
            }
        }
        let (mut q, mut report) = splice(left, right, plan, true)?;
        if q == a.p || q == b.p {
            return Ok(None);
        }
        let mut rotations = vec![];
        if c.flow > 0 {
            let selected = pairs.into_iter().take(c.flow).collect::<Vec<_>>();
            rotations = sutro16::flow::walk(&mut q, &selected, 0, |_| 0)?;
        }
        let cost = q.score() as i32;
        report["endpoints"] = json!({"cross":fee,"rotations":rotations,"after_flow":cost});
        if cost < self.limit {
            q.emit()?;
            self.stats.updates += 1;
            report["score"] = json!(cost);
            return Ok(Some((q, report)));
        }
        let t = Trace::new(&q)?
            .with_delay(c.delay)
            .with_forks(true)
            .with_late_exports(true);
        let mut weights = vec![0u64; t.mul.len()];
        for (i, m) in t.mul.iter().enumerate() {
            for k in m.at..=m.at + 1 {
                let old = if k < l {
                    a.room.row(k)
                } else {
                    b.room.row(k - l + r)
                };
                for (z, &prior) in old.iter().enumerate().take(9).skip(1) {
                    if t.free[k][z] > prior {
                        weights[i] += (9 - z) as u64;
                    }
                }
            }
        }
        let mut mark = |at: usize, weight: u64| {
            let i = t.mul.partition_point(|p| p.at < at).min(t.mul.len() - 1);
            weights[i] += weight;
        };
        mark(l, 40);
        for id in changed {
            if id >= N {
                mark(id - N, 14);
            }
            for &at in &t.reads[id] {
                mark(at, 10);
            }
        }
        let mut starts = weights
            .windows(c.width)
            .enumerate()
            .filter_map(|(start, w)| {
                let weight = w.iter().sum::<u64>();
                if weight == 0 {
                    return None;
                }
                let key = mix(c.cfg.seed ^ ((l as u64) << 32) ^ start as u64);
                Some((std::cmp::Reverse(weight * (1 + (key % 5))), start))
            })
            .collect::<Vec<_>>();
        starts.sort_unstable();
        let cfg = Config {
            extra: self.limit - cost - 1,
            ..c.cfg
        };
        for (_, start) in starts.into_iter().take(c.endpoints) {
            let Some(f) = t.extract_with(start, start + c.width, cfg.mode) else {
                continue;
            };
            let (patch, work) = solve(&f, cfg)?;
            self.stats.solves += 1;
            self.stats.expanded += work.expanded;
            if let Some(patch) = patch {
                let child = apply(&q, vec![&patch])?;
                let score = child.score() as i32;
                if score >= self.limit {
                    return Err("endpoint search exceeded budget".into());
                }
                report["repair"] = json!({"start":start,"window":[f.lo,f.hi],
                    "saving":patch.gain,"limited":work.limited});
                report["score"] = json!(score);
                self.stats.updates += 1;
                return Ok(Some((child, report)));
            }
        }
        Ok(None)
    }
}
