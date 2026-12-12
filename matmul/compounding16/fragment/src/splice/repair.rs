//! Try an assignment with relaxed cuts inside a neighborhood of the
//! handoff. Its intermediate score is a search estimate only. A window
//! containing every capacity violation must be resynthesized and checked.
use super::{assign, mix, splice, Frame, Plan, Port, Scanner, Vertex};
use crate::{apply, solve, Config, Trace, N};
use serde_json::{json, Value};
use sutro16::Program;

#[derive(Clone, Copy)]
pub struct Repair {
    /// Number of candidate handoffs materialized per donor pair.
    pub attempts: usize,
    /// Number of instructions exempt from pricing constraints on each side.
    pub pad: usize,
    /// Product width for a single resynthesis.
    pub width: usize,
    /// Additional cost allowed before resynthesis. Zero screens for
    /// provisional strict improvements only when the outer search is strict.
    pub slack: i32,
    /// With a positive count, keep the crossover feasible and test
    /// this many starts near the affected lifetimes instead.
    pub endpoints: usize,
    /// Reoptimize up to this many tier pairs before endpoint repair.
    pub flow: usize,
    pub delay: u8,
    pub cfg: Config,
}
impl Default for Repair {
    fn default() -> Self {
        Self {
            attempts: 12,
            pad: 9,
            width: 10,
            slack: 0,
            endpoints: 0,
            flow: 0,
            delay: 1,
            cfg: Config {
                width: 160,
                span: 7,
                mode: crate::reserve::OCCUPIED | crate::timing::BOUNDARY_COPIES,
                ..Default::default()
            },
        }
    }
}

fn different(a: Vertex<'_>, b: Vertex<'_>, before: bool) -> bool {
    let n = if before {
        a.cut.min(b.cut)
    } else {
        (a.frame.p.ops.len() - a.cut).min(b.frame.p.ops.len() - b.cut)
    };
    let pair = |v: Vertex<'_>, j| {
        let i = N + if before { v.cut - 1 - j } else { v.cut + j };
        (v.frame.tags[i], v.frame.p.tiers[i])
    };
    (0..n.min(16)).any(|j| pair(a, j) != pair(b, j))
}

impl Scanner {
    pub(super) fn relaxed(
        &mut self,
        a: Vertex<'_>,
        b: Vertex<'_>,
        reverse: bool,
        cost: i32,
        mut ports: Vec<Port>,
    ) {
        let Some(c) = self.repair else {
            return;
        };
        let bucket = a.prefix().arithmetic / 16;
        let old = &self.bins[bucket];
        let limit = (self.limit + c.slack + i32::from(c.endpoints > 0))
            .min(old.as_ref().map_or(i32::MAX, |q| q.1.fee + 1));
        let pad = if c.endpoints > 0 { 0 } else { c.pad };
        if ports.is_empty() && (cost >= limit || !different(a, b, true) || !different(a, b, false))
        {
            return;
        }
        let x = Vertex {
            cut: a.cut.saturating_sub(pad),
            ..a
        };
        let y = Vertex {
            cut: b.cut.saturating_add(pad).min(b.frame.p.ops.len()),
            ..b
        };
        let Some((fee, assignment)) =
            assign::choose(x, y, &mut ports, cost, limit, self.opt, &mut self.stats)
        else {
            return;
        };
        let plan = Plan {
            fee,
            cuts: (a.cut, b.cut),
            reverse,
            ports,
            assignment,
        };
        let rank = if c.endpoints > 0 {
            super::endpoints::preference(a, b, &plan, c.cfg.seed)
        } else {
            mix(c.cfg.seed ^ ((a.cut as u64) << 32) ^ b.cut as u64 ^ u64::from(reverse))
        };
        if old
            .as_ref()
            .is_some_and(|(v, p)| (p.fee, *v) <= (fee, rank))
        {
            return;
        }
        self.stats.candidates += 1;
        self.bins[bucket] = Some((rank, plan));
    }

    pub(super) fn repair(
        &mut self,
        l: &Frame,
        r: &Frame,
    ) -> Result<Option<(Program, Value)>, String> {
        let Some(c) = self.repair else {
            return Ok(None);
        };
        let mut rows = std::mem::take(&mut self.bins)
            .into_iter()
            .flatten()
            .collect::<Vec<_>>();
        rows.sort_unstable_by_key(|(rank, p)| (p.fee, *rank));
        for (_, plan) in rows.into_iter().take(c.attempts) {
            self.stats.attempts += 1;
            if c.endpoints > 0 {
                if let Some(result) = self.follow(l, r, plan, c)? {
                    return Ok(Some(result));
                }
                continue;
            }
            let center = plan.cuts.0;
            let fee = plan.fee;
            let (q, mut report) = splice(l, r, plan, false)?;
            let t = Trace::build(&q, false)?
                .with_delay(c.delay)
                .with_forks(true)
                .with_late_exports(true);
            let mut first = center;
            let mut last = center;
            let mut gaps = 0;
            for (k, free) in t.free.iter().enumerate() {
                if free.iter().any(|&v| v < 0) {
                    first = first.min(k);
                    last = last.max(k);
                    gaps += 1;
                }
            }
            if gaps == 0 && fee < self.limit {
                q.emit()?;
                self.stats.updates += 1;
                return Ok(Some((q, report)));
            }
            let at = t.mul.partition_point(|p| p.at < center);
            let mut starts =
                (at.saturating_sub(c.width)..=at.min(t.mul.len() - c.width)).collect::<Vec<_>>();
            starts.sort_by_key(|&u| (2 * u + c.width).abs_diff(2 * at));
            for start in starts {
                let Some(f) = t.extract_with(start, start + c.width, c.cfg.mode) else {
                    continue;
                };
                if f.lo >= first || f.hi <= last {
                    continue;
                }
                let cfg = Config {
                    extra: self.limit - fee - 1,
                    ..c.cfg
                };
                let (patch, work) = solve(&f, cfg)?;
                self.stats.solves += 1;
                self.stats.expanded += work.expanded;
                if let Some(patch) = patch {
                    let child = apply(&q, vec![&patch])?;
                    let score = child.score() as i32;
                    if score >= self.limit {
                        return Err("repair exceeded crossover budget".into());
                    }
                    report["repair"] = json!({"provisional":fee,"violations":gaps,"range":[first,last],
                        "start":start,"window":[f.lo,f.hi],"saving":patch.gain,
                        "expanded":work.expanded,"limited":work.limited});
                    report["score"] = json!(score);
                    self.stats.updates += 1;
                    return Ok(Some((child, report)));
                }
                break;
            }
        }
        Ok(None)
    }
}
