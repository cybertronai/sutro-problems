//! Look for short-lived opportunities in a full trajectory. A change to a
//! raw copy can expose a reorder only until the *next* equal-cost rewrite.
//! Inspect all three phases, independent of the mutation's RNG, accounting
//! for the lifetime of inputs read by each (output, k) product. Only use
//! these scores for sampling. Replay and validate any patch on its exact IR.
use crate::regions::{bills, Bill};
use serde_json::{json, Value};
use std::cmp::Reverse;
use std::collections::HashSet;
use sutro16::{sha256, Program};
use sutro_copy_search::Mt;
use sutro_fragment::{apply, cache::motif, reserve, solve, timing, walk, Config, Trace, VARIED};

#[derive(Clone, Copy, Default)]
struct Charge {
    bill: Bill,
    position: usize,
    origins: [usize; 2],
}

struct Point<'a> {
    pass: usize,
    phase: usize,
    program: &'a Program,
    terms: Vec<Charge>,
    order: Vec<usize>,
}
impl<'a> Point<'a> {
    fn new(pass: usize, phase: usize, p: &'a Program) -> Result<Self, String> {
        let lives = p.lives();
        let mut terms: Vec<_> = bills(p)?
            .into_iter()
            .map(|bill| Charge {
                bill,
                ..Default::default()
            })
            .collect();
        let mut order = vec![usize::MAX; p.ops.len()];
        for (k, v) in terms.iter().enumerate() {
            order[v.bill.tick - 512] = k
        }
        order.retain(|&k| k != usize::MAX);
        // Index in products, not operations. Inserting a copy well before
        // a product does not by itself change any lifetime fingerprints.
        let mut at = vec![0; p.ops.len() + 2];
        for &k in &order {
            at[terms[k].bill.tick - 511] = 1;
        }
        for k in 1..at.len() {
            at[k] += at[k - 1]
        }
        for (position, &k) in order.iter().enumerate() {
            let v = &mut terms[k];
            v.position = position;
            let op = &p.ops[v.bill.tick - 512];
            v.origins = [op.a, op.b].map(|id| {
                let (birth, retired, count) = lives[id];
                ((at[birth] * 4097 + at[retired]) * 32 + count) * 32 + p.tiers[id]
            });
        }
        Ok(Self {
            pass,
            phase,
            program: p,
            terms,
            order,
        })
    }
}
fn delta(x: Charge, y: Charge) -> i32 {
    2 * i32::from(x.position != y.position)
        + i32::from(x.bill.signature != y.bill.signature)
        + 3 * i32::from(x.origins[0] != y.origins[0])
        + 3 * i32::from(x.origins[1] != y.origins[1])
}
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
struct Weight {
    touched: i32,
    brief: i32,
    reversed: i32,
    rise: i32,
    soon: i32,
}
impl Weight {
    fn local(old: Charge, here: Charge, later: Charge) -> Self {
        let a = delta(old, here);
        let b = delta(here, later);
        Self {
            touched: a,
            soon: b,
            brief: a.min(b),
            reversed: if delta(old, later) == 0 { a } else { 0 },
            rise: here.bill.cost - old.bill.cost,
        }
    }
    fn update(&mut self, w: Self, sign: i32) {
        self.touched += sign * w.touched;
        self.brief += sign * w.brief;
        self.reversed += sign * w.reversed;
        self.rise += sign * w.rise;
        self.soon += sign * w.soon;
    }
    fn bias(&self) -> i32 {
        self.touched.min(20)
            + self.soon.min(10)
            + 4 * self.brief.min(10)
            + 3 * self.reversed.min(7)
            + 6 * self.rise.clamp(0, 7)
    }
}
fn rank(
    old: &Point,
    cur: &Point,
    next: &Point,
    width: usize,
    arm: &str,
    rng: &mut Mt,
) -> Vec<(Reverse<i32>, u32, usize)> {
    let weights: Vec<_> = cur
        .order
        .iter()
        .map(|&k| Weight::local(old.terms[k], cur.terms[k], next.terms[k]))
        .collect();
    let mut scores = Vec::with_capacity(weights.len());
    let mut w = Weight::default();
    for (i, &item) in weights.iter().enumerate() {
        w.update(item, 1);
        if i >= width {
            w.update(weights[i - width], -1)
        }
        if i + 1 < width || w.touched == 0 {
            continue;
        }
        let start = i + 1 - width;
        // Draw for every changed window before applying the region filter.
        // The two random arms thus share an ordering on the overlap.
        if matches!(arm, "turns_random" | "turns_edge_random") {
            let priority = (rng.next() >> 1) as i32;
            let tie = rng.next();
            if arm != "turns_edge_random" || start < 800 || i >= 3296 {
                scores.push((Reverse(priority), tie, start));
            }
            continue;
        }
        if matches!(arm, "turns_edges" | "similar_ends") && start >= 800 && i < 3296 {
            continue;
        }
        let center = &weights[start + width / 2];
        let value = if arm == "turns_even" {
            0
        } else {
            w.bias() + 2 * center.touched + 3 * center.brief
        };
        scores.push((Reverse(value + rng.below(61) as i32), rng.next(), start));
    }
    scores.sort_unstable();
    scores
}

pub fn search(p: &Program, c: walk::Options, arm: &str) -> Result<(Program, Value), String> {
    let s = walk::study::inspect(p, c, 0)?;
    let (program, extra) = Trajectory::new(p, &s)?.run(c, arm)?;
    let mut report = s.report;
    report["turns"] = extra;
    Ok((program, report))
}

/// Identical mutations and tier prices for each of the recheck policies.
/// The full product range is sampled by the underlying walk.
pub fn settings(seed: u64, steps: usize) -> walk::Options {
    let mut c = crate::rescan::settings(seed, steps);
    c.cfg.mode &= !walk::band(3328, 4096);
    c.mask |= walk::PROJECT | walk::ALIASES | walk::MARGINAL | walk::SHORTLIST;
    c
}

pub struct Trajectory<'a> {
    path: Vec<Point<'a>>,
    end: &'a Program,
}
impl<'a> Trajectory<'a> {
    pub fn new(p: &'a Program, s: &'a walk::study::Study) -> Result<Self, String> {
        let mut path = vec![Point::new(0, 0, p)?];
        let steps = s.snapshots().collect::<Vec<_>>();
        for (i, &(pass, _, edited, priced)) in steps.iter().enumerate() {
            let after = steps.get(i + 1).map(|p| p.1).unwrap_or(&s.program);
            for (j, state) in [edited, priced, after].into_iter().enumerate() {
                if path.last().unwrap().program != state {
                    path.push(Point::new(pass, j + 1, state)?);
                }
            }
        }
        Ok(Self {
            path,
            end: &s.program,
        })
    }

    pub(crate) fn alternatives(
        groups: &'a [crate::subsets::Alternative<'a>],
        end: &'a Program,
    ) -> Result<Self, String> {
        let mut path = vec![];
        for g in groups {
            path.push(Point::new(g.pass, 0, g.original)?);
            if &g.some != g.original {
                path.push(Point::new(g.pass, 1, &g.some)?);
            }
            if g.some != g.priced {
                path.push(Point::new(g.pass, 2, &g.priced)?);
            }
            path.push(Point::new(g.pass, 0, g.after)?);
        }
        Ok(Self { path, end })
    }
    pub fn run(&self, c: walk::Options, arm: &str) -> Result<(Program, Value), String> {
        let path = &self.path;
        let mut cursor = 0;
        let mut hits = 0;
        let mut clipped = 0;
        let mut expanded = 0;
        let mut seen = HashSet::new();
        let mut best = self.end.score();
        let mut winner = None;
        let mut result = Value::Null;
        let mut counts = [0usize; 3];
        let mut frames = [0usize; 3];
        let similar = arm.starts_with("similar");
        let (quota, beam) = match arm {
            "turns_deep" => (8, 1160),
            "turns_wide" => (12, 355),
            "turns_quick" => (24, 127),
            "turns_edits" => (52, 340),
            "similar_edits" => (48, 330),
            "similar_only" => (16, 310),
            n if n.starts_with("sets_") => (26, 280),
            _ => (18, 271),
        };
        for i in 1..path.len() {
            let cur = &path[i];
            let prev = &path[i - 1];
            let next = &path[(i + 1).min(path.len() - 1)];
            if cur.phase == 0 || (matches!(arm, "turns_edits" | "similar_edits") && cur.phase != 1)
            {
                continue;
            }
            if cur.program.score() > best + 3 {
                continue;
            }
            frames[cur.phase - 1] += 1;
            let seed =
                c.cfg.seed ^ 91756279 ^ (cur.pass as u64 * 772181) ^ (cur.phase as u64 * 2599);
            let mut rng = Mt::python(seed);
            let width = match arm {
                "turns_wide" => [13, 14, 15][rng.below(3)],
                _ if similar => [10, 11, 12, 13, 13, 13][rng.below(6)],
                "turns_quick" => [8, 9, 10, 11][rng.below(4)],
                _ => [10, 11, 12, 12, 13][rng.below(5)],
            };
            let ranks = rank(prev, cur, next, width, arm, &mut rng);
            let option = if arm == "turns_relays" {
                timing::relays(1) | timing::sum_relays(2)
            } else {
                timing::sum_relays(1)
            };
            let mode = VARIED
                | reserve::JOINT_BOUND
                | timing::BOUNDARY_COPIES
                | timing::POOL_OUTPUTS
                | option;
            let trace = Trace::new(cur.program)?
                .with_delay(c.delay)
                .with_forks(true)
                .with_late_exports(true)
                .with_alias_slots(6);
            let mut pool = vec![];
            let mut taken = [false; 4096];
            for (Reverse(rank), _, start) in ranks {
                if taken[start]
                    && !matches!(arm, "turns_even" | "turns_random" | "turns_edge_random")
                {
                    continue;
                }
                let Some(f) = trace.extract_with(start, start + width, mode) else {
                    continue;
                };
                let m = motif(&f);
                cursor += 1;
                if seen.contains(&m.key) {
                    hits += 1;
                    continue;
                }
                let [a, b] = m.reuse;
                let bonus = if matches!(arm, "turns_even" | "turns_random" | "turns_edge_random") {
                    0
                } else {
                    5 * (a + b).min(12) + 6 * a.min(3) * b.min(3) + m.excess.clamp(0, 30)
                };
                let value = if similar {
                    crate::similar::priority(&f, arm, rank, bonus)
                } else {
                    rank + bonus
                };
                pool.push((Reverse(value), start, m, f));
                taken[start.saturating_sub(2)..=start + 2].fill(true);
                if pool.len() == quota * if similar { 7 } else { 4 } {
                    break;
                }
            }
            pool.sort_unstable_by_key(|x| (x.0, x.1));
            let mut checked = 0;
            for (_, start, m, f) in pool {
                if !seen.insert(m.key) {
                    hits += 1;
                    continue;
                }
                let cfg = Config {
                    seed: (seed ^ m.key).rotate_left(21),
                    mode,
                    extra: -1,
                    span: 0,
                    width: beam,
                    jitter: 19,
                    pressure: 90,
                    ..c.cfg
                };
                let (edit, stats) = solve(&f, cfg)?;
                counts[cur.phase - 1] += 1;
                checked += 1;
                expanded += stats.expanded;
                clipped += usize::from(stats.limited > 0);
                if let Some(e) = edit {
                    let mut out = apply(cur.program, vec![&e])?;
                    let cost = out.verify()?;
                    if e.gain <= 0 || cost + e.gain as usize != cur.program.score() {
                        return Err("turns edit cost mismatch".into());
                    }
                    let flow = sutro16::flow::improve(&mut out, 1, 31, 2)?;
                    let score = out.verify()?;
                    if score + flow.savings != cost {
                        return Err("turns exchange cost mismatch".into());
                    }
                    out.addresses()?;
                    if score < best {
                        let precursor = cur.program.emit()?;
                        let digest = sha256(&precursor);
                        // A replay can retain the transient schedule for checking the
                        // winning local edit separately from the trajectory.
                        if let Some(dir) = std::env::var_os("SUTRO16_PRECURSORS") {
                            use std::io::Write;
                            let file = std::path::PathBuf::from(dir).join(format!("{digest}.ir"));
                            match std::fs::File::create_new(&file) {
                                Ok(mut f) => f
                                    .write_all(precursor.as_bytes())
                                    .map_err(|e| e.to_string())?,
                                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {}
                                Err(e) => return Err(format!("{}: {e}", file.display())),
                            }
                        }
                        result = json!({"pass":cur.pass,"phase":(["edited","priced","after"][cur.phase-1]),
                        "start":start,"width":width,"probe":cfg.seed,"precursor":digest,
                        "ops":[f.lo,f.hi],"reuse":m.reuse,"excess":m.excess,"limited":stats.limited,"flow":flow.savings,"gain":e.gain});
                        if similar {
                            result["similarity"] = crate::similar::describe(&f);
                        }
                        best = score;
                        winner = Some(out)
                    }
                }
                if checked >= quota {
                    break;
                }
            }
            if winner.is_some() {
                break;
            }
        }
        let report = json!({"frames":frames,"phases":counts,"probes":counts.iter().sum::<usize>(),
        "sampled":cursor,"repeats":hits,"clipped":clipped,"expanded":expanded,"gain":self.end.score()-best,
        "beam":beam,"limit":quota,"original":self.end.score(),"hit":result});
        Ok((winner.unwrap_or_else(|| self.end.clone()), report))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn short_lived_alias() {
        let old = Charge::default();
        let now = Charge {
            origins: [1, 0],
            ..old
        };
        let lasting = Weight::local(old, now, now);
        let instant = Weight::local(old, now, old);
        assert!(instant.bias() > lasting.bias());
        let mut w = Weight::default();
        w.update(lasting, 1);
        w.update(instant, 1);
        w.update(lasting, -1);
        assert_eq!(w, instant)
    }
}
