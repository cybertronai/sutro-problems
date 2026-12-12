//! Test overlapping windows before and after the walk's carry step.
//! Use cheap input reuse features and a per-walk sampling cache. A cache
//! hit skips a candidate only for this heuristic. All accepted patches
//! still go through recoloring and symbolic verification from scratch.
use crate::regions::bills;
use crate::revisit::candidates;
use serde_json::{json, Value};
use std::cmp::Reverse;
use std::collections::HashSet;
use sutro16::{sha256, Program};
use sutro_copy_search::Mt;
use sutro_fragment::{apply, cache::motif, reserve, solve, timing, walk, Config, Trace, VARIED};

#[derive(Default)]
struct Counts {
    sampled: usize,
    repeats: usize,
    solved: usize,
    priced: usize,
    clipped: usize,
    expanded: usize,
}

#[derive(Clone, Copy)]
struct Mode {
    before: bool,
    after: bool,
    reuse: bool,
    random: bool,
    limit: usize,
    width: usize,
    beam: usize,
    adaptive: bool,
}
impl Mode {
    fn select(arm: &str) -> Result<Self, String> {
        let base = Self {
            before: true,
            after: true,
            reuse: true,
            random: false,
            limit: 46,
            width: 12,
            beam: 220,
            adaptive: false,
        };
        Ok(match arm {
            "rescan" => base,
            "rescan_even" => Self {
                reuse: false,
                random: true,
                ..base
            },
            "rescan_carry" => Self {
                before: false,
                ..base
            },
            "rescan_first" => Self {
                after: false,
                ..base
            },
            "rescan_deep" => Self {
                limit: 18,
                beam: 1250,
                ..base
            },
            "rescan_varied" => Self {
                limit: 36,
                adaptive: true,
                ..base
            },
            "rescan_far" => Self {
                limit: 26,
                width: 14,
                beam: 250,
                ..base
            },
            "rescan_flat" => Self {
                reuse: false,
                ..base
            },
            _ => return Err(format!("unrecognized rescan {arm}")),
        })
    }
}

/// All arms can be evaluated on the *same* cached set of walk frames.
/// They do not consume any draws in the original proposal sequence.
pub fn run(
    s: &walk::study::Study,
    c: walk::Options,
    arm: &str,
) -> Result<(Program, Value), String> {
    let mode = Mode::select(arm)?;
    let limit = mode.limit / if mode.before && mode.after { 2 } else { 1 };
    let mut best = s.program.score();
    let mut winner = None;
    let mut hit = Value::Null;
    let mut n = Counts::default();
    let mut seen = HashSet::new();
    let points = s.snapshots().collect::<Vec<_>>();
    for (i, &(pass, before, _, priced)) in points.iter().enumerate() {
        let after = points.get(i + 1).map(|p| p.1).unwrap_or(&s.program);
        for (stage, base, next, active) in [
            (0usize, before, priced, mode.before),
            (1, priced, after, mode.after),
        ] {
            if !active || base == next || next.score() < best {
                continue;
            }
            let key = c.cfg.seed ^ 180980322 ^ (pass as u64 * 112411) ^ (stage as u64 * 50003);
            let mut rng = Mt::python(key);
            let width = if mode.adaptive {
                [10usize, 11, 12, 12, 13, 14][rng.below(6)]
            } else {
                mode.width
            };
            let starts = candidates(
                &bills(base)?,
                &bills(next)?,
                width,
                3328,
                &mut rng,
                mode.random,
            );
            let t = Trace::new(next)?
                .with_delay(c.delay)
                .with_forks(c.forks)
                .with_late_exports(c.late);
            let mut pool = vec![];
            for (ix, start) in starts.into_iter().enumerate() {
                let Some(f) = t.extract_with(start, start + width, c.cfg.mode) else {
                    continue;
                };
                let m = motif(&f);
                n.sampled += 1;
                if seen.contains(&m.key) {
                    n.repeats += 1;
                    continue;
                }
                let [a, b] = m.reuse;
                let bonus = if mode.reuse {
                    let both = (a.min(3) * b.min(3)).min(4);
                    let value = (a + b).min(10) + 2 * both;
                    (value * 6 + m.excess.clamp(0, 20) + rng.below(46) as i32
                        - (ix.min(120) as i32) / 2) as i64
                } else {
                    -(ix as i64)
                };
                pool.push((Reverse(bonus), ix, start, m, f));
                if pool.len() >= limit * 4 {
                    break;
                }
            }
            pool.sort_unstable_by_key(|x| (x.0, x.1));
            let mut count = 0;
            for (_, _, start, m, f) in pool {
                if !seen.insert(m.key) {
                    n.repeats += 1;
                    continue;
                }
                let cfg = Config {
                    extra: -1,
                    span: 0,
                    width: mode.beam,
                    pressure: 90,
                    jitter: 19,
                    seed: (m.key ^ key).rotate_left(17),
                    ..c.cfg
                };
                let (edit, stats) = solve(&f, cfg)?;
                n.solved += 1;
                n.priced += usize::from(stage == 0);
                n.clipped += usize::from(stats.limited > 0);
                n.expanded += stats.expanded;
                count += 1;
                if let Some(e) = edit {
                    let mut q = apply(next, vec![&e])?;
                    let direct = q.verify()?;
                    if e.gain <= 0 || direct + e.gain as usize != next.score() {
                        return Err("rescan accounting mismatch".into());
                    }
                    let flow = sutro16::flow::improve(&mut q, 1, 31, 2)?;
                    let score = q.verify()?;
                    q.addresses()?;
                    if direct != score + flow.savings {
                        return Err("rescan flow mismatch".into());
                    }
                    if score < best {
                        hit = json!({"pass":pass,"phase":if stage==0{"priced"}else{"after"},"start":start,"width":width,
                            "probe":cfg.seed,"precursor":sha256(&next.emit()?),"ops":[f.lo,f.hi],"reuse":m.reuse,"excess":m.excess,"limited":stats.limited,"flow":flow.savings,"gain":e.gain});
                        best = score;
                        winner = Some(q);
                    }
                }
                if count == limit {
                    break;
                }
            }
            if winner.is_some() {
                break;
            }
        }
        if winner.is_some() {
            break;
        }
    }
    let report = json!({"probes":n.solved,"priced":n.priced,"clipped":n.clipped,"sampled":n.sampled,"expanded":n.expanded,
        "repeats":n.repeats,"limit":mode.limit,"beam":mode.beam,"original":s.program.score(),"gain":s.program.score()-best,"hit":hit});
    Ok((winner.unwrap_or_else(|| s.program.clone()), report))
}

pub fn search(p: &Program, c: walk::Options, arm: &str) -> Result<(Program, Value), String> {
    let s = walk::study::inspect(p, c, 0)?;
    let (q, summary) = run(&s, c, arm)?;
    let mut report = s.report;
    report["rescan"] = summary;
    Ok((q, report))
}

pub fn settings(seed: u64, steps: usize) -> walk::Options {
    walk::Options {
        cfg: Config {
            seed,
            width: 170,
            span: 0,
            pressure: 30,
            mode: walk::band(3328, 4096)
                | walk::sample(6)
                | walk::CHAIN
                | VARIED
                | reserve::JOINT_BOUND
                | timing::BOUNDARY_COPIES
                | timing::POOL_OUTPUTS
                | timing::sum_relays(1),
            ..Config::default()
        },
        steps,
        width: 6,
        mask: 839151624,
        polish: 10,
        targets: 115,
        flow: 6,
        focus: 263,
        delay: 1,
        late: true,
        through: true,
        forks: true,
        ..Default::default()
    }
}
