//! Isolate a single neutral output pair followed by a single strict
//! local rewrite. Every pair starts at the same fixed parent.
use super::{pairs, Config, Index, Problem, Solver, Trace};
use crate::sweep::Rng;
use crate::N;
use serde_json::{json, Value};
use sutro16::{sha256, Program};
#[derive(Clone, Copy, Debug)]
pub struct Probe {
    pub from: usize,
    pub to: usize,
    pub low: usize,
    pub high: usize,
    pub beam: usize,
    pub samples: usize,
    pub repetitions: usize,
    pub forks: bool,
    pub span: usize,
    pub delay: u8,
    pub left: usize,
    pub right: usize,
    pub fixed: u64,
    pub repair_seed: u64,
    pub pressure: i32,
}
pub struct Win {
    pub q: Program,
    pub bridge: Option<Program>,
    pub data: Value,
}
fn solve_at(
    p: &Program,
    b: Probe,
    start: usize,
    w: usize,
    cfg: sutro_fragment::Config,
) -> Result<Option<(Program, Value)>, String> {
    let tr = sutro_fragment::Trace::new(p)?
        .with_late_exports(true)
        .with_forks(b.forks)
        .with_delay(b.delay);
    let Some(f) = tr.extract(start, start + w) else {
        return Ok(None);
    };
    let Some(patch) = sutro_fragment::solve(&f, cfg)?.0 else {
        return Ok(None);
    };
    let q = sutro_fragment::apply(p, vec![&patch])?;
    Ok(Some((
        q,
        json!({"start":start,"width":w,"lo":patch.lo,"hi":patch.hi,"products":patch.order,"saving":patch.gain}),
    )))
}
pub fn search(p: &Program, c: Config, b: Probe) -> Result<Win, String> {
    let mut rng = Rng(c.seed);
    let mut list = pairs(c);
    rng.shuffle(&mut list);
    let tr = Trace::new(p)?;
    let index = Index::new(&tr);
    let mut solver = Solver::default();
    let mut attempts = 0;
    let mut prepared = 0;
    let mut follow = 0;
    let mut places = vec![vec![]; 256];
    for (i, &j) in tr.slots.iter().enumerate() {
        if i >= b.from && i < b.to + b.high - 1 {
            places[(tr.tags[j + N] >> 16) as usize].push(i)
        }
    }
    'pairs: for (pair, axis) in list {
        if attempts >= c.limit {
            break;
        }
        if b.left < 256 && !pair.contains(&b.left) || b.right < 256 && !pair.contains(&b.right) {
            continue;
        }
        if pair.iter().all(|&i| places[i].is_empty()) {
            continue;
        }
        let Some(problem) = Problem::new(&tr, &index, &pair, axis, c) else {
            continue;
        };
        let mut starts = vec![];
        for w in b.low..=b.high {
            for &out in &pair {
                for &slot in &places[out] {
                    for pos in
                        b.from.max((slot + 1).saturating_sub(w))..=slot.min(b.to - 1).min(4096 - w)
                    {
                        starts.push((pos, w))
                    }
                }
            }
        }
        starts.sort_unstable();
        starts.dedup();
        if starts.is_empty() {
            continue;
        }
        for _ in 0..b.repetitions {
            if attempts >= c.limit {
                break 'pairs;
            }
            attempts += 1;
            let seed = if b.fixed != 0 { b.fixed } else { rng.next() };
            let mut local = Rng(seed);
            let Some(plan) = solver.search(
                &problem,
                Config {
                    strict: false,
                    seed,
                    ..c
                },
            ) else {
                continue;
            };
            if plan.gain == 0 && plan.moved == 0 {
                continue;
            }
            let mut mid = p.clone();
            let details = problem.apply(&mut mid, &plan);
            if mid.verify()? as i32 + plan.gain != p.score() as i32 {
                return Err("isolated pair charge failed".into());
            }
            mid.addresses()?;
            prepared += 1;
            if plan.gain > 0 {
                return Ok(Win {
                    q: mid,
                    bridge: None,
                    data: json!({"trials":attempts,"prepared":prepared,"follow":follow,"pair":details,"seed":seed}),
                });
            }
            let after = sutro_fragment::Trace::new(&mid)?
                .with_late_exports(true)
                .with_forks(b.forks)
                .with_delay(b.delay);
            let mut order = starts.clone();
            local.shuffle(&mut order);
            if b.samples > 0 {
                order.truncate(b.samples)
            }
            for (pos, w) in order {
                let Some(tile) = after.extract(pos, pos + w) else {
                    continue;
                };
                follow += 1;
                let cfg = sutro_fragment::Config {
                    width: b.beam,
                    span: b.span,
                    choices: c.choices,
                    jitter: 22,
                    seed: if b.repair_seed == 0 {
                        local.next()
                    } else {
                        b.repair_seed
                    },
                    extra: -1,
                    pressure: if b.pressure < 0 {
                        local.pick(&[20, 40, 60, 90])
                    } else {
                        b.pressure
                    },
                    ..Default::default()
                };
                let Some(patch) = sutro_fragment::solve(&tile, cfg)?.0 else {
                    continue;
                };
                let q = sutro_fragment::apply(&mid, vec![&patch])?;
                let direct = solve_at(p, b, pos, w, cfg)?.map(|(x, _)| x.score());
                let data = json!({"trials":attempts,"prepared":prepared,"follow":follow,"pair":details,"seed":seed,"at":pos,"width":w,"lo":patch.lo,"hi":patch.hi,"order":patch.order,"repair_seed":cfg.seed,"pressure":cfg.pressure,"direct":direct,"intermediate":sha256(&mid.emit()?)});
                return Ok(Win {
                    q,
                    bridge: Some(mid),
                    data,
                });
            }
        }
    }
    Ok(Win {
        q: p.clone(),
        bridge: None,
        data: json!({"trials":attempts,"prepared":prepared,"follow":follow}),
    })
}
