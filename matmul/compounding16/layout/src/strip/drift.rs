//! Compose equal-cost reorderings before a targeted fragment walk. The
//! walk uses a separate random stream so zero stages is a matched control.
use super::{mix, outside, pack, routing, search, Limits, Window, N};
use serde_json::{json, Value};
use sutro16::{flow, Code, Program};
use sutro_fragment::{reserve, timing, walk, Config, VARIED};

#[derive(Clone, Copy, Debug)]
pub struct Settings {
    pub stages: usize,
    pub span: usize,
    pub tries: usize,
    pub reshape: bool,
    pub bulk: bool,
    pub full: bool,
    pub readers: usize,
    pub outside: Option<outside::Options>,
    pub limits: Limits,
    pub band: [usize; 2],
    pub post: usize,
    pub method: usize,
}
impl Default for Settings {
    fn default() -> Self {
        Self {
            stages: 12,
            span: 34,
            tries: 5,
            reshape: false,
            bulk: false,
            full: false,
            readers: 0,
            outside: None,
            limits: Limits {
                keep: 24,
                beam: 4500,
                levels: 6,
                ..Limits::default()
            },
            band: [3328, 4096],
            post: 17,
            method: 839151624,
        }
    }
}

struct Rng(u64);
impl Rng {
    fn step(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        mix(self.0)
    }
    fn pick(&mut self, n: usize) -> usize {
        (self.step() % n as u64) as usize
    }
}

fn products(p: &Program) -> Result<Vec<u32>, String> {
    let tags = p.tags()?;
    Ok(p.ops
        .iter()
        .enumerate()
        .filter_map(|(i, op)| (op.code == Code::Mul).then_some(tags[i + N]))
        .collect())
}
fn changed(a: &Program, b: &Program) -> Result<usize, String> {
    Ok(products(a)?
        .into_iter()
        .zip(products(b)?)
        .filter(|(x, y)| x != y)
        .count())
}
fn batch(p: &Program, c: Settings, r: &mut Rng) -> Result<Vec<Window>, String> {
    let positions = p
        .ops
        .iter()
        .enumerate()
        .filter_map(|(i, op)| (op.code == Code::Mul).then_some(i + N))
        .collect::<Vec<_>>();
    let [a, b] = if c.full { [0, 4096] } else { c.band };
    let mut first = if a == 0 { N } else { positions[a] };
    let stop = if b == 4096 {
        p.tiers.len()
    } else {
        positions[b]
    };
    let lives = p.lives();
    let tags = p.tags()?;
    let mut keys = Vec::new();
    while first + 8 <= stop {
        let last = stop.min(first + c.span - r.pick(1 + c.span / 5)) - 1;
        let base = Window {
            first,
            last,
            remove: Vec::new(),
            birth: None,
            rotate: None,
            outside: Vec::new(),
            readers: None,
            second: None,
            tree: None,
            trade: None,
            forest: None,
            pool: false,
            carry: 0,
            require_carry: false,
        };
        keys.push(base.clone());
        let mut rotations = Vec::new();
        if c.reshape {
            for (id, &(_, end, reads)) in lives.iter().enumerate().take(last + 1).skip(first) {
                if p.ops[id - N].code == Code::Add
                    && reads == 1
                    && end + N - 1 <= last
                    && p.ops[end - 1].code == Code::Add
                {
                    rotations.extend([[id, 0], [id, 1]]);
                }
            }
        }
        let mut sets = if c.readers == 0 {
            Vec::new()
        } else {
            routing::catalog(p, &tags, &lives, [first, last], c.readers, c.readers)
        };
        for i in 1..c.tries {
            let mut choice = base.clone();
            if !rotations.is_empty() && (sets.is_empty() || i % 3 == 1) {
                choice.rotate = Some(rotations.swap_remove(r.pick(rotations.len())));
            } else if !sets.is_empty() {
                choice.readers = Some(sets.swap_remove(r.pick(sets.len())));
            } else {
                break;
            }
            keys.push(choice);
        }
        first = last + 1;
    }
    Ok(keys)
}
fn opportunities(p: &Program, c: Settings, r: &mut Rng) -> Result<Vec<Window>, String> {
    let positions = p
        .ops
        .iter()
        .enumerate()
        .filter_map(|(i, o)| (o.code == Code::Mul).then_some(i + N))
        .collect::<Vec<_>>();
    let [a, b] = c.band;
    let windows = (0..c.tries)
        .map(|_| {
            let at = positions[a + r.pick(b - a)];
            let width = c.span - r.pick(1 + c.span / 5);
            let first = at
                .saturating_sub(width / 4 + r.pick(width / 2))
                .clamp(N, p.tiers.len() - width);
            [first, first + width - 1]
        })
        .collect::<Vec<_>>();
    let mut plans = Vec::new();
    let mut changes = if let Some(routes) = c.outside {
        outside::collect(p, &windows, routes)?
    } else {
        vec![vec![vec![]]; windows.len()]
    };
    let lives = p.lives();
    for ([first, last], row) in windows.into_iter().zip(&mut changes) {
        if row.is_empty() {
            continue;
        }
        let mut rotate = None;
        if c.reshape {
            let ids = (first..=last)
                .filter(|&v| {
                    let (_, end, reads) = lives[v];
                    p.ops[v - N].code == Code::Add
                        && reads == 1
                        && end + N - 1 <= last
                        && p.ops[end - 1].code == Code::Add
                })
                .collect::<Vec<_>>();
            if !ids.is_empty() {
                rotate = Some([ids[r.pick(ids.len())], r.pick(2)]);
            }
        }
        let outside = row.swap_remove(r.pick(row.len()));
        plans.push(Window {
            first,
            last,
            remove: Vec::new(),
            birth: None,
            rotate,
            outside,
            readers: None,
            second: None,
            tree: None,
            trade: None,
            forest: None,
            pool: false,
            carry: 0,
            require_carry: false,
        });
    }
    Ok(plans)
}
fn polish(p: &Program, c: Settings, seed: u64) -> Result<(Program, Value), String> {
    let [start, end] = c.band;
    let cfg = Config {
        width: 170,
        span: 0,
        pressure: 30,
        seed,
        mode: VARIED
            | reserve::JOINT_BOUND
            | timing::BOUNDARY_COPIES
            | timing::POOL_OUTPUTS
            | walk::sample(6)
            | timing::sum_relays(1)
            | walk::CHAIN
            | walk::band(start, end),
        ..Config::default()
    };
    walk::search(
        p,
        walk::Options {
            cfg,
            steps: c.post,
            mask: c.method,
            width: 6,
            polish: 10,
            through: true,
            late: true,
            forks: true,
            targets: 115,
            delay: 1,
            flow: 6,
            focus: 263,
            ..walk::Options::default()
        },
    )
}

pub fn run(old: &Program, c: Settings, seed: u64) -> Result<(Program, Value), String> {
    let [a, b] = c.band;
    if a >= b || b > 4096 || !(8..=63).contains(&c.span) || c.tries == 0 || c.limits.budget > 0 {
        return Err("select a product band, 8..63 instructions, at least one proposal and a nonpositive budget".into());
    }
    if c.bulk && c.outside.is_some()
        || !c.bulk && (c.full || c.readers > 0)
        || c.readers > 16
        || c.readers > 0 && c.span >= 63
    {
        return Err("select --bulk with no exterior changes, 0..16 readers and at most 62 tasks for new captures".into());
    }
    let before = old.verify()?;
    let mut p = old.clone();
    let mut frames = Vec::new();
    let mut tried = 0;
    let mut r = Rng(seed ^ 0xb2c73f8e908492da);
    let mut rotated = 0;
    let mut accepted = 0;
    let mut routed = 0;
    let mut flips = 0;
    for _ in 0..c.stages {
        if c.bulk {
            let cases = batch(&p, c, &mut r)?;
            tried += cases.len();
            let limits = Limits {
                seed: r.step(),
                ..c.limits
            };
            let (proposal, mut report) = pack::search(&p, cases.into_iter(), limits)?;
            if let Some(q) = proposal {
                for piece in report["pieces"].as_array().unwrap() {
                    accepted += 1;
                    rotated += usize::from(!piece[4].is_null());
                    routed += usize::from(!piece[5].is_null());
                }
                p = q;
                report["seed"] = json!(limits.seed);
                frames.push(report);
                if p.score() < before {
                    break;
                }
            }
            continue;
        }
        for w in opportunities(&p, c, &mut r)? {
            let limits = Limits {
                seed: r.step(),
                ..c.limits
            };
            tried += 1;
            let (proposal, mut report) = search(&p, &w, limits)?;
            let Some(q) = proposal else { continue };
            if q == p {
                continue;
            }
            rotated += usize::from(w.rotate.is_some());
            accepted += 1;
            flips += w.outside.iter().map(|x| x.flips.len()).sum::<usize>();
            report["seed"] = json!(limits.seed);
            frames.push(report);
            p = q;
            break;
        }
        if p.score() < before {
            break;
        }
    }
    let direct = p.score();
    let moved = changed(old, &p)?;
    let saved = flow::improve(&mut p, 1, 24, 3)?.savings;
    let mut detail = Value::Null;
    if c.post != 0 && p.score() >= before {
        (p, detail) = polish(&p, c, seed)?;
    }
    p.addresses()?;
    let score = p.verify()?;
    if score > before {
        return Err("walk exceeded the starting cost".into());
    }
    Ok((
        p,
        json!({"seed":seed,"score":score,"direct":direct,"tried":tried,"accepted":accepted,"routed":routed,
        "moved":moved,"rotated":rotated,"flips":flips,"saved":saved,"focused":detail["focused"],"frames":frames}),
    ))
}
