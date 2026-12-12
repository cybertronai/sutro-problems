//! Simultaneous arithmetic movements with the addition DAG held fixed.
//! If two products share an input, that input can keep its exact read times.

use crate::{
    eject::Occupants,
    route::{Context, Need},
    timeline::Timeline,
    Config, Stats,
};
use sutro16::{Code, Program};
use sutro_copy_search::{Engine, Mt};

#[derive(Clone, Copy, Debug)]
struct Offer {
    t: usize,
    new: usize,
    u: usize,
    end: usize,
    shared: Option<(usize, usize)>,
    updates: Option<(usize, usize)>,
}
const INPUTS: usize = 512;

fn offers(line: &Timeline, cfg: &Config) -> Vec<Offer> {
    let mut list = Vec::new();
    let selected = line.region(cfg);
    let step = line.step;
    let update = matches!(cfg.direction.as_str(), "update" | "shared-update");
    let is_exchange = update || matches!(cfg.direction.as_str(), "share" | "swap" | "trade");
    for (j, mul) in line.p.ops.iter().enumerate() {
        let t = j + 1;
        if mul.code != Code::Mul || !selected[t] {
            continue;
        }
        let v = INPUTS + j;
        let consumer = line.lives[v].1;
        let other = line.p.ops[consumer - 1];
        assert_eq!(other.code, Code::Add);
        if is_exchange {
            let from = if cfg.direction == "trade" {
                t.saturating_sub(cfg.width).max(1)
            } else {
                t + 1
            };
            let to = (t + cfg.width + 1).min(if update { line.times.len() } else { consumer });
            for u in from..to {
                let op = line.p.ops[u - 1];
                let shared = if cfg.direction == "trade" {
                    if op.code != Code::Add
                        || line.lives[INPUTS + u - 1].1 <= t
                        || line.lives[op.a].0 >= t
                        || line.lives[op.b].0 >= t
                    {
                        continue;
                    }
                    None
                } else {
                    if op.code != Code::Mul {
                        continue;
                    }
                    let a = [line.owner[mul.a], line.owner[mul.b]];
                    let b = [line.owner[op.a], line.owner[op.b]];
                    let shared = a
                        .iter()
                        .enumerate()
                        .find_map(|(i, x)| b.iter().position(|y| y == x).map(|k| (i, k)));
                    if matches!(cfg.direction.as_str(), "share" | "shared-update")
                        && shared.is_none()
                    {
                        continue;
                    }
                    shared
                };
                let updates = if update {
                    let u_id = INPUTS + u - 1;
                    let w = line.lives[u_id].1;
                    if consumer == w {
                        continue;
                    }
                    let sum = line.p.ops[w - 1];
                    let lhs = if other.a == v { other.b } else { other.a };
                    let rhs = if sum.a == u_id { sum.b } else { sum.a };
                    if line.lives[lhs].0 >= w
                        || line.lives[rhs].0 >= consumer
                        || line.lives[INPUTS + consumer - 1].1 <= w
                        || line.lives[INPUTS + w - 1].1 <= consumer
                    {
                        continue;
                    }
                    Some((consumer, w))
                } else {
                    None
                };
                list.push(Offer {
                    t,
                    new: u * step,
                    u,
                    end: t * step,
                    shared,
                    updates,
                });
            }
        } else {
            let u = consumer;
            let source = if other.a == v { other.b } else { other.a };
            let lo = line.lives[source].0 * step;
            let hi = line.lives[INPUTS + u - 1].1 * step;
            let earlier = cfg.width.min(u - 1);
            for k in u - earlier..=(u + cfg.width).min(line.p.ops.len()) {
                let end = step * k - cfg.resolution;
                if end <= lo || end >= hi {
                    continue;
                }
                let new = match cfg.direction.as_str() {
                    "tight" => end - cfg.resolution,
                    "stretch" => {
                        if t + k <= u {
                            continue;
                        }
                        step * (t + k - u) - 2 * cfg.resolution
                    }
                    "slide" => step * t,
                    _ => unreachable!(),
                };
                if new >= end
                    || end.abs_diff(step * u) < step && new.abs_diff(step * t) < step && u > t + 1
                {
                    continue;
                }
                list.push(Offer {
                    t,
                    new,
                    u,
                    end,
                    shared: None,
                    updates: None,
                });
            }
        }
    }
    list
}

fn insert(row: &mut Vec<usize>, v: usize) {
    if !row.contains(&v) {
        row.push(v)
    }
}

impl Timeline {
    fn end_tick(&self, id: usize) -> usize {
        let at = self.lives[id].1;
        self.times.get(at).copied().unwrap_or(at * self.step)
    }

    fn exchange(
        &mut self,
        offer: Offer,
        neighbors: Vec<usize>,
        target: i32,
        work: &mut Context<'_>,
    ) -> Option<i32> {
        let Offer {
            t,
            new,
            u,
            end,
            shared,
            updates,
        } = offer;
        let mut terms = Vec::with_capacity(8);
        let mut inputs = Vec::with_capacity(6);
        for (tick, skip) in [(t, shared.map(|q| q.0)), (u, shared.map(|q| q.1))] {
            let op = self.p.ops[tick - 1];
            insert(&mut terms, INPUTS + tick - 1);
            for (side, v) in [op.a, op.b].into_iter().enumerate() {
                if op.code == Code::Add {
                    insert(&mut terms, v)
                } else if Some(side) != skip {
                    insert(&mut inputs, self.owner[v])
                }
            }
        }
        if let Some((a, b)) = updates {
            for tick in [a, b] {
                let op = self.p.ops[tick - 1];
                assert_eq!(op.code, Code::Add);
                for id in [INPUTS + tick - 1, op.a, op.b] {
                    insert(&mut terms, id)
                }
            }
        }
        for v in neighbors {
            if v < INPUTS {
                insert(&mut inputs, v)
            } else {
                insert(&mut terms, v)
            }
        }
        let mut needs = Vec::with_capacity(terms.len() + inputs.len());
        for v in terms {
            let mut item = self.fixed(v);
            if let Need::Term { old, .. } = &mut item {
                old.b = self.end_tick(v)
            }
            needs.push(item);
        }
        let saved = (self.times[t], self.times[u]);
        self.times[t] = new;
        self.times[u] = end;
        if let Some((a, b)) = updates {
            self.times.swap(a, b)
        }
        let mut feasible = true;
        for task in &mut needs {
            if let Need::Term { id, a, b, .. } = task {
                *a = self.times[self.lives[*id].0];
                *b = self.end_tick(*id);
                if *a >= *b {
                    feasible = false;
                    break;
                }
            }
        }
        if feasible {
            for raw in inputs {
                needs.push(Need::Tree {
                    raw,
                    cost: self.costs[raw],
                    req: self.requests(raw, 0, 0),
                });
            }
            if let Some(gain) = self.reroute(&needs, target, work) {
                if let Some((x, y)) = shared {
                    // Exchange the physical read edges, preserving the existing
                    // tree and its reservations for the common mathematical raw.
                    let old = self.p.ops[t - 1];
                    let other = self.p.ops[u - 1];
                    let a = [old.a, old.b][x];
                    let b = [other.a, other.b][y];
                    assert_eq!(self.owner[a], self.owner[b]);
                    if x == 0 {
                        self.p.ops[t - 1].a = b
                    } else {
                        self.p.ops[t - 1].b = b
                    }
                    if y == 0 {
                        self.p.ops[u - 1].a = a
                    } else {
                        self.p.ops[u - 1].b = a
                    }
                }
                return Some(gain);
            }
        }
        self.times[t] = saved.0;
        self.times[u] = saved.1;
        if let Some((a, b)) = updates {
            self.times.swap(a, b)
        }
        None
    }
}

pub fn sweep(p: Program, cfg: &Config) -> (Program, Stats) {
    let before = p.score();
    let mut line = Timeline::new(p, 3 * cfg.resolution);
    let mut options = offers(&line, cfg);
    let mut rng = Mt::python(cfg.seed);
    rng.shuffle(&mut options);
    let mut engine = Engine::new(line.room.n);
    let mut stats = Stats {
        offers: options.len(),
        ..Stats::default()
    };
    let hints = Occupants::new(&line);
    let mut taken = vec![false; line.room.n];
    let mut locked = vec![false; line.times.len()];
    let mut spend = cfg.spend;
    for offer in options {
        let Offer { t, u, new, end, .. } = offer;
        if locked[t] || locked[u] || taken[new] || taken[end] {
            continue;
        }
        if let Some((a, b)) = offer.updates {
            if locked[a] || locked[b] {
                continue;
            }
        }
        let neighbors = hints.choose(&line, t, new, cfg, &mut rng);
        if neighbors.len() < cfg.blockers {
            continue;
        }
        let target = if spend > 0 && rng.chance() < 0.05 {
            -1
        } else {
            i32::from(rng.chance() >= cfg.neutral)
        };
        stats.tested += 1;
        let mut work = Context {
            stats: &mut stats,
            rng: &mut rng,
            engine: &mut engine,
            config: cfg,
        };
        if let Some(gain) = line.exchange(offer, neighbors, target, &mut work) {
            locked[t] = true;
            locked[u] = true;
            taken[new] = true;
            taken[end] = true;
            if let Some((a, b)) = offer.updates {
                locked[a] = true;
                locked[b] = true;
            }
            stats.events.push((t, new, gain));
            stats.gain += gain;
            spend += gain.min(0);
        }
        if cfg.count > 0 && stats.tested >= cfg.count {
            break;
        }
    }
    let out = line.emit(&mut stats);
    assert_eq!(out.score() as i32, before as i32 - stats.gain);
    (out, stats)
}
