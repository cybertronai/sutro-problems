//! Free nearby value lifetimes before moving a multiplication.
//!
//! The index is an initial snapshot used only to propose which values to try.
//! Allocation always removes and reinstalls the current reservations.

use crate::{
    route::{self, Context, Need, Path},
    timeline::Timeline,
    Config, Stats,
};
use sutro16::Program;
use sutro_copy_search::{Cell, Engine, Mt};

const INPUTS: usize = 512;

pub struct Occupants(Vec<Vec<(u16, u16)>>);

impl Occupants {
    pub fn new(line: &Timeline) -> Self {
        let mut hints = vec![Vec::new(); line.room.n];
        for (v, &(a, b, w)) in line.lives.iter().enumerate() {
            let z = line.p.tiers[v];
            if w == 0 || z > 6 {
                continue;
            }
            let owner = if line.owner[v] < INPUTS {
                line.owner[v]
            } else {
                v
            };
            for slots in &mut hints[line.step * a..line.step * b] {
                slots.push((owner as u16, z as u16));
            }
        }
        Self(hints)
    }
    pub fn choose(
        &self,
        line: &Timeline,
        t: usize,
        new: usize,
        cfg: &Config,
        rng: &mut Mt,
    ) -> Vec<usize> {
        if cfg.blockers == 0 {
            return Vec::new();
        }
        let v = INPUTS + t - 1;
        let op = line.p.ops[t - 1];
        let skip = [line.owner[op.a], line.owner[op.b], v];
        let prior = line.times[t];
        let mut choices = Vec::<(usize, f64)>::new();
        let mut points = vec![prior - 1, prior, new - 1, new];
        if cfg.kind == "band" {
            // Pick short lives near both ends even if they do not overlap
            // the moved value itself. They can free a cheap slot for copies.
            let radius = cfg.width.clamp(1, 24);
            for center in [prior, new] {
                for d in 1..=radius {
                    if let Some(t) = center.checked_sub(d * line.step) {
                        points.push(t);
                    }
                    let t = center + d * line.step;
                    if t < line.room.n {
                        points.push(t);
                    }
                }
            }
        }
        if cfg.kind == "chain" {
            // The release that matters can be between the two endpoints.
            for z in 1..=4 {
                let b = line.room.end(z, prior.min(new));
                if b < prior.max(new) {
                    points.push(b)
                }
            }
        }
        for pos in points {
            for &(id, tier) in &self.0[pos] {
                let u = usize::from(id);
                if skip.contains(&u) {
                    continue;
                }
                if u < INPUTS {
                    if matches!(cfg.kind.as_str(), "terms" | "short" | "chain" | "band") {
                        continue;
                    }
                } else if cfg.kind == "raw"
                    || matches!(cfg.kind.as_str(), "short" | "band")
                        && line.lives[u].1 - line.lives[u].0 > 8
                {
                    continue;
                }
                let weight = 1. / f64::from(tier * tier);
                if let Some((_, w)) = choices.iter_mut().find(|p| p.0 == u) {
                    *w += weight
                } else {
                    choices.push((u, weight))
                }
            }
        }
        if choices.len() < cfg.blockers {
            return Vec::new();
        }
        if cfg.kind == "mixed" {
            rng.shuffle(&mut choices)
        } else {
            for (_, w) in &mut choices {
                *w *= 1. + 4. * rng.chance()
            }
            choices.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
        }
        choices
            .into_iter()
            .take(cfg.blockers)
            .map(|p| p.0)
            .collect()
    }
}

impl Timeline {
    pub fn fixed(&self, v: usize) -> Need {
        let (start, end, reads) = self.lives[v];
        let old = Cell {
            z: self.p.tiers[v],
            a: self.times[start],
            b: end * self.step,
        };
        Need::Term {
            id: v,
            old,
            a: old.a,
            b: old.b,
            reads,
        }
    }
    pub fn reroute(&mut self, needs: &[Need], target: i32, work: &mut Context<'_>) -> Option<i32> {
        for task in needs {
            match task {
                Need::Tree { raw, .. } => self.book(*raw, true),
                Need::Term { old, .. } => self.room.change(*old, true),
            }
        }
        let total = needs.iter().map(Need::cost).sum::<i32>();
        if let Some(paths) = route::solve(&mut self.room, needs, total - target, work) {
            let gain = total - paths.iter().map(Path::cost).sum::<i32>();
            assert!(gain >= target);
            for (task, pat) in needs.iter().zip(paths) {
                match (task, pat) {
                    (Need::Tree { raw, .. }, Path::Tree(q)) => self.install(*raw, q),
                    (Need::Term { id, .. }, Path::Term(c, _)) => {
                        self.p.tiers[*id] = c.z;
                        self.room.change(c, false);
                    }
                    _ => unreachable!(),
                }
            }
            return Some(gain);
        }
        for task in needs {
            match task {
                Need::Tree { raw, .. } => self.book(*raw, false),
                Need::Term { old, .. } => self.room.change(*old, false),
            }
        }
        None
    }
    fn release_set(&self, t: usize, new: usize, neighbors: Vec<usize>) -> Vec<Need> {
        let mut item = self.fixed(INPUTS + t - 1);
        if let Need::Term { a, .. } = &mut item {
            *a = new
        }
        let mut needs = vec![item];
        let op = self.p.ops[t - 1];
        let mut raws = vec![self.owner[op.a], self.owner[op.b]];
        for id in neighbors {
            if id < INPUTS {
                raws.push(id)
            } else {
                needs.push(self.fixed(id))
            }
        }
        for raw in raws {
            needs.push(Need::Tree {
                raw,
                req: self.requests(raw, t, new),
                cost: self.costs[raw],
            });
        }
        needs
    }
}

pub fn sweep(p: Program, cfg: &Config) -> (Program, Stats) {
    let before = p.score();
    let mut line = Timeline::new(p, 2 * cfg.resolution);
    let mut offers = line.offers(cfg);
    let mut rng = Mt::python(cfg.seed);
    rng.shuffle(&mut offers);
    let mut engine = Engine::new(line.room.n);
    let mut stats = Stats {
        offers: offers.len(),
        ..Stats::default()
    };
    let hints = Occupants::new(&line);
    let mut taken = vec![false; line.room.n];
    let mut spend = cfg.spend;
    for (t, new) in offers {
        if line.times[t] != line.step * t || taken[new] {
            continue;
        }
        let neighbors = hints.choose(&line, t, new, cfg, &mut rng);
        if neighbors.len() < cfg.blockers {
            continue;
        }
        let needs = line.release_set(t, new, neighbors);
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
        if let Some(gain) = line.reroute(&needs, target, &mut work) {
            line.times[t] = new;
            taken[new] = true;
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
