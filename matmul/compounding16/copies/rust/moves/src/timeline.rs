//! Search a single multiplication schedule. Each slot contains an integer tick
//! for arithmetic and ordered subevents for newly placed copies.

use crate::{pair, Config, Stats};
use std::rc::Rc;
use sutro16::{Code, Op, Program};
use sutro_copy_search::{Cell, Engine, Mt, Plan, Room};

const UNSET: usize = usize::MAX;
const INPUTS: usize = 512;
pub const UNIT: usize = 65536;

pub struct Timeline {
    pub p: Program,
    pub step: usize,
    pub lives: Vec<(usize, usize, usize)>,
    pub owner: Vec<usize>,
    pub ports: Vec<Vec<(usize, usize)>>,
    pub costs: Vec<i32>,
    pub original: Vec<Vec<Cell>>,
    pub plans: Vec<Option<Rc<Plan>>>,
    pub times: Vec<usize>,
    pub room: Room,
}

impl Timeline {
    pub fn new(p: Program, step: usize) -> Self {
        let lives = p.lives();
        let mut room = Room::new(*p.tiers.iter().max().unwrap(), step * (p.ops.len() + 3));
        let mut owner = vec![UNSET; p.tiers.len()];
        let mut ports = (0..INPUTS)
            .map(|_| Vec::with_capacity(16))
            .collect::<Vec<_>>();
        for (i, s) in owner[..INPUTS].iter_mut().enumerate() {
            *s = i
        }
        for (j, op) in p.ops.iter().enumerate() {
            let v = INPUTS + j;
            match op.code {
                Code::Copy => {
                    owner[v] = owner[op.a];
                    assert!(owner[v] < INPUTS)
                }
                Code::Mul => {
                    ports[owner[op.a]].push((j + 1, 0));
                    ports[owner[op.b]].push((j + 1, 1));
                }
                Code::Add => {}
            }
        }
        assert!(ports.iter().all(|v| v.len() == 16));
        let mut original = vec![Vec::new(); INPUTS];
        let mut costs = vec![0; INPUTS];
        for (v, &(a, b, w)) in lives.iter().enumerate() {
            if w == 0 {
                continue;
            }
            let z = p.tiers[v];
            let cell = Cell {
                z,
                a: a * step,
                b: b * step,
            };
            room.change(cell, false);
            if owner[v] < INPUTS {
                original[owner[v]].push(cell);
                costs[owner[v]] += (z * w) as i32;
            }
        }
        let times = (0..=p.ops.len()).map(|i| step * i).collect();
        Self {
            p,
            step,
            lives,
            room,
            owner,
            ports,
            original,
            costs,
            times,
            plans: vec![None; INPUTS],
        }
    }

    pub fn book(&mut self, raw: usize, release: bool) {
        let cells = self.plans[raw]
            .as_ref()
            .map_or(&self.original[raw], |q| &q.cells);
        self.room.book(cells, release);
    }
    pub fn install(&mut self, raw: usize, q: Rc<Plan>) {
        self.costs[raw] = q.cost;
        self.plans[raw] = Some(q);
        self.book(raw, false);
    }
    pub fn requests(&self, raw: usize, t: usize, new: usize) -> [usize; 16] {
        let mut req = std::array::from_fn(|i| {
            let s = self.ports[raw][i].0;
            if s == t {
                new
            } else {
                self.times[s]
            }
        });
        req.sort_unstable();
        req
    }

    pub fn emit(&self, stats: &mut Stats) -> Program {
        self.emit_precise(stats, false)
    }

    pub fn emit_precise(&self, stats: &mut Stats, exact: bool) -> Program {
        let mut edited = self.p.ops.clone();
        let mut tiers = self.p.tiers.clone();
        let mut events = Vec::with_capacity(self.p.ops.len() + 1024);
        for (r, plan) in self.plans.iter().enumerate() {
            let Some(q) = plan else { continue };
            let mut ids = vec![r];
            tiers[r] = q.nodes[0].z;
            for (j, node) in q.nodes[1..].iter().enumerate() {
                let src = ids[node.from];
                let stamp = if exact {
                    node.at
                } else {
                    node.at * UNIT + 1 + r * 96 + j
                };
                let id = tiers.len();
                events.push((
                    stamp,
                    id,
                    Op {
                        code: Code::Copy,
                        a: src,
                        b: src,
                    },
                ));
                ids.push(id);
                tiers.push(node.z);
            }
            let mut order = self.ports[r].clone();
            order.sort_unstable_by_key(|&(t, _)| self.times[t]);
            assert_eq!(order.len(), q.edges.len());
            for ((tick, which), &id) in order.into_iter().zip(&q.edges) {
                let op = &mut edited[tick - 1];
                if which == 0 {
                    op.a = ids[id]
                } else {
                    op.b = ids[id]
                }
            }
        }
        for (i, op) in edited.into_iter().enumerate() {
            let v = INPUTS + i;
            if op.code == Code::Copy && self.plans[self.owner[v]].is_some() {
                continue;
            }
            events.push((self.times[i + 1] * UNIT, v, op));
        }
        events.sort_unstable_by_key(|row| row.0);
        for (t, &stamp) in self.times.iter().enumerate() {
            if stamp != t * self.step {
                for pt in [stamp, t * self.step] {
                    let pos = events.partition_point(|event| event.0 < pt * UNIT);
                    stats.anchors.push(INPUTS + pos.min(events.len() - 1));
                }
            }
        }
        if stats.anchors.is_empty() {
            for (r, plan) in self.plans.iter().enumerate() {
                if plan.is_none() {
                    continue;
                }
                for &(t, _) in &self.ports[r] {
                    let pos = events.partition_point(|event| event.0 < self.times[t] * UNIT);
                    stats.anchors.push(INPUTS + pos);
                }
            }
        }
        stats.anchors.sort_unstable();
        stats.anchors.dedup();
        let mut numbering = vec![UNSET; tiers.len()];
        for (i, n) in numbering[..INPUTS].iter_mut().enumerate() {
            *n = i
        }
        let mut out = Program {
            ops: Vec::with_capacity(events.len()),
            tiers: tiers[..INPUTS].to_vec(),
            outputs: Vec::new(),
        };
        let mut last = 0;
        for (stamp, id, op) in events {
            assert!(stamp > last);
            last = stamp;
            let a = numbering[op.a];
            let b = numbering[op.b];
            assert_ne!(a, UNSET);
            assert_ne!(b, UNSET);
            numbering[id] = out.tiers.len();
            out.ops.push(Op {
                code: op.code,
                a,
                b,
            });
            out.tiers.push(tiers[id]);
        }
        out.outputs = self.p.outputs.iter().map(|&v| numbering[v]).collect();
        out
    }

    pub fn region(&self, cfg: &Config) -> Vec<bool> {
        let mut selected = vec![cfg.region == "all"; self.times.len()];
        if cfg.region == "first" || cfg.region == "last" {
            let pos = if cfg.region == "first" { 0 } else { 15 };
            for row in &self.ports {
                selected[row[pos].0] = true
            }
        } else if cfg.region != "all" {
            let centers: &[usize] = match cfg.region.as_str() {
                "prefix" => &[0],
                "suffix" => &[4096],
                "edges" => &[0, 4096],
                "joints" => &[0, 640, 1280, 2048, 2816, 3456, 4096],
                _ => panic!("unsupported region"),
            };
            for (i, (j, _)) in self
                .p
                .ops
                .iter()
                .enumerate()
                .filter(|(_, o)| o.code == Code::Mul)
                .enumerate()
            {
                selected[j + 1] = centers
                    .iter()
                    .any(|&p| p.saturating_sub(cfg.span) <= i && i < p + cfg.span);
            }
        }
        selected
    }
    pub fn offers(&self, cfg: &Config) -> Vec<(usize, usize)> {
        let mut offers = Vec::new();
        let selected = self.region(cfg);
        for (j, op) in self.p.ops.iter().enumerate() {
            let t = j + 1;
            if op.code != Code::Mul || !selected[t] {
                continue;
            }
            let end = self.step * self.lives[INPUTS + j].1;
            let half = self.step / 2;
            if cfg.direction == "gather" {
                for raw in [self.owner[op.a], self.owner[op.b]] {
                    for &(other, _) in &self.ports[raw] {
                        if other == t || other.abs_diff(t) > cfg.width {
                            continue;
                        }
                        for at in [self.step * other - half, self.step * other + half] {
                            if at < end && at.abs_diff(t * self.step) > half {
                                offers.push((t, at));
                            }
                        }
                    }
                }
                continue;
            }
            if cfg.direction == "end" {
                if end - half > self.step * t + half {
                    offers.push((t, end - half))
                }
                continue;
            }
            if cfg.direction != "later" {
                for d in 1..=cfg.width {
                    if self.step * t <= self.step * d + half {
                        break;
                    }
                    offers.push((t, self.step * t - self.step * d - half));
                }
            }
            if cfg.direction != "earlier" {
                for d in 1..=cfg.width {
                    let at = self.step * t + self.step * d + half;
                    if at >= end {
                        break;
                    }
                    offers.push((t, at));
                }
            }
        }
        if cfg.direction == "gather" {
            offers.sort_unstable();
            offers.dedup();
        }
        offers
    }

    fn attempt(
        &mut self,
        t: usize,
        new: usize,
        cfg: &Config,
        rng: &mut Mt,
        engine: &mut Engine,
        stats: &mut Stats,
    ) -> Option<i32> {
        let v = INPUTS + t - 1;
        let op = self.p.ops[t - 1];
        let i = self.owner[op.a];
        let j = self.owner[op.b];
        let end = self.lives[v].1 * self.step;
        let old = self.p.tiers[v];
        let left = self.requests(i, t, new);
        let right = self.requests(j, t, new);
        let allow = rng.chance() < cfg.neutral;
        self.book(i, true);
        self.book(j, true);
        let prior = Cell {
            z: old,
            a: t * self.step,
            b: end,
        };
        self.room.change(prior, true);
        let mut winner = None;
        let mut trials = 0;
        for z in 1..=self.room.k {
            if z > old + cfg.loss || trials >= cfg.trials {
                break;
            }
            if self.room.end(z, new) < end {
                continue;
            }
            let future = Cell { z, a: new, b: end };
            self.room.change(future, false);
            trials += 1;
            stats.placements += 1;
            let costs = [self.costs[i] + old as i32 - z as i32, self.costs[j]];
            let proposal = pair::solve(
                &self.room,
                engine,
                [&left, &right],
                costs,
                allow && winner.is_none(),
                cfg,
                rng,
                stats,
            );
            self.room.change(future, true);
            if let Some(plans) = proposal {
                let gain = costs[0] + costs[1] - plans[0].cost - plans[1].cost;
                winner = Some((gain, future, plans));
                if gain > 0 {
                    break;
                }
            }
        }
        if let Some((gain, placement, [first, second])) = winner {
            self.room.change(placement, false);
            self.p.tiers[v] = placement.z;
            self.times[t] = new;
            self.install(i, first);
            self.install(j, second);
            Some(gain)
        } else {
            self.room.change(prior, false);
            self.book(i, false);
            self.book(j, false);
            None
        }
    }
}

fn raw_sweep(p: Program, cfg: &Config) -> (Program, Stats) {
    let before = p.score();
    let mut line = Timeline::new(p, cfg.resolution);
    let eligible = line.region(cfg);
    let mut inputs: Vec<_> = (0..INPUTS)
        .filter(|&r| line.ports[r].iter().any(|&(t, _)| eligible[t]))
        .collect();
    let mut stats = Stats {
        offers: inputs.len(),
        ..Stats::default()
    };
    let mut rng = Mt::python(cfg.seed);
    rng.shuffle(&mut inputs);
    let mut engine = Engine::new(line.room.n);
    for r in inputs {
        if cfg.count > 0 && stats.tested >= cfg.count {
            break;
        }
        let req = line.requests(r, 0, 0);
        let cap = line.costs[r] - i32::from(rng.chance() >= cfg.neutral);
        line.book(r, true);
        stats.tested += 1;
        stats.solves += 1;
        if let Some(q) = engine.solve(
            &line.room,
            &req,
            cap,
            cfg.live,
            cfg.add,
            cfg.pref,
            rng.seed32(),
            &[],
        ) {
            let gain = line.costs[r] - q.cost;
            stats.events.push((r, 0, gain));
            stats.gain += gain;
            line.install(r, Rc::new(q));
        } else {
            line.book(r, false)
        }
        stats.visits += engine.visits;
    }
    let out = line.emit(&mut stats);
    assert_eq!(out.score() as i32, before as i32 - stats.gain);
    (out, stats)
}

pub fn sweep(p: Program, cfg: &Config) -> (Program, Stats) {
    if matches!(cfg.direction.as_str(), "chain" | "forest") {
        return crate::chain::sweep(p, cfg);
    }
    if cfg.direction == "raw" {
        return raw_sweep(p, cfg);
    }
    if matches!(
        cfg.direction.as_str(),
        "fold" | "trees" | "bridge" | "graft" | "legacy" | "local" | "support"
    ) {
        return crate::fold::sweep(p, cfg);
    }
    if matches!(
        cfg.direction.as_str(),
        "tight" | "stretch" | "slide" | "share" | "swap" | "trade" | "update" | "shared-update"
    ) {
        return crate::exchange::sweep(p, cfg);
    }
    if cfg.blockers > 0 || cfg.resolver != "cbs" || cfg.spend > 0 {
        return crate::eject::sweep(p, cfg);
    }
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
    let mut taken = vec![false; line.room.n];
    for (t, new) in offers {
        if line.times[t] != line.step * t || taken[new] {
            continue;
        }
        stats.tested += 1;
        if let Some(gain) = line.attempt(t, new, cfg, &mut rng, &mut engine, &mut stats) {
            taken[new] = true;
            stats.events.push((t, new, gain));
            stats.gain += gain;
        }
        if cfg.count > 0 && stats.tested >= cfg.count {
            break;
        }
    }
    let out = line.emit(&mut stats);
    assert_eq!(out.score() as i32, before as i32 - stats.gain);
    (out, stats)
}
