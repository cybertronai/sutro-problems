pub mod dots;
pub mod frame;
use dots::{Beam, Calendar, Params};
use frame::Frame;
use serde_json::{json, Value};
use sutro16::Program;
use sutro_copy_search::Mt;

pub fn reduce(
    p: Program,
    seed: u64,
    params: Params,
    neutral: f64,
    count: usize,
) -> Result<(Program, Value), String> {
    let mut f = Frame::new(p, 1)?;
    let mut rng = Mt::python(seed);
    let mut beam = Beam::default();
    let mut groups = (0..256).collect::<Vec<_>>();
    rng.shuffle(&mut groups);
    let mut gains = vec![];
    let mut ties = 0;
    for &g in groups.iter().take(count) {
        f.book_output(g, true);
        let old = f.outs[g].cost;
        let target = old - i32::from(rng.chance() >= neutral);
        let cal = Calendar::new(&f.room, &f.schedule(g), &f.outs[g].adds, params.span);
        if let Some(tree) = beam.solve(&f.room, &cal, &[], target, params, rng.seed32()) {
            if tree.cost < old {
                gains.push((g, old - tree.cost))
            } else {
                ties += 1
            }
            f.assign_output(g, tree.into());
        }
        f.book_output(g, false);
    }
    let b = beam.counts;
    Ok((
        f.build()?,
        json!({"gains":gains,"ties":ties,"dot":b.solves,"states":b.visits,
        "pruned":b.pruned,"generated":b.generated}),
    ))
}

pub mod conflict;

#[derive(Clone, Debug)]
pub struct Options {
    pub params: Params,
    pub live: usize,
    pub add: usize,
    pub limit: usize,
    pub policy: usize,
    pub pref: i32,
    pub slack: i32,
    pub width: usize,
    pub loss: i32,
    pub direction: String,
}
impl Default for Options {
    fn default() -> Self {
        Self {
            params: Params::default(),
            live: 4,
            add: 4,
            limit: 10,
            policy: 2,
            pref: 1,
            slack: 5,
            width: 4,
            loss: 0,
            direction: "mixed".into(),
        }
    }
}

/// Move a multiplication to an adjacent gap, or exchange two positions of
/// the same output. Both input trees and all 15 additions may be replaced.
/// A later proposal in the pass sees every accepted change to the room.
pub fn sweep(
    p: Program,
    mode: &str,
    seed: u64,
    cfg: &Options,
    neutral: f64,
    count: usize,
) -> Result<(Program, Value), String> {
    let scale = if mode == "shift" { 2 } else { 1 };
    let mut f = Frame::new(p, scale)?;
    let start = f.price();
    let mut solver = conflict::Solver::new(f.room.n);
    let mut rng = Mt::python(seed);
    let mut order = f.products.clone();
    if mode == "pair" {
        order.extend_from_within(..)
    }
    let mut indexed = order.into_iter().enumerate().collect::<Vec<_>>();
    rng.shuffle(&mut indexed);
    let mut occupied = vec![false; f.room.n];
    let mut events = vec![];
    let mut gains = vec![];
    let mut ties = 0;
    let mut loss = 0;
    let mut attempts = 0;
    let mut accepted = 0;
    for (index, t) in indexed {
        if attempts >= count {
            break;
        }
        let (a, b, g) = f.ports(t);
        let mut raws = vec![a, b];
        let now = f.time[t];
        let mut other = None;
        let mut target = now;
        if mode == "shift" {
            let d = match cfg.direction.as_str() {
                "exact" => cfg.width,
                "near" => rng.below(cfg.width.min(4)) + 1,
                _ => rng.below(cfg.width) + 1,
            };
            let forward = match cfg.direction.as_str() {
                "earlier" => false,
                "later" => true,
                _ => rng.below(2) == 0,
            };
            target = if forward {
                now + d * 2 + 1
            } else {
                now.saturating_sub(d * 2 + 1)
            };
            if target < 1 || target >= f.room.n || occupied[target] {
                continue;
            }
        } else if mode == "swap" {
            let products = &f.outs[g].products;
            let pos = products.iter().position(|&s| s == t).unwrap();
            let slot = if pos == 0 {
                1
            } else if pos == 15 || rng.below(2) == 0 {
                pos - 1
            } else {
                pos + 1
            };
            let u = products[slot];
            target = f.time[u];
            if target.abs_diff(now) > cfg.width {
                continue;
            }
            other = Some(u);
            let (c, d, _) = f.ports(u);
            raws.extend([c, d]);
            f.time[u] = now;
        } else if mode == "pair" {
            raws = vec![raws[index / 4096]];
        }
        f.time[t] = target;
        attempts += 1;
        let before = raws.iter().map(|&r| f.ins[r].cost).sum::<i32>() + f.outs[g].cost;
        for &r in &raws {
            f.book_input(r, true)
        }
        f.book_output(g, true);
        let allowance = if rng.chance() < neutral {
            (cfg.loss - loss).max(0)
        } else {
            -1
        };
        if let Some(paths) = solver.solve(&f, &raws, g, before + allowance, cfg, &mut rng) {
            let gain = before - paths.cost();
            if gain == 0 {
                ties += 1
            } else {
                gains.push((t, g, gain));
                if gain < 0 {
                    loss -= gain
                }
            }
            if mode == "shift" {
                occupied[target] = true
            }
            accepted += 1;
            for (&r, plan) in raws.iter().zip(paths.ins) {
                f.assign_input(r, plan)
            }
            f.assign_output(g, paths.out);
            events.push((t, target, g, gain));
        } else {
            f.time[t] = now;
            if let Some(u) = other {
                f.time[u] = target
            }
        }
        for &r in &raws {
            f.book_input(r, false)
        }
        f.book_output(g, false);
    }
    let b = solver.beam.counts;
    let s = solver.stats;
    let q = f.build()?;
    assert_eq!(
        start - q.score() as i32,
        gains.iter().map(|r| r.2).sum::<i32>()
    );
    Ok((
        q,
        json!({"attempts":attempts,"accepted":accepted,"gains":gains,"ties":ties,"loss":loss,
        "raw":s.raw,"raw_states":s.visits,"nodes":s.nodes,"capped":s.capped,"promising":s.promising,
        "conflicts":s.conflicts,"rejected":s.rejected,"dot":b.solves,"states":b.visits,
        "pruned":b.pruned,"generated":b.generated,"events":events}),
    ))
}
pub mod witness;
