//! Offer every independently successful participant, even when its
//! partners cannot fit. Later integer selection can recover combinations
//! that could not be arranged in the original sequential order.
use crate::{
    columns::{Candidate, PlanEdit, Pool},
    Config,
};
use serde_json::{json, Value};
use std::rc::Rc;
use sutro_copy_search::{Cell, Engine, Mt};
use sutro_joint::{
    dots::{Beam, Calendar, Params},
    frame::Frame,
};

fn original(f: &Frame, id: usize) -> (&[Cell], i32) {
    if id < 512 {
        (&f.ins[id].base, f.ins[id].cost)
    } else {
        (&f.outs[id - 512].base, f.outs[id - 512].cost)
    }
}
fn book(f: &mut Frame, id: usize, release: bool) {
    if id < 512 {
        f.book_input(id, release)
    } else {
        f.book_output(id - 512, release)
    }
}

pub fn offers(f: &mut Frame, cfg: &Config) -> Result<(Vec<Candidate>, Value), String> {
    let mut pool = Pool::new();
    let mut engine = Engine::new(f.room.n);
    let mut beam = Beam::default();
    let mut rng = Mt::python(cfg.seed);
    let mut order = f.products.clone();
    let mut raw = 0;
    let mut visits = 0u64;
    let mut greedy = 0;
    let mut set = Vec::new();
    for index in 0..cfg.samples {
        if index % 4096 == 0 {
            rng.shuffle(&mut order)
        }
        let t = order[index % 4096];
        let (a, b, g) = f.ports(t);
        set.clear();
        set.extend([a, b, 512 + g]);
        if cfg.cluster > 1 {
            let j = f.products.binary_search(&t).unwrap();
            let radius = rng.below(cfg.cluster);
            for &u in &f.products[j + 1..(j + radius + 1).min(4096)] {
                let (x, y, z) = f.ports(u);
                for v in [x, y, z + 512] {
                    if !set.contains(&v) {
                        set.push(v)
                    }
                }
            }
        }
        rng.shuffle(&mut set);
        if index % 7 == 0 {
            set.truncate(2)
        }
        for &id in &set {
            book(f, id, true)
        }
        let mut installed = Vec::new();
        let pref = rng.below(3) as i32 - 1;
        let serial = index % 4 != 3;
        for &id in &set {
            let (base, cost) = original(f, id);
            let take = serial && rng.chance() < 0.83;
            let (cells, price, plan) = if id < 512 {
                raw += 1;
                let q = engine.solve(
                    &f.room,
                    &f.demand(id),
                    cost + cfg.slack,
                    4,
                    4,
                    pref,
                    rng.seed32(),
                    &[],
                );
                visits += engine.visits;
                let Some(plan) = q else { continue };
                let q = Rc::new(plan);
                (q.cells.clone(), q.cost, PlanEdit::Raw(q))
            } else {
                let j = id - 512;
                let params = Params {
                    maximum: 3 + index % 2,
                    span: rng.below(3),
                    breadth: cfg.breadth,
                    choices: 3,
                };
                let cal = Calendar::new(&f.room, &f.schedule(j), &f.outs[j].adds, params.span);
                let Some(plan) =
                    beam.solve(&f.room, &cal, &[], cost + cfg.slack, params, rng.seed32())
                else {
                    continue;
                };
                let q = Rc::new(plan);
                (q.cells.clone(), q.cost, PlanEdit::Dot(q))
            };
            // Pressure is computed in the partially relaxed room and is a
            // tie-breaker only. The integer problem uses the frozen room.
            pool.insert(&f.room, id, price - cost, base, &cells, plan);
            if take {
                f.room.book(&cells, false);
                installed.extend(cells);
                greedy += 1;
            }
        }
        f.room.book(&installed, true);
        for &id in &set {
            book(f, id, false)
        }
    }
    let generated = pool.n;
    if cfg.prices > 0 {
        let tags = f.p.tags()?;
        for (v, (a, b, reads)) in f.p.lives().into_iter().enumerate() {
            let tag = tags[v];
            let id = if tag >> 31 == 1 {
                (tag & 511) as usize
            } else {
                512 + (tag >> 16) as usize
            };
            let z = f.p.tiers[v];
            if z > cfg.price_tier || reads == 0 {
                continue;
            }
            let old = Cell { z, a, b };
            for w in z.saturating_sub(cfg.prices).max(1)..=(z + cfg.prices).min(f.room.k) {
                if w == z {
                    continue;
                }
                let delta = (w as i32 - z as i32) * reads as i32;
                if delta > cfg.slack {
                    continue;
                }
                pool.insert(
                    &f.room,
                    id,
                    delta,
                    &[old],
                    &[Cell { z: w, a, b }],
                    PlanEdit::Price { v, z: w },
                );
            }
        }
    }
    let n = pool.n;
    let tried = pool.tried;
    let candidates = pool.finish(cfg.cap);
    let stats = json!({"tried":tried,"generated":generated,"all":n,"kept":candidates.len(),"raw":raw,"raw_visits":visits,
          "dot":beam.counts.solves,"states":beam.counts.visits,"greedy":greedy,
          "negative":candidates.iter().filter(|c|c.price<0).count()});
    Ok((candidates, stats))
}
