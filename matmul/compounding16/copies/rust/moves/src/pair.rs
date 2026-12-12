//! Resolve conflicts between two independently rerouted input trees.
use crate::{Config, Stats};
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashSet};
use std::rc::Rc;
use sutro_copy_search::{Ban, Engine, Mt, Plan, Room};

type Plans = [Rc<Plan>; 2];
type Blocks = [Vec<Ban>; 2];

#[allow(clippy::too_many_arguments)]
pub fn solve(
    room: &Room,
    engine: &mut Engine,
    requests: [&[usize]; 2],
    costs: [i32; 2],
    neutral: bool,
    cfg: &Config,
    rng: &mut Mt,
    stats: &mut Stats,
) -> Option<Plans> {
    let budget = costs[0] + costs[1] - i32::from(!neutral);
    let mut cache: Vec<(usize, Vec<Ban>, Rc<Plan>)> = Vec::new();
    let mut plan = |j: usize, blocked: &[Ban], cap: i32| -> Option<Rc<Plan>> {
        if let Some((_, _, q)) = cache.iter().find(|(i, b, _)| *i == j && b == blocked) {
            return (q.cost <= cap).then(|| q.clone());
        }
        stats.solves += 1;
        let q = engine.solve(
            room,
            requests[j],
            cap,
            cfg.live,
            cfg.add,
            cfg.pref,
            rng.seed32(),
            blocked,
        );
        stats.visits += engine.visits;
        let q = Rc::new(q?);
        cache.push((j, blocked.to_vec(), q.clone()));
        Some(q)
    };
    let mut nodes: Vec<(Plans, Blocks)> = Vec::new();
    let mut pending = BinaryHeap::new();
    let mut seen: HashSet<Blocks> = HashSet::new();
    for (j, &cost) in costs.iter().enumerate() {
        let Some(a) = plan(j, &[], cost - i32::from(!neutral)) else {
            continue;
        };
        let b = plan(1 - j, &[], budget - a.cost)?;
        pending.push(Reverse((a.cost + b.cost, 0usize)));
        nodes.push((if j == 0 { [a, b] } else { [b, a] }, Default::default()));
        stats.promising += 1;
        break;
    }
    for _ in 0..cfg.limit {
        let Reverse((_, index)) = pending.pop()?;
        stats.nodes += 1;
        let (paths, blocked) = nodes[index].clone();
        let Some(clash) = room.intersection(&paths[0].cells, &paths[1].cells, cfg.mode) else {
            return Some(paths);
        };
        for j in 0..2 {
            let mut next = blocked.clone();
            let Err(pos) = next[j].binary_search(&clash) else {
                continue;
            };
            next[j].insert(pos, clash);
            if !seen.insert(next.clone()) {
                continue;
            }
            let Some(q) = plan(j, &next[j], budget - paths[1 - j].cost) else {
                continue;
            };
            let mut chosen = paths.clone();
            chosen[j] = q;
            pending.push(Reverse((chosen[0].cost + chosen[1].cost, nodes.len())));
            nodes.push((chosen, next));
        }
    }
    stats.capped += usize::from(!pending.is_empty());
    None
}
