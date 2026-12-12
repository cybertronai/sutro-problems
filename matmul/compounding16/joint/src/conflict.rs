//! Conflict-based search. Independently plan each affected input and one
//! output. If a tier overflows, any feasible repair must either move one
//! of the implicated inputs or make the output leave more room there.
//! Branch on these choices and replan only the affected participant.
use crate::{
    dots::{Beam, Calendar, Tree},
    frame::Frame,
    Options,
};
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashSet};
use std::rc::Rc;
use sutro_copy_search::{Ban, Cell, Engine, Mt, Plan, Room};

#[derive(Default, Debug)]
pub struct Stats {
    pub raw: u64,
    pub visits: u64,
    pub nodes: u64,
    pub capped: u64,
    pub promising: u64,
    pub conflicts: [usize; 3],
    pub rejected: u64,
}
pub struct Solver {
    pub raw: Engine,
    pub beam: Beam,
    pub stats: Stats,
    events: Vec<(usize, usize, i8, usize)>,
}
#[derive(Clone, Hash, Default, PartialEq, Eq)]
struct Rules {
    ins: Vec<Vec<Ban>>,
    out: Vec<(Ban, u8)>,
}
#[derive(Clone)]
pub struct Paths {
    pub ins: Vec<Rc<Plan>>,
    pub out: Rc<Tree>,
}
impl Paths {
    pub fn cost(&self) -> i32 {
        self.ins.iter().map(|p| p.cost).sum::<i32>() + self.out.cost
    }
}
struct Clash {
    slot: Ban,
    mask: usize,
    reserve: u8,
}

fn conflict(
    events: &mut Vec<(usize, usize, i8, usize)>,
    room: &Room,
    paths: &Paths,
    mode: usize,
) -> Option<Clash> {
    // The same input never needs two concurrent replicas in the same tier.
    // The output may have several live values per tier. Track their count.
    events.clear();
    let mut add = |c: Cell, index: usize| {
        events.push((c.z, c.a, 1, index));
        events.push((c.z, c.b, -1, index));
    };
    for (j, p) in paths.ins.iter().enumerate() {
        for &c in &p.cells {
            add(c, 1 << j)
        }
    }
    for &c in &paths.out.cells {
        add(c, 0)
    }
    events.sort_unstable();
    let mut sum = 0usize;
    let mut mask = 0usize;
    let mut prev = 0;
    let mut winner = None;
    let mut best = 0;
    for &(z, t, delta, bit) in events.iter() {
        let inputs = mask.count_ones() as usize;
        if prev < t && inputs > 0 && inputs + sum > 1 {
            if let Some((length, t)) = room.deficit(z, prev, t, inputs + sum, mode) {
                let cap = room.count(z, t);
                // The input-only conflict is sufficient when even dropping
                // the entire reduction would not free enough slots.
                let reserve = if inputs > cap {
                    0
                } else {
                    (cap - sum + 1) as u8
                };
                let from = if reserve == 0 {
                    cap + 1
                } else {
                    reserve as usize
                };
                let mut selected = mask;
                while (selected.count_ones() as usize) > from {
                    selected &= selected - 1
                }
                if length > best {
                    best = length;
                    winner = Some(Clash {
                        slot: Ban { t, z },
                        mask: selected,
                        reserve,
                    });
                    if mode < 2 {
                        return winner;
                    }
                }
            }
        }
        if bit == 0 {
            sum = sum.checked_add_signed(delta as isize).unwrap()
        } else if delta > 0 {
            assert_eq!(mask & bit, 0);
            mask |= bit;
        } else {
            debug_assert_ne!(mask & bit, 0);
            mask &= !bit;
        }
        prev = t;
    }
    winner
}

impl Solver {
    pub fn new(n: usize) -> Self {
        Self {
            raw: Engine::new(n),
            beam: Beam::default(),
            stats: Stats::default(),
            events: Vec::with_capacity(150),
        }
    }
    pub fn solve(
        &mut self,
        f: &Frame,
        raws: &[usize],
        g: usize,
        budget: i32,
        cfg: &Options,
        rng: &mut Mt,
    ) -> Option<Paths> {
        let req = raws.iter().map(|&r| f.demand(r)).collect::<Vec<_>>();
        let mut stored: Vec<(usize, Vec<Ban>, Rc<Plan>)> = vec![];
        let mut input = |j: usize, ban: &[Ban], upper: i32, rng: &mut Mt| -> Option<Rc<Plan>> {
            if let Some((_, _, p)) = stored.iter().find(|(i, b, _)| *i == j && b == ban) {
                return (p.cost <= upper).then(|| p.clone());
            }
            self.stats.raw += 1;
            let ans = self.raw.solve(
                &f.room,
                &req[j],
                upper,
                cfg.live,
                cfg.add,
                cfg.pref,
                rng.seed32(),
                ban,
            );
            self.stats.visits += self.raw.visits;
            let plan = Rc::new(ans?);
            stored.push((j, ban.to_vec(), plan.clone()));
            Some(plan)
        };
        let mut ins = Vec::with_capacity(raws.len());
        let mut allowance = budget;
        for (j, &raw) in raws.iter().enumerate() {
            let q = input(j, &[], f.ins[raw].cost + cfg.slack, rng)?;
            allowance -= q.cost;
            ins.push(q);
        }
        if allowance < 46 {
            return None;
        }
        let cal = Calendar::new(&f.room, &f.schedule(g), &f.outs[g].adds, cfg.params.span);
        let mut trees: Vec<(Vec<(Ban, u8)>, Rc<Tree>)> = vec![];
        let mut output = |rules: &[(Ban, u8)], upper: i32, rng: &mut Mt| -> Option<Rc<Tree>> {
            if let Some((_, q)) = trees.iter().find(|(b, _)| b == rules) {
                return (q.cost <= upper).then(|| q.clone());
            }
            let tree =
                Rc::new(
                    self.beam
                        .solve(&f.room, &cal, rules, upper, cfg.params, rng.seed32())?,
                );
            trees.push((rules.to_vec(), tree.clone()));
            Some(tree)
        };
        let out = output(&[], allowance, rng)?;
        let paths = Paths { ins, out };
        self.stats.promising += 1;
        let mut queue = BinaryHeap::new();
        let mut nodes = vec![];
        let mut seen = HashSet::new();
        queue.push(Reverse((paths.cost(), 0)));
        nodes.push((
            paths,
            Rules {
                ins: vec![vec![]; raws.len()],
                out: vec![],
            },
        ));
        for _ in 0..cfg.limit {
            let Reverse((cost, index)) = queue.pop()?;
            self.stats.nodes += 1;
            let (current, rules) = nodes[index].clone();
            let Some(Clash {
                slot,
                mask,
                reserve,
            }) = conflict(&mut self.events, &f.room, &current, cfg.policy)
            else {
                return Some(current);
            };
            self.stats.conflicts[(reserve as usize).min(2)] += 1;
            for j in 0..=raws.len() {
                let mut next = rules.clone();
                let mut chosen = current.clone();
                if j == raws.len() {
                    if reserve == 0 {
                        continue;
                    }
                    match next.out.binary_search_by_key(&slot, |x| x.0) {
                        Ok(i) => {
                            assert!(next.out[i].1 < reserve);
                            next.out[i].1 = reserve
                        }
                        Err(i) => next.out.insert(i, (slot, reserve)),
                    }
                    if !seen.insert(next.clone()) {
                        continue;
                    }
                    let Some(q) = output(&next.out, budget - cost + current.out.cost, rng) else {
                        continue;
                    };
                    chosen.out = q;
                } else {
                    if mask & (1 << j) == 0 {
                        continue;
                    }
                    let b = &mut next.ins[j];
                    let Err(pos) = b.binary_search(&slot) else {
                        panic!("an input violated a ban")
                    };
                    b.insert(pos, slot);
                    if !seen.insert(next.clone()) {
                        continue;
                    }
                    let Some(q) = input(j, &next.ins[j], budget - cost + current.ins[j].cost, rng)
                    else {
                        continue;
                    };
                    chosen.ins[j] = q;
                }
                let price = chosen.cost();
                if price > budget {
                    self.stats.rejected += 1;
                    continue;
                }
                queue.push(Reverse((price, nodes.len())));
                nodes.push((chosen, next));
            }
        }
        self.stats.capped += u64::from(!queue.is_empty());
        None
    }
}
