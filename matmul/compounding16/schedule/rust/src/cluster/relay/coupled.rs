//! Coordinate several input trees with a single arithmetic schedule for all
//! changed outputs. Each branch forbids one capture at a contested slot or
//! lowers the arithmetic occupancy allowed there. The joint beam schedules
//! different outputs at the same tick, so contention uses their combined
//! peak during the tick, rather than a sum of independent per-output peaks.
use super::*;
use std::collections::HashSet;
use sutro_copy_search::Ban;

#[derive(Default, Hash, PartialEq, Eq, Clone)]
struct Rules {
    trees: Vec<Vec<Ban>>,
    reduction: Vec<(Ban, i8)>,
}
#[derive(Clone)]
struct DotPlans {
    plans: Vec<Plan>,
    peak: Vec<Claim>,
    cost: i32,
}
impl DotPlans {
    fn new(plans: Vec<Plan>, end: usize) -> Self {
        let mut events = Vec::with_capacity(31 * plans.len());
        let cost = plans.iter().map(|q| q.cost).sum();
        for p in &plans {
            events.extend_from_slice(&p.events);
        }
        events.sort_by_key(|e| (e.at, e.left > 0));
        let peak = Plan { cost, events }.claims(end);
        Self { plans, peak, cost }
    }
}
#[derive(Clone)]
struct Paths {
    trees: Vec<Rc<Copies>>,
    reduction: Rc<DotPlans>,
    rules: Rules,
    total: i32,
}
#[derive(Default)]
struct Conflict {
    slot: Option<Ban>,
    mask: u16,
    arithmetic: Option<i8>,
    duration: usize,
}

fn violation(room: &Room, node: &Paths, mode: usize) -> Option<Conflict> {
    let mut events = Vec::with_capacity(2 * (node.reduction.peak.len() + 30));
    for (i, p) in node.trees.iter().enumerate() {
        for c in &p.cells {
            events.push((c.z, c.a, 1i8, 1u16 << i));
            events.push((c.z, c.b, -1i8, 1u16 << i));
        }
    }
    for q in &node.reduction.peak {
        events.push((q.tier, q.start, q.amount, 0));
        events.push((q.tier, q.end, -q.amount, 0));
    }
    events.sort_unstable();
    let mut winner = Conflict::default();
    let mut mask = 0u16;
    let mut used = 0i8;
    let mut last = 0;
    for (z, end, change, id) in events {
        if last < end && mask != 0 && used > 1 {
            if let Some((length, t)) = room.deficit(z, last, end, used as usize, mode.min(2)) {
                let cap = room.count(z, t);
                let count = mask.count_ones() as usize;
                let length = if mode == 3 && count > cap {
                    length + room.n
                } else {
                    length
                };
                if length > winner.duration {
                    let sums = used as usize - count;
                    let mut group = mask;
                    let k = if count > cap {
                        cap + 1
                    } else {
                        (cap + 1).saturating_sub(sums)
                    };
                    while group.count_ones() as usize > k {
                        group &= group - 1;
                    }
                    winner = Conflict {
                        slot: Some(Ban { t, z }),
                        mask: group,
                        arithmetic: (count <= cap).then(|| sums as i8 - 1),
                        duration: length,
                    };
                    if mode < 2 {
                        return Some(winner);
                    }
                }
            }
        }
        mask ^= id;
        used += change;
        last = end;
    }
    (winner.duration > 0).then_some(winner)
}

type CachedReduction = (Vec<(Ban, i8)>, Rc<DotPlans>);
struct Search<'a> {
    c: &'a Timeline,
    p: &'a Problem,
    cfg: &'a Config,
    store: &'a mut Store,
    demands: &'a [Demands],
    stats: &'a mut Stats,
    rng: &'a mut Ties,
    cached_raw: Vec<(usize, Vec<Ban>, Rc<Copies>)>,
    cached_sum: Vec<CachedReduction>,
}
impl Search<'_> {
    fn tree(&mut self, j: usize, ban: &[Ban], cap: i32) -> Option<Rc<Copies>> {
        if let Some((_, _, prior)) = self.cached_raw.iter().find(|q| q.0 == j && q.1 == ban) {
            return (prior.cost <= cap).then(|| prior.clone());
        }
        self.stats.trees += 1;
        let cfg = self.cfg;
        let p = self.store.engine.solve(
            &self.store.room,
            &self.demands[j].times,
            cap,
            cfg.live,
            cfg.add,
            cfg.pref,
            self.rng.tie() as u32,
            ban,
        );
        self.stats.raw_states += self.store.engine.visits;
        let p = Rc::new(p?);
        self.cached_raw.push((j, ban.to_vec(), p.clone()));
        Some(p)
    }
    fn reduction(&mut self, ban: &[(Ban, i8)], cap: i32) -> Option<Rc<DotPlans>> {
        if let Some((_, prior)) = self.cached_sum.iter().find(|q| q.0 == ban) {
            return (prior.cost <= cap).then(|| prior.clone());
        }
        let mut restricted;
        let room = if ban.is_empty() {
            &self.p.room
        } else {
            restricted = self.p.room.clone();
            for &(Ban { t, z }, n) in ban {
                let lo = t.saturating_sub(self.cfg.ban);
                let hi = (t + self.cfg.ban + 1).min(restricted.len());
                for row in &mut restricted[lo..hi] {
                    row[z] = row[z].min(n);
                }
            }
            &restricted
        };
        let plans = joint::solve(self.c, self.p, room, cap, self.cfg, self.rng, self.stats)?;
        let out = Rc::new(DotPlans::new(plans, room.len()));
        self.cached_sum.push((ban.to_vec(), out.clone()));
        Some(out)
    }
    fn solve(&mut self, budget: i32) -> Option<Paths> {
        let mut total = 0;
        let mut trees = Vec::new();
        for j in 0..self.demands.len() {
            let limit = self.store.cost[self.demands[j].raw] + self.cfg.extra;
            let q = self.tree(j, &[], limit)?;
            total += q.cost;
            trees.push(q);
        }
        self.stats.routed += 1;
        let reduction = self.reduction(&[], budget - total)?;
        total += reduction.cost;
        let rules = Rules {
            trees: vec![vec![]; trees.len()],
            reduction: vec![],
        };
        let mut frontier = vec![Paths {
            trees,
            reduction,
            rules,
            total,
        }];
        let mut seen = HashSet::new();
        self.stats.contested += 1;
        for _ in 0..self.cfg.coupled {
            let i = (0..frontier.len()).min_by_key(|&j| frontier[j].total)?;
            let node = frontier.swap_remove(i);
            self.stats.resource_nodes += 1;
            let Some(clash) = violation(
                self.store.oracle.as_ref().unwrap(),
                &node,
                self.cfg.conflict,
            ) else {
                self.stats.resource_success += 1;
                return Some(node);
            };
            let slot = clash.slot.unwrap();
            let spare = budget - node.total;
            for j in 0..node.trees.len() {
                if clash.mask & (1 << j) == 0 {
                    continue;
                }
                let mut next = node.clone();
                let banned = &mut next.rules.trees[j];
                let Err(k) = banned.binary_search(&slot) else {
                    continue;
                };
                banned.insert(k, slot);
                if !seen.insert(next.rules.clone()) {
                    continue;
                }
                let base = node.trees[j].cost;
                let Some(tree) = self.tree(j, &next.rules.trees[j], base + spare) else {
                    continue;
                };
                next.total += tree.cost - base;
                next.trees[j] = tree;
                frontier.push(next);
            }
            if let Some(upper) = clash.arithmetic {
                let mut next = node;
                let banned = &mut next.rules.reduction;
                match banned.binary_search_by_key(&slot, |q| q.0) {
                    Ok(i) => {
                        if banned[i].1 <= upper {
                            continue;
                        }
                        banned[i].1 = upper;
                    }
                    Err(i) => banned.insert(i, (slot, upper)),
                }
                if !seen.insert(next.rules.clone()) {
                    continue;
                }
                let base = next.reduction.cost;
                let Some(plan) = self.reduction(&next.rules.reduction, base + spare) else {
                    continue;
                };
                next.total += plan.cost - base;
                next.reduction = plan;
                frontier.push(next);
            }
        }
        self.stats.resource_limit += 1;
        None
    }
}

impl Store {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn coupled(
        &mut self,
        c: &Timeline,
        p: &Problem,
        cfg: &Config,
        rng: &mut Ties,
        stats: &mut Stats,
        demands: &[Demands],
        loans: &[Cell],
        budget: i32,
    ) -> Option<(Vec<Copies>, Vec<Plan>)> {
        // The input planner can borrow only a local subset of the
        // old arithmetic. Capacity checks release the complete reductions,
        // because the beam has rebuilt every one of their operations.
        let mut exits = Vec::with_capacity(p.positions.len() * 31);
        for pos in &p.positions {
            for &v in &c.dots[pos.dot].nodes {
                let (a, b, _) = c.lives[v];
                exits.push(Cell {
                    a,
                    b,
                    z: c.p.tiers[v],
                });
            }
        }
        let oracle = self.oracle.as_mut().unwrap();
        oracle.book(&exits, true);
        for d in demands {
            self.room.book(&self.original[d.raw], true);
            oracle.book(&self.original[d.raw], true);
        }
        self.room.book(loans, true);
        let mut search = Search {
            c,
            p,
            cfg,
            store: self,
            demands,
            stats,
            rng,
            cached_raw: vec![],
            cached_sum: vec![],
        };
        let paths = search.solve(budget);
        self.room.book(loans, false);
        let oracle = self.oracle.as_mut().unwrap();
        oracle.book(&exits, false);
        for d in demands {
            self.room.book(&self.original[d.raw], false);
            oracle.book(&self.original[d.raw], false);
        }
        let paths = paths?;
        Some((
            paths.trees.into_iter().map(|q| (*q).clone()).collect(),
            paths.reduction.plans.clone(),
        ))
    }
}
