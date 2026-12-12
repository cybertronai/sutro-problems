//! Exchange any two arithmetic instructions of different outputs.
//! We reserve both complete reductions. This includes the new terminal
//! slots and the changed operation types. A multiplication entering an
//! addition slot needs both of its raw operands moved to the new slot.
use super::*;
use std::collections::BTreeSet;
use sutro_pack::clock::Dot;
use sutro_pack::cross::Catalog;

impl Columns {
    pub(super) fn exchange_slots(
        &mut self,
        model: &mut ColProblem,
        p: &Program,
        live: &[Life],
        data: &serde_json::Value,
    ) -> Result<(), String> {
        let pairs: BTreeSet<[usize; 2]> =
            serde_json::from_value(data.clone()).map_err(|e| e.to_string())?;
        if pairs.is_empty() || !self.blocks.graphs.is_empty() || !self.birth.is_empty() {
            return Err("Supply pairs without other output motion".into());
        }
        let cat = Catalog::new(p, live)?;
        let terms = cat
            .terms
            .iter()
            .map(|&x| (x.time, x))
            .collect::<BTreeMap<_, _>>();
        let owner = cat
            .groups
            .iter()
            .enumerate()
            .flat_map(|(c, events)| events.iter().map(move |e| (e.time, c)))
            .collect::<BTreeMap<_, _>>();
        self.ports = vec![None; p.ops.len() + 2];
        for [left, right] in pairs {
            if left == 0 || left >= right || right > p.ops.len() / 2 {
                return Err("invalid order".into());
            }
            self.blocks.first_graph.push(self.blocks.graphs.len());
            self.blocks.exchanges.push(vec![left, right]);
            let (left, right) = (2 * left, 2 * right);
            let a = owner
                .get(&left)
                .copied()
                .ok_or("missing first instruction")?;
            let b = owner
                .get(&right)
                .copied()
                .ok_or("missing second instruction")?;
            if a == b {
                return Err("expected two different outputs".into());
            }
            let mut add = || {
                let id = self.offset;
                self.offset += 1;
                (id, model.add_row(0..=0))
            };
            let (idx, together) = add();
            let mut bind = vec![(idx, together, 1.)];
            for (from, to) in [(left, right), (right, left)] {
                let Some(src) = terms.get(&from) else {
                    continue;
                };
                for axis in 0..2 {
                    let root = src.raw(axis);
                    let port = if let Some(dst) = terms.get(&to) {
                        let other = dst.raw(axis);
                        if root == other {
                            continue;
                        }
                        self.trees.group[other]
                            .events
                            .iter()
                            .find(|e| !e.copy && e.time == to)
                            .ok_or("no original operand at destination")?
                            .port
                    } else {
                        axis
                    };
                    let mut group = self.trees.group[root].clone();
                    let read = group
                        .events
                        .iter_mut()
                        .find(|e| !e.copy && e.time == from)
                        .ok_or("missing source")?;
                    read.time = to;
                    read.port = port;
                    group.events.sort_unstable_by_key(|e| e.time);
                    while group.events.last().unwrap().copy {
                        group.events.pop();
                    }
                    let row = add();
                    bind.push((row.0, row.1, -1.));
                    self.trees.moved[root].push((vec![row], group));
                }
            }
            self.blocks.bind.push(bind);
            self.blocks.bind.push(vec![(idx, together, -1.)]);
            for (c, from, to) in [(a, left, right), (b, right, left)] {
                let mut events = cat.groups[c].clone();
                let changed = events
                    .iter_mut()
                    .find(|e| e.time == from)
                    .ok_or("missing event")?;
                changed.time = to;
                changed.choices[0] = to;
                events.sort_unstable_by_key(|e| e.time);
                self.blocks.graphs.push(Dot::spaced(events, cat.exit, 2)?);
                self.blocks.output.push(c);
            }
        }
        Ok(())
    }

    /// Install operation kinds and result slots before rewiring. The
    /// ownership rows guarantee no ordinary column can use these slots.
    pub(super) fn set_kinds(&self, p: &mut Program, x: &[f64]) -> Result<bool, String> {
        if self.blocks.output.is_empty() {
            return Ok(false);
        }
        let mut assigned = [false; 256];
        for (&(kind, index), &amount) in self.items.iter().zip(x) {
            if amount < 0.5 || kind != blocks::BLOCK {
                continue;
            }
            let graph = self.blocks.graph_of[index];
            let c = self.blocks.output[graph];
            if std::mem::replace(&mut assigned[c], true) {
                return Err("duplicate output exchange".into());
            }
            let events = &self.blocks.graphs[graph].events;
            for e in events {
                let code = if e.product { Code::Mul } else { Code::Add };
                p.ops[e.time - 1].code = code;
            }
            p.outputs[c] = 511 + events.last().ok_or("empty graph")?.time;
        }
        Ok(assigned.contains(&true))
    }
}

/// Limit the expensive whole-schedule optimization to owners touching
/// the selected windows. All other changes are disabled, apart from the
/// original partial transfers needed to reconstruct the feasible baseline.
/// The resulting price vector may be reused as a hint only.
impl Columns {
    pub(super) fn nearby(&mut self, p: &Program, radius: usize) -> Result<(), String> {
        if self.blocks.graphs.is_empty() || self.trees.group.len() != 512 {
            return Err("nearby requires output graphs and all input groups".into());
        }
        let tags = p.tags()?;
        let mut window = vec![false; p.ops.len() + 1];
        let mut active = [false; 768];
        for (index, events) in self.blocks.graphs.iter().enumerate() {
            let c = self
                .blocks
                .output
                .get(index)
                .copied()
                .unwrap_or_else(|| (tags[511 + events.events[0].time] >> 16) as usize);
            active[512 + c] = true;
            for e in &events.events {
                // A swap changes the owner at the same time. A shift
                // has a list including its original and private times.
                if (tags[511 + e.time] >> 16) as usize != c || e.choices.len() > 1 {
                    for &t in &e.choices {
                        let lo = (t / 2).saturating_sub(radius).max(1);
                        let hi = (t / 2 + radius).min(p.ops.len() / 2);
                        window[2 * lo..=2 * hi].fill(true);
                    }
                }
            }
        }
        // Two instructions of a cycle may be different products in
        // the same output, so the owner alone cannot identify its window.
        let centers = self
            .blocks
            .exchanges
            .iter()
            .flatten()
            .chain(&self.blocks.neighborhood);
        for &t in centers {
            let lo = t.saturating_sub(radius).max(1);
            let hi = (t + radius).min(p.ops.len() / 2);
            window[2 * lo..=2 * hi].fill(true);
        }
        let owner = |tag: u32| {
            if tag >> 31 != 0 {
                (tag & 511) as usize
            } else {
                512 + (tag >> 16) as usize
            }
        };
        for (r, flag) in active.iter_mut().enumerate().take(512) {
            *flag = !self.trees.moved[r].is_empty()
                || self.trees.group[r].events.iter().any(|e| window[e.time]);
        }
        for (i, op) in p.ops.iter().enumerate() {
            if op.code != Code::Copy && window[i + 1] {
                active[owner(tags[512 + i])] = true;
            }
        }
        self.trees.locked = active[..512].iter().map(|&a| !a).collect();
        for (v, &tag) in tags.iter().enumerate() {
            if !active[owner(tag)] {
                self.trees.pooled[v] = true;
            }
        }
        self.relays
            .active
            .retain(|&route| active[owner(tags[self.routes[route].0])]);
        self.forks.ids.retain(|&id| active[id]);
        eprintln!(
            "Restricted to {} inputs and {} reductions near exchanged slots",
            active[..512].iter().filter(|&&b| b).count(),
            active[512..].iter().filter(|&&b| b).count()
        );
        Ok(())
    }
}

impl Columns {
    /// A cycle needs identical mass on each participating output,
    /// even if the LP uses several reductions on any of them.
    pub fn exchange_weights(&self, x: &[f64]) -> Result<serde_json::Value, String> {
        if self.blocks.exchanges.is_empty() {
            return Ok(json!([]));
        }
        let mut sums = vec![0.; self.blocks.graphs.len()];
        for (&(kind, index), &amount) in self.items.iter().zip(x) {
            if kind == blocks::BLOCK {
                sums[self.blocks.graph_of[index]] += amount;
            }
        }
        let mut chosen = vec![];
        for (i, pair) in self.blocks.exchanges.iter().enumerate() {
            let from = self.blocks.first_graph[i];
            let to = self
                .blocks
                .first_graph
                .get(i + 1)
                .copied()
                .unwrap_or(sums.len());
            let total = &sums[from..to];
            if total.iter().any(|&v| (total[0] - v).abs() > 1e-5)
                || total[0] < -1e-5
                || total[0] > 1.00001
            {
                return Err("unbalanced exchange".into());
            }
            if total[0] > EPS {
                chosen.push((pair, total[0]));
            }
        }
        Ok(json!(chosen))
    }
}

impl Columns {
    /// Move all the reads for one input together, and build just one
    /// graph per affected output, including outputs touched twice.
    pub(super) fn cycle_slots(
        &mut self,
        model: &mut ColProblem,
        p: &Program,
        live: &[Life],
        data: &serde_json::Value,
    ) -> Result<(), String> {
        let cycles: BTreeSet<Vec<usize>> =
            serde_json::from_value(data.clone()).map_err(|e| e.to_string())?;
        if cycles.is_empty() || !self.blocks.graphs.is_empty() || !self.birth.is_empty() {
            return Err("Supply cycles without other output motion".into());
        }
        let cat = Catalog::new(p, live)?;
        let terms = cat
            .terms
            .iter()
            .map(|&x| (x.time, x))
            .collect::<BTreeMap<_, _>>();
        let owner = cat
            .groups
            .iter()
            .enumerate()
            .flat_map(|(c, events)| events.iter().map(move |e| (e.time, c)))
            .collect::<BTreeMap<_, _>>();
        self.ports = vec![None; p.ops.len() + 2];
        for cycle in cycles {
            if !(2..=16).contains(&cycle.len())
                || cycle[0] == 0
                || cycle.iter().any(|&t| t < cycle[0] || t > p.ops.len() / 2)
                || cycle.iter().collect::<BTreeSet<_>>().len() != cycle.len()
            {
                return Err("expected 2 to 16 distinct slots beginning at the smallest".into());
            }
            let times = cycle.iter().map(|t| 2 * t).collect::<Vec<_>>();
            let mut cells = vec![];
            let mut roots = BTreeSet::new();
            for &t in &times {
                let cell = *owner.get(&t).ok_or("absent cycle slot")?;
                if !cells.contains(&cell) {
                    cells.push(cell);
                }
                if let Some(term) = terms.get(&t) {
                    roots.insert(term.raw(0));
                    roots.insert(term.raw(1));
                }
            }
            let mut add = || {
                let id = self.offset;
                self.offset += 1;
                (id, model.add_row(0..=0))
            };
            let mut binds = vec![vec![]; cells.len()];
            for j in 1..cells.len() {
                let (id, row) = add();
                binds[0].push((id, row, 1.));
                binds[j].push((id, row, -1.));
            }
            let next = |time: usize| {
                times
                    .iter()
                    .position(|&t| t == time)
                    .map_or(time, |i| times[(i + 1) % times.len()])
            };
            for root in roots {
                let axis = usize::from(root >= 256);
                let mut g = self.trees.group[root].clone();
                for e in &mut g.events {
                    if e.copy {
                        continue;
                    }
                    let to = next(e.time);
                    if to == e.time {
                        continue;
                    }
                    e.time = to;
                    e.port = if let Some(term) = terms.get(&to) {
                        self.trees.group[term.raw(axis)]
                            .events
                            .iter()
                            .find(|r| !r.copy && r.time == to)
                            .ok_or("bad destination port")?
                            .port
                    } else {
                        axis
                    };
                }
                g.events.sort_unstable_by_key(|e| e.time);
                if g.events
                    .iter()
                    .zip(&self.trees.group[root].events)
                    .all(|(a, b)| a.time == b.time && a.port == b.port)
                {
                    continue;
                }
                while g.events.last().unwrap().copy {
                    g.events.pop();
                }
                let row = add();
                binds[0].push((row.0, row.1, -1.));
                self.trees.moved[root].push((vec![row], g));
            }
            self.blocks.first_graph.push(self.blocks.graphs.len());
            self.blocks.exchanges.push(cycle);
            for (cell, bind) in cells.into_iter().zip(binds) {
                let mut events = cat.groups[cell].clone();
                for e in &mut events {
                    e.time = next(e.time);
                    e.choices[0] = e.time;
                }
                events.sort_unstable_by_key(|e| e.time);
                self.blocks.graphs.push(Dot::spaced(events, cat.exit, 2)?);
                self.blocks.bind.push(bind);
                self.blocks.output.push(cell);
            }
        }
        Ok(())
    }
}
