//! Rewire and retime existing captures, then find their cheapest feasible
//! tiers. Unlike the relay search, this method can keep an original capture
//! exactly at its old operation boundary and insert a new one between ticks.

use crate::{
    timeline::{Timeline, UNIT},
    Config, Stats,
};
use std::collections::HashSet;
use std::rc::Rc;
use sutro16::{Code, Program};
use sutro_copy_search::{Cell, Mt, Plan, Replica, Room};

const ROOT: usize = usize::MAX;

#[derive(Clone, PartialEq)]
struct Shape {
    nodes: Vec<Replica>,
    edges: Vec<usize>,
}

fn snapshot(line: &Timeline) -> Vec<Shape> {
    let mut plans: Vec<_> = (0..512)
        .map(|id| Shape {
            nodes: vec![Replica {
                at: 0,
                from: ROOT,
                z: line.p.tiers[id],
            }],
            edges: Vec::with_capacity(16),
        })
        .collect();
    let mut local = vec![0; line.p.tiers.len()];
    for (i, op) in line.p.ops.iter().enumerate() {
        match op.code {
            Code::Copy => {
                let shape = &mut plans[line.owner[op.a]];
                local[512 + i] = shape.nodes.len();
                shape.nodes.push(Replica {
                    at: (i + 1) * UNIT,
                    from: local[op.a],
                    z: line.p.tiers[512 + i],
                });
            }
            Code::Mul => {
                plans[line.owner[op.a]].edges.push(local[op.a]);
                plans[line.owner[op.b]].edges.push(local[op.b]);
            }
            Code::Add => {}
        }
    }
    plans
}

impl Shape {
    fn reads(&self, req: &[usize]) -> Vec<Vec<usize>> {
        let mut uses = vec![Vec::new(); self.nodes.len()];
        for n in &self.nodes[1..] {
            uses[n.from].push(n.at)
        }
        for (&idx, &t) in self.edges.iter().zip(req) {
            uses[idx].push(t)
        }
        uses
    }
    fn compact(mut self) -> Self {
        let mut order: Vec<_> = (0..self.nodes.len()).collect();
        order.sort_unstable_by_key(|&i| self.nodes[i].at);
        let mut active = vec![false; self.nodes.len()];
        for &e in &self.edges {
            active[e] = true
        }
        for &i in order.iter().rev() {
            if i != 0 && active[i] {
                active[self.nodes[i].from] = true
            }
        }
        let mut nodes = Vec::with_capacity(order.len());
        let mut ids = vec![ROOT; order.len()];
        for i in order {
            if !active[i] {
                continue;
            }
            let mut n = self.nodes[i];
            ids[i] = nodes.len();
            if i != 0 {
                n.from = ids[n.from];
                assert_ne!(n.from, ROOT);
            }
            nodes.push(n);
        }
        for e in &mut self.edges {
            *e = ids[*e]
        }
        self.nodes = nodes;
        self
    }
    fn fold(&self, raw: usize, req: &[usize], mut emit: impl FnMut(Shape)) {
        let uses = self.reads(req);
        for (j, &node) in self.nodes.iter().enumerate().skip(1) {
            let p = node.from;
            if p == 0 {
                continue;
            }
            let Some(first) = uses[p].iter().copied().filter(|&t| t != node.at).min() else {
                continue;
            };
            let Some(&cut) = uses[j].iter().min() else {
                continue;
            };
            for (src, source) in self.nodes.iter().enumerate() {
                if src == p || source.at >= node.at || source.z > self.nodes[p].z + 2 {
                    continue;
                }
                let end = uses[src]
                    .iter()
                    .copied()
                    .filter(|&t| t < node.at)
                    .max()
                    .unwrap_or(source.at);
                for (target, dst) in self.nodes.iter().enumerate() {
                    if target == p || target == j || dst.at >= first || dst.z > self.nodes[p].z + 5
                    {
                        continue;
                    }
                    let mut trial = self.clone();
                    trial.nodes[j].from = src;
                    for n in &mut trial.nodes[1..] {
                        if n.from == p {
                            n.from = target
                        }
                    }
                    for e in &mut trial.edges {
                        if *e == p {
                            *e = target
                        }
                    }
                    let mut positions = [source.at, end.wrapping_sub(UNIT), end, node.at - UNIT];
                    positions.sort_unstable();
                    for (i, &pos) in positions.iter().enumerate() {
                        if i > 0 && pos == positions[i - 1] || pos >= cut {
                            continue;
                        }
                        let at = pos + 48 + 64 * raw;
                        if at <= source.at || at >= cut {
                            continue;
                        }
                        trial.nodes[j].at = at;
                        emit(trial.clone().compact());
                    }
                }
            }
        }
    }
}

struct Row {
    node: usize,
    a: usize,
    b: usize,
    w: i32,
    choices: u32,
}

fn assign(
    room: &mut Room,
    rows: &[Row],
    price: i32,
    best: &mut i32,
    levels: &mut [usize],
    result: &mut Vec<usize>,
) {
    if price >= *best {
        return;
    }
    let Some((row, rest)) = rows.split_first() else {
        *best = price;
        result.clear();
        result.extend_from_slice(levels);
        return;
    };
    let mut zs = row.choices;
    let min = zs.trailing_zeros();
    while zs != 0 {
        let z = zs.trailing_zeros();
        zs &= zs - 1;
        let cost = price + (z - min) as i32 * row.w;
        if cost >= *best {
            break;
        }
        let z = z as usize;
        if room.end(z, row.a) < row.b {
            continue;
        }
        let cell = Cell {
            z,
            a: row.a,
            b: row.b,
        };
        room.change(cell, false);
        levels[row.node] = z;
        assign(room, rest, cost, best, levels, result);
        room.change(cell, true);
    }
}

type Signature = Vec<(usize, usize, i32)>;
struct OptionTree {
    plan: Plan,
    levels: Vec<usize>,
    cost: i32,
}

/// Nearby product, sibling and addition lives can exchange tiers when their
/// input tree changes. Keep each release set small enough for joint coloring.
fn companions(line: &Timeline, r: usize, rng: &mut Mt, cfg: &Config) -> Vec<(usize, Cell)> {
    let mut group = Vec::new();
    if cfg.direction != "support" {
        return group;
    }
    let mut ports = line.ports[r].clone();
    rng.shuffle(&mut ports);
    for (tick, _) in ports {
        let v = 511 + tick;
        let t = line.lives[v].1;
        let op = line.p.ops[t - 1];
        let other = if op.a == v { op.b } else { op.a };
        let mut choices = vec![v, other, 511 + t];
        if cfg.kind == "chain" {
            let mut u = 511 + t;
            while line.lives[u].1 <= line.p.ops.len() && choices.len() < cfg.blockers + 2 {
                u = 511 + line.lives[u].1;
                choices.push(u);
            }
        } else if cfg.kind == "mixed" {
            rng.shuffle(&mut choices)
        } else {
            choices.sort_by_key(|&u| line.p.tiers[u])
        }
        for id in choices {
            let (a, b, w) = line.lives[id];
            if w != 1 || cfg.kind == "short" && b - a > 8 || group.iter().any(|&(v, _)| v == id) {
                continue;
            }
            group.push((
                id,
                Cell {
                    a,
                    b,
                    z: line.p.tiers[id],
                },
            ));
            if group.len() == cfg.blockers.max(1) {
                return group;
            }
        }
    }
    group
}

fn cheapest(
    mut shape: Shape,
    base: &Shape,
    room: &mut Room,
    req: &[usize],
    limit: i32,
    seen: &mut HashSet<Signature>,
    support: &[(usize, Cell)],
) -> Option<OptionTree> {
    if shape == *base && support.is_empty() {
        return None;
    }
    let mut signature: Vec<_> = shape.nodes.iter().map(|n| (n.at, n.at, 0)).collect();
    let mut touch = |node: usize, tick: usize| {
        let (_, ref mut stop, ref mut reads) = signature[node];
        *stop = (*stop).max(tick);
        *reads += 1;
    };
    for n in &shape.nodes[1..] {
        touch(n.from, n.at)
    }
    for (&e, &tick) in shape.edges.iter().zip(req) {
        touch(e, tick)
    }
    if !seen.insert(signature.clone()) {
        return None;
    }
    signature.extend(support.iter().map(|(_, c)| (c.a * UNIT, c.b * UNIT, 1)));
    let mut rows = Vec::with_capacity(signature.len());
    let mut bound = 0;
    for (node, (start, stop, w)) in signature.into_iter().enumerate() {
        let a = start / UNIT;
        let b = stop.div_ceil(UNIT);
        assert!(a < b && w > 0);
        let mut choices = 0u32;
        for z in 1..=room.k {
            if room.end(z, a) >= b {
                choices |= 1 << z
            }
        }
        if choices == 0 {
            return None;
        }
        bound += choices.trailing_zeros() as i32 * w;
        if bound > limit {
            return None;
        }
        rows.push(Row {
            node,
            a,
            b,
            w,
            choices,
        });
    }
    rows.sort_by_key(|r| (r.choices.count_ones(), -r.w));
    let mut result = Vec::new();
    let mut best = limit + 1;
    assign(
        room,
        &rows,
        bound,
        &mut best,
        &mut vec![0; rows.len()],
        &mut result,
    );
    if result.is_empty() {
        return None;
    }
    let mut cells = vec![Cell { z: 0, a: 0, b: 0 }; shape.nodes.len()];
    for r in rows {
        if r.node >= shape.nodes.len() {
            continue;
        }
        let z = result[r.node];
        shape.nodes[r.node].z = z;
        cells[r.node] = Cell { z, a: r.a, b: r.b };
    }
    let levels = result.split_off(shape.nodes.len());
    if shape == *base && support.iter().zip(&levels).all(|((_, c), &z)| c.z == z) {
        return None;
    }
    let plan = Plan {
        nodes: shape.nodes,
        edges: shape.edges,
        cost: best - levels.iter().sum::<usize>() as i32,
        cells,
    };
    Some(OptionTree {
        plan,
        levels,
        cost: best,
    })
}

pub fn sweep(p: Program, cfg: &Config) -> (Program, Stats) {
    let before = p.score();
    let mut line = Timeline::new(p, 1);
    let bases = snapshot(&line);
    let donors = if matches!(
        cfg.direction.as_str(),
        "trees" | "graft" | "legacy" | "support"
    ) {
        templates(&line, &bases)
    } else {
        Default::default()
    };
    let mut rng = Mt::python(cfg.seed);
    let mut order: Vec<_> = (0..512).collect();
    rng.shuffle(&mut order);
    let mut stats = Stats::default();
    let mut spend = cfg.spend;
    for r in order {
        if cfg.count > 0 && stats.tested >= cfg.count {
            break;
        }
        stats.tested += 1;
        let support = companions(&line, r, &mut rng, cfg);
        let old = line.costs[r] + support.iter().map(|(_, c)| c.z as i32).sum::<i32>();
        let req = line.requests(r, 0, 0).map(|t| t * UNIT);
        let base = &bases[r];
        let budget = if rng.chance() < 0.05 { spend.min(1) } else { 0 };
        let allow = cfg.neutral == 1. || rng.chance() < cfg.neutral;
        let limit = old + budget - i32::from(!allow);
        let mut best = None;
        let mut prefix = (i32::MAX, 0, 0.);
        let mut seen = HashSet::new();
        line.book(r, true);
        for &(_, cell) in &support {
            line.room.change(cell, true)
        }
        let mut emit = |shape| {
            stats.placements += 1;
            if let Some(q) = cheapest(
                shape,
                base,
                &mut line.room,
                &req,
                limit,
                &mut seen,
                &support,
            ) {
                stats.offers += 1;
                let key = (
                    q.cost - 2 * i32::from(q.cost > old),
                    q.plan.nodes.len() as i32 * cfg.pref,
                    rng.chance(),
                );
                if key < prefix {
                    best = Some(q);
                    prefix = key
                }
            }
        };
        let mode = if cfg.direction == "support" {
            emit(base.clone());
            "trees"
        } else {
            cfg.direction.as_str()
        };
        if matches!(mode, "bridge" | "trees" | "legacy") {
            base.bridge(r, &req, &mut emit)
        }
        if matches!(mode, "fold" | "trees") {
            base.fold(r, &req, &mut emit)
        }
        if matches!(mode, "local" | "trees" | "legacy") {
            base.local(r, &req, &mut emit)
        }
        if !donors[r / 256].is_empty() {
            base.graft(r, &req, &donors[r / 256], &mut emit)
        }
        if let Some(q) = best {
            let gain = old - q.cost;
            stats.gain += gain;
            stats.events.push((r, 0, gain));
            spend += gain.min(0);
            for (&(v, mut cell), z) in support.iter().zip(q.levels) {
                cell.z = z;
                line.p.tiers[v] = z;
                line.room.change(cell, false);
            }
            line.install(r, Rc::new(q.plan));
        } else {
            for &(_, cell) in &support {
                line.room.change(cell, false)
            }
            line.book(r, false)
        }
    }
    let out = line.emit_precise(&mut stats, true);
    assert_eq!(out.score() as i32, before as i32 - stats.gain);
    (out, stats)
}

#[derive(Clone, Hash, PartialEq, Eq)]
struct Template {
    ranks: Vec<usize>,
    parents: Vec<usize>,
    edges: Vec<usize>,
}

fn templates(line: &Timeline, bases: &[Shape]) -> [Vec<Template>; 2] {
    let mut seen: [HashSet<Template>; 2] = Default::default();
    let mut pools: [Vec<Template>; 2] = Default::default();
    for (r, base) in bases.iter().enumerate() {
        let req = line.requests(r, 0, 0).map(|t| t * UNIT);
        let q = Template {
            ranks: base.nodes[1..]
                .iter()
                .map(|n| req.partition_point(|&t| t < n.at))
                .collect(),
            parents: base.nodes[1..].iter().map(|n| n.from).collect(),
            edges: base.edges.clone(),
        };
        if seen[r / 256].insert(q.clone()) {
            pools[r / 256].push(q)
        }
    }
    pools
}

impl Shape {
    /// Copy an entire routing scheme between two inputs of one matrix,
    /// preserving the demand rank at which each copy first becomes available.
    fn graft(&self, r: usize, req: &[usize], donors: &[Template], emit: &mut impl FnMut(Shape)) {
        let mut occupied: [Vec<usize>; 16] = Default::default();
        for n in &self.nodes[1..] {
            occupied[req.partition_point(|&t| t < n.at)].push(n.at)
        }
        for tpl in donors {
            let mut multiplicity = [0; 16];
            for &k in &tpl.ranks {
                multiplicity[k] += 1
            }
            for inherit in [true, false] {
                let mut nodes = vec![Replica {
                    at: 0,
                    z: 1,
                    from: ROOT,
                }];
                let mut pos = [0; 16];
                for (j, (&k, &from)) in tpl.ranks.iter().zip(&tpl.parents).enumerate() {
                    let at = if inherit && occupied[k].len() == multiplicity[k] {
                        occupied[k][pos[k]]
                    } else {
                        req[k] - UNIT + 1 + 64 * r + j
                    };
                    pos[k] += 1;
                    nodes.push(Replica { at, z: 1, from });
                }
                if nodes.len() == self.nodes.len()
                    && tpl.edges == self.edges
                    && nodes
                        .iter()
                        .zip(&self.nodes)
                        .all(|(a, b)| a.at == b.at && a.from == b.from)
                {
                    continue;
                }
                emit(Self {
                    nodes,
                    edges: tpl.edges.clone(),
                });
            }
        }
    }

    /// Reconnect descendants across an idle gap to an early copy, optionally
    /// inserting a fresh capture that survives until the distant cluster.
    fn bridge(&self, r: usize, req: &[usize], emit: &mut impl FnMut(Shape)) {
        let reads = self.reads(req);
        for (k, pair) in req.windows(2).enumerate() {
            let (left, right) = (pair[0], pair[1]);
            if right - left < 40 * UNIT {
                continue;
            }
            for cut in [left, (left + right) / 2] {
                let connect = |idx: usize| {
                    let mut trial = self.clone();
                    for n in &mut trial.nodes[1..] {
                        if n.at > cut && self.nodes[n.from].at <= cut {
                            n.from = idx
                        }
                    }
                    for edge in &mut trial.edges[k + 1..] {
                        if self.nodes[*edge].at <= cut {
                            *edge = idx
                        }
                    }
                    trial
                };
                let insert = self.nodes.len();
                let next = connect(insert);
                let bound = next
                    .nodes
                    .iter()
                    .find(|n| n.from == insert)
                    .map_or(right, |n| n.at.min(right));
                if next == *self {
                    continue;
                }
                for (j, n) in self.nodes.iter().enumerate() {
                    if n.at > left {
                        continue;
                    }
                    emit(connect(j).compact());
                    let end = reads[j]
                        .iter()
                        .copied()
                        .filter(|&t| t <= left)
                        .max()
                        .unwrap_or(n.at);
                    let mut points = [n.at, end.wrapping_sub(UNIT), end, left - UNIT, left];
                    points.sort_unstable();
                    for (i, &pos) in points.iter().enumerate() {
                        if i > 0 && pos == points[i - 1] || pos >= bound {
                            continue;
                        }
                        let at = pos + 42 + 64 * r;
                        if at <= n.at || at >= bound {
                            continue;
                        }
                        let mut q = next.clone();
                        q.nodes.push(Replica { at, z: 1, from: j });
                        emit(q.compact());
                    }
                }
            }
        }
    }

    /// Move a contiguous group of uses onto an existing alias, create a new
    /// alias for that group, or retime an existing capture relative to uses.
    fn local(&self, r: usize, req: &[usize], emit: &mut impl FnMut(Shape)) {
        let mut uses = vec![Vec::<(usize, i32)>::new(); self.nodes.len()];
        for (i, n) in self.nodes.iter().enumerate().skip(1) {
            uses[n.from].push((n.at, -(i as i32)))
        }
        for (i, &v) in self.edges.iter().enumerate() {
            uses[v].push((req[i], i as i32))
        }
        for items in &mut uses {
            items.sort_unstable()
        }
        for (src, items) in uses.iter().enumerate() {
            for start in 0..items.len() {
                for stop in start + 1..=items.len() {
                    if start > 0 && stop != items.len() && stop - start > 1 {
                        continue;
                    }
                    let moved = items[start].0;
                    let branch = |alt: usize| {
                        let mut q = self.clone();
                        for &(_, i) in &items[start..stop] {
                            if i < 0 {
                                q.nodes[(-i) as usize].from = alt
                            } else {
                                q.edges[i as usize] = alt
                            }
                        }
                        q
                    };
                    for (alt, node) in self.nodes.iter().enumerate() {
                        if alt == src || node.at >= moved {
                            continue;
                        }
                        emit(branch(alt).compact());
                    }
                    let first = if start == 0 {
                        self.nodes[src].at
                    } else {
                        items[start - 1].0
                    };
                    for point in [first, moved - UNIT] {
                        let at = point + 1 + 64 * r;
                        if at >= moved || at <= self.nodes[src].at {
                            continue;
                        }
                        let mut q = branch(self.nodes.len());
                        q.nodes.push(Replica {
                            at,
                            z: 1,
                            from: src,
                        });
                        emit(q.compact());
                    }
                }
            }
            if src != 0 {
                let parent = self.nodes[src].from;
                let lo = self.nodes[parent].at;
                let hi = items[0].0;
                let mut points = vec![lo, hi - UNIT];
                points.extend(
                    uses[parent]
                        .iter()
                        .filter_map(|&(at, _)| (lo < at && at < hi).then_some(at)),
                );
                for x in legacy_points(points) {
                    let at = x + 1 + 64 * r;
                    if lo < at && at < hi {
                        let mut q = self.clone();
                        q.nodes[src].at = at;
                        emit(q);
                    }
                }
            }
        }
    }
}

/// Replay the integer set iteration order of the original retiming sweep.
/// Every point is an original tick times 65536. The hash of each such small
/// nonnegative integer is itself. Changing this order changes random tie draws.
fn legacy_points(points: Vec<usize>) -> Vec<usize> {
    fn insert(table: &mut [usize], v: usize) -> bool {
        let mask = table.len() - 1;
        let mut i = v & mask;
        let mut p = v;
        loop {
            let last = if i + 9 <= mask { i + 9 } else { i };
            for slot in &mut table[i..=last] {
                if *slot == v {
                    return false;
                }
                if *slot == ROOT {
                    *slot = v;
                    return true;
                }
            }
            p >>= 5;
            i = (i * 5 + 1 + p) & mask;
        }
    }
    let mut table = vec![ROOT; 8];
    let mut count = 0usize;
    for v in points {
        if !insert(&mut table, v) {
            continue;
        }
        count += 1;
        if count * 5 >= (table.len() - 1) * 3 {
            let mut large = vec![ROOT; (count * 4 + 1).next_power_of_two()];
            for prior in table.into_iter().filter(|&x| x != ROOT) {
                insert(&mut large, prior);
            }
            table = large;
        }
    }
    table.into_iter().filter(|&x| x != ROOT).collect()
}
