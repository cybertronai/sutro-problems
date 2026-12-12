//! Rebuild every affected supplier by calling the copy lane's Rust planner.
//! An addition of a selected dot vacates an actual operation slot. Using
//! those slots as new product positions avoids a coarse time discretization.
mod coupled;
use super::*;
use sutro_copy_search::{Cell, Engine, Plan as Copies, Room};

pub(super) struct Store {
    room: Room,
    oracle: Option<Room>,
    engine: Engine,
    original: Vec<Vec<Cell>>,
    cost: Vec<i32>,
}

struct Demands {
    raw: usize,
    times: Vec<usize>,
    // Operand order in the original product is retained when it is moved.
    first: Vec<bool>,
}
struct Routing {
    demands: Demands,
    plan: Copies,
}

pub(super) fn targets(
    c: &Timeline,
    g: &Group,
    pos: &[Port],
    cfg: &Config,
    rng: &mut Ties,
) -> Option<Vec<usize>> {
    let n = pos.len();
    let mut old: Vec<_> = pos.iter().map(|q| q.time).collect();
    if cfg.motion == 0 {
        old.rotate_left(g.step);
        return Some(old);
    }
    let anchor = rng.below(n);
    let pivot = old[anchor];
    if cfg.motion >= 5 {
        // Even ticks are occupied by old operations. Odd ticks are free
        // gaps. Move the entire group or a chosen subset into such gaps.
        let width = cfg.radius.max(1);
        let shift = |rng: &mut Ties| 2 * rng.below(2 * width) as isize + 1 - (2 * width) as isize;
        let mut packet = old.clone();
        let delta = shift(rng);
        match cfg.motion {
            5 => {
                for t in &mut packet {
                    *t = t.saturating_add_signed(shift(rng));
                }
            }
            6 => {
                for t in &mut packet {
                    *t = t.saturating_add_signed(delta);
                }
            }
            7 => {
                let j = (anchor + g.step) % n;
                let towards = if old[j] > pivot { -1 } else { 1 };
                packet[j] = old[j].saturating_add_signed(towards * delta.abs());
            }
            8 | 9 => {
                let start = pivot.saturating_sub(1 + 2 * anchor);
                for (i, t) in packet.iter_mut().enumerate() {
                    *t = start + 2 * i;
                }
                if cfg.motion == 9 {
                    rng.shuffle(&mut packet);
                }
            }
            10 => {
                let j = (anchor + g.step) % n;
                packet[j] = pivot.saturating_add_signed(delta);
            }
            11 => {
                let j = (anchor + g.step) % n;
                let away = if old[j] > pivot { 1 } else { -1 };
                packet[j] = old[j].saturating_add_signed(away * delta.abs());
            }
            12 => {
                let j = (anchor + g.step) % n;
                packet[j] = ((pivot + old[j]) / 2) | 1;
            }
            13 => {
                // Close a second gap in the stream of non-shared inputs.
                let j = (anchor + g.step) % n;
                let other = c.input[pos[j].other];
                let mut adjacent = Vec::new();
                for q in &c.ports[other] {
                    let d = old[j].abs_diff(q.time);
                    if d > 0 && d <= width * c.scale {
                        adjacent.push(q.time);
                    }
                }
                if adjacent.is_empty() {
                    return None;
                }
                packet[j] = adjacent[rng.below(adjacent.len())] - 1 + 2 * rng.below(2);
            }
            14 => {
                let j = (anchor + g.step) % n;
                let consumer = c.lives[INPUTS + old[j] / c.scale - 1].1;
                if consumer - old[j] > width * c.scale {
                    return None;
                }
                packet[j] = consumer - 1;
            }
            15 => {
                for i in 0..n {
                    let other = old[(i + g.step) % n];
                    packet[i] = other - 1 + 2 * rng.below(2);
                }
            }
            16 => packet[anchor] = old[anchor].saturating_add_signed(delta),
            18..=20 => {
                let j = g.step % 2;
                let count = width - cfg.shift_min;
                let offset = 1 + 2 * (cfg.shift_min + (g.step / 2) % count);
                let inward = cfg.motion == 18 || (cfg.motion == 20 && g.step < 2 * count);
                let advance = (old[j] < old[1 - j]) == inward;
                packet[j] = if advance {
                    old[j] + offset
                } else {
                    old[j].saturating_sub(offset)
                };
            }
            _ => {
                let j = (anchor + g.step) % n;
                let towards = if old[j] > pivot { -1 } else { 1 };
                packet[j] = old[j].saturating_add_signed(towards * delta.abs());
                packet[anchor] = pivot.saturating_add_signed(-towards * shift(rng).abs());
            }
        }
        if packet.iter().enumerate().any(|(i, &t)| {
            t == 0
                || t >= c.room.len()
                || packet[..i].contains(&t)
                || (t % c.scale == 0 && t != old[i])
        }) {
            return None;
        }
        return Some(packet);
    }
    let mut holes = Vec::new();
    for q in pos {
        for &v in &c.dots[q.dot].nodes {
            let time = v - INPUTS + 1;
            if c.p.ops[time - 1].code == Code::Add && pivot.abs_diff(time) <= cfg.radius {
                holes.push(time);
            }
        }
    }
    if holes.is_empty() {
        return None;
    }
    rng.shuffle(&mut holes);
    if cfg.motion == 1 {
        holes.sort_by_key(|&t| t.abs_diff(pivot));
        let j = if pos.len() == 2 {
            1 - anchor
        } else {
            (anchor + g.step) % pos.len()
        };
        old[j] = holes[0];
        return Some(old);
    }
    if cfg.motion == 2 {
        if holes.len() < n {
            return None;
        }
        holes.sort_by_key(|&t| t.abs_diff(pivot));
        holes.truncate(n);
    } else {
        holes.extend(old.iter().copied());
        holes.sort_by_key(|&t| t.abs_diff(pivot));
        holes.truncate(n);
    }
    if cfg.motion == 3 {
        holes.sort_unstable();
    } else {
        rng.shuffle(&mut holes);
    }
    if holes == old {
        holes.rotate_left(g.step);
    }
    Some(holes)
}

impl Store {
    pub(super) fn new(c: &Timeline, cfg: &Config) -> Result<Self, String> {
        let max_tier = cfg.top.max(*c.p.tiers.iter().max().unwrap());
        if max_tier > 30 || cfg.live == 0 || cfg.live > 4 || cfg.add == 0 || cfg.add > 4 {
            return Err("unsupported relay bounds".into());
        }
        let mut room = Room::new(max_tier, c.room.len());
        let mut original = vec![vec![]; INPUTS];
        let mut cost = vec![0; INPUTS];
        for (v, &(a, b, w)) in c.lives.iter().enumerate() {
            let z = c.p.tiers[v];
            let cell = Cell { a, b, z };
            room.change(cell, false);
            if c.input[v] != EMPTY {
                original[c.input[v]].push(cell);
                cost[c.input[v]] += (z * w) as i32;
            }
        }
        let oracle = (cfg.coupled > 0).then(|| room.clone());
        Ok(Self {
            room,
            oracle,
            engine: Engine::new(c.room.len()),
            original,
            cost,
        })
    }
    fn plan(
        &mut self,
        demands: &[Demands],
        loans: &[Cell],
        cfg: &Config,
        rng: &mut Ties,
        stats: &mut Stats,
    ) -> Option<Vec<Copies>> {
        let mut idx: Vec<_> = (0..demands.len()).collect();
        let mut slots: Vec<_> = vec![None; idx.len()];
        for d in demands {
            self.room.book(&self.original[d.raw], true);
        }
        self.room.book(loans, true);
        let mut success = false;
        for pass in 0..cfg.routes {
            if pass == 1 {
                idx.reverse();
            } else {
                rng.shuffle(&mut idx);
            }
            let mut gain = 0;
            let mut ok = true;
            for (j, &i) in idx.iter().enumerate() {
                let d = &demands[i];
                let cap = self.cost[d.raw]
                    + if j + 1 == idx.len() {
                        gain + cfg.maxloss
                    } else {
                        cfg.extra
                    };
                stats.trees += 1;
                let path = self.engine.solve(
                    &self.room,
                    &d.times,
                    cap,
                    cfg.live,
                    cfg.add,
                    cfg.pref,
                    rng.tie() as u32,
                    &[],
                );
                stats.raw_states += self.engine.visits;
                let Some(q) = path else {
                    ok = false;
                    break;
                };
                gain += self.cost[d.raw] - q.cost;
                self.room.book(&q.cells, false);
                slots[i] = Some(q);
            }
            for q in slots.iter().flatten() {
                self.room.book(&q.cells, true);
            }
            if ok && gain >= -cfg.maxloss {
                success = true;
                break;
            }
            slots.fill(None);
        }
        self.room.book(loans, false);
        for d in demands {
            self.room.book(&self.original[d.raw], false);
        }
        success.then(|| slots.into_iter().map(Option::unwrap).collect())
    }

    pub(super) fn attempt(
        &mut self,
        c: &Timeline,
        g: &Group,
        cfg: &Config,
        rng: &mut Ties,
        stats: &mut Stats,
        allowance: i32,
    ) -> Result<Option<Solved>, String> {
        let n = cfg.arity;
        let positions: Vec<_> = if cfg.rectangle > 0 {
            c.corners(g)[..n].to_vec()
        } else {
            g.jobs[..n].iter().map(|&j| c.ports[g.raw][j]).collect()
        };
        let Some(mut targets) = targets(c, g, &positions, cfg, rng) else {
            return Ok(None);
        };
        if cfg.crossing != 0 && !c.crosses(&positions, &targets, cfg.crossing) {
            return Ok(None);
        }
        let mut transfers = positions.clone();
        let mut partner = None;
        if cfg.twins != 0 {
            // The partner has the same row (A) or column (B). Index by the
            // untouched axis so every selected dot acquires two new terms.
            let entry = |xor: usize| g.raw ^ if g.raw < 256 { xor } else { xor * 16 };
            let both = |a: usize, b: usize| a.max(b) - a.min(b);
            let alt = match cfg.twins {
                16 => (1..16)
                    .map(entry)
                    .min_by_key(|&alt| {
                        g.jobs[..n]
                            .iter()
                            .map(|&i| both(c.ports[g.raw][i].time, c.ports[alt][i].time))
                            .sum::<usize>()
                    })
                    .unwrap(),
                17 => entry(1 + rng.below(15)),
                mask => entry(mask),
            };
            if cfg.twins < 16 && alt < g.raw {
                return Ok(None);
            }
            let next: Vec<_> = g.jobs[..n].iter().map(|&j| c.ports[alt][j]).collect();
            let times: Vec<_> = next.iter().map(|q| q.time).collect();
            if cfg.span > 0 && times.iter().max().unwrap() - times.iter().min().unwrap() > cfg.span
            {
                return Ok(None);
            }
            transfers.extend_from_slice(&next);
            targets.extend((0..n).map(|j| times[(j + g.step) % n]));
            partner = Some(alt);
        }
        if cfg.distance > 0 && c.distance(&transfers, &targets) < cfg.distance {
            return Ok(None);
        }
        let moved = |t: usize| {
            transfers
                .iter()
                .position(|p| p.time == t)
                .map_or(t, |i| targets[i])
        };
        let mut roots = vec![];
        if cfg.rectangle > 0 {
            for (i, p) in transfers.iter().enumerate() {
                if cfg.rectangle == 2 || targets[i] != p.time {
                    roots.push(c.input[p.common]);
                    roots.push(c.input[p.other]);
                }
            }
            roots.sort_unstable();
            roots.dedup();
        } else {
            if cfg.relay >= 2 || cfg.motion != 0 {
                roots.push(g.raw);
                roots.extend(partner);
            }
            for (i, p) in transfers.iter().enumerate() {
                if targets[i] != p.time {
                    roots.push(c.input[p.other]);
                }
            }
        }
        let mut demands = vec![];
        for raw in roots {
            let mut reads: Vec<_> = c.ports[raw]
                .iter()
                .map(|p| {
                    let op = c.p.ops[p.time / c.scale - 1];
                    (moved(p.time), c.input[op.a] == raw)
                })
                .collect();
            reads.sort_unstable();
            let (times, first) = reads.into_iter().unzip();
            demands.push(Demands { raw, times, first });
        }
        let mut loans = vec![];
        let lo = positions
            .iter()
            .map(|p| p.time)
            .chain(targets.iter().copied())
            .min()
            .unwrap()
            .saturating_sub(cfg.radius * c.scale);
        let hi = positions
            .iter()
            .map(|p| p.time)
            .chain(targets.iter().copied())
            .max()
            .unwrap()
            .saturating_add(cfg.radius * c.scale)
            .min(c.room.len());
        for pos in &positions {
            for &v in &c.dots[pos.dot].nodes {
                let (s, e, _) = c.lives[v];
                let (a, b) = match cfg.loan {
                    1 if transfers.iter().any(|q| q.time == s) => (s, e),
                    2 => (s.max(lo), e.min(hi)),
                    3 => (s, e),
                    _ => continue,
                };
                if a < b {
                    loans.push(Cell {
                        a,
                        b,
                        z: c.p.tiers[v],
                    });
                }
            }
        }
        stats.eligible += 1;
        let serial = if cfg.coupled == 0 {
            let Some(paths) = self.plan(&demands, &loans, cfg, rng, stats) else {
                return Ok(None);
            };
            stats.routed += 1;
            Some(paths)
        } else {
            None
        };
        let mut room = c.room.clone();
        let mut products = vec![];
        let mut old = vec![];
        for p in &positions {
            c.dot_room(&mut room, p.dot, 1);
            let mut set = c.dots[p.dot].products.clone();
            for t in &mut set {
                *t = moved(*t);
            }
            set.sort_unstable();
            products.push(set);
            old.push(c.dots[p.dot].cost);
        }
        let mut supplier = 0;
        for demand in &demands {
            supplier += self.cost[demand.raw];
            for v in &self.original[demand.raw] {
                book(&mut room, v.a, v.b, v.z, 1);
            }
        }
        let guard = Problem::guards(c, &positions, &targets, cfg);
        let mut p = Problem {
            raw: g.raw,
            positions,
            targets,
            products,
            old,
            room,
            routes: vec![],
            guard,
        };
        let prior = p.old.iter().sum::<i32>();
        let (raw_plans, plans) = if let Some(paths) = serial {
            let raw = supplier - paths.iter().map(|plan| plan.cost).sum::<i32>();
            if raw > 0 {
                stats.raw_wins += 1;
            }
            for path in &paths {
                for v in &path.cells {
                    book(&mut p.room, v.a, v.b, v.z, -1);
                }
            }
            let mut plans = p.solve(c, &p.room, prior + raw + allowance, cfg, rng, stats);
            if cfg.chase > 0
                && raw > 0
                && plans
                    .as_ref()
                    .is_none_or(|q| q.iter().map(|plan| plan.cost).sum::<i32>() >= prior + raw)
            {
                stats.pursued += 1;
                if let Some(better) = p.chase(c, prior + raw - 1, cfg, stats) {
                    stats.recovered += 1;
                    plans = Some(better);
                }
            }
            let Some(plans) = plans else {
                return Ok(None);
            };
            (paths, plans)
        } else {
            let Some(solution) = self.coupled(
                c,
                &p,
                cfg,
                rng,
                stats,
                &demands,
                &loans,
                supplier + prior + allowance,
            ) else {
                return Ok(None);
            };
            solution
        };
        let raw = supplier - raw_plans.iter().map(|plan| plan.cost).sum::<i32>();
        if cfg.coupled > 0 && raw > 0 {
            stats.raw_wins += 1;
        }
        let routes: Vec<_> = demands
            .into_iter()
            .zip(raw_plans)
            .map(|(demands, plan)| Routing { demands, plan })
            .collect();
        let mut wiring = Wiring::new(c);
        for (&slot, q) in p.targets.iter().zip(&transfers) {
            let mut op = c.p.ops[q.time / c.scale - 1];
            if cfg.relay == 1 && cfg.motion == 0 {
                let id = transfers.iter().find(|x| x.time == slot).unwrap().common;
                if c.input[op.a] == c.input[id] {
                    op.a = id;
                } else {
                    op.b = id;
                }
            }
            wiring.place(c, slot, op);
        }
        for r in &routes {
            let k = r.demands.raw;
            for &v in &c.aliases[k] {
                if v >= INPUTS {
                    wiring.omit[v - INPUTS] = true;
                }
            }
            let mut names = vec![k];
            wiring.tiers[k] = r.plan.nodes[0].z;
            for node in &r.plan.nodes[1..] {
                let id = wiring.tiers.len();
                let a = names[node.from];
                wiring.added.push((
                    node.at,
                    id,
                    Op {
                        code: Code::Copy,
                        a,
                        b: a,
                    },
                ));
                wiring.tiers.push(node.z);
                names.push(id);
            }
            for ((&t, &first), &edge) in r
                .demands
                .times
                .iter()
                .zip(&r.demands.first)
                .zip(&r.plan.edges)
            {
                let op = wiring.at(c, t)?;
                if first {
                    op.a = names[edge];
                } else {
                    op.b = names[edge];
                }
            }
        }
        let reduction = prior - plans.iter().map(|x| x.cost).sum::<i32>();
        let out = p.render_with(c, &plans, wiring)?;
        Ok(Some(Solved {
            out,
            raw,
            reduction,
            partner,
            times: p.targets,
            dots: p.positions.iter().map(|q| q.dot).collect(),
        }))
    }
}
