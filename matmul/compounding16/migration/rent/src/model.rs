//! Signed interval changes use one column for a tier substitution.
//! Rather than repeat that column at every occupied cut, difference the
//! capacity equations. Every move now has exactly two endpoints per
//! affected tier. A nonnegative idle-flow arc pays the dual rent over
//! a maximal interval with no variable capacity changes.
use crate::{order::Order, paths::Paths, Bounds, Config, Prices, Z};
use highs::{Col, HighsSolutionStatus, RowProblem, Sense};
use serde_json::{json, Value};
use std::time::Instant;
use sutro16::Program;

#[derive(Clone, Copy, Debug)]
struct Move {
    v: usize,
    to: usize,
    cost: i32,
    dual: f64,
    idx: usize,
}
#[derive(Clone, Copy)]
pub(crate) struct Event {
    pub t: usize,
    pub col: Col,
    pub delta: f64,
}
pub struct Model {
    db: RowProblem,
    order: Option<Order>,
    roles: crate::roles::Roles,
    transfers: crate::carriers::Transfers,
    paths: Vec<(Bounds, Paths)>,
    links: usize,
    focus: Bounds,
    offered: Vec<Move>,
    aliases: Vec<usize>,
    terminals: usize,
    rows: usize,
    arcs: usize,
}
impl Model {
    pub fn new(
        p: &Program,
        r: &Prices,
        windows: &[Bounds],
        c: &Config,
        ordered: bool,
        initial: usize,
    ) -> Result<Self, String> {
        let mut db = RowProblem::new();
        let mut offered = vec![];
        let n = p.ops.len() + 1;
        let mut events = vec![Vec::<Event>::new(); Z];
        let mut free = vec![vec![0i32; n + 1]; Z];
        let focus = windows[0];
        let mut paths = vec![];
        let roles = crate::roles::Roles::new(&mut db, p, windows, c)?;
        if c.paths {
            for &region in windows {
                paths.push((region, Paths::new(&mut db, p, region, c, &roles)?));
            }
        }
        let mut cutoff = vec![];
        let transfers = crate::carriers::Transfers::new(&mut db, p, windows, c);
        if c.gain.is_some() {
            cutoff.extend(transfers.list.iter().map(|x| (x.disabled, x.charge)));
        }
        let order = if ordered && !c.paths {
            Some(Order::new(&mut db, p, focus, c)?)
        } else {
            None
        };
        let mut arcs = 0;
        let mut aliases = vec![];
        let mut terminals = 0;
        let mandatory = (c.elastic > 0).then(|| crate::elastic::mandatory(p, windows));
        for (z, line) in free.iter_mut().enumerate().skip(1) {
            line[0] = (2 * z - 1) as i32;
        }
        for (v, life) in p.lives().into_iter().enumerate() {
            let (a, b, w) = life;
            let old = p.tiers[v];
            let transfer = transfers.index.get(v).copied().flatten();
            let elastic = transfer.is_some()
                || c.elastic > 0
                    && paths
                        .iter()
                        .any(|(_, path)| path.bindings.raw.get(v) == Some(&true));
            if !elastic {
                free[old][a] -= 1;
                free[old][b] += 1;
            }
            let local = elastic
                || windows.iter().any(|&(lo, hi)| {
                    let left = lo.saturating_sub(c.pad);
                    let right = hi.saturating_add(c.pad);
                    a <= right && b > left && (!c.near || a >= left || b <= right.saturating_add(1))
                });
            if c.screen && !Order::touches(focus, life) && !(a <= focus.0 && b > focus.1) {
                continue;
            }
            if !local && b - a < c.long {
                continue;
            }
            let border = elastic
                || windows
                    .iter()
                    .any(|&(lo, hi)| (lo..=hi).contains(&a) || (lo..=hi + 1).contains(&b));
            let mut ranges = vec![];
            let mut last = a;
            if ordered {
                for &region in windows {
                    if !Order::touches(region, life) {
                        continue;
                    }
                    let x = a.max(region.0 + 1);
                    let y = b.min(region.1);
                    if x < y {
                        if !elastic {
                            free[old][x] += 1;
                            free[old][y] -= 1;
                        }
                        if last < x {
                            ranges.push((last, x));
                        }
                        last = y;
                    }
                }
            }
            if last < b {
                ranges.push((last, b));
            }
            let exclude_crossing = c.screen && !Order::touches(focus, life);
            let fee = |z: usize| {
                (z * w) as f64
                    - if exclude_crossing {
                        r.total((focus.0 + 1, focus.1), z)
                    } else {
                        0.
                    }
                    + ranges
                        .iter()
                        .filter(|(l, h)| l < h)
                        .map(|&s| r.total(s, z))
                        .sum::<f64>()
            };
            let min = (1..Z).map(fee).fold(f64::INFINITY, f64::min);
            let budget = if border { c.slack } else { c.outside };
            let mut list = vec![];
            for z in 1..Z {
                if z == old || !border && old.abs_diff(z) > c.radius {
                    continue;
                }
                let price = fee(z);
                if price > min + budget + 1e-6 {
                    continue;
                }
                list.push((price, z));
            }
            list.sort_unstable_by(|a, b| {
                a.0.total_cmp(&b.0)
                    .then(a.1.abs_diff(old).cmp(&b.1.abs_diff(old)))
                    .then(a.1.cmp(&b.1))
            });
            if let Some(t) = transfer.filter(|x| x.source() == v) {
                let other = p.tiers[t.operation() + crate::N];
                if other != old && !list.iter().take(c.limit).any(|x| x.1 == other) {
                    list.insert(0, (fee(other), other));
                }
            }
            let fixed = w - paths
                .iter()
                .filter_map(|(_, p)| p.bindings.discount.get(v))
                .sum::<usize>();
            let mut group = vec![];
            let mut menu = vec![];
            for (price, to) in list.into_iter().take(c.limit) {
                let cost = (to as i32 - old as i32) * fixed as i32;
                let dual = price - fee(old) - (to as f64 - old as f64) * (w - fixed) as f64;
                let dual = if c.walk > 0 || c.pressure > 0. {
                    let mut net = dual;
                    for &(lo, hi) in windows {
                        if a <= lo && b > hi {
                            net -= r.total((lo + 1, hi), to) - r.total((lo + 1, hi), old);
                        }
                    }
                    net
                } else {
                    dual
                };
                let obj = (if c.native {
                    cost as f64 + c.pressure * (dual - cost as f64)
                } else {
                    dual
                }) + c.tie;
                let col = db.add_column_with_integrality(obj, 0..=1, c.integer);
                offered.push(Move {
                    v,
                    to,
                    cost,
                    dual,
                    idx: col.index(),
                });
                menu.push((to, col));
                let gain_cost = if c.screen { dual } else { cost as f64 };
                if c.gain.is_some() && gain_cost != 0. {
                    cutoff.push((col, gain_cost));
                }
                group.push((col, 1.));
                if elastic {
                    continue;
                }
                for (z, delta) in [(old, -1.), (to, 1.)] {
                    for &(a, b) in &ranges {
                        if a < b {
                            events[z].push(Event { t: a, col, delta });
                            events[z].push(Event {
                                t: b,
                                col,
                                delta: -delta,
                            });
                        }
                    }
                }
            }
            for (_, paths) in &mut paths {
                paths.bindings.charge(&mut db, v, old, &menu);
            }
            if let Some(transfer) = transfer {
                transfer.assign(&mut db, &mut paths, &mut events, (v, life, old), &menu);
                continue;
            }
            if elastic {
                let end = mandatory.as_ref().unwrap()[v];
                debug_assert_eq!(end != 0, fixed != 0);
                aliases.push(v);
                terminals += crate::elastic::Alias {
                    v,
                    a,
                    end,
                    original: b,
                    reward: c.reward,
                    old,
                    menu: &menu,
                }
                .add(&mut db, &mut paths, &mut events);
                continue;
            }
            if group.len() > 1 {
                db.add_row(..=1, group);
            }
            for (region, path) in &mut paths {
                if Order::touches(*region, life) {
                    path.add(&mut db, v, life, old, &menu);
                }
            }
            if let Some(order) = order.as_ref().filter(|_| Order::touches(focus, life)) {
                order.occupancy(
                    &mut db,
                    &mut events,
                    (!c.native).then_some(r),
                    (v, life, old),
                    &menu,
                );
            }
        }
        let links = paths
            .iter()
            .map(|(_, p)| p.cover(&mut db, &mut events))
            .sum();
        if let Some(gain) = c.gain {
            for (_, paths) in &paths {
                cutoff.extend_from_slice(&paths.bindings.costs);
            }
            db.add_row(..=initial as i32 - p.score() as i32 - gain, cutoff);
        }
        for z in 1..Z {
            let line = &mut free[z];
            for i in 1..n {
                line[i] += line[i - 1];
            }
            let e = &mut events[z];
            if c.screen {
                crate::screen::capacity(&mut db, e, line, focus)?;
                continue;
            }
            if c.paths {
                // Coverage and exterior intervals may share a boundary.
                // Sparse HiGHS rows require one entry per column.
                e.sort_by_key(|x| (x.t, x.col.index()));
                e.dedup_by(|a, b| {
                    let same = a.t == b.t && a.col.index() == b.col.index();
                    if same {
                        b.delta += a.delta;
                    }
                    same
                });
                e.retain(|x| x.delta != 0.);
            } else {
                e.sort_by_key(|x| x.t);
            }
            let mut i = 0;
            let mut prev = None;
            let mut last = 0;
            if line[..e.first().map_or(n, |x| x.t)].iter().any(|&v| v < 0) {
                return Err("unrepairable exterior overload".into());
            }
            while i < e.len() && e[i].t < n {
                let a = e[i].t;
                let mut terms = Vec::new();
                if let Some(col) = prev {
                    terms.push((col, -1.));
                }
                while i < e.len() && e[i].t == a {
                    let event = e[i];
                    i += 1;
                    terms.push((event.col, event.delta));
                }
                let b = e.get(i).map_or(n, |x| x.t);
                let bound = *line[a..b].iter().min().unwrap();
                let rent = if c.native { 0. } else { r.total((a, b), z) };
                let slack = db.add_column(rent, 0..);
                terms.push((slack, 1.));
                let rhs = bound - last;
                db.add_row(rhs..=rhs, terms);
                arcs += 1;
                prev = Some(slack);
                last = bound;
            }
        }
        let rows = db.num_rows();
        Ok(Self {
            db,
            order,
            roles,
            transfers,
            paths,
            links,
            focus,
            offered,
            aliases,
            terminals,
            rows,
            arcs,
        })
    }

    pub fn solve(self, p: &Program, c: &Config) -> Result<(Option<Program>, Value), String> {
        let start = Instant::now();
        let mut h = self
            .db
            .try_optimise(Sense::Minimise)
            .map_err(|e| format!("HiGHS creation failed {e:?}"))?;
        h.make_quiet();
        h.set_option("threads", 1);
        h.set_option("random_seed", c.solver_seed.unwrap_or(c.seed));
        h.set_option("simplex_iteration_limit", c.iterations);
        h.set_option("mip_max_nodes", c.nodes);
        h.set_option("mip_rel_gap", 0.);
        h.set_option("mip_abs_gap", 0.);
        if !c.integer {
            h.set_option("solver", "simplex");
        }
        let result = h
            .try_solve()
            .map_err(|e| format!("HiGHS solve failed {e:?}"))?;
        let mut info = json!({"status":format!("{:?}",result.status()),"columns":self.offered.len(),"rows":self.rows,"arcs":self.arcs,"links":self.links,"seconds":start.elapsed().as_secs_f64()});
        if c.transfers {
            info["transfer_choices"] = json!(self.transfers.list.len());
        }
        if c.rotate {
            info["roles"] = json!(self.roles.options);
        }
        if c.elastic != 0 {
            info["aliases"] = json!(self.aliases.len());
            info["terminals"] = json!(self.terminals);
        }
        if result.primal_solution_status() != HighsSolutionStatus::Feasible {
            return Ok((None, info));
        }
        if c.screen {
            info["objective"] = json!(result.objective_value());
        }
        let solution = result.get_solution();
        if c.rotate {
            info["rotations"] = json!(self.roles.changes(solution.columns()));
        }
        let mut changed = Vec::new();
        let mut fractional = 0usize;
        let mut predicted = p.score() as f64;
        let mut reduced = 0.;
        let mut q = p.clone();
        for m in &self.offered {
            let weight = solution.columns()[m.idx];
            if weight < 1e-7 {
                continue;
            }
            if weight < 1. - 1e-7 {
                fractional += 1;
            }
            predicted += weight * m.cost as f64;
            reduced += weight * m.dual;
            if weight > 0.5 {
                q.tiers[m.v] = m.to;
                changed.push((m.v, p.tiers[m.v], m.to));
            }
        }
        let mut schedules = vec![];
        if let Some(order) = self.order {
            schedules.push((self.focus, order.decode(solution.columns())));
        }
        let mut rebound = 0;
        let mut idle = vec![false; p.ops.len()];
        let mut bypass = idle.clone();
        let mut active = 0;
        for item in &self.transfers.list {
            let x = solution.columns()[item.disabled.index()];
            predicted += item.charge * x;
            reduced += item.charge * x;
            if (x - x.round()).abs() > 1e-6 {
                fractional += 1;
            }
            if x > 0.5 {
                idle[item.operation()] = true;
                bypass[item.operation()] = true;
            } else {
                active += 1;
            }
        }
        if c.transfers {
            info["transfers"] = json!(active);
        }
        for (region, path) in &self.paths {
            for &(v, col) in &path.bindings.disabled {
                idle[v - crate::N] = solution.columns()[col.index()] > 0.5;
            }
            for &(col, cost) in &path.bindings.costs {
                predicted += solution.columns()[col.index()] * cost;
                reduced += solution.columns()[col.index()] * cost;
            }
            if let Some(count) = path.bindings.apply(&mut q, solution.columns(), region.0) {
                rebound += count;
            } else {
                fractional += 1;
            }
            schedules.push((*region, path.decode(solution.columns())));
        }
        if c.elastic != 0 && fractional == 0 {
            let base = p.lives();
            let mut next = q.lives();
            if c.prune {
                for &v in &self.aliases {
                    next[v].1 = 0;
                }
                for (i, op) in q.ops.iter().enumerate() {
                    if !idle[i] {
                        next[op.a].1 = i + 1;
                        next[op.b].1 = i + 1;
                    }
                }
            }
            let range = |b: usize| {
                self.paths
                    .iter()
                    .find(|((lo, hi), _)| *lo < b && b <= *hi)
                    .map_or(b, |((_, hi), _)| *hi)
            };
            let mut shifts = vec![];
            for &v in &self.aliases {
                let x = base[v].1;
                let y = next[v].1;
                if y != 0 && base[v].2 > 0 && range(x) != range(y) {
                    shifts.push((v, x, y));
                }
            }
            info["extended"] = json!(shifts.iter().filter(|x| x.2 > x.1).count());
            info["shortened"] = json!(shifts.iter().filter(|x| x.2 < x.1).count());
            if c.detail {
                info["retirements"] = json!(shifts);
            }
        }
        if !self.paths.is_empty() {
            info["rebound"] = json!(rebound);
        }
        if schedules.len() > 1 {
            info["orders"] = json!(schedules);
        }
        for (region, order) in schedules {
            if let Some(order) = order {
                if self.paths.len() <= 1 {
                    info["order"] = json!(order);
                }
                if c.prune {
                    let before = idle[region.0..region.1].to_vec();
                    let sums = bypass[region.0..region.1].to_vec();
                    for (i, &j) in order.iter().enumerate() {
                        idle[region.0 + i] = before[j - region.0];
                        bypass[region.0 + i] = sums[j - region.0];
                    }
                }
                Order::apply(region, &mut q, &order);
            } else {
                info["order_fractional"] = json!(true);
                fractional += 1;
            }
        }
        if c.screen {
            info["reduced"] = json!(reduced);
        }
        if c.walk > 0 || c.pressure > 0. {
            info["released"] = json!(predicted - p.score() as f64 - reduced);
        }
        info["predicted"] = json!(predicted);
        info["fractional"] = json!(fractional);
        info["flips"] = json!(changed.len());
        if c.detail {
            info["changes"] = json!(changed);
        }
        if fractional != 0 {
            return Ok((None, info));
        }
        if c.prune {
            let removed = idle
                .iter()
                .enumerate()
                .filter_map(|(i, &s)| s.then_some(i))
                .collect::<Vec<_>>();
            info["removed"] = json!(removed.len());
            if c.detail || c.walk > 0 {
                info["disabled"] = json!(removed);
            }
            if c.transfers {
                crate::carriers::reconnect(&mut q, &bypass);
            }
            crate::supplies::remove(&mut q, &idle)?;
        }
        let score = q.verify()?;
        if c.screen && q.addresses().is_err() {
            info["overloads"] = crate::screen::overloads(&q);
            return Ok((None, info));
        }
        q.addresses()?;
        if (score as f64 - predicted).abs() > 1e-4 {
            return Err("price mismatch".into());
        }
        Ok((Some(q), info))
    }
}
