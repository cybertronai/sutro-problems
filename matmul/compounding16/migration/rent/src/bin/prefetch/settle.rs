//! A global reassignment of the actual lifetimes of the new schedule.
//! Only values with multiple remaining tiers need integer variables.
//! Fixed prices reject individually unaffordable actions, then the
//! unoccupied capacity of each tier propagates singleton domains.
use super::raw::{Edge, Expanded, Forest};
use super::regroup::Terms;
use super::{
    clock::{Clock, Life},
    Config, Program, Z,
};
use highs::{Col, HighsSolutionStatus, RowProblem, Sense};

const TOL: f64 = 1e-5;

fn bits(mut x: u32) -> impl Iterator<Item = usize> {
    std::iter::from_fn(move || {
        if x == 0 {
            return None;
        }
        let i = x.trailing_zeros();
        x &= x - 1;
        Some(i as usize)
    })
}
#[derive(Clone, Copy)]
struct Task {
    i: usize,
    s: usize,
    e: usize,
    reads: usize,
    mask: u32,
    min: f64,
}
impl Task {
    fn fee(self, c: &Clock<'_>, z: usize) -> f64 {
        (z * self.reads) as f64 + (c.at(self.e)[z] - c.at(self.s)[z]) - self.min
    }
}
#[derive(Default, Debug)]
pub(super) struct Detail {
    pub terms: Terms,
    pub raw: Forest,
    pub rewired: usize,
    pub outcome: String,
    pub jobs: usize,
    pub active: usize,
    pub choices: usize,
    pub passes: usize,
    pub rows: usize,
    pub fixed: usize,
    pub pricing: f64,
    pub changed: usize,
    pub edits: Vec<[usize; 3]>,
    pub entered: Vec<[usize; 4]>,
    pub offers: usize,
    pub far: usize,
}
impl Detail {
    pub fn run(
        &mut self,
        q: &Program,
        lives: &[Life],
        c: &Config,
        p: &Clock<'_>,
        target: usize,
        skip: bool,
    ) -> Result<(f64, Option<Program>), String> {
        let expanded = Expanded::new(q, lives, c, p)?;
        let (program, live, cfg, prices) = if let Some(extra) = &expanded {
            self.offers = extra.q.ops.len() - q.ops.len();
            (&extra.q, extra.lives.as_slice(), &extra.c, &extra.clock)
        } else {
            (q, lives, c, p)
        };
        let lower = prices.bound(live) - self.quote(program, live, cfg, prices)?;
        if expanded.is_some() {
            self.raw.credit = p.bound(lives) - self.terms.credit - lower;
        }
        if lower > target as f64 + TOL {
            self.outcome = "local".into();
            return Ok((lower, None));
        }
        if skip {
            self.outcome = "untried".into();
            return Ok((lower, None));
        }
        let child = restore(
            program,
            live,
            cfg,
            prices,
            target,
            target as f64 - lower,
            self,
        )?;
        if let Some(ch) = &child {
            let mut j = 0;
            let mut old = 0;
            let mut dropped = std::mem::take(&mut self.raw.removed);
            dropped.sort_unstable_by(|a, b| b.cmp(a));
            self.raw.erased = 0;
            self.far = 0;
            for v in 0..program.tiers.len() {
                let origin = expanded.as_ref().map_or(v, |x| x.origins[v]);
                if origin != usize::MAX {
                    old = origin;
                }
                if dropped.last() == Some(&v) {
                    self.raw.erased += usize::from(origin != usize::MAX);
                    dropped.pop();
                    continue;
                }
                let z = ch.tiers[j];
                if origin == usize::MAX {
                    self.entered.push([
                        old + 1 - crate::N,
                        program.ops[v - crate::N].a,
                        ch.tiers[ch.ops[j - crate::N].a],
                        z,
                    ]);
                } else {
                    if z != q.tiers[origin] {
                        self.edits.push([origin, q.tiers[origin], z]);
                        let (s, e, _) = lives[origin];
                        self.far = self
                            .far
                            .max(p.a.saturating_sub(s))
                            .max(e.saturating_sub(p.d));
                    }
                }
                j += 1;
            }
            self.changed = self.edits.len();
            assert!(dropped.is_empty() && j == ch.tiers.len());
        }
        Ok((lower, child))
    }
    pub fn quote(
        &mut self,
        q: &Program,
        lives: &[Life],
        c: &Config,
        p: &Clock<'_>,
    ) -> Result<f64, String> {
        self.terms = Terms::build(q, lives, c, p)?;
        self.raw = Forest::build(q, lives, c, p)?;
        Ok(self.terms.credit + self.raw.credit)
    }
    pub fn json(&self) -> serde_json::Value {
        serde_json::json!({"outcome":self.outcome,"jobs":self.jobs,"active":self.active,
        "choices":self.choices,"passes":self.passes,"rows":self.rows,"fixed":self.fixed,
        "pricing":self.pricing,"raw":self.raw.names,"raw_credit":self.raw.credit,"redirected":self.raw.changed,"erased":self.raw.erased,"created":self.entered,"offers":self.offers,"groups":self.terms.outputs,"terms":self.terms.inputs.len(),"credit":self.terms.credit,"rewired":self.rewired,"changed":self.changed,"far":self.far})
    }
}
#[derive(Clone, Copy)]
struct Event {
    j: usize,
    x: Col,
    weight: f64,
}
struct Search<'a, 'b> {
    c: &'a Config,
    clock: &'a Clock<'b>,
    target: usize,
    q: &'a Program,
    detail: &'a mut Detail,
    eligible: Vec<Task>,
    free: Vec<[i16; Z]>,
    tiers: Vec<usize>,
    delivery: Vec<(usize, usize)>,
    routes: Vec<(usize, usize, Edge)>,
    gap: f64,
}
impl Search<'_, '_> {
    fn force(&mut self, t: Task) {
        let z = t.mask.trailing_zeros() as usize;
        self.tiers[t.i] = z;
        self.free[t.s][z] -= 1;
        self.free[t.e][z] += 1;
        self.gap -= t.fee(self.clock, z).max(0.);
        self.detail.fixed += t.reads * z;
    }
    fn select(&mut self, lives: &[Life]) -> bool {
        for (i, &(s, e, r)) in lives.iter().enumerate() {
            if r == 0
                || self.detail.terms.mask.get(i) == Some(&true)
                || self.detail.raw.mask.get(i) == Some(&true)
            {
                continue;
            }
            let old = self.q.tiers[i];
            let a = self.clock.at(s);
            let b = self.clock.at(e);
            let cost = |z| (z * r) as f64 + (b[z] - a[z]);
            let min = (1..Z).map(cost).fold(f64::INFINITY, f64::min);
            let active = self.c.horizon == 0
                || e > self.clock.a.saturating_sub(self.c.horizon)
                    && s < self.clock.d.saturating_add(self.c.horizon)
                    && !self.clock.frozen.is_some_and(|[a, b]| {
                        s >= a.saturating_add(self.c.horizon)
                            && e <= b.saturating_sub(self.c.horizon)
                    });
            let mut mask = 0;
            if active && old <= self.c.ceiling {
                for z in 1..=self.c.ceiling {
                    if self.c.project != 0 && z.abs_diff(old) > self.c.project {
                        continue;
                    }
                    if cost(z) - min <= self.gap + TOL {
                        mask |= 1u32 << z
                    }
                }
            } else if cost(old) - min <= self.gap + TOL {
                mask = 1 << old
            }
            let t = Task {
                i,
                s,
                e,
                reads: r,
                mask,
                min,
            };
            match mask.count_ones() {
                0 => return false,
                1 => self.force(t),
                _ => self.eligible.push(t),
            }
        }
        if !self.detail.raw.restrict(self.gap) {
            return false;
        }
        if !self.detail.terms.restrict(self.q, self.c, self.gap) {
            return false;
        }
        self.detail.jobs = self.eligible.len();
        self.gap >= -TOL
    }
    fn propagate(&mut self) -> bool {
        let n = self.free.len();
        let mut open = vec![[0i16; Z]; n];
        let mut full = vec![[0u16; Z]; n];
        let mut must = vec![[0u16; Z]; n];
        loop {
            self.detail.passes += 1;
            for x in &mut open {
                x.fill(0)
            }
            for t in &self.eligible {
                for z in bits(t.mask) {
                    open[t.s][z] += 1;
                    open[t.e][z] -= 1;
                }
            }
            self.detail.raw.covers(&mut open);
            for row in &self.detail.terms.inputs {
                let mut possible = [0usize; Z];
                for offer in &row.offers {
                    possible[offer.z] = possible[offer.z].max(offer.e);
                }
                for (z, &end) in possible.iter().enumerate().skip(1) {
                    if end > row.s {
                        open[row.s][z] += 1;
                        open[end][z] -= 1;
                    }
                }
            }
            let mut room = std::array::from_fn::<_, Z, _>(|z| (2 * z) as i16 - 1);
            let mut poss = [0i16; Z];
            let mut zeros = [0u16; Z];
            let mut need = [0u16; Z];
            for j in 0..n - 1 {
                for z in 1..Z {
                    room[z] += self.free[j][z];
                    if room[z] < 0 {
                        return false;
                    }
                    poss[z] += open[j][z];
                    zeros[z] += u16::from(room[z] == 0);
                    if self.clock.rent(j, z) > self.gap + TOL {
                        if poss[z] < room[z] {
                            return false;
                        }
                        need[z] += u16::from(poss[z] == room[z]);
                    }
                }
                full[j + 1] = zeros;
                must[j + 1] = need;
            }
            let mut again = false;
            if self.c.mode & 34359738368 == 0 && !self.detail.raw.paths.is_empty() {
                let Some(tightened) = self.detail.raw.trim(&full, &must, self.gap) else {
                    return false;
                };
                again |= tightened;
            }
            let mut left = Vec::with_capacity(self.eligible.len());
            for mut t in std::mem::take(&mut self.eligible) {
                let mut forced = 0u32;
                for z in bits(t.mask) {
                    if must[t.s][z] != must[t.e][z] {
                        forced |= 1 << z
                    }
                    if full[t.s][z] != full[t.e][z] || t.fee(self.clock, z) > self.gap + TOL {
                        t.mask &= !(1 << z);
                        again = true;
                    }
                }
                if forced != 0 {
                    if !forced.is_power_of_two() {
                        return false;
                    }
                    t.mask &= forced;
                }
                if t.mask == 0 {
                    return false;
                }
                if t.mask.is_power_of_two() {
                    self.force(t);
                    again = true;
                } else {
                    left.push(t)
                }
            }
            self.eligible = left;
            if self.gap < -TOL {
                return false;
            }
            if !again || self.detail.passes >= 16 {
                break;
            }
        }
        self.detail.pricing = self.gap;
        self.detail.active = self.eligible.len();
        true
    }
    fn assign(&mut self) -> Result<bool, String> {
        let mut db = RowProblem::new();
        let mut lines = vec![vec![]; Z];
        let mut objective = vec![];
        let mut budget = vec![];
        let mut choices = vec![];
        for &t in &self.eligible {
            let mut one = vec![];
            for z in bits(t.mask) {
                let x =
                    db.add_column_with_integrality(f64::from(z != self.q.tiers[t.i]), 0..=1, true);
                choices.push((t.i, z, x));
                one.push((x, 1.));
                objective.push((x, (z * t.reads) as f64));
                let gap = t.fee(self.clock, z);
                if gap > TOL {
                    budget.push((x, gap))
                }
                lines[z].push(Event {
                    j: t.s,
                    x,
                    weight: 1.,
                });
                lines[z].push(Event {
                    j: t.e,
                    x,
                    weight: -1.,
                });
            }
            db.add_row(1..=1, one);
        }
        let mut deliveries = vec![];
        let mut counts = vec![vec![]; self.detail.terms.slots.len()];
        for input in &self.detail.terms.inputs {
            let mut one = vec![];
            for edge in &input.offers {
                if edge.extra > self.gap + TOL {
                    continue;
                }
                let z = edge.z;
                let penalty =
                    f64::from(z != self.q.tiers[input.v]) + 0.5 * f64::from(edge.e != input.old);
                let x = db.add_column_with_integrality(penalty, 0..=1, true);
                budget.push((x, edge.extra));
                objective.push((x, z as f64));
                choices.push((input.v, z, x));
                deliveries.push((edge.slot, input.v, x));
                counts[edge.slot].push((x, 1.));
                one.push((x, 1.));
                lines[z].push(Event {
                    j: input.s,
                    x,
                    weight: 1.,
                });
                lines[z].push(Event {
                    j: edge.e,
                    x,
                    weight: -1.,
                });
            }
            if one.is_empty() {
                return Ok(false);
            }
            db.add_row(1..=1, one);
        }
        for (row, want) in counts.into_iter().zip(&self.detail.terms.slots) {
            let quota = want.len() as i32;
            if row.len() < want.len() {
                return Ok(false);
            }
            db.add_row(quota..=quota, row);
        }
        let mut routes = vec![];
        for (k, family) in self.detail.raw.paths.iter().enumerate() {
            let mut inflow = vec![vec![]];
            for (j, m) in family.layers.iter().enumerate() {
                let mut next = vec![vec![]; m.states.len()];
                for &e in &m.edges {
                    if e.need > self.gap + TOL {
                        continue;
                    }
                    let x =
                        db.add_column_with_integrality(0.1 * f64::from(e.write != 0), 0..=1, true);
                    routes.push((k, j, e, x));
                    inflow[e.from].push((x, 1.));
                    next[e.next].push((x, -1.));
                    if e.extra > TOL {
                        budget.push((x, e.extra))
                    }
                    if e.read > 0 {
                        objective.push((x, e.read as f64))
                    }
                    for z in bits(m.states[e.next]) {
                        lines[z].push(Event {
                            j: m.s,
                            x,
                            weight: 1.,
                        });
                        lines[z].push(Event {
                            j: m.at + 1,
                            x,
                            weight: -1.,
                        });
                    }
                }
                for row in inflow {
                    if row.is_empty() {
                        if j == 0 {
                            return Ok(false);
                        }
                        continue;
                    }
                    let rhs = i32::from(j == 0);
                    db.add_row(rhs..=rhs, row);
                }
                inflow = next;
            }
        }
        let n = self.free.len() - 1;
        let mut left = self.gap;
        for (z, line) in lines.iter_mut().enumerate().skip(1) {
            line.sort_unstable_by_key(|e| (e.j, e.x.index()));
            let mut ix = 0;
            let mut bound = (2 * z - 1) as i32;
            let mut last = 0;
            let mut prior = None;
            let mut j = 0;
            while j < n {
                let mut row = vec![];
                if let Some(y) = prior {
                    row.push((y, -1.))
                }
                while ix < line.len() && line[ix].j == j {
                    row.push((line[ix].x, line[ix].weight));
                    ix += 1;
                }
                let end = line.get(ix).map_or(n, |e| e.j);
                let mut cap = i32::MAX;
                let mut total = 0.;
                for i in j..end {
                    bound += i32::from(self.free[i][z]);
                    cap = cap.min(bound);
                    total += self.clock.rent(i, z) * f64::from(bound);
                }
                if cap < 0 {
                    return Ok(false);
                }
                let rent = self.clock.at(end)[z] - self.clock.at(j)[z];
                left -= (total - rent * f64::from(cap)).max(0.);
                if row.is_empty() {
                    left -= rent * f64::from(cap);
                } else {
                    let m = if rent > left + TOL { 0 } else { cap };
                    let slack = db.add_column(0., 0..=m);
                    row.push((slack, 1.));
                    let rhs = cap - last;
                    db.add_row(rhs..=rhs, row);
                    self.detail.rows += 1;
                    prior = Some(slack);
                    last = cap;
                    if rent > TOL {
                        budget.push((slack, rent))
                    }
                }
                j = end;
            }
            if left < -TOL {
                return Ok(false);
            }
        }
        self.detail.choices = choices.len() + routes.len();
        if self.detail.fixed > self.target {
            return Ok(false);
        }
        if choices.is_empty() && routes.is_empty() {
            self.detail.outcome = "forced".into();
            return Ok(true);
        }
        db.add_row(..=(self.target - self.detail.fixed) as i32, objective);
        if !budget.is_empty() {
            db.add_row(..=left + TOL, budget)
        }
        if self.c.nodes == 0 {
            self.detail.outcome = "priced".into();
            return Ok(false);
        }
        let mut h = db
            .try_optimise(Sense::Minimise)
            .map_err(|e| format!("inverse model {e:?}"))?;
        h.make_quiet();
        h.set_option("threads", 1);
        h.set_option("mip_max_nodes", self.c.nodes as i32);
        h.set_option("mip_max_improving_sols", 1);
        h.set_option("random_seed", (self.c.seed % 2_000_000_000) as i32);
        let r = h.try_solve().map_err(|e| format!("inverse solve {e:?}"))?;
        self.detail.outcome = format!("{:?}", r.status());
        if r.primal_solution_status() != HighsSolutionStatus::Feasible {
            return Ok(false);
        }
        let solution = r.get_solution();
        for (k, j, e, x) in routes {
            if solution.columns()[x.index()] > 0.5 {
                self.routes.push((k, j, e));
            }
        }
        for (slot, v, x) in deliveries {
            if solution.columns()[x.index()] > 0.5 {
                self.delivery.push((slot, v));
            }
        }
        for (v, z, x) in choices {
            if solution.columns()[x.index()] > 0.5 {
                self.tiers[v] = z
            }
        }
        Ok(true)
    }
}
pub(super) fn restore(
    q: &Program,
    lives: &[Life],
    c: &Config,
    p: &Clock<'_>,
    target: usize,
    slack: f64,
    d: &mut Detail,
) -> Result<Option<Program>, String> {
    let mut solver = Search {
        c,
        clock: p,
        target,
        q,
        detail: d,
        eligible: vec![],
        free: vec![[0; Z]; q.ops.len() + 2],
        tiers: q.tiers.clone(),
        delivery: vec![],
        routes: vec![],
        gap: slack,
    };
    solver.detail.outcome = "domain".into();
    if !solver.select(lives) {
        return Ok(None);
    }
    solver.detail.outcome = "propagation".into();
    if !solver.propagate() {
        return Ok(None);
    }
    solver.detail.outcome = "capacity".into();
    if !solver.assign()? {
        return Ok(None);
    }
    let mut child = q.clone();
    child.tiers = solver.tiers;
    let delivery = solver.delivery;
    let routes = solver.routes;
    d.rewired = d.terms.wire(delivery, &mut child)?;
    for (i, (&z, &w)) in q.tiers.iter().zip(&child.tiers).enumerate() {
        if z != w {
            let (s, e, _) = lives[i];
            d.changed += 1;
            d.far = d.far.max(p.a.saturating_sub(s)).max(e.saturating_sub(p.d));
        }
    }
    d.raw.realize(routes, &mut child)?;
    if child.verify()? > target {
        return Err("inverse assignment misses target".into());
    }
    child.addresses()?;
    Ok(Some(child))
}
