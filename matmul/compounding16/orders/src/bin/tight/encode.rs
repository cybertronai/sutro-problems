//! Choose one path per input DAG and a minimum-price perfect matching
//! per output. A positive cut price requires the corresponding tier to
//! be completely full. Every other occupancy is a weak upper bound.
use super::data::{compact, Data};
use super::domains::{self, Audit, Dot, Tracks};
use std::collections::BTreeMap;
use sutro16::{Code, Program};
use sutro_order::meter::Meter;
use sutro_order::sat::{load::Count, Formula, Lit, NO, YES};
use sutro_pack::{
    forest::{self, optimal::Graph, Group},
    matching,
};

pub struct Encoder {
    pub f: Formula,
    pub bound: i128,
    pub stats: forest::Stats,
    pub states: usize,
    pub transitions: usize,
    pub slots: usize,
    pub terms: usize,
    events: Vec<Vec<(usize, bool, Lit)>>,
    inputs: Vec<(Group, Graph, Vec<Vec<Lit>>)>,
    outputs: Vec<(usize, usize, usize, Lit)>,
    pub sparse: usize,
    pub penalty_count: usize,
    penalties: Vec<(Lit, i64)>,
    charges: BTreeMap<(usize, usize, usize), i64>,
    sources: Vec<(usize, &'static str, usize, usize)>,
    raw: Tracks,
    reduced: Vec<Dot>,
}
fn choices(f: &mut Formula, n: usize) -> Vec<Lit> {
    match n {
        0 => {
            f.clause(&[]);
            vec![]
        }
        1 => vec![YES],
        2 => {
            let v = f.var();
            vec![v, -v]
        }
        _ => {
            let xs = (0..n).map(|_| f.var()).collect::<Vec<_>>();
            f.one_of(&xs);
            xs
        }
    }
}
impl Encoder {
    pub fn new(data: &Data) -> Self {
        Self {
            f: Default::default(),
            bound: -data.deduction,
            stats: Default::default(),
            states: 0,
            transitions: 0,
            slots: 0,
            terms: 0,
            events: vec![vec![]; data.price.len()],
            inputs: vec![],
            outputs: vec![],
            sparse: 0,
            penalty_count: 0,
            penalties: vec![],
            charges: BTreeMap::new(),
            sources: vec![(1, "constant", 0, 0)],
            raw: vec![],
            reduced: vec![],
        }
    }
    fn label(&mut self, kind: &'static str, group: usize, at: usize) {
        if self.f.cnf().is_some() && self.sources.last().unwrap().0 < self.f.clauses + 1 {
            self.sources.push((self.f.clauses + 1, kind, group, at));
        }
    }
    pub fn core(
        &self,
        data: &Data,
        used: &std::collections::HashSet<usize>,
    ) -> Vec<(&'static str, usize, usize, usize)> {
        let mut tallies = BTreeMap::new();
        for &id in used {
            let (_, kind, group, t) = self.sources[self.sources.partition_point(|x| x.0 < id)];
            let gap = data.time.project[t];
            *tallies.entry((kind, group, gap)).or_insert(0usize) += 1;
        }
        tallies
            .into_iter()
            .map(|((k, g, t), n)| (k, g, t, n))
            .collect()
    }
    fn reserve(&mut self, z: usize, a: usize, b: usize, x: Lit) {
        assert!(a < b);
        self.events[z].extend([(a, true, x), (b, false, x)]);
        self.slots += 1;
    }
    pub fn inputs(&mut self, data: &Data) -> Result<(), String> {
        for g in forest::groups(&data.time.program)? {
            // The old schedule is feasible without any extra copy.
            // Repricing each active interval gives a finite upper limit.
            let cap = g
                .members
                .iter()
                .map(|&v| {
                    let (a, b, w) = data.time.lives[v];
                    if w > 0 {
                        data.interval(a, b, w)
                    } else {
                        0
                    }
                })
                .sum::<i64>();
            let graph = g
                .within(
                    &data.price,
                    data.unit,
                    cap + data.slack,
                    data.slack,
                    &mut self.stats,
                )
                .ok_or_else(|| format!("no candidate for input {}", g.root))?;
            self.bound += graph.cost as i128;
            self.raw.push((g, graph));
        }
        Ok(())
    }
    pub fn sums(&mut self, data: &Data) -> Result<(), String> {
        let p = &data.time.program;
        let mut groups = vec![vec![]; 256];
        for (v, tag) in p.tags()?.into_iter().enumerate().skip(512) {
            if tag >> 31 != 0 {
                continue;
            }
            let (a, b, w) = data.time.lives[v];
            if w != 1 || p.ops[v - 512].code == Code::Copy {
                return Err("expected single-use sums".into());
            }
            groups[(tag >> 16) as usize].push((v, a, b));
        }
        for group in groups {
            if group.len() != 31 {
                return Err("incomplete dot".into());
            }
            let matrix = group
                .iter()
                .map(|&(_, a, _)| {
                    group
                        .iter()
                        .map(|&(_, _, b)| {
                            if a < b {
                                data.interval(a, b, 1) as i128
                            } else {
                                matching::INF
                            }
                        })
                        .collect()
                })
                .collect::<Vec<Vec<_>>>();
            let price = matching::optimal(&matrix)?;
            self.bound += price.cost;
            // Duplicate columns are the two operands of one addition.
            // Their matching dual must agree, since both are filled and
            // the cheaper dual could otherwise not have a tight edge.
            for j in 0..group.len() {
                for k in 0..j {
                    if group[k].2 == group[j].2 && price.right[k] != price.right[j] {
                        return Err("unequal prices for addition slots".into());
                    }
                }
            }
            let mut dot = vec![];
            for (i, &(v, a, _)) in group.iter().enumerate() {
                let mut options = vec![];
                for (j, &(_, _, b)) in group.iter().enumerate() {
                    let floor = price.left[i] + price.right[j];
                    if a >= b || floor + (data.slack as i128) < matrix[i][j] {
                        continue;
                    }
                    for (z, row) in data.price.iter().enumerate().skip(1) {
                        let delta = (row[b] - row[a] + data.unit * z as i64) as i128 - floor;
                        if delta < 0 {
                            return Err("invalid price dual".into());
                        }
                        if delta <= data.slack as i128 {
                            if delta > 0 {
                                let key = (v, b, z);
                                if let Some(old) = self.charges.insert(key, delta as i64) {
                                    if old != delta as i64 {
                                        return Err("inconsistent duplicate sum prices".into());
                                    }
                                }
                            }
                            options.push((b, z));
                        }
                    }
                }
                options.sort_unstable();
                options.dedup();
                dot.push((v, a, options));
            }
            self.reduced.push(dot);
        }
        Ok(())
    }
    pub fn prepare(
        &mut self,
        data: &Data,
        rounds: usize,
        incremental: bool,
    ) -> Result<Audit, String> {
        let mut removed = 0;
        if rounds > 0 {
            for dot in &mut self.reduced {
                removed += domains::supported(dot, data)?;
            }
        }
        let mut audit = domains::prune(data, &mut self.raw, &mut self.reduced, rounds);
        audit.removed += removed;
        if audit.failure.is_some() {
            self.f.clause(&[]);
            return Ok(audit);
        }
        for (g, graph) in std::mem::take(&mut self.raw) {
            let row = if incremental {
                self.deltas(&g, &graph)
            } else {
                let row = graph
                    .levels
                    .iter()
                    .map(|l| choices(&mut self.f, l.len()))
                    .collect::<Vec<_>>();
                let mut last = 0;
                for (i, events) in graph.levels[..g.events.len()].iter().enumerate() {
                    self.states += events.len();
                    let end = g.events[i].time;
                    let mut together = !0u64;
                    let mut either = 0;
                    for (j, state) in events.iter().enumerate() {
                        let lit = row[i][j];
                        together &= state.mask;
                        either |= state.mask;
                        self.transitions += state.next.len();
                        if state.next.len() < row[i + 1].len() {
                            let mut rule = vec![-lit];
                            rule.extend(state.next.iter().map(|&id| row[i + 1][id]));
                            self.f.clause(&rule);
                        }
                    }
                    while either != 0 {
                        let z = either.trailing_zeros() as usize;
                        either &= either - 1;
                        let lit = if together & (1 << z) != 0 {
                            YES
                        } else {
                            events
                                .iter()
                                .zip(&row[i])
                                .filter(|(s, _)| s.mask & (1 << z) != 0)
                                .fold(NO, |v, (_, &x)| self.f.or(v, x))
                        };
                        self.reserve(z, last, end, lit);
                    }
                    last = end;
                }
                row
            };
            if data.slack > 0 {
                // In the layered graph a path's price above the minimum
                // is the sum of reweighted transition costs.
                for (i, events) in graph.levels[..g.events.len()].iter().enumerate() {
                    for (j, state) in events.iter().enumerate() {
                        for (&k, &extra) in state.next.iter().zip(&state.extra) {
                            if extra > 0 {
                                let lit = self.f.and(row[i][j], row[i + 1][k]);
                                self.penalties.push((lit, extra));
                            }
                        }
                    }
                    self.label("input", g.root, g.events[i].time);
                }
            }
            self.label("input", g.root, 0);
            self.inputs.push((g, graph, row));
        }
        let p = &data.time.program;
        for (coordinate, dot) in std::mem::take(&mut self.reduced).into_iter().enumerate() {
            let mut reads = BTreeMap::<usize, Vec<Lit>>::new();
            for (v, a, options) in dot {
                self.terms += options.len();
                let lits = choices(&mut self.f, options.len());
                self.label("sum", coordinate, a);
                for ((b, z), x) in options.into_iter().zip(lits) {
                    reads.entry(b).or_default().push(x);
                    self.reserve(z, a, b, x);
                    if data.slack > 0 {
                        if let Some(&fee) = self.charges.get(&(v, b, z)) {
                            self.penalties.push((x, fee));
                        }
                    }
                    self.outputs.push((v, b, z, x));
                }
            }
            // There are exactly 31 chosen intervals and 31 receiving
            // slots in this dot. These upper bounds must all be tight.
            for (end, row) in reads {
                let need = if end > p.ops.len() { 1 } else { 2 };
                self.f.at_most(&row, need);
                self.label("read", coordinate, end);
                if row.len() == need as usize {
                    for x in row {
                        self.f.clause(&[x]);
                    }
                }
                self.label("read", coordinate, end);
            }
        }
        Ok(audit)
    }
    /// Between two input events a retained tier has no occupancy
    /// change, even if the set of possible states has changed. Only
    /// the entering and leaving tiers need a counter update. Each
    /// selected transition is a joint assertion of its two states.
    fn deltas(&mut self, g: &Group, graph: &Graph) -> Vec<Vec<Lit>> {
        let first = choices(&mut self.f, graph.levels[0].len());
        self.label("input", g.root, 0);
        for (state, &x) in graph.levels[0].iter().zip(&first) {
            let z = state.mask.trailing_zeros() as usize;
            self.events[z].push((0, true, x));
            self.slots += 1;
        }
        let mut row = vec![first];
        for i in 0..g.events.len() {
            let end = g.events[i].time;
            let states = &graph.levels[i];
            let after = &graph.levels[i + 1];
            let mut entering = vec![vec![]; after.len()];
            let mut single = true;
            for (j, state) in states.iter().enumerate() {
                self.transitions += state.next.len();
                single &= state.next.len() == 1;
                for &k in &state.next {
                    entering[k].push(row[i][j]);
                }
            }
            self.states += states.len();
            let next = if after.len() == 1 {
                vec![YES]
            } else if single {
                entering
                    .iter()
                    .map(|list| list.iter().fold(NO, |v, &x| self.f.or(v, x)))
                    .collect()
            } else {
                choices(&mut self.f, after.len())
            };
            let mut changes = BTreeMap::<(usize, bool), Vec<Lit>>::new();
            for (j, state) in states.iter().enumerate() {
                let x = row[i][j];
                if !single && state.next.len() < next.len() {
                    let mut rule = vec![-x];
                    rule.extend(state.next.iter().map(|&id| next[id]));
                    self.f.clause(&rule);
                }
                for &k in &state.next {
                    let mut change = state.mask ^ after[k].mask;
                    if change == 0 {
                        continue;
                    }
                    let active = if state.next.len() == 1 {
                        x
                    } else if entering[k].len() == 1 {
                        next[k]
                    } else {
                        self.f.and(x, next[k])
                    };
                    while change != 0 {
                        let z = change.trailing_zeros() as usize;
                        change &= change - 1;
                        let on = after[k].mask & (1 << z) != 0;
                        changes.entry((z, on)).or_default().push(active);
                    }
                }
            }
            for ((z, on), mut list) in changes {
                list.sort_unstable();
                list.dedup();
                let x = list.into_iter().fold(NO, |v, x| self.f.or(v, x));
                self.events[z].push((end, on, x));
                self.slots += usize::from(on);
            }
            self.label("input", g.root, end);
            row.push(next);
        }
        row
    }
    pub fn resources(&mut self, data: &Data) {
        for (z, e) in self.events.iter_mut().enumerate().skip(1) {
            let cap = 2 * z - 1;
            let mut count = Count::new(cap);
            e.sort_unstable();
            let mut prev = 0;
            for &(at, start, x) in e.iter() {
                if at > prev {
                    let rent = data.price[z][at] - data.price[z][prev];
                    let exact = rent > data.slack;
                    if exact {
                        self.sparse += 1;
                    }
                    count.constrain(&mut self.f, cap, exact);
                    if !exact && rent > 0 {
                        // Each missing occupant wastes its rent. A suffix
                        // of false thresholds counts the empty places.
                        for j in (1..=cap).rev() {
                            let missing = -count.value(j);
                            if missing == NO {
                                break;
                            }
                            if (cap + 1 - j) as i64 * rent > data.slack {
                                self.f.clause(&[-missing]);
                                break;
                            }
                            self.penalties.push((missing, rent));
                        }
                    }
                }
                if start {
                    count.insert(&mut self.f, x);
                } else {
                    count.remove(&mut self.f, x);
                }
                if self.f.cnf().is_some() && self.sources.last().unwrap().0 < self.f.clauses + 1 {
                    self.sources.push((self.f.clauses + 1, "tier", z, at));
                }
                prev = at;
            }
            count.constrain(&mut self.f, 0, true);
            let final_rent = *data.price[z].last().unwrap() - data.price[z][prev];
            let charge = final_rent * cap as i64;
            if charge > data.slack {
                self.f.clause(&[]);
            } else if charge > 0 {
                self.penalties.push((YES, charge));
            }
            if self.f.cnf().is_some() && self.sources.last().unwrap().0 < self.f.clauses + 1 {
                self.sources.push((self.f.clauses + 1, "tier", z, prev));
            }
        }
        // Physical cost = the rational bound + path and matching
        // excesses + nonnegative rents on all unused capacity.
        self.penalty_count = self.penalties.len();
        if self.penalty_count > 0 {
            let mut meter = Meter::new(self.penalty_count, false);
            for (i, (x, w)) in self.penalties.drain(..).enumerate() {
                meter.pay(i, x, w as usize);
            }
            meter.post(&mut self.f, data.slack as i32);
            self.label("slack", 0, 0);
        }
    }
    /// Pin entire independent inputs and dot products. A complete
    /// pin is an end-to-end positive test of every choice and cut.
    pub fn witness(
        &mut self,
        w: &super::data::Witness,
        data: &Data,
        percent: usize,
        seed: u32,
    ) -> Result<(), String> {
        let mut rng = sutro_copy_search::Mt::native(seed);
        for (g, graph, index) in &self.inputs {
            if rng.below(100) >= percent {
                continue;
            }
            for (i, e) in g.events.iter().enumerate() {
                let mut mask = 0u64;
                for &v in &g.members {
                    if v.saturating_sub(511) < e.time && w.end[v] >= e.time {
                        if !(1..64).contains(&w.tiers[v]) {
                            return Err("unknown witness tier".into());
                        }
                        mask |= 1u64 << w.tiers[v];
                    }
                }
                let j = graph.levels[i]
                    .iter()
                    .position(|x| x.mask == mask)
                    .ok_or_else(|| {
                        format!(
                            "witness mask {mask} unavailable at input {} event {i}",
                            g.root
                        )
                    })?;
                self.f.clause(&[index[i][j]]);
            }
        }
        let tags = data.time.program.tags()?;
        let pin = (0..256)
            .map(|_| rng.below(100) < percent)
            .collect::<Vec<_>>();
        let mut total = 0;
        for &(v, b, z, x) in &self.outputs {
            if pin[(tags[v] >> 16) as usize] && w.tiers[v] == z && w.end[v] == b {
                self.f.clause(&[x]);
                total += 1;
            }
        }
        if total != 31 * pin.iter().filter(|&&b| b).count() {
            return Err("incomplete witness for dots".into());
        }
        Ok(())
    }
    pub fn decode(&self, data: &Data) -> Result<Program, String> {
        let mut p = data.time.program.clone();
        let mut reads = vec![vec![]; p.ops.len() + 1];
        for &(v, end, z, x) in &self.outputs {
            if !self.f.get(x) {
                continue;
            }
            p.tiers[v] = z;
            if end <= p.ops.len() {
                reads[end].push(v);
            }
        }
        for (i, r) in reads.into_iter().enumerate().skip(1) {
            let op = &mut p.ops[i - 1];
            if op.code != Code::Add {
                continue;
            }
            if r.len() != 2 {
                return Err("decoding incomplete addition".into());
            }
            let (mut a, mut b) = (r[0], r[1]);
            if a == op.b || b == op.a {
                std::mem::swap(&mut a, &mut b);
            }
            op.a = a;
            op.b = b;
        }
        for (g, graph, index) in &self.inputs {
            let path = index
                .iter()
                .map(|row| {
                    row.iter()
                        .position(|&x| self.f.get(x))
                        .ok_or("no path selected")
                })
                .collect::<Result<Vec<_>, _>>()?;
            let plan = graph.plan(g, &path);
            let rep = g.decode(&plan);
            if rep.fee(&data.price, data.unit) != plan.fee || plan.fee > graph.cost + data.slack {
                return Err("input price mismatch".into());
            }
            rep.recover(g, &mut p);
        }
        let out = compact(&p)?;
        if !(self.bound..=self.bound + data.slack as i128)
            .contains(&(out.verify()? as i128 * data.unit as i128))
        {
            return Err("reconstruction misses bound".into());
        }
        out.addresses()?;
        Ok(out)
    }
}
