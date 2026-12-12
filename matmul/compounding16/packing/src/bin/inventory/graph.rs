use super::*;
use choices::Prices;
use std::collections::BTreeMap;

pub(super) const N: usize = 512;
pub(super) const STEP: usize = 3;
const RAW: u32 = 1 << 31;
pub(super) const NONE: usize = usize::MAX;
type Life = (usize, usize, usize);
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Choice {
    // One raw lifetime. A copy can disappear if none of its lifetimes is chosen.
    Hold(usize),
    // (slot of user, port, input). Tier specifies which copy supplies a read.
    Read(usize, usize, usize),
    // One multiplication or partial sum assigned to one later consumer.
    Consume(usize, usize),
    // Ordinary tier changes for a value with fixed consumers.
    Level(usize),
}
#[derive(Clone, Copy, Debug)]
pub(super) struct Variable {
    pub choice: Choice,
    pub original: bool,
    pub z: usize,
    pub a: usize,
    pub b: usize,
    pub cost: usize,
}
#[derive(Clone, Copy, Debug)]
struct Slot {
    at: usize,
    owner: usize,
    old_end: usize,
}
#[derive(Clone, Copy, Debug)]
struct Event {
    at: usize,
    user: usize,
    port: usize,
    source: usize,
    copy: bool,
}
#[derive(Debug)]
pub(super) struct Row {
    pub terms: Vec<(usize, i32)>,
    pub lo: i32,
    pub hi: i32,
}

pub(super) struct Task<'a> {
    p: &'a Program,
    cfg: &'a Config,
    pub prices: &'a Prices,
    slots: Vec<Slot>,
    pub horizon: usize,
    pub vars: Vec<Variable>,
    pub rows: Vec<Row>,
    pub fixed: Vec<Vec<i32>>,
    pub base: usize,
}
impl<'a> Task<'a> {
    fn variable(
        &mut self,
        choice: Choice,
        original: bool,
        z: usize,
        a: usize,
        b: usize,
        cost: usize,
    ) -> usize {
        let id = self.vars.len();
        self.vars.push(Variable {
            choice,
            original,
            z,
            a,
            b,
            cost,
        });
        id
    }
    fn row(&mut self, terms: Vec<(usize, i32)>, lo: i32, hi: i32) {
        self.rows.push(Row { terms, lo, hi })
    }
    fn one(&mut self, ids: &[usize]) {
        self.row(ids.iter().map(|&u| (u, 1)).collect(), 1, 1)
    }
    fn fixed_item(&mut self, v: usize, (a, b, w): Life) {
        let z = self.p.tiers[v];
        let mut options = if self.cfg.pin {
            vec![]
        } else {
            self.prices
                .menu(a, b, w, w, self.cfg.outside, z, self.cfg.band)
        };
        if !options.contains(&z) {
            options.push(z)
        }
        if options.len() == 1 {
            self.fixed[z][a] += 1;
            self.fixed[z][b] -= 1;
            self.base += w * z;
            return;
        }
        let ids = options
            .into_iter()
            .map(|k| self.variable(Choice::Level(v), k == z, k, a, b, k * w))
            .collect::<Vec<_>>();
        self.one(&ids)
    }

    pub fn new(p: &'a Program, prices: &'a Prices, cfg: &'a Config) -> Result<Self, String> {
        let tags = p.tags()?;
        let life = p
            .lives()
            .into_iter()
            .map(|(a, b, w)| (a * STEP, b * STEP, w))
            .collect::<Vec<_>>();
        let horizon = (p.ops.len() + 1) * STEP;
        let mut raw = vec![false; N];
        let mut sum = vec![false; 256];
        let mut rng = Mt::native(cfg.seed as u32);
        let mut pick = |which: &mut [bool], first: usize, len: usize| {
            let mut ids = (0..which.len())
                .map(|i| (i + first) % which.len())
                .collect::<Vec<_>>();
            if cfg.shuffle {
                rng.shuffle(&mut ids)
            }
            for &j in &ids[..len] {
                which[j] = true
            }
        };
        pick(&mut raw, cfg.first, cfg.count);
        pick(&mut sum, cfg.dot, cfg.dots);
        let mut sl = vec![vec![]; N];
        let mut event = vec![vec![]; N];
        let mut slots = vec![];
        let mut groups = vec![vec![]; 256];
        let mut fixed = vec![];
        for (v, &tag) in tags.iter().enumerate() {
            let (a, b, w) = life[v];
            if w == 0 || b <= a {
                return Err(format!("unused value {v}"));
            }
            let owner = if tag & RAW != 0 {
                (tag & !RAW) as usize
            } else {
                N + (tag >> 16) as usize
            };
            slots.push(Slot {
                at: a,
                owner,
                old_end: b,
            });
            if owner < N && raw[owner] {
                sl[owner].push(v)
            } else if owner >= N && sum[owner - N] {
                if w != 1 || p.ops[v - N].code == Code::Copy {
                    return Err(format!("unsupported shared partial {v}"));
                }
                groups[owner - N].push(v)
            } else {
                fixed.push(v)
            }
            if v < N {
                continue;
            }
            let op = p.ops[v - N];
            if op.code == Code::Add {
                continue;
            }
            let inputs = if op.code == Code::Mul { 2 } else { 1 };
            for (port, &source) in [op.a, op.b][..inputs].iter().enumerate() {
                let id = slots[source].owner;
                if id >= N {
                    return Err("copies of partial sums are not supported".into());
                }
                if raw[id] {
                    event[id].push(Event {
                        at: a,
                        user: v,
                        port,
                        source,
                        copy: op.code == Code::Copy,
                    })
                }
            }
        }
        let mut task = Self {
            p,
            cfg,
            prices,
            slots,
            horizon,
            vars: vec![],
            rows: vec![],
            fixed: vec![vec![0; horizon + 1]; prices.k + 1],
            base: 0,
        };
        for v in fixed {
            task.fixed_item(v, life[v])
        }
        for row in &mut task.fixed {
            for i in 1..=horizon {
                row[i] += row[i - 1]
            }
        }
        for g in 0..256 {
            if sum[g] {
                task.reduction(&groups[g], g)?
            }
        }
        for r in 0..N {
            if !raw[r] {
                continue;
            }
            if cfg.extra > 0 {
                let mut candidates = event[r]
                    .iter()
                    .filter(|e| !e.copy)
                    .copied()
                    .collect::<Vec<_>>();
                rng.shuffle(&mut candidates);
                if cfg.focus == 0 {
                    candidates.sort_by_key(|e| std::cmp::Reverse(p.tiers[e.source]))
                }
                for e in candidates.into_iter().take(cfg.extra) {
                    let at = e.at - 2 + e.port;
                    let v = task.slots.len();
                    task.slots.push(Slot {
                        at,
                        owner: r,
                        old_end: e.at,
                    });
                    sl[r].push(v);
                    event[r].push(Event {
                        at,
                        user: v,
                        port: 0,
                        source: NONE,
                        copy: true,
                    });
                }
                event[r].sort_by_key(|e| e.at)
            }
            task.input(r, &sl[r], &event[r])?;
        }
        Ok(task)
    }

    /// All products for one output are distinct leaves. A topological
    /// matching that consumes each leaf and partial once suffices. When
    /// one token remains, it is the just-produced sum, so earlier tokens
    /// cannot survive that operation.
    fn reduction(&mut self, vs: &[usize], g: usize) -> Result<(), String> {
        let mut pending = 0;
        let mut ends = vec![];
        for &v in vs {
            match self.p.ops[v - N].code {
                Code::Mul => pending += 1,
                Code::Add if pending >= 2 => {
                    pending -= 1;
                    ends.push((v, self.slots[v].at, pending == 1))
                }
                _ => return Err(format!("invalid dot group {g}")),
            }
        }
        if pending != 1 {
            return Err(format!("unfinished output {g}"));
        }
        ends.push((NONE - g, self.horizon, true));
        let mut per = vec![vec![]; ends.len()];
        for &v in vs {
            let z = self.p.tiers[v];
            let slot = self.slots[v];
            let mut own = vec![];
            for (j, &(user, t, flush)) in ends.iter().enumerate() {
                if t <= slot.at {
                    continue;
                }
                let mut tiers =
                    self.prices
                        .menu(slot.at, t, 1, 1, self.cfg.slack, z, self.cfg.radius);
                if t == slot.old_end && !tiers.contains(&z) {
                    tiers.push(z)
                }
                for k in tiers {
                    let id = self.variable(
                        Choice::Consume(v, user),
                        t == slot.old_end && k == z,
                        k,
                        slot.at,
                        t,
                        k,
                    );
                    own.push(id);
                    per[j].push((id, 1));
                }
                if flush {
                    break;
                }
            }
            self.one(&own)
        }
        for (j, cols) in per.into_iter().enumerate() {
            let n = if j + 1 == ends.len() { 1 } else { 2 };
            self.row(cols, n, n)
        }
        Ok(())
    }

    /// Coverage rows connect reads to a live carrier of the selected
    /// tier. A carrier ending at a tick must serve that tick. A new copy
    /// is optional and its birth incurs exactly one earlier source read.
    fn input(&mut self, r: usize, sl: &[usize], events: &[Event]) -> Result<(), String> {
        let n = events.len();
        if events.iter().filter(|e| !e.copy).count() != 16 {
            return Err(format!("input {r} has an unexpected number of products"));
        }
        let mut covering = vec![vec![vec![]; self.prices.k + 1]; n];
        let mut ending = covering.clone();
        let mut starts = BTreeMap::new();
        for &v in sl {
            let s = self.slots[v];
            let z = self.p.tiers.get(v).copied().unwrap_or(0);
            let mut ids = vec![];
            let first = events.partition_point(|e| e.at <= s.at);
            for j in first..n {
                let t = events[j].at;
                if t > s.old_end && (t - s.old_end).div_ceil(STEP) > self.cfg.span {
                    continue;
                }
                let mut tiers = self.prices.menu(
                    s.at,
                    t,
                    1,
                    j - first + 1,
                    self.cfg.slack,
                    z,
                    self.cfg.radius,
                );
                let old = z != 0 && t == s.old_end;
                if old && !tiers.contains(&z) {
                    tiers.push(z)
                }
                for k in tiers {
                    let id = self.variable(Choice::Hold(v), old && z == k, k, s.at, t, 0);
                    ids.push(id);
                    for row in &mut covering[first..=j] {
                        row[k].push(id)
                    }
                    ending[j][k].push(id);
                }
            }
            if v == r {
                self.one(&ids)
            } else {
                starts.insert(v, ids);
            }
        }
        let last = events.iter().rposition(|e| !e.copy).unwrap();
        for (j, e) in events.iter().enumerate() {
            if e.copy && j < last {
                // A raw input cannot be reconstructed if the last carrier
                // has vanished before a later request. This is redundant
                // for integer routes but tightens the LP relaxation.
                self.row(
                    covering[j].iter().flatten().map(|&id| (id, 1)).collect(),
                    1,
                    1000000,
                );
            }
            let mut reads = vec![];
            for z in 1..=self.prices.k {
                let supply = &covering[j][z];
                if supply.is_empty() {
                    continue;
                }
                let orig = e.source != NONE && self.p.tiers[e.source] == z;
                let id = self.variable(Choice::Read(e.user, e.port, r), orig, z, 0, 0, z);
                let mut terms = vec![(id, 1)];
                terms.extend(supply.iter().map(|&v| (v, -1)));
                self.row(terms, -1000000, 0);
                if !ending[j][z].is_empty() {
                    let mut terms = vec![(id, -1)];
                    terms.extend(ending[j][z].iter().map(|&v| (v, 1)));
                    self.row(terms, -1, 0)
                }
                if !self.cfg.overlap
                    && supply.iter().filter(|&&id| self.vars[id].original).count() <= 1
                {
                    self.row(supply.iter().map(|&id| (id, 1)).collect(), 0, 1)
                }
                reads.push(id)
            }
            self.row(
                reads.iter().map(|&v| (v, 1)).collect(),
                i32::from(!e.copy),
                1,
            );
            if e.copy {
                let mut terms = reads.into_iter().map(|v| (v, 1)).collect::<Vec<_>>();
                terms.extend(
                    starts
                        .remove(&e.user)
                        .ok_or("missing transfer site")?
                        .into_iter()
                        .map(|v| (v, -1)),
                );
                self.row(terms, 0, 0)
            }
        }
        if !starts.is_empty() {
            return Err("unlinked copy births".into());
        }
        Ok(())
    }

    pub fn parent(&self) -> Vec<bool> {
        self.vars.iter().map(|v| v.original).collect()
    }
    pub fn check_parent(&self) -> Result<(), String> {
        let selected = self.parent();
        let recovered = self.build(&selected, &mut json!({}))?;
        if recovered != *self.p {
            return Err("incumbent witness did not reproduce the original schedule".into());
        }
        Ok(())
    }
    pub fn energy(&self, x: &[bool]) -> usize {
        self.base
            + self
                .vars
                .iter()
                .zip(x)
                .map(|(v, &b)| if b { v.cost } else { 0 })
                .sum::<usize>()
    }
    fn check(&self, x: &[bool]) -> Result<(), String> {
        if self.vars.len() != x.len() {
            return Err("selection shape".into());
        }
        for (i, row) in self.rows.iter().enumerate() {
            let value = row
                .terms
                .iter()
                .map(|&(id, v)| if x[id] { v } else { 0 })
                .sum::<i32>();
            if !(row.lo..=row.hi).contains(&value) {
                return Err(format!(
                    "invalid selection at row {i} with activity {value}, expected [{},{}]",
                    row.lo, row.hi
                ));
            }
        }
        let mut delta = vec![vec![0i32; self.horizon + 1]; self.prices.k + 1];
        for (v, &yes) in self.vars.iter().zip(x) {
            if yes && v.a != v.b {
                delta[v.z][v.a] += 1;
                delta[v.z][v.b] -= 1
            }
        }
        for z in 1..=self.prices.k {
            let mut used = 0;
            for t in 0..self.horizon {
                used += delta[z][t];
                let full = used + self.fixed[z][t];
                if !(0..(2 * z) as i32).contains(&full) {
                    return Err(format!("tier {z} over capacity at {t} with {full}"));
                }
            }
        }
        Ok(())
    }
    pub fn build(&self, x: &[bool], info: &mut Value) -> Result<Program, String> {
        self.check(x)?;
        let p = self.p;
        let mut ops = p.ops.clone();
        let mut tiers = p.tiers.clone();
        tiers.resize(self.slots.len(), 0);
        ops.resize(
            tiers.len() - N,
            Op {
                code: Code::Copy,
                a: NONE,
                b: NONE,
            },
        );
        let mut output = p.outputs.clone();
        let mut supplies = vec![vec![]; N];
        let mut users = BTreeMap::<usize, Vec<usize>>::new();
        let mut retired = vec![false; tiers.len()];
        for var in &self.vars {
            if let Choice::Hold(v) = var.choice {
                retired[v] = true
            }
        }
        for v in p.tiers.len()..tiers.len() {
            retired[v] = true
        }
        let mut switches = 0;
        for (var, &selected) in self.vars.iter().zip(x) {
            if !selected {
                continue;
            }
            let v = match var.choice {
                Choice::Level(v) => v,
                Choice::Consume(v, user) => {
                    users.entry(user).or_default().push(v);
                    v
                }
                Choice::Hold(v) => {
                    if !retired[v] {
                        return Err(format!("duplicate raw birth {v}"));
                    }
                    supplies[self.slots[v].owner].push((var.a, var.b, var.z, v));
                    retired[v] = false;
                    v
                }
                Choice::Read(..) => continue,
            };
            switches += usize::from(v < p.tiers.len() && tiers[v] != var.z);
            tiers[v] = var.z;
        }
        let mut edits = 0;
        for (var, &yes) in self.vars.iter().zip(x) {
            if !yes {
                continue;
            }
            let Choice::Read(user, port, r) = var.choice else {
                continue;
            };
            let t = self.slots[user].at;
            let op = &mut ops[user - N];
            let old = if port == 0 { op.a } else { op.b };
            let &(_, _, _, v) = supplies[r]
                .iter()
                .filter(|&&(a, b, z, _)| a < t && t <= b && z == var.z)
                .min_by_key(|&&(_, b, _, v)| (b != t, v != old, v))
                .ok_or("no available source for a selected read")?;
            if old != v {
                edits += 1
            }
            if port == 0 {
                op.a = v
            } else {
                op.b = v
            }
            if op.code == Code::Copy {
                op.b = v
            }
        }
        let mut sums = 0;
        for (user, items) in users {
            if user >= NONE - 255 {
                let target = &mut output[NONE - user];
                sums += usize::from(*target != items[0]);
                *target = items[0];
                continue;
            }
            if items.len() != 2 {
                return Err("missing partial".into());
            }
            let op = &mut ops[user - N];
            let (mut a, mut b) = (items[0], items[1]);
            if a == op.b || b == op.a {
                std::mem::swap(&mut a, &mut b)
            }
            sums += usize::from(a != op.a) + usize::from(b != op.b);
            op.a = a;
            op.b = b;
        }
        let mut selected = (N..tiers.len())
            .filter(|&v| !retired[v])
            .collect::<Vec<_>>();
        selected.sort_unstable_by_key(|&v| self.slots[v].at);
        let mut ids = vec![NONE; tiers.len()];
        for v in 0..N {
            ids[v] = v
        }
        let mut q = Program {
            ops: vec![],
            tiers: tiers[..N].to_vec(),
            outputs: vec![],
        };
        for v in selected {
            let op = ops[v - N];
            if op.a >= ids.len() || op.b >= ids.len() || ids[op.a] == NONE || ids[op.b] == NONE {
                return Err(format!("non-topological operation {v}"));
            }
            ids[v] = q.tiers.len();
            q.ops.push(Op {
                code: op.code,
                a: ids[op.a],
                b: ids[op.b],
            });
            q.tiers.push(tiers[v])
        }
        q.outputs = output.iter().map(|&v| ids[v]).collect();
        let expected = self.energy(x);
        if q.verify()? != expected {
            return Err(format!(
                "recovered score {} differs from model {expected}",
                q.score()
            ));
        }
        q.addresses()?;
        info["tier_changes"] = json!(switches);
        info["raw_read_changes"] = json!(edits);
        info["sum_changes"] = json!(sums);
        info["deleted"] = json!(retired[..p.tiers.len()].iter().filter(|&&b| b).count());
        info["added"] = json!(retired[p.tiers.len()..].iter().filter(|&&b| !b).count());
        Ok(q)
    }
}
