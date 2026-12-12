//! Price all possible read subsets served by one input or its copies.
//! A demand is a product operand or a transfer source. Conservation
//! preserves every demand exactly once. With optional transfers a deleted
//! slot satisfies its own demand without reserving any space.
//!
//! Given a tier and a final read, all intermediate optional reads have
//! independent reduced costs. The minimum over 2^m subsets takes O(K m).
use super::*;
use serde_json::Value;
use std::collections::BTreeSet;
use sutro16::Op;

const N: usize = 512;
const RAW: u32 = 1 << 31;
const NONE: usize = usize::MAX;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Kind {
    Fixed,
    Products,
    Relink,
    Erase,
}
#[derive(Clone, Copy, Debug)]
pub(super) struct Scope {
    pub kind: Kind,
    pub first: usize,
    pub count: usize,
}
impl Default for Scope {
    fn default() -> Self {
        Self {
            kind: Kind::Fixed,
            first: 0,
            count: N,
        }
    }
}
impl Scope {
    fn active(&self, raw: usize) -> bool {
        self.kind != Kind::Fixed && raw < N && (raw + N - self.first) % N < self.count
    }
}
#[derive(Clone, Copy, Debug)]
struct Demand {
    time: usize,
    port: usize,
    transfer: bool,
    input: usize,
    bias: f64,
    row: Option<(usize, Row)>,
}
#[derive(Clone, Copy, Debug)]
struct Supply {
    id: usize,
    assigned: u64,
    own: u64,
    first: usize,
    required: u64,
}
#[derive(Default)]
struct Group {
    units: Vec<Supply>,
    requests: Vec<Demand>,
}
#[derive(Clone, Copy, Debug)]
pub(super) struct Variant {
    pub id: usize,
    pub tier: usize,
    pub end: usize,
    pub reads: u64,
    group: usize,
    index: usize,
}

pub(super) struct Network {
    scope: Scope,
    groups: Vec<Group>,
    known: BTreeSet<(usize, usize, u64)>,
}
fn bits(mut m: u64) -> impl Iterator<Item = usize> {
    std::iter::from_fn(move || {
        if m == 0 {
            return None;
        }
        let i = m.trailing_zeros() as usize;
        m &= m - 1;
        Some(i)
    })
}
impl Network {
    pub fn new(
        pb: &mut ColProblem,
        offset: &mut usize,
        p: &Program,
        scope: Scope,
    ) -> Result<Self, String> {
        let mut groups = (0..N).map(|_| Group::default()).collect::<Vec<_>>();
        let mut known = BTreeSet::new();
        if scope.kind != Kind::Fixed {
            let tags = p.tags()?;
            for (i, op) in p.ops.iter().enumerate() {
                if op.code == Code::Add {
                    continue;
                }
                let transfer = op.code == Code::Copy;
                for (port, &input) in [op.a, op.b][..if transfer { 1 } else { 2 }]
                    .iter()
                    .enumerate()
                {
                    if tags[input] & RAW == 0 {
                        return Err("expected classical input copies".into());
                    }
                    let r = (tags[input] & !RAW) as usize;
                    if !scope.active(r) {
                        continue;
                    }
                    let row = if transfer && scope.kind == Kind::Products {
                        None
                    } else {
                        let t = *offset;
                        *offset += 1;
                        Some((t, pb.add_row(0..=0)))
                    };
                    groups[r].requests.push(Demand {
                        time: i + 1,
                        port,
                        transfer,
                        input,
                        bias: if row.is_some() {
                            -(p.tiers[input] as f64)
                        } else {
                            0.
                        },
                        row,
                    });
                }
            }
            for (id, &tag) in tags.iter().enumerate() {
                if tag & RAW == 0 {
                    continue;
                }
                let r = (tag & !RAW) as usize;
                if !scope.active(r) {
                    continue;
                }
                let g = &mut groups[r];
                if g.requests.len() > 63 {
                    return Err("too many demands for bit mask".into());
                }
                let (mut assigned, mut own, mut required) = (0, 0, 0);
                for (j, e) in g.requests.iter().enumerate() {
                    if e.input == id {
                        assigned |= 1u64 << j;
                        if e.row.is_none() {
                            required |= 1u64 << j
                        }
                    }
                    if id >= N && e.time == id + 1 - N {
                        own = 1u64 << j
                    }
                }
                if assigned == 0 || (id >= N && own == 0) {
                    return Err("dead or missing input copy".into());
                }
                let first = if own == 0 {
                    0
                } else {
                    own.trailing_zeros() as usize + 1
                };
                g.units.push(Supply {
                    id,
                    assigned,
                    own,
                    first,
                    required,
                });
                known.insert((id, p.tiers[id], assigned));
            }
        }
        Ok(Self {
            scope,
            groups,
            known,
        })
    }
    pub fn center(&mut self, table: &Value) -> Result<(), String> {
        if self.scope.kind == Kind::Fixed || table.get("input_routing").is_none() {
            return Ok(());
        }
        let hints = &table["input_routing"];
        let rows: Vec<(usize, usize, i64, i64)> =
            serde_json::from_value(hints["read_prices"].clone()).map_err(|e| e.to_string())?;
        let initial = hints["first"].as_u64().ok_or("no first")? as usize;
        let size = hints["count"].as_u64().ok_or("no size")? as usize;
        let products = hints["mode"] == "Products";
        for (r, g) in self.groups.iter_mut().enumerate() {
            if (r + N - initial) % N >= size {
                continue;
            }
            for e in &mut g.requests {
                if e.row.is_some() && (!products || !e.transfer) {
                    e.bias = 0.;
                }
            }
        }
        for (r, j, num, den) in rows {
            if !self.scope.active(r) {
                continue;
            }
            if den <= 0 || j >= self.groups[r].requests.len() {
                return Err("invalid demand price".into());
            }
            let e = &mut self.groups[r].requests[j];
            if e.row.is_some() {
                e.bias = num as f64 / den as f64
            }
        }
        Ok(())
    }
    pub fn price(
        &self,
        p: &Program,
        live: &[Life],
        duals: &[f64],
        prefix: &[Vec<f64>],
    ) -> Vec<Variant> {
        let mut answer = vec![];
        if self.scope.kind == Kind::Fixed {
            return answer;
        }
        for (r, g) in self.groups.iter().enumerate() {
            if g.units.is_empty() {
                continue;
            }
            let mut prices = [0.; 64];
            for (slot, e) in g.requests.iter().enumerate() {
                prices[slot] = e.row.map_or(0., |(t, _)| duals[t] + e.bias)
            }
            for (index, u) in g.units.iter().enumerate() {
                let id = u.id;
                let (start, end, w) = live[id];
                let tier = p.tiers[id];
                let expected = (tier * w) as f64 + prefix[tier][end] - prefix[tier][start]
                    + bits(u.assigned).map(|j| prices[j]).sum::<f64>()
                    - duals[id];
                let mut best = expected - EPS;
                let mut choice = None;
                if self.scope.kind == Kind::Erase && u.own != 0 {
                    let fee = prices[u.own.trailing_zeros() as usize];
                    if fee < best {
                        best = fee;
                        choice = Some(Variant {
                            id,
                            tier: 0,
                            end: start,
                            reads: 0,
                            group: r,
                            index,
                        })
                    }
                }
                for (k, cost) in prefix.iter().enumerate().skip(1) {
                    let mut fee = -cost[start];
                    let mut mask = 0;
                    for j in u.first..g.requests.len() {
                        let e = g.requests[j];
                        let bit = 1u64 << j;
                        let force = u.required & bit != 0;
                        if e.row.is_none() && !force {
                            continue;
                        }
                        let step = k as f64 + prices[j];
                        if (u.required & !(mask | bit)) == 0 {
                            let final_cost = fee + step + cost[e.time];
                            if final_cost < best {
                                best = final_cost;
                                choice = Some(Variant {
                                    id,
                                    tier: k,
                                    end: e.time,
                                    reads: mask | bit,
                                    group: r,
                                    index,
                                });
                            }
                        }
                        if force || step < -1e-10 {
                            fee += step;
                            mask |= bit
                        }
                    }
                }
                if let Some(q) = choice {
                    // Pure tier changes are offered by the ordinary pricing pass.
                    if q.reads != u.assigned && !self.known.contains(&(q.id, q.tier, q.reads)) {
                        answer.push(q)
                    }
                }
            }
        }
        answer
    }
    pub fn link(&mut self, q: Variant, terms: &mut Vec<(Row, f64)>) -> f64 {
        let mut adjust = 0.;
        let g = &self.groups[q.group];
        let u = g.units[q.index];
        let used = if q.tier == 0 { u.own } else { q.reads };
        for j in bits(used ^ u.assigned) {
            let row = g.requests[j].row.expect("mandatory transfer was changed").1;
            let sign = if used & (1 << j) != 0 { 1. } else { -1. };
            adjust -= sign * g.requests[j].bias;
            terms.push((row, sign));
        }
        assert!(self.known.insert((q.id, q.tier, q.reads)));
        adjust
    }
    /// The price of a demand may have either sign. Keep the ordinal
    /// position of each immutable event for independent verification.
    pub fn proof(&self, duals: &[f64]) -> Value {
        let mut rows = vec![];
        for (r, g) in self.groups.iter().enumerate() {
            for (j, e) in g.requests.iter().enumerate() {
                if let Some((u, _)) = e.row {
                    let d = duals[u] + e.bias;
                    if d.abs() < EPS {
                        continue;
                    }
                    let (n, b) = fraction(d.abs());
                    rows.push((r, j, if d < 0. { -n } else { n }, b))
                }
            }
        }
        json!({"mode":format!("{:?}",self.scope.kind),"first":self.scope.first,"count":self.scope.count,"read_prices":rows})
    }
    pub fn recover(&self, p: &mut Program, choices: &[Variant]) -> Result<usize, String> {
        if choices.is_empty() && !p.tiers.contains(&0) {
            return Ok(0);
        }
        let mut update = vec![None; p.tiers.len()];
        for &c in choices {
            update[c.id] = Some(c.reads)
        }
        let mut changed = 0;
        for g in &self.groups {
            if g.units.is_empty() {
                continue;
            }
            let mut done = 0u64;
            for u in &g.units {
                let mask = update[u.id].unwrap_or(u.assigned);
                let cover = if mask == 0 { u.own } else { mask };
                if cover == 0 || cover & done != 0 {
                    return Err("conflicting read assignment".into());
                }
                done |= cover;
                for j in bits(mask) {
                    let e = g.requests[j];
                    let op = &mut p.ops[e.time - 1];
                    if e.input != u.id {
                        changed += 1
                    }
                    if e.port == 0 {
                        op.a = u.id
                    } else {
                        op.b = u.id
                    }
                    if e.transfer {
                        op.b = u.id
                    }
                }
            }
            if done != (1u64 << g.requests.len()) - 1 {
                return Err("uncovered read".into());
            }
        }
        if p.tiers.contains(&0) {
            let mut map = vec![NONE; p.tiers.len()];
            for v in 0..N {
                map[v] = v
            }
            let mut out = Program {
                tiers: p.tiers[..N].to_vec(),
                ops: vec![],
                outputs: vec![],
            };
            for (i, op) in p.ops.iter().enumerate() {
                let v = i + N;
                if p.tiers[v] == 0 {
                    if op.code != Code::Copy {
                        return Err("removed a non-copy".into());
                    }
                    continue;
                }
                if map[op.a] == NONE || map[op.b] == NONE {
                    return Err("missing supplier".into());
                }
                map[v] = out.tiers.len();
                out.tiers.push(p.tiers[v]);
                out.ops.push(Op {
                    code: op.code,
                    a: map[op.a],
                    b: map[op.b],
                });
            }
            out.outputs = p.outputs.iter().map(|&v| map[v]).collect();
            *p = out
        }
        Ok(changed)
    }
}
