//! Exact pricing of a complete input tree at nonnegative per-cut rents.
//!
//! The time and logical label of each possible copy are fixed. Every such
//! copy can be deleted. A required read or the source of a retained copy
//! can use any surviving earlier instance of the same input. A cheapest
//! active instance suffices: switching a read to it cannot increase any
//! read cost or lifetime. Trim the last uses of the old source, deleting
//! any newly dead copies. Simultaneous instances in the same tier are
//! redundant (keep the older one for their union).
//!
//! A state is therefore just the set of occupied tiers. The cheapest
//! instance supplies each active event, and it may expire after that
//! event. A transfer can create an instance in any unused tier. This
//! covers arbitrary forks and interleaving, even when the consecutive
//! product uses of an input do not form consecutive subtrees.
use std::collections::HashMap;
use sutro16::{Code, Program};

const RAW: u32 = 1 << 31;
const INF: i64 = i64::MAX / 4;

#[derive(Clone, Copy, Debug)]
pub struct Event {
    pub time: usize,
    pub copy: bool,
    pub port: usize,
    pub input: usize,
}
#[derive(Clone, Debug)]
pub struct Group {
    pub root: usize,
    pub members: Vec<usize>,
    pub events: Vec<Event>,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Action {
    pub source: usize,
    pub new_tier: usize,
    pub last: bool,
}
const SKIP: Action = Action {
    source: 0,
    new_tier: 0,
    last: false,
};
#[derive(Clone, Debug)]
pub struct Plan {
    pub root: usize,
    pub initial: usize,
    pub actions: Vec<Action>,
    pub fee: i64,
}
#[derive(Default, Debug)]
pub struct Stats {
    pub expanded: usize,
    pub largest: usize,
    pub generated: usize,
    pub pruned: usize,
}
#[derive(Clone, Copy)]
struct State {
    mask: u64,
    total: i64,
    prev: usize,
    how: Action,
}

pub fn groups(p: &Program) -> Result<Vec<Group>, String> {
    groups_skipping(p, &[])
}
/// Ignore placeholders reserved for another kind of operation.
pub fn groups_skipping(p: &Program, skip: &[bool]) -> Result<Vec<Group>, String> {
    assert!(skip.is_empty() || skip.len() == p.ops.len());
    let tags = p.tags()?;
    let mut groups = (0..512)
        .map(|r| Group {
            root: r,
            members: vec![r],
            events: vec![],
        })
        .collect::<Vec<_>>();
    for (i, op) in p.ops.iter().enumerate() {
        let copy = op.code == Code::Copy;
        if op.code == Code::Add || skip.get(i) == Some(&true) {
            continue;
        }
        for (port, &input) in [op.a, op.b][..if copy { 1 } else { 2 }].iter().enumerate() {
            let tag = tags[input];
            if tag & RAW == 0 {
                return Err("only input copies can be priced".into());
            }
            let g = &mut groups[(tag & !RAW) as usize];
            if copy {
                g.members.push(i + 512)
            }
            g.events.push(Event {
                time: i + 1,
                copy,
                port,
                input,
            });
        }
    }
    for g in &groups {
        if g.events.len() != 15 + g.members.len() || g.events.last().unwrap().copy {
            return Err("unused copy or incomplete input".into());
        }
    }
    Ok(groups)
}

/// All costs are scaled integers. A zero-rent tier beyond the highest
/// priced tier dominates every higher option. Include it in `prefix`.
/// Minimize first the price, then the number of copies, then the
/// vector of assigned tiers. For a fixed birth, last read and number of
/// reads, a carrier in that optimum must use the smallest minimizing
/// tier. A different tier could be changed independently because prices
/// have relaxed all capacities. Enumerate these possible tiers once,
/// eliminating inadmissible creation, survival and retirement edges.
pub struct Menus {
    pub birth: Vec<u64>,
    pub expire: Vec<u64>,
    pub live: Vec<u64>,
}
impl Menus {
    pub fn new(g: &Group, prefix: &[Vec<i64>], unit: i64) -> Self {
        let n = g.events.len();
        let mut birth = vec![0; n + 1];
        let mut expire = vec![0; n];
        let mut live = vec![0; n + 1];
        for i in 0..n {
            if i > 0 && !g.events[i - 1].copy {
                continue;
            }
            let start = if i == 0 { 0 } else { g.events[i - 1].time };
            let mut candidates = 0;
            for j in (i..n).rev() {
                let end = g.events[j].time;
                let mut fee = [0i64; 64];
                for z in 1..prefix.len() {
                    fee[z] = prefix[z][end] - prefix[z][start];
                }
                let mut up = prefix.len() - 1;
                let mut supported = 0;
                for w in 1..=(j - i + 1) {
                    let step = w as i64 * unit;
                    let mut k = 1;
                    let mut best = fee[1] + step;
                    for z in 2..=up {
                        let charge = fee[z] + step * z as i64;
                        if charge < best {
                            best = charge;
                            k = z
                        }
                    }
                    supported |= 1 << k;
                    up = k;
                    if up == 1 {
                        break;
                    }
                }
                expire[j] |= supported;
                candidates |= supported;
                live[j] |= candidates;
            }
            birth[i] = candidates;
        }
        Self {
            birth,
            expire,
            live,
        }
    }
}
struct Bounds {
    stride: usize,
    required: Vec<i64>,
    suffix: Vec<i64>,
    time: Vec<usize>,
    unit: i64,
}
impl Bounds {
    // At a cut, charge one unit for each remaining product and z-1 for
    // the first future use of each live tier z. Also charge rents through
    // its earliest possible use. The jth cheapest survivor cannot expire
    // until at least j events have passed. At least one survivor has a
    // descendant at the final product. Charge the cheapest such path.
    // On that path a transfer from z to q adds z for the copy read and
    // q-1 for the first read of q, less z-1 already charged, i.e. q.
    fn new(g: &Group, prefix: &[Vec<i64>], unit: i64) -> Self {
        let n = g.events.len();
        let stride = prefix.len();
        let mut required = vec![0; n + 1];
        let mut suffix = vec![0; (n + 1) * stride];
        let mut time = vec![0; n + 1];
        for i in (0..n).rev() {
            let e = g.events[i];
            time[i + 1] = e.time;
            let start = if i > 0 { g.events[i - 1].time } else { 0 };
            required[i] = required[i + 1] + if e.copy { 0 } else { unit };
            let after = (i + 1) * stride;
            let transfer = if e.copy {
                (1..stride)
                    .map(|z| z as i64 * unit + suffix[after + z])
                    .min()
                    .unwrap()
            } else {
                INF
            };
            for z in 1..stride {
                suffix[i * stride + z] =
                    prefix[z][e.time] - prefix[z][start] + transfer.min(suffix[after + z]);
            }
        }
        Self {
            stride,
            required,
            suffix,
            time,
            unit,
        }
    }
    #[inline]
    fn lower(&self, prefix: &[Vec<i64>], mut m: u64, i: usize) -> i64 {
        if m == 0 {
            return if i + 1 == self.time.len() { 0 } else { INF };
        }
        if i + m.count_ones() as usize >= self.time.len() {
            return INF;
        }
        let mut cost = self.required[i];
        let mut path = INF;
        let mut t = i;
        while m != 0 {
            let z = m.trailing_zeros() as usize;
            m &= m - 1;
            cost += (z as i64 - 1) * self.unit + prefix[z][self.time[t]] - prefix[z][self.time[i]];
            path = path.min(self.suffix[t * self.stride + z]);
            t += 1;
        }
        cost + path
    }
    #[inline]
    fn gap(&self, prefix: &[Vec<i64>], mut m: u64, i: usize) -> i64 {
        let mut total = 0;
        while m != 0 {
            let z = m.trailing_zeros() as usize;
            m &= m - 1;
            total += prefix[z][self.time[i + 1]] - prefix[z][self.time[i]];
        }
        total
    }
}

impl Group {
    pub fn price(
        &self,
        prefix: &[Vec<i64>],
        unit: i64,
        limit: i64,
        stats: &mut Stats,
    ) -> Option<Plan> {
        self.price_with_copy_fee(prefix, unit, limit, stats, 0)
    }
    /// An extra fee per copy preserves the set of minimizing tiers for
    /// any particular lifetime and read count. Omitting that fee from
    /// the optimistic suffix bounds keeps them admissible.
    pub fn price_with_copy_fee(
        &self,
        prefix: &[Vec<i64>],
        unit: i64,
        limit: i64,
        stats: &mut Stats,
        copy_fee: i64,
    ) -> Option<Plan> {
        assert!((2..=64).contains(&prefix.len()) && unit > 0 && limit < INF && copy_fee >= 0);
        let b = Bounds::new(self, prefix, unit);
        let menus = Menus::new(self, prefix, unit);
        let n = self.events.len();
        let mut nodes = Vec::<State>::new();
        for z in 1..prefix.len() {
            let mask = 1 << z;
            if (menus.birth[0] & mask) != 0 && b.lower(prefix, mask, 0) < limit {
                nodes.push(State {
                    mask,
                    total: 0,
                    prev: usize::MAX,
                    how: SKIP,
                })
            }
        }
        let mut first = 0;
        let mut index = HashMap::<u64, usize>::new();
        for (i, e) in self.events.iter().enumerate() {
            index.clear();
            let stop = nodes.len();
            if first == stop {
                return None;
            }
            stats.largest = stats.largest.max(stop - first);
            stats.expanded += stop - first;
            for pred in first..stop {
                let s = nodes[pred];
                let z = s.mask.trailing_zeros() as usize;
                let start = s.total + b.gap(prefix, s.mask, i);
                let mut offer = |mask: u64, total: i64, how: Action| {
                    stats.generated += 1;
                    if mask & !menus.live[i + 1] != 0
                        || total + b.lower(prefix, mask, i + 1) >= limit
                    {
                        stats.pruned += 1;
                        return;
                    }
                    let node = State {
                        mask,
                        total,
                        how,
                        prev: pred,
                    };
                    match index.entry(mask) {
                        std::collections::hash_map::Entry::Vacant(at) => {
                            at.insert(nodes.len());
                            nodes.push(node);
                        }
                        std::collections::hash_map::Entry::Occupied(at) => {
                            let k = *at.get();
                            if nodes[k].total > total {
                                nodes[k] = node
                            }
                        }
                    }
                };
                if e.copy {
                    offer(s.mask, start, SKIP)
                }
                let total = start + z as i64 * unit + if e.copy { copy_fee } else { 0 };
                if total >= limit {
                    continue;
                }
                let mut candidates = if e.copy {
                    menus.birth[i + 1] & !s.mask
                } else {
                    1
                };
                while candidates != 0 {
                    let q = candidates.trailing_zeros() as usize;
                    candidates &= candidates - 1;
                    let to = if q > 0 { s.mask | (1 << q) } else { s.mask };
                    let action = Action {
                        source: z,
                        new_tier: q,
                        last: false,
                    };
                    if i + 1 < n {
                        offer(to, total, action)
                    }
                    if menus.expire[i] & (1 << z) == 0 {
                        continue;
                    }
                    offer(
                        to ^ (1 << z),
                        total,
                        Action {
                            last: true,
                            ..action
                        },
                    );
                }
            }
            first = stop;
        }
        if first == nodes.len() {
            return None;
        }
        assert_eq!(first + 1, nodes.len());
        let mut s = nodes[first];
        let fee = s.total;
        let mut actions = vec![SKIP; n];
        for a in actions.iter_mut().rev() {
            *a = s.how;
            s = nodes[s.prev];
        }
        let initial = s.mask.trailing_zeros() as usize;
        Some(Plan {
            root: self.root,
            initial,
            actions,
            fee,
        })
    }
}

/// Use a different state space for small reference instances. Keep every
/// supplier (including duplicates in one tier), select any earlier source
/// and charge the increase in its lifetime when it gets another read.
#[cfg(test)]
mod tests {
    use super::*;
    fn oracle(
        events: &[Event],
        rents: &[Vec<i64>],
        unit: i64,
        copy_fee: i64,
        providers: &mut Vec<(usize, usize, bool)>,
    ) -> i64 {
        if events.is_empty() {
            return if providers.iter().all(|v| v.2) {
                0
            } else {
                INF
            };
        }
        let e = events[0];
        let rest = &events[1..];
        let mut best = if e.copy {
            oracle(rest, rents, unit, copy_fee, providers)
        } else {
            INF
        };
        for j in 0..providers.len() {
            let (z, t, used) = providers[j];
            let charge = z as i64 * unit + rents[z][e.time] - rents[z][t]
                + if e.copy { copy_fee } else { 0 };
            providers[j] = (z, e.time, true);
            if e.copy {
                for q in 1..rents.len() {
                    providers.push((q, e.time, false));
                    best = best.min(charge + oracle(rest, rents, unit, copy_fee, providers));
                    providers.pop();
                }
            } else {
                best = best.min(charge + oracle(rest, rents, unit, copy_fee, providers));
            }
            providers[j] = (z, t, used);
        }
        best
    }
    #[test]
    fn exact_against_all_provider_assignments() {
        let mut seed = 3945718u64;
        let mut next = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            seed >> 20
        };
        let mut stats = Stats::default();
        for trial in 0..2000 {
            let k = 2 + (next() % 4) as usize;
            let unit = 1 + (next() % 50) as i64;
            let n = 2 + (next() % 6) as usize;
            let mut transfers = 0;
            let g = Group {
                root: 0,
                members: vec![],
                events: (1..=n)
                    .map(|time| {
                        let copy = time < n && transfers < 3 && next() % 2 == 1;
                        transfers += usize::from(copy);
                        Event {
                            time,
                            copy,
                            port: 0,
                            input: 0,
                        }
                    })
                    .collect(),
            };
            let mut prices = vec![vec![0i64; n + 1]; k + 1];
            for z in 1..=k {
                for t in 1..=n {
                    let step = if next() % 3 == 0 {
                        0
                    } else {
                        (next() % (unit as u64 * 12)) as i64
                    };
                    prices[z][t] = prices[z][t - 1] + step;
                }
            }
            for copy_fee in [0, 1 + unit / 2] {
                let best = (1..=k)
                    .map(|z| oracle(&g.events, &prices, unit, copy_fee, &mut vec![(z, 0, false)]))
                    .min()
                    .unwrap();
                let found = g.price_with_copy_fee(&prices, unit, best + 1, &mut stats, copy_fee);
                assert_eq!(
                    found.as_ref().map(|plan| plan.fee),
                    Some(best),
                    "case {trial}: {g:?} {prices:?}"
                );
                assert!(g
                    .price_with_copy_fee(&prices, unit, best, &mut stats, copy_fee)
                    .is_none());
            }
        }
    }
}

/// A complete replacement of one raw input, expressed in pre-deletion
/// SSA indices. `values` lists only surviving members.
#[derive(Clone, Debug)]
pub struct Replacement {
    pub root: usize,
    /// (id, tier, birth, end, read count)
    pub values: Vec<(usize, usize, usize, usize, usize)>,
    /// (time, port, source)
    pub bindings: Vec<(usize, usize, usize)>,
}
impl Group {
    pub fn decode(&self, plan: &Plan) -> Replacement {
        assert_eq!(self.root, plan.root);
        assert_eq!(plan.actions.len(), self.events.len());
        let mut active = [usize::MAX; 64];
        active[plan.initial] = 0;
        let mut values = vec![(self.root, plan.initial, 0, 0, 0)];
        let mut bindings = vec![];
        for (e, a) in self.events.iter().zip(&plan.actions) {
            if a.source == 0 {
                assert!(e.copy);
                continue;
            }
            let i = active[a.source];
            let supplier = &mut values[i];
            supplier.3 = e.time;
            supplier.4 += 1;
            bindings.push((e.time, e.port, supplier.0));
            if a.last {
                active[a.source] = usize::MAX
            }
            if e.copy {
                assert!(a.new_tier > 0);
                assert_eq!(active[a.new_tier], usize::MAX);
                active[a.new_tier] = values.len();
                values.push((e.time + 511, a.new_tier, e.time, e.time, 0));
            } else {
                assert_eq!(a.new_tier, 0)
            }
        }
        assert!(active.iter().all(|&x| x == usize::MAX));
        Replacement {
            root: self.root,
            values,
            bindings,
        }
    }
}
impl Replacement {
    pub fn fee(&self, prices: &[Vec<i64>], unit: i64) -> i64 {
        self.values
            .iter()
            .map(|&(_, z, a, b, w)| ((z * w) as i64) * unit + prices[z][b] - prices[z][a])
            .sum()
    }
    pub fn recover(&self, g: &Group, p: &mut Program) -> usize {
        assert_eq!(self.root, g.root);
        for &v in &g.members {
            p.tiers[v] = 0
        }
        for &(v, z, _, _, _) in &self.values {
            assert!(g.members.contains(&v));
            p.tiers[v] = z;
        }
        let mut changed = 0;
        for &(t, port, v) in &self.bindings {
            let op = &mut p.ops[t - 1];
            if port == 0 {
                changed += usize::from(op.a != v);
                op.a = v;
                if op.code == Code::Copy {
                    op.b = v;
                }
            } else {
                changed += usize::from(op.b != v);
                op.b = v;
            }
        }
        changed
    }
}
pub mod optimal;
