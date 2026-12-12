//! Jointly choose windows and the paired copies on the chosen path.
//! Branches must preserve the partition of live boundary handles
//! induced by collapsing copy edges within the pair. Changes of root
//! names are fine. Splitting one crossing component into two (or the
//! converse) would require an additional boundary state.
use super::super::{bindings, sources, Allocation, Patch, Trace, START};
use super::{next_masks, Catalog, Cut, Event, State, INF, N, NO, UNSET};
use sutro16::Code;
pub mod order;

// The same schedule graph admits several storage engines. A storage
// transition returns its optimal bill and predecessor for every exit
// state. Component permutations occur only on schedule boundaries.
pub(super) trait Engine {
    fn capacity(&self) -> usize;
    fn members(&self) -> &[usize];
    /// Limit any shared slots by the current exterior occupancy.
    fn pressure(&mut self, _free: &[i8; crate::T]) {}
    /// Zero for a fixed pool. Other values distinguish all capacities
    /// that can change the transition rule on the next cut.
    fn pressure_code(&self) -> usize {
        0
    }
    fn start(&mut self, live: &[usize], raw: usize) -> Vec<i32>;
    fn advance(
        &mut self,
        event: Event,
        live: &[usize],
        raw: usize,
        old: &[i32],
        visits: &mut usize,
    ) -> Result<(Vec<i32>, Vec<usize>), String>;
    fn remap(&self, n: usize, id: usize, permute: impl Fn(usize) -> usize) -> Option<usize>;
    fn final_price(&self, n: usize, id: usize, mask: usize) -> usize;
}

impl Engine for Catalog {
    fn capacity(&self) -> usize {
        self.sets.len() - 1
    }
    fn members(&self) -> &[usize] {
        &self.tiers
    }
    fn start(&mut self, live: &[usize], raw: usize) -> Vec<i32> {
        let mut cut = Cut::new(self, 0, live.to_vec());
        let mut prices = self.sets[live.len()]
            .states
            .iter()
            .map(|x| if x.both == 0 { 0 } else { INF })
            .collect::<Vec<_>>();
        self.close(&mut cut, &mut prices, raw);
        prices
    }
    fn advance(
        &mut self,
        event: Event,
        live: &[usize],
        raw: usize,
        old: &[i32],
        visits: &mut usize,
    ) -> Result<(Vec<i32>, Vec<usize>), String> {
        if live.len() >= self.sets.len() {
            return Err("composed capacity exceeded".into());
        }
        let mut next = vec![];
        let mut cut = Cut::new(self, 0, live.to_vec());
        event.advance(self, old, &mut cut, &mut next, visits);
        self.close(&mut cut, &mut next, raw);
        let back = next
            .iter()
            .enumerate()
            .map(|(i, &fee)| if fee == INF { UNSET } else { cut.backtrack(i) })
            .collect();
        Ok((next, back))
    }
    fn remap(&self, n: usize, id: usize, permute: impl Fn(usize) -> usize) -> Option<usize> {
        let set = &self.sets[n];
        let state = set.states[id];
        let to = set.id(State {
            low: permute(state.low),
            both: permute(state.both),
        });
        (to != NO).then_some(to as usize)
    }
    fn final_price(&self, n: usize, id: usize, mask: usize) -> usize {
        let [a, b] = self.tiers;
        let low = self.sets[n].states[id].low;
        (mask & low).count_ones() as usize * a + (mask & !low).count_ones() as usize * b
    }
}

struct Roots {
    root: Vec<usize>,
    through: Vec<Vec<usize>>,
    end: Vec<usize>,
}
impl Roots {
    fn new(t: &Trace<'_>, tiers: &[usize]) -> Self {
        let mut r = Self {
            root: (0..t.live.len()).collect(),
            through: vec![vec![]; t.live.len()],
            end: vec![0; t.live.len()],
        };
        for id in 0..t.live.len() {
            if !tiers.contains(&t.p.tiers[id]) {
                continue;
            }
            if id >= N {
                let op = t.p.ops[id - N];
                if op.code == Code::Copy && tiers.contains(&t.p.tiers[op.a]) {
                    r.root[id] = r.root[op.a];
                }
            }
            let x = r.root[id];
            r.through[x].push(id);
            r.end[x] = r.end[x].max(t.live[id].1);
        }
        r
    }
}

struct Instruction {
    fixed: i32,
    data: [usize; 2],
    result: usize,
    raw: bool,
}

#[derive(Clone)]
struct Row {
    live: Vec<usize>,
    raw: usize,
    prices: Vec<i32>,
    path: Vec<usize>,
}
impl Row {
    fn initial(c: &mut impl Engine, t: &Trace<'_>) -> Self {
        let live = (0..N)
            .filter(|&v| c.members().contains(&t.p.tiers[v]))
            .collect::<Vec<_>>();
        let raw = live.iter().enumerate().fold(0, |bits, (i, &v)| {
            bits | (usize::from(t.tags[v] >> 31 != 0) << i)
        });
        let prices = c.start(&live, raw);
        Self {
            live,
            raw,
            path: vec![UNSET; prices.len()],
            prices,
        }
    }
    fn charge(&mut self, price: i32) {
        if price == 0 {
            return;
        }
        for v in &mut self.prices {
            if *v < INF {
                *v += price;
            }
        }
    }
    fn step(
        &mut self,
        c: &mut impl Engine,
        op: &Instruction,
        last: impl Fn(usize) -> bool,
        visits: &mut usize,
    ) -> Result<(), String> {
        let mut e = Event {
            birth: op.result != UNSET,
            fixed: op.fixed,
            ..Default::default()
        };
        for &v in &op.data {
            if v == UNSET {
                continue;
            }
            let j = self
                .live
                .binary_search(&v)
                .map_err(|_| "missing composed operand")?;
            e.reads |= 1 << j;
            if last(v) {
                e.deaths |= 1 << j;
            }
        }
        if e.reads == 0 && !e.birth && c.pressure_code() == 0 {
            self.charge(e.fixed);
            return Ok(());
        }
        let mut live = std::mem::take(&mut self.live);
        let mut deaths = e.deaths;
        while deaths != 0 {
            let j = deaths.ilog2() as usize;
            deaths ^= 1 << j;
            live.remove(j);
        }
        self.raw = next_masks(
            State {
                low: self.raw,
                both: 0,
            },
            e.deaths,
        )
        .low;
        if e.birth {
            self.raw |= usize::from(op.raw) << live.len();
            live.push(op.result);
        }
        let (next, mut links) = c.advance(e, &live, self.raw, &self.prices, visits)?;
        for entry in &mut links {
            if *entry != UNSET {
                *entry = *self.path.get(*entry).ok_or("lost composed path")?;
            }
        }
        self.prices = next;
        self.live = live;
        self.path = links;
        Ok(())
    }
    fn ordinary(
        &mut self,
        c: &mut impl Engine,
        t: &Trace<'_>,
        g: &Roots,
        i: usize,
        visits: &mut usize,
    ) -> Result<(), String> {
        let id = N + i;
        if g.root[id] != id {
            return Ok(());
        }
        let mut op = Instruction {
            result: if c.members().contains(&t.p.tiers[id]) {
                id
            } else {
                UNSET
            },
            fixed: 0,
            raw: t.tags[id] >> 31 != 0,
            data: [UNSET; 2],
        };
        for (k, v) in sources(t.p.ops[i]).enumerate() {
            let z = t.p.tiers[v];
            if c.members().contains(&z) {
                op.data[k] = g.root[v];
            } else {
                op.fixed += z as i32;
            }
        }
        self.step(c, &op, |v| g.end[v] == i + 1, visits)
    }
    fn normalize(&mut self, c: &impl Engine, t: &Trace<'_>) -> Result<(), String> {
        if self.live.windows(2).all(|s| s[0] < s[1]) {
            return Ok(());
        }
        let mut names = self.live.clone();
        names.sort_unstable();
        let rank = self
            .live
            .iter()
            .map(|v| names.binary_search(v).unwrap())
            .collect::<Vec<_>>();
        let remap = |mut mask: usize| {
            let mut out = 0;
            while mask != 0 {
                let j = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                out |= 1 << rank[j];
            }
            out
        };
        let mut prices = vec![INF; self.prices.len()];
        let mut path = vec![UNSET; self.prices.len()];
        for (i, &fee) in self.prices.iter().enumerate() {
            if fee == INF {
                continue;
            }
            let j = c
                .remap(names.len(), i, remap)
                .ok_or("invalid component permutation")?;
            prices[j] = fee;
            path[j] = self.path[i];
        }
        self.live = names;
        self.prices = prices;
        self.path = path;
        self.raw = remap(self.raw);
        if self
            .live
            .iter()
            .enumerate()
            .any(|(i, &v)| (self.raw & (1 << i) != 0) != (t.tags[v] >> 31 != 0))
        {
            return Err("component label mismatch".into());
        }
        Ok(())
    }
    fn merge(&mut self, other: &Self) -> Result<(), String> {
        if self.live != other.live || self.raw != other.raw {
            return Err("incompatible exit components".into());
        }
        for (i, price) in self.prices.iter_mut().enumerate() {
            if other.prices[i] <= *price {
                *price = other.prices[i];
                self.path[i] = other.path[i];
            }
        }
        Ok(())
    }
    fn settle(&self, c: &impl Engine, t: &Trace<'_>, g: &Roots) -> Result<(usize, usize), String> {
        let mut mask = 0;
        let mut fixed = 0;
        for &v in &t.p.outputs {
            let z = t.p.tiers[v];
            if c.members().contains(&z) {
                mask |= 1usize
                    << self
                        .live
                        .binary_search(&g.root[v])
                        .map_err(|_| "missing composed output")?;
            } else {
                fixed += z;
            }
        }
        if mask.count_ones() as usize != self.live.len() {
            return Err("unfinished paired components".into());
        }
        let (price, id) = self
            .prices
            .iter()
            .enumerate()
            .filter(|s| *s.1 != INF)
            .map(|(i, &v)| {
                (
                    v as usize + fixed + c.final_price(self.live.len(), i, mask),
                    i,
                )
            })
            .min()
            .ok_or("no composed schedule")?;
        Ok((price, self.path[id]))
    }
}

/// Keep a bijection between surviving local component names and the
/// original names expected by every later branch.
fn bind(map: &mut Vec<(usize, usize)>, v: usize, to: usize) -> bool {
    if let Some(&known) = map.iter().find(|&&(x, y)| x == v || y == to) {
        return known == (v, to);
    }
    map.push((v, to));
    true
}

impl Row {
    fn branch(
        &self,
        c: &mut impl Engine,
        t: &Trace<'_>,
        g: &Roots,
        p: &Patch,
        visits: &mut usize,
    ) -> Result<Option<Self>, String> {
        let (remap, exits) = bindings(t, p)?;
        let mut names = vec![];
        for &root in &self.live {
            if g.through[root]
                .iter()
                .any(|&v| t.live[v].0 <= p.lo && t.live[v].1 > p.hi)
            {
                names.push((root, root));
            }
        }
        let mut aliases = Vec::<usize>::with_capacity(p.ops.len());
        let mut raw = Vec::<bool>::with_capacity(p.ops.len());
        let mut stream = vec![];
        let mut ends = Vec::<(usize, usize)>::new();
        let mut fixed = 0i32;
        for (i, &(event, z)) in p.ops.iter().enumerate() {
            let mut input = [UNSET; 2];
            let mut raw_copy = false;
            for (k, v) in sources(event).enumerate() {
                let v = if (N + p.lo..N + p.hi).contains(&v) {
                    remap[v - (N + p.lo)]
                } else {
                    v
                };
                let (price, name, is_raw) = if v < START {
                    if v >= N + p.lo {
                        return Err("late source in composed window".into());
                    }
                    (t.p.tiers[v], g.root[v], t.tags[v] >> 31 != 0)
                } else {
                    let j = v - START;
                    if j >= i {
                        return Err("invalid composed dependency".into());
                    }
                    (p.ops[j].1, aliases[j], raw[j])
                };
                if c.members().contains(&price) {
                    input[k] = name;
                } else {
                    fixed += price as i32;
                }
                raw_copy = event.code == Code::Copy && is_raw;
            }
            raw.push(raw_copy);
            let paired = c.members().contains(&z);
            let alias = event.code == Code::Copy && paired && input[0] != UNSET;
            let name = if alias { input[0] } else { START + i };
            aliases.push(name);
            if exits[i] != UNSET && paired && !bind(&mut names, name, g.root[exits[i]]) {
                return Ok(None);
            }
            if alias {
                continue;
            }
            if !paired && input == [UNSET; 2] {
                continue;
            }
            for &x in &input {
                if x == UNSET {
                    continue;
                }
                if let Some(row) = ends.iter_mut().find(|e| e.0 == x) {
                    row.1 = stream.len();
                } else {
                    ends.push((x, stream.len()));
                }
            }
            stream.push(Instruction {
                data: input,
                fixed: 0,
                raw: raw_copy,
                result: if paired { name } else { UNSET },
            });
        }
        ends.retain(|(x, _)| !names.iter().any(|(v, _)| v == x));
        let mut row = self.clone();
        row.charge(fixed);
        for (j, op) in stream.iter().enumerate() {
            row.step(c, op, |v| ends.contains(&(v, j)), visits)?;
        }
        if row.live.len() != names.len() {
            return Ok(None);
        }
        for v in &mut row.live {
            let Some(&(_, name)) = names.iter().find(|&&(id, _)| id == *v) else {
                return Ok(None);
            };
            *v = name;
        }
        row.normalize(c, t)?;
        Ok(Some(row))
    }
}

/// Optimize the primary bill over the supplied component-compatible
/// alternatives and all copy schedules inside the selected tier pair.
/// The second result counts incompatible alternatives.
pub fn select(
    t: &Trace<'_>,
    tiers: [usize; 2],
    patches: &[&Patch],
    seed: u64,
) -> Result<(Allocation, usize), String> {
    let mut c = Catalog::new(tiers)?;
    select_using(&mut c, t, patches, seed)
}
pub(super) fn select_using(
    c: &mut impl Engine,
    t: &Trace<'_>,
    patches: &[&Patch],
    seed: u64,
) -> Result<(Allocation, usize), String> {
    let g = Roots::new(t, c.members());
    let mut row = Row::initial(c, t);
    let mut pending = (0..=t.p.ops.len()).map(|_| None::<Row>).collect::<Vec<_>>();
    let mut order = (0..patches.len()).collect::<Vec<_>>();
    order.sort_unstable_by_key(|&i| {
        (
            patches[i].lo,
            super::super::super::super::search::mix(seed ^ i as u64),
        )
    });
    let mut visits = 0;
    let mut cursor = 0;
    let mut rejected = 0;
    let mut history = vec![];
    for i in 0..=t.p.ops.len() {
        if let Some(q) = pending[i].take() {
            row.merge(&q)?;
        }
        if i == t.p.ops.len() {
            break;
        }
        while cursor < order.len() && patches[order[cursor]].lo == i {
            let id = order[cursor];
            cursor += 1;
            let p = patches[id];
            let Some(mut branch) = row.branch(c, t, &g, p, &mut visits)? else {
                rejected += 1;
                continue;
            };
            for (trace, &price) in branch.path.iter_mut().zip(&branch.prices) {
                if price == INF {
                    continue;
                }
                history.push((id, *trace));
                *trace = history.len() - 1;
            }
            if let Some(other) = pending[p.hi].as_mut() {
                other.merge(&branch)?;
            } else {
                pending[p.hi] = Some(branch);
            }
        }
        row.ordinary(c, t, &g, i, &mut visits)?;
    }
    if cursor != order.len() {
        return Err("invalid composed window".into());
    }
    let (cost, mut link) = row.settle(c, t, &g)?;
    let mut edits = vec![];
    while link != UNSET {
        let (id, prior) = history[link];
        edits.push(id);
        link = prior;
    }
    edits.reverse();
    Ok((
        Allocation {
            edits,
            cost,
            visits,
        },
        rejected,
    ))
}
