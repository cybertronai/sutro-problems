//! Retiming across a column boundary. A state records the set of old
//! instructions already issued and one tier per temporary value that
//! still has readers. Exterior paths optionally change the entrance and
//! exit tiers before scheduling. No arithmetic appointments are fixed.
use serde_json::{json, Value};
use std::collections::HashMap;
use sutro16::{Code, Op, Program};
mod cover;
#[cfg(feature = "repair")]
pub mod drift;
pub mod forest;
pub mod outside;
pub mod pack;
mod pool;
pub use pool::spans;
pub mod routing;
mod seed;
pub use seed::{rebuild_physical, rebuild_seed};
pub mod terms;
pub mod trees;
use cover::Pressure;
const N: usize = 512;

#[derive(Clone, Debug)]
pub struct Window {
    /// Inclusive value numbers in the unmodified program.
    pub first: usize,
    pub last: usize,
    pub remove: Vec<usize>,
    /// Split the raw source at a specific original read.
    pub birth: Option<[usize; 2]>,
    /// Promote one child (0 or 1) of a single-read addition to its parent.
    pub rotate: Option<[usize; 2]>,
    /// External reassignment of crossing values, in original numbering.
    pub outside: Vec<outside::Change>,
    pub readers: Option<routing::Readers>,
    /// Simultaneous changes to a second, distinct input symbol.
    pub second: Option<routing::Readers>,
    pub tree: Option<trees::Tree>,
    pub trade: Option<[usize; 2]>,
    pub forest: Option<forest::Forest>,
    pub pool: bool,
    pub carry: usize,
    /// Require each selected spanning term to be consumed in this interval.
    pub require_carry: bool,
}

#[derive(Clone, Copy, Debug)]
pub struct Limits {
    pub lag: usize,
    pub levels: usize,
    pub keep: usize,
    pub beam: usize,
    pub budget: i32,
    pub seed: u64,
}

impl Limits {
    fn validate(self) -> Result<(), String> {
        if self.lag > 63 || !(1..=15).contains(&self.levels) || !(-100..=100).contains(&self.budget)
        {
            return Err("select 0..63 lag, 1..15 levels and a budget within 100 points".into());
        }
        Ok(())
    }
}
impl Default for Limits {
    fn default() -> Self {
        Self {
            lag: 8,
            levels: 7,
            keep: 48,
            beam: 12000,
            budget: 0,
            seed: 0,
        }
    }
}
/// Renumber every reader, including the final output mapping.
fn remap(p: &mut Program, map: impl Fn(usize) -> usize) {
    for op in &mut p.ops {
        op.a = map(op.a);
        op.b = map(op.b);
    }
    for v in &mut p.outputs {
        *v = map(*v);
    }
}
struct Prepared {
    p: Program,
    origin: Vec<usize>,
    first: usize,
}
impl Prepared {
    fn rotate(&mut self, [original, side]: [usize; 2]) -> Result<(), String> {
        let err =
            "select an interior addition with a single local parent addition, and side 0 or 1";
        let local = self.origin.iter().position(|&x| x == original).ok_or(err)?;
        let first = self.first;
        let i = first + local;
        let op = self.p.ops[i - N];
        let (_, end, reads) = self.p.lives()[i];
        let j = end + N - 1;
        if side > 1 || op.code != Code::Add || reads != 1 || j >= first + self.origin.len() {
            return Err(err.into());
        }
        let parent = self.p.ops[j - N];
        if parent.code != Code::Add {
            return Err(err.into());
        }
        let sibling = if parent.a == i { parent.b } else { parent.a };
        let pair = [op.a, op.b];
        self.p.ops[i - N] = Op {
            code: Code::Add,
            a: pair[1 - side],
            b: sibling,
        };
        self.p.ops[j - N] = Op {
            code: Code::Add,
            a: i,
            b: pair[side],
        };
        // The new sibling may depend on other instructions between the
        // additions. Move the single-use sum past it without changing
        // the relative order of these intervening instructions.
        if sibling > i {
            self.p.ops[i - N..=sibling - N].rotate_left(1);
            self.p.tiers[i..=sibling].rotate_left(1);
            self.origin[local..=sibling - first].rotate_left(1);
            remap(&mut self.p, |u| {
                if u == i {
                    sibling
                } else {
                    u - usize::from(i < u && u <= sibling)
                }
            });
        }
        Ok(())
    }
}
impl Window {
    fn prepare(&self, old: &Program) -> Result<Prepared, String> {
        let Window {
            first,
            last,
            remove,
            birth,
            rotate,
            outside,
            readers,
            second,
            tree,
            trade,
            forest,
            pool: _,
            carry: _,
            require_carry: _,
        } = self;
        let (first, last) = (*first, *last);
        if first < N || last < first || last >= old.tiers.len() {
            return Err("select an inclusive interval of original value numbers".into());
        }
        let mut p = old.clone();
        for change in outside {
            change.apply(&mut p)?;
        }
        if !outside.is_empty()
            && p.score() as i32 - old.score() as i32 != outside.iter().map(|c| c.cost).sum::<i32>()
        {
            return Err("incorrect exterior price".into());
        }
        let tags = old.tags()?;
        let lives = old.lives();
        if let Some(t) = tree {
            if birth.is_some() || readers.is_some() || second.is_some() {
                return Err("select a tree or an individual supplier change".into());
            }
            t.apply(&mut p, &tags, &lives, self)?;
        }
        if let Some(plan) = forest {
            if trade.is_some()
                || rotate.is_some()
                || !outside.is_empty()
                || remove
                    .iter()
                    .any(|&v| tags.get(v).is_none_or(|t| t >> 31 == 0))
            {
                return Err(
                    "select one reduction forest with fixed external tiers and retained sum copies"
                        .into(),
                );
            }
            plan.apply(&mut p, old, self)?;
        }
        if trade.is_some() {
            if rotate.is_some() {
                return Err("select one term exchange or one rotation".into());
            }
            let changes = terms::replacements(&p, &tags, &lives, self)
                .ok_or("select two disjoint terms for one output with different local additions")?;
            for (id, op) in changes {
                p.ops[id - N] = op;
            }
        }
        let mut origin = (first..=last).collect::<Vec<_>>();
        let mut drops = remove.clone();
        drops.sort_unstable();
        drops.dedup();
        if drops.len() != remove.len() {
            return Err("duplicate removal".into());
        }
        for &id in drops.iter().rev() {
            if !(first..=last).contains(&id) || p.ops[id - N].code != Code::Copy {
                return Err("remove a copy inside the interval".into());
            }
            let source = p.ops[id - N].a;
            if tags[id] >> 31 == 0 {
                // A sum with one reader can be written at the outgoing
                // tier directly if the capacity is available early.
                if source < first || lives[source].2 != 1 {
                    return Err("the incoming sum needs one read and an internal definition".into());
                }
                p.tiers[source] = p.tiers[id];
            } else if lives[id].1 + N - 1 > last {
                return Err("cannot discard an exported input copy".into());
            }
            p.ops.remove(id - N);
            p.tiers.remove(id);
            origin.remove(id - first);
            remap(&mut p, |x| {
                if x == id {
                    source
                } else {
                    x - usize::from(x > id)
                }
            });
        }
        if let Some([donor, reader]) = *birth {
            if !(first..=last).contains(&reader)
                || donor >= reader
                || tags[donor] >> 31 == 0
                || drops.contains(&reader)
                || drops.contains(&donor)
                || lives[donor].1 + N - 1 > last
            {
                return Err("select a raw donor whose final readers are local".into());
            }
            let old = p.ops[reader - N - drops.partition_point(|&x| x < reader)];
            let id = reader - drops.partition_point(|&x| x < reader);
            let d = donor - drops.partition_point(|&x| x < donor);
            if old.a != d && old.b != d {
                return Err("the selected reader does not use this donor".into());
            }
            remap(&mut p, |v| v + usize::from(v >= id));
            for op in &mut p.ops[id - N..] {
                if op.a == d {
                    op.a = id;
                }
                if op.b == d {
                    op.b = id;
                }
            }
            p.ops.insert(
                id - N,
                Op {
                    code: Code::Copy,
                    a: d,
                    b: d,
                },
            );
            p.tiers.insert(id, p.tiers[d]);
            // Zero never identifies an instruction in the original IR.
            origin.insert(id - first, 0);
        }
        if !(1..=63).contains(&origin.len()) {
            return Err("the adjusted interval must contain 1 to 63 instructions".into());
        }
        let mut prepared = Prepared { p, origin, first };
        if tree.is_some() || trade.is_some() || forest.is_some() {
            prepared.sort_dependencies()?
        }
        let mut previous = None;
        for plan in readers.iter().chain(second) {
            let symbol = *tags.get(plan.source).ok_or("invalid reader source")?;
            if birth.is_some()
                || previous == Some(symbol)
                || drops.iter().any(|&v| tags[v] == symbol)
            {
                return Err("choose different symbols for copy edits and reader sets".into());
            }
            previous = Some(symbol);
            plan.apply(&mut prepared, &tags, &lives)?;
            if prepared.origin.len() > 63 {
                return Err("a new capture needs one of the 63 slots".into());
            }
        }
        if let Some(pair) = *rotate {
            prepared.rotate(pair)?;
        }
        prepared.p.tags()?;
        Ok(prepared)
    }
}

#[derive(Clone, Copy, Default)]
struct Operand {
    /// Empty for a persistent input. Otherwise the bit of the last
    /// outstanding use permits immediate reuse of the slot.
    users: u64,
    fixed: usize,
    id: usize,
}
#[derive(Clone, Default)]
struct Node {
    dependency: u64,
    users: u64,
    operands: [Operand; 2],
    fixed: usize,
    weight: i32,
}
struct Graph {
    nodes: Vec<Node>,
    free: [u8; 32],
    base: i32,
    pressure: Pressure,
}
impl Prepared {
    fn graph(&self, lag: usize) -> Result<Graph, String> {
        let p = &self.p;
        let n = self.origin.len();
        let start = self.first - N;
        let end = start + n;
        let lives = p.lives();
        let mut free = std::array::from_fn(|z| (2 * z).saturating_sub(1) as u8);
        let mut nodes = vec![Node::default(); n];
        let mut reads = vec![0u64; p.tiers.len()];
        for (v, &(a, b, _)) in lives.iter().enumerate() {
            let z = p.tiers[v];
            if !(1..32).contains(&z) {
                return Err("tier outside 1..31".into());
            }
            if a <= start && start < b {
                free[z] = free[z].checked_sub(1).ok_or("infeasible entrance")?;
            }
        }
        for (j, op) in p.ops[start..end].iter().enumerate() {
            reads[op.a] |= 1 << j;
            if op.code != Code::Copy {
                reads[op.b] |= 1 << j;
            }
        }
        let mut base = p.score() as i32;
        for (j, op) in p.ops[start..end].iter().enumerate() {
            let v = self.first + j;
            let z = p.tiers[v];
            let node = &mut nodes[j];
            node.users = reads[v];
            if lives[v].1 > end {
                node.fixed = z;
            } else {
                node.weight = lives[v].2 as i32;
                if node.users == 0 {
                    return Err("dead internal value".into());
                }
                base -= (z as i32 - 1) * node.weight;
            }
            for (k, u) in [op.a, op.b].into_iter().enumerate() {
                if k == 1 && op.code == Code::Copy {
                    break;
                }
                if u >= self.first {
                    node.dependency |= 1 << (u - self.first);
                }
                node.operands[k] = Operand {
                    users: if lives[u].1 > end { 0 } else { reads[u] },
                    fixed: if u < self.first || lives[u].1 > end {
                        p.tiers[u]
                    } else {
                        0
                    },
                    id: u.saturating_sub(self.first),
                };
            }
        }
        let pressure = Pressure::new(&nodes, &lives, &reads, &p.tiers, start, end, lag);
        Ok(Graph {
            nodes,
            free,
            base,
            pressure,
        })
    }

    fn emit(&self, steps: &[Back]) -> Result<Program, String> {
        let mut q = self.p.clone();
        let mut map = (0..q.tiers.len()).collect::<Vec<_>>();
        for (j, step) in steps.iter().enumerate() {
            let v = self.first + step.id as usize;
            let dst = self.first + j;
            q.ops[dst - N] = self.p.ops[v - N];
            q.tiers[dst] = step.tier as usize;
            map[v] = dst;
        }
        remap(&mut q, |v| map[v]);
        q.addresses()?;
        q.verify()?;
        Ok(q)
    }
}

/// Four bits per temporary tier. Escaping values have no label here.
#[derive(Clone, Copy, Debug, Hash, Default, PartialEq, Eq, PartialOrd, Ord)]
struct Labels([u64; 4]);
impl Labels {
    fn get(self, v: usize) -> usize {
        ((self.0[v / 16] >> (4 * (v % 16))) & 15) as usize
    }
    fn set(&mut self, v: usize, tier: usize) {
        let s = 4 * (v % 16);
        let word = &mut self.0[v / 16];
        *word = (*word & !(15 << s)) | ((tier as u64) << s);
    }
    fn tie(self, seed: u64) -> u64 {
        let [a, b, c, d] = self.0;
        mix(a ^ b.rotate_left(13) ^ c.rotate_left(27) ^ d.rotate_left(49) ^ seed)
    }
}
fn mix(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}
#[derive(Clone, Copy, Default)]
struct Back {
    previous: usize,
    id: u8,
    tier: u8,
}
#[derive(Clone, Copy, Default)]
struct State {
    labels: Labels,
    free: [u8; 32],
    one: u64,
    cost: i32,
    bonus: u32,
    remaining: i32,
    back: Back,
}
impl State {
    fn priority(self, seed: u64) -> (i32, u32, u64, Labels) {
        (
            self.cost + self.remaining,
            !self.bonus,
            self.labels.tie(seed),
            self.labels,
        )
    }
    fn read(&mut self, a: Operand, left: u64) {
        if a.users == 0 || a.users & left != 0 {
            return;
        }
        let z = if a.fixed > 0 {
            a.fixed
        } else {
            let z = self.labels.get(a.id);
            self.labels.set(a.id, 0);
            if z == 1 {
                self.one = 0;
            }
            z
        };
        debug_assert_ne!(z, 0);
        self.free[z] += 1;
    }
}
#[derive(Default)]
struct Group {
    done: u64,
    entries: Vec<State>,
    index: HashMap<Labels, usize>,
}
impl Group {
    fn insert(&mut self, s: State) {
        let id = *self.index.entry(s.labels).or_insert(self.entries.len());
        if id == self.entries.len() {
            self.entries.push(s);
        } else if (self.entries[id].cost, !self.entries[id].bonus) > (s.cost, !s.bonus) {
            self.entries[id] = s;
        }
    }
    fn trim(&mut self, limit: usize, seed: u64) -> usize {
        let n = self.entries.len();
        if limit > 0 && n > limit {
            self.entries
                .select_nth_unstable_by_key(limit, |s| s.priority(seed ^ self.done));
            self.entries.truncate(limit);
            n - limit
        } else {
            0
        }
    }
}
#[derive(Default)]
struct Stats {
    trials: usize,
    priced: usize,
    combined: usize,
    clipped: usize,
    lagged: usize,
    peak: usize,
    masks: usize,
    floor: i32,
    progress: usize,
}
impl Graph {
    fn solve(&mut self, max: i32, c: Limits, s: &mut Stats) -> Option<Vec<Back>> {
        let n = self.nodes.len();
        let all = (1u64 << n) - 1;
        s.floor = self.base + self.pressure.lower(all, 0);
        if s.floor > max {
            return None;
        }
        let mut layer = vec![Group {
            entries: vec![State {
                free: self.free,
                cost: self.base,
                ..Default::default()
            }],
            ..Default::default()
        }];
        let mut history = Vec::new();
        for t in 0..n {
            // A nonzero seed breaks equal-cost ties in favor of moving
            // operations. This is a secondary objective only.
            let bonus = if c.seed == 0 {
                [0; 64]
            } else {
                std::array::from_fn(|j| {
                    if t == j {
                        0
                    } else {
                        1 + mix(c.seed ^ ((t * 64 + j) as u64)) as u16 as u32
                    }
                })
            };
            let mut ids = HashMap::<u64, usize>::new();
            let mut next = Vec::<Group>::new();
            let mut offset = 0;
            for g in &layer {
                let todo = all ^ g.done;
                let prefix = todo.trailing_zeros() as usize;
                let until = (prefix + c.lag + 1).min(n);
                let mut options = todo;
                while options != 0 {
                    let j = options.trailing_zeros() as usize;
                    options &= options - 1;
                    let node = &self.nodes[j];
                    if node.dependency & todo != 0 {
                        continue;
                    }
                    if j >= until {
                        s.lagged += 1;
                        continue;
                    }
                    let done = g.done | (1 << j);
                    let left = all ^ done;
                    let slot = *ids.entry(done).or_insert_with(|| {
                        next.push(Group {
                            done,
                            ..Default::default()
                        });
                        next.len() - 1
                    });
                    let dest = &mut next[slot];
                    let (lo, hi) = if node.fixed > 0 {
                        (node.fixed, node.fixed)
                    } else {
                        (1, c.levels)
                    };
                    for (i, &mutant) in g.entries.iter().enumerate() {
                        let mut base = mutant;
                        for input in node.operands {
                            base.read(input, left);
                        }
                        for z in lo..=hi {
                            if base.free[z] == 0 {
                                continue;
                            }
                            s.trials += 1;
                            let cost = base.cost + (z as i32 - 1) * node.weight;
                            if cost > max {
                                break;
                            }
                            let mut a = base;
                            if node.fixed == 0 {
                                a.labels.set(j, z);
                                if z == 1 {
                                    a.one = 1 << j;
                                }
                            }
                            let remaining = self.pressure.lower(left, a.one);
                            if cost + remaining > max {
                                s.priced += 1;
                                continue;
                            }
                            a.remaining = remaining;
                            a.cost = cost;
                            a.bonus += bonus[j];
                            a.free[z] -= 1;
                            a.back = Back {
                                previous: offset + i,
                                id: j as u8,
                                tier: z as u8,
                            };
                            dest.insert(a);
                            s.combined += 1;
                        }
                    }
                }
                offset += g.entries.len();
            }
            next.retain(|g| !g.entries.is_empty());
            if next.is_empty() {
                return None;
            }
            let salt = mix(c.seed ^ t as u64);
            let count = next.iter().map(|g| g.entries.len()).sum::<usize>();
            s.peak = s.peak.max(count);
            s.masks = s.masks.max(next.len());
            let mut count = 0;
            for g in &mut next {
                s.clipped += g.trim(c.keep, salt);
                count += g.entries.len();
            }
            if c.beam > 0 && count > c.beam {
                let mut rank = next
                    .iter()
                    .flat_map(|g| {
                        g.entries
                            .iter()
                            .map(move |q| (q.priority(salt ^ g.done), g.done))
                    })
                    .collect::<Vec<_>>();
                let threshold = *rank.select_nth_unstable(c.beam).1;
                for g in &mut next {
                    g.entries
                        .retain(|q| (q.priority(salt ^ g.done), g.done) < threshold);
                }
                next.retain(|g| !g.entries.is_empty());
                s.clipped += count - c.beam;
            }
            history.push(
                next.iter()
                    .flat_map(|g| g.entries.iter().map(|q| q.back))
                    .collect::<Vec<_>>(),
            );
            for g in &mut next {
                g.index = HashMap::new();
            }
            layer = next;
            s.progress = t + 1;
        }
        let mut i = layer
            .first()?
            .entries
            .iter()
            .enumerate()
            .min_by_key(|(_, q)| q.cost)?
            .0;
        let mut steps = Vec::new();
        for row in history.iter().rev() {
            let step = row[i];
            i = step.previous;
            steps.push(step);
        }
        steps.reverse();
        Some(steps)
    }
}

pub fn search(base: &Program, w: &Window, c: Limits) -> Result<(Option<Program>, Value), String> {
    let (result, report) = schedule(base, w, c)?;
    Ok((result.map(|s| s.p), report))
}

fn stats_report(w: &Window, p: &Prepared, s: &Stats) -> Value {
    let mut report = json!({"window":[w.first,w.last],"drop":w.remove,"birth":w.birth,"rotate":w.rotate,
        "floor":s.floor,"actions":p.origin.len(),"layers":s.progress,"peak":s.peak,"groups":s.masks,
        "trials":s.trials,"priced":s.priced,"insertions":s.combined,"discarded":s.clipped,"lagged":s.lagged});
    if let Some(a) = &w.readers {
        report["readers"] = json!([a.source, a.other, &a.products]);
    }
    if let Some(pair) = &w.trade {
        report["trade"] = json!(pair);
    }
    if let Some(f) = &w.forest {
        report["forest"] = json!({"joins": f.joins, "exits": f.exits});
    }
    if let Some(t) = &w.tree {
        report["tree"] = json!(t.arcs);
    }
    if let Some(a) = &w.second {
        report["second"] = json!([a.source, a.other, &a.products]);
    }
    if !w.outside.is_empty() {
        report["outside"] = json!(w
            .outside
            .iter()
            .map(|c| (&c.pair, c.cost, &c.flips))
            .collect::<Vec<_>>());
    }
    report
}

fn schedule(base: &Program, w: &Window, c: Limits) -> Result<(Option<Prepared>, Value), String> {
    c.validate()?;
    if w.carry > 16 || w.carry > 0 && !w.pool || w.carry == 0 && w.require_carry {
        return Err("select at most 16 spanning terms with pooled outputs".into());
    }
    let p = w.prepare(base)?;
    if w.pool {
        return pool::schedule(base, w, c, p);
    }
    let mut g = p.graph(c.lag)?;
    let max = base.score() as i32 + c.budget;
    let mut s = Stats::default();
    let result = g.solve(max, c, &mut s);
    let mut report = stats_report(w, &p, &s);
    if let Some(steps) = result {
        let q = p.emit(&steps)?;
        let score = q.score() as i32;
        let billed = g.base
            + steps
                .iter()
                .map(|b| (b.tier as i32 - 1) * g.nodes[b.id as usize].weight)
                .sum::<i32>();
        if score != billed || score > max {
            return Err("incorrect strip price".into());
        }
        let mut order = Vec::new();
        let mut tiers = Vec::new();
        for (i, b) in steps.iter().enumerate() {
            let j = b.id as usize;
            let v = p.origin[j];
            if i != j {
                order.push([w.first + i, v]);
            }
            let old = if v == 0 { 0 } else { base.tiers[v] };
            if old != b.tier as usize {
                tiers.push([v, old, b.tier as usize]);
            }
        }
        report["order"] = json!(order);
        report["tiers"] = json!(tiers);
        report["score"] = json!(score);
        let origin = steps.iter().map(|b| p.origin[b.id as usize]).collect();
        return Ok((
            Some(Prepared {
                p: q,
                origin,
                first: p.first,
            }),
            report,
        ));
    }
    Ok((None, report))
}

#[cfg(test)]
mod tests;
