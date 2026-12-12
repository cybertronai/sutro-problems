//! A paired operand schedule represented by the two logical values present
//! in each price tier. Extra copies of one value in the same tier are
//! interchangeable. After reading, any carrier may be retired without cost.
//! Minimize the joint cost of independent whole-dot swaps and operand
//! routes within the selected copy opportunities and tier budgets.
use crate::{
    phase::Axis,
    surface::{Catalog, Prefix},
};
use serde_json::{json, Value};
use std::collections::{BTreeSet, HashMap};
use std::time::Instant;
use sutro16::{Code, Op, Program};
use sutro_copy_search::{Cell, Room};
const N: usize = 512;
const EMPTY: usize = usize::MAX;
const INF: i32 = 1 << 20;
const EVEN: u64 = u64::MAX / 3;
const SIZE: usize = 1 << 16;
#[derive(Clone, Copy, Debug, Default)]
pub struct Settings {
    pub slots: usize,
    pub extra: usize,
    pub control: bool,
}
#[derive(Clone, Copy, Debug)]
struct Port {
    dst: usize,
    side: usize,
    other: Option<usize>,
}
pub struct Trace {
    pub p: Program,
    ports: Vec<Vec<Port>>,
    cells: Vec<Vec<(Cell, usize)>>,
    pub(crate) room: Room,
}
impl Trace {
    pub fn new(p: Program) -> Result<Self, String> {
        let tags = p.tags()?;
        let mut ports = vec![vec![]; N];
        let mut cells = vec![vec![]; N];
        let k = p.tiers.iter().copied().max().unwrap();
        if k >= 31 {
            return Err("unsupported tier count".into());
        }
        let mut room = Room::new(k, p.ops.len() + 1);
        for (v, (a, b, reads)) in p.lives().into_iter().enumerate() {
            if reads == 0 {
                return Err("unused operand".into());
            }
            let cell = Cell {
                a,
                b,
                z: p.tiers[v],
            };
            room.change(cell, false);
            if tags[v] >> 31 == 1 {
                cells[tags[v] as usize & 511].push((cell, reads))
            }
        }
        for (i, op) in p.ops.iter().enumerate() {
            if op.code == Code::Add || (op.code == Code::Copy && tags[op.a] >> 31 == 0) {
                continue;
            }
            let dst = i + N;
            for side in 0..=usize::from(op.code == Code::Mul) {
                let tag = tags[[op.a, op.b][side]];
                if tag >> 31 == 0 {
                    return Err("multiply expects two input tags".into());
                }
                let raw = tag as usize & 511;
                let g = (tags[dst] >> 16) as usize;
                let other =
                    (op.code == Code::Mul).then_some(if raw < 256 { g % 16 } else { g / 16 });
                ports[raw].push(Port { dst, side, other })
            }
        }
        Ok(Self {
            p,
            ports,
            cells,
            room,
        })
    }
}
#[derive(Clone, Copy)]
struct Tick {
    port: Port,
    owner: usize,
    // At most one of each logical value is needed in a given tier.
    // one and two contain two bits per tier for each capacity threshold.
    one: u64,
    two: u64,
    open: usize,
    seen: usize,
}
#[derive(Clone, Copy, Default)]
struct State {
    live: u64,
    mask: usize,
    cost: i32,
    source: usize,
    target: usize,
}
#[derive(Clone, Copy)]
enum Shape {
    Free,
    Fixed(usize),
    Collapse([usize; 2]),
}
pub(crate) struct Block {
    raw: [usize; 2],
    roots: [usize; 2],
    ticks: Vec<Tick>,
    original: i32,
}
impl Block {
    pub(crate) fn new(f: &Trace, axis: Axis, pair: [usize; 2], k: usize, cfg: Settings) -> Self {
        Self::with_cuts(f, axis, pair, k, cfg, false, &[])
    }
    pub(crate) fn for_grid(
        f: &Trace,
        axis: Axis,
        pair: [usize; 2],
        k: usize,
        cfg: Settings,
    ) -> Self {
        Self::with_cuts(f, axis, pair, k, cfg, true, &[])
    }
    pub(crate) fn with_cuts(
        f: &Trace,
        axis: Axis,
        pair: [usize; 2],
        k: usize,
        cfg: Settings,
        inclusive: bool,
        more: &[usize],
    ) -> Self {
        Self::inputs(f, pair.map(|r| axis.input(r, k)), cfg, inclusive, more)
    }
    pub(crate) fn inputs(
        f: &Trace,
        raw: [usize; 2],
        cfg: Settings,
        inclusive: bool,
        more: &[usize],
    ) -> Self {
        let roots = raw.map(|v| f.p.tiers[v]);
        let mut ordered = Vec::new();
        let mut original = 0;
        for (i, &v) in raw.iter().enumerate() {
            ordered.extend(f.ports[v].iter().map(|&p| (p, i)));
            original += f.cells[v]
                .iter()
                .map(|(c, r)| (c.z * r) as i32)
                .sum::<i32>()
        }
        if cfg.slots > 0 || !more.is_empty() {
            let end = ordered.iter().map(|(p, _)| p.dst).max().unwrap();
            let mut inserted = BTreeSet::new();
            inserted.extend(more.iter().copied().filter(|&v| v <= end));
            for &(p, _) in &ordered {
                if cfg.slots > 0 {
                    inserted.insert(p.dst);
                }
                if cfg.slots >= 2 && p.dst < end {
                    inserted.insert(p.dst + 1);
                }
            }
            ordered.extend(inserted.into_iter().map(|dst| {
                (
                    Port {
                        dst,
                        side: 2,
                        other: None,
                    },
                    0,
                )
            }));
        }
        ordered.sort_unstable_by_key(|s| (s.0.dst, s.0.side != 2));
        let mut ticks = Vec::new();
        let mut open = 0;
        let mut seen = 0;
        for (i, &(port, owner)) in ordered.iter().enumerate() {
            let time = |p: Port| p.dst - N + usize::from(p.side != 2);
            let a = time(port);
            let b = ordered
                .get(i + 1)
                .map_or(f.room.n, |q| {
                    time(q.0) + usize::from(inclusive && q.0.side == 2)
                })
                .max(a + 1);
            let mut one = 0;
            let mut two = 0;
            for &v in &raw {
                for &(c, _) in &f.cells[v] {
                    if c.a <= a && a < c.b {
                        let bit = 3u64 << (2 * c.z);
                        two |= bit & one;
                        one |= bit;
                    }
                }
            }
            if i + 1 < ordered.len() {
                for z in 1..=cfg.extra.min(f.room.k) {
                    let bit = 3u64 << (2 * z);
                    let space = f.room.minimum(z, a, b, 2);
                    if space > 0 {
                        two |= bit & one;
                        one |= bit
                    }
                    if space > 1 {
                        two |= bit
                    }
                }
            }
            let bit = port.other.map_or(0, |j| 1usize << j);
            ticks.push(Tick {
                port,
                owner,
                one,
                two,
                open,
                seen,
            });
            open ^= bit;
            seen |= bit;
        }
        Self {
            raw,
            roots,
            ticks,
            original,
        }
    }
    /// For an individual contraction label, retain all affordable masks.
    /// The other half have the same prices by exchanging the two raw names.
    pub(crate) fn prices(&self, margin: i32) -> (Vec<(u16, i32)>, usize, usize) {
        let w = Walk::new(self, Shape::Free);
        let limit = self.original + margin;
        let close = |e: &Tick| e.port.other.map_or(0, |j| (e.open as u16) & (1u16 << j));
        let mut catalog = Catalog::new(self.ticks.iter().map(close));
        let mut current = (0..2)
            .map(|h| Prefix::new(self.start(h)))
            .collect::<Vec<_>>();
        let mut forward = 0;
        for (i, e) in self.ticks.iter().enumerate() {
            forward += current.len();
            let closed = close(e);
            for &st in &current {
                w.options(i, st.live, st.mask as usize, |s| {
                    let cost = st.cost + s.cost;
                    if cost + w.min(i + 1, s.live, s.mask) > limit {
                        return;
                    }
                    catalog.add(st, s.live, s.mask as u16, cost, closed)
                });
            }
            catalog.advance(&mut current);
        }
        let entries = catalog.prices(current, self.original);
        let suffix = w.memo.borrow().iter().map(|h| h.len()).sum();
        (entries, suffix, forward)
    }
    pub(crate) fn assign(&self, mask: u16, edits: &mut Edits) -> Result<i32, String> {
        Ok(self.route(mask as usize, None, edits)? - self.original)
    }
    fn start(&self, flip: usize) -> u64 {
        (1 << (2 * self.roots[flip])) | (2 << (2 * self.roots[flip ^ 1]))
    }
    fn route(
        &self,
        mask: usize,
        collapse: Option<[usize; 2]>,
        edits: &mut Edits,
    ) -> Result<i32, String> {
        let mut w = Walk::new(self, Shape::Fixed(mask));
        w.collapse = collapse;
        let (flip, cost) = w.roots();
        if cost >= INF {
            return Err("requested mask infeasible".into());
        }
        let mut live = self.start(flip);
        let mut slots = [EMPTY; 64];
        for i in 0..2 {
            let z = self.roots[i ^ flip];
            slots[2 * z + i] = self.raw[i];
            edits.q.tiers[self.raw[i]] = z;
        }
        for (i, e) in self.ticks.iter().enumerate() {
            let goal = w.min(i, live, mask);
            let mut found = None;
            w.options(i, live, mask, |s| {
                if found.is_none() && s.cost + w.min(i + 1, s.live, mask) == goal {
                    found = Some(s)
                }
            });
            let action = found.ok_or("lost optimal path")?;
            live = action.live;
            let v = e.port.dst;
            if action.source == 0 {
                if e.port.side != 2 {
                    edits.drop[v] = true
                }
                continue;
            }
            let src = slots[action.source];
            if src == EMPTY {
                return Err("unavailable source slot".into());
            }
            if e.port.side == 2 {
                slots[action.target] = edits.q.tiers.len() + edits.inserted.len();
                edits.inserted.push((
                    v,
                    Op {
                        code: Code::Copy,
                        a: src,
                        b: src,
                    },
                    action.target / 2,
                ));
                continue;
            }
            let op = &mut edits.q.ops[v - N];
            if e.port.other.is_some() {
                if e.port.side == 0 {
                    op.a = src
                } else {
                    op.b = src
                }
            } else {
                op.a = src;
                op.b = src;
                edits.q.tiers[v] = action.target / 2;
                slots[action.target] = v;
            }
        }
        Ok(cost)
    }
}
pub(crate) struct Edits {
    pub(crate) q: Program,
    pub(crate) drop: Vec<bool>,
    pub(crate) inserted: Vec<(usize, Op, usize)>,
}
impl Edits {
    pub(crate) fn new(p: &Program) -> Self {
        Self {
            q: p.clone(),
            drop: vec![false; p.tiers.len()],
            inserted: vec![],
        }
    }
    pub(crate) fn build(self) -> Result<Program, String> {
        let mut q = Program {
            ops: vec![],
            tiers: self.q.tiers[..N].to_vec(),
            outputs: vec![],
        };
        let mut ids = vec![EMPTY; self.q.tiers.len() + self.inserted.len()];
        let mut queue = self.inserted.into_iter().enumerate().collect::<Vec<_>>();
        queue.sort_unstable_by_key(|&(i, (dst, _, _))| (dst, i));
        let mut index = 0;
        for (i, v) in ids[..N].iter_mut().enumerate() {
            *v = i
        }
        for v in N..=self.q.tiers.len() {
            while index < queue.len() && queue[index].1 .0 == v {
                let (j, (_, mut capture, z)) = queue[index];
                capture.a = ids[capture.a];
                capture.b = ids[capture.b];
                if capture.a == EMPTY || capture.b == EMPTY {
                    return Err("inserted operation reads a dead operand".into());
                }
                ids[self.q.tiers.len() + j] = q.tiers.len();
                q.ops.push(capture);
                q.tiers.push(z);
                index += 1;
            }
            if v == self.q.tiers.len() {
                break;
            }
            if self.drop[v] {
                continue;
            }
            let mut op = self.q.ops[v - N];
            op.a = ids[op.a];
            op.b = ids[op.b];
            if op.a == EMPTY || op.b == EMPTY {
                return Err("removed a live capture".into());
            }
            ids[v] = q.tiers.len();
            q.ops.push(op);
            q.tiers.push(self.q.tiers[v]);
        }
        if index != queue.len() {
            return Err("operation inserted outside trace".into());
        }
        q.outputs = self.q.outputs.into_iter().map(|v| ids[v]).collect();
        Ok(q)
    }
}
#[inline]
fn cheapest(live: u64, role: usize) -> usize {
    (live & (EVEN << role)).trailing_zeros() as usize
}
/// Keep both aliases when space allows. Retaining an unused alias is
/// free, and a later write can still displace it. At each saturated tier
/// containing both values, enumerate which one remains addressable.
#[inline]
fn emit(
    e: Tick,
    live: u64,
    mask: usize,
    source: usize,
    target: usize,
    out: &mut impl FnMut(State),
) {
    let kept = live & e.one;
    let both = kept & (kept >> 1) & EVEN & !e.two;
    let mut drop = both;
    loop {
        let next = kept & !drop & !((both ^ drop) << 1);
        if target == 0 || next >> target & 1 == 1 {
            out(State {
                live: next,
                mask,
                cost: (source / 2) as i32,
                source,
                target,
            })
        }
        if drop == 0 {
            break;
        }
        drop = (drop - 1) & both;
    }
}
type Memo = HashMap<(u64, usize), i32>;
struct Walk<'a> {
    block: &'a Block,
    memo: std::cell::RefCell<Vec<Memo>>,
    shape: Shape,
    collapse: Option<[usize; 2]>,
}
impl<'a> Walk<'a> {
    fn new(block: &'a Block, shape: Shape) -> Self {
        let memo =
            std::cell::RefCell::new((0..block.ticks.len()).map(|_| HashMap::new()).collect());
        Self {
            block,
            memo,
            shape,
            collapse: if let Shape::Collapse(p) = shape {
                Some(p)
            } else {
                None
            },
        }
    }
    fn options(&self, i: usize, live: u64, mask: usize, mut out: impl FnMut(State)) {
        let e = self.block.ticks[i];
        if let Some(j) = e.port.other {
            let mut fixed = if let Shape::Fixed(x) = self.shape {
                Some(x >> j & 1)
            } else if e.open >> j & 1 == 1 {
                Some(mask >> j & 1)
            } else {
                None
            };
            let mut owner = e.owner;
            if let Some([a, b]) = self.collapse {
                if j == a || j == b {
                    owner = usize::from(j == b);
                    fixed = Some(0)
                }
            } else if j == 15 && !matches!(self.shape, Shape::Fixed(_)) {
                fixed = Some(0)
            }
            for h in 0..2 {
                if fixed.is_some_and(|x| x != h) {
                    continue;
                }
                let src = cheapest(live, owner ^ h);
                if src < 64 {
                    emit(e, live, mask | (h << j), src, 0, &mut out)
                }
            }
        } else {
            emit(e, live, mask, 0, 0, &mut out);
            let mut targets = e.one & !live;
            while targets != 0 {
                let target = targets.trailing_zeros() as usize;
                let src = cheapest(live, target & 1);
                if src < 64 {
                    emit(e, live | (1 << target), mask, src, target, &mut out)
                }
                targets &= targets - 1
            }
        }
    }
    /// Only partially visited product pairs constrain the future. Bits
    /// for completed lines can be forgotten when evaluating a suffix.
    fn min(&self, i: usize, live: u64, mask: usize) -> i32 {
        if i == self.block.ticks.len() {
            return 0;
        }
        let mask = mask & self.block.ticks[i].open;
        if let Some(&v) = self.memo.borrow()[i].get(&(live, mask)) {
            return v;
        }
        let mut best = INF;
        self.options(i, live, mask, |s| {
            best = best.min(s.cost + self.min(i + 1, s.live, s.mask))
        });
        self.memo.borrow_mut()[i].insert((live, mask), best);
        best
    }
    fn roots(&self) -> (usize, i32) {
        (0..2)
            .map(|h| (h, self.min(0, self.block.start(h), 0)))
            .min_by_key(|s| s.1)
            .unwrap()
    }
    /// Revisit the surviving prefixes with full masks, using the exact
    /// suffix price to eliminate branches over budget. The marks table
    /// rejects partial choices inconsistent with earlier values of k.
    fn extract(&self, candidates: &[usize], limit: i32, prices: &mut [i32], counts: &mut Counts) {
        let mut current = (0..2)
            .map(|h| State {
                live: self.block.start(h),
                ..State::default()
            })
            .collect::<Vec<_>>();
        let mut next = Vec::<State>::new();
        let mut processed = HashMap::new();
        let mut marks = vec![0u8; SIZE];
        let subset = !candidates.is_empty() && candidates.len() < SIZE;
        let mut norm = 0;
        for (i, e) in self.block.ticks.iter().enumerate() {
            let seen = e.seen | e.port.other.map_or(0, |j| 1usize << j);
            if subset && seen != e.seen {
                norm += 1;
                for &m in candidates {
                    marks[m & seen] = norm
                }
            }
            processed.clear();
            next.clear();
            counts.forward += current.len();
            for st in &current {
                self.options(i, st.live, st.mask, |mut s| {
                    if subset && marks[s.mask] != norm {
                        return;
                    }
                    s.cost += st.cost;
                    if s.cost + self.min(i + 1, s.live, s.mask) > limit {
                        return;
                    }
                    let id = *processed.entry((s.live, s.mask)).or_insert(next.len());
                    if id == next.len() {
                        next.push(s)
                    } else if s.cost < next[id].cost {
                        next[id] = s
                    }
                })
            }
            if next.is_empty() {
                return;
            }
            std::mem::swap(&mut current, &mut next)
        }
        for s in current {
            prices[s.mask] = prices[s.mask].min(s.cost)
        }
    }
}
#[derive(Default)]
struct Counts {
    suffix: usize,
    forward: usize,
    negative: usize,
    lower: i32,
}
struct Family {
    blocks: Vec<Block>,
    axis: Axis,
    pair: [usize; 2],
}
impl Family {
    fn new(f: &Trace, axis: Axis, pair: [usize; 2], cfg: Settings) -> Self {
        let blocks = (0..16).map(|k| Block::new(f, axis, pair, k, cfg)).collect();
        Self { blocks, axis, pair }
    }
    /// If k alone costs more than its optimum plus all remaining slack,
    /// its mask cannot occur in a within-budget global solution.
    fn evaluate(&self, collapse: Option<[usize; 2]>, counts: &mut Counts, budget: i32) -> Vec<i32> {
        let mut priced = Vec::new();
        let mut lower = 0;
        for b in &self.blocks {
            let w = Walk::new(b, collapse.map_or(Shape::Free, Shape::Collapse));
            let low = w.roots().1;
            let d = low - b.original;
            counts.suffix += w.memo.borrow().iter().map(|t| t.len()).sum::<usize>();
            counts.lower += d;
            counts.negative += usize::from(d < 0);
            lower += d;
            priced.push((w, low));
        }
        let mut total = vec![INF; SIZE];
        if lower > budget {
            return total;
        }
        let mut candidates = (0..SIZE).collect::<Vec<_>>();
        let mut excess = vec![0; SIZE];
        let slack = budget - lower;
        for (w, low) in priced {
            let mut local = vec![INF; SIZE];
            w.extract(&candidates, low + slack, &mut local, counts);
            candidates.retain(|&i| {
                excess[i] += local[i] - low;
                excess[i] <= slack
            });
            if candidates.is_empty() {
                return total;
            }
        }
        for i in candidates {
            total[i] = excess[i] + lower
        }
        total
    }
    fn apply(
        &self,
        mask: usize,
        collapse: Option<[usize; 2]>,
        edits: &mut Edits,
        permutation: &mut [usize],
    ) -> Result<i32, String> {
        let mut score = 0;
        for b in &self.blocks {
            score += b.route(mask, collapse, edits)? - b.original
        }
        for j in 0..16 {
            for (i, &role) in self.pair.iter().enumerate() {
                let old = self.axis.out(role, j);
                let mut h = i ^ (mask >> j & 1);
                if let Some([a, b]) = collapse {
                    if j == a || j == b {
                        h = usize::from(j == b)
                    }
                }
                let other = if self.axis == Axis::Row {
                    permutation[old] % 16
                } else {
                    permutation[old] / 16
                };
                permutation[old] = self.axis.out(self.pair[h], other);
            }
        }
        Ok(score)
    }
}
pub fn search(
    f: &Trace,
    axis: Axis,
    pair: [usize; 2],
    cfg: Settings,
) -> Result<(Program, Value), String> {
    let start = Instant::now();
    let env = Family::new(f, axis, pair, cfg);
    let mut counts = Counts::default();
    let totals = env.evaluate(None, &mut counts, 0);
    let at = if cfg.control {
        0
    } else {
        (0..SIZE)
            .min_by_key(|&m| (totals[m], m.count_ones().abs_diff(8)))
            .unwrap()
    };
    let mut edits = Edits::new(&f.p);
    let mut perm = (0..256).collect::<Vec<_>>();
    let delta = env.apply(at, None, &mut edits, &mut perm)?;
    for (g, &h) in perm.iter().enumerate() {
        edits.q.outputs[h] = f.p.outputs[g]
    }
    let q = edits.build()?;
    let score = q.verify()?;
    if score as i32 != f.p.score() as i32 + delta || delta != totals[at] {
        return Err(format!("paired price mismatch: {delta} vs {}", totals[at]));
    }
    let mut info = json!({"axis":axis.name(),"pair":pair,"score":score,"mask":at,"identity":totals[0],"delta":totals[at],
        "suffix":counts.suffix,"forward":counts.forward,"lower":counts.lower,"negative":counts.negative,
        "ties":totals.iter().filter(|&&d|d==0).count(),"removed":f.p.ops.len()as isize-q.ops.len()as isize,"elapsed":start.elapsed().as_secs_f64()});
    if let Err(e) = q.addresses() {
        if cfg.extra > 0 && e.contains("capacity") {
            info["conflict"] = json!(true);
            info["attempted_mask"] = json!(at);
            info["attempted_delta"] = json!(delta);
            info["mask"] = json!(0);
            info["delta"] = json!(0);
            info["removed"] = json!(0);
            info["score"] = json!(f.p.score());
            return Ok((f.p.clone(), info));
        }
        return Err(e);
    }
    Ok((q, info))
}
/// In a crossed rectangle the two physical dots from a single column
/// may both be assigned to the same output row. The opposite axis must
/// then split the corresponding two columns across the selected rows.
pub fn cross(
    f: &Trace,
    axis: Axis,
    pair: [usize; 2],
    other: [usize; 2],
    cfg: Settings,
) -> Result<(Option<Program>, Value), String> {
    let clock = Instant::now();
    let env = Family::new(f, axis, pair, cfg);
    let mut counts = Counts::default();
    let totals = env.evaluate(Some(other), &mut counts, 0);
    let a = (0..SIZE)
        .min_by_key(|&m| (totals[m], m.count_ones().abs_diff(7)))
        .unwrap();
    let mut info = json!({"axis":axis.name(),"pair":pair,"other":other,"lower":(counts.lower<INF/2).then_some(counts.lower),"negative":counts.negative,
        "suffix":counts.suffix,"forward":counts.forward,"elapsed":clock.elapsed().as_secs_f64()});
    if totals[a] > 0 {
        return Ok((None, info));
    }
    info["first"] = json!(totals[a]);
    let second = Family::new(
        f,
        if axis == Axis::Row {
            Axis::Column
        } else {
            Axis::Row
        },
        other,
        cfg,
    );
    let mut best = None;
    for shape in [Some(pair), None] {
        let mut side = Counts::default();
        let other_total = second.evaluate(shape, &mut side, -totals[a]);
        let b = (0..SIZE)
            .filter(|&m| shape.is_some() || ((m >> pair[0]) ^ (m >> pair[1])) & 1 == 1)
            .min_by_key(|&m| (other_total[m], m.count_ones().abs_diff(7)))
            .unwrap();
        let delta = totals[a] + other_total[b];
        if delta > 0
            || best
                .as_ref()
                .is_some_and(|p: &Program| p.score() as i32 <= f.p.score() as i32 + delta)
        {
            continue;
        }
        let mut edits = Edits::new(&f.p);
        let mut perm = (0..256).collect::<Vec<_>>();
        let left = env.apply(a, Some(other), &mut edits, &mut perm)?;
        let right = second.apply(b, shape, &mut edits, &mut perm)?;
        for (g, &h) in perm.iter().enumerate() {
            edits.q.outputs[h] = f.p.outputs[g]
        }
        let q = edits.build()?;
        let score = q.verify()?;
        if score as i32 != f.p.score() as i32 + delta || left + right != delta {
            return Err("intersection cost mismatch".into());
        }
        if let Err(e) = q.addresses() {
            if cfg.extra > 0 && e.contains("capacity") {
                info["conflict"] = json!(true);
                continue;
            }
            return Err(e);
        }
        info["both"] = json!(shape.is_some());
        info["masks"] = json!([a, b]);
        info["score"] = json!(score);
        info["delta"] = json!(delta);
        info["removed"] = json!(f.p.ops.len() as isize - q.ops.len() as isize);
        info["products"] = json!(perm.iter().enumerate().filter(|&(g, &h)| g != h).count() * 16);
        best = Some(q);
    }
    info["elapsed"] = json!(clock.elapsed().as_secs_f64());
    Ok((best, info))
}
/// Cost of applying the same set of line transpositions at several
/// contraction indices. The two orientations of a full pair have equal
/// price, even when the last line is selected.
pub fn rectangle(f: &Trace, axis: Axis, pair: [usize; 2], mask: u16, budget: i32) -> Vec<i32> {
    let mut total = vec![0; SIZE];
    let mut candidates = (0..SIZE / 2).collect::<Vec<_>>();
    for k in 0..16 {
        if candidates.is_empty() {
            break;
        }
        if mask >> k & 1 == 0 {
            continue;
        }
        let b = Block::new(f, axis, pair, k, Settings::default());
        let w = Walk::new(&b, Shape::Free);
        let mut local = vec![INF; SIZE];
        w.extract(
            &candidates,
            b.original + budget,
            &mut local,
            &mut Counts::default(),
        );
        for i in 0..SIZE / 2 {
            total[i] += local[i] - b.original;
            total[i ^ (SIZE - 1)] = total[i];
        }
        candidates.retain(|&i| total[i] <= budget)
    }
    total
}
pub fn relink(
    f: &Trace,
    axis: Axis,
    pair: [usize; 2],
    mask: u16,
    lines: usize,
) -> Result<(Program, Vec<bool>), String> {
    let mut edits = Edits::new(&f.p);
    for k in 0..16 {
        if mask >> k & 1 == 1 {
            let b = Block::new(f, axis, pair, k, Settings::default());
            b.route(lines, None, &mut edits)?;
        }
    }
    Ok((edits.q, edits.drop))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One cheap slot is available for a copy through the first four
    /// products. The final line anchors complement symmetry.
    fn example() -> Block {
        let regular = (3 << 4) | (3 << 6);
        let cheap = 3 << 2;
        let mut ticks = vec![Tick {
            port: Port {
                dst: N,
                side: 0,
                other: None,
            },
            owner: 0,
            one: regular | cheap,
            two: 0,
            open: 0,
            seen: 0,
        }];
        let (mut open, mut seen) = (0, 0);
        for owner in 0..2 {
            for j in [0, 1, 2, 15] {
                ticks.push(Tick {
                    port: Port {
                        dst: N + ticks.len(),
                        side: 0,
                        other: Some(j),
                    },
                    owner,
                    one: regular | if ticks.len() < 4 { cheap } else { 0 },
                    two: 0,
                    open,
                    seen,
                });
                open ^= 1 << j;
                seen |= 1 << j;
            }
        }
        Block {
            raw: [0, 1],
            roots: [2, 3],
            ticks,
            original: 20,
        }
    }

    /// Independent enumeration of the two assignments of raw roots,
    /// three possible copy actions and the exact bill for every read.
    fn price(mask: usize) -> i32 {
        let mut best = i32::MAX;
        for roots in [[2, 3], [3, 2]] {
            for copy in [None, Some(0), Some(1)] {
                let mut cost = copy.map_or(0, |x| roots[x]);
                for owner in 0..2 {
                    for j in [0, 1, 2, 15] {
                        let color = owner ^ (mask >> j & 1);
                        cost += if owner == 0 && copy == Some(color) {
                            1
                        } else {
                            roots[color]
                        };
                    }
                }
                best = best.min(cost)
            }
        }
        best
    }

    #[test]
    fn suffix_and_forward_match_enumeration() {
        let b = example();
        let w = Walk::new(&b, Shape::Free);
        let masks = (0..8).collect::<Vec<usize>>();
        let mut found = vec![INF; SIZE];
        w.extract(&masks, 20, &mut found, &mut Counts::default());
        assert_eq!(w.roots().1, masks.iter().map(|&m| price(m)).min().unwrap());
        for &mask in &masks {
            let expected = price(mask);
            assert_eq!(found[mask], expected);
            assert_eq!(Walk::new(&b, Shape::Fixed(mask)).roots().1, expected);
            assert_eq!(Walk::new(&b, Shape::Fixed(!mask)).roots().1, expected);
        }
    }

    #[test]
    fn forward_respects_prefix_and_budget() {
        let b = example();
        let w = Walk::new(&b, Shape::Free);
        let mut found = vec![INF; SIZE];
        let masks = [0, 2, 5, 7];
        w.extract(&masks, 16, &mut found, &mut Counts::default());
        for (m, &cost) in found.iter().enumerate() {
            let fits = masks.contains(&m) && price(m) <= 16;
            assert_eq!(cost, if fits { price(m) } else { INF });
        }
    }

    #[test]
    fn irregular_transposition_roundtrips_with_correct_output_tags() {
        let seed = Program::parse(include_str!("../../seeds/best_62036.ir")).unwrap();
        let trace = Trace::new(seed).unwrap();
        let (q, info) = search(&trace, Axis::Row, [2, 3], Settings::default()).unwrap();
        assert_eq!(info["mask"], 7710);
        assert_eq!(info["ties"], 1024);
        assert_eq!(q.verify().unwrap(), 62036);
        let text = q.emit().unwrap();
        assert!(sutro16::sha256(&text).starts_with("ff9ba485a34a734c"));
        assert_eq!(Program::parse(&text).unwrap().verify().unwrap(), 62036);
        for j in 0..16 {
            let from = 2 ^ (7710 >> j & 1);
            assert_eq!(q.outputs[32 + j], trace.p.outputs[from * 16 + j])
        }
    }
}

/// Interface for a joint operand and reduction search. Interpret
/// capacities at each tick as the slots remaining after pricing sums.
impl Block {
    pub(crate) fn held(&self, t: &Trace, time: usize, cap: &mut [u8; 32]) {
        for r in self.raw {
            for &(cell, _) in &t.cells[r] {
                if (cell.a..cell.b).contains(&time) {
                    cap[cell.z] += 1;
                }
            }
        }
    }
    pub(crate) fn slots(&self, mask: u16) -> impl Iterator<Item = (usize, usize, u8)> + '_ {
        self.ticks.iter().map(move |t| {
            let extra = t.port.side == 2;
            let at = t.port.dst - N + usize::from(!extra);
            let owner = t
                .port
                .other
                .map_or(0, |j| 1u8 << (t.owner ^ ((mask as usize >> j) & 1)));
            (at, if extra { 3 } else { 0 }, owner)
        })
    }
    pub(crate) fn request(&self, i: usize) -> Option<(u32, usize)> {
        let t = self.ticks[i];
        t.port.other.map(|j| (1u32 << j, t.owner))
    }
    pub(crate) fn positions(&self) -> impl Iterator<Item = usize> + '_ {
        self.ticks
            .iter()
            .filter(|q| q.port.side != 2)
            .map(|q| q.port.dst)
    }
    pub(crate) fn starts(&self) -> [u64; 2] {
        [self.start(0), self.start(1)]
    }
    pub(crate) fn price(&self) -> i32 {
        self.original
    }
    pub(crate) fn reserve(&mut self, i: usize, held: u64) {
        let lo = held & EVEN;
        let hi = (held >> 1) & EVEN;
        self.ticks[i].one = (lo | hi) * 3;
        self.ticks[i].two = (lo & hi) * 3;
    }
    pub(crate) fn transfer(
        &self,
        i: Option<usize>,
        live: u64,
        mask: u16,
        space: [u64; 2],
        mut out: impl FnMut(u64, i32),
    ) {
        let mut tick = self.ticks[i.unwrap_or(0)];
        tick.one = space[0];
        tick.two = space[1];
        let mut act = |v: State| out(v.live, v.cost);
        if i.is_none() {
            emit(tick, live, 0, 0, 0, &mut act);
            return;
        }
        if let Some(j) = tick.port.other {
            let owner = tick.owner ^ ((mask as usize >> j) & 1);
            let src = cheapest(live, owner);
            if src < 64 {
                emit(tick, live, 0, src, 0, &mut act);
            }
        } else {
            emit(tick, live, 0, 0, 0, &mut act);
            let mut available = tick.one & !live;
            while available != 0 {
                let target = available.trailing_zeros() as usize;
                let src = cheapest(live, target & 1);
                if src < 64 {
                    emit(tick, live | (1 << target), 0, src, target, &mut act);
                }
                available &= available - 1;
            }
        }
    }
}
impl Block {
    pub(crate) fn fixed(&self, mask: u16) -> Option<i32> {
        let price = Walk::new(self, Shape::Fixed(mask as usize)).roots().1;
        (price < INF).then_some(price - self.original)
    }
}

impl Block {
    /// Restrict movable uses to four selected product positions. Unselected
    /// uses carry bit 15, which stays clear in every four-position mask.
    pub(crate) fn scoped(f: &Trace, raw: [usize; 2], uses: [usize; 4], cfg: Settings) -> Self {
        let mut b = Self::inputs(f, raw, cfg, true, &[]);
        for t in &mut b.ticks {
            if t.port.other.is_some() {
                t.port.other = Some(uses.iter().position(|&v| v == t.port.dst).unwrap_or(15));
            }
        }
        b
    }
}

impl Trace {
    pub(crate) fn uses(&self, id: usize) -> impl Iterator<Item = (usize, usize, bool)> + '_ {
        self.ports[id]
            .iter()
            .map(|p| (p.dst, p.side, p.other.is_some()))
    }
    pub(crate) fn reservations(&self, id: usize) -> impl Iterator<Item = (Cell, usize)> + '_ {
        self.cells[id].iter().copied()
    }
}

#[cfg(test)]
mod grid_tests {
    use super::*;
    #[test]
    fn diagram_matches_explicit_costs() {
        let p = Program::parse(include_str!("../../seeds/best_62036.ir")).unwrap();
        let trace = Trace::new(p).unwrap();
        for (axis, rows, k) in [(Axis::Row, [0, 1], 6), (Axis::Column, [6, 7], 8)] {
            let b = Block::for_grid(&trace, axis, rows, k, Settings::default());
            let mut costs = vec![INF; SIZE];
            let w = Walk::new(&b, Shape::Free);
            w.extract(&[], b.original + 1, &mut costs, &mut Counts::default());
            let want = costs
                .into_iter()
                .enumerate()
                .filter_map(|(i, v)| (v < INF).then_some((i as u16, v - b.original)))
                .collect::<Vec<_>>();
            assert_eq!(want, b.prices(1).0);
        }
    }
}
