//! Simultaneously schedule all 30 additions of two outputs. Each
//! state remembers a multiset of live terms for each output. Both
//! consume the same pool of free slots. A product can also trade
//! places with another product or occupy a retired addition slot.
//! The retiming variant gives all 32 products date windows.
use super::{
    dot::Source,
    reduction::{choices, first, fits, occupied as live, tier as z, Link},
    ResultSet, N, TIERS,
};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hash, Hasher};
use sutro16::{sha256, Code, Op, Program};

mod retime;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Change {
    None,
    Swap,
    Insert,
    Retime(usize),
}
#[derive(Debug, Clone, Copy)]
pub struct Limits {
    pub pair: Option<[usize; 2]>,
    pub width: usize,
    pub tiers: usize,
    pub radius: usize,
    pub cap: usize,
    pub change: Change,
    pub switch: Option<usize>,
    pub input: Option<usize>,
    pub seed: u64,
}
impl Default for Limits {
    fn default() -> Self {
        Self {
            pair: None,
            width: 4,
            tiers: 8,
            radius: 0,
            cap: 16000,
            change: Change::None,
            switch: None,
            input: None,
            seed: 0,
        }
    }
}

// Twelve four-bit counters leave space for the final output tier.
// The total width of both outputs is capped at seven to keep the
// sum of the two multisets representable in each nibble.
const BITS: u64 = 0x0000_ffff_ffff_ffff;
type Stock = [u8; TIERS];
#[derive(Default)]
struct Mix(u64);
impl Hasher for Mix {
    fn write(&mut self, _: &[u8]) {
        unreachable!()
    }
    fn write_u64(&mut self, m: u64) {
        let z = m.wrapping_mul(0x9e3779b97f4a7c15);
        self.0 = z ^ (z >> 23) ^ (z >> 38)
    }
    fn finish(&self) -> u64 {
        self.0
    }
}
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd)]
struct Key([u64; 2]);
impl Hash for Key {
    fn hash<H: Hasher>(&self, h: &mut H) {
        h.write_u64(self.0[0] ^ self.0[1].rotate_left(27))
    }
}
impl Key {
    fn term(self, k: usize) -> u64 {
        self.0[k] & BITS
    }
    fn load(self) -> u64 {
        self.term(0) + self.term(1)
    }
    fn final_tier(self, i: usize) -> usize {
        let v = self.0[i];
        if v > BITS {
            (v >> 48) as usize
        } else {
            z(live(v))
        }
    }
}
// At any cut a completed output can use any slot surviving to
// the end. Among tiers above the intermediate limit it suffices to
// keep the cheapest. If the second output wants that same slot,
// it can use the more expensive one the first would have taken.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
struct End {
    low: u64,
    high: usize,
    one: usize,
    two: usize,
}
impl End {
    fn from(room: &Stock, tiers: usize) -> Self {
        let mut ans = Self {
            one: 32,
            two: 32,
            high: 32,
            low: 0,
        };
        for (z, &available) in room.iter().enumerate().skip(1) {
            if available == 0 {
                continue;
            }
            if ans.one == 32 {
                ans.one = z;
                if available >= 2 {
                    ans.two = z
                }
            } else if ans.two == 32 {
                ans.two = z
            }
            if z <= tiers {
                ans.low |= 8u64 << (4 * (z - 1))
            } else if ans.high == 32 {
                ans.high = z
            }
        }
        ans
    }
    fn except(self, z: usize) -> usize {
        if self.one == z {
            self.two
        } else {
            self.one
        }
    }
}
type Layer = HashMap<Key, (u32, usize), BuildHasherDefault<Mix>>;

#[derive(Default)]
struct Schedule {
    cost: u32,
    peak: usize,
    states: usize,
    clip: bool,
    actions: Vec<(usize, Link)>,
}

// Equal-cost paths have a canonical order independent of the hash
// table. Reversing the selected action recovers the predecessor key.
// A nonzero seed sorts the actions by a SplitMix64 hash first, to try
// other tied schedules before rebuilding one input tree.
fn order(seed: u64, axis: usize, e: Link) -> (u64, [usize; 5]) {
    let action = [e.time, axis, e.x, e.y, e.z];
    if seed == 0 {
        return (0, action);
    }
    let packed = (((((e.time as u64) * 2 + axis as u64) * 32 + e.x as u64) * 32 + e.y as u64) * 32)
        + e.z as u64;
    let mut x = packed.wrapping_add(seed.wrapping_mul(0x9e3779b97f4a7c15));
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
    (x ^ (x >> 31), action)
}
fn put<const TRACE: bool>(
    seed: u64,
    dst: &mut Layer,
    links: &mut Vec<(usize, Link)>,
    key: Key,
    cost: u32,
    axis: usize,
    action: Link,
) {
    let row = dst.entry(key).or_insert((u32::MAX, 0));
    if cost < row.0
        || TRACE && cost == row.0 && {
            let (i, old) = links[row.1];
            order(seed, axis, action) < order(seed, i, old)
        }
    {
        let ptr = if TRACE {
            links.push((axis, action));
            links.len() - 1
        } else {
            0
        };
        *row = (cost, ptr)
    }
}
// Enumerate unordered pairs at their current tiers, then every
// affordable destination. A sum can reuse either released slot.
fn sums(
    key: Key,
    axis: usize,
    capacity: u64,
    terminal: Option<End>,
    upper: u32,
    mut offer: impl FnMut(usize, usize, u64, usize),
) {
    let q = key.term(axis);
    let mut xs = live(q);
    while xs != 0 {
        let x = first(xs);
        xs ^= x;
        let r = q - (x >> 3);
        let mut ys = live(r) & !(x - 1);
        while ys != 0 {
            let y = first(ys);
            ys ^= y;
            let s = r - (y >> 3);
            let mut available = choices(s + key.term(1 - axis), capacity);
            if let Some(last) = terminal {
                available &= last.low;
                if last.high < 32 && (last.high as u32) < upper {
                    offer(z(x), z(y), (last.high as u64) << 48, last.high)
                }
            }
            while available != 0 {
                let out = first(available);
                available ^= out;
                let level = z(out);
                if level as u32 >= upper {
                    break;
                }
                offer(z(x), z(y), s + (out >> 3), level)
            }
        }
    }
}

#[derive(Clone, Copy)]
struct Move {
    from: usize,
    to: usize,
    op: Op,
}
struct Pair<'a, 'b> {
    src: &'a Source<'b>,
    pair: [usize; 2],
    moves: &'a [Move],
    room: Vec<Stock>,
    product: [Vec<usize>; 2],
    budget: u32,
    limits: Limits,
}
impl<'a, 'b> Pair<'a, 'b> {
    fn product_op(&self, t: usize) -> Op {
        self.moves
            .iter()
            .find(|m| m.from == t)
            .map_or(self.src.index.p.ops[t - 1], |m| m.op)
    }

    // Extend or shorten each affected alias once even when both
    // products use it. A dropped last read cannot orphan a copy.
    fn new(
        src: &'a Source<'b>,
        pair: [usize; 2],
        moves: &'a [Move],
        limits: Limits,
    ) -> Option<Self> {
        let p = src.index.p;
        let mut affected = vec![];
        let mut bill = 0i32;
        for m in moves {
            let old = p.ops[m.from - 1];
            for r in [old.a, old.b] {
                affected.push(r);
                bill += p.tiers[r] as i32
            }
            for r in [m.op.a, m.op.b] {
                affected.push(r);
                bill -= p.tiers[r] as i32
            }
        }
        affected.sort_unstable();
        affected.dedup();
        let mut adjustments = vec![];
        for r in affected {
            if matches!(limits.change, Change::Retime(_)) {
                // The window search determines the actual retirement
                // for every supplier still used by either output.
                let pending = pair.iter().flat_map(|&g| &src.groups[g]).any(|&v| {
                    let old = p.ops[v - N];
                    if old.code != Code::Mul {
                        return false;
                    }
                    let op = moves
                        .iter()
                        .find(|m| m.from == v - N + 1)
                        .map_or(old, |m| m.op);
                    op.a == r || op.b == r
                });
                if pending {
                    continue;
                }
            }
            let (a, b, _) = src.lives[r];
            let mut end = src.uses[r]
                .iter()
                .rev()
                .copied()
                .find(|&t| !moves.iter().any(|e| e.from == t))
                .unwrap_or(a);
            for m in moves {
                if m.op.a == r || m.op.b == r {
                    end = end.max(m.to)
                }
            }
            if end <= a {
                return None;
            }
            if end != b {
                adjustments.push((b, end, p.tiers[r]))
            }
        }
        let mut room = src.index.room[..=p.ops.len()].to_vec();
        let product = pair.map(|g| {
            let mut times = vec![];
            for &v in &src.groups[g] {
                let (a, b, _) = src.lives[v];
                let z = p.tiers[v];
                bill += z as i32;
                for row in &mut room[a..b] {
                    row[z] += 1
                }
                if p.ops[v - N].code == Code::Mul {
                    times.push(moves.iter().find(|m| m.from == a).map_or(a, |m| m.to))
                }
            }
            times.sort_unstable();
            times
        });
        for &(b, y, z) in &adjustments {
            if y < b {
                for x in &mut room[y..b] {
                    x[z] += 1
                }
            }
        }
        for &(b, y, z) in &adjustments {
            if y > b {
                for x in &mut room[b..y] {
                    if x[z] == 0 {
                        return None;
                    }
                    x[z] -= 1
                }
            }
        }
        Some(Self {
            src,
            pair,
            moves,
            room,
            product,
            budget: bill.try_into().ok()?,
            limits,
        })
    }
    fn combine<const TRACE: bool>(&self) -> Schedule {
        if let Change::Retime(distance) = self.limits.change {
            return self.retime::<TRACE>(distance);
        }
        let Limits {
            width,
            tiers,
            cap: limit,
            ..
        } = self.limits;
        let mut result = Schedule {
            cost: self.budget,
            ..Default::default()
        };
        let mut from = 0;
        let mut ending = None;
        let mut links = vec![(0, Link::default())];
        let room = &self.room;
        // A suffix sweep identifies the cheapest surviving final slots.
        // Every future product pays at least its cheapest free tier.
        let n = room.len();
        let mut end = vec![End::default(); n];
        let mut possible = [255; 32];
        let mut extras = vec![0u32; n + 1];
        let mut cap = vec![0u64; n];
        let mut starts = vec![2; n];
        let begin = self.product[0][0].min(self.product[1][0]);
        let at_end = self
            .product
            .iter()
            .map(|p| *p.last().unwrap())
            .min()
            .unwrap();
        for (i, times) in self.product.iter().enumerate() {
            for &t in times {
                starts[t] = i
            }
        }
        for t in (begin..n).rev() {
            for (z, &available) in room[t].iter().enumerate().take(tiers + 1).skip(1) {
                cap[t] |= (available as u64).min(7) << (4 * (z - 1))
            }
            if t >= at_end {
                for z in 1..32 {
                    possible[z] = possible[z].min(room[t][z])
                }
                end[t] = End::from(&possible, tiers)
            }
            extras[t] = extras[t + 1];
            if starts[t] != 2 {
                extras[t] += z(first(live(cap[t]))) as u32 - 1;
            }
        }
        let exit = end[n - 1];
        let mut layer = vec![vec![Layer::default(); width + 1]; width + 1];
        let mut pending = layer.clone();
        layer[0][0].insert(Key([0, 0]), (0, 0));
        let mut rem = self.product.each_ref().map(Vec::len);
        for t in begin..n {
            let birth = starts[t];
            let lev = cap[t];
            let last = end[t];
            if birth == 2 && lev == cap[t - 1] && last == end[t - 1] {
                continue;
            }
            let gain = birth != 2 || !fits(lev, cap[t - 1]) || last != end[t - 1];
            // The layer indices are the numbers of terms on each side.
            // Issuing a product increases one index and consumes a free
            // slot. All survivors must fit at the same time.
            if birth != 2 {
                rem[birth] -= 1;
                for rows in &mut pending {
                    for dst in rows {
                        dst.clear()
                    }
                }
                for (i, items) in layer.iter().enumerate() {
                    for (j, values) in items.iter().enumerate() {
                        let mut dest = [i, j];
                        dest[birth] += 1;
                        if dest[birth] > width || dest[0] + dest[1] > 7 {
                            continue;
                        }
                        let dst = &mut pending[dest[0]][dest[1]];
                        let need = (2 * (rem[0] + rem[1]) + i + j - 1) as u32 + extras[t + 1];
                        for (&key, &(c, tail)) in values {
                            let tot = key.load();
                            if !fits(tot, lev) {
                                continue;
                            }
                            let fin = if rem[1 - birth] == 0 && dest[1 - birth] == 1 {
                                exit.except(key.final_tier(1 - birth)) - 1
                            } else {
                                exit.one + exit.two - 2
                            };
                            let mut free = choices(tot, lev);
                            while free != 0 {
                                let bit = first(free);
                                free ^= bit;
                                let cost = c + z(bit) as u32;
                                if cost + need + fin as u32 >= result.cost {
                                    break;
                                }
                                let mut v = key;
                                v.0[birth] += bit >> 3;
                                put::<TRACE>(
                                    0,
                                    dst,
                                    &mut links,
                                    v,
                                    cost,
                                    birth,
                                    Link {
                                        time: t,
                                        x: 0,
                                        y: 0,
                                        z: z(bit),
                                        tail,
                                    },
                                )
                            }
                        }
                    }
                }
                std::mem::swap(&mut layer, &mut pending)
            } else {
                for row in &mut layer {
                    for dst in row {
                        dst.retain(|&key, _| fits(key.load(), lev))
                    }
                }
            }
            // Every addition decreases one index. Descending order visits
            // both possibilities for the relative timing of the additions.
            let mut count = 0;
            if gain {
                for i in (0..=width).rev() {
                    for j in (0..=width).rev() {
                        if layer[i][j].is_empty() {
                            continue;
                        }
                        let size = [i, j];
                        let src = std::mem::take(&mut layer[i][j]);
                        count += src.len();
                        for axis in 0..2 {
                            let n = size[axis];
                            if n < 2 {
                                continue;
                            }
                            let finished = rem[axis] == 0 && n == 2;
                            let other = 1 - axis;
                            let done = rem[other] == 0 && size[other] == 1;
                            let mut dest = size;
                            dest[axis] -= 1;
                            let dst = &mut layer[dest[0]][dest[1]];
                            let need = (2 * (rem[0] + rem[1]) + i + j - 3) as u32 + extras[t + 1];
                            for (&key, &(c, tail)) in &src {
                                let q = key.term(axis);
                                if done && finished {
                                    let level = last.except(key.final_tier(other));
                                    let cost = c + level as u32;
                                    let tie = (t, axis, key, level);
                                    if level < 32
                                        && (cost < result.cost
                                            || TRACE
                                                && cost == result.cost
                                                && ending.is_some_and(|x| tie < x))
                                    {
                                        ending = Some(tie);
                                        result.cost = cost;
                                        if TRACE {
                                            let x = first(live(q));
                                            let y = first(live(q - (x >> 3)));
                                            from = links.len();
                                            links.push((
                                                axis,
                                                Link {
                                                    time: t,
                                                    x: z(x),
                                                    y: z(y),
                                                    z: level,
                                                    tail,
                                                },
                                            ));
                                        }
                                    }
                                    continue;
                                }
                                let premium = if done {
                                    exit.except(key.final_tier(other)) - 1
                                } else if finished {
                                    exit.one - 1
                                } else {
                                    exit.one + exit.two - 2
                                };
                                let bound = need + premium as u32;
                                if c + 1 + bound >= result.cost {
                                    continue;
                                }
                                sums(
                                    key,
                                    axis,
                                    lev,
                                    finished.then_some(last),
                                    result.cost - c - bound,
                                    |x, y, state, level| {
                                        let mut v = key;
                                        v.0[axis] = state;
                                        put::<TRACE>(
                                            0,
                                            dst,
                                            &mut links,
                                            v,
                                            c + level as u32,
                                            axis,
                                            Link {
                                                time: t,
                                                x,
                                                y,
                                                z: level,
                                                tail,
                                            },
                                        );
                                    },
                                );
                            }
                        }
                        layer[i][j] = src;
                    }
                }
            } else {
                count = layer.iter().flat_map(|x| x.iter()).map(|x| x.len()).sum()
            }
            result.states += count;
            result.peak = result.peak.max(count);
            if count == 0 {
                break;
            }
            if limit > 0 && count > limit {
                result.clip = true;
                break;
            }
        }

        while from != 0 {
            let (axis, a) = links[from];
            result.actions.push((axis, a));
            from = a.tail;
        }
        result.actions.reverse();
        result
    }

    fn emit(&self, plan: &Schedule) -> Result<Program, String> {
        let p = self.src.index.p;
        let mut q = Program {
            tiers: p.tiers[..N].to_vec(),
            ops: vec![],
            outputs: vec![],
        };
        let mut map = (0..p.tiers.len()).collect::<Vec<_>>();
        let mut stock = vec![vec![vec![]; TIERS]; 2];
        let mut it = plan.actions.iter().peekable();
        for (i, &op) in p.ops.iter().enumerate() {
            let t = i + 1;
            let v = N + i;
            if !self
                .pair
                .contains(&((self.src.index.tags[v] >> 16) as usize))
            {
                let a = map[op.a];
                let b = if op.code == Code::Copy { a } else { map[op.b] };
                map[v] = q.tiers.len();
                q.tiers.push(p.tiers[v]);
                q.ops.push(Op {
                    a,
                    b,
                    code: op.code,
                });
            }
            while it.peek().is_some_and(|x| x.1.time == t) {
                let &(k, e) = it.next().unwrap();
                let x = if e.x == 0 {
                    let product = if matches!(self.limits.change, Change::Retime(_)) {
                        self.product_op(self.product[k][e.y])
                    } else {
                        self.moves.iter().find(|m| m.to == t).map_or(op, |m| m.op)
                    };
                    if product.code != Code::Mul {
                        return Err("Missing multiplication at occupied slot".into());
                    }
                    Op {
                        a: map[product.a],
                        b: map[product.b],
                        code: Code::Mul,
                    }
                } else {
                    let a = stock[k][e.x].pop().ok_or("Missing left term")?;
                    let b = stock[k][e.y].pop().ok_or("Missing right term")?;
                    Op {
                        a,
                        b,
                        code: Code::Add,
                    }
                };
                stock[k][e.z].push(q.tiers.len());
                q.tiers.push(e.z);
                q.ops.push(x)
            }
        }
        q.outputs = p.outputs.iter().map(|&v| map[v]).collect();
        for (owner, terms) in self.pair.into_iter().zip(stock) {
            let mut end = terms.into_iter().flatten();
            q.outputs[owner] = end.next().ok_or("Missing output")?;
            if end.next().is_some() {
                return Err("Unconsumed output term".into());
            }
        }
        if q.verify()? + self.budget as usize != p.score() + plan.cost as usize {
            return Err("Incorrect paired price".into());
        }
        q.addresses()?;
        Ok(q)
    }
}

#[derive(Default)]
struct Survey {
    attempts: usize,
    cases: usize,
    peak: usize,
    states: usize,
    clipped: usize,
    winners: Vec<Value>,
    routes: Vec<Value>,
    best: Option<Program>,
}
impl Survey {
    fn check(
        &mut self,
        src: &Source,
        pair: [usize; 2],
        moves: &[Move],
        limits: Limits,
    ) -> Result<(), String> {
        self.attempts += 1;
        let Some(mut model) = Pair::new(src, pair, moves, limits) else {
            return Ok(());
        };
        self.cases += 1;
        // A tied schedule can change the best transfer tree.
        let margin = u32::from(limits.input.is_some());
        model.budget += margin;
        let result = model.combine::<false>();
        self.peak = self.peak.max(result.peak);
        self.states += result.states;
        self.clipped += usize::from(result.clip);
        if result.cost < model.budget {
            let plan = model.combine::<true>();
            if plan.cost != result.cost {
                return Err("Paired price changed during tracing".into());
            }
            model.budget -= margin;
            let mut q = model.emit(&plan)?;
            if let Some(input) = limits.input {
                let route = super::scan(&q, 16, None, Some(input))?;
                if let Some(child) = route.best {
                    self.routes
                        .push(json!([pair, q.score(), route.report["edits"]]));
                    q = child;
                }
                if q.score() >= src.index.p.score() {
                    return Ok(());
                }
            }
            let sha = sha256(&q.emit()?);
            let mut edits = moves
                .iter()
                .map(|m| [m.from, m.to, m.op.a, m.op.b])
                .collect::<Vec<_>>();
            if matches!(limits.change, Change::Retime(_)) {
                edits.clear();
                for &(i, e) in &plan.actions {
                    if e.x == 0 {
                        let from = model.product[i][e.y];
                        let op = model.product_op(from);
                        if e.time != from || op != src.index.p.ops[from - 1] {
                            edits.push([from, e.time, op.a, op.b])
                        }
                    }
                }
            }
            self.winners.push(json!([pair, edits, q.score(), sha]));
            if self.best.as_ref().is_none_or(|old| q.score() < old.score()) {
                self.best = Some(q)
            }
        }
        Ok(())
    }
}

// Alternative suppliers must intersect the region swept by the
// moving product. Exclude long-dead aliases outside this region.
fn variants(src: &Source, from: usize, to: usize, switch: Option<usize>) -> Vec<Move> {
    let old = src.index.p.ops[from - 1];
    let near = |r| {
        src.choices(r, to - 1, switch)
            .into_iter()
            .filter(move |&v| v == r || src.lives[v].1 >= from.min(to))
    };
    let mut out = vec![];
    for a in near(old.a) {
        for b in near(old.b) {
            out.push(Move {
                from,
                to,
                op: Op {
                    a,
                    b,
                    code: Code::Mul,
                },
            })
        }
    }
    out
}

/// Scan one unordered output pair or the whole population. In swap
/// mode exchange two product positions. In insert mode replace a
/// removed addition of one output with a product of the other.
pub fn run(p: &Program, limits: Limits) -> Result<ResultSet, String> {
    let Limits {
        pair,
        width,
        tiers,
        radius,
        cap,
        change,
        switch,
        input,
        seed,
    } = limits;
    if seed != 0 && input.is_none()
        || input.is_some_and(|r| r >= N || !matches!(change, Change::Retime(_)))
    {
        return Err("Choose --retime and an input in 0..511 for follow-up routing".into());
    }
    let single = matches!(change, Change::Swap | Change::Insert);
    if let Change::Retime(d) = change {
        if d > p.ops.len() || tiers > 8 {
            return Err("Retiming needs at most eight intermediate tiers and a window no longer than the program".into());
        }
    }
    if !(2..=7).contains(&width)
        || !(1..=12).contains(&tiers)
        || pair.is_some_and(|[a, b]| a >= b || b >= 256)
        || radius > p.ops.len()
        || single && radius == 0
        || switch.is_some_and(|v| v >= TIERS || change == Change::None)
    {
        return Err("Choose an increasing output pair, width 2..7, tiers 1..12 and a positive radius for moved products".into());
    }
    p.verify()?;
    let src = Source::new(p)?;
    let mut stats = Survey::default();
    let products = src
        .groups
        .iter()
        .map(|g| {
            g.iter()
                .filter_map(|&v| (p.ops[v - N].code == Code::Mul).then_some(v - N + 1))
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    for a in 0..256 {
        for b in a + 1..256 {
            let names = [a, b];
            if pair.is_some_and(|target| names != target) {
                continue;
            }
            if !single {
                if radius == 0
                    || products[a]
                        .iter()
                        .any(|&x| products[b].iter().any(|&y| x.abs_diff(y) <= radius))
                {
                    stats.check(&src, names, &[], limits)?;
                    if let (Change::Retime(distance), Some(extra)) = (change, switch) {
                        for &t in products[a].iter().chain(&products[b]) {
                            let old = p.ops[t - 1];
                            for (r, other) in [(old.a, old.b), (old.b, old.a)] {
                                let first = t.saturating_sub(distance).max(src.lives[other].0);
                                for v in src.choices(r, t, Some(extra)) {
                                    if v == r || src.lives[v].1 < first {
                                        continue;
                                    }
                                    let mut op = old;
                                    if old.a == r {
                                        op.a = v
                                    } else {
                                        op.b = v
                                    }
                                    let binding = Move { from: t, to: t, op };
                                    stats.check(&src, names, &[binding], limits)?;
                                }
                            }
                        }
                    }
                }
                continue;
            }
            for side in 0..=usize::from(change == Change::Insert) {
                for &t in &products[names[side]] {
                    for &v in &src.groups[names[1 - side]] {
                        let to = v - N + 1;
                        let want = if change == Change::Insert {
                            Code::Add
                        } else {
                            Code::Mul
                        };
                        if p.ops[to - 1].code != want || t.abs_diff(to) > radius {
                            continue;
                        }
                        for one in variants(&src, t, to, switch) {
                            if change == Change::Swap {
                                for two in variants(&src, to, t, switch) {
                                    stats.check(&src, names, &[one, two], limits)?
                                }
                            } else {
                                stats.check(&src, names, &[one], limits)?
                            }
                        }
                    }
                }
            }
        }
    }
    let mut report = json!({
    "pair":pair,"width":width,"tiers":tiers,"radius":radius,"cap":cap,
    "change":format!("{change:?}"),"switch":switch,
    "proposals":stats.attempts,"inspected":stats.cases,"states":stats.states,
    "peak":stats.peak,"clipped":stats.clipped,"winners":stats.winners,
    });
    if let Some(r) = input {
        report["input"] = json!(r);
        report["seed"] = json!(seed);
        report["routes"] = json!(stats.routes);
    }
    Ok(ResultSet {
        best: stats.best,
        report,
    })
}

#[cfg(test)]
mod tests;
