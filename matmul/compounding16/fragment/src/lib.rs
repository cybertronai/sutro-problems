//! Product-layer resynthesis of classical Sutro fragments.
//! Each move schedules one multiplication, its optional input copies and
//! zero or more immediate additions. The beam retains alternative prices
//! for live partial sums and for staged matrix inputs.
use sutro16::{Code, Program};
mod bindings;
pub mod cache;
pub mod disjoint;
pub mod exchange;
mod input;
mod isolate;
pub mod pair;
pub mod parity;
pub mod partition;
pub mod pooled;
pub mod ports;
mod replay;
pub mod reroute;
pub mod reserve;
pub mod ring;
pub mod routes;
pub mod saddle;
pub mod seam;
mod search;
pub mod splice;
pub mod timing;
pub mod transfer;
pub mod triple;

pub use replay::{apply, Patch};
pub use search::{solve, solve_at, Config, Stats, VARIED};

pub const N: usize = 512;
pub(crate) const T: usize = 32;
pub(crate) const M: usize = 32;
pub(crate) const P: usize = 48;
const NIL: usize = usize::MAX;
type Slots = [i8; T];
type Mask = u32;
fn bits(n: usize) -> Mask {
    u32::MAX.checked_shr((32 - n) as u32).unwrap_or(0)
}
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
struct State {
    todo: Mask,
    tails: Mask,
    pool: Mask,
    mobile: [u8; M],
    parts: [u8; P],
}
#[derive(Clone)]
struct Group {
    end: usize,
    start: usize,
    inputs: Vec<usize>,
    jobs: Mask,
    tier: u8,
    output: bool,
    copied: bool,
    relay: Mask,
}
#[derive(Clone, Copy, Debug)]
struct Product {
    x: usize,
    y: usize,
    g: usize,
    id: usize,
}
#[derive(Clone)]
pub struct Fragment {
    pub lo: usize,
    pub hi: usize,
    pub bill: i32,
    pub base: i32,
    raw: Vec<input::Raw>,
    groups: Vec<Group>,
    products: Vec<Product>,
    initial: State,
    free: Slots,
    delay: u8,
    events: Vec<usize>,
    partials: Vec<usize>,
    relays: Vec<usize>,
    moves: Vec<usize>,
    frozen: Option<Box<disjoint::Frozen>>,
    destinations: Option<Box<ports::Plan>>,
    bindings: Option<Box<bindings::Groups>>,
}
#[derive(Clone, Copy)]
struct Point {
    at: usize,
    col: usize,
    pair: usize,
}
pub struct Trace<'a> {
    p: &'a Program,
    late: bool,
    forks: bool,
    delay: u8,
    alias_slots: usize,
    tags: Vec<u32>,
    live: Vec<(usize, usize, usize)>,
    free: Vec<Slots>,
    mul: Vec<Point>,
    reads: Vec<Vec<usize>>,
}
impl<'a> Trace<'a> {
    /// Accept different versions of the same raw value at entry.
    /// A positive limit permits that many product assignments,
    /// including the original one. Zero preserves old behavior.
    pub fn with_alias_slots(mut self, limit: usize) -> Self {
        self.alias_slots = limit.min(15);
        self
    }
    pub fn with_forks(mut self, mode: bool) -> Self {
        self.forks = mode;
        self
    }
    pub fn with_late_exports(mut self, mode: bool) -> Self {
        self.late = mode;
        self
    }
    pub fn with_delay(mut self, mode: u8) -> Self {
        self.delay = mode;
        self
    }
    pub fn new(p: &'a Program) -> Result<Self, String> {
        Self::build(p, true)
    }
    fn build(p: &'a Program, strict: bool) -> Result<Self, String> {
        let tags = p.tags()?;
        let live = p.lives();
        let mut free = vec![[0i8; T]; p.ops.len() + 2];
        for (z, slot) in free[0].iter_mut().enumerate().skip(1) {
            *slot = (2 * z - 1) as i8
        }
        let mut mul = vec![];
        for (i, &(s, e, w)) in live.iter().enumerate() {
            let z = p.tiers[i];
            if w == 0 || z >= T || (tags[i] >> 31 == 0 && w != 1) {
                return Err(format!("unsupported interval {i}"));
            }
            free[s][z] -= 1;
            free[e][z] += 1;
            if i >= N {
                let op = p.ops[i - N];
                if op.code == Code::Mul {
                    mul.push(Point {
                        at: i - N,
                        col: ((tags[i] >> 16) & 15) as usize,
                        pair: ((tags[i] & 65535).trailing_zeros() / 2) as usize,
                    });
                }
            }
        }
        for i in 1..free.len() {
            let previous = free[i - 1];
            for (slot, change) in free[i].iter_mut().zip(previous) {
                *slot += change;
            }
        }
        if strict && free.iter().flatten().any(|&v| v < 0) {
            return Err("capacity exceeded".into());
        }
        let mut reads = vec![vec![]; p.tiers.len()];
        for (i, op) in p.ops.iter().enumerate() {
            reads[op.a].push(i);
            if op.code != Code::Copy {
                reads[op.b].push(i)
            }
        }
        Ok(Self {
            p,
            tags,
            live,
            free,
            mul,
            reads,
            delay: 0,
            alias_slots: 0,
            late: false,
            forks: false,
        })
    }
    /// Return product intervals as indices into the multiplication sequence.
    /// A turn occurs where two consecutive inner-index pairs meet at one column.
    pub fn regions(&self, kind: &str, width: usize, stride: usize) -> Vec<(usize, usize)> {
        if width == 0 || stride == 0 || width > self.mul.len() {
            return vec![];
        }
        let mut a = 0;
        let mut blocks = vec![];
        for b in 1..=self.mul.len() {
            if b == self.mul.len()
                || self.mul[b].col != self.mul[a].col
                || self.mul[b].pair != self.mul[a].pair
            {
                blocks.push((a, b));
                a = b;
            }
        }
        let mut out = vec![];
        if kind == "run" {
            for i in (0..=self.mul.len() - width).step_by(stride) {
                out.push((i, i + width))
            }
        } else {
            for i in 0..blocks.len() {
                let (a, b) = blocks[i];
                let p = self.mul[a];
                match kind {
                    "turn"
                        if b < self.mul.len()
                            && self.mul[b].col == p.col
                            && self.mul[b].pair != p.pair =>
                    {
                        out.push((a, blocks[i + 1].1))
                    }
                    "column" if i + width <= blocks.len() => {
                        let r = blocks[i + width - 1].1;
                        if self.mul[a..r].iter().all(|q| q.pair == p.pair) {
                            out.push((a, r))
                        }
                    }
                    "cross" if b < self.mul.len() && self.mul[b].pair != p.pair => {
                        let l = b.saturating_sub(width / 2);
                        out.push((l, (l + width).min(self.mul.len())))
                    }
                    _ => (),
                }
            }
        }
        out
    }
    pub fn extract(&self, a: usize, b: usize) -> Option<Fragment> {
        self.extract_with(a, b, 0)
    }
    /// Like `extract`, optionally keeping input-only copies at the cuts.
    pub fn extract_with(&self, a: usize, b: usize, mode: usize) -> Option<Fragment> {
        if b <= a || b - a > M || b > self.mul.len() {
            return None;
        }
        let l = if a > 0 { self.mul[a - 1].at + 1 } else { 0 };
        let r = if b < self.mul.len() {
            self.mul[b].at
        } else {
            self.p.ops.len()
        };
        // Grow up to the nearest multiplication at either end. Ignore
        // adjacent independent additions, or copies without a product.
        for total in 0..=self.mul[a].at - l + r - (self.mul[b - 1].at + 1) {
            for left in 0..=total.min(self.mul[a].at - l) {
                let right = total - left;
                if right > r - self.mul[b - 1].at - 1 {
                    continue;
                }
                if let Some(f) = self.slice_with(l + left, r - right, mode) {
                    return Some(f);
                }
            }
        }
        None
    }
    pub fn slice(&self, lo: usize, hi: usize) -> Option<Fragment> {
        self.slice_with(lo, hi, 0)
    }
    pub fn slice_with(&self, lo: usize, hi: usize, mode: usize) -> Option<Fragment> {
        self.slice_core::<false>(lo, hi, mode, 0, 0, None)
    }
    fn slice_core<const SPLIT: bool>(
        &self,
        lo: usize,
        hi: usize,
        mode: usize,
        b: usize,
        c: usize,
        priced: Option<(&Program, Slots)>,
    ) -> Option<Fragment> {
        let p = priced.map_or(self.p, |(parent, _)| parent);
        if lo >= hi || hi > p.ops.len() {
            return None;
        }
        let mut raw = Vec::new();
        let mut groups = Vec::new();
        let mut gids = vec![NIL; hi - lo];
        let mut orders = vec![];
        let mut inputs = [NIL; N];
        let mut writes = [NIL; N];
        let mut extras = [NIL; N];
        let mut rmap = [NIL; N];
        let mut bill = 0;
        let mut fee = [0i32; N];
        let external = |u: usize| u < N + lo || SPLIT && (N + b..N + c).contains(&u);
        let fixed =
            |u: usize| self.live[u].1 > hi || SPLIT && (b + 1..=c).contains(&self.live[u].1);
        // The middle region can supply a second independent carrier
        // of a symbol. Keep its aliases separate from earlier carriers.
        let mut labels = std::collections::BTreeMap::new();
        let mut symbol = |mut u: usize| -> Option<usize> {
            if !SPLIT {
                return Some((self.tags[u] & 511) as usize);
            }
            while !external(u) {
                u = p.ops[u - N].a;
            }
            let id = labels.len();
            let idx = *labels.entry(u).or_insert(id);
            (idx < N).then_some(idx)
        };
        for t in (lo..hi).rev() {
            if SPLIT && (b..c).contains(&t) {
                continue;
            }
            let op = p.ops[t];
            let v = t + N;
            let outside = self.live[v].1 > hi || SPLIT && t < b && self.used_inside(v, b, c);
            let raw_copy = op.code == Code::Copy && self.tags[v] >> 31 != 0;
            if raw_copy {
                let x = symbol(v)?;
                if outside {
                    if writes[x] == NIL {
                        writes[x] = v
                    } else if extras[x] != NIL {
                        if !SPLIT && self.alias_slots > 0 {
                            return self.slice_core::<true>(lo, hi, mode, hi, hi, priced);
                        }
                        return None;
                    } else if p.tiers[v] < p.tiers[writes[x]] {
                        extras[x] = writes[x];
                        writes[x] = v
                    } else {
                        extras[x] = v
                    }
                }
            } else {
                bill += p.tiers[v] as i32;
                if outside {
                    gids[t - lo] = groups.len();
                    groups.push(Group {
                        end: v,
                        start: 0,
                        inputs: vec![],
                        jobs: 0,
                        tier: p.tiers[v] as u8,
                        output: self.live[v].1 > p.ops.len(),
                        copied: false,
                        relay: 0,
                    })
                }
                let g = gids[t - lo];
                if g == NIL {
                    return None;
                }
                if op.code != Code::Mul {
                    groups[g].copied |= op.code == Code::Copy;
                    // A unary arithmetic copy belongs to its consumer's
                    // reduction tree. Its old result tier was billed
                    // above. Collapsing the link can save that read.
                    for u in [op.a, op.b] {
                        if !external(u) {
                            gids[u - N - lo] = g
                        } else {
                            groups[g].inputs.push(u)
                        }
                        if op.code == Code::Copy {
                            break;
                        }
                    }
                } else {
                    orders.push((symbol(op.a)?, symbol(op.b)?, g, v))
                }
            }
            if raw_copy || op.code == Code::Mul {
                for u in [op.a, op.b] {
                    let x = symbol(u)?;
                    if external(u) {
                        if inputs[x] != NIL && inputs[x] != u {
                            if !SPLIT && self.alias_slots > 0 {
                                return self.slice_core::<true>(lo, hi, mode, hi, hi, priced);
                            }
                            return None;
                        }
                        inputs[x] = u;
                    }
                    fee[x] += p.tiers[u] as i32;
                    bill += p.tiers[u] as i32;
                    if op.code == Code::Copy {
                        break;
                    }
                }
            }
        }
        let n = orders.len();
        if n == 0 || n > M {
            return None;
        }
        let mut products = vec![];
        let mut initial = State {
            todo: bits(n),
            tails: 0,
            pool: 0,
            mobile: [0; M],
            parts: [0; P],
        };
        let mut base = (n * 2) as i32;
        for (j, (x, y, g, id)) in orders.into_iter().rev().enumerate() {
            groups[g].jobs |= 1 << j;
            for v in [x, y] {
                if rmap[v] == NIL {
                    let u = inputs[v];
                    if u == NIL || raw.len() >= M {
                        return None;
                    }
                    let z = p.tiers[u] as u8;
                    let exit = writes[v];
                    let out = if exit == NIL { 0 } else { p.tiers[exit] as u8 };
                    let fixed = if fixed(u) { z } else { 0 };
                    let m = if fixed == 0 { z } else { 0 };
                    initial.mobile[raw.len()] = m;
                    rmap[v] = raw.len();
                    let mut r = input::Raw::new(u, exit, fixed, out, fee[v]);
                    r.late = self.late;
                    r.forks = self.forks;
                    if extras[v] != NIL {
                        r.secondary = extras[v];
                        r.second = p.tiers[r.secondary] as u8
                    }
                    raw.push(r);
                }
                raw[rmap[v]].jobs |= 1 << j;
            }
            products.push(Product {
                x: rmap[x],
                y: rmap[y],
                g,
                id,
            });
        }
        let mut events = vec![];
        for x in 0..N {
            if rmap[x] != NIL || inputs[x] == NIL && writes[x] == NIL {
                continue;
            }
            let u = inputs[x];
            let v = writes[x];
            if mode & timing::BOUNDARY_COPIES == 0
                || u == NIL
                || v == NIL
                || raw.len() == M
                || groups.len() + events.len() >= M
                || events.len() >= 4
            {
                return None;
            }
            let fixed = if fixed(u) { p.tiers[u] as u8 } else { 0 };
            let entry = if fixed == 0 { p.tiers[u] as u8 } else { 0 };
            let mut r = input::Raw::new(u, v, fixed, p.tiers[v] as u8, fee[x]);
            if extras[x] != NIL {
                r.secondary = extras[x];
                r.second = p.tiers[r.secondary] as u8;
            }
            initial.mobile[raw.len()] = entry + T as u8;
            events.push(raw.len());
            raw.push(r);
        }
        if groups.len() > M {
            return None;
        }
        let mut slot = 0;
        for g in &mut groups {
            if g.jobs == 0
                && (g.inputs.is_empty() || !g.copied && (self.delay == 0 || g.inputs.len() < 2))
            {
                return None;
            }
            g.start = slot;
            g.inputs.sort_by_key(|&u| p.tiers[u]);
            slot += g.inputs.len() + g.jobs.count_ones() as usize;
            if slot > P || slot - g.start > 8 {
                return None;
            }
            for (i, &v) in g.inputs.iter().enumerate() {
                initial.parts[g.start + i] = p.tiers[v] as u8
            }
            base += g.inputs.len() as i32 + g.tier as i32 - 2;
        }
        for (i, r) in raw.iter_mut().enumerate() {
            base += if r.jobs == 0 {
                r.detach(initial.mobile[i] % T as u8)
            } else {
                r.prepare(initial.mobile[i])
            }
        }
        let bindings = if SPLIT && b == hi && c == hi {
            bindings::Groups::new(&self.tags, &raw, self.alias_slots)
        } else {
            None
        };
        Some(Fragment {
            lo,
            hi,
            bill,
            base,
            raw,
            groups,
            products,
            initial,
            free: priced.map_or(self.free[lo], |(_, free)| free),
            delay: self.delay,
            events,
            partials: vec![],
            relays: vec![],
            moves: vec![],
            frozen: None,
            destinations: None,
            bindings,
        })
    }
}
impl Fragment {
    pub fn size(&self) -> usize {
        self.products.len()
    }
    fn move_start(&self) -> usize {
        self.groups.len() + self.events.len() + self.partials.len() + self.relays.len()
    }
    fn tails(&self) -> Mask {
        let count = self.events.len() + self.partials.len() + self.relays.len() + self.moves.len();
        let mut mask = if count == 0 {
            0
        } else {
            bits(count) << self.groups.len()
        };
        for (i, g) in self.groups.iter().enumerate() {
            let terms = g.inputs.len() + g.jobs.count_ones() as usize;
            if g.jobs == 0
                || terms >= 2 && (self.delay == 2 || self.delay == 3 && g.inputs.len() >= 2)
            {
                mask |= 1 << i
            }
        }
        if self.frozen.is_some() {
            mask |= disjoint::BARRIER
        }
        mask
    }
}
pub mod catalog;
pub mod walk;
