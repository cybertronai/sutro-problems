//! Reverse dynamic program with a shortest-path closure at every cut.
//! Raw obligations are one bit per (name, tier). Equal obligations can
//! always share their source. A stationary external carrier is implicit.
//! The fixed part of the capacity profile depends only on the chosen
//! suffix of packets, not on the order in which the suffix was built.
use super::model::{bits, Problem, Read, Step, World, PLANT};
use super::{json, scramble, Code, Config, Op, Program, Value, N, NA, Z};
use std::cmp::Reverse;
use std::collections::{BTreeMap, BinaryHeap, HashMap};
use std::hash::{BuildHasherDefault, Hasher};

#[derive(Default)]
struct IdHasher(u64);
impl Hasher for IdHasher {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write_u64(&mut self, n: u64) {
        self.0 = scramble(n)
    }
    fn write_u128(&mut self, n: u128) {
        self.0 = scramble(n as u64) ^ scramble((n >> 64) as u64).rotate_left(17)
    }
    fn write(&mut self, b: &[u8]) {
        for &v in b {
            self.0 = scramble(self.0 ^ (v as u64))
        }
    }
}
#[derive(Default, Debug)]
pub struct Stats {
    pub states: usize,
    pub arcs: usize,
    pub edges: usize,
    pub cuts: usize,
    pub subsets: usize,
    pub skipped: usize,
    pub clipped: usize,
    pub limited: usize,
    pub peak: usize,
    pub retired: usize,
}
impl Stats {
    pub fn add(&mut self, o: &Self) {
        self.states += o.states;
        self.arcs += o.arcs;
        self.edges += o.edges;
        self.cuts += o.cuts;
        self.subsets += o.subsets;
        self.skipped += o.skipped;
        self.clipped += o.clipped;
        self.limited += o.limited;
        self.peak = self.peak.max(o.peak);
        self.retired += o.retired;
    }
    pub fn json(&self) -> Value {
        json!({"states":self.states,"arcs":self.arcs,"copies":self.edges,"cuts":self.cuts,"subsets":self.subsets,
     "skipped":self.skipped,"clipped":self.clipped,"limited":self.limited,"peak":self.peak,"dominated":self.retired})
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct Path {
    live: u128,
    cost: i32,
    estimate: i32,
    rent: i32,
    copies: u16,
    moved: u16,
    crossed: u16,
    trace: u32,
}
impl Path {
    fn rank(&self) -> (i64, i32, u16, Reverse<u16>) {
        (
            i64::from(self.cost) * 32 + i64::from(self.rent),
            self.cost,
            self.copies,
            Reverse(self.moved),
        )
    }
    fn order(&self, seed: u64) -> (i64, i32, u16, Reverse<u16>, u64) {
        (
            i64::from(self.estimate) * 32 + i64::from(self.rent),
            self.cost,
            self.copies,
            Reverse(self.moved),
            scramble(self.live as u64 ^ (self.live >> 64) as u64 ^ seed),
        )
    }
}
#[derive(Default)]
struct Pool {
    data: Vec<Path>,
    index: HashMap<u128, usize, BuildHasherDefault<IdHasher>>,
}
impl Pool {
    fn put(&mut self, x: Path) -> Option<usize> {
        let idx = *self.index.entry(x.live).or_insert(self.data.len());
        if idx == self.data.len() {
            self.data.push(x);
        } else if self.data[idx].rank() <= x.rank() {
            return None;
        } else {
            self.data[idx] = x
        }
        Some(idx)
    }
    fn dominates(&self, x: Path) -> bool {
        bits(x.live).any(|i| {
            self.index
                .get(&(x.live ^ (1u128 << i)))
                .is_some_and(|&j| self.data[j].rank() <= x.rank())
        })
    }
    fn trim(&mut self, c: &Config, stats: &mut Stats) {
        stats.peak = stats.peak.max(self.data.len());
        if self.data.len() > c.width {
            self.data
                .select_nth_unstable_by_key(c.width, |p| p.order(c.seed));
            self.data.truncate(c.width);
            stats.clipped += 1;
        }
    }
}

#[derive(Default)]
struct Space {
    blocked: u128,
    limits: Vec<(u128, u32)>,
}
impl Space {
    fn new(m: &Problem, w: &World) -> Option<Self> {
        let mut out = Self::default();
        for z in 1..Z {
            let n = w.free[z]
                + match &m.pulse {
                    Some(([a, b], d)) if w.rank >= *a && w.rank < *b => d[z],
                    _ => 0,
                };
            if n < 0 {
                return None;
            }
            let mask = m.slot_mask[z];
            if n == 0 {
                out.blocked |= mask;
            } else if (n as u32) < mask.count_ones() {
                out.limits.push((mask, n as u32))
            }
        }
        Some(out)
    }
    #[inline]
    fn accepts(&self, live: u128) -> bool {
        self.blocked & live == 0
            && self
                .limits
                .iter()
                .all(|&(m, n)| (live & m).count_ones() <= n)
    }
}
#[derive(Clone, Copy, Debug)]
struct Action {
    prev: u32,
    old: u16,
    a: u8,
    b: u8,
    tier: u8,
    place: u8,
}
impl Action {
    fn copy(prev: u32, from: usize, to: usize) -> Self {
        Self {
            prev,
            old: u16::MAX,
            a: from as u8,
            b: to as u8,
            tier: 0,
            place: NA,
        }
    }
    fn old(prev: u32, old: usize, a: u8, b: u8, tier: u8, place: u8) -> Self {
        Self {
            prev,
            old: old as u16,
            a,
            b,
            tier,
            place,
        }
    }
}
pub struct Solution {
    pub gain: i32,
    pub saved: i32,
    pub moved: u16,
    pub crossed: u16,
    launches: Vec<(usize, usize)>,
    actions: Vec<Action>,
}
impl Solution {
    pub fn report(&self, m: &Problem) -> Value {
        let steps = self
            .actions
            .iter()
            .map(|x| {
                if x.old == u16::MAX - 1 {
                    let d = m
                        .dots
                        .iter()
                        .find(|d| d.mask & (1u128 << x.a) != 0)
                        .unwrap();
                    return json!([
                        "output",
                        d.output,
                        m.tier[x.a as usize],
                        m.tier[x.b as usize]
                    ]);
                }
                if x.old == u16::MAX {
                    if let Some(d) = m.dots.iter().find(|d| d.mask & (1u128 << x.a) != 0) {
                        return json!([
                            "partial",
                            d.output,
                            m.tier[x.a as usize],
                            m.tier[x.b as usize]
                        ]);
                    }
                    json!([
                        "copy",
                        m.names[m.location[x.a as usize] as usize],
                        m.tier[x.a as usize],
                        m.tier[x.b as usize]
                    ])
                } else {
                    json!([
                        x.old,
                        ([x.a, x.b].map(|a| if a == NA { 0 } else { m.tier[a as usize] })),
                        x.tier
                    ])
                }
            })
            .collect::<Vec<_>>();
        json!({"cuts":[m.lo,m.hi],"seam":m.seam,"crossed":self.crossed,"launch":self.launches,"core":m.core,"names":m.names,"packets":m.units.len(),"goal":m.goal,"link":m.link.map(|x|[x.pair[0],x.pair[1],m.names[x.group]]),"dots":m.dots.iter().map(|d|d.output).collect::<Vec<_>>(),"baseline":m.baseline,
       "removed":m.removed,"gain":self.gain,"saved":self.saved,"movement":self.moved,"steps":steps})
    }
    pub fn apply(&self, p: &Program, m: &Problem) -> Result<Program, String> {
        let q = self.construct(p, m)?;
        q.addresses()?;
        Ok(q)
    }
    pub fn construct(&self, p: &Program, m: &Problem) -> Result<Program, String> {
        self.mapped(p, m).map(|(q, _)| q)
    }
    pub fn mapped(&self, p: &Program, m: &Problem) -> Result<(Program, Vec<usize>), String> {
        let mut q = Program {
            ops: p.ops[..m.lo].to_vec(),
            tiers: p.tiers[..N + m.lo].to_vec(),
            outputs: vec![],
        };
        let mut map = vec![usize::MAX; p.tiers.len()];
        for (i, x) in map[..N + m.lo].iter_mut().enumerate() {
            *x = i
        }
        let mut slots = m.source;
        let mut redirect = std::array::from_fn::<_, 128, _>(|i| i);
        for &(id, z) in &self.launches {
            q.tiers[id] = z;
        }
        for &a in &self.actions {
            if a.old == u16::MAX - 1 {
                redirect[a.a as usize] = a.b as usize;
            } else if a.old == u16::MAX {
                let src = slots[a.a as usize];
                if src >= q.tiers.len() {
                    return Err("missing prefetch source".into());
                }
                slots[a.b as usize] = q.tiers.len();
                q.ops.push(Op {
                    code: Code::Copy,
                    a: src,
                    b: src,
                });
                q.tiers.push(m.tier[a.b as usize] as usize);
            } else {
                let i = a.old as usize;
                let mut op = p.ops[i];
                let at = |v: usize, id: u8| if id == NA { map[v] } else { slots[id as usize] };
                op.a = at(op.a, a.a);
                op.b = if op.code == Code::Copy {
                    op.a
                } else {
                    at(op.b, a.b)
                };
                if op.a >= q.tiers.len() || op.b >= q.tiers.len() {
                    return Err(format!("missing input at {i}"));
                }
                if a.place != NA {
                    slots[a.place as usize] = q.tiers.len();
                }
                map[N + i] = q.tiers.len();
                q.ops.push(op);
                q.tiers.push(if a.tier > 0 {
                    a.tier as usize
                } else {
                    p.tiers[N + i]
                });
            }
        }
        for &(v, j) in &m.exports {
            let j = redirect[j];
            if slots[j] >= q.tiers.len() {
                return Err("missing prefetch export".into());
            }
            map[v] = slots[j];
        }
        for i in m.hi..p.ops.len() {
            let mut op = p.ops[i];
            op.a = map[op.a];
            op.b = if op.code == Code::Copy {
                op.a
            } else {
                map[op.b]
            };
            map[N + i] = q.tiers.len();
            q.ops.push(op);
            q.tiers.push(p.tiers[N + i]);
        }
        q.outputs = p.outputs.iter().map(|&v| map[v]).collect();
        let actual = p.score() as i32 - q.verify()? as i32;
        if self.gain != actual || p.ops.len() as i32 - q.ops.len() as i32 != self.saved {
            return Err(format!("wrong prediction {} vs {actual}", self.gain));
        }
        Ok((q, map))
    }
}
struct Search<'a> {
    m: &'a Problem,
    c: &'a Config,
    bound: i32,
    record: Vec<Action>,
    stats: &'a mut Stats,
}
impl Search<'_> {
    fn add(&mut self, out: &mut Pool, w: &World, mut p: Path, a: Action) -> Option<usize> {
        self.stats.arcs += 1;
        if self.m.target != 0 && p.live & PLANT != 0 && w.rank + self.c.radius < self.m.target_rank
        {
            return None;
        }
        p.estimate = p.cost + self.m.bound(w, p.live);
        if p.estimate > self.bound {
            return None;
        }
        p.trace = self.record.len() as u32;
        let k = out.put(p)?;
        self.record.push(a);
        Some(k)
    }
    fn close(&mut self, w: &World, arrival: &[Path]) -> Option<Vec<Path>> {
        self.stats.cuts += 1;
        let m = self.m;
        let Some(space) = Space::new(m, w) else {
            return Some(vec![]);
        };
        let mut catalog = Pool::default();
        let mut queue = BinaryHeap::new();
        for &x in arrival {
            if x.estimate > self.bound || !space.accepts(x.live) {
                continue;
            }
            if let Some(i) = catalog.put(x) {
                queue.push(Reverse((x.order(self.c.seed), i)))
            }
        }
        let mut out = Vec::with_capacity(queue.len().min(self.c.width));
        while let Some(Reverse((rank, i))) = queue.pop() {
            let p = catalog.data[i];
            if p.order(self.c.seed) != rank {
                continue;
            }
            if self.c.mode & 1 == 0
                && (m.target == 0 || p.live & PLANT == 0)
                && catalog.dominates(p)
            {
                self.stats.retired += 1;
                continue;
            }
            if out.len() >= self.c.width {
                self.stats.clipped += 1;
                break;
            }
            out.push(p);
            self.stats.states += 1;
            if self.record.len() >= self.c.limit {
                self.stats.limited += 1;
                return None;
            }
            // Arithmetic transfers replace a pending term with another
            // obligation of the same output. Terms never merge here.
            for d in m
                .dots
                .iter()
                .take(if w.relays_open { self.c.relay } else { 0 })
            {
                let active = p.live & d.mask;
                for y in bits(active & (d.last | !(p.live >> 1))) {
                    let less = p.live ^ (1u128 << y);
                    let choices =
                        d.mask & !less & (d.first | (less << 1)) & !space.blocked & !(1u128 << y);
                    for x in bits(choices) {
                        let next = less | (1u128 << x);
                        if !space.accepts(next) {
                            continue;
                        }
                        self.stats.edges += 1;
                        let q = Path {
                            live: next,
                            cost: p.cost + m.tier[x] as i32,
                            copies: p.copies + 1,
                            ..p
                        };
                        if let Some(i) = self.add(&mut catalog, w, q, Action::copy(p.trace, x, y)) {
                            queue.push(Reverse((catalog.data[i].order(self.c.seed), i)));
                        }
                    }
                }
            }
            let forbid = m.forbid[w.rank]
                | if w.linked == 1 && self.c.share > 0 {
                    m.link.unwrap().live
                } else {
                    0
                };
            for y in bits(p.live & m.raw & !forbid) {
                let g = m.groups[m.location[y] as usize];
                let less = p.live ^ (1u128 << y);
                let active = (less | g.fixed) & g.mask;
                let first = active.trailing_zeros();
                // A more expensive new source is dominated by the cheapest
                // already live source, which leaves one fewer obligation.
                let choices = g.mask
                    & !(1u128 << y)
                    & (!space.blocked | g.fixed)
                    & if first >= 127 {
                        u128::MAX
                    } else {
                        (1u128 << (first + 1)) - 1
                    };
                for x in bits(choices) {
                    let bit = 1u128 << x;
                    let mut next = less | (bit & !g.fixed);
                    if m.target & (1u128 << y) != 0
                        && w.rank.abs_diff(m.target_rank) <= self.c.radius
                    {
                        next &= !PLANT;
                    }
                    if !space.accepts(next) {
                        continue;
                    }
                    self.stats.edges += 1;
                    let q = Path {
                        live: next,
                        cost: p.cost + m.tier[x] as i32,
                        copies: p.copies + 1,
                        ..p
                    };
                    if let Some(i) = self.add(&mut catalog, w, q, Action::copy(p.trace, x, y)) {
                        queue.push(Reverse((catalog.data[i].order(self.c.seed), i)))
                    }
                }
            }
        }
        self.stats.peak = self.stats.peak.max(catalog.data.len());
        Some(out)
    }
}

struct Options {
    id: [u8; 32],
    take: [u128; 32],
    fee: [i32; 32],
    n: usize,
}
impl Default for Options {
    fn default() -> Self {
        Self {
            id: [NA; 32],
            take: [0; 32],
            fee: [0; 32],
            n: 0,
        }
    }
}
impl Options {
    fn get(&mut self, m: &Problem, input: Read, live: u128, space: &Space, share: usize) {
        let (g, raw) = match input {
            Read::Raw(i) => (m.groups[i], true),
            Read::Wire(i) => (m.groups[i], false),
            Read::Gate(i) => {
                self.n = usize::from(live & (1u128 << i) == 0);
                self.id[0] = i as u8;
                self.take[0] = 1u128 << i;
                self.fee[0] = 0;
                return;
            }
            Read::Dot(i) => {
                let d = m.dots[i];
                let available = d.mask & !live & (d.first | (live << 1)) & !space.blocked;
                self.n = 0;
                for j in bits(available) {
                    self.id[self.n] = j as u8;
                    self.take[self.n] = 1u128 << j;
                    self.fee[self.n] = m.tier[j] as i32;
                    self.n += 1;
                }
                return;
            }
            _ => {
                self.n = 1;
                self.id[0] = NA;
                self.fee[0] = 0;
                self.take[0] = 0;
                return;
            }
        };
        let prior = (live | g.fixed) & g.mask;
        let lock = share != 0 && m.link.is_some_and(|x| x.live == g.mask);
        let first = if lock { 128 } else { prior.trailing_zeros() };
        let choices = g.mask
            & (if lock { m.slot_mask[share] } else { u128::MAX })
            & (!space.blocked | g.fixed)
            & if first >= 127 {
                u128::MAX
            } else {
                (1u128 << (first + 1)) - 1
            };
        self.n = 0;
        for j in bits(choices) {
            self.id[self.n] = if raw { j as u8 } else { NA };
            self.take[self.n] = (1u128 << j) & !g.fixed;
            self.fee[self.n] = m.tier[j] as i32;
            self.n += 1;
        }
    }
}
impl Search<'_> {
    fn execute(&mut self, w: &mut World, step: &Step, arrival: &[Path]) -> Option<Pool> {
        let mut out = Pool::default();
        if step.free != 0 {
            w.free[step.free] += 1
        }
        w.rank -= usize::from(step.product);
        w.linked -= u8::from(step.linked);
        let share = if step.linked { self.c.share } else { 0 };
        for x in step.beta {
            match x {
                Read::Skip | Read::Gate(_) => (),
                Read::Fixed { tier, later } => {
                    if w.done & later == 0 {
                        w.free[tier] -= 1
                    }
                }
                Read::Wire(_) => w.wire -= 1,
                Read::Dot(g) => {
                    w.pending[g] -= 1;
                    w.wire -= 1
                }
                Read::Raw(g) => w.raw[g] -= 1,
            }
        }
        let m = self.m;
        let Some(space) = Space::new(m, w) else {
            return Some(out);
        };
        let weights = if !m.weights.is_empty() && step.arithmetic {
            w.serial -= 1;
            Some(&m.weights[w.serial])
        } else {
            None
        };
        let born = step.wire.map_or(0, |g| m.groups[g].mask);
        let mut a = Options::default();
        let mut b = Options::default();
        for p in arrival {
            let targets = if let Some(j) = step.gate {
                p.live & (1u128 << j)
            } else if let Some(g) = step.dot {
                let d = m.dots[g];
                d.mask & p.live & (d.last | !(p.live >> 1))
            } else {
                1
            };
            for target in bits(targets) {
                let (remove, tier, place) = if step.dot.is_some() || step.gate.is_some() {
                    (1u128 << target, m.tier[target], target as u8)
                } else if born != 0 {
                    let mask = p.live & born;
                    debug_assert_eq!(mask.count_ones(), 1);
                    (born, m.tier[mask.trailing_zeros() as usize], NA)
                } else {
                    (0, 0, NA)
                };
                let prior = p.live & !remove;
                if !space.accepts(prior) {
                    continue;
                }
                a.get(m, step.beta[0], prior, &space, share);
                let paired = matches!(step.beta[1], Read::Dot(_));
                if !paired {
                    b.get(m, step.beta[1], prior, &space, share);
                }
                for l in 0..a.n {
                    let after = prior | a.take[l];
                    if paired {
                        if !space.accepts(after) {
                            continue;
                        }
                        b.get(m, step.beta[1], after, &space, share);
                    }
                    for r in 0..b.n {
                        if paired && a.fee[l] > b.fee[r] {
                            continue;
                        }
                        let live = after | b.take[r];
                        if !space.accepts(live) {
                            continue;
                        }
                        let mut rent = p.rent;
                        if let Some(weights) = weights {
                            let excess = |z: usize, d: i16| {
                                (live & m.slot_mask[z]).count_ones() as i32
                                    + i32::from(d - w.free[z])
                            };
                            for &(z, k, d) in weights {
                                rent += k * excess(z, d)
                            }
                            for &(z, d) in &m.spill {
                                rent += self.c.spill as i32 * excess(z, d).max(0)
                            }
                        }
                        let s = Path {
                            live,
                            rent,
                            cost: p.cost + a.fee[l] + b.fee[r],
                            ..*p
                        };
                        let op = Action::old(p.trace, step.old, a.id[l], b.id[r], tier, place);
                        self.add(&mut out, w, s, op);
                    }
                }
            }
            if self.record.len() >= self.c.limit {
                self.stats.limited += 1;
                return None;
            }
        }
        Some(out)
    }
    fn sweep(&mut self) -> Option<Solution> {
        let c = self.c;
        let m = self.m;
        let mut fronts = BTreeMap::new();
        let mut root = Pool::default();
        let live = m
            .dock
            .iter()
            .fold(m.ending, |mask, &(j, _)| mask ^ (1u128 << j));
        root.put(Path {
            live,
            estimate: m.bound(&m.initial, live),
            trace: u32::MAX,
            ..Path::default()
        });
        if !m.dock.is_empty() {
            let space = Space::new(m, &m.initial)?;
            for &(old, choices) in &m.dock {
                let mut next = Pool::default();
                for p in root.data {
                    for j in bits(choices) {
                        let live = p.live | (1u128 << j);
                        if !space.accepts(live) {
                            continue;
                        }
                        let cost = p.cost + m.tier[j] as i32;
                        let path = Path {
                            live,
                            cost,
                            estimate: cost + m.bound(&m.initial, live),
                            trace: self.record.len() as u32,
                            ..p
                        };
                        if next.put(path).is_some() {
                            self.record.push(Action::old(
                                p.trace,
                                (u16::MAX - 1) as usize,
                                old as u8,
                                j as u8,
                                0,
                                NA,
                            ));
                            if self.record.len() >= c.limit {
                                self.stats.limited += 1;
                                return None;
                            }
                        }
                    }
                }
                next.trim(c, self.stats);
                root = next;
            }
        }
        fronts.insert(0u64, (m.initial, root));
        let n = m.units.len();
        let all = if n == 64 { u64::MAX } else { (1u64 << n) - 1 };
        for pos in (0..n).rev() {
            let mut next = BTreeMap::new();
            for (done, (world, mut front)) in fronts {
                self.stats.subsets += 1;
                front.trim(c, self.stats);
                let start = self.close(&world, &front.data)?;
                if start.is_empty() {
                    continue;
                }
                let remain = all ^ done;
                let last = 63 - remain.leading_zeros() as usize;
                let low = if last == pos + c.drift {
                    last
                } else {
                    pos.saturating_sub(c.drift)
                };
                for i in (low..=last).rev() {
                    if remain & (1u64 << i) == 0
                        || (i != pos && m.pinned & ((1u64 << i) | (1u64 << pos)) != 0)
                    {
                        continue;
                    }
                    if c.mode & 65536 != 0
                        && m.middle.is_some_and(|mid| {
                            i != mid && (i < mid) == (world.done & (1u64 << mid) == 0)
                        })
                    {
                        continue;
                    }
                    if let Some(link) = m.link {
                        if c.mode & 32 == 0
                            && world.linked == 1
                            && m.products & (1u64 << i) != 0
                            && link.units & (1u64 << i) == 0
                        {
                            continue;
                        }
                    }
                    let u = &m.units[i];
                    if u.uses & remain != 0 {
                        continue;
                    }
                    let mut w = world;
                    w.relays_open =
                        !m.anchored || m.pinned & (1u64 << i) == 0 || m.middle == Some(i);
                    let mut paths = Vec::new();
                    let mut result = Pool::default();
                    for (j, step) in u.steps.iter().rev().enumerate() {
                        result =
                            self.execute(&mut w, step, if j == 0 { &start } else { &paths })?;
                        if result.data.is_empty() {
                            break;
                        }
                        if j + 1 < u.steps.len() {
                            result.trim(c, self.stats);
                            paths = self.close(&w, &result.data)?;
                            if paths.is_empty() {
                                result.data.clear();
                                break;
                            }
                        }
                    }
                    if result.data.is_empty() {
                        continue;
                    }
                    w.done |= 1u64 << i;
                    if u.steps[0].old >= m.core[1] {
                        w.relays_open = true;
                    }
                    let (_, target) = next.entry(w.done).or_insert_with(|| (w, Pool::default()));
                    let crossed = if m.middle.is_some_and(|mid| {
                        i != mid && (i < mid) == (world.done & (1u64 << mid) == 0)
                    }) {
                        u.steps.iter().filter(|s| s.product).count() as u16
                    } else {
                        0
                    };
                    for mut p in result.data {
                        if crossed > 0 {
                            p.crossed += crossed;
                            if m.cross {
                                p.live &= !PLANT;
                            }
                        }
                        debug_assert_eq!(
                            p.live
                                & !(m.raw
                                    | m.terms
                                    | if m.target != 0 || m.cross { PLANT } else { 0 }),
                            0
                        );
                        p.moved += i.abs_diff(pos) as u16;
                        target.put(p);
                    }
                }
            }
            if next.is_empty() {
                return None;
            }
            if next.len() > c.paths {
                let mut classes = next
                    .iter()
                    .map(|(&done, (_, p))| {
                        (p.data.iter().map(|x| x.order(c.seed)).min().unwrap(), done)
                    })
                    .collect::<Vec<_>>();
                classes.sort_unstable();
                self.stats.skipped += classes.len() - c.paths;
                for &(_, done) in &classes[c.paths..] {
                    next.remove(&done);
                }
            }
            fronts = next;
        }
        let (_, (w, mut terminal)) = fronts.pop_first()?;
        debug_assert!(w.raw.iter().all(|&x| x == 0) && w.wire == 0);
        terminal.trim(c, self.stats);
        let end = self.close(&w, &terminal.data)?;
        let path = end
            .into_iter()
            .filter(|x| x.live & !m.inputs == 0 && x.live & m.terms == m.inputs & m.terms)
            .filter(|x| {
                !m.launch
                    || m.groups[..m.names.len()]
                        .iter()
                        .all(|g| (x.live & g.mask).count_ones() == 1)
            })
            .min_by_key(|x| x.rank())?;
        let mut trace = path.trace;
        let mut actions = vec![];
        while trace != u32::MAX {
            let a = self.record[trace as usize];
            actions.push(a);
            trace = a.prev;
        }
        let launches = if m.launch {
            m.names
                .iter()
                .enumerate()
                .map(|(i, &id)| {
                    (
                        id,
                        m.tier[(path.live & m.groups[i].mask).trailing_zeros() as usize] as usize,
                    )
                })
                .collect()
        } else {
            vec![]
        };
        Some(Solution {
            launches,
            gain: m.baseline - path.cost,
            saved: m.removed as i32 - path.copies as i32,
            moved: path.moved,
            crossed: path.crossed,
            actions,
        })
    }
}
pub fn solve(m: &Problem, c: &Config, stats: &mut Stats) -> Option<Solution> {
    let mut s = Search {
        m,
        c,
        bound: m.baseline + c.debt as i32,
        record: vec![],
        stats,
    };
    s.sweep()
}
