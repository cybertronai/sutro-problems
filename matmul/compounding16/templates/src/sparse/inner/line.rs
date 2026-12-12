//! A pair of input trees as a layered graph. A node records the two
//! logical names available at each tier, plus the required color of
//! products whose partner has been seen. The first member of each
//! product pair contributes the row or column price exactly once.
use super::*;
use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};

const EVEN: u64 = u64::MAX / 3;
const FULL: u16 = u16::MAX;
const EMPTY: u8 = u8::MAX;
#[derive(Clone, Copy, Default)]
pub(super) struct Space {
    one: u64,
    two: u64,
}
impl Space {
    fn add(&mut self, z: usize) {
        let key = 3 << (z * 2);
        self.two |= key & self.one;
        self.one |= key;
    }
    // A name can be retained without changing its cost or subsequent
    // options. When a tier shrinks to one slot, either owner may stay.
    fn keep(&self, live: u64, need: u8, dst: u8, mut out: impl FnMut(u64)) {
        let both = live & self.one;
        let clash = both & (both >> 1) & EVEN & !self.two;
        let mut drop = clash;
        loop {
            let new = both & !drop & !((clash ^ drop) << 1);
            if (dst == 0 || new & (1 << dst) != 0)
                && (need & 1 == 0 || new & EVEN != 0)
                && (need & 2 == 0 || new & !EVEN != 0)
            {
                out(new);
            }
            if drop == 0 {
                break;
            }
            drop = (drop - 1) & clash;
        }
    }
}
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd)]
pub(super) enum Kind {
    Fence,
    Insert,
    Copy,
    Product(usize),
}
#[derive(Clone, Copy, Debug)]
pub(super) struct Port {
    pub at: usize,
    pub kind: Kind,
    pub role: u8,
    pub other: u8,
}
impl Port {
    fn time(self) -> usize {
        self.at + usize::from(matches!(self.kind, Kind::Copy | Kind::Product(_)))
    }
}
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Arc {
    pub from: u32,
    pub to: u32,
    pub source: u8,
    pub target: u8,
    pub flip: u8,
}
impl Arc {
    pub fn cost(&self) -> i32 {
        (self.source / 2) as i32
    }
}
struct Layer {
    port: Port,
    mark: u16,
    end: usize,
    edges: Vec<Arc>,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct State {
    live: u64,
    demand: u16,
}
#[derive(Default)]
struct Mixer(u64);
impl Hasher for Mixer {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, b: &[u8]) {
        for v in b {
            self.write_u64(*v as u64);
        }
    }
    fn write_u64(&mut self, z: u64) {
        self.0 = (self.0.rotate_left(21) ^ z).wrapping_mul(0x9e3779b97f4a7c15);
        self.0 ^= self.0 >> 27;
    }
}

pub(super) struct Graph {
    layers: Vec<Layer>,
    pub roots: [usize; 2],
    pub tiers: [usize; 2],
    starts: usize,
    pub nodes: usize,
    pub arcs: usize,
    pub old: i32,
}
fn source(live: u64, color: u8) -> u8 {
    (live & (EVEN << color)).trailing_zeros() as u8
}
impl Graph {
    pub fn build(
        t: &Trace<'_>,
        ix: &Index,
        pair: [usize; 2],
        line: usize,
        c: &Params,
        room: &mut impl FnMut(usize, usize) -> Slots,
        offer: Option<deal::Offer>,
    ) -> Option<Self> {
        let roots = pair.map(|k| {
            if line < 16 {
                16 * line + k
            } else {
                256 + 16 * k + line - 16
            }
        });
        let mut tiers = roots.map(|r| t.p.tiers[r]);
        let mut events = vec![];
        let mut cells = vec![];
        let mut old = 0;
        for (role, r) in roots.into_iter().enumerate() {
            for &v in &ix.aliases[r] {
                let (a, b, _) = t.live[v];
                if let Some(x) = offer.filter(|x| x.v == v) {
                    debug_assert_eq!(x.line, line);
                    if x.a == 0 {
                        tiers[role] = x.dst;
                    }
                    if a < x.a {
                        cells.push((a, x.a, x.z))
                    }
                    if x.b < b {
                        cells.push((x.b, b, x.z))
                    }
                    cells.push((x.a, x.b, x.dst));
                } else {
                    cells.push((a, b, t.p.tiers[v]));
                }
                for &i in &ix.reads[v] {
                    let op = t.p.ops[i];
                    let (kind, other) = if op.code == Code::Mul {
                        let g = (t.tags[N + i] >> 16) as u8;
                        (
                            Kind::Product(usize::from(op.a != v)),
                            if line < 16 { g % 16 } else { g / 16 },
                        )
                    } else {
                        (Kind::Copy, EMPTY)
                    };
                    events.push(Port {
                        at: i,
                        kind,
                        role: role as u8,
                        other,
                    });
                    old += t.p.tiers[v] as i32;
                }
            }
        }
        let last = events.iter().map(|e| e.at).max()?;
        if let Some(x) = offer {
            for at in [x.a, x.b] {
                if at > 0 && at <= last {
                    events.push(Port {
                        at,
                        kind: Kind::Fence,
                        role: 0,
                        other: EMPTY,
                    });
                }
            }
        }
        if c.slots > 0 {
            let mut add = vec![];
            for e in &events {
                let span = if c.slots == 1 { 0 } else { c.slots - 1 };
                for i in e.at.saturating_sub(span.saturating_sub(1))..=(e.at + span).min(last) {
                    add.push(i);
                }
            }
            add.sort_unstable();
            add.dedup();
            events.extend(add.into_iter().map(|at| Port {
                at,
                kind: Kind::Insert,
                role: 0,
                other: EMPTY,
            }));
        }
        events.sort_unstable_by_key(|e| (e.at, e.kind));
        let mut states = Vec::new();
        for bit in 0..=usize::from(c.root && tiers[0] != tiers[1]) {
            states.push(State {
                live: (1 << (tiers[bit] * 2)) | (2 << (tiers[bit ^ 1] * 2)),
                demand: 0,
            });
        }
        let starts = states.len();
        let mut offset = 0;
        let mut nodes = starts;
        let mut arcs = 0;
        let mut layers = Vec::with_capacity(events.len());
        let mut open = 0;
        let mut seen = 0;
        for (idx, &port) in events.iter().enumerate() {
            let now = port.time();
            let next = events
                .get(idx + 1)
                .map_or(now + 1, |e| e.time() + usize::from(e.kind == Kind::Insert))
                .max(now + 1);
            let mut space = Space::default();
            for &(a, b, z) in &cells {
                if a <= now && now < b {
                    space.add(z)
                }
            }
            if c.spare > 0 && idx + 1 < events.len() {
                let extra = room(now, next);
                for (z, &n) in extra.iter().enumerate().take(c.spare + 1).skip(1) {
                    for _ in 0..n.min(2) {
                        space.add(z)
                    }
                }
            }
            let bit = if port.other == EMPTY {
                0
            } else {
                1u16 << port.other
            };
            let mark = bit & !seen;
            let after = open ^ bit;
            seen |= bit;
            let base = nodes;
            let mut keys = HashMap::<State, u32, BuildHasherDefault<Mixer>>::default();
            let mut names = vec![];
            let mut edges = vec![];
            for (j, &State { live, demand }) in states.iter().enumerate() {
                let mut offer = |demand: u16, live: u64, source: u8, target: u8, flip: u8| {
                    let need = if seen != FULL {
                        3
                    } else {
                        u8::from((after & !demand) != 0) | (2 * u8::from(demand != 0))
                    };
                    space.keep(live, need, target, |live| {
                        let state = State { live, demand };
                        let to = *keys.entry(state).or_insert_with(|| {
                            let id = (base + names.len()) as u32;
                            names.push(state);
                            id
                        });
                        edges.push(Arc {
                            from: (offset + j) as u32,
                            to,
                            source,
                            target,
                            flip,
                        });
                    })
                };
                if bit != 0 {
                    for role in 0..=1 {
                        if mark == 0 && role != u8::from(demand & bit != 0) {
                            continue;
                        }
                        let src = source(live, role);
                        if src == 64 {
                            continue;
                        }
                        let d = (demand & !bit) | if mark != 0 && role == 0 { bit } else { 0 };
                        offer(d, live, src, 0, role ^ port.role);
                    }
                } else {
                    offer(demand, live, 0, 0, 0);
                    if port.kind == Kind::Fence {
                        continue;
                    }
                    let mut allowed = space.one & !live;
                    if port.kind == Kind::Insert && c.cheap < K - 1 {
                        allowed &= (1u64 << (2 * (c.cheap + 1))) - 1;
                    }
                    while allowed != 0 {
                        let dst = allowed.trailing_zeros() as u8;
                        allowed &= allowed - 1;
                        let src = source(live, dst & 1);
                        if src < 64 {
                            offer(demand, live | (1 << dst), src, dst, 0)
                        }
                    }
                }
            }
            arcs += edges.len();
            nodes += names.len();
            if names.is_empty() || nodes > c.graph || arcs > 8 * c.graph {
                return None;
            }
            layers.push(Layer {
                port,
                mark,
                end: nodes,
                edges,
            });
            states = names;
            offset = base;
            open = after;
        }
        debug_assert_eq!((seen, open), (FULL, 0));
        Some(Self {
            layers,
            roots,
            tiers,
            starts,
            nodes,
            arcs,
            old,
        })
    }
}

#[derive(Default)]
pub(super) struct Work {
    left: Vec<i32>,
    right: Vec<i32>,
    prev: Vec<usize>,
}
#[derive(Clone, Copy, Debug)]
pub(super) struct Cost {
    pub best: i32,
    pub forced: [[i32; 2]; 16],
}
impl Default for Cost {
    fn default() -> Self {
        Self {
            best: INF,
            forced: [[INF; 2]; 16],
        }
    }
}
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Fix {
    pub known: u16,
    pub value: u16,
}
impl Fix {
    pub fn assign(&mut self, bit: usize, v: usize) {
        self.known |= 1 << bit;
        self.value = (self.value & !(1 << bit)) | ((v as u16) << bit);
    }
}
pub(super) struct Choice {
    pub shift: usize,
    pub edges: Vec<(Port, Arc)>,
    pub price: i32,
    pub mask: u16,
}
impl Graph {
    pub fn evaluate(&self, f: Fix, weights: &[i32; 16], w: &mut Work, trace: bool) -> Cost {
        w.left.clear();
        w.left.resize(self.nodes, INF);
        w.left[..self.starts].fill(0);
        if trace {
            w.prev.resize(self.nodes, 0)
        }
        for layer in &self.layers {
            let mark = layer.mark;
            let free = mark & f.known == 0;
            let wanted = u8::from(f.value & mark != 0);
            let weight = if mark != 0 {
                weights[layer.port.other as usize]
            } else {
                0
            };
            for (k, e) in layer.edges.iter().enumerate() {
                if !free && wanted != e.flip {
                    continue;
                }
                let old = w.left[e.from as usize];
                if old >= INF {
                    continue;
                }
                let price = old + e.cost() * SCALE + weight * e.flip as i32;
                let dst = e.to as usize;
                if price < w.left[dst] {
                    w.left[dst] = price;
                    if trace {
                        w.prev[dst] = k
                    }
                }
            }
        }
        let last = self.layers[self.layers.len() - 2].end;
        let mut result = Cost {
            best: *w.left[last..].iter().min().unwrap() - self.old * SCALE,
            ..Cost::default()
        };
        if result.best > INF / 2 {
            return Cost::default();
        }
        if trace {
            return result;
        }
        w.right.clear();
        w.right.resize(self.nodes, INF);
        w.right[last..].fill(0);
        for layer in self.layers.iter().rev() {
            let mark = layer.mark;
            let free = mark & f.known == 0;
            let wanted = u8::from(f.value & mark != 0);
            let weight = if mark != 0 {
                weights[layer.port.other as usize]
            } else {
                0
            };
            for e in &layer.edges {
                if !free && wanted != e.flip {
                    continue;
                }
                let new = w.right[e.to as usize];
                if new >= INF {
                    continue;
                }
                let tail = new + e.cost() * SCALE + weight * e.flip as i32;
                let src = e.from as usize;
                w.right[src] = w.right[src].min(tail);
                if mark != 0 && w.left[src] < INF {
                    let price = w.left[src] + tail - self.old * SCALE;
                    let best = &mut result.forced[layer.port.other as usize][e.flip as usize];
                    *best = (*best).min(price);
                }
            }
        }
        result
    }
    pub fn recover(&self, f: Fix, w: &mut Work) -> Option<Choice> {
        let cost = self.evaluate(f, &[0; 16], w, true);
        if cost.best >= INF {
            return None;
        }
        let last = self.layers[self.layers.len() - 2].end;
        let mut cursor = (last..self.nodes).min_by_key(|&u| w.left[u])?;
        let mut mask = 0;
        let mut edges = vec![];
        for layer in self.layers.iter().rev() {
            let e = layer.edges[w.prev[cursor]];
            debug_assert_eq!(e.to as usize, cursor);
            if layer.mark != 0 && e.flip != 0 {
                mask |= layer.mark
            }
            edges.push((layer.port, e));
            cursor = e.from as usize;
        }
        edges.reverse();
        Some(Choice {
            edges,
            shift: cursor,
            mask,
            price: cost.best / SCALE,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn conditional_minima_match_exhaustive_masks() {
        let p = crate::sparse::tests::seed();
        let t = Trace::staged(&p).unwrap();
        let ix = Index::new(&t);
        let settings = Params {
            slots: 1,
            graph: 150_000,
            ..Params::default()
        };
        let mut work = Work::default();
        for row in [0, 3, 10, 16, 23, 31] {
            let g = Graph::build(
                &t,
                &ix,
                [0, 1],
                row,
                &settings,
                &mut |_, _| unreachable!(),
                None,
            )
            .unwrap();
            let price = std::array::from_fn(|i| (i as i32 * 37 + row as i32 * 713) % 311 - 155);
            let f = Fix {
                known: !7,
                value: 0,
            };
            let free = g.evaluate(f, &price, &mut work, false);
            let mut independent = Cost::default();
            for bits in 0..8 {
                let fixed = Fix {
                    known: u16::MAX,
                    value: bits,
                };
                let expected = g.evaluate(fixed, &price, &mut work, false).best;
                let Some(plan) = g.recover(fixed, &mut work) else {
                    assert_eq!(expected, INF);
                    continue;
                };
                assert_eq!(plan.mask, bits);
                let read = plan.edges.iter().map(|(_, e)| e.cost()).sum::<i32>();
                assert_eq!(plan.price, read - g.old);
                let tax = price
                    .iter()
                    .enumerate()
                    .map(|(i, &weight)| weight * i32::from(bits >> i & 1))
                    .sum::<i32>();
                assert_eq!(expected, plan.price * SCALE + tax);
                independent.best = independent.best.min(expected);
                for i in 0..16 {
                    let j = ((bits >> i) & 1) as usize;
                    independent.forced[i][j] = independent.forced[i][j].min(expected);
                }
            }
            assert_eq!(free.best, independent.best);
            assert_eq!(free.forced, independent.forced);
        }
    }
}
