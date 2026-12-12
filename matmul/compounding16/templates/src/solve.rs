//! Dynamic assignment of concrete output labels to template slots.
//! Once a pattern group finishes, only the set of unused products and
//! the remaining live interface matter. Equal states merge immediately.
use crate::carrier::Route;
use crate::model::{Mode, Order};
use crate::trace::Tile;
use crate::{Slots, K, MAX};
use serde_json::{json, Value};

#[derive(Clone, Copy, Debug)]
pub struct Settings {
    pub beam: usize,
    pub extra: i32,
    pub choices: usize,
    pub jitter: i32,
    pub pressure: i32,
    pub seed: u64,
}
#[derive(Clone, Copy, Debug, Default)]
pub struct Stats {
    pub queries: usize,
    pub expanded: usize,
    pub generated: usize,
    pub duplicates: usize,
    pub cuts: usize,
    pub finishes: usize,
    pub records: usize,
}
impl Stats {
    pub fn json(&self) -> Value {
        json!({"queries":self.queries,"expanded":self.expanded,"generated":self.generated,"duplicates":self.duplicates,"limited":self.cuts,"finishes":self.finishes,"strict":self.records})
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Key {
    todo: u32,
    open: [u8; MAX],
    raw: [u8; MAX * 2],
    parts: [u8; MAX * 2],
}
fn mix(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58476d1ce4e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}
impl Key {
    #[inline]
    fn hash(&self) -> u64 {
        let mut h = self.todo as u64;
        for a in [&self.open[..], &self.raw[..], &self.parts[..]] {
            for t in a.chunks_exact(8) {
                h = (h ^ u64::from_le_bytes(t.try_into().unwrap())).wrapping_mul(0x9e3779b97f4a7c15)
            }
        }
        mix(h)
    }
}
#[derive(Clone, Copy, Debug, Default)]
pub struct Step {
    pub id: u8,
    pub rev: bool,
    pub left: u16,
    pub right: u16,
    pub merge: u8,
    pub first: u8,
    pub dst: u8,
}
#[derive(Clone, Copy, Debug, Default)]
struct Link {
    parent: usize,
    step: Step,
}
#[derive(Clone, Copy)]
struct Node {
    key: Key,
    free: Slots,
    cost: i32,
    rank: i32,
    link: Link,
}
#[derive(Clone, Debug)]
pub struct Plan {
    pub gain: i32,
    pub steps: Vec<Step>,
    pub donor: usize,
    pub mode: Mode,
}
struct OfferSet {
    keys: Vec<(u64, usize, u32)>,
    epoch: u32,
    data: Vec<Node>,
    cfg: Settings,
    bound: i32,
}
impl OfferSet {
    fn prepare(&mut self, cfg: Settings) {
        let n = (cfg.beam * 8).next_power_of_two();
        if self.keys.len() != n {
            self.keys = vec![(0, 0, 0); n];
            self.epoch = 0
        }
        self.data.clear();
        self.cfg = cfg;
        self.reset()
    }
    fn reset(&mut self) {
        if self.epoch == u32::MAX {
            self.keys.fill((0, 0, 0));
            self.epoch = 0
        }
        self.epoch += 1;
        self.bound = i32::MAX
    }
    fn trim(&mut self, stats: &mut Stats) {
        if self.data.len() <= self.cfg.beam {
            return;
        }
        stats.cuts += 1;
        let b = self.cfg.beam;
        self.data.select_nth_unstable_by_key(b, |v| v.rank);
        self.data.truncate(b);
        self.reset();
        for (i, node) in self.data.iter().enumerate() {
            let h = node.key.hash();
            let m = self.keys.len() - 1;
            let mut at = h as usize & m;
            while self.keys[at].2 == self.epoch {
                at = (at + 1) & m
            }
            self.keys[at] = (h, i, self.epoch);
        }
        self.bound = self.data.iter().map(|n| n.rank).max().unwrap()
    }
    #[inline]
    fn offer(&mut self, mut node: Node, stats: &mut Stats) {
        stats.generated += 1;
        let f = node.free;
        node.rank = 100 * node.cost - self.cfg.pressure * (3 * i32::from(f[1]) + i32::from(f[2]));
        if node.rank > self.bound {
            return;
        }
        let h = node.key.hash();
        if self.cfg.jitter != 0 {
            node.rank += (mix(h ^ self.cfg.seed) % (self.cfg.jitter as u64 + 1)) as i32;
            if node.rank > self.bound {
                return;
            }
        }
        let m = self.keys.len() - 1;
        let mut at = h as usize & m;
        loop {
            let (other, i, e) = self.keys[at];
            if e != self.epoch {
                self.keys[at] = (h, self.data.len(), self.epoch);
                self.data.push(node);
                if self.data.len() >= 4 * self.cfg.beam {
                    self.trim(stats)
                }
                return;
            }
            if h == other && self.data[i].key == node.key {
                stats.duplicates += 1;
                debug_assert_eq!(self.data[i].free, node.free);
                if self.data[i].cost > node.cost {
                    self.data[i] = node
                }
                return;
            }
            at = (at + 1) & m
        }
    }
}
#[derive(Default)]
pub struct Engine {
    front: Vec<Node>,
    queue: Option<OfferSet>,
    paths: Vec<Vec<Link>>,
    pub stats: Stats,
}
impl Engine {
    pub fn search(&mut self, t: &Tile, order: &Order, cfg: Settings) -> Option<Plan> {
        let cap = t.ceiling(cfg.extra);
        self.stats.queries += 1;
        if cap < 0 {
            return None;
        }
        let q = self.queue.get_or_insert_with(|| OfferSet {
            keys: vec![],
            epoch: 0,
            data: vec![],
            cfg,
            bound: i32::MAX,
        });
        q.prepare(cfg);
        let mut key = Key {
            todo: t.visibility(),
            open: [0; MAX],
            raw: [0; 2 * MAX],
            parts: t.parts,
        };
        for (i, r) in t.raw.iter().enumerate() {
            key.raw[i] = r.policy.initial
        }
        self.front.clear();
        self.front.push(Node {
            key,
            free: t.free,
            cost: 0,
            rank: 0,
            link: Link::default(),
        });
        let any = matches!(order.mode, Mode::Any);
        for (ix, &(item, subset)) in order.steps.iter().enumerate() {
            q.reset();
            q.data.clear();
            for (prev, &node) in self.front.iter().enumerate() {
                self.stats.expanded += 1;
                let label = item.id as usize;
                let mut allowed = node.key.todo & subset;
                if !any && !item.first {
                    allowed &= t.groups[node.key.open[label] as usize].mask
                }
                while allowed != 0 {
                    let i = allowed.trailing_zeros() as usize;
                    allowed &= allowed - 1;
                    let task = t.tasks[i];
                    let g = &t.groups[task.row];
                    if !any && item.first && node.key.todo & g.mask != g.mask {
                        continue;
                    }
                    let mut v = node;
                    if !any {
                        v.key.open[label] = if item.last { 0 } else { task.row as u8 }
                    }
                    v.key.todo ^= 1u32 << i;
                    v.link = Link {
                        parent: prev,
                        step: Step {
                            id: i as u8,
                            ..Step::default()
                        },
                    };
                    let possibilities = |j: usize| {
                        let r = &t.raw[j];
                        let n = (r.mask & node.key.todo).count_ones() as usize;
                        r.policy.offers(n, node.key.raw[j])
                    };
                    let l = possibilities(task.a);
                    let r = possibilities(task.b);
                    for (a, &x) in l.iter().enumerate() {
                        if v.cost + x.extra > cap {
                            break;
                        }
                        for (b, &y) in r.iter().enumerate() {
                            let cost = v.cost + x.extra + y.extra;
                            if cost > cap {
                                break;
                            }
                            let mut u = v;
                            if let Some((free, rev)) = pair(u.free, x, y) {
                                u.free = free;
                                u.cost = cost;
                                u.key.raw[task.a] = x.next;
                                u.key.raw[task.b] = y.next;
                                u.link.step.left = a as u16;
                                u.link.step.right = b as u16;
                                u.link.step.rev = rev;
                                merge(t, task.row, u, cap, q, &mut self.stats)
                            }
                        }
                    }
                }
            }
            q.trim(&mut self.stats);
            if q.data.is_empty() {
                return None;
            }
            if self.paths.len() <= ix {
                self.paths.push(vec![])
            }
            self.paths[ix].clear();
            self.paths[ix].extend(q.data.iter().map(|e| e.link));
            std::mem::swap(&mut self.front, &mut q.data);
        }
        let (mut index, last) = self
            .front
            .iter()
            .enumerate()
            .min_by_key(|(_, node)| node.cost)?;
        debug_assert_eq!(last.key.todo, 0);
        let gain = t.paid - t.lower - last.cost;
        self.stats.finishes += 1;
        if gain > 0 {
            self.stats.records += 1
        }
        let mut steps = Vec::with_capacity(t.tasks.len());
        for j in (0..t.tasks.len()).rev() {
            let link = self.paths[j][index];
            steps.push(link.step);
            index = link.parent;
        }
        steps.reverse();
        Some(Plan {
            gain,
            steps,
            donor: order.source,
            mode: order.mode,
        })
    }
}
#[inline]
fn pair(room: Slots, a: Route, b: Route) -> Option<(Slots, bool)> {
    let mut free = room;
    let rev = if a.use_slots(&mut free) && b.use_slots(&mut free) {
        false
    } else {
        if a.count == 0 || b.count == 0 {
            return None;
        }
        free = room;
        if b.use_slots(&mut free) && a.use_slots(&mut free) {
            true
        } else {
            return None;
        }
    };
    if a.retire > 0 {
        free[a.retire as usize] += 1
    }
    if b.retire > 0 {
        free[b.retire as usize] += 1
    }
    Some((free, rev))
}
/// Before the held result, all operations in a reduction chain are
/// single-use. The cheapest reserve just released is always available to
/// the following transient. Each selected predecessor is consumed once.
#[inline]
fn merge(t: &Tile, gid: usize, node: Node, cap: i32, q: &mut OfferSet, stats: &mut Stats) {
    let g = &t.groups[gid];
    let final_term = node.key.todo & g.mask == 0;
    let first = (1..K).find(|&z| node.free[z] > 0);
    let Some(first) = first else { return };
    let start = g.start;
    let len = node.key.parts[start..]
        .iter()
        .take_while(|&&z| z > 0)
        .count();
    let all = (1usize << len) - 1;
    let mut mask = all;
    loop {
        let mut n = node;
        let mut pos = start;
        let mut x = first;
        let mut ok = true;
        for i in 0..len {
            let z = node.key.parts[start + i];
            if mask & (1 << i) != 0 {
                if i > 0 && z == node.key.parts[start + i - 1] && mask & (1 << (i - 1)) == 0 {
                    ok = false;
                    break;
                }
                n.cost += x as i32 - 1;
                n.free[z as usize] += 1;
                x = x.min(z as usize);
            } else {
                n.key.parts[pos] = z;
                pos += 1
            }
        }
        if ok && n.cost <= cap {
            n.key.parts[pos..start + len].fill(0);
            n.link.step.merge = mask as u8;
            n.link.step.first = first as u8;
            if final_term {
                if n.free[g.dst as usize] > 0 {
                    n.free[g.dst as usize] -= 1;
                    n.link.step.dst = g.dst;
                    q.offer(n, stats)
                }
            } else {
                let mut used = 0;
                for z in 1..K {
                    if n.cost + z as i32 - 1 > cap {
                        break;
                    }
                    if n.free[z] <= 0 {
                        continue;
                    }
                    let mut m = n;
                    m.free[z] -= 1;
                    m.cost += z as i32 - 1;
                    m.link.step.dst = z as u8;
                    let at = start + m.key.parts[start..pos].partition_point(|&v| v <= z as u8);
                    m.key.parts.copy_within(at..pos, at + 1);
                    m.key.parts[at] = z as u8;
                    q.offer(m, stats);
                    used += 1;
                    if used == q.cfg.choices {
                        break;
                    }
                }
            }
        }
        if final_term || mask == 0 {
            break;
        }
        mask -= 1;
    }
}
