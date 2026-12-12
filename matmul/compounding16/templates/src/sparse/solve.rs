use super::*;
use crate::carrier::Route;
use crate::solve::Settings;
use calendar::{before, close};
use std::cmp::Reverse;

#[derive(Clone, Copy, Debug)]
pub(super) struct Config {
    pub cfg: Settings,
    pub guide: i32,
    pub time: i32,
    pub span: usize,
    pub lock: bool,
    pub pairs: usize,
    pub donor: i32,
    pub credits: u8,
    pub internal: bool,
}
#[derive(Default)]
pub(super) struct Stats {
    pub calls: usize,
    pub expanded: usize,
    pub generated: usize,
    pub dominated: usize,
    pub limited: usize,
    pub reached: usize,
    pub completed: usize,
}
impl Stats {
    pub fn json(&self) -> Value {
        json!({"calls":self.calls,"expanded":self.expanded,"generated":self.generated,
            "dominated":self.dominated,"limited":self.limited,"times":self.reached,"completed":self.completed})
    }
}
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Action {
    pub kind: u8, // 0 adds two live parts, 1 or 2 multiplies with a copy order.
    pub id: u8,
    pub i: u16,
    pub j: u16,
    pub z: u8,
}
#[derive(Clone, Copy, Default)]
struct Link {
    parent: usize,
    action: Action,
    arrivals: Times,
}
#[derive(Clone, Copy)]
struct Node {
    key: Key,
    used: Slots,
    reach: Times,
    cost: i32,
    guide: i32,
    rank: i32,
    moved: usize,
    discord: i32,
    link: Link,
}
pub(super) struct Plan {
    pub gain: i32,
    pub moves: Vec<(usize, Action)>,
    pub inversions: usize,
    pub discord: i32,
}
fn mix(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}
impl Key {
    fn hash(&self) -> u64 {
        let mut h = self.todo as u64 ^ self.pending.rotate_left(20) ^ ((self.credits as u64) << 56);
        for chunk in self.raw.chunks_exact(8).chain(self.parts.chunks_exact(8)) {
            h = (h ^ u64::from_le_bytes(chunk.try_into().unwrap()))
                .wrapping_mul(0x9e3779b97f4a7c15);
        }
        mix(h)
    }
}
#[derive(Default)]
struct Frontier {
    slots: Vec<(u64, usize, usize)>,
    epoch: usize,
    values: Vec<Node>,
    width: usize,
    limit: i32,
}
impl Frontier {
    fn reset(&mut self, width: usize) {
        self.width = width;
        let size = (width * 8).next_power_of_two();
        self.slots.resize(size, (0, 0, 0));
        self.epoch += 1;
        self.values.clear();
        self.limit = i32::MAX;
    }
    fn trim(&mut self, stats: &mut Stats) {
        if self.values.len() <= self.width {
            return;
        }
        stats.limited += 1;
        self.values
            .select_nth_unstable_by_key(self.width, |x| x.rank);
        self.values.truncate(self.width);
        self.limit = self.values.iter().map(|x| x.rank).max().unwrap();
        self.epoch += 1;
        let m = self.slots.len() - 1;
        for (i, x) in self.values.iter().enumerate() {
            let h = x.key.hash();
            let mut j = h as usize & m;
            while self.slots[j].2 == self.epoch {
                j = (j + 1) & m
            }
            self.slots[j] = (h, i, self.epoch)
        }
    }
    fn push(&mut self, node: Node, h: u64, stats: &mut Stats) {
        let m = self.slots.len() - 1;
        let mut j = h as usize & m;
        loop {
            let (prior, i, tick) = self.slots[j];
            if tick != self.epoch {
                self.slots[j] = (h, self.values.len(), self.epoch);
                self.values.push(node);
                if self.values.len() >= 4 * self.width {
                    self.trim(stats)
                }
                return;
            }
            if h == prior {
                let old = &mut self.values[i];
                if old.key == node.key {
                    debug_assert_eq!(old.used, node.used);
                    let old_key = (old.cost, old.discord, Reverse(old.moved));
                    let new_key = (node.cost, node.discord, Reverse(node.moved));
                    // Two disjoint feasible time ranges can lead to different
                    // continuations even for identical pending values.
                    if old_key <= new_key && node.reach & !old.reach == 0 {
                        stats.dominated += 1;
                        return;
                    }
                    if new_key <= old_key && old.reach & !node.reach == 0 {
                        *old = node;
                        stats.dominated += 1;
                        return;
                    }
                }
            }
            j = (j + 1) & m;
        }
    }
}
struct Layer<'a> {
    w: &'a Window,
    cfg: Config,
    cap: i32,
    final_step: bool,
    stats: &'a mut Stats,
    out: &'a mut Frontier,
}
impl Layer<'_> {
    fn offer(&mut self, mut x: Node) {
        self.stats.generated += 1;
        if x.cost + x.key.credits as i32 > self.cap {
            return;
        }
        let cal = &self.w.calendar;
        let c = self.cfg;
        let base = 100 * x.cost - c.guide * x.guide / 100 + c.donor * x.discord;
        if base - 3 * c.cfg.pressure.max(0) - 7 * c.time.max(0) > self.out.limit {
            return;
        }
        let h = x.key.hash();
        let noise = if c.cfg.jitter != 0 {
            (mix(h ^ c.cfg.seed) % (c.cfg.jitter as u64 + 1)) as i32
        } else {
            0
        };
        let legal = if x.reach == cal.all {
            cal.all
        } else {
            cal.legal(&x.key, &x.used)
        };
        debug_assert_eq!(x.reach & !legal, 0);
        x.link.arrivals = x.reach;
        if x.reach != cal.all {
            x.reach = close(x.reach, legal) & self.w.grid.open
        }
        if self.final_step {
            if x.reach & cal.end == 0 || x.key.pending != 0 || x.key.credits != 0 || x.key.todo != 0
            {
                return;
            }
            x.rank = x.cost * 100000 + x.discord * 200 - x.moved as i32;
        } else {
            let avail = |z: usize| i32::from(cal.fits(x.key.todo, z, x.used[z] + 1) & x.reach != 0);
            let room = 2 * avail(1) + avail(2);
            x.rank =
                base + noise - c.cfg.pressure * room - c.time * x.reach.count_ones().ilog2() as i32;
        }
        if x.rank <= self.out.limit {
            self.stats.reached += x.reach.count_ones() as usize;
            self.out.push(x, h, self.stats)
        }
    }
    /// At each gap, try the cheapest few tiers which fit there. A tier
    /// that is cheap at the start can be impossible at the other end.
    fn deposit(&mut self, mut x: Node, g: usize, n: usize) {
        let row = &self.w.groups[g];
        x.guide += row.guide;
        let final_value = x.key.todo & row.mask == 0 && n == 0;
        if final_value {
            x.reach &= row.finish;
            if x.reach == 0 {
                return;
            }
        }
        // A final result can wait in a cheap temporary slot while a
        // different instruction vacates its required outgoing tier.
        if final_value && x.key.credits > 0 {
            let end = (self.cap - x.cost).min(K as i32 - 1) as usize;
            for z in 1..=end {
                if z == row.z as usize {
                    continue;
                }
                let times = x.reach & self.w.calendar.fits(x.key.todo, z, x.used[z] + 1);
                if times == 0 {
                    continue;
                }
                let mut y = x;
                y.reach = times;
                y.used[z] += 1;
                y.cost += z as i32;
                y.key.credits -= 1;
                y.key.pending |= 1u64 << g;
                row.put(&mut y.key, n, z as u8);
                y.link.action.z = z as u8;
                self.offer(y)
            }
        }
        let (first, last) = if final_value {
            (row.z as usize, row.z as usize)
        } else {
            (1, (self.cap - x.cost + 1).min(K as i32 - 1) as usize)
        };
        let count = self.cfg.cfg.choices.min(6);
        let mut open = [x.reach; 6];
        for z in first..=last {
            let valid = self.w.calendar.fits(x.key.todo, z, x.used[z] + 1);
            let times = open[count - 1] & valid;
            if times == 0 {
                continue;
            }
            let mut child = x;
            child.used[z] += 1;
            child.link.action.z = z as u8;
            child.reach = times;
            row.put(&mut child.key, n, z as u8);
            if !final_value {
                child.cost += z as i32 - 1
            }
            self.offer(child);
            for i in (1..count).rev() {
                open[i] &= !valid | open[i - 1]
            }
            open[0] &= !valid;
            if open[count - 1] == 0 {
                break;
            }
        }
    }
    fn load(&self, x: &mut Node, route: &Route) -> bool {
        for c in &route.up[..route.count as usize] {
            if c.take != 0 {
                x.used[c.take as usize] -= 1
            }
            let z = c.z as usize;
            x.used[z] += 1;
            x.reach &= self.w.calendar.fits(x.key.todo, z, x.used[z]);
            if x.reach == 0 {
                return false;
            }
        }
        true
    }
    fn copy(&mut self, x: Node, job: usize, times: Times) {
        let t = &self.w.tasks[job];
        let r = &self.w.raw[t.x];
        let n = (r.mask & x.key.todo).count_ones() as usize;
        let z = t.copy_tier as usize;
        for (i, u) in r.policy.offers(n, x.key.raw[t.x]).iter().enumerate() {
            if x.cost + u.extra > self.cap {
                break;
            }
            let mut y = x;
            y.reach = times;
            if !self.load(&mut y, u) {
                continue;
            }
            if u.retire != 0 {
                y.used[u.retire as usize] -= 1
            }
            y.cost += u.extra;
            y.moved += (y.key.todo & t.prior).count_ones() as usize;
            y.key.todo ^= 1 << job;
            y.key.raw[t.x] = u.next;
            y.guide += t.guide;
            y.link.action = Action {
                kind: 3,
                id: job as u8,
                i: i as u16,
                j: 0,
                z: t.copy_tier,
            };
            y.used[z] += 1;
            y.reach &= self.w.calendar.fits(y.key.todo, z, y.used[z]);
            if y.reach != 0 {
                self.offer(y)
            }
        }
    }
    fn mul(&mut self, x: Node, job: usize) {
        let t = &self.w.tasks[job];
        let mut times = x.reach & t.available;
        if self.cfg.lock {
            let tick = self.w.fixed.partition_point(|&v| v < t.op);
            times &= 1 << self.w.grid.position(tick)
        }
        if times == 0 || t.requires & x.key.todo != 0 {
            return;
        }
        if t.copy_tier != 0 {
            return self.copy(x, job, times);
        }
        let a = &self.w.raw[t.x];
        let b = &self.w.raw[t.y];
        let n = a.mask & x.key.todo;
        let m = b.mask & x.key.todo;
        let rx = a.policy.offers(n.count_ones() as usize, x.key.raw[t.x]);
        let ry = b.policy.offers(m.count_ones() as usize, x.key.raw[t.y]);
        let g = &self.w.groups[t.g];
        let parts = g.count(&x.key);
        for (i, u) in rx.iter().enumerate() {
            if x.cost + u.extra > self.cap {
                break;
            }
            for (j, v) in ry.iter().enumerate() {
                if x.cost + u.extra + v.extra > self.cap {
                    break;
                }
                for rev in 0..=u8::from(u.count > 0 && v.count > 0) {
                    let mut y = x;
                    y.reach = times;
                    let (l, r) = if rev == 0 { (u, v) } else { (v, u) };
                    if !self.load(&mut y, l) || !self.load(&mut y, r) {
                        continue;
                    }
                    for q in [l, r] {
                        if q.retire != 0 {
                            y.used[q.retire as usize] -= 1
                        }
                    }
                    y.cost += u.extra + v.extra;
                    y.discord += (y.key.todo & t.leads).count_ones() as i32;
                    y.moved += (y.key.todo & t.prior).count_ones() as usize;
                    y.key.todo ^= 1 << job;
                    y.key.raw[t.x] = u.next;
                    y.key.raw[t.y] = v.next;
                    y.guide += t.guide;
                    y.link.action = Action {
                        kind: 1 + rev,
                        id: job as u8,
                        i: i as u16,
                        j: j as u16,
                        z: 0,
                    };
                    self.deposit(y, t.g, parts)
                }
            }
        }
    }
    fn part(&self, v: u8) -> (usize, Times) {
        if (v as usize) < K {
            (v as usize, !0)
        } else {
            self.w.future[v as usize - K]
        }
    }
    fn relay(&mut self, x: Node, g: usize) {
        let row = &self.w.groups[g];
        let mandatory = x.key.pending & (1u64 << g) != 0;
        if !mandatory && (!self.cfg.internal || x.key.credits == 0) {
            return;
        }
        let n = row.count(&x.key);
        if n == 0 || !mandatory && n == 1 && x.key.todo & row.mask == 0 {
            return;
        }
        let (start, end) = if mandatory {
            (row.z as usize, row.z as usize)
        } else {
            (1, (self.cap - x.cost).min(5) as usize)
        };
        let vals = &x.key.parts[row.start..row.start + n];
        for i in 0..n {
            if i > 0 && vals[i] == vals[i - 1] {
                continue;
            }
            let (src, after) = self.part(vals[i]);
            if x.reach & after == 0 {
                continue;
            }
            for dst in start..=end {
                if !mandatory && src == dst {
                    continue;
                }
                let mut y = x;
                y.used[src] -= 1;
                y.used[dst] += 1;
                y.reach &= after & self.w.calendar.fits(y.key.todo, dst, y.used[dst]);
                if y.reach == 0 {
                    continue;
                }
                if mandatory {
                    y.key.pending ^= 1u64 << g
                } else {
                    y.key.credits -= 1;
                    y.cost += dst as i32
                }
                let parts = &mut y.key.parts[row.start..row.start + n];
                parts.copy_within(i + 1.., i);
                row.put(&mut y.key, n - 1, dst as u8);
                y.link.action = Action {
                    kind: if mandatory { 4 } else { 5 },
                    id: g as u8,
                    i: i as u16,
                    j: 0,
                    z: dst as u8,
                };
                self.offer(y);
            }
        }
    }
    fn add(&mut self, x: Node, g: usize) {
        let row = &self.w.groups[g];
        let n = row.count(&x.key);
        if n < 2 {
            return;
        }
        let vals = &x.key.parts[row.start..row.start + n];
        let mut tried = 0;
        for i in 0..n - 1 {
            if i > 0 && vals[i] == vals[i - 1] {
                continue;
            }
            for j in i + 1..n {
                if j > i + 1 && vals[j] == vals[j - 1] {
                    continue;
                }
                let (l, first) = self.part(vals[i]);
                let (r, second) = self.part(vals[j]);
                let times = x.reach & first & second;
                if times == 0 {
                    continue;
                }
                if self.cfg.pairs > 0 && tried >= self.cfg.pairs {
                    return;
                }
                tried += 1;
                let mut y = x;
                y.reach = times;
                y.used[l] -= 1;
                y.used[r] -= 1;
                let a = &mut y.key.parts[row.start..row.start + n];
                a.copy_within(j + 1..n, j);
                a.copy_within(i + 1..n - 1, i);
                a[n - 2..].fill(0);
                y.link.action = Action {
                    kind: 0,
                    id: g as u8,
                    i: i as u16,
                    j: j as u16,
                    z: 0,
                };
                self.deposit(y, g, n - 2);
            }
        }
    }
}
#[derive(Default)]
pub(super) struct Engine {
    layer: Frontier,
    states: Vec<Node>,
    paths: Vec<Vec<Link>>,
    pub stats: Stats,
}
impl Engine {
    pub fn solve(&mut self, w: &Window, cfg: Config) -> Option<Plan> {
        self.stats.calls += 1;
        let cap = w.paid + cfg.cfg.extra - w.lower - w.profile.penalty;
        if cap < cfg.credits as i32 {
            return None;
        }
        self.states.clear();
        self.states.push(Node {
            key: Key {
                credits: cfg.credits,
                ..w.initial
            },
            used: w.used,
            cost: 0,
            guide: 0,
            moved: 0,
            discord: 0,
            rank: 0,
            reach: close(1, w.calendar.legal(&w.initial, &w.used)) & w.grid.open,
            link: Link::default(),
        });
        let steps = w.count + cfg.credits as usize;
        self.paths.resize_with(steps, Vec::new);
        for depth in 0..steps {
            self.stats.expanded += self.states.len();
            self.layer.reset(cfg.cfg.beam);
            let mut layer = Layer {
                w,
                cfg,
                cap,
                final_step: depth + 1 == steps,
                stats: &mut self.stats,
                out: &mut self.layer,
            };
            for (i, node) in self.states.iter().enumerate() {
                let mut x = *node;
                x.link.parent = i;
                let completed = w.tasks.len() - x.key.todo.count_ones() as usize;
                let mut mask = x.key.todo;
                while mask != 0 {
                    let j = mask.trailing_zeros() as usize;
                    mask &= mask - 1;
                    if cfg.span == 0
                        || (w.tasks[j].prior.count_ones() as usize).abs_diff(completed) <= cfg.span
                    {
                        layer.mul(x, j)
                    }
                }
                for g in 0..w.groups.len() {
                    layer.add(x, g);
                    if x.key.pending != 0 || cfg.internal && x.key.credits > 0 {
                        layer.relay(x, g)
                    }
                }
            }
            if self.layer.values.is_empty() {
                return None;
            }
            self.layer.trim(&mut self.stats);
            std::mem::swap(&mut self.states, &mut self.layer.values);
            let links = &mut self.paths[depth];
            links.clear();
            links.extend(self.states.iter().map(|x| x.link));
        }
        let (mut j, best) = self
            .states
            .iter()
            .enumerate()
            .min_by_key(|(_, x)| (x.cost, x.discord, Reverse(x.moved)))?;
        self.stats.completed += 1;
        let mut trace = Vec::with_capacity(steps);
        let mut latest = w.grid.starts.len() - 1;
        for row in self.paths.iter().rev() {
            let link = row[j];
            let feasible = link.arrivals & before(latest + 1);
            assert_ne!(feasible, 0);
            latest = feasible.ilog2() as usize;
            trace.push((w.grid.starts[latest], link.action));
            j = link.parent;
        }
        trace.reverse();
        Some(Plan {
            gain: w.paid - w.lower - best.cost - w.profile.penalty,
            moves: trace,
            inversions: best.moved,
            discord: best.discord,
        })
    }
}
