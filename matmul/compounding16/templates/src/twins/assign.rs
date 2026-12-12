use super::{Capacity, Config, Demand, Layer, Problem};
use crate::K;
const T: usize = 16;
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Default)]
struct Key {
    active: [u8; T],
    pending: [u8; 16],
}
impl Key {
    fn hash(&self) -> u64 {
        let mut h = 0x9e3779b97f4a7c15u64;
        for row in [&self.active[..], &self.pending[..]] {
            for a in row.chunks_exact(8) {
                h = (h ^ u64::from_le_bytes(a.try_into().unwrap()))
                    .wrapping_mul(0xbf58476d1ce4e5b9);
                h ^= h >> 29
            }
        }
        h
    }
}
#[derive(Clone, Copy, Default)]
pub(super) struct Step {
    pub left: u8,
    pub right: u8,
    pub term: u8,
}
#[derive(Clone, Copy, Default)]
struct Link {
    parent: usize,
    step: Step,
}
#[derive(Clone, Copy, Default)]
struct State {
    key: Key,
    cost: i32,
    rank: i32,
    moved: usize,
    link: Link,
}
pub(super) struct Solution {
    pub gain: i32,
    pub moved: usize,
    pub steps: Vec<Step>,
}
#[derive(Default)]
pub(super) struct Solver {
    current: Vec<State>,
    queue: Vec<State>,
    table: Vec<(u64, usize, u32)>,
    epoch: u32,
    path: Vec<Vec<Link>>,
    pub expanded: usize,
    pub generated: usize,
    pub limited: usize,
    pub finished: usize,
}
impl Solver {
    fn reset(&mut self) {
        if self.epoch == u32::MAX {
            self.table.fill((0, 0, 0));
            self.epoch = 0
        }
        self.epoch += 1
    }
    fn trim(&mut self, beam: usize) {
        if self.queue.len() <= beam {
            return;
        }
        self.limited += 1;
        self.queue.select_nth_unstable_by_key(beam, |v| v.rank);
        self.queue.truncate(beam);
        self.reset();
        for (j, node) in self.queue.iter().enumerate() {
            let h = node.key.hash();
            let m = self.table.len() - 1;
            let mut at = h as usize & m;
            while self.table[at].2 == self.epoch {
                at = (at + 1) & m
            }
            self.table[at] = (h, j, self.epoch)
        }
    }
    fn offer(&mut self, mut state: State, cfg: Config, layer: &Layer) {
        if cfg.home > 0 {
            let missed = state
                .key
                .active
                .iter()
                .zip(layer.wanted)
                .filter(|(x, y)| **x != *y)
                .count();
            let open = layer
                .active
                .iter()
                .filter(|&&k| state.key.pending[k] != layer.pending[k])
                .count();
            state.rank += cfg.home * (missed + open) as i32;
        }
        self.generated += 1;
        let h = state.key.hash();
        if cfg.jitter > 0 {
            let t = (h ^ cfg.seed).wrapping_mul(0x9e3779b97f4a7c15);
            state.rank += ((t >> 19) as usize % (cfg.jitter + 1)) as i32
        }
        let m = self.table.len() - 1;
        let mut pos = h as usize & m;
        loop {
            let (a, i, epoch) = self.table[pos];
            if epoch != self.epoch {
                self.table[pos] = (h, self.queue.len(), self.epoch);
                self.queue.push(state);
                if self.queue.len() >= 4 * cfg.beam {
                    self.trim(cfg.beam)
                }
                return;
            }
            if a == h && self.queue[i].key == state.key {
                let old = self.queue[i];
                if state.cost < old.cost || state.cost == old.cost && state.moved > old.moved {
                    self.queue[i] = state
                }
                return;
            }
            pos = (pos + 1) & m
        }
    }
    #[inline]
    fn emit(
        &mut self,
        layer: &Layer,
        cfg: Config,
        child: State,
        profile: &Capacity,
        term: (usize, usize),
        cap: i32,
    ) {
        let (len, label) = term;
        if len >= layer.max_terms {
            return;
        }
        let active = &child.key.active[..len];
        let capacity = profile.space;
        let mut room = capacity;
        for &term in active {
            room[term as usize % K] -= 1
        }
        let mut used = 0;
        let mut excess = 0;
        for z in 1..K {
            let occupied = capacity[z] - room[z];
            excess += i32::from((occupied - layer.reference[z]).max(0));
            if room[z] < 0 || occupied > layer.required[z] {
                return;
            }
        }
        let Some(price) = layer.quote(profile, &room) else {
            return;
        };
        for z in 1..K {
            if child.cost + price.bill + z as i32 - 1 > cap {
                break;
            }
            if room[z] <= 0 || capacity[z] - room[z] >= layer.required[z] {
                continue;
            }
            if child.cost + price.bill + price.surcharge[z] + z as i32 - 1 > cap {
                continue;
            }
            if used >= cfg.choices && z != layer.event.original as usize {
                continue;
            }
            used += 1;
            let mut next = child;
            let term = (label * K + z) as u8;
            let pos = active.partition_point(|&x| x <= term);
            next.key.active.copy_within(pos..len, pos + 1);
            next.key.active[pos] = term;
            next.link.step.term = term;
            next.cost += z as i32 - 1 + price.bill + price.surcharge[z];
            let scarce = 3 * i32::from(room[1]) + i32::from(room[2])
                - match z {
                    1 => 3,
                    2 => 1,
                    _ => 0,
                };
            next.rank = next.cost * 100 - scarce * cfg.pressure - (next.moved.min(20) as i32);
            next.rank +=
                cfg.guide * (excess + i32::from(capacity[z] - room[z] >= layer.reference[z]));
            self.offer(next, cfg, layer)
        }
    }
    fn skip(
        &mut self,
        layer: &Layer,
        cfg: Config,
        mut child: State,
        profile: &Capacity,
        len: usize,
        cap: i32,
    ) {
        if len > layer.max_terms {
            return;
        }
        let mut excess = 0;
        let capacity = profile.space;
        let mut room = capacity;
        for &term in &child.key.active[..len] {
            room[term as usize % K] -= 1
        }
        for z in 1..K {
            let occupied = capacity[z] - room[z];
            if room[z] < 0 || occupied > layer.required[z] {
                return;
            }
            excess += i32::from((occupied - layer.reference[z]).max(0));
        }
        let Some(price) = layer.quote(profile, &room) else {
            return;
        };
        child.cost += price.bill;
        if child.cost > cap {
            return;
        }
        let scarce = 3 * i32::from(room[1]) + i32::from(room[2]);
        child.rank = child.cost * 100 - scarce * cfg.pressure - (child.moved.min(20) as i32)
            + cfg.guide * excess;
        self.offer(child, cfg, layer)
    }
    pub fn search(&mut self, p: &Problem, cfg: Config) -> Option<Solution> {
        let n = (cfg.beam * 8).next_power_of_two();
        if self.table.len() != n {
            self.table = vec![(0, 0, 0); n];
            self.epoch = 0
        }
        let floor = 31 * p.pair.len() as i32;
        let upper = p.before - floor - i32::from(cfg.strict);
        self.current.clear();
        self.current.push(State::default());
        for (i, layer) in p.layers.iter().enumerate() {
            self.reset();
            self.queue.clear();
            let cap = upper - layer.tail;
            let event = layer.event;
            for j in 0..self.current.len() {
                let mut s = self.current[j];
                let live = s.key.active.iter().take_while(|&&v| v > 0).count();
                if live == T && matches!(event.kind, Demand::Multiply { .. }) {
                    continue;
                }
                self.expanded += 1;
                s.link = Link {
                    parent: j,
                    step: Step::default(),
                };
                match event.kind {
                    Demand::Multiply {
                        first,
                        last,
                        job,
                        k,
                        ..
                    } => {
                        let lower = if first { 0 } else { s.key.pending[k] as usize };
                        let end = if first { p.choices[k].len() } else { lower + 1 };
                        for chosen in lower..end {
                            let route = &p.choices[k][chosen];
                            let mut node = s;
                            if first {
                                node.cost += route.excess;
                                node.key.pending[k] = chosen as u8
                            } else if last {
                                node.key.pending[k] = 0
                            }
                            if node.cost > cap + layer.rebate {
                                break;
                            }
                            node.link.step.left = chosen as u8;
                            node.moved += route.moved[job];
                            let room = layer.capacity(&p.choices, &node.key.pending);
                            self.emit(layer, cfg, node, &room, (live, route.side[job]), cap)
                        }
                    }
                    Demand::Add => {
                        if s.cost > cap + layer.rebate {
                            continue;
                        }
                        let room = layer.capacity(&p.choices, &s.key.pending);
                        if cfg.timing > 0 {
                            self.skip(layer, cfg, s, &room, live, cap)
                        }
                        if live < 2 {
                            continue;
                        }
                        let terms = &s.key.active;
                        for l in 0..live - 1 {
                            if l > 0 && terms[l] == terms[l - 1] {
                                continue;
                            }
                            let label = terms[l] as usize / K;
                            if !cfg.flexible && label != event.side {
                                continue;
                            }
                            for r in l + 1..live {
                                if r > l + 1 && terms[r] == terms[r - 1] {
                                    continue;
                                }
                                if terms[r] as usize / K != label {
                                    break;
                                }
                                let mut node = s;
                                node.link.step.left = l as u8;
                                node.link.step.right = r as u8;
                                node.moved +=
                                    usize::from(label != event.side || event.original == 0);
                                node.key.active.copy_within(r + 1..live, r);
                                node.key.active.copy_within(l + 1..live - 1, l);
                                node.key.active[live - 2..live].fill(0);
                                self.emit(layer, cfg, node, &room, (live - 2, label), cap)
                            }
                        }
                    }
                }
            }
            if self.queue.is_empty() {
                return None;
            }

            self.trim(cfg.beam);
            if self.path.len() <= i {
                self.path.push(vec![])
            }
            self.path[i].clear();
            self.path[i].extend(self.queue.iter().map(|n| n.link));
            std::mem::swap(&mut self.current, &mut self.queue)
        }
        let (mut index, last) = self
            .current
            .iter()
            .enumerate()
            .min_by_key(|(_, n)| (n.cost, usize::MAX - n.moved))?;
        self.finished += 1;
        assert_eq!(last.key.active[p.pair.len()], 0);
        assert!(last.key.active[..p.pair.len()]
            .iter()
            .enumerate()
            .all(|(i, &t)| t as usize / K == i));
        let mut steps = vec![];
        for i in (0..p.layers.len()).rev() {
            let link = self.path[i][index];
            steps.push(link.step);
            index = link.parent;
        }
        steps.reverse();
        Some(Solution {
            gain: p.before - floor - last.cost,
            moved: last.moved,
            steps,
        })
    }
}
