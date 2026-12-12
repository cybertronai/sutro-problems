//! An input may be needed after the window, may acquire new aliases
//! that other windows need, or may be entirely consumed inside the tile.
//! Precompute legal single-read transitions, including relay forks.
use crate::{Slots, K};
use std::collections::BTreeMap;
use std::rc::Rc;
const LARGE: i32 = 10000;
pub const TEMP: usize = 0;
pub const SOURCE: usize = 1;
pub const FIRST: usize = 2;
const SCRATCH: usize = 4;
const RELAY: usize = 5;
const EPHEMERAL: [usize; 3] = [TEMP, SCRATCH, RELAY];
const LIMIT: usize = 4;
pub const NAMES: usize = 6;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct Shape {
    pub z: u8,
    pub fixed: bool,
    pub exits: [u8; 2],
    pub jobs: u8,
}
impl Shape {
    pub fn initial(self) -> u8 {
        if self.fixed {
            0
        } else {
            self.z
        }
    }
}
#[derive(Clone, Copy, Debug, Default)]
pub struct Copy {
    pub from: u8,
    pub name: u8,
    pub z: u8,
    pub take: u8,
}
#[derive(Clone, Copy, Debug, Default)]
pub struct Route {
    pub up: [Copy; LIMIT],
    pub count: u8,
    pub port: u8,
    pub held: u8,
    pub next: u8,
    pub retire: u8,
    pub cost: i32,
    pub extra: i32,
}
impl Route {
    #[inline]
    pub fn use_slots(self, room: &mut Slots) -> bool {
        for c in &self.up[..self.count as usize] {
            if c.take != 0 {
                room[c.take as usize] += 1
            }
            let dst = &mut room[c.z as usize];
            if *dst <= 0 {
                return false;
            }
            *dst -= 1;
        }
        true
    }
    fn pressure(&self) -> [i8; K] {
        let mut delta = [0i8; K];
        let mut load = [0i8; K];
        for c in &self.up[..self.count as usize] {
            delta[c.take as usize] -= 1;
            let j = c.z as usize;
            delta[j] += 1;
            load[j] = load[j].max(delta[j]);
        }
        load
    }
}
/// Enumerate copy instructions in dependency order. A slot is reclaimed
/// at the final read of a disposable alias, including the multiply.
#[derive(Clone, Copy, Debug)]
struct Prefix {
    z: [u8; NAMES],
    route: Route,
}
impl Prefix {
    fn finish(self, port: usize, hold: usize, made: u8) -> Option<Route> {
        let mut last = [usize::MAX; NAMES];
        let mut r = self.route;
        for (i, c) in r.up[..r.count as usize].iter().enumerate() {
            last[c.from as usize] = i
        }
        last[port] = r.count as usize;
        r.port = port as u8;
        r.cost += self.z[port] as i32;
        r.held = hold as u8;
        r.next = made;
        if hold < NAMES {
            r.next |= self.z[hold]
        }
        for j in EPHEMERAL {
            if self.z[j] == 0 || j == hold {
                continue;
            }
            let i = last[j];
            if i == usize::MAX {
                return None;
            }
            if i == r.count as usize {
                r.retire = self.z[j]
            } else {
                r.up[i].take = self.z[j]
            }
        }
        Some(r)
    }
    fn add(self, source: usize, name: usize, z: u8) -> Self {
        let mut t = self;
        t.z[name] = z;
        t.route.up[t.route.count as usize] = Copy {
            from: source as u8,
            name: name as u8,
            z,
            take: 0,
        };
        t.route.count += 1;
        t.route.cost += self.z[source] as i32;
        t
    }
    fn enumerate(self, s: Shape, n: usize, offers: &mut Vec<Route>) {
        let mut owed = 0;
        let mut made = 0;
        let mut permanent = self.z[SOURCE] != 0;
        for i in 0..2 {
            if self.z[FIRST + i] > 0 {
                made |= 1 << (5 + i);
                permanent = true;
            } else if s.exits[i] != 0 {
                owed += 1
            }
        }
        if n > 1 || owed == 0 {
            for src in 0..NAMES {
                if self.z[src] == 0 {
                    continue;
                }
                if n == 1 || permanent {
                    if let Some(r) = self.finish(src, NAMES, made) {
                        offers.push(r)
                    }
                }
                if n > 1 {
                    for t in EPHEMERAL {
                        if self.z[t] > 0 {
                            if let Some(r) = self.finish(src, t, made) {
                                offers.push(r)
                            }
                        }
                    }
                }
            }
        }
        if self.route.count as usize == LIMIT {
            return;
        }
        for src in 0..NAMES {
            let z = self.z[src];
            if z == 0 {
                continue;
            }
            // An export is a required logical name even when it shares a tier
            // with another alias. Its physical address will be colored separately.
            for i in 0..2 {
                let e = s.exits[i];
                if e > 0 && self.z[i + FIRST] == 0 {
                    self.add(src, FIRST + i, e).enumerate(s, n, offers)
                }
            }
            if self.z[SCRATCH] == 0 && (n > 1 || owed > 0) {
                for dest in 1..=3 {
                    if (dest >= z && !(z == 1 && dest == 2 && n > 1)) || self.z.contains(&dest) {
                        continue;
                    }
                    self.add(src, SCRATCH, dest).enumerate(s, n, offers)
                }
            }
            // The final read can remain at tier one while the next read uses
            // a secondary replica. Also admit the reverse case.
            if self.z[SCRATCH] != 0
                && self.z[RELAY] == 0
                && n > 1
                && self.z[SCRATCH] <= 2
                && src == SCRATCH
            {
                let dest = 3 - z;
                if !self.z.contains(&dest) {
                    self.add(src, RELAY, dest).enumerate(s, n, offers)
                }
            }
        }
    }
}
#[derive(Debug, Default)]
pub struct Cell {
    pub min: i32,
    pub opts: Vec<Route>,
}
#[derive(Debug)]
pub struct Policy {
    table: Vec<[u16; 128]>,
    entries: Vec<Cell>,
    pub initial: u8,
    pub minimum: i32,
}
impl Policy {
    fn new(s: Shape) -> Self {
        let mut t = Self {
            table: vec![[u16::MAX; 128]; s.jobs as usize + 1],
            entries: vec![],
            initial: s.initial(),
            minimum: 0,
        };
        t.minimum = t.compute(s, s.jobs as usize, s.initial());
        t
    }
    fn compute(&mut self, s: Shape, n: usize, state: u8) -> i32 {
        if n == 0 {
            return 0;
        }
        let idx = self.table[n][state as usize];
        if idx != u16::MAX {
            return self.entries[idx as usize].min;
        }
        let mut z = [0; NAMES];
        z[TEMP] = state & 31;
        z[SOURCE] = if s.fixed { s.z } else { 0 };
        for i in 0..2 {
            if state & (1 << (5 + i)) != 0 {
                z[FIRST + i] = s.exits[i]
            }
        }
        let mut offers = vec![];
        Prefix {
            z,
            route: Route::default(),
        }
        .enumerate(s, n, &mut offers);
        offers.sort_by_key(|r| (r.cost, r.count, r.next, r.retire));
        let mut seen: Vec<(u8, u8, [i8; K])> = vec![];
        let mut best = LARGE;
        let mut choices = vec![];
        'route: for mut r in offers {
            let load = r.pressure();
            for (next, drop, p) in &seen {
                if *next == r.next && *drop == r.retire && p.iter().zip(load).all(|(&x, y)| x <= y)
                {
                    continue 'route;
                }
            }
            seen.push((r.next, r.retire, load));
            let tail = self.compute(s, n - 1, r.next);
            if tail == LARGE {
                continue;
            }
            r.extra = r.cost + tail;
            best = best.min(r.extra);
            choices.push(r)
        }
        for r in &mut choices {
            r.extra -= best
        }
        choices.sort_by_key(|r| (r.extra, r.cost, r.count, r.next));
        self.table[n][state as usize] = self.entries.len() as u16;
        self.entries.push(Cell {
            min: best,
            opts: choices,
        });
        best
    }
    #[inline]
    pub fn offers(&self, n: usize, code: u8) -> &[Route] {
        &self.entries[self.table[n][code as usize] as usize].opts
    }
}
#[derive(Default)]
pub struct Cache(BTreeMap<Shape, Rc<Policy>>);
impl Cache {
    pub fn policy(&mut self, s: Shape) -> Rc<Policy> {
        self.0
            .entry(s)
            .or_insert_with(|| Rc::new(Policy::new(s)))
            .clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn raw_cost_recurrence_and_terminal_export() {
        for s in [
            Shape {
                z: 8,
                fixed: false,
                exits: [0, 0],
                jobs: 5,
            },
            Shape {
                z: 3,
                fixed: true,
                exits: [0, 0],
                jobs: 4,
            },
            Shape {
                z: 5,
                fixed: false,
                exits: [3, 17],
                jobs: 3,
            },
        ] {
            let p = Policy::new(s);
            for n in 1..=s.jobs as usize {
                for state in 0..128 {
                    let slot = p.table[n][state];
                    if slot == u16::MAX {
                        continue;
                    }
                    let c = &p.entries[slot as usize];
                    assert!(c.opts.iter().any(|r| r.extra == 0));
                    for route in &c.opts {
                        let tail = if n == 1 {
                            assert_eq!(route.next & 31, 0);
                            for i in 0..2 {
                                assert_eq!(route.next & (1 << (5 + i)) != 0, s.exits[i] != 0)
                            }
                            0
                        } else {
                            p.entries[p.table[n - 1][route.next as usize] as usize].min
                        };
                        assert!(route.extra >= 0);
                        assert_eq!(route.cost + tail, c.min + route.extra);
                    }
                }
            }
        }
    }
    #[test]
    fn temporary_can_retire_into_a_product_slot() {
        let a = Policy::new(Shape {
            z: 7,
            fixed: false,
            exits: [0, 0],
            jobs: 1,
        });
        assert_eq!(a.minimum, 7);
        let b = Policy::new(Shape {
            z: 7,
            fixed: false,
            exits: [0, 0],
            jobs: 4,
        });
        assert_eq!(b.minimum, 11);
        let r = b.offers(4, b.initial).first().unwrap();
        let mut room = [0i8; K];
        assert!(!r.use_slots(&mut room));
        room = [0i8; K];
        room[1] = 1;
        assert!(r.use_slots(&mut room));
        assert_eq!((room[1], room[7], r.next), (0, 1, 1))
    }
}
