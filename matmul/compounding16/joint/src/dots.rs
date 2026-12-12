//! Search the 15 additions for a single output. Every product and partial
//! sum is read exactly once, including the final result. Charging at birth
//! lets the state forget the individual products and retain just the sorted
//! multiset of occupied tiers.
use sutro_copy_search::{Ban, Cell, Mt, Room};

const K: usize = 32;
const MAX: usize = 8;
const NIL: usize = usize::MAX;

#[derive(Clone, Copy, Debug)]
pub struct Params {
    pub maximum: usize,
    pub breadth: usize,
    pub choices: usize,
    pub span: usize,
}
impl Default for Params {
    fn default() -> Self {
        Self {
            maximum: 4,
            breadth: 12,
            choices: 3,
            span: 1,
        }
    }
}

#[derive(Default, Debug)]
pub struct Counts {
    pub visits: u64,
    pub generated: u64,
    pub pruned: u64,
    pub solves: u64,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct Action {
    pub at: usize,
    pub left: u8,
    pub right: u8,
    pub z: u8,
}

#[derive(Debug)]
pub struct Tree {
    pub actions: Vec<Action>,
    pub cost: i32,
    pub cells: Vec<Cell>,
}

impl Tree {
    /// Peak use in a tick includes remaining live values on entry and
    /// allows a last read to overwrite one of its operands in place.
    fn build(actions: Vec<Action>, cost: i32, exit: usize) -> Self {
        let mut live = [0u8; K];
        let mut starts = [[NIL; MAX]; K];
        let mut cells = Vec::with_capacity(31);
        let mut i = 0;
        while i < actions.len() {
            let t = actions[i].at;
            let before = live;
            let mut peak = live;
            let mut changed = 0u32;
            while i < actions.len() && actions[i].at == t {
                let a = actions[i];
                if a.left != 0 {
                    for j in [a.left, a.right] {
                        changed |= 1u32 << j;
                        live[j as usize] -= 1;
                    }
                }
                let z = a.z as usize;
                changed |= 1u32 << z;
                live[z] += 1;
                peak[z] = peak[z].max(live[z]);
                i += 1;
            }
            while changed != 0 {
                let z = changed.trailing_zeros() as usize;
                changed &= changed - 1;
                for u in before[z]..peak[z] {
                    starts[z][u as usize] = t
                }
                for u in live[z]..peak[z] {
                    let a = starts[z][u as usize];
                    debug_assert_ne!(a, NIL);
                    cells.push(Cell { z, a, b: t + 1 })
                }
            }
        }
        let z = actions.last().unwrap().z as usize;
        assert_eq!(live.iter().sum::<u8>(), 1);
        assert_eq!(live[z], 1);
        cells.push(Cell {
            z,
            a: starts[z][0],
            b: exit,
        });
        cells.sort_unstable_by_key(|c| (c.z, c.a));
        Self {
            actions,
            cost,
            cells,
        }
    }
}
#[derive(Clone)]
struct Epoch {
    at: usize,
    load: bool,
    free: [u8; K],
    through: [u8; K],
    hold: [u16; K],
    future: i32,
}
pub struct Calendar {
    data: Vec<Epoch>,
    exit: usize,
    k: usize,
}

impl Calendar {
    /// Ticks reflect the proposed product ordering. Old addition times are
    /// hints only. New additions can also fire before or after products.
    pub fn new(room: &Room, products: &[usize; 16], adds: &[usize], span: usize) -> Self {
        let exit = room.n;
        let mut times = Vec::with_capacity(47 + 32 * span);
        for &t in products {
            times.extend(t.saturating_sub(span).max(products[0])..(t + 1 + span).min(exit));
            if t > products[0] {
                times.push(t - 1)
            }
        }
        for &t in adds {
            if t > products[0] {
                times.push(t - 1)
            }
        }
        times.sort_unstable();
        times.dedup();
        let k = room.k;
        let mut data = Vec::with_capacity(times.len());
        let mut j = 0;
        for (i, &at) in times.iter().enumerate() {
            let stop = times.get(i + 1).map_or(exit, |t| t + 1);
            let load = j < products.len() && at == products[j];
            if load {
                j += 1
            }
            let mut row = Epoch {
                at,
                load,
                free: [0; K],
                through: [0; K],
                hold: [0; K],
                future: 0,
            };
            for z in 1..=k {
                row.free[z] = room.count(z, at) as u8;
                if row.free[z] > 0 {
                    row.through[z] =
                        room.minimum(z, at, stop, (row.free[z] as usize).min(MAX)) as u8;
                }
            }
            data.push(row);
        }
        assert_eq!(j, 16);
        assert!(data.len() < u16::MAX as usize);
        Self { data, exit, k }
    }
    fn restrict(&self, room: &Room, reserved: &[(Ban, u8)], rows: &mut Vec<Epoch>) {
        rows.clone_from(&self.data);
        for &(Ban { t, z }, n) in reserved {
            let end = rows.partition_point(|r| r.at <= t);
            if end == 0 {
                continue;
            }
            let i = end - 1;
            let cap = (room.count(z, t) as u8).checked_sub(n).unwrap();
            rows[i].through[z] = rows[i].through[z].min(cap);
            if rows[i].at == t {
                rows[i].free[z] = rows[i].free[z].min(cap);
                if i > 0 {
                    rows[i - 1].through[z] = rows[i - 1].through[z].min(cap)
                }
            }
        }
        let mut hold = [rows.len() as u16; K];
        let mut future = 0;
        for (i, row) in rows.iter_mut().enumerate().rev() {
            row.future = future;
            if row.load {
                let price = (1..=self.k)
                    .find(|&z| row.free[z] > 0)
                    .unwrap_or(self.k + 1);
                // One additional reduction is needed per future product.
                future += price as i32 + 1;
            }
            for (z, h) in hold.iter_mut().enumerate().take(self.k + 1).skip(1) {
                if row.through[z] == 0 {
                    *h = i as u16
                }
            }
            row.hold = hold;
        }
    }
}

#[inline]
fn tier(key: u64, i: usize) -> usize {
    ((key >> (i * 5)) & 31) as usize
}
#[inline]
fn remove(key: u64, i: usize) -> u64 {
    let low = (1u64 << (i * 5)) - 1;
    (key & low) | ((key >> 5) & !low)
}
#[inline]
fn insert(key: u64, i: usize, z: usize) -> u64 {
    let low = (1u64 << (i * 5)) - 1;
    (key & low) | ((key & !low) << 5) | ((z as u64) << (5 * i))
}
#[inline]
fn valid(row: &Epoch, key: u64, m: usize) -> bool {
    let (mut prev, mut n) = (0, 0);
    for j in 0..m {
        let z = tier(key, j);
        n = if z == prev { n + 1 } else { 1 };
        if row.through[z] < n {
            return false;
        }
        prev = z;
    }
    true
}

#[derive(Copy, Clone)]
struct State {
    key: u64,
    fee: i32,
    path: usize,
}
#[derive(Copy, Clone)]
struct Offer {
    state: State,
    tie: u32,
    action: Action,
}
impl Offer {
    #[inline]
    fn rank(&self) -> (i32, u32) {
        (self.state.fee, self.tie)
    }
}
#[derive(Default)]
struct Layer {
    offers: Vec<Offer>,
    slots: Vec<usize>,
}
impl Layer {
    #[inline]
    fn bucket(key: u64, n: usize) -> usize {
        (key.wrapping_mul(11400714819323198485) >> (64 - n.trailing_zeros())) as usize
    }
    #[inline]
    fn find(&self, key: u64) -> usize {
        let n = self.slots.len();
        let mut h = Self::bucket(key, n);
        while self.slots[h] != NIL && self.offers[self.slots[h]].state.key != key {
            h = (h + 1) & (n - 1)
        }
        h
    }
    fn grow(&mut self) {
        self.slots = vec![NIL; (2 * self.slots.len()).max(32)];
        for i in 0..self.offers.len() {
            let h = self.find(self.offers[i].state.key);
            self.slots[h] = i;
        }
    }
    #[inline]
    fn offer(&mut self, c: Offer) {
        if 2 * self.offers.len() >= self.slots.len() {
            self.grow()
        }
        let h = self.find(c.state.key);
        let i = self.slots[h];
        if i == NIL {
            self.slots[h] = self.offers.len();
            self.offers.push(c)
        } else if c.rank() < self.offers[i].rank() {
            self.offers[i] = c
        }
    }
    fn clear(&mut self) {
        self.slots.fill(NIL);
        self.offers.clear()
    }
}

#[derive(Default)]
pub struct Beam {
    pub counts: Counts,
    next: [Vec<State>; MAX + 1],
    work: [Layer; MAX + 1],
    path: Vec<(usize, Action)>,
    rows: Vec<Epoch>,
}

struct Step<'a> {
    row: &'a Epoch,
    k: usize,
    idx: usize,
    n: usize,
    limit: i32,
    choices: usize,
    rng: &'a mut Mt,
    counts: &'a mut Counts,
}
impl Step<'_> {
    #[inline]
    fn write(&mut self, layer: &mut Layer, m: usize, s: State, left: usize, right: usize) {
        let max = self.limit - s.fee - self.row.future - m as i32;
        if max < 1 {
            return;
        }
        let mut tried = 0;
        let mut safe = 0;
        let mut proven = None;
        let mut pos = 0;
        for z in 1..=self.k.min(max as usize) {
            let first = pos;
            while pos < m && tier(s.key, pos) == z {
                pos += 1
            }
            let occ = (pos - first) as u8;
            if occ >= self.row.free[z] {
                continue;
            }
            let deadline = if occ >= self.row.through[z] {
                self.idx
            } else {
                self.row.hold[z] as usize
            };
            if m == 0 && deadline == self.idx {
                continue;
            }
            if tried >= self.choices && safe >= self.choices && Some(deadline) <= proven {
                continue;
            }
            if deadline > self.idx {
                safe += 1
            }
            tried += 1;
            proven = proven.max(Some(deadline));
            layer.offer(Offer {
                state: State {
                    key: insert(s.key, first, z),
                    fee: s.fee + z as i32,
                    path: s.path,
                },
                tie: self.rng.next(),
                action: Action {
                    at: self.row.at,
                    left: left as u8,
                    right: right as u8,
                    z: z as u8,
                },
            });
            self.counts.generated += 1;
            if tried >= self.choices && safe >= self.choices && proven == Some(self.n) {
                break;
            }
        }
    }
}

impl Beam {
    pub fn solve(
        &mut self,
        room: &Room,
        cal: &Calendar,
        rules: &[(Ban, u8)],
        limit: i32,
        params: Params,
        seed: u32,
    ) -> Option<Tree> {
        assert!((2..=MAX).contains(&params.maximum) && params.breadth > 0 && params.choices > 0);
        self.counts.solves += 1;
        cal.restrict(room, rules, &mut self.rows);
        self.path.clear();
        let mut rng = Mt::native(seed);
        let width = params.maximum;
        for row in &mut self.next {
            row.clear()
        }
        self.next[0].push(State {
            key: 0,
            fee: 0,
            path: NIL,
        });
        let n = self.rows.len();
        for (i, row) in self.rows.iter().enumerate() {
            let mut step = Step {
                row,
                k: cal.k,
                idx: i,
                n,
                limit,
                choices: params.choices,
                rng: &mut rng,
                counts: &mut self.counts,
            };
            for layer in &mut self.work[..=width] {
                layer.clear()
            }
            for m in 0..=width {
                for &s in &self.next[m] {
                    if row.load {
                        if m < width {
                            step.write(&mut self.work[m + 1], m, s, 0, 0)
                        }
                    } else {
                        self.work[m].offer(Offer {
                            state: s,
                            tie: step.rng.next(),
                            action: Action {
                                at: row.at,
                                left: 0,
                                right: 0,
                                z: 0,
                            },
                        })
                    }
                }
                self.next[m].clear();
            }
            let mut open = 0;
            for m in (1..=width).rev() {
                let (smaller, rest) = self.work.split_at_mut(m);
                let pool = &mut rest[0].offers;
                let mut keep = [0usize, 0];
                pool.sort_unstable_by_key(Offer::rank);
                for c in pool.iter() {
                    let mut s = c.state;
                    let durable = valid(row, s.key, m);
                    keep[durable as usize] += 1;
                    if keep[durable as usize] > params.breadth {
                        step.counts.pruned += 1;
                        continue;
                    }
                    if c.action.z > 0 {
                        let prev = s.path;
                        s.path = self.path.len();
                        self.path.push((prev, c.action));
                    }
                    step.counts.visits += 1;
                    if m >= 2 {
                        for x in 0..m - 1 {
                            let a = tier(s.key, x);
                            if x > 0 && a == tier(s.key, x - 1) {
                                continue;
                            }
                            for y in x + 1..m {
                                let b = tier(s.key, y);
                                if y > x + 1 && b == tier(s.key, y - 1) {
                                    continue;
                                }
                                let key = remove(remove(s.key, y), x);
                                step.write(&mut smaller[m - 1], m - 2, State { key, ..s }, a, b);
                            }
                        }
                    }
                    if durable && (i + 1 < n || m == 1) {
                        self.next[m].push(s);
                        open += 1;
                    }
                }
            }
            if open == 0 {
                return None;
            }
        }
        let best = self.next[1].first()?;
        let mut actions = Vec::with_capacity(31);
        let mut idx = best.path;
        while idx != NIL {
            let (prev, act) = self.path[idx];
            actions.push(act);
            idx = prev;
        }
        actions.reverse();
        assert_eq!(actions.len(), 31);
        assert_eq!(actions.iter().map(|a| a.z as i32).sum::<i32>(), best.fee);
        Some(Tree::build(actions, best.fee, cal.exit))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn compact_multisets() {
        for values in [&[1, 2, 2, 15, 28, 30][..], &[3, 3, 7, 9, 13, 31][..]] {
            let mut key = 0;
            for (i, &z) in values.iter().enumerate() {
                key = insert(key, i, z);
            }
            for (i, &z) in values.iter().enumerate() {
                assert_eq!(tier(key, i), z);
                assert_eq!(insert(remove(key, i), i, z), key);
            }
        }
    }
    #[test]
    fn sixteen_products_at_two_tiers() {
        // Lower bound with no other values. Exactly one product or partial
        // must pay at least two for each of the 15 additions.
        let room = Room::new(4, 51);
        let times = std::array::from_fn(|i| 3 * i + 1);
        let cal = Calendar::new(&room, &times, &[], 0);
        let mut b = Beam::default();
        let p = Params {
            maximum: 2,
            ..Params::default()
        };
        assert!(b.solve(&room, &cal, &[], 45, p, 34).is_none());
        let plan = b.solve(&room, &cal, &[], 46, p, 34).unwrap();
        assert_eq!(plan.cost, 46);
        let mut trial = room.clone();
        trial.book(&plan.cells, false);
        // Every possible slot of tier one at the first event is reserved.
        let reserved = [(Ban { t: 1, z: 1 }, 1)];
        let alt = b.solve(&room, &cal, &reserved, 48, p, 34).unwrap();
        assert_eq!(alt.actions[0].z, 2);
        let mut trial = room.clone();
        trial.change(Cell { a: 1, b: 2, z: 1 }, false);
        trial.book(&alt.cells, false);
    }
}
