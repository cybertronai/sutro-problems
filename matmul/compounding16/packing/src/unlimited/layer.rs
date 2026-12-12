//! Sparse layers for fee-only search and reproducible trace recovery.
use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};

#[derive(Default)]
pub(super) struct Mix(u64);
impl Hasher for Mix {
    fn write(&mut self, _: &[u8]) {
        unreachable!()
    }
    fn write_u32(&mut self, m: u32) {
        let v = u64::from(m).wrapping_mul(0x9e3779b97f4a7c15);
        self.0 = v ^ (v >> 23) ^ (v >> 38);
    }
    fn finish(&self) -> u64 {
        self.0
    }
}
// The pair of indices identifies the suffix state and the set of tiers
// just after any transfers (before serving the current demand).
pub(super) type Map = HashMap<u32, (i64, u32, u32), BuildHasherDefault<Mix>>;
// Trace recovery keeps a stable tie-breaking order, including for the
// unpruned reference solver. The usual cost-only pass needs neither the
// predecessor indices nor the action graph. Its table below uses an epoch
// stamp so clearing a layer doesn't scan all the empty buckets.
pub(super) trait Layer {
    const COMPACT: bool;
    fn start() -> Self;
    fn clear(&mut self);
    fn put(&mut self, mask: u32, cost: i64, from: u32, before: u32);
    fn dominated(&self, mask: u32, cost: i64) -> bool;
    fn each(&self, visit: impl FnMut(u32, i64, u32, u32));
}

impl Layer for Map {
    const COMPACT: bool = false;
    fn start() -> Self {
        Self::default()
    }
    fn clear(&mut self) {
        HashMap::clear(self);
    }
    fn put(&mut self, m: u32, f: i64, from: u32, before: u32) {
        let value = (f, from, before);
        let best = self.entry(m).or_insert(value);
        if value < *best {
            *best = value;
        }
    }
    fn dominated(&self, m: u32, c: i64) -> bool {
        let mut s = (m - 1) & m;
        while s != 0 {
            if self.get(&s).is_some_and(|v| v.0 <= c) {
                return true;
            }
            s = (s - 1) & m;
        }
        false
    }
    fn each(&self, mut visit: impl FnMut(u32, i64, u32, u32)) {
        for (&m, &(f, idx, before)) in self {
            visit(m, f, idx, before);
        }
    }
}

// For variable dates we only need the row of the previous frontier.
// A plain fee search omits the row entirely.
pub(super) trait Source: Default + Copy {
    fn new(index: u32) -> Self;
    fn index(self) -> u32;
}
impl Source for () {
    fn new(_: u32) -> Self {}
    fn index(self) -> u32 {
        0
    }
}
impl Source for u32 {
    fn new(index: u32) -> Self {
        index
    }
    fn index(self) -> u32 {
        self
    }
}
pub(super) type Costs = Table<()>;
pub(super) type Origins = Table<u32>;

#[derive(Clone, Copy, Default)]
struct Entry<T> {
    source: T,
    cost: i64,
    mask: u32,
    age: u32,
}
pub(super) struct Table<T> {
    slots: Vec<Entry<T>>,
    used: Vec<usize>,
    age: u32,
    shift: u32,
}
impl<T: Source> Table<T> {
    fn initial() -> Self {
        const INITIAL: usize = 1024;
        Self {
            slots: vec![Entry::default(); INITIAL],
            used: Vec::with_capacity(INITIAL / 4),
            age: 1,
            shift: u32::BITS - INITIAL.ilog2(),
        }
    }
    fn reset(&mut self) {
        if self.age == u32::MAX {
            self.slots.fill(Entry::default());
            self.age = 0;
        }
        self.age += 1;
        self.used.clear();
    }
    fn grow(&mut self) {
        let size = self.slots.len() * 2;
        self.shift -= 1;
        let old = std::mem::replace(&mut self.slots, vec![Entry::default(); size]);
        let indices = std::mem::take(&mut self.used);
        self.used.reserve(indices.len() * 2);
        for i in indices {
            let e = old[i];
            self.offer(e.mask, e.cost, e.source);
        }
    }
    #[inline]
    fn index(&self, m: u32) -> usize {
        // Fibonacci hashing on 32-bit tier masks, then linear probing.
        let v = m.wrapping_mul(2_654_435_761);
        let mut i = (v >> self.shift) as usize;
        loop {
            let item = &self.slots[i];
            if item.mask == m || item.age != self.age {
                return i;
            }
            i = (i + 1) & (self.slots.len() - 1);
        }
    }
    #[inline]
    fn offer(&mut self, m: u32, f: i64, source: T) {
        let i = self.index(m);
        let item = &mut self.slots[i];
        if item.age != self.age {
            *item = Entry {
                source,
                mask: m,
                cost: f,
                age: self.age,
            };
            self.used.push(i);
            if self.used.len() * 4 >= self.slots.len() {
                self.grow();
            }
        } else if f < item.cost || (f == item.cost && source.index() < item.source.index()) {
            item.cost = f;
            item.source = source;
        }
    }
    fn cheaper_subset(&self, m: u32, f: i64) -> bool {
        let mut z = (m - 1) & m;
        while z != 0 {
            let e = self.slots[self.index(z)];
            if e.age == self.age && e.cost <= f {
                return true;
            }
            z = (z - 1) & m;
        }
        false
    }
}

impl<T: Source> Layer for Table<T> {
    const COMPACT: bool = true;
    fn start() -> Self {
        Self::initial()
    }
    fn clear(&mut self) {
        self.reset();
    }
    fn put(&mut self, m: u32, c: i64, source: u32, _: u32) {
        self.offer(m, c, T::new(source))
    }
    fn dominated(&self, m: u32, c: i64) -> bool {
        self.cheaper_subset(m, c)
    }
    fn each(&self, mut visit: impl FnMut(u32, i64, u32, u32)) {
        for &idx in &self.used {
            let e = self.slots[idx];
            visit(e.mask, e.cost, e.source.index(), 0);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn costs_match_trace_table_after_resizing_and_clearing() {
        let mut fast = Costs::start();
        let mut trace = Map::start();
        let mut random = 7u32;
        for count in [1, 255, 620, 1392, 19, 4807, 13] {
            if count == 19 {
                fast.age = u32::MAX;
            }
            fast.clear();
            trace.clear();
            for i in 0..count {
                random = random.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let m = 2 | (random & 0x8108_3ffe);
                let fee = i64::from(random % 19);
                fast.put(m, fee, i, m);
                trace.put(m, fee, i, m);
            }
            let mut size = 0;
            fast.each(|m, f, _, _| {
                assert_eq!(trace[&m].0, f);
                assert_eq!(trace.dominated(m, f), fast.dominated(m, f));
                size += 1;
            });
            assert_eq!(trace.len(), size);
        }
    }
}
