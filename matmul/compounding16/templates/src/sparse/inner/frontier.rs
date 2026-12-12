//! A lower bound on reassigning two to four contracted indices.
//!
//! Relax consistency between A and B. A row or column may choose its own
//! permutation of the selected k values for each of the 16 outputs. Keep
//! its old aggregate raw-input occupancy at every tier and every gap as
//! an upper bound. Minimize its reads over permutations and copy trees.
//! A negative line optimum alone does not produce a valid full program.
pub(in crate::sparse) mod cell;
mod quote;
#[cfg(test)]
mod tests;

use super::*;
use crate::sparse::switches::color::Coloring;
use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hash, Hasher};

const WIDTH: usize = 4;
const DONE: u16 = u16::MAX;
type TierSet = u32;
type Map<T, U> = HashMap<T, U, BuildHasherDefault<Mixer>>;
type Table = Map<State, i32>;

#[derive(Default)]
struct Mixer(u64);
impl Hasher for Mixer {
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.write_u64(b as u64)
        }
    }
    fn write_u32(&mut self, x: u32) {
        self.write_u64(x as u64)
    }
    fn write_u64(&mut self, x: u64) {
        self.0 = (self.0.rotate_left(17) ^ x).wrapping_mul(0x9E3779B97F4A7C15)
    }
    fn finish(&self) -> u64 {
        self.0 ^ (self.0 >> 32)
    }
}

#[derive(Clone, Copy, Eq, PartialEq)]
struct State {
    // All columns (or all rows for B) consumed by each k so far.
    seen: [u16; WIDTH],
    // One bit per tier. A second alias of the same role at the same
    // tier has no extra routing value when copies may be reparented.
    names: [TierSet; WIDTH],
}
impl Hash for State {
    fn hash<H: Hasher>(&self, h: &mut H) {
        let [a, b, c, d] = self.names;
        let [x, y, z, w] = self.seen;
        h.write_u64(a as u64 | (b as u64) << 32);
        h.write_u64(c as u64 | (d as u64) << 32);
        h.write_u64(x as u64 | (y as u64) << 16 | (z as u64) << 32 | (w as u64) << 48);
    }
}
impl State {
    // Labels on the one line are interchangeable. Sorting keeps the
    // seen set linked to its owner's tier set at all times.
    fn canonical(mut self) -> Self {
        for (i, j) in [(0, 1), (2, 3), (0, 2), (1, 3), (1, 2)] {
            if (self.names[i], self.seen[i]) > (self.names[j], self.seen[j]) {
                self.names.swap(i, j);
                self.seen.swap(i, j);
            }
        }
        self
    }
}
#[derive(Clone, Copy, Default)]
struct Space {
    one: TierSet,
    two: TierSet,
    three: TierSet,
    four: TierSet,
}
impl Space {
    fn include(&mut self, slack: Slots, limit: usize) {
        for (z, &room) in slack.iter().enumerate().take(limit + 1).skip(1) {
            for _ in 0..room.min(WIDTH as i8) {
                self.add(z)
            }
        }
    }
    fn add(&mut self, z: usize) {
        let bit = 1 << z;
        self.four |= self.three & bit;
        self.three |= self.two & bit;
        self.two |= self.one & bit;
        self.one |= bit;
    }
    // Retaining a legal owner never costs anything. Future conflicts
    // may evict it, so keeping a superset dominates deleting it early.
    fn keep(&self, s: State, price: i32, out: &mut Table) {
        self.apply(s, &mut |s| {
            let slot = out.entry(s.canonical()).or_insert(price);
            *slot = (*slot).min(price);
        });
    }
    fn apply(&self, mut s: State, emit: &mut impl FnMut(State)) {
        for i in 0..WIDTH {
            if s.seen[i] == DONE {
                s.names[i] = 0
            } else {
                s.names[i] &= self.one;
                if s.names[i] == 0 {
                    return;
                }
            }
        }
        self.evict(s, emit)
    }
    fn evict(&self, s: State, emit: &mut impl FnMut(State)) {
        let [a, b, c, d] = s.names;
        let twice = ((a & b) | (c & d) | ((a | b) & (c | d))) & !self.two;
        let thrice = ((a & b & (c | d)) | (c & d & (a | b))) & !self.three;
        let all = a & b & c & d & !self.four;
        let conflict = twice | thrice | all;
        if conflict == 0 {
            emit(s);
            return;
        }
        let bit = conflict & conflict.wrapping_neg();
        // Keep one owner if the capacity is one. Otherwise, try
        // dropping each owner separately and recheck all capacities.
        for i in 0..WIDTH {
            if s.names[i] & bit == 0 {
                continue;
            }
            let mut t = s;
            if twice & bit != 0 {
                for j in 0..WIDTH {
                    if i != j {
                        t.names[j] &= !bit
                    }
                }
            } else {
                t.names[i] &= !bit;
            }
            if (0..WIDTH).all(|j| t.names[j] != 0 || t.seen[j] == DONE) {
                self.evict(t, emit)
            }
        }
    }
}

#[derive(Clone, Copy)]
struct Port {
    bit: u16,
    before: TierSet,
    room: Space,
    slots: TierSet,
}
struct Line {
    width: usize,
    start: State,
    events: Vec<Port>,
    paid: i32,
}
impl Line {
    fn build(
        t: &Trace<'_>,
        ix: &Index,
        set: &[usize],
        index: usize,
        c: &Params,
        space: Option<&Coloring>,
    ) -> Self {
        let mut start = State {
            seen: [DONE; WIDTH],
            names: [0; WIDTH],
        };
        let mut reads = vec![];
        let mut cells = vec![];
        let mut paid = 0;
        for (owner, &k) in set.iter().enumerate() {
            let id = if index < 16 {
                16 * index + k
            } else {
                256 + 16 * k + index - 16
            };
            start.seen[owner] = 0;
            start.names[owner] = 1 << t.p.tiers[id];
            for &v in &ix.aliases[id] {
                let (a, b, _) = t.live[v];
                let z = t.p.tiers[v];
                cells.push((a, b, z));
                for &i in &ix.reads[v] {
                    let bit = if t.p.ops[i].code == Code::Mul {
                        let tag = t.tags[N + i];
                        let other = if index < 16 {
                            (tag >> 16) & 15
                        } else {
                            (tag >> 20) & 15
                        };
                        1u16 << other
                    } else {
                        0
                    };
                    reads.push((i, bit));
                    paid += z as i32;
                }
            }
        }
        reads.sort_unstable();
        let mut events = vec![];
        let mut remaining = [0usize; 16];
        let cheap = TierSet::MAX >> (K - 1 - c.cheap);
        let mut previous = None;
        for (step, &(at, bit)) in reads.iter().enumerate() {
            if bit != 0 {
                remaining[bit.trailing_zeros() as usize] += 1
            }
            let mut before = Space::default();
            let mut after = Space::default();
            for &(a, b, z) in &cells {
                if a <= at && at < b {
                    before.add(z)
                }
                if a <= at + 1 && at + 1 < b {
                    after.add(z)
                }
            }
            let mut active = previous.unwrap_or(before.one);
            if let Some(free) = space {
                before.include(t.room[at], c.spare);
                if let Some(&(next, _)) = reads.get(step + 1) {
                    // A borrowed slot must stay free until the next event.
                    after.include(free.room(at + 1, next + 1), c.spare);
                }
            }
            for _ in 0..c.slots {
                events.push(Port {
                    bit: 0,
                    before: active,
                    room: before,
                    slots: before.one & cheap,
                });
                active = before.one;
            }
            previous = Some(after.one);
            let slots = if bit == 0 { after.one } else { 0 };
            events.push(Port {
                bit,
                before: active,
                room: after,
                slots,
            });
        }
        assert_eq!(remaining, [set.len(); 16]);
        Self {
            width: set.len(),
            start,
            events,
            paid,
        }
    }
}
impl Port {
    fn transitions(&self, s: State, price: i32, out: &mut Table) {
        if self.bit == 0 {
            self.room.keep(s, price, out);
            for i in 0..WIDTH {
                if s.seen[i] == DONE {
                    continue;
                }
                let fee = s.names[i].trailing_zeros() as i32;
                let mut allow = self.slots & !s.names[i];
                while allow != 0 {
                    let bit = allow & allow.wrapping_neg();
                    allow ^= bit;
                    let mut t = s;
                    t.names[i] |= bit;
                    self.room.keep(t, price + fee, out)
                }
            }
        } else {
            for i in 0..WIDTH {
                if s.seen[i] & self.bit == 0 {
                    let fee = s.names[i].trailing_zeros() as i32;
                    let mut t = s;
                    t.seen[i] |= self.bit;
                    self.room.keep(t, price + fee, out)
                }
            }
        }
    }
}
#[derive(Default)]
struct Answer {
    delta: Option<i32>,
    states: usize,
    peak: usize,
}
impl Line {
    fn evaluate(&self, cap: usize, level: usize) -> Answer {
        let mut a = Table::default();
        let mut b = Table::default();
        a.insert(self.start, 0);
        let mut report = Answer::default();
        let mut bounds = (level != 0).then(|| quote::Bounds::build(self, level));
        for (j, e) in self.events.iter().enumerate() {
            report.states += a.len();
            report.peak = report.peak.max(a.len());
            if a.len() > cap {
                return report;
            }
            b.clear();
            for (&s, &price) in &a {
                // The old schedule is a feasible upper bound. Only
                // lines that can beat it require further enumeration.
                if price >= self.paid
                    || bounds
                        .as_mut()
                        .is_some_and(|u| u.reject(j, &s, a.len(), self.paid - price))
                {
                    continue;
                }
                e.transitions(s, price, &mut b);
            }
            std::mem::swap(&mut a, &mut b);
            if a.is_empty() {
                break;
            }
        }
        let optimum = a
            .values()
            .copied()
            .min()
            .unwrap_or(self.paid)
            .min(self.paid);
        report.delta = Some(optimum - self.paid);
        report
    }
}
fn combinations(prefix: &mut Vec<usize>, n: usize, from: usize, out: &mut Vec<Vec<usize>>) {
    if prefix.len() == n {
        out.push(prefix.clone());
        return;
    }
    for i in from..=16 - (n - prefix.len()) {
        prefix.push(i);
        combinations(prefix, n, i + 1, out);
        prefix.pop();
    }
}

pub(in crate::sparse) fn search(
    t: &Trace<'_>,
    ix: &Index,
    args: &Args,
    c: &Options,
) -> Result<ResultSet, String> {
    let p = &c.inner;
    let width = p.width;
    if !(2..=WIDTH).contains(&width)
        || p.level > 2
        || p.graph == 0
        || p.graph > 12_000_000
        || p.cheap >= K
        || p.slots > 3
        || p.loans > 0
        || p.spare > 8
        || !p.pair.is_empty()
            && (p.pair.len() != width
                || p.pair.iter().any(|&v| v > 15)
                || p.pair.windows(2).any(|s| s[1] <= s[0]))
    {
        return Err("invalid --kind k-bound parameters".into());
    }
    let space = (p.spare > 0).then(|| Coloring::new(t));
    let mut groups = vec![];
    if p.pair.is_empty() {
        combinations(&mut vec![], width, 0, &mut groups)
    } else {
        groups.push(p.pair.clone())
    }
    if c.shuffle {
        Rng(args.cfg.seed).shuffle(&mut groups)
    }
    groups.truncate(args.count);
    let mut states = 0;
    let mut peak = 0;
    let mut limited = 0;
    let mut complete = 0;
    let mut better = 0;
    let mut best = 0;
    let mut details = vec![];
    let mut rows = 0;
    for set in &groups {
        let mut sums = vec![];
        let mut charges = vec![];
        let mut expanded = 0;
        let mut largest = 0;
        for i in 0..32 {
            let line = Line::build(t, ix, set, i, p, space.as_ref());
            let result = line.evaluate(p.graph, p.level);
            sums.push(result.delta);
            charges.push(line.paid);
            expanded += result.states;
            largest = largest.max(result.peak);
            limited += usize::from(result.delta.is_none());
            rows += 1;
        }
        let bound = sums.iter().copied().sum::<Option<i32>>();
        if let Some(price) = bound {
            complete += 1;
            better += usize::from(price < 0);
            best = best.min(price);
        }
        states += expanded;
        peak = peak.max(largest);
        details.push(json!({"k":set,"line_costs":charges,"delta":sums,"bound":bound,"states":expanded,"peak":largest}));
    }
    let data = json!({"width":width,"groups":groups.len(),"complete":complete,"negative":better,"best_delta":best,
        "lines":rows,"peak":peak,"accepted":0,"slots":p.slots,"cheap":p.cheap,"slack":p.spare,
        "search":{"calls":rows,"expanded":states,"limited":limited,"completed":rows-limited}});
    Ok(ResultSet {
        q: t.p.clone(),
        data,
        details: Value::Array(details),
        changed: false,
    })
}
