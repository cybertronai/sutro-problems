//! Remove a relay only when all its uses are inside the window. Every
//! use moves to its supplier, lengthening that supplier's lifetime.
//! A second removal may consume the result of the first, so process
//! removals from the newest relay to the oldest one.
use super::{random, Code, Config, Index, Op, N};

#[derive(Clone, Copy, Default)]
struct Link {
    id: usize,
    supplier: usize,
    end: usize,
    weight: usize,
}
#[derive(Clone, Copy, Default)]
pub(super) struct Edit {
    links: [Link; 2],
    pub count: usize,
    pub exit: super::exits::Exchange,
    pub gain: i32,
}
impl Edit {
    #[inline]
    pub fn hidden(self, at: usize) -> bool {
        self.links[..self.count].iter().any(|e| e.id == N + at)
    }
    #[inline]
    pub fn op(self, mut o: Op) -> Op {
        for link in &self.links[..self.count] {
            if o.a == link.id {
                o.a = link.supplier;
            }
            if o.b == link.id {
                o.b = link.supplier;
            }
        }
        o
    }
    #[inline]
    pub fn life(self, t: &Index<'_>, v: usize) -> (usize, usize, usize) {
        let (start, mut end, mut weight) = t.lives[v];
        for link in &self.links[..self.count] {
            if link.supplier == v {
                end = link.end;
                weight = link.weight;
            }
        }
        (start, end, weight)
    }
    pub fn sources(self) -> Vec<usize> {
        let mut keys = self.links[..self.count]
            .iter()
            .map(|link| link.supplier)
            .collect::<Vec<_>>();
        keys.sort_unstable();
        keys.dedup();
        keys
    }
    pub fn ids(self) -> Vec<usize> {
        self.links[..self.count].iter().map(|e| e.id).collect()
    }
    fn remove(mut self, t: &Index<'_>, id: usize) -> Self {
        let p = t.p;
        let supplier = p.ops[id - N].a;
        let (_, last, w) = self.life(t, id);
        let (_, other, reads) = self.life(t, supplier);
        let cost = p.tiers[supplier] as i32;
        self.gain += cost + (p.tiers[id] as i32 - cost) * w as i32;
        self.links[self.count] = Link {
            id,
            supplier,
            end: last.max(other),
            weight: reads + w - 1,
        };
        self.count += 1;
        self
    }
}
const KEEP: usize = 128;
const RANDOM: usize = 256;
pub(super) fn choices(t: &Index<'_>, lo: usize, hi: usize, c: &Config) -> Vec<Edit> {
    let cfg = c.chunks;
    let seed = c.stream.seed as u64;
    let priority = |edit: Edit| {
        let [a, b] = edit.links;
        let weight = if cfg.enabled(RANDOM) { 0 } else { -edit.gain };
        (weight, random(seed ^ ((a.id as u64) << 16) ^ b.id as u64))
    };
    let mut candidates = vec![];
    if cfg.drop > 0 {
        let mut singles = vec![];
        for i in lo..hi {
            if t.p.ops[i].code == Code::Copy && t.lives[N + i].1 <= hi {
                singles.push(Edit::default().remove(t, N + i));
            }
        }
        singles.sort_unstable_by_key(|e| priority(*e));
        singles.truncate((2 * cfg.pick).max(8));
        if cfg.drop & 1 != 0 {
            candidates.extend(&singles);
        }
        if cfg.drop & 2 != 0 {
            for (j, a) in singles.iter().enumerate() {
                for b in &singles[..j] {
                    let i = a.links[0].id;
                    let k = b.links[0].id;
                    let pair = if i > k {
                        a.remove(t, k)
                    } else {
                        b.remove(t, i)
                    };
                    candidates.push(pair);
                }
            }
        }
        candidates.sort_unstable_by_key(|e| priority(*e));
        candidates.truncate(cfg.pick);
    }
    if cfg.drop == 0 || cfg.enabled(KEEP) {
        candidates.push(Edit::default());
    }
    candidates
}
