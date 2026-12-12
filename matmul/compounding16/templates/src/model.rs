//! Harvest abstract schedules from another part of the same program.
//! A pattern records the order of the output groups, stripping the
//! original matrix labels. Each product also has an ordinal within its
//! group when ordered by contraction index.
use crate::trace::Tile;
use crate::MAX;
use std::collections::BTreeMap;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd)]
pub struct Token {
    pub id: u8,
    pub rank: u8,
    pub n: u8,
    pub first: bool,
    pub last: bool,
}
#[derive(Clone, Debug)]
pub struct Pattern {
    pub source: usize,
    pub code: Vec<Token>,
    pub freq: usize,
    pub merit: i32,
}
impl Pattern {
    pub fn from(t: &Tile) -> Self {
        let mut seen = [false; MAX];
        let mut map = [0u8; MAX];
        let mut id = 0;
        let mut remaining = t.visibility();
        let mut code = vec![];
        for (j, p) in t.tasks.iter().enumerate() {
            let r = p.row;
            let first = !seen[r];
            if first {
                seen[r] = true;
                map[r] = id;
                id += 1
            }
            remaining &= !(1u32 << j);
            code.push(Token {
                id: map[r],
                rank: p.rank,
                n: t.groups[r].mask.count_ones() as u8,
                first,
                last: remaining & t.groups[r].mask == 0,
            })
        }
        Self {
            source: t.start,
            code,
            freq: 1,
            merit: t.paid - t.lower,
        }
    }
    pub fn family(&self) -> [u8; 7] {
        let mut row = [0; 7];
        for t in &self.code {
            if t.first {
                row[t.n as usize] += 1
            }
        }
        row
    }
}
type Patterns = BTreeMap<Vec<Token>, (Pattern, usize)>;
/// Deduplicate exactly equal patterns. Keep two representatives when
/// possible so every destination can use an actually distant example.
#[derive(Default)]
pub struct Catalogue(BTreeMap<[u8; 7], Patterns>);
impl Catalogue {
    pub fn insert(&mut self, pattern: Pattern) {
        let entry = self.0.entry(pattern.family()).or_default();
        let source = pattern.source;
        if let Some((old, other)) = entry.get_mut(&pattern.code) {
            old.freq += 1;
            old.merit = old.merit.min(pattern.merit);
            if source.abs_diff(old.source) > other.abs_diff(old.source) {
                *other = source
            }
        } else {
            entry.insert(pattern.code.clone(), (pattern, source));
        }
    }
    pub fn candidates(&self, p: &Pattern, distance: usize) -> Vec<(&Pattern, usize)> {
        self.0
            .get(&p.family())
            .into_iter()
            .flat_map(|m| m.values())
            .filter_map(|(q, alt)| {
                let source = if p.source.abs_diff(q.source) > p.source.abs_diff(*alt) {
                    q.source
                } else {
                    *alt
                };
                (source.abs_diff(p.source) >= distance && p.code != q.code).then_some((q, source))
            })
            .collect()
    }
    pub fn size(&self) -> usize {
        self.0.values().map(|m| m.len()).sum()
    }
}

#[derive(Clone, Copy, Debug)]
pub enum Mode {
    Fixed,
    Direct,
    Reverse,
    Flexible,
    Any,
}
#[derive(Clone, Debug)]
pub struct Order {
    pub source: usize,
    pub mode: Mode,
    pub steps: Vec<(Token, u32)>,
}
impl Order {
    pub fn new(t: &Tile, donor: &Pattern, source: usize, mode: Mode) -> Self {
        let mut steps = vec![];
        for (i, &item) in donor.code.iter().enumerate() {
            let mut mask = 0;
            for (j, p) in t.tasks.iter().enumerate() {
                let same = t.groups[p.row].mask.count_ones() as u8 == item.n;
                let eligible = match mode {
                    Mode::Fixed => i == j,
                    Mode::Direct => same && p.rank == item.rank,
                    Mode::Reverse => same && p.rank + item.rank + 1 == item.n,
                    Mode::Flexible => same,
                    Mode::Any => true,
                };
                if eligible {
                    mask |= 1u32 << j
                }
            }
            steps.push((item, mask))
        }
        Self {
            source,
            mode,
            steps,
        }
    }
}
