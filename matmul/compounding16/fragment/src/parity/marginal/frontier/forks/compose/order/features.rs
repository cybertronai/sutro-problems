//! Placement candidates based on neighboring groups of products.
//! All positions are in the order after internal copies are erased.
//! These scores only select the allowed positions. The objective
//! remains the total bill, with optional secondary rewards.
use super::{Trace, N};
use std::collections::BTreeMap;
use sutro16::Code;

pub(super) struct Selection {
    pub priority: Vec<u8>,
    pub sites: Vec<usize>,
}
impl Selection {
    fn mark(&mut self, i: usize, weight: u8) {
        self.priority[i] = self.priority[i].max(weight);
    }

    /// The two reductions after a product compete with the products
    /// that follow. Look for an opportunity to defer both until the
    /// next term of this output is available.
    fn chains(&mut self, t: &Trace<'_>, row: &[usize], gap: usize, stop: usize) {
        for (index, &id) in row.iter().enumerate() {
            let [a] = t.reads[N + id][..] else { continue };
            if a >= stop || a - id > gap || t.p.ops[a].code != Code::Add {
                continue;
            }
            let [b] = t.reads[N + a][..] else { continue };
            if b >= stop || b - a > gap || t.p.ops[b].code != Code::Add {
                continue;
            }
            if row[index + 1..].iter().any(|&u| u > b && u - b <= gap) {
                self.mark(a, 4);
                self.mark(b, 4);
                self.sites.push(id);
            }
        }
    }

    fn packet(&mut self, t: &Trace<'_>, id: usize, weight: u8, stop: usize) {
        self.mark(id, weight);
        if id + 1 < stop && t.p.ops[id + 1].code == Code::Add && t.reads[N + id].contains(&(id + 1))
        {
            self.mark(id + 1, weight);
        }
    }
    /// At least three different outputs use the same pair of A or
    /// B labels. Their first products delimit an interval in which
    /// the two raw loads can trade positions and change users.
    fn rounds(
        &mut self,
        t: &Trace<'_>,
        products: &[Vec<usize>],
        gap: usize,
        stop: usize,
        all: bool,
    ) {
        let labels = |i: usize| {
            let op = t.p.ops[i];
            let mut x = [t.tags[op.a], t.tags[op.b]];
            x.sort_unstable();
            x
        };
        let mut map = BTreeMap::<[u32; 2], Vec<[usize; 2]>>::new();
        for row in products {
            for (at, &a) in row.iter().enumerate() {
                for &b in &row[at + 1..] {
                    if b - a > gap {
                        break;
                    }
                    let (left, right) = (labels(a), labels(b));
                    for side in 0..2 {
                        let mut key = [left[side], right[side]];
                        key.sort_unstable();
                        map.entry(key).or_default().push([a, b]);
                    }
                }
            }
        }
        for row in map.values_mut() {
            row.sort_unstable();
            let mut first = 0;
            while first < row.len() {
                let mut end = first + 1;
                while end < row.len() && row[end][0] - row[first][0] <= gap {
                    end += 1;
                }
                if end - first >= 3 {
                    self.sites.push(row[first][0]);
                    for (n, &[a, b]) in row[first..end].iter().enumerate() {
                        let boundary = n == 0 || first + n + 1 == end;
                        if boundary || all {
                            self.packet(t, a, if boundary { 3 } else { 2 }, stop);
                        }
                        if all {
                            self.packet(t, b, 1, stop);
                        }
                    }
                }
                first = end;
            }
        }
    }

    /// Identify short copies shared across several products. The last
    /// product controls retirement, the first controls load timing.
    fn aliases(&mut self, t: &Trace<'_>, start: usize, stop: usize, gap: usize) {
        for i in start..stop {
            if t.p.ops[i].code != Code::Copy || t.tags[N + i] >> 31 == 0 {
                continue;
            }
            let mut row = t.reads[N + i]
                .iter()
                .copied()
                .filter(|&j| j < stop && j - i <= gap && t.p.ops[j].code == Code::Mul);
            let Some(first) = row.next() else { continue };
            let Some(last) = row.next_back() else {
                continue;
            };
            self.sites.push(i);
            self.mark(i, 2);
            self.packet(t, first, 1, stop);
            self.packet(t, last, 3, stop);
        }
    }

    pub fn new(t: &Trace<'_>, start: usize, stop: usize, mask: usize, gap: usize) -> Self {
        let mut result = Self {
            priority: vec![0; stop],
            sites: vec![],
        };
        if mask & (4096 | 8192 | 32768) != 0 {
            let mut products = vec![vec![]; 256];
            for i in start..stop {
                if t.p.ops[i].code == Code::Mul {
                    products[(t.tags[N + i] >> 16) as usize].push(i);
                }
            }
            if mask & 4096 != 0 {
                for row in &products {
                    result.chains(t, row, gap, stop);
                }
            }
            if mask & (8192 | 32768) != 0 {
                result.rounds(t, &products, gap, stop, mask & 32768 != 0);
            }
        }
        if mask & 16384 != 0 {
            result.aliases(t, start, stop, gap);
        }
        result
    }
}
