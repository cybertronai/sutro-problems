//! Prefer windows where two input reuse opportunities overlap. A row
//! operand can serve a pair of adjacent columns, then a column operand
//! can serve several rows in a single tier-one residence. Repetition and
//! the last uses of input copies guide the search; actual gains still
//! require a complete local schedule.
use crate::trace::Trace;
use crate::trace::{N, X};
use sutro16::Code;

#[derive(Clone, Copy, Default)]
struct Uses {
    first: usize,
    count: usize,
    cheapest: usize,
    paid: usize,
    split: usize,
    ending: usize,
}
impl Uses {
    fn add(&mut self, v: usize, z: usize, expires: bool) {
        if self.count == 0 {
            self.first = v;
            self.cheapest = z;
        }
        self.count += 1;
        self.cheapest = self.cheapest.min(z);
        self.paid += z;
        self.split += usize::from(v != self.first);
        self.ending += usize::from(expires);
    }
    fn opportunity(self) -> usize {
        let existing = self.paid - self.count * self.cheapest;
        let new = self.paid.saturating_sub(self.count + self.cheapest);
        existing.max(new).min(12) + usize::from(self.split > 0) * 2
    }
}
#[derive(Clone, Copy)]
struct Product {
    symbols: [usize; 2],
    values: [usize; 2],
    late: bool,
    at: usize,
}
pub(super) fn scores(t: &Trace<'_>, width: usize, focus: usize) -> Vec<usize> {
    let p = t.p;
    let tags = &t.tags;
    let lives = &t.life;
    let mut ord = [0usize; 256];
    let mut products = Vec::new();
    for (i, op) in p.ops.iter().enumerate() {
        if op.code != Code::Mul {
            continue;
        }
        let g = (tags[i + N] >> 16) as usize;
        let values = [op.a, op.b];
        products.push(Product {
            symbols: values.map(|v| (tags[v] & 511) as usize),
            values,
            late: ord[g] >= 14,
            at: i,
        });
        ord[g] += 1;
    }
    let mut result = Vec::with_capacity(products.len() - width + 1);
    let mut uses = [Uses::default(); N];
    let mut previous = [X; N];
    let mut seen = Vec::with_capacity(2 * width);
    for group in products.windows(width) {
        let hi = group.last().unwrap().at + 1;
        let mut final_pair = 0;
        for &q in group {
            final_pair += usize::from(q.late);
            for (s, v) in q.symbols.into_iter().zip(q.values) {
                let item = &mut uses[s];
                if item.count == 0 {
                    seen.push(s)
                }
                item.add(v, p.tiers[v], v != previous[s] && lives[v].1 <= hi);
                previous[s] = v;
            }
        }
        let mut switch = 0;
        let mut compression = 0;
        let mut longest = 0;
        for &s in &seen {
            let item = uses[s];
            if item.count < 2 {
                continue;
            }
            longest = longest.max(item.count);
            compression += (item.count - 1) * item.opportunity() * (1 + item.ending.min(2));
        }
        for q in group {
            let [a, b] = q.symbols.map(|s| uses[s]);
            for (long, short) in [(a, b), (b, a)] {
                if long.count < 3 || short.count < 2 {
                    continue;
                }
                let scale = 1 + long.opportunity() + short.opportunity();
                switch = switch.max((long.count - 2) * (short.count - 1) * scale);
            }
        }
        let score = match focus {
            14 => switch * 8 + longest,
            15 => compression * 2 + switch,
            _ => (switch * 4 + compression + longest) * (1 + final_pair.min(5)),
        };
        result.push(score);
        for s in seen.drain(..) {
            uses[s] = Uses::default();
            previous[s] = X;
        }
    }
    result
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn overlapping_pairs_need_three_uses_along_one_axis() {
        let p = sutro16::Program::parse(include_str!("../../seeds/best_62036.ir")).unwrap();
        let trace = Trace::new(&p).unwrap();
        assert!(scores(&trace, 2, 14).iter().all(|&x| x <= 2));
        for mode in 14..=16 {
            let values = scores(&trace, 9, mode);
            assert_eq!(values.len(), 4088);
            assert!(values.iter().any(|&v| v > 14));
        }
    }
}
