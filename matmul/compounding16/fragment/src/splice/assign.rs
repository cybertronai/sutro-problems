//! Assign each crossing lifetime the price it had on one of the
//! two sides. Once a tier is fixed, all affected prefix intervals
//! reach the cut and all suffix intervals start there. A running
//! bitset and a range minimum give every capacity constraint.
use super::{Counts, Frame, Options, Port, Vertex};
use crate::Slots;

pub(crate) struct RangeMin(Vec<Vec<Slots>>);
impl RangeMin {
    pub(super) fn row(&self, i: usize) -> &Slots {
        &self.0[0][i]
    }
    pub fn new(free: Vec<Slots>) -> Self {
        let n = free.len();
        let mut table = vec![free];
        let mut half = 1;
        while 2 * half <= n {
            let prev = table.last().unwrap();
            let mut next = Vec::with_capacity(n + 1 - 2 * half);
            for (a, b) in prev.iter().zip(&prev[half..]) {
                let mut row = *a;
                for (u, &v) in row.iter_mut().zip(b) {
                    *u = (*u).min(v);
                }
                next.push(row);
            }
            table.push(next);
            half *= 2;
        }
        Self(table)
    }
    pub(crate) fn min(&self, lo: usize, hi: usize, tier: usize) -> i8 {
        let level = (hi - lo).ilog2() as usize;
        let row = &self.0[level];
        row[lo][tier].min(row[hi - (1 << level)][tier])
    }
}
#[derive(Clone, Copy, Debug)]
struct Rule {
    plus: u64,
    minus: u64,
    cap: i32,
}
impl Rule {
    #[inline]
    fn accepts(&self, assigned: u64, chosen: u64) -> bool {
        // Unset variables may still choose a negative contribution.
        (self.plus & chosen).count_ones() as i32
            - (self.minus & (chosen | !assigned)).count_ones() as i32
            <= self.cap
    }
}
fn rules(f: &Frame, cut: usize, ports: &[Port], left: bool, out: &mut Vec<Rule>) {
    let mut list = Vec::with_capacity(2 * ports.len());
    for (i, p) in ports.iter().enumerate() {
        if (left && f.live[p.left].0 > cut) || (!left && f.live[p.right].1 <= cut) {
            continue;
        }
        let at = if left {
            f.live[p.left].0
        } else {
            usize::MAX - f.live[p.right].1
        };
        list.push((p.a, at, i, false));
        list.push((p.b, at, i, true));
    }
    list.sort_unstable();
    let mut plus = 0u64;
    let mut minus = 0u64;
    let mut active = 0;
    for (j, &(z, at, i, positive)) in list.iter().enumerate() {
        if active != z {
            plus = 0;
            minus = 0;
            active = z;
        }
        if positive {
            plus |= 1 << i;
        } else {
            minus |= 1 << i;
        }
        let next = list.get(j + 1).filter(|q| q.0 == z).map(|q| q.1);
        if next == Some(at) {
            continue;
        }
        let (lo, hi) = if left {
            (at, next.unwrap_or(cut + 1))
        } else {
            (next.map_or(cut, |v| usize::MAX - v), usize::MAX - at)
        };
        let spare = f.room.min(lo, hi, z) as i32;
        // A set bit assigns the suffix price to the crossing value.
        // On the right those bits leave the original placement intact,
        // so write the constraint in terms of its complement.
        let cap = if left {
            spare
        } else {
            spare + plus.count_ones() as i32 - minus.count_ones() as i32
        };
        if cap < plus.count_ones() as i32 {
            out.push(Rule { plus, minus, cap });
        }
    }
}

struct Search<'a> {
    rules: Vec<Rule>,
    ports: &'a [Port],
    best: i32,
    result: Option<u64>,
    remaining: usize,
}
impl Search<'_> {
    fn visit(&mut self, step: usize, chosen: u64, cost: i32) {
        if cost >= self.best || self.remaining == 0 {
            return;
        }
        self.remaining -= 1;
        let assigned = (1u64 << step) - 1;
        if self.rules.iter().any(|r| !r.accepts(assigned, chosen)) {
            return;
        }
        if step == self.ports.len() {
            self.best = cost;
            self.result = Some(chosen);
            return;
        }
        let p = self.ports[step];
        let one = chosen | (1 << step);
        if p.change < 0 {
            self.visit(step + 1, one, cost);
            self.visit(step + 1, chosen, cost - p.change)
        } else {
            self.visit(step + 1, chosen, cost);
            self.visit(step + 1, one, cost + p.change)
        }
    }
}

pub(super) fn choose(
    a: Vertex<'_>,
    b: Vertex<'_>,
    ports: &mut [Port],
    mut cost: i32,
    limit: i32,
    c: Options,
    stats: &mut Counts,
) -> Option<(i32, u64)> {
    for p in ports.iter_mut() {
        let left_used = (a.frame.live[p.left].2 - a.front.remaining[p.left]) as i32;
        let right_uses = if p.joined == 0 {
            b.front.remaining[p.right]
        } else {
            p.joined
        } as i32;
        let delta = p.b as i32 - p.a as i32;
        cost += if delta < 0 {
            delta * left_used
        } else {
            -delta * right_uses
        };
        // Prefix price leaves prefix charges intact and changes all
        // suffix uses. Suffix price has the opposite effect.
        p.change = delta * (left_used + right_uses);
    }
    if cost >= limit {
        return None;
    }
    stats.affordable += 1;
    ports.sort_by_key(|p| std::cmp::Reverse(p.change.abs()));
    let mut ruleset = vec![];
    rules(a.frame, a.cut, ports, true, &mut ruleset);
    rules(b.frame, b.cut, ports, false, &mut ruleset);
    let mut s = Search {
        rules: ruleset,
        ports,
        best: limit,
        result: None,
        remaining: c.nodes,
    };
    s.visit(0, 0, cost);
    stats.nodes += c.nodes - s.remaining;
    stats.limited += usize::from(s.remaining == 0);
    s.result.map(|assignment| (s.best, assignment))
}
