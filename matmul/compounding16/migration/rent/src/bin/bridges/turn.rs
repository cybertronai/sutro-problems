//! Place two complete groups of products in front of one or more
//! captured A or B inputs. Each group visits the same output positions,
//! one contracted index per group. The first is free to reorder its
//! packets separately from the second. Its source value and each
//! counterpart operand can also trade places with those in the second.
use super::{axis, packet, reads, term, Chain, Code, Config, Group, Index, Op, N, W};

pub(super) struct Turn {
    pub start: usize,
    /// (First and second product op ids, first and second alias operands.)
    ports: Vec<[usize; 4]>,
    pub prefixes: Vec<Vec<usize>>,
}
fn other(op: Op, v: usize) -> usize {
    if op.a == v {
        op.b
    } else {
        debug_assert_eq!(op.b, v);
        op.a
    }
}
fn replace(op: &mut Op, v: usize, y: usize) {
    if op.a == v {
        op.a = y;
    } else {
        debug_assert_eq!(op.b, v);
        op.b = y;
    }
}
fn advance(a: &mut [usize]) -> bool {
    let Some(i) = (0..a.len() - 1).rev().find(|&j| a[j] < a[j + 1]) else {
        return false;
    };
    let j = (i + 1..a.len()).rev().find(|&j| a[j] > a[i]).unwrap();
    a.swap(i, j);
    a[i + 1..].reverse();
    true
}
fn orders(rows: &[Chain], limit: usize) -> Vec<Vec<usize>> {
    let mut list = vec![];
    let n = rows.len();
    let mut order = (0..n).collect::<Vec<_>>();
    let mut keep = |perm: &[usize]| {
        let v = perm
            .iter()
            .flat_map(|&j| rows[j].slice().iter().copied())
            .collect::<Vec<_>>();
        if !list.contains(&v) {
            list.push(v);
        }
        list.len() == limit
    };
    if keep(&order) {
        return list;
    }
    for last in 0..n {
        order.swap(last, n - 1);
        if keep(&order) {
            return list;
        }
        order[..n - 1].reverse();
        if keep(&order) {
            return list;
        }
        order[..n - 1].reverse();
        order.swap(last, n - 1);
    }
    while advance(&mut order) {
        if keep(&order) {
            break;
        }
    }
    list
}
impl Turn {
    pub fn gather(t: &Index<'_>, g: &Group, c: &Config) -> Option<Self> {
        let p = t.p;
        let s = (g.b.saturating_sub(W)..g.b)
            .rev()
            .find(|&i| p.ops[i].code == Code::Copy && axis(t, N + i) == g.axis)?;
        if p.ops[g.b].a >= N + s || t.lives[N + s].2 != g.head.len() {
            return None;
        }
        let mut i = s + 1;
        let mut rows = vec![];
        let mut ports = vec![];
        while i < g.b {
            let o = p.ops[i];
            if o.code != Code::Mul || !reads(o, N + s) {
                return None;
            }
            let r = packet(t, i);
            let j = g
                .head
                .iter()
                .find(|x| term(t, x.head()) == term(t, i))?
                .head();
            let a = other(o, N + s);
            let b = other(p.ops[j], N + g.b);
            if b >= N + s || a >= N + s {
                return None;
            }
            rows.push(r);
            ports.push([i, j, a, b]);
            i = r.last() + 1;
        }
        if i != g.b || rows.len() != g.head.len() {
            return None;
        }
        Some(Self {
            start: s,
            ports,
            prefixes: orders(&rows, c.drain_turn),
        })
    }
    pub fn exchange(&self, b: usize, ops: &mut [Op]) {
        ops.swap(self.start, b);
        for &[x, y, u, v] in &self.ports {
            replace(&mut ops[x], u, v);
            replace(&mut ops[y], v, u);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn header_order_enumerates_exactly_each_permutation() {
        let rows = (0..5)
            .map(|i| Chain {
                ids: [i * 2, i * 2 + 1, 0, 0],
                len: 2,
            })
            .collect::<Vec<_>>();
        let mut all = orders(&rows, 128);
        assert_eq!(all.len(), 120);
        assert_eq!(orders(&rows, 10), all[..10]);
        all.sort();
        all.dedup();
        assert_eq!(all.len(), 120);
        for row in all {
            for pair in row.chunks(2) {
                assert_eq!(pair[0] + 1, pair[1]);
            }
        }
    }
}
