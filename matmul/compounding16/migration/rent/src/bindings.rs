//! Optional local changes of producers and readers. A raw edge can use
//! any in-window alias of its exact input. Each connected addition tree
//! can regroup its leaves so long as it retains the existing root.
use crate::{Bounds, Config, N};
use highs::{Col, RowProblem};
use sutro16::{Code, Program};

struct Target {
    i: usize,
    side: usize, // 0,1 for one operand or 2 for both addition operands
    edges: Vec<(usize, Col)>,
}
pub struct Bindings {
    pub optional: Vec<Vec<(usize, Col)>>,
    pub discount: Vec<usize>,
    pub costs: Vec<(Col, f64)>,
    pub affected: Vec<[bool; 2]>,
    targets: Vec<Target>,
    pub raw: Vec<bool>,
    pub disabled: Vec<(usize, Col)>,
}
impl Bindings {
    fn raw_edge(
        &mut self,
        db: &mut RowProblem,
        p: &Program,
        c: &Config,
        i: usize,
        orig: usize,
        v: usize,
    ) -> Col {
        let changed = if v != orig { c.tie } else { 0. };
        let diff = p.tiers[v] as f64 - p.tiers[orig] as f64;
        let edge = db.add_column_with_integrality(diff + changed, 0..=1, c.integer);
        if diff != 0. {
            self.costs.push((edge, diff));
        }
        self.optional[v].push((i, edge));
        self.raw[v] = true;

        edge
    }
    pub fn new(
        db: &mut RowProblem,
        p: &Program,
        (lo, hi): Bounds,
        c: &Config,
        roles: &crate::roles::Roles,
    ) -> Result<Self, String> {
        let mut b = Self {
            optional: vec![vec![]; N + hi],
            discount: vec![0; N + hi],
            costs: vec![],
            affected: vec![[false; 2]; hi - lo],
            targets: vec![],
            raw: vec![false; N + hi],
            disabled: vec![],
        };
        if c.rebind {
            let tags = p.tags()?;
            let lives = p.lives();
            let mut candidates = vec![vec![]; N];
            let mut targets = vec![vec![]; N];
            for v in 0..N + hi {
                if tags[v] >> 31 != 0 && lives[v].1.saturating_add(c.elastic) > lo {
                    candidates[tags[v] as usize % N].push(v);
                }
            }
            for (i, op) in p.ops[lo..hi].iter().enumerate() {
                if let Some(list) = roles.items.get(lo + i).filter(|x| !x.is_empty()) {
                    b.affected[i] = [true, true];
                    for (side, orig) in [op.a, op.b].into_iter().enumerate() {
                        b.discount[orig] += 1;
                        let mut edges = vec![];
                        for choice in list {
                            let mut equality = vec![(choice.choice, -1.)];
                            for &v in &candidates[choice.raw[side]] {
                                let edge = b.raw_edge(db, p, c, i, orig, v);
                                edges.push((v, edge));
                                equality.push((edge, 1.));
                            }
                            db.add_row(0..=0, equality);
                        }
                        b.targets.push(Target { i, side, edges });
                    }
                    continue;
                }
                for (s, v) in [op.a, op.b].into_iter().enumerate() {
                    if s == 1 && op.code == Code::Copy {
                        break;
                    }
                    if tags[v] >> 31 != 0 {
                        targets[tags[v] as usize % N].push((i, s, v));
                    }
                }
            }
            for (pool, reads) in candidates.iter().zip(targets) {
                if (pool.len() < 2 && c.elastic == 0) || reads.is_empty() {
                    continue;
                }
                for (i, side, orig) in reads {
                    b.affected[i][side] = true;
                    b.discount[orig] += 1;
                    let mut edges = vec![];
                    for &v in pool {
                        if v == i + N + lo {
                            continue;
                        }
                        edges.push((v, b.raw_edge(db, p, c, i, orig, v)));
                    }
                    if c.prune && p.ops[lo + i].code == Code::Copy {
                        let v = lo + i + N;
                        let charge = -(p.tiers[orig] as f64);
                        let disabled = db.add_column(charge - c.trim, 0..=1);
                        b.disabled.push((v, disabled));
                        b.raw[v] = true;
                        b.costs.push((disabled, charge));
                        db.add_row(
                            1..=1,
                            edges.iter().map(|&(_, x)| (x, 1.)).chain([(disabled, 1.)]),
                        );
                    } else {
                        db.add_row(1..=1, edges.iter().map(|&(_, x)| (x, 1.)));
                    }
                    b.targets.push(Target { i, side, edges });
                }
                // A source retiring in the window must retain a read there.
                for &v in pool {
                    if c.elastic == 0 && lives[v].1 <= hi {
                        db.add_row(1.., b.optional[v].iter().map(|&(_, x)| (x, 1.)));
                    }
                }
            }
        }
        if c.regroup {
            let adds = |v: usize| v >= N + lo && p.ops[v - N].code == Code::Add;
            let mut used = vec![false; hi - lo];
            for root in (lo..hi).rev() {
                if used[root - lo] || p.ops[root].code != Code::Add {
                    continue;
                }
                let mut tree = vec![root];
                let mut source = vec![];
                let mut k = 0;
                while k < tree.len() {
                    let i = tree[k];
                    used[i - lo] = true;
                    let op = p.ops[i];
                    for v in [op.a, op.b] {
                        source.push(v);
                        if adds(v) {
                            tree.push(v - N);
                        }
                    }
                    k += 1;
                }
                if tree.len() < 2 {
                    continue;
                }
                // Each term is consumed exactly once, in any of the
                // additions. The only internal value not consumed is root.
                for i in tree {
                    let op = p.ops[i];
                    b.affected[i - lo] = [true, true];
                    let mut edges = vec![];
                    for &v in &source {
                        if v == N + i {
                            continue;
                        }
                        let changed = if v != op.a && v != op.b { c.tie } else { 0. };
                        let edge = db.add_column_with_integrality(changed, 0..=1, c.integer);
                        b.optional[v].push((i - lo, edge));
                        edges.push((v, edge));
                    }
                    db.add_row(2..=2, edges.iter().map(|&(_, x)| (x, 1.)));
                    b.targets.push(Target {
                        i: i - lo,
                        side: 2,
                        edges,
                    });
                }
                for v in source {
                    db.add_row(1..=1, b.optional[v].iter().map(|&(_, x)| (x, 1.)));
                }
            }
        }
        Ok(b)
    }
    pub fn precede(&self, db: &mut RowProblem, earlier: &[Vec<Col>], lo: usize) {
        for (birth, reads) in self.optional[N + lo..].iter().enumerate() {
            for &(i, edge) in reads {
                db.add_row(..=0, [(edge, 1.), (earlier[birth][i], -1.)]);
            }
        }
    }

    /// The fixed part of a raw read already charges the source's old
    /// tier. Charge the tier change conditional on selecting that edge.
    pub fn charge(&mut self, db: &mut RowProblem, v: usize, old: usize, menu: &[(usize, Col)]) {
        if v >= self.raw.len() || !self.raw[v] || menu.is_empty() {
            return;
        }
        for &(_, edge) in &self.optional[v] {
            let mut extra = vec![];
            for &(z, choice) in menu {
                let cost = z as f64 - old as f64;
                let x = db.add_column(cost, 0..=1);
                self.costs.push((x, cost));
                db.add_row(..=0, [(x, 1.), (choice, -1.)]);
                extra.push((x, 1.));
            }
            extra.push((edge, -1.));
            db.add_row(..=0, &extra);
            extra.extend(menu.iter().map(|&(_, x)| (x, -1.)));
            db.add_row(-1.., extra);
        }
    }

    pub fn apply(&self, p: &mut Program, values: &[f64], lo: usize) -> Option<usize> {
        let mut changed = 0;
        for t in &self.targets {
            let mut selected = vec![];
            for &(v, col) in &t.edges {
                let x = values[col.index()];
                if (x - x.round()).abs() > 1e-6 {
                    return None;
                }
                if x > 0.5 {
                    selected.push(v)
                }
            }
            let op = &mut p.ops[lo + t.i];
            let old = *op;
            match (t.side, selected.as_slice()) {
                (0, [])
                    if op.code == Code::Copy
                        && self.disabled.iter().any(|&(v, col)| {
                            v == lo + N + t.i && values[col.index()] > 1. - 1e-6
                        }) => {}
                (0, [v]) => {
                    op.a = *v;
                    if op.code == Code::Copy {
                        op.b = *v;
                    }
                }
                (1, [v]) => {
                    op.b = *v;
                }
                (2, [a, b]) => {
                    if old.a == *b || old.b == *a {
                        (op.a, op.b) = (*b, *a)
                    } else {
                        (op.a, op.b) = (*a, *b)
                    }
                }
                _ => return None,
            }
            changed += usize::from(*op != old);
        }
        Some(changed)
    }
}
