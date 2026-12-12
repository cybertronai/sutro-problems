//! Sparse pseudo-Boolean upper bound grouped by a read or a placement.
//! At most one option can be true in a group. Only attainable costs enter
//! the totalizer. An internal signal is forced if a subtree reaches its
//! threshold. The root needs only clauses forbidding over-budget pairs.
use super::sat::{Formula, Lit};
type Leaf = Vec<(usize, Lit)>;

pub struct Meter {
    groups: Vec<Leaf>,
    dense: Option<Vec<Lit>>,
}
impl Meter {
    pub fn new(n: usize, dense: bool) -> Self {
        Self {
            groups: vec![vec![]; n],
            dense: dense.then(Vec::new),
        }
    }
    pub fn pay(&mut self, group: usize, flag: Lit, w: usize) {
        if w == 0 {
            return;
        }
        if let Some(xs) = &mut self.dense {
            xs.extend(std::iter::repeat_n(flag, w))
        } else {
            self.groups[group].push((w, flag))
        }
    }
    pub fn post(self, f: &mut Formula, cap: i32) {
        if let Some(xs) = self.dense {
            f.at_most(&xs, cap);
            return;
        }
        if cap < 0 {
            f.clause(&[]);
            return;
        }
        let k = cap as usize;
        let mut leaves = vec![];
        for mut g in self.groups {
            if g.is_empty() {
                continue;
            }
            g.sort_unstable_by_key(|&(w, _)| w);
            let mut row = vec![];
            let mut previous = None;
            while let Some((w, v)) = g.pop() {
                if w > k {
                    f.clause(&[-v]);
                    continue;
                }
                let mut x = match previous {
                    None => v,
                    Some(a) => f.or(a, v),
                };
                while g.last().is_some_and(|a| a.0 == w) {
                    let (_, lit) = g.pop().unwrap();
                    x = f.or(x, lit);
                }
                previous = Some(x);
                row.push((w, x));
            }
            if !row.is_empty() {
                row.reverse();
                leaves.push(row)
            }
        }
        if leaves.len() > 1 {
            let _ = combine(f, &mut leaves, k, true);
        }
    }
}

fn combine(f: &mut Formula, leaves: &mut [Leaf], k: usize, top: bool) -> Leaf {
    if leaves.len() == 1 {
        return std::mem::take(&mut leaves[0]);
    }
    let (a, b) = leaves.split_at_mut(leaves.len() / 2);
    let a = combine(f, a, k, false);
    let b = combine(f, b, k, false);
    if top {
        for (u, x) in a {
            if let Some(&(_, y)) = b.get(b.partition_point(|&(v, _)| u + v <= k)) {
                f.clause(&[-x, -y]);
            }
        }
        return vec![];
    }
    let bound = k.min(a.last().unwrap().0 + b.last().unwrap().0);
    let mut at = vec![0; bound + 1];
    let mut select = |s: usize, f: &mut Formula| -> Lit {
        if at[s] == 0 {
            at[s] = f.var()
        }
        at[s]
    };
    for &(w, v) in a.iter().chain(&b) {
        let lit = select(w, f);
        f.clause(&[-v, lit]);
    }
    for (u, x) in a {
        for &(v, y) in &b {
            if u + v > k {
                f.clause(&[-x, -y]);
                break;
            }
            let signal = select(u + v, f);
            f.clause(&[-x, -y, signal]);
        }
    }
    let row = at
        .into_iter()
        .enumerate()
        .filter(|&(_, v)| v != 0)
        .collect::<Vec<_>>();
    for p in row.windows(2) {
        f.clause(&[-p[1].1, p[0].1])
    }
    row
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn exclusive_weights() {
        let mut rng = sutro_copy_search::Mt::native(922);
        for _ in 0..1050 {
            let count = 2 + rng.below(7);
            let mut f = Formula::default();
            let mut terms = Meter::new(count, false);
            let mut total = 0;
            for g in 0..count {
                let n = 1 + rng.below(5);
                let chosen = rng.below(n + 1);
                let mut xs = vec![];
                for i in 0..n {
                    let v = f.var();
                    let w = rng.below(14);
                    if chosen == i {
                        total += w;
                        f.clause(&[v])
                    } else {
                        f.clause(&[-v])
                    }
                    terms.pay(g, v, w);
                    xs.push(v);
                }
                f.at_most(&xs, 1);
            }
            let cap = total as i32 + rng.below(7) as i32 - 3;
            terms.post(&mut f, cap);
            assert_eq!(f.solve(0).unwrap(), Some(total as i32 <= cap));
        }
    }
}
