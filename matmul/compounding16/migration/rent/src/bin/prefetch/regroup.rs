//! A reduction value is used once. Any two disjoint terms of the same
//! output can feed the next addition. The number of uses at each old
//! reader is fixed. Each assignment option now chooses a retiring read
//! as well as a tier. The linear assignment prices admit a safe bound
//! even when the cheapest reassociation differs from the original one.
use super::{
    clock::{Clock, Life},
    Config, Program, Z,
};
use crate::{Code, N};
use std::cmp::Reverse;
use std::collections::BTreeMap;

const BIG: f64 = 1e12;
const EPS: f64 = 1e-6;

/// Hungarian potentials on the row/column assignment. Identical
/// deadlines are repeated so that the matrix is square.
fn price(table: &[Vec<f64>]) -> (Vec<f64>, Vec<f64>) {
    let n = table.len();
    let mut u = vec![0.; n + 1];
    let mut v = vec![0.; n + 1];
    let mut match_col = vec![0; n + 1];
    let mut way = vec![0; n + 1];
    for i in 1..=n {
        match_col[0] = i;
        let mut j = 0;
        let mut min = vec![BIG; n + 1];
        let mut used = vec![false; n + 1];
        loop {
            used[j] = true;
            let row = match_col[j];
            let mut delta = BIG;
            let mut next = 0;
            for k in 1..=n {
                if used[k] {
                    continue;
                }
                let fee = table[row - 1][k - 1] - u[row] - v[k];
                if fee < min[k] {
                    min[k] = fee;
                    way[k] = j;
                }
                if min[k] < delta {
                    delta = min[k];
                    next = k;
                }
            }
            assert!(next != 0 && delta < BIG / 2.);
            for k in 0..=n {
                if used[k] {
                    u[match_col[k]] += delta;
                    v[k] -= delta
                } else {
                    min[k] -= delta
                }
            }
            j = next;
            if match_col[j] == 0 {
                break;
            }
        }
        while j != 0 {
            match_col[j] = match_col[way[j]];
            j = way[j];
        }
    }
    (u[1..].to_vec(), v[1..].to_vec())
}
#[derive(Clone, Debug)]
pub(super) struct Offer {
    pub e: usize,
    pub z: usize,
    pub slot: usize,
    pub extra: f64,
}
#[derive(Debug)]
pub(super) struct Producer {
    pub v: usize,
    pub s: usize,
    pub old: usize,
    pub offers: Vec<Offer>,
}
#[derive(Debug, Default)]
pub(super) struct Terms {
    pub outputs: Vec<usize>,
    pub mask: Vec<bool>,
    pub inputs: Vec<Producer>,
    pub slots: Vec<Vec<usize>>,
    pub credit: f64,
}
impl Terms {
    fn append(&mut self, values: &[usize], lives: &[Life], p: &Clock<'_>) {
        let cost = |a: usize, b: usize| {
            let s = lives[a].0;
            let e = lives[b].1;
            if s >= e {
                return BIG;
            }
            let x = p.at(s);
            let y = p.at(e);
            (1..Z).map(|z| z as f64 + y[z] - x[z]).fold(BIG, f64::min)
        };
        let fees = values
            .iter()
            .map(|&a| values.iter().map(|&b| cost(a, b)).collect::<Vec<_>>())
            .collect::<Vec<_>>();
        let (u, v) = price(&fees);
        let mut slots = BTreeMap::<usize, (usize, f64)>::new();
        for (i, &id) in values.iter().enumerate() {
            self.mask[id] = true;
            let deadline = lives[id].1;
            let (slot, pi) = *slots.entry(deadline).or_insert_with(|| {
                self.slots.push(vec![]);
                (self.slots.len() - 1, v[i])
            });
            assert!((pi - v[i]).abs() < EPS);
            self.slots[slot].push(id);
            self.credit += fees[i][i] - u[i] - v[i];
        }
        for (i, &value) in values.iter().enumerate() {
            let (s, end, _) = lives[value];
            let mut offers = vec![];
            for (&e, &(slot, pi)) in &slots {
                if s >= e {
                    continue;
                }
                let a = p.at(s);
                let b = p.at(e);
                for z in 1..Z {
                    let delta = z as f64 + b[z] - a[z] - u[i] - pi;
                    assert!(delta >= -EPS);
                    offers.push(Offer {
                        e,
                        z,
                        slot,
                        extra: delta.max(0.),
                    });
                }
            }
            self.inputs.push(Producer {
                v: value,
                s,
                old: end,
                offers,
            });
        }
    }
    pub fn build(q: &Program, lives: &[Life], c: &Config, p: &Clock<'_>) -> Result<Self, String> {
        let mut out = Self::default();
        if c.regroup == 0 {
            return Ok(out);
        }
        let tags = q.tags()?;
        let mut sets = vec![vec![]; 256];
        let inside =
            |i: usize| i >= p.a && i <= p.d && p.frozen.is_none_or(|[a, b]| i <= a || i >= b);
        let distance = |i: usize| {
            if inside(i) {
                return 0;
            }
            let mut d = i.abs_diff(p.a).min(i.abs_diff(p.d));
            if let Some([a, b]) = p.frozen {
                d = d.min(i.abs_diff(a)).min(i.abs_diff(b))
            }
            d
        };
        for (v, &(s, e, r)) in lives.iter().enumerate().skip(N) {
            if r != 1 || tags[v] >> 31 != 0 {
                continue;
            }
            let key = (tags[v] >> 16) as usize;
            let gap = distance(s).min(distance(e));
            if gap == 0 || c.surround > 0 {
                sets[key].push((gap, v));
            }
        }
        let mut groups = vec![];
        for (key, mut set) in sets.into_iter().enumerate() {
            let close = set.iter().filter(|x| x.0 == 0).count();
            if close == 0 {
                continue;
            }
            set.sort_unstable();
            set.truncate(close + c.surround);
            let mut terms = set.into_iter().map(|(_, i)| i).collect::<Vec<_>>();
            terms.sort_unstable_by_key(|&i| (lives[i].1, i));
            let mut count = 0;
            for (j, &i) in terms.iter().enumerate() {
                for &k in &terms[j + 1..] {
                    if lives[k].0 < lives[i].1 && lives[k].1 != lives[i].1 {
                        count += 1;
                    }
                }
            }
            if count != 0 {
                groups.push((Reverse(close), Reverse(count), key, terms))
            }
        }
        groups.sort_unstable();
        out.mask = vec![false; lives.len()];
        for (_, _, key, values) in groups.into_iter().take(c.regroup) {
            out.outputs.push(key);
            out.append(&values, lives, p);
        }
        Ok(out)
    }
    pub fn restrict(&mut self, q: &Program, c: &Config, gap: f64) -> bool {
        for row in &mut self.inputs {
            let z = q.tiers[row.v];
            row.offers.retain(|p| {
                p.extra <= gap + 1e-5
                    && (z == p.z
                        || z <= c.ceiling
                            && p.z <= c.ceiling
                            && (c.project == 0 || z.abs_diff(p.z) <= c.project))
            });
            if row.offers.is_empty() {
                return false;
            }
        }
        true
    }
    pub fn wire(&self, choice: Vec<(usize, usize)>, q: &mut Program) -> Result<usize, String> {
        if self.inputs.is_empty() {
            return Ok(0);
        }
        let mut delivered = vec![vec![]; self.slots.len()];
        for (slot, v) in choice {
            delivered[slot].push(v)
        }
        let mut map = (0..q.tiers.len()).collect::<Vec<_>>();
        let mut changes = 0;
        for (want, mut got) in self.slots.iter().zip(delivered) {
            if want.len() != got.len() {
                return Err("wrong consumer multiplicity".into());
            }
            for &v in want {
                if let Some(i) = got.iter().position(|&x| x == v) {
                    got.swap_remove(i);
                } else {
                    map[v] = usize::MAX;
                }
            }
            for &v in want {
                if map[v] == usize::MAX {
                    map[v] = got.pop().ok_or("missing producer")?;
                    changes += 1
                }
            }
        }
        for op in &mut q.ops {
            op.a = map[op.a];
            op.b = if op.code == Code::Copy {
                op.a
            } else {
                map[op.b]
            };
        }
        for v in &mut q.outputs {
            *v = map[*v]
        }
        Ok(changes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn brute(m: &[Vec<f64>], i: usize, seen: u32) -> f64 {
        if i == m.len() {
            return 0.;
        }
        (0..m.len())
            .filter(|&j| seen & (1 << j) == 0)
            .map(|j| m[i][j] + brute(m, i + 1, seen | (1 << j)))
            .fold(BIG, f64::min)
    }
    #[test]
    fn assignment_prices_equal_all_permutations() {
        for n in 2..=7 {
            for seed in 0..16 {
                let m = (0..n)
                    .map(|i| {
                        (0..n)
                            .map(|j| {
                                if j + 2 < i {
                                    BIG
                                } else {
                                    ((i * 31 + j * 43 + j * i * 23 + seed * 3) % 17) as f64 / 4.
                                }
                            })
                            .collect::<Vec<_>>()
                    })
                    .collect::<Vec<_>>();
                let (u, v) = price(&m);
                let score = u.iter().sum::<f64>() + v.iter().sum::<f64>();
                assert!((score - brute(&m, 0, 0)).abs() < EPS);
                for i in 0..n {
                    for j in 0..n {
                        assert!(u[i] + v[j] <= m[i][j] + EPS)
                    }
                }
            }
        }
    }
}
