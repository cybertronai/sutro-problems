//! Partial-sum slots are numbered locally. A permutation maps slots to owners.
//! Routing from a current slot to the matching old slot is prev^-1 o next.
use std::sync::OnceLock;
pub const MAX: usize = 6;
pub type Perm = [usize; MAX];
pub type Index = u16;
pub struct Table {
    pub list: Vec<Perm>,
    route: Vec<Index>,
}
fn code(p: &Perm, n: usize) -> usize {
    p.iter().take(n).fold(0, |k, &i| (k << 3) + i)
}
fn enumerate(list: &mut Vec<Perm>, p: &mut Perm, k: usize, n: usize) {
    if k == n {
        list.push(*p);
        return;
    }
    for i in k..n {
        p.swap(i, k);
        enumerate(list, p, k + 1, n);
        p.swap(i, k)
    }
}
impl Table {
    fn build(n: usize) -> Self {
        let mut list = vec![];
        enumerate(&mut list, &mut [0, 1, 2, 3, 4, 5], 0, n);
        let mut ids = vec![Index::MAX; 1 << (3 * n)];
        for (i, p) in list.iter().enumerate() {
            ids[code(p, n)] = i as Index
        }
        let mut route = vec![];
        for p in &list {
            let mut inv = [0; MAX];
            for i in 0..n {
                inv[p[i]] = i
            }
            for q in &list {
                let h = q.map(|j| inv[j]);
                route.push(ids[code(&h, n)]);
            }
        }
        Self { list, route }
    }
    pub fn from(n: usize) -> &'static Self {
        static TABLES: [OnceLock<Table>; MAX + 1] = [const { OnceLock::new() }; MAX + 1];
        TABLES[n].get_or_init(|| Self::build(n))
    }
    #[inline]
    pub fn route(&self, prev: usize, next: usize) -> usize {
        self.route[prev * self.list.len() + next] as usize
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn routes_compose() {
        for n in 2..=MAX {
            let t = Table::from(n);
            assert_eq!(t.list.len(), (1..=n).product::<usize>());
            for (i, p) in t.list.iter().enumerate() {
                for (j, q) in t.list.iter().enumerate() {
                    let h = t.list[t.route(i, j)];
                    for s in 0..n {
                        assert_eq!(p[h[s]], q[s]);
                    }
                }
            }
        }
    }
}
