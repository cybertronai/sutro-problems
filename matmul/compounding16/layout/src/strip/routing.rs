//! Reassign arbitrary product reads to another copy of the same symbol.
//! A destination can be a new capture or an existing alias. Only the
//! chosen reads move. Copies made by the donor remain on its old route.
use super::{remap, Prepared, N};
use std::collections::BTreeMap;
use sutro16::{Code, Op, Program};

#[derive(Clone, Debug)]
pub struct Readers {
    pub source: usize,
    /// None introduces a fresh copy. Some(v) exchanges selected reads
    /// in both directions between the source and v.
    pub other: Option<usize>,
    pub products: Vec<usize>,
}

fn sets(ids: &[usize], minimum: usize, maximum: usize) -> impl Iterator<Item = Vec<usize>> + '_ {
    // Enumerate the at most sixteen required products of a symbol.
    // Skip inputs with additional dead product definitions.
    let stop = if maximum < minimum || ids.len() > 16 {
        1
    } else {
        1u32 << ids.len()
    };
    (1..stop)
        .filter(move |s| (minimum..=maximum).contains(&(s.count_ones() as usize)))
        .map(|s| {
            ids.iter()
                .enumerate()
                .filter_map(|(i, &id)| (s & (1 << i) != 0).then_some(id))
                .collect()
        })
}

pub fn catalog(
    p: &Program,
    tags: &[u32],
    lives: &[(usize, usize, usize)],
    [first, last]: [usize; 2],
    subset: usize,
    exchange: usize,
) -> Vec<Readers> {
    let mut users = BTreeMap::<usize, Vec<usize>>::new();
    for i in first..=last {
        let o = p.ops[i - N];
        if o.code == Code::Mul {
            users.entry(o.a).or_default().push(i);
            users.entry(o.b).or_default().push(i);
        }
    }
    let mut by_symbol = BTreeMap::<u32, Vec<usize>>::new();
    if exchange > 0 {
        for &u in users.keys() {
            by_symbol.entry(tags[u]).or_default();
        }
        for i in 0..=last {
            if lives[i].1 + N > first {
                if let Some(row) = by_symbol.get_mut(&tags[i]) {
                    row.push(i)
                }
            }
        }
    }
    let mut plans = Vec::new();
    for (&u, ids) in &users {
        plans.extend(sets(ids, 2, subset).map(|products| Readers {
            source: u,
            other: None,
            products,
        }));
        if exchange == 0 {
            continue;
        }
        for &v in &by_symbol[&tags[u]] {
            if v == u || (v < u && users.contains_key(&v)) {
                continue;
            }
            let mut merged = ids.clone();
            if let Some(extra) = users.get(&v) {
                merged.extend(extra);
                merged.sort_unstable()
            }
            for products in sets(&merged, 1, exchange) {
                let a = products.iter().filter(|x| ids.contains(x)).count();
                let b = products.len() - a;
                if lives[u].2 + b == a || lives[v].2 + a == b {
                    continue;
                }
                plans.push(Readers {
                    source: u,
                    other: Some(v),
                    products,
                });
            }
        }
    }
    plans
}

impl Readers {
    pub(super) fn apply(
        &self,
        window: &mut Prepared,
        tags: &[u32],
        lives: &[(usize, usize, usize)],
    ) -> Result<(), String> {
        let first = window.first;
        let err = "select an available alias and a sorted list of its local products";
        let current = |v: usize| {
            if v < first {
                Ok(v)
            } else {
                window
                    .origin
                    .iter()
                    .position(|&x| x == v)
                    .map(|x| x + first)
                    .ok_or(err)
            }
        };
        let active = |v: usize| {
            let u = current(v)?;
            if tags[v] >> 31 == 0 || lives[v].1 + N - 1 < first {
                return Err(err);
            }
            Ok(u)
        };
        if self.products.is_empty()
            || self.products[0] < first
            || self.products.windows(2).any(|x| x[0] >= x[1])
        {
            return Err(err.into());
        }
        let source = active(self.source)?;
        let other = self.other.map(active).transpose()?;
        if self
            .other
            .is_some_and(|v| v == self.source || tags[v] != tags[self.source])
        {
            return Err(err.into());
        }
        let mut products = self
            .products
            .iter()
            .copied()
            .map(current)
            .collect::<Result<Vec<_>, _>>()?;
        let p = &mut window.p;
        let to = if let Some(v) = other {
            v
        } else {
            // Rebuilding a reduction can change the order of its
            // product nodes before an explicit capture is inserted.
            products.sort_unstable();
            let at = products[0];
            if source >= at {
                return Err(err.into());
            }
            remap(p, |v| v + usize::from(v >= at));
            p.ops.insert(
                at - N,
                Op {
                    code: Code::Copy,
                    a: source,
                    b: source,
                },
            );
            p.tiers.insert(at, p.tiers[source]);
            window.origin.insert(at - first, 0);
            for v in &mut products {
                *v += 1
            }
            at
        };
        let mut backward = false;
        for id in products {
            let op = &mut p.ops[id - N];
            if op.code != Code::Mul {
                return Err(err.into());
            }
            let input = if [source, to].contains(&op.a) {
                &mut op.a
            } else if [source, to].contains(&op.b) {
                &mut op.b
            } else {
                return Err(err.into());
            };
            *input = if *input == source { to } else { source };
            backward |= *input >= id;
        }
        if other.is_some() {
            let reads = p.lives();
            if reads[source].2 == 0 || reads[to].2 == 0 {
                return Err("edit would orphan an input".into());
            }
        }
        if backward {
            window.sort_dependencies()?
        }
        Ok(())
    }
}

impl Prepared {
    /// If a switch names a later capture, issue it and all its raw
    /// ancestors just before the first product that requires it.
    pub(super) fn sort_dependencies(&mut self) -> Result<(), String> {
        fn put(
            q: &Prepared,
            id: usize,
            seen: &mut [u8],
            order: &mut Vec<usize>,
        ) -> Result<(), String> {
            if id < q.first {
                return Ok(());
            }
            let mark = id - q.first;
            if mark >= seen.len() || seen[mark] == 1 {
                return Err("invalid crossing dependency".into());
            }
            if seen[mark] == 2 {
                return Ok(());
            }
            seen[mark] = 1;
            let op = q.p.ops[id - N];
            put(q, op.a, seen, order)?;
            if op.code != Code::Copy {
                put(q, op.b, seen, order)?
            }
            order.push(id);
            seen[mark] = 2;
            Ok(())
        }
        let first = self.first;
        let last = first + self.origin.len();
        let mut seen = vec![0; self.origin.len()];
        let mut order = Vec::new();
        for id in first..last {
            put(self, id, &mut seen, &mut order)?
        }
        let old = self.p.ops[first - N..last - N].to_vec();
        let tiers = self.p.tiers[first..last].to_vec();
        let origin = self.origin.clone();
        let mut map = vec![0; self.origin.len()];
        for (i, &id) in order.iter().enumerate() {
            map[id - first] = first + i;
            self.origin[i] = origin[id - first];
            self.p.ops[first + i - N] = old[id - first];
            self.p.tiers[first + i] = tiers[id - first];
        }
        remap(&mut self.p, |v| {
            if (first..last).contains(&v) {
                map[v - first]
            } else {
                v
            }
        });
        Ok(())
    }
}

/// A pair of input tags from one row of A or one column of B.
pub fn same_line(a: u32, b: u32) -> bool {
    let line = |tag: u32| {
        if tag & 256 == 0 {
            (tag & 255) / 16
        } else {
            16 + tag % 16
        }
    };
    line(a) == line(b)
}

/// At least one product from each edit feeds the same addition.
pub fn shared_sum(p: &Program, lives: &[(usize, usize, usize)], a: &Readers, b: &Readers) -> bool {
    a.products.iter().any(|&u| {
        let (_, t, n) = lives[u];
        n == 1
            && t > 0
            && t <= p.ops.len()
            && p.ops[t - 1].code == Code::Add
            && b.products
                .iter()
                .any(|&v| u != v && lives[v].2 == 1 && lives[v].1 == t)
    })
}
