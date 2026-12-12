//! Enumerate every binary reduction forest for one output in an interval.
//! The outgoing uses are labeled, so the root of one tree can replace
//! a different root's contribution, even when its reader is not local.
use super::{Window, N};
use std::collections::BTreeMap;
use sutro16::{Code, Op, Program};

type Life = (usize, usize, usize);

#[derive(Clone, Debug)]
pub struct Forest {
    /// Addition id, left term, right term. Each id names an old addition.
    pub(super) joins: Vec<[usize; 3]>,
    /// Original exported id, new value in the same outgoing tier.
    pub(super) exits: Vec<[usize; 2]>,
}

impl Forest {
    pub(super) fn apply(&self, p: &mut Program, old: &Program, w: &Window) -> Result<(), String> {
        for &[id, a, b] in &self.joins {
            if !(w.first..=w.last).contains(&id)
                || p.ops[id - N].code != Code::Add
                || a > w.last
                || b > w.last
            {
                return Err("select additions inside this interval".into());
            }
            p.ops[id - N] = Op {
                code: Code::Add,
                a,
                b,
            };
        }
        if self.exits.is_empty() {
            return Ok(());
        }
        for &[from, to] in &self.exits {
            if !(w.first..=w.last).contains(&from)
                || to > w.last
                || (to < w.first && old.tiers[from] != old.tiers[to])
            {
                return Err("incompatible outgoing tiers".into());
            }
            p.tiers[to] = old.tiers[from];
        }
        let source = |x: usize| {
            if x < w.first || x > w.last {
                return x;
            }
            self.exits
                .iter()
                .find(|pair| pair[0] == x)
                .map_or(x, |pair| pair[1])
        };
        for op in &mut p.ops[w.last + 1 - N..] {
            op.a = source(op.a);
            op.b = source(op.b);
        }
        for id in &mut p.outputs {
            *id = source(*id);
        }
        Ok(())
    }
}

#[derive(Default)]
struct Group {
    leaves: Vec<usize>,
    adds: Vec<usize>,
    exits: Vec<usize>,
    skip: bool,
}

struct Builder<'a> {
    p: &'a Program,
    tags: &'a [u32],
    g: &'a Group,
    first: usize,
    exported: bool,
    cap: usize,
    // A component is identified by its (nonempty) set of inner indices.
    ids: BTreeMap<u16, usize>,
    joins: Vec<[u16; 2]>,
    out: &'a mut Vec<Forest>,
}
impl Builder<'_> {
    fn emit(&mut self, roots: &[u16]) {
        let mask = |u: usize| self.tags[u] as u16;
        if self.exported && self.g.exits.iter().zip(roots).all(|(&u, &m)| mask(u) == m) {
            return;
        }
        // Keep the original addition id for any retained partial. Assign
        // new ones in topological order to the remaining ids, so local
        // displacements from the old order tend to be short.
        let mut ids = self.ids.clone();
        let mut spare = Vec::new();
        for &id in &self.g.adds {
            let m = mask(id);
            if self.joins.iter().any(|&[a, b]| a | b == m) {
                ids.insert(m, id);
            } else {
                spare.push(id);
            }
        }
        let mut spare = spare.into_iter();
        let mut joins = Vec::new();
        for &[a, b] in &self.joins {
            let id = *ids.entry(a | b).or_insert_with(|| spare.next().unwrap());
            let (left, right) = (ids[&a], ids[&b]);
            let old = self.p.ops[id - N];
            if !(old.a == left && old.b == right || old.a == right && old.b == left) {
                joins.push([id, left, right]);
            }
        }
        let exits: Vec<_> = self
            .g
            .exits
            .iter()
            .zip(roots)
            .filter_map(|(&u, &m)| (ids[&m] != u).then_some([u, ids[&m]]))
            .collect();
        if !joins.is_empty() || !exits.is_empty() {
            self.out.push(Forest { joins, exits });
        }
    }

    fn assign(&mut self, roots: &mut [u16], at: usize) {
        if at == roots.len() {
            self.emit(roots);
            return;
        }
        let out = self.g.exits[at];
        for i in at..roots.len() {
            if self.out.len() >= self.cap {
                return;
            }
            if let Some(&v) = self.ids.get(&roots[i]) {
                // A carried-in sum can stay live through the interval
                // only at the tier it already held at its entrance.
                if v < self.first && self.p.tiers[v] != self.p.tiers[out] {
                    continue;
                }
            }
            roots.swap(at, i);
            self.assign(roots, at + 1);
            roots.swap(at, i);
        }
    }

    fn visit(&mut self, active: &mut [u16], previous: u16) {
        if active.len() == self.g.exits.len() {
            self.assign(active, 0);
            return;
        }
        let n = active.len();
        for i in 0..n - 1 {
            for j in i + 1..n {
                if self.out.len() >= self.cap {
                    return;
                }
                let (a, b) = (active[i], active[j]);
                // Every parent mask is larger than each of its children.
                // Increasing order generates independent branches once.
                if a | b <= previous {
                    continue;
                }
                active[i] = a | b;
                active.swap(j, n - 1);
                self.joins.push([a, b]);
                self.visit(&mut active[..n - 1], a | b);
                self.joins.pop();
                active.swap(j, n - 1);
                active[i] = a;
            }
        }
    }
}

/// Generate reductions independently for each output with at most
/// `leaves` source terms. Zero cap removes the per-output plan limit.
pub fn catalog(
    p: &Program,
    tags: &[u32],
    lives: &[Life],
    w: &Window,
    leaves: usize,
    cap: usize,
    exported: bool,
) -> Vec<Forest> {
    let mut groups = BTreeMap::<u32, Group>::new();
    for id in w.first..=w.last {
        if tags[id] >> 31 != 0 {
            continue;
        }
        let g = groups.entry(tags[id] >> 16).or_default();
        let op = p.ops[id - N];
        if lives[id].2 != 1 {
            g.skip = true;
        }
        if lives[id].1 + N - 1 > w.last {
            g.exits.push(id);
        }
        match op.code {
            Code::Copy => g.skip = true,
            Code::Mul => g.leaves.push(id),
            Code::Add => {
                g.adds.push(id);
                for u in [op.a, op.b] {
                    if u < w.first {
                        if lives[u].2 != 1 {
                            g.skip = true;
                        }
                        g.leaves.push(u);
                    }
                }
            }
        }
    }
    let mut out = Vec::new();
    for g in groups.into_values() {
        let n = g.leaves.len();
        if g.skip
            || n > leaves
            || n < 2
            || g.exits.is_empty()
            || n != g.exits.len() + g.adds.len()
            || (exported && g.exits.len() < 2)
        {
            continue;
        }
        let mut ids = BTreeMap::new();
        let mut union = 0;
        for &u in &g.leaves {
            let subset = tags[u] as u16;
            if union & subset != 0 {
                break;
            }
            union |= subset;
            ids.insert(subset, u);
        }
        if ids.len() != n {
            continue;
        }
        let mut active = ids.keys().copied().collect::<Vec<_>>();
        let mut builder = Builder {
            p,
            tags,
            g: &g,
            first: w.first,
            exported,
            cap: if cap == 0 {
                usize::MAX
            } else {
                out.len().saturating_add(cap)
            },
            ids,
            joins: Vec::new(),
            out: &mut out,
        };
        builder.visit(&mut active, 0);
    }
    out
}

impl Forest {
    fn output(&self, tags: &[u32]) -> u32 {
        let v = self
            .joins
            .first()
            .map_or_else(|| self.exits[0][0], |r| r[0]);
        tags[v] >> 16
    }
}

/// Combine two reductions for distinct outputs. Iterate the product
/// lazily, since one interval may have many equivalent-size trees.
pub fn pairs(plans: Vec<Forest>, tags: &[u32], axis: bool) -> impl Iterator<Item = Forest> {
    let mut plans = plans
        .into_iter()
        .map(|f| (f.output(tags), f))
        .collect::<Vec<_>>();
    plans.sort_by_key(|r| r.0);
    let plans = std::rc::Rc::new(plans);
    (0..plans.len()).flat_map(move |i| {
        let plans = plans.clone();
        let a = plans[i].0;
        let end = plans[..i].partition_point(|r| r.0 < a);
        (0..end).filter_map(move |j| {
            let (b, g) = &plans[j];
            if axis && a / 16 != b / 16 && a % 16 != b % 16 {
                return None;
            }
            let mut f = plans[i].1.clone();
            f.joins.extend_from_slice(&g.joins);
            f.exits.extend_from_slice(&g.exits);
            Some(f)
        })
    })
}
