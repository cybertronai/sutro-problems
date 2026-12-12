//! Enumerate local forests for one input. An entrance copy and an
//! exported copy retain their tiers. Interior copies may be deleted.
//! Every remaining copy and product chooses one supplier of its symbol.
//! A later supplier is legal if its predecessors can issue first.
use super::{Window, N};
use std::collections::BTreeMap;
use sutro16::{Code, Program};

type Life = (usize, usize, usize);

#[derive(Clone, Debug)]
pub struct Tree {
    /// Original user and replacement supplier.
    pub arcs: Vec<[usize; 2]>,
}

impl Tree {
    pub(super) fn apply(
        &self,
        p: &mut Program,
        tags: &[u32],
        lives: &[Life],
        w: &Window,
    ) -> Result<(), String> {
        let local = w.first..=w.last;
        let mut previous = (0, 0);
        for &[user, u] in &self.arcs {
            if !local.contains(&user)
                || user < previous.0
                || u > w.last
                || (user == previous.0 && previous.1 == tags[u])
                || tags[u] >> 31 == 0
                || lives[u].1 + N - 1 < w.first
                || w.remove.contains(&user)
                || w.remove.contains(&u)
            {
                return Err(
                    "select increasing local readers and an available input supplier".into(),
                );
            }
            previous = (user, tags[u]);
            let op = &mut p.ops[user - N];
            if tags[op.a] == tags[u] {
                op.a = u;
                if op.code == Code::Copy {
                    op.b = u
                }
            } else if op.code == Code::Mul && tags[op.b] == tags[u] {
                op.b = u
            } else {
                return Err("incorrect supplier symbol".into());
            }
        }
        // Reject orphaned inputs, also at the entrance. The interval
        // contract keeps every crossing lifetime alive on the same side.
        let mut used = vec![false; p.tiers.len()];
        for user in w.first..=w.last {
            if w.remove.contains(&user) {
                continue;
            }
            let op = p.ops[user - N];
            used[op.a] = true;
            if op.code != Code::Copy {
                used[op.b] = true
            }
        }
        for u in 0..=w.last {
            let last = lives[u].1 + N - 1;
            if tags[u] >> 31 != 0 && local.contains(&last) && !used[u] && !w.remove.contains(&u) {
                return Err("input lost its final local read".into());
            }
        }
        Ok(())
    }
}

#[derive(Default)]
struct Symbol {
    // All incoming aliases plus all copies born inside the interval.
    offers: Vec<usize>,
    removable: Vec<usize>,
    demands: Vec<[usize; 2]>,
}

struct Assign<'a> {
    base: &'a Window,
    supplies: Vec<usize>,
    required: u64,
    users: Vec<[usize; 2]>,
    // Parent supplier of each copy, or None for incoming / not yet set.
    parent: Vec<Option<usize>>,
    arcs: Vec<[usize; 2]>,
    limit: usize,
}

impl Assign<'_> {
    fn visit(&mut self, i: usize, used: u64, out: &mut Vec<Window>) {
        if out.len() >= self.limit
            || (self.required & !used).count_ones() as usize > self.users.len() - i
        {
            return;
        }
        if i == self.users.len() {
            if !self.arcs.is_empty() {
                out.push(Window {
                    tree: Some(Tree {
                        arcs: self.arcs.clone(),
                    }),
                    ..self.base.clone()
                });
            }
            return;
        }
        let [user, old] = self.users[i];
        let copy = self.supplies.binary_search(&user).ok();
        for j in 0..self.supplies.len() {
            if let Some(k) = copy {
                let mut ancestor = j;
                while let Some(a) = self.parent[ancestor] {
                    ancestor = a;
                }
                if ancestor == k {
                    continue;
                }
                self.parent[k] = Some(j);
            }
            let u = self.supplies[j];
            if old != u {
                self.arcs.push([user, u])
            }
            self.visit(i + 1, used | (1 << j), out);
            if old != u {
                self.arcs.pop();
            }
            if let Some(k) = copy {
                self.parent[k] = None;
            }
            if out.len() >= self.limit {
                break;
            }
        }
    }
}

impl Symbol {
    fn choose(
        &self,
        lives: &[Life],
        w: &mut Window,
        at: usize,
        needed: usize,
        limit: usize,
        out: &mut Vec<Window>,
    ) {
        if out.len() >= limit || needed > self.removable.len() - at {
            return;
        }
        if needed > 0 {
            for j in at..=self.removable.len() - needed {
                w.remove.push(self.removable[j]);
                self.choose(lives, w, j + 1, needed - 1, limit, out);
                w.remove.pop();
                if out.len() >= limit {
                    break;
                }
            }
            return;
        }
        let supplies = self
            .offers
            .iter()
            .copied()
            .filter(|v| !w.remove.contains(v))
            .collect::<Vec<_>>();
        let mut required = 0;
        for (i, &u) in supplies.iter().enumerate() {
            if lives[u].1 + N - 1 <= w.last {
                required |= 1 << i;
            }
        }
        let users = self
            .demands
            .iter()
            .copied()
            .filter(|a| !w.remove.contains(&a[0]))
            .collect();
        Assign {
            base: w,
            parent: vec![None; supplies.len()],
            supplies,
            required,
            users,
            arcs: Vec::new(),
            limit,
        }
        .visit(0, 0, out);
    }
}

/// A positive `drop` requests at least one removal. A zero value keeps
/// every copy and enumerates all nonidentity supplier changes.
pub fn catalog(
    p: &Program,
    tags: &[u32],
    lives: &[Life],
    base: &Window,
    drop: usize,
    cap: usize,
) -> Vec<Window> {
    let mut groups = BTreeMap::<u32, Symbol>::new();
    for user in base.first..=base.last {
        let op = p.ops[user - N];
        if tags[op.a] >> 31 == 0 {
            continue;
        }
        for u in [op.a, op.b]
            .into_iter()
            .take(1 + usize::from(op.code == Code::Mul))
        {
            groups.entry(tags[u]).or_default().demands.push([user, u]);
        }
    }
    for u in 0..=base.last {
        let end = lives[u].1 + N - 1;
        if end < base.first {
            continue;
        }
        if let Some(g) = groups.get_mut(&tags[u]) {
            g.offers.push(u);
            if u >= base.first && end <= base.last {
                g.removable.push(u);
            }
        }
    }
    let mut out = Vec::new();
    for g in groups.into_values() {
        if g.offers.len() > 64 || g.offers.len() < 2 {
            continue;
        }
        let limit = if cap == 0 {
            usize::MAX
        } else {
            out.len().saturating_add(cap)
        };
        let mut w = base.clone();
        for k in (usize::from(drop > 0)..=drop.min(g.removable.len())).rev() {
            g.choose(lives, &mut w, 0, k, limit, &mut out);
        }
    }
    out
}

/// Cheap necessary condition before copying the whole program. At
/// each binary read at most one operand can cost one, even if both
/// will retire immediately. This bound is covered by the weighted
/// conflict graph used later. It never uses the old costs of movable
/// suppliers as estimates of their new tiers.
pub(super) fn floor(p: &Program, tags: &[u32], lives: &[Life], w: &Window) -> Option<i32> {
    if (w.tree.is_none()
        && (w.readers.is_none() && w.forest.is_none() && !w.pool || !w.remove.is_empty()))
        || (w.tree.is_some() && (w.readers.is_some() || w.second.is_some()))
        || w.first < N
        || w.last < w.first
        || w.last >= p.tiers.len()
        || w.last + 1 - w.first > 63
        || w.birth.is_some()
        || !w.outside.is_empty()
    {
        return None;
    }
    let fee = |u: usize| {
        if u < w.first || lives[u].1 + N - 1 > w.last {
            p.tiers[u] as i32
        } else {
            1
        }
    };
    let mut delta = 0;
    if w.rotate.is_some() || w.trade.is_some() {
        for (i, new) in super::terms::replacements(p, tags, lives, w)? {
            let old = p.ops[i - N];
            delta += (fee(new.a) + fee(new.b)).max(3) - (fee(old.a) + fee(old.b)).max(3);
        }
    }
    for plan in w.readers.iter().chain(&w.second) {
        if plan.source > w.last || plan.other.is_some_and(|u| u > w.last) {
            return None;
        }
        if plan.other.is_none() {
            delta += fee(plan.source);
        }
    }
    let edges = w.tree.as_ref().map_or(&[][..], |t| &t.arcs[..]);
    let mut arcs = edges.iter().peekable();
    for user in w.first..=w.last {
        let op = p.ops[user - N];
        let binary = op.code != Code::Copy;
        delta -= p.tiers[op.a] as i32;
        if binary {
            delta -= p.tiers[op.b] as i32;
        }
        if w.remove.contains(&user) {
            continue;
        }
        let (mut a, mut b) = (op.a, op.b);
        if op.code == Code::Add && w.forest.is_some() {
            if let Some([_, left, right]) =
                w.forest.as_ref()?.joins.iter().find(|row| row[0] == user)
            {
                (a, b) = (*left, *right);
            }
        }
        while let Some(&[_, u]) = arcs.next_if(|v| v[0] == user) {
            if u > w.last {
                return None;
            }
            if tags[u] == tags[a] {
                a = u
            } else if binary && tags[u] == tags[b] {
                b = u
            } else {
                return None;
            }
        }
        if w.remove.contains(&a) || (binary && w.remove.contains(&b)) {
            return None;
        }
        if w.pool && op.code == Code::Add {
            delta += 3;
            continue;
        }
        if w.forest.is_some() && op.code == Code::Add {
            let term = |v: usize| if v < w.first { p.tiers[v] as i32 } else { 1 };
            delta += (term(a) + term(b)).max(3);
            continue;
        }
        let mut x = fee(a);
        let mut y = if binary { fee(b) } else { 0 };
        if op.code == Code::Mul {
            for plan in w.readers.iter().chain(&w.second) {
                if plan.products.binary_search(&user).is_err() {
                    continue;
                }
                let edit = |u| {
                    if u == plan.source {
                        Some(plan.other.map_or(1, fee))
                    } else if Some(u) == plan.other {
                        Some(fee(plan.source))
                    } else {
                        None
                    }
                };
                if let Some(z) = edit(a) {
                    x = z
                } else {
                    y = edit(b)?;
                }
            }
        }
        delta += if binary { (x + y).max(3) } else { x };
    }
    arcs.next().is_none().then_some(delta)
}

/// Change one tree, possibly deleting a copy, and choose a new route
/// through the intact tree of another input. Materialize only the two lists. A single product may
/// take a different supplier on each side.
pub fn paired(
    p: &Program,
    tags: &[u32],
    lives: &[Life],
    base: &Window,
    drop: usize,
    cap: usize,
    peer_cap: usize,
) -> impl Iterator<Item = Window> {
    let left = catalog(p, tags, lives, base, drop, cap)
        .into_iter()
        .filter_map(|w| {
            let symbol = tags[w.tree.as_ref()?.arcs.first()?[1]];
            Some((symbol, w))
        })
        .collect::<Vec<_>>();
    let right = catalog(p, tags, lives, base, 0, peer_cap)
        .into_iter()
        .filter_map(|w| w.tree)
        .map(|t| (tags[t.arcs[0][1]], t))
        .collect::<Vec<_>>();
    let right = std::rc::Rc::new(right);
    left.into_iter().flat_map(move |(symbol, w)| {
        let right = right.clone();
        (0..right.len()).filter_map(move |j| {
            let (other, tree) = &right[j];
            if symbol == *other || (drop == 0 && cap == peer_cap && symbol > *other) {
                return None;
            }
            let mut item = w.clone();
            let arcs = &mut item.tree.as_mut().unwrap().arcs;
            arcs.extend_from_slice(&tree.arcs);
            arcs.sort_unstable();
            Some(item)
        })
    })
}
