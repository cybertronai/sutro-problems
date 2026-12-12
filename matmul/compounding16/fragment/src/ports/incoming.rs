//! Reassign values already live on entry. Every selected value dies
//! inside the searched window. All earlier reads of a matrix operand are
//! charged, along with any read by the frozen order. An arithmetic input
//! has one billed read whose tier belongs to its exterior definition.
use super::{solve_named, Counts, Hit, Index, Options};
use crate::{Fragment, Trace, N, T};

#[derive(Clone, Copy, Debug)]
pub struct Incoming {
    /// Number of changed assignments to pass to the product solver.
    pub choices: usize,
    /// Maximum absolute tier change of a single incoming value.
    pub radius: usize,
    /// Maximum number of incoming values changing together.
    pub changes: usize,
    /// Maximum increase in the operand-only estimate.
    pub slack: i32,
    pub nodes: usize,
}
impl Default for Incoming {
    fn default() -> Self {
        Self {
            choices: 0,
            radius: 2,
            changes: 4,
            slack: 2,
            nodes: 2400,
        }
    }
}

#[derive(Clone, Copy)]
enum Kind {
    Raw(usize),
    Partial(usize, usize),
}
struct Item {
    value: usize,
    old: usize,
    born: usize,
    weight: i32,
    kind: Kind,
    tiers: Vec<Choice>,
}
struct Choice {
    z: usize,
    cap: usize,
    cost: i32,
}
#[derive(Clone, Copy)]
struct Edit {
    pos: usize,
    z: usize,
}
struct Plan {
    cost: i32,
    tie: u64,
    edits: Vec<Edit>,
}

fn items(t: &Trace<'_>, idx: &Index, f: &Fragment, c: Incoming) -> Vec<Item> {
    let mut list = vec![];
    for (i, g) in f.groups.iter().enumerate() {
        for (j, &v) in g.inputs.iter().enumerate() {
            if v >= N + f.lo {
                continue;
            }
            list.push(Item {
                value: v,
                old: t.p.tiers[v],
                born: t.live[v].0,
                weight: 1,
                kind: Kind::Partial(i, j),
                tiers: vec![],
            });
        }
    }
    let frozen = f.fixed_region();
    for (i, r) in f.raw.iter().enumerate() {
        let v = r.origin;
        if v >= N + f.lo || r.fixed != 0 {
            continue;
        }
        let weight = t.reads[v]
            .iter()
            .filter(|&&k| k < f.lo || frozen.is_some_and(|(a, b)| a <= k && k < b))
            .count() as i32;
        list.push(Item {
            value: v,
            old: t.p.tiers[v],
            born: t.live[v].0,
            weight,
            kind: Kind::Raw(i),
            tiers: vec![],
        });
    }
    list.sort_unstable_by_key(|v| (v.born, v.value));
    let mut total = [0; T];
    for item in &list {
        total[item.old] += 1;
    }
    let mut next = f.lo + 1;
    let mut capacity = [list.len(); T];
    for item in list.iter_mut().rev() {
        // All earlier assignments occupy their slots for the full
        // suffix [born,lo]. At equal births the same capacity applies.
        if item.born < next {
            for z in 1..T {
                capacity[z] = capacity[z].min(idx.0.min(item.born, next, z) as usize + total[z]);
            }
            next = item.born;
        }
        total[item.old] -= 1;
        let old = item.old;
        for (z, &cap) in capacity.iter().enumerate().skip(1) {
            if cap == 0 || z.abs_diff(old) > c.radius {
                continue;
            }
            let mut cost = (z as i32 - old as i32) * item.weight;
            if let Kind::Raw(id) = item.kind {
                if z != old {
                    let mut r = f.raw[id].clone();
                    let prev = r.minimum;
                    cost += if r.jobs == 0 {
                        r.detach(z as u8)
                    } else {
                        r.prepare(z as u8)
                    };
                    cost -= prev;
                }
            }
            item.tiers.push(Choice { z, cap, cost });
        }
        item.tiers
            .sort_unstable_by_key(|q| (q.z != old, q.cost, q.z));
    }
    list
}

struct Search<'a> {
    items: &'a [Item],
    c: Incoming,
    visits: usize,
    lower: Vec<i32>,
    used: [usize; T],
    edits: Vec<Edit>,
    plans: Vec<Plan>,
}
impl Search<'_> {
    fn visit(&mut self, i: usize, cost: i32, seed: u64) {
        if self.visits >= self.c.nodes || cost + self.lower[i] > self.c.slack {
            return;
        }
        self.visits += 1;
        if i == self.items.len() {
            if !self.edits.is_empty() {
                let x = seed.wrapping_mul(0xbf58476d1ce4e5b9);
                let tie = (x ^ (x >> 31)).wrapping_mul(0x94d049bb133111eb);
                self.plans.push(Plan {
                    cost,
                    tie,
                    edits: self.edits.clone(),
                });
            }
            return;
        }
        let x = &self.items[i];
        for q in &x.tiers {
            if self.used[q.z] >= q.cap {
                continue;
            }
            let changed = x.old != q.z;
            if changed {
                if self.edits.len() == self.c.changes {
                    continue;
                }
                self.edits.push(Edit { pos: i, z: q.z });
            }
            self.used[q.z] += 1;
            let hash = (seed ^ ((x.value * 32 + q.z) as u64)).wrapping_mul(0x9e3779b97f4a7c15);
            self.visit(i + 1, cost + q.cost, hash);
            self.used[q.z] -= 1;
            if changed {
                self.edits.pop();
            }
        }
    }
}

fn prepare(f: &Fragment, values: &[Item], p: &Plan) -> (Fragment, Vec<(usize, usize)>) {
    let mut q = f.clone();
    let mut out = vec![];
    for e in &p.edits {
        let x = &values[e.pos];
        let z = e.z;
        let delta = z as i32 - x.old as i32;
        q.free[x.old] += 1;
        q.free[z] -= 1;
        q.bill -= delta * x.weight;
        match x.kind {
            Kind::Raw(i) => {
                let r = &mut q.raw[i];
                q.base -= r.minimum;
                if r.jobs == 0 {
                    q.initial.mobile[i] = z as u8 + T as u8;
                    q.base += r.detach(z as u8);
                } else {
                    q.initial.mobile[i] = z as u8;
                    q.base += r.prepare(z as u8);
                }
            }
            Kind::Partial(i, j) => q.initial.parts[q.groups[i].start + j] = z as u8,
        }
        out.push((x.value, z));
    }
    for g in &mut q.groups {
        let k = g.start;
        for j in 1..g.inputs.len() {
            let mut u = j;
            while u > 0 && q.initial.parts[k + u - 1] > q.initial.parts[k + u] {
                q.initial.parts.swap(k + u - 1, k + u);
                g.inputs.swap(u - 1, u);
                u -= 1;
            }
        }
    }
    debug_assert!(q.free.iter().all(|&x| x >= 0));
    debug_assert_eq!((q.base - q.bill) - (f.base - f.bill), p.cost);
    (q, out)
}

pub(super) fn search(
    t: &Trace<'_>,
    idx: &Index,
    f: Fragment,
    start: usize,
    c: Options,
    counts: &mut Counts,
) -> Result<Option<Hit>, String> {
    let list = items(t, idx, &f, c.incoming);
    let mut lower = vec![0; list.len() + 1];
    for i in (0..list.len()).rev() {
        lower[i] = lower[i + 1] + list[i].tiers.iter().map(|q| q.cost).min().unwrap_or(0);
    }
    let mut s = Search {
        items: &list,
        c: c.incoming,
        visits: 0,
        lower,
        used: [0; T],
        edits: vec![],
        plans: vec![],
    };
    s.visit(0, 0, c.cfg.seed);
    counts.nodes += s.visits;
    counts.plans += s.plans.len();
    s.plans.sort_unstable_by_key(|v| (v.cost, v.tie));
    let mut hit: Option<Hit> = None;
    for plan in s.plans.iter().take(c.incoming.choices) {
        let (q, changes) = prepare(&f, &list, plan);
        let mut budget = c;
        if let Some(h) = &hit {
            budget.cfg.extra = -h.gain - 1;
        }
        if let Some(h) = solve_named(t, q, start, budget, counts, changes)? {
            hit = Some(h);
        }
    }
    Ok(hit)
}
