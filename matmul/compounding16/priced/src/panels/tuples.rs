//! Independent slot permutations at each rectangle. A assignment costs
//! couple pairs of panels, while a B assignment couples three. Price the
//! small tables once and enumerate every permutation on three labels.
use super::{row, tile, Permute};
use crate::{
    offers::redirect,
    rents::Prices,
    trace::{birth, Change, Life, Patch, Trace, N},
    Config,
};
use std::collections::BTreeMap;

type Slots = [usize; 6];
const GROUPS: &[&[usize]] = &[&[0, 3], &[1, 4], &[2, 5], &[0, 1, 2], &[5, 4, 3]];

#[derive(Default)]
struct Plan {
    delta: f64,
    changes: Vec<Change>,
}
struct Table {
    idx: &'static [usize],
    plans: Vec<Plan>,
}
impl Table {
    #[inline]
    fn read(&self, s: Slots) -> &Plan {
        let id = self.idx.iter().fold(0, |x, &i| x * 16 + s[i]);
        &self.plans[id]
    }
}
fn stages(f: &Trace, coverage: &[u8]) -> Vec<usize> {
    f.owner
        .iter()
        .enumerate()
        .map(|(v, &g)| {
            if g >= N {
                tile(g - N).trailing_zeros() as usize
            } else {
                [0, 1, 2, 5, 4, 3]
                    .into_iter()
                    .find(|t| coverage[v] & (1 << t) != 0)
                    .unwrap()
            }
        })
        .collect()
}
fn id(r: usize, k: usize) -> usize {
    if r < 16 {
        16 * r + k
    } else {
        256 + 16 * k + r - 16
    }
}
fn group(r: usize) -> usize {
    if r < 16 {
        row(r)
    } else {
        3 + (r - 16) / 8
    }
}

/// Keep every copy that serves its own stage and offer the cross-stage reads
/// to an earlier alias. No donor can become empty, even when its original
/// cross-stage requests all moved elsewhere.
fn route(
    f: &Trace,
    p: &Prices,
    stage: &[usize],
    r: usize,
    slots: Slots,
    optimize: bool,
    plan: &mut Plan,
) {
    let idx = GROUPS[group(r)];
    if idx.iter().all(|&i| slots[i] == slots[idx[0]]) {
        return;
    }
    let mut donors = Vec::new();
    let mut ports = Vec::new();
    for &t in idx {
        let g = id(r, slots[t]);
        for &v in &f.groups[g] {
            if stage[v] == t {
                let mut q = f.lives[v];
                q.w = 0;
                q.b = q.a;
                for &w in &f.uses[v] {
                    if stage[w] == t {
                        q.w += 1;
                        q.b = q.b.max(birth(w))
                    }
                }
                assert!(q.w > 0 && q.b > q.a);
                donors.push((q, p.best(q)))
            } else {
                for &w in &f.uses[v] {
                    if stage[w] == t {
                        ports.push((w, v))
                    }
                }
            }
        }
    }
    ports.sort_unstable();
    for &(w, old) in ports.iter().rev() {
        let mut pick = None;
        let mut best = f64::INFINITY;
        for (i, &(s, prev)) in donors.iter().enumerate() {
            if s.v >= w {
                continue;
            }
            let q = Life {
                w: s.w + 1,
                b: s.b.max(birth(w)),
                ..s
            };
            let fee = p.best(q);
            let extra = if optimize {
                fee - prev
            } else if s.v == old {
                f64::NEG_INFINITY
            } else if stage[s.v] == stage[old] {
                -(s.v as f64)
            } else {
                1.
            };
            if extra < best - 1e-8 || ((extra - best).abs() < 1e-8 && s.v == old) {
                pick = Some((i, q, fee));
                best = extra
            }
        }
        let (i, q, fee) = pick.unwrap();
        donors[i] = (q, fee);
        if q.v != old {
            plan.changes.push(redirect(f, w, old, q.v))
        }
    }
    for (q, fee) in donors {
        if q != f.lives[q.v] {
            plan.delta += fee - p.fee(f.lives[q.v], f.p.tiers[q.v])
        }
    }
}

fn tables(f: &Trace, p: &Prices, coverage: &[u8], optimize: bool) -> Vec<Table> {
    let stage = stages(f, coverage);
    let mut table = vec![];
    for (j, &idx) in GROUPS.iter().enumerate() {
        let mut plans = vec![];
        for mut n in 0..16usize.pow(idx.len() as u32) {
            let mut s = [0; 6];
            for &i in idx.iter().rev() {
                s[i] = n % 16;
                n /= 16
            }
            let mut plan = Plan::default();
            for r in 0..32 {
                if group(r) == j {
                    route(f, p, &stage, r, s, optimize, &mut plan)
                }
            }
            plans.push(plan)
        }
        table.push(Table { idx, plans })
    }
    table
}

fn emit(
    f: &Trace,
    p: &Prices,
    coverage: &[u8],
    table: &[Table],
    assignment: &[Slots],
    out: &mut impl FnMut(Patch),
) {
    let mut plan = Permute::new(f, coverage);
    let mut ops = BTreeMap::new();
    let mut expected = 0.;
    for &s in assignment {
        for r in 0..32 {
            let a = id(r, s[GROUPS[group(r)][0]]);
            let b = id(r, s[0]);
            plan.owners.push(a);
            if a != b {
                plan.inputs.push((a, b))
            }
        }
        for item in table {
            let t = item.read(s);
            expected += t.delta;
            for c in &t.changes {
                let orig = f.original(c.v);
                let merged = ops.entry(c.v).or_insert(orig);
                if c.op.a != orig.op.a {
                    merged.op.a = c.op.a
                }
                if c.op.b != orig.op.b {
                    merged.op.b = c.op.b
                }
            }
        }
    }
    plan.changes.extend(ops.into_values());
    plan.emit("tuple", &mut |patch| {
        let old = patch
            .retire
            .iter()
            .map(|&v| p.fee(f.lives[v], f.p.tiers[v]))
            .sum::<f64>();
        let new = patch.create.iter().map(|&q| p.best(q)).sum::<f64>();
        assert!((new - old - expected).abs() < 1e-5);
        out(patch)
    })
}

pub(super) fn generate(
    f: &Trace,
    p: &Prices,
    cfg: &Config,
    coverage: &[u8],
    out: &mut impl FnMut(Patch),
) {
    let table = tables(f, p, coverage, cfg.both);
    let a = |n: usize, x: usize, y: usize| table[n].plans[x * 16 + y].delta;
    let b = |n: usize, x: usize, y: usize, z: usize| table[n].plans[x * 256 + y * 16 + z].delta;
    let cost = |[x, y, z, u, v, w]: Slots| {
        a(0, x, u) + a(1, y, v) + a(2, z, w) + b(3, x, y, z) + b(4, w, v, u)
    };
    let mut seed = cfg.seed;
    let mut pool = vec![];
    for x in 0..16 {
        for y in 0..x {
            for z in 0..y {
                let labels = [x, y, z];
                let perms = [
                    [x, y, z],
                    [x, z, y],
                    [y, x, z],
                    [y, z, x],
                    [z, x, y],
                    [z, y, x],
                ];
                for mut idx in 1..6usize.pow(5) {
                    let mut assignment = [[x; 6], [y; 6], [z; 6]];
                    let mut active = 0;
                    let permutations: [usize; 5] = std::array::from_fn(|_| {
                        let entry = idx % 6;
                        idx /= 6;
                        entry
                    });
                    for (j, slots) in assignment.iter_mut().enumerate() {
                        for (slot, k) in slots[1..].iter_mut().zip(permutations) {
                            *slot = perms[k][j];
                            if *slot != labels[j] {
                                active |= 1 << j
                            }
                        }
                    }
                    if active != 7 {
                        continue;
                    }
                    let delta = assignment.iter().copied().map(cost).sum::<f64>();
                    if delta <= cfg.limit + 1e-7 {
                        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                        pool.push((delta, seed, assignment))
                    }
                }
            }
        }
    }
    let keep = cfg.keep * 16;
    if cfg.keep > 0 && pool.len() > keep {
        pool.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        pool[keep / 2..].sort_unstable_by_key(|e| e.1);
        pool.truncate(keep)
    }
    for (_, _, s) in pool {
        emit(f, p, coverage, &table, &s, out)
    }
}
