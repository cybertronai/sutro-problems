//! Relabel an arbitrary subset of rectangular output tiles. Only the
//! crossing captures of each input change their sources. The substitutions
//! are complete permutations, so surviving summations stay valid, even if
//! neighbouring tiles overlap in time.
use crate::{
    offers::redirect,
    trace::{birth, Change, Patch, Trace, N},
    Config,
};

mod cells;
mod tuples;

fn row(i: usize) -> usize {
    (i / 5).min(2)
}
fn tile(q: usize) -> u8 {
    1 << (row(q / 16) + 3 * (q % 16 / 8))
}
fn coverage(f: &Trace) -> Vec<u8> {
    let mut mask = vec![0; f.lives.len()];
    for g in 0..N {
        for &v in f.groups[g].iter().rev() {
            for &w in &f.uses[v] {
                mask[v] |= if f.owner[w] >= N {
                    tile(f.owner[w] - N)
                } else {
                    mask[w]
                }
            }
        }
    }
    mask
}

#[derive(Default)]
struct Crossing {
    ports: Vec<(usize, usize)>,
    donors: Vec<usize>,
}
fn crossing(f: &Trace, coverage: &[u8], g: usize, selected: u8) -> Crossing {
    let mut q = Crossing::default();
    for &v in &f.groups[g] {
        if coverage[v] & selected == 0 || coverage[v] & !selected == 0 {
            continue;
        }
        q.donors.push(v);
        for &w in &f.uses[v] {
            let part = if f.owner[w] >= N {
                tile(f.owner[w] - N)
            } else {
                coverage[w]
            };
            if part & !selected == 0 {
                q.ports.push((v, w))
            }
        }
    }
    q.ports.sort_unstable_by_key(|&(_, w)| w);
    q
}

struct Permute<'a> {
    f: &'a Trace,
    coverage: &'a [u8],
    changes: Vec<Change>,
    inputs: Vec<(usize, usize)>,
    outputs: Vec<(usize, usize)>,
    owners: Vec<usize>,
}
impl<'a> Permute<'a> {
    fn new(f: &'a Trace, coverage: &'a [u8]) -> Self {
        Self {
            f,
            coverage,
            changes: vec![],
            inputs: vec![],
            outputs: vec![],
            owners: vec![],
        }
    }

    /// The earlier group can keep its local aliases. To relabel the other
    /// part instead, rename the input at entry and invert the cut.
    fn swap(&mut self, a: usize, b: usize, mut selected: u8) {
        if self.coverage[a] & selected == 0 {
            return;
        }
        self.owners.extend([a, b]);
        let first = |g: usize| {
            self.f.groups[g]
                .iter()
                .flat_map(|&v| self.f.uses[v].iter().copied())
                .filter(|&w| self.f.owner[w] >= N)
                .min()
                .unwrap()
        };
        let w = first(a).min(first(b));
        if tile(self.f.owner[w] - N) & selected != 0 {
            self.inputs.extend([(a, b), (b, a)]);
            selected = !selected;
        }
        if self.coverage[a] & selected == 0 {
            return;
        }
        let x = crossing(self.f, self.coverage, a, selected);
        let y = crossing(self.f, self.coverage, b, selected);
        for (take, give) in [(&x, &y), (&y, &x)] {
            for &(old, dst) in &take.ports {
                let Some(&v) = give.donors.iter().rev().find(|&&v| birth(v) < birth(dst)) else {
                    continue;
                };
                self.changes.push(redirect(self.f, dst, old, v))
            }
        }
    }

    fn emit(self, kind: &'static str, out: &mut impl FnMut(Patch)) {
        let Some(mut p) = self.f.patch(kind, self.changes) else {
            return;
        };
        let aux = self.f.lives.len() + self.f.exit;
        p.inputs = self.inputs;
        p.outputs = self.outputs;
        for g in self.owners {
            p.locks.push(aux + g);
            for &v in &self.f.groups[g] {
                p.locks.push(v);
                p.locks.extend_from_slice(&self.f.uses[v]);
            }
        }
        for &(i, _) in &p.outputs {
            p.locks.push(aux + N + i)
        }
        p.locks.sort_unstable();
        p.locks.dedup();
        out(p)
    }
}

pub fn generate(
    f: &Trace,
    prices: &crate::rents::Prices,
    cfg: &Config,
    out: &mut impl FnMut(Patch),
) {
    let coverage = coverage(f);
    if cfg.moves.contains('u') {
        tuples::generate(f, prices, cfg, &coverage, out)
    }
    if cfg.moves.contains('t') {
        cells::generate(f, prices, cfg, &coverage, out)
    }
    if cfg.moves.contains('z') {
        for mask in masks(cfg.mask) {
            circuits(f, prices, cfg, &coverage, mask, out)
        }
    }
    if cfg.moves.contains('i') {
        for i in 0..16 {
            for j in 0..i {
                let mut s = Permute::new(f, &coverage);
                for k in 0..16 {
                    s.swap(i * 16 + k, j * 16 + k, 0b111000)
                }
                for q in 8..16 {
                    let (x, y) = (i * 16 + q, j * 16 + q);
                    s.outputs.extend([(x, y), (y, x)])
                }
                s.emit("row", out)
            }
        }
    }
    if cfg.moves.contains('o') {
        for c in [0, 8] {
            for i in c..c + 8 {
                for j in c..i {
                    for unit in 0..3 {
                        let mut s = Permute::new(f, &coverage);
                        for k in 0..16 {
                            s.swap(
                                256 + k * 16 + i,
                                256 + k * 16 + j,
                                1 << (unit + 3 * (c / 8)),
                            )
                        }
                        for r in 0..16 {
                            if row(r) == unit {
                                let (x, y) = (r * 16 + i, r * 16 + j);
                                s.outputs.extend([(x, y), (y, x)])
                            }
                        }
                        s.emit("column", out);
                    }
                }
            }
        }
    }
    if cfg.moves.contains('v') {
        // A mask and its complement differ by a global renaming of k.
        for mask in masks(cfg.mask) {
            for k in 0..16 {
                for l in 0..k {
                    let mut s = Permute::new(f, &coverage);
                    for i in 0..16 {
                        s.swap(i * 16 + k, i * 16 + l, mask);
                        s.swap(256 + k * 16 + i, 256 + l * 16 + i, mask)
                    }
                    s.emit("contract", out)
                }
            }
        }
    }
}

fn masks(selected: u8) -> Vec<u8> {
    if selected == 0 {
        (2..64).step_by(2).collect()
    } else {
        vec![selected]
    }
}

#[derive(Default)]
struct Edge {
    delta: f64,
    changes: Vec<Change>,
    inputs: Vec<(usize, usize)>,
    owners: Vec<usize>,
}

/// Prices for assigning one contraction label on a subset of tiles. The
/// provider of this arc serves all frozen exterior demands and the ports of
/// precisely one receiving role. Distinct arcs of a cycle have disjoint
/// providers. Their interval charges can be added before materialization.
fn edges(f: &Trace, p: &crate::rents::Prices, coverage: &[u8], mask: u8) -> Vec<Edge> {
    let mut table = (0..256).map(|_| Edge::default()).collect::<Vec<_>>();
    for role in 0..32 {
        let id = |k: usize| {
            if role < 16 {
                role * 16 + k
            } else {
                256 + k * 16 + role - 16
            }
        };
        if coverage[id(0)] & mask == 0 {
            continue;
        }
        let first = (0..16)
            .flat_map(|k| f.groups[id(k)].iter())
            .flat_map(|&v| f.uses[v].iter().copied())
            .filter(|&w| f.owner[w] >= N)
            .min()
            .unwrap();
        let rename = tile(f.owner[first] - N) & mask != 0;
        let selected = if rename { !mask } else { mask };
        let cuts = (0..16)
            .map(|k| crossing(f, coverage, id(k), selected))
            .collect::<Vec<_>>();
        for i in 0..16 {
            for j in 0..16 {
                if i == j {
                    continue;
                }
                let e = &mut table[i * 16 + j];
                e.owners.push(id(i));
                if rename {
                    e.inputs.push((id(i), id(j)))
                }
                let (take, give) = if rename {
                    (&cuts[j], &cuts[i])
                } else {
                    (&cuts[i], &cuts[j])
                };
                if give.donors.is_empty() {
                    continue;
                }
                let offset = e.changes.len();
                for &(old, dst) in &take.ports {
                    let &v = give.donors.iter().rev().find(|&&u| u < dst).unwrap();
                    e.changes.push(redirect(f, dst, old, v))
                }
                for &v in &give.donors {
                    let q = f.lives[v];
                    let mut new = q;
                    new.b = q.a;
                    new.w = 0;
                    for &w in &f.uses[v] {
                        if !give.ports.contains(&(v, w)) {
                            new.w += 1;
                            new.b = new.b.max(birth(w))
                        }
                    }
                    for c in &e.changes[offset..] {
                        if c.op.a == v || c.op.b == v {
                            new.w += 1;
                            new.b = new.b.max(c.at)
                        }
                    }
                    assert!(new.w > 0 && new.b > new.a);
                    if new != q {
                        e.delta += p.best(new) - p.fee(q, f.p.tiers[v])
                    }
                }
            }
        }
    }
    table
}

/// Canonical directed cycles, with the smallest label at position zero.
fn enumerate(
    table: &[Edge],
    cycle: &mut Vec<usize>,
    free: u32,
    length: usize,
    cost: f64,
    visit: &mut impl FnMut(&[usize], f64),
) {
    let tail = *cycle.last().unwrap();
    if cycle.len() == length {
        visit(cycle, cost + table[tail * 16 + cycle[0]].delta);
        return;
    }
    let mut rest = free;
    while rest != 0 {
        let next = rest.trailing_zeros() as usize;
        rest &= rest - 1;
        cycle.push(next);
        enumerate(
            table,
            cycle,
            free ^ (1 << next),
            length,
            cost + table[tail * 16 + next].delta,
            visit,
        );
        cycle.pop();
    }
}

fn circuits(
    f: &Trace,
    p: &crate::rents::Prices,
    cfg: &Config,
    coverage: &[u8],
    mask: u8,
    out: &mut impl FnMut(Patch),
) {
    let table = edges(f, p, coverage, mask);
    let mut seed = cfg.seed ^ (mask as u64).wrapping_mul(0x9E3779B97F4A7C15);
    let mut pool = vec![];
    for start in 0..=16 - cfg.length {
        let free = 0xffffu32 & (!0u32 << (start + 1));
        enumerate(
            &table,
            &mut vec![start],
            free,
            cfg.length,
            0.,
            &mut |cycle, cost| {
                if cost > cfg.limit + 1e-7 {
                    return;
                }
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                pool.push((cost, seed, cycle.to_vec()))
            },
        )
    }
    if cfg.keep > 0 && pool.len() > cfg.keep {
        pool.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        pool[cfg.keep / 2..].sort_unstable_by_key(|e| e.1);
        pool.truncate(cfg.keep)
    }
    for (expected, _, cycle) in pool {
        let mut s = Permute::new(f, coverage);
        let mut ops = std::collections::BTreeMap::new();
        for j in 0..cycle.len() {
            let e = &table[cycle[j] * 16 + cycle[(j + 1) % cycle.len()]];
            s.inputs.extend_from_slice(&e.inputs);
            s.owners.extend_from_slice(&e.owners);
            for c in &e.changes {
                let base = f.original(c.v);
                let merged = ops.entry(c.v).or_insert(base);
                if c.op.a != base.op.a {
                    merged.op.a = c.op.a
                }
                if c.op.b != base.op.b {
                    merged.op.b = c.op.b
                }
            }
        }
        s.changes.extend(ops.into_values());
        s.emit("cycle", &mut |patch| {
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
}
