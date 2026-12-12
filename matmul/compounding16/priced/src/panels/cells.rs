//! Swap two contracted indices independently at subsets of the 256 outputs.
//! A mask has sixteen row signatures for A and sixteen column signatures
//! for B. Cache each signature's physical rerouting cost, then add all 32
//! charges before materialising a promising whole-graph change.
use super::{row, Permute};
use crate::{
    offers::redirect,
    rents::Prices,
    trace::{birth, Change, Life, Patch, Trace, N},
    Config,
};
use std::collections::{BTreeMap, HashMap, HashSet};

fn positions(f: &Trace) -> Vec<u16> {
    let mut mask = vec![0; f.lives.len()];
    for g in 0..N {
        for &v in f.groups[g].iter().rev() {
            for &w in &f.uses[v] {
                mask[v] |= if f.owner[w] >= N {
                    let q = f.owner[w] - N;
                    1 << if g < 256 { q % 16 } else { q / 16 }
                } else {
                    mask[w]
                }
            }
        }
        assert_eq!(mask[g], u16::MAX)
    }
    mask
}

#[derive(Default)]
struct Profile {
    changes: Vec<Change>,
    delta: f64,
    rename: bool,
}
struct Carrier {
    q: Life,
    fee: f64,
    side: usize,
}

struct Role {
    owners: [usize; 2],
    first: u16,
    cache: HashMap<u16, Profile>,
}
impl Role {
    fn new(f: &Trace, owners: [usize; 2]) -> Self {
        let w = owners
            .iter()
            .flat_map(|&g| f.groups[g].iter())
            .flat_map(|&v| f.uses[v].iter())
            .filter(|&&w| f.owner[w] >= N)
            .min()
            .copied()
            .unwrap();
        let q = f.owner[w] - N;
        let first = 1 << if owners[0] < 256 { q % 16 } else { q / 16 };
        Self {
            owners,
            first,
            cache: HashMap::new(),
        }
    }

    fn price(&mut self, f: &Trace, p: &Prices, pos: &[u16], mask: u16, both: bool) -> f64 {
        if let Some(q) = self.cache.get(&mask) {
            return q.delta;
        }
        let rename = mask & self.first != 0;
        let mut q = self.route(f, p, pos, mask, rename);
        if both && mask != 0 && mask != u16::MAX {
            let other = self.route(f, p, pos, mask, !rename);
            if other.delta < q.delta - 1e-7 {
                q = other
            }
        }
        let score = q.delta;
        self.cache.insert(mask, q);
        score
    }

    fn route(&self, f: &Trace, p: &Prices, pos: &[u16], mask: u16, rename: bool) -> Profile {
        let mask = if rename { !mask } else { mask };
        let mut out = Profile {
            rename,
            ..Default::default()
        };
        if mask == 0 {
            return out;
        }
        let mut retained = vec![];
        let mut ports = vec![];
        for (side, &g) in self.owners.iter().enumerate() {
            for &v in &f.groups[g] {
                let swapped = pos[v] & !mask == 0;
                let mut q = f.lives[v];
                q.w = 0;
                q.b = q.a;
                for &w in &f.uses[v] {
                    let bit = if f.owner[w] >= N {
                        let index = f.owner[w] - N;
                        1 << if g < 256 { index % 16 } else { index / 16 }
                    } else {
                        pos[w]
                    };
                    if !swapped && bit & !mask == 0 {
                        ports.push((w, v, 1 - side))
                    } else {
                        q.w += 1;
                        q.b = q.b.max(birth(w))
                    }
                }
                debug_assert!(q.w > 0);
                retained.push(Carrier {
                    q,
                    fee: p.best(q),
                    side: if swapped { 1 - side } else { side },
                })
            }
        }
        // Serve the last displaced request first. Price the incremental
        // change to a provider, including any rental extended to this time.
        ports.sort_unstable();
        for &(w, old, side) in ports.iter().rev() {
            let mut best = f64::INFINITY;
            let mut pick = None;
            for (i, s) in retained.iter().enumerate() {
                if s.side != side || s.q.v >= w {
                    continue;
                }
                let q = Life {
                    w: s.q.w + 1,
                    b: s.q.b.max(birth(w)),
                    ..s.q
                };
                let fee = p.best(q);
                let extra = fee - s.fee;
                if extra <= best + 1e-8 {
                    pick = Some((i, q, fee));
                    best = extra
                }
            }
            let (i, q, fee) = pick.unwrap();
            retained[i].q = q;
            retained[i].fee = fee;
            out.changes.push(redirect(f, w, old, q.v));
        }
        for state in retained {
            let v = state.q.v;
            if state.q != f.lives[v] {
                out.delta += state.fee - p.fee(f.lives[v], f.p.tiers[v])
            }
        }
        out
    }
}

type Pattern = [u16; 32];
fn merge(dst: &mut Pattern, other: &Pattern) {
    for j in 0..32 {
        dst[j] ^= other[j]
    }
}
fn panel(mask: u8) -> Pattern {
    let mut p = [0u16; 32];
    for i in 0..16 {
        for j in 0..16 {
            if mask & (1 << (row(i) + 3 * (j / 8))) != 0 {
                p[i] |= 1 << j;
                p[16 + j] |= 1 << i
            }
        }
    }
    p
}

fn components(f: &Trace, roles: &[Role], pos: &[u16], level: usize) -> Vec<Pattern> {
    let mut rep = std::array::from_fn::<_, 256, _>(|i| i);
    fn parent(rep: &mut [usize; 256], i: usize) -> usize {
        if rep[i] != i {
            rep[i] = parent(rep, rep[i])
        }
        rep[i]
    }
    for (r, role) in roles.iter().enumerate() {
        let cell = |b: usize| if r < 16 { 16 * r + b } else { 16 * b + r - 16 };
        for &g in &role.owners {
            for &v in &f.groups[g] {
                if f.p.tiers[v] > level {
                    continue;
                }
                let mut mask = pos[v];
                let first = cell(mask.trailing_zeros() as usize);
                mask &= mask - 1;
                while mask != 0 {
                    let a = parent(&mut rep, first);
                    let b = parent(&mut rep, cell(mask.trailing_zeros() as usize));
                    rep[a.max(b)] = a.min(b);
                    mask &= mask - 1;
                }
            }
        }
    }
    let mut list = BTreeMap::<usize, Pattern>::new();
    for q in 0..256 {
        let p = list.entry(parent(&mut rep, q)).or_default();
        p[q / 16] |= 1 << (q % 16);
        p[16 + q % 16] |= 1 << (q / 16)
    }
    list.into_values().collect()
}

fn materialize(
    f: &Trace,
    p: &Prices,
    coverage: &[u8],
    roles: &[Role],
    mask: Pattern,
    expected: f64,
    out: &mut impl FnMut(Patch),
) {
    let mut plan = Permute::new(f, coverage);
    let mut ops = BTreeMap::new();
    for (r, x) in roles.iter().enumerate() {
        if mask[r] == 0 {
            continue;
        }
        let q = &x.cache[&mask[r]];
        let [a, b] = x.owners;
        plan.owners.extend([a, b]);
        if q.rename {
            plan.inputs.extend([(a, b), (b, a)])
        }
        for c in &q.changes {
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
    plan.changes.extend(ops.into_values());
    plan.emit("cells", &mut |patch| {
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
    let pos = positions(f);
    let bases = if cfg.mask == 0 {
        (0..64).step_by(2).map(panel).collect::<Vec<_>>()
    } else {
        vec![panel(cfg.mask)]
    };
    for k in 0..16 {
        for l in 0..k {
            let mut roles = (0..32)
                .map(|r| {
                    Role::new(
                        f,
                        if r < 16 {
                            [16 * r + k, 16 * r + l]
                        } else {
                            [256 + 16 * k + r - 16, 256 + 16 * l + r - 16]
                        },
                    )
                })
                .collect::<Vec<_>>();
            let mut seed = cfg.seed ^ ((16 * k + l) as u64).wrapping_mul(0x9E3779B97F4A7C15);
            let parts = components(f, &roles, &pos, cfg.threshold);
            let mut seen = HashSet::new();
            let mut chosen = vec![];
            let mut visit = |mut mask: Pattern| {
                if mask[0] & 1 != 0 {
                    for x in &mut mask {
                        *x = !*x
                    }
                }
                if !seen.insert(mask) || mask == [0; 32] {
                    return;
                }
                let delta = roles
                    .iter_mut()
                    .enumerate()
                    .map(|(r, q)| q.price(f, p, &pos, mask[r], cfg.both))
                    .sum::<f64>();
                if delta <= cfg.limit + 1e-7 {
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                    chosen.push((delta, seed, mask))
                }
            };
            for &base in &bases {
                visit(base);
                for (i, a) in parts.iter().enumerate() {
                    let mut x = base;
                    merge(&mut x, a);
                    visit(x);
                    if cfg.size >= 3 && parts.len() <= 40 {
                        for b in &parts[..i] {
                            let mut y = x;
                            merge(&mut y, b);
                            visit(y)
                        }
                    }
                }
            }
            if cfg.keep > 0 && chosen.len() > cfg.keep {
                chosen.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
                chosen[cfg.keep / 2..].sort_unstable_by_key(|e| e.1);
                chosen.truncate(cfg.keep)
            }
            for (delta, _, mask) in chosen {
                materialize(f, p, coverage, &roles, mask, delta, out)
            }
        }
    }
}
