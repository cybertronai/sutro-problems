//! Price a change of storage tier before solving the movable reductions.
//! We enforce exterior capacity exactly. Inside the window the old program
//! may now be infeasible, since the movable jobs can create new vacancies.
use super::*;
use std::cmp::Reverse;

#[derive(Clone, Debug)]
pub struct Params {
    pub count: usize,
    pub step: usize,
    pub price: i32,
    pub mask: usize,
    pub swap: usize,
    pub only: bool,
    pub aliases: usize,
    pub pairs: bool,
    pub manual: Vec<(usize, usize)>,
}

impl Default for Params {
    fn default() -> Self {
        Self {
            count: 0,
            step: 1,
            price: 2,
            mask: 31,
            swap: 1,
            only: false,
            aliases: 0,
            pairs: false,
            manual: vec![],
        }
    }
}

#[derive(Default, Debug)]
pub(super) struct Profile {
    pub moves: Vec<(usize, usize)>,
    pub aliases: Vec<(usize, usize, usize)>,
    pub penalty: i32,
}
impl Profile {
    #[inline]
    pub fn source(&self, i: usize, v: usize) -> usize {
        self.aliases
            .iter()
            .find(|x| x.0 == i && x.1 == v)
            .map_or(v, |x| x.2)
    }
    #[inline]
    pub fn tier(&self, p: &Program, v: usize) -> usize {
        self.moves
            .iter()
            .find(|x| x.0 == v)
            .map_or(p.tiers[v], |x| x.1)
    }
}

fn price(t: &Trace<'_>, v: usize, z: usize) -> i32 {
    (z as i32 - t.p.tiers[v] as i32) * t.live[v].2 as i32
}
fn outside(t: &Trace<'_>, w: &Window, v: usize, z: usize, donor: usize) -> bool {
    let (a, b, _) = t.live[v];
    let (c, d, _) = if donor == NONE {
        (0, 0, 0)
    } else {
        t.live[donor]
    };
    (a..b.min(w.lo))
        .chain(a.max(w.hi + 1)..b)
        .all(|i| (c <= i && i < d) || t.room[i][z] > 0)
}
fn overlap(t: &Trace<'_>, v: usize, u: usize) -> usize {
    let (a, b, _) = t.live[v];
    let (c, d, _) = t.live[u];
    b.min(d).saturating_sub(a.max(c))
}
impl Window {
    // All values with a stable name at a cut or in the fixed instructions.
    // These are also exactly the names that may be charged in this profile.
    pub(super) fn offers(&self, t: &Trace<'_>, mask: usize) -> Vec<usize> {
        let mut v = vec![];
        if mask & 1 != 0 {
            for g in &self.groups {
                v.extend_from_slice(&g.from)
            }
        }
        if mask & 2 != 0 {
            v.extend(self.groups.iter().map(|g| g.end))
        }
        for &i in &self.fixed {
            let op = t.p.ops[i];
            if (mask & 4 != 0 && op.code != Code::Copy) || (mask & 8 != 0 && op.code == Code::Copy)
            {
                v.push(N + i);
            }
            if mask & 16 != 0 {
                for u in [op.a, op.b] {
                    if u < N + self.lo {
                        v.push(u)
                    }
                }
            }
        }
        if mask & 8 != 0 {
            v.extend(
                self.tasks
                    .iter()
                    .filter(|j| j.copy_tier > 0)
                    .map(|j| N + j.op),
            );
            for r in &self.raw {
                v.push(r.origin);
                v.extend_from_slice(&r.exits);
            }
        }
        v.sort_unstable();
        v.dedup();
        v
    }

    // A selected multiply can spend one of several physical copies of its
    // input. Freeze the other copies of that input as distinct names. In
    // particular, a cheap copy born later may become the better endpoint.
    pub(super) fn rebind(&self, t: &Trace<'_>, ix: &Index, p: &Params, seed: u64) -> Vec<Profile> {
        if p.aliases == 0 || !p.manual.is_empty() {
            return vec![];
        }
        let mut r = Rng(seed ^ 0x212986244bff942d);
        let mut opts = vec![];
        for j in &self.tasks {
            if j.copy_tier != 0 {
                continue;
            }
            let op = t.p.ops[j.op];
            for v in [op.a, op.b] {
                for &u in &ix.aliases[(t.tags[v] & 511) as usize] {
                    let (a, b, _) = t.live[u];
                    if u == v || a >= self.hi || b <= self.lo {
                        continue;
                    }
                    let price = t.p.tiers[u] as i32 - t.p.tiers[v] as i32;
                    if price > p.price + 2 || !p.pairs && price > p.price {
                        continue;
                    }
                    let apart = a.saturating_sub(j.op) + (j.op + 1).saturating_sub(b);
                    opts.push(((j.op, v, u), price, apart as i32));
                }
            }
        }
        let mut values = vec![];
        let valid = |swaps: &[(usize, usize, usize)]| {
            swaps.iter().all(|&(_, v, _)| {
                t.live[v].2 + swaps.iter().filter(|x| x.2 == v).count()
                    > swaps.iter().filter(|x| x.1 == v).count()
            })
        };
        for (i, &(s, c, d)) in opts.iter().enumerate() {
            if c <= p.price && valid(&[s]) {
                let score = r.draw(43) as i32 - 8 * c - d.min(28);
                values.push((Reverse(score), vec![s]));
            }
            if p.pairs {
                for &(s2, c2, d2) in &opts[..i] {
                    if c + c2 > p.price || s.0 == s2.0 && s.1 == s2.1 || !valid(&[s, s2]) {
                        continue;
                    }
                    let score = r.draw(43) as i32 - 8 * (c + c2) - (d + d2).min(28);
                    values.push((Reverse(score), vec![s, s2]));
                }
            }
        }
        values.sort_unstable();
        values
            .into_iter()
            .take(p.aliases)
            .map(|(_, aliases)| Profile {
                aliases,
                ..Profile::default()
            })
            .collect()
    }
    pub(super) fn variants(
        &self,
        t: &Trace<'_>,
        p: &Params,
        seed: u64,
    ) -> Result<Vec<Profile>, String> {
        if p.count == 0 && p.manual.is_empty() {
            return Ok(vec![]);
        }
        let values = self.offers(t, p.mask);
        if !p.manual.is_empty() {
            let mut penalty = 0;
            for (j, &(v, z)) in p.manual.iter().enumerate() {
                if !values.contains(&v)
                    && !t
                        .live
                        .get(v)
                        .is_some_and(|&(a, b, _)| a <= self.lo && b > self.hi)
                    || z == 0
                    || z >= K
                    || p.manual[..j].iter().any(|&(u, _)| u == v)
                {
                    return Err("unsupported changed tier or local value".into());
                }
                let donor = p
                    .manual
                    .iter()
                    .find(|&&(u, _)| t.p.tiers.get(u) == Some(&z))
                    .map_or(NONE, |x| x.0);
                if !outside(t, self, v, z, donor) {
                    return Err(
                        "changed tier would exceed capacity outside the sparse region".into(),
                    );
                }
                penalty += price(t, v, z);
            }
            return Ok(vec![Profile {
                moves: p.manual.clone(),
                aliases: vec![],
                penalty,
            }]);
        }
        let mut r = Rng(seed ^ 0x63d171b8cdb85417);
        let mut options = vec![];
        let footprint = |v| {
            let (a, b, _): (usize, usize, usize) = t.live[v];
            b.min(self.hi + 1).saturating_sub(a.max(self.lo))
        };
        let potential = |v, z| {
            let (a, b, _) = t.live[v];
            let cost = t.p.tiers[v] as i32 - z as i32;
            let density = self.tasks.iter().filter(|j| a <= j.op && j.op < b).count();
            cost * (density as i32 + 1) / 2
        };
        for (i, &v) in values.iter().enumerate() {
            let z = t.p.tiers[v];
            if footprint(v) == 0 {
                continue;
            }
            for nz in z.saturating_sub(p.step).max(1)..=(z + p.step).min(K - 1) {
                if nz == z || p.swap == 2 {
                    continue;
                }
                let penalty = price(t, v, nz);
                if penalty > p.price || !outside(t, self, v, nz, NONE) {
                    continue;
                }
                let rank = r.draw(39) as i32 - penalty * 7 - z.min(nz) as i32 - potential(v, nz);
                options.push((Reverse(rank), v, nz, NONE, penalty));
            }
            if p.swap == 0 {
                continue;
            }
            for &u in &values[..i] {
                let nz = t.p.tiers[u];
                if nz == z || nz.abs_diff(z) > p.step || overlap(t, v, u) == 0 {
                    continue;
                }
                let penalty = price(t, v, nz) + price(t, u, z);
                if penalty > p.price || !outside(t, self, v, nz, u) || !outside(t, self, u, z, v) {
                    continue;
                }
                let rank = r.draw(39) as i32
                    - penalty * 7
                    - z.min(nz) as i32
                    - potential(v, nz)
                    - potential(u, z);
                options.push((Reverse(rank), v, nz, u, penalty));
            }
        }
        options.sort_unstable();
        Ok(options
            .into_iter()
            .take(p.count)
            .map(|(_, v, nz, u, penalty)| {
                let mut moves = vec![(v, nz)];
                if u != NONE {
                    moves.push((u, t.p.tiers[v]))
                }
                Profile {
                    moves,
                    penalty,
                    aliases: vec![],
                }
            })
            .collect())
    }
}
