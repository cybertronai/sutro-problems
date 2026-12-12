//! Follow mathematical terms across reorders. A projected opportunity
//! records the two term identities, so moving either term does not make
//! the next round probe an unrelated operation at its old position.
use super::{mix, Options};
use std::cmp::Reverse;
use sutro16::{
    attribution::{analyze, UNIT},
    Program,
};
use sutro_fragment::parity::charge::Contact;
use sutro_fragment::{Fragment, Trace};

#[path = "sites/support.rs"]
mod support;

pub const LINKS: usize = 1;
pub const DEARER: usize = 2;
pub const RECENT: usize = 4;
pub const DRIFT: usize = 8;
pub const FLANKS: usize = 16;
pub const UNIFORM: usize = 32;
pub const COMPRESS: usize = 64;

pub struct Layout {
    rank: Vec<usize>,
    key: Vec<usize>,
    price: Vec<u64>,
}
impl Layout {
    pub fn new(p: &Program) -> Result<Self, String> {
        let details = analyze(p)?;
        let mut key = (0..4096).collect::<Vec<_>>();
        key.sort_unstable_by_key(|&k| details.ticks[k]);
        let mut rank = vec![0; 4096];
        for (i, &k) in key.iter().enumerate() {
            rank[k] = i;
        }
        let price = details.terms.iter().map(|b| b.iter().sum()).collect();
        Ok(Self { rank, key, price })
    }
}

#[derive(Clone, Copy, Debug)]
struct Link {
    endpoints: [usize; 2],
    weight: usize,
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Site {
    pub start: usize,
    pub end: usize,
    pub weight: usize,
    pub ops: Option<[usize; 2]>,
}
impl Site {
    pub fn window(self, t: &Trace<'_>, mode: usize) -> Option<Fragment> {
        match self.ops {
            None => t.extract_with(self.start, self.end, mode),
            Some([lo, hi]) => t.slice_with(lo, hi, mode),
        }
    }
    pub fn seed(self, seed: u64) -> u64 {
        let salt = seed ^ ((self.start as u64) << 32) ^ self.end as u64;
        mix(if let Some([l, h]) = self.ops {
            salt ^ (l as u64).rotate_left(45) ^ (h as u64).rotate_left(17)
        } else {
            salt
        })
    }
}
pub struct Targets {
    active: Vec<Link>,
    recent: Vec<usize>,
}
impl Targets {
    pub fn new(start: &Layout, contacts: &[Contact]) -> Self {
        let active = contacts
            .iter()
            .map(|q| Link {
                endpoints: q.pair.map(|i| start.key[i]),
                weight: q.weight * if q.kind == 2 { 1 } else { 2 },
            })
            .collect();
        Self {
            active,
            recent: vec![],
        }
    }

    pub fn mark(&mut self, layout: &Layout, ranges: &[Site]) {
        self.recent.clear();
        for r in ranges {
            self.recent.extend_from_slice(&layout.key[r.start..r.end]);
        }
        self.recent.sort_unstable();
        self.recent.dedup();
    }

    pub fn offers(&self, base: &Layout, now: &Layout, c: Options, seed: u64) -> Vec<Site> {
        let flags = c.sites;
        let mut links = Vec::new();
        if flags & LINKS != 0 {
            links.extend_from_slice(&self.active);
        }
        if flags & RECENT != 0 {
            links.extend(self.recent.iter().map(|&k| Link {
                endpoints: [k, k],
                weight: 208,
            }));
        }
        if flags & (DEARER | DRIFT) != 0 {
            let mut candidates = Vec::new();
            for k in 0..4096 {
                let mut weight = 0;
                if flags & DEARER != 0 {
                    weight +=
                        (40 * now.price[k].saturating_sub(base.price[k]) / UNIT).min(320) as usize;
                }
                if flags & DRIFT != 0 {
                    weight += now.rank[k].abs_diff(base.rank[k]).min(56);
                }
                if weight > 0 {
                    candidates.push((
                        Reverse(weight * (32 + mix(seed ^ k as u64) as usize % 128)),
                        k,
                        weight,
                    ));
                }
            }
            candidates.sort_unstable();
            links.extend(candidates.into_iter().take(c.probes.div_ceil(2)).map(
                |(_, k, weight)| Link {
                    endpoints: [k, k],
                    weight,
                },
            ));
        }
        if flags & UNIFORM != 0 {
            for i in 0..c.probes {
                let k = mix(seed ^ ((i as u64) << 32)) as usize % 4096;
                links.push(Link {
                    endpoints: [k, k],
                    weight: 64,
                });
            }
        }
        // Every contact emits a choice containing both endpoints when
        // possible. Optional flanks focus exclusively on one endpoint.
        let mut attempts = Vec::new();
        for q in &links {
            let [u, v] = q.endpoints.map(|k| now.rank[k]);
            let (a, b) = (u.min(v), u.max(v));
            let salt = seed ^ (a as u64) << 24 ^ (b as u64) << 12;
            for w in (c.min..=c.max).step_by(c.stride) {
                let low = (b + 1).saturating_sub(w);
                let high = a.min(4096 - w);
                let mut add = |s: usize, weight: usize, phase: u64| {
                    let z = mix(salt ^ ((s as u64) << 37) ^ phase ^ w as u64);
                    let value = (24 + (z as usize & 255)) * weight;
                    attempts.push((Reverse(value), s, w));
                };
                if low <= high {
                    let z = mix(salt ^ w as u64) as usize;
                    add(low + z % (high - low + 1), q.weight, 0);
                    if flags & COMPRESS != 0 {
                        add((low + high) / 2, q.weight, 0x3200);
                    }
                }
                if flags & FLANKS != 0 {
                    let n = (w / 3).max(1);
                    let off = mix(salt ^ 0x8bc1 ^ w as u64) as usize % n;
                    add(
                        a.saturating_sub(w - off - 1).min(4096 - w),
                        q.weight.div_ceil(2),
                        0x8100,
                    );
                    add(
                        b.saturating_sub(off).min(4096 - w),
                        q.weight.div_ceil(2),
                        0x9100,
                    );
                }
            }
        }
        attempts.sort_unstable();
        let mut seen = vec![0u64; 4096];
        let mut selected = vec![];
        for (Reverse(weight), start, w) in attempts {
            let bit = 1u64 << w;
            if seen[start] & bit != 0 {
                continue;
            }
            seen[start] |= bit;
            selected.push(Site {
                start,
                end: start + w,
                weight,
                ops: None,
            });
            if selected.len() >= c.probes {
                break;
            }
        }
        selected
    }
}

impl Targets {
    /// Look for two unequal coordinates with the third coordinate
    /// already shared. The next parity projection only has to make
    /// one of those two unequal coordinates agree.
    pub fn neighbors(
        &self,
        now: &Layout,
        width: usize,
        prior: usize,
        seed: u64,
        mask: usize,
    ) -> Vec<(usize, usize)> {
        let mut focus = self.recent.clone();
        focus.extend(self.active.iter().take(24).flat_map(|x| x.endpoints));
        let coord = |k: usize| [k >> 8, (k >> 4) & 15, k & 15];
        let mut pairs = Vec::new();
        for (i, &key) in focus.iter().enumerate() {
            let at = now.rank[key];
            let u = coord(key);
            for j in (at + 1).saturating_sub(width)..(at + width).min(4096) {
                let v = coord(now.key[j]);
                if (0..3).filter(|&axis| u[axis] != v[axis]).count() != 2 {
                    continue;
                }
                for d in 0..3 {
                    if u[d] == v[d] || mask & [1, 2, 2048][d] == 0 {
                        continue;
                    }
                    let id = d * 256 + 16 * u[d].min(v[d]) + u[d].max(v[d]);
                    if id == prior {
                        continue;
                    }
                    let score = 1
                        + usize::from(i < self.recent.len()) * 4
                        + usize::from(d != prior / 256) * 2;
                    let jitter = mix(seed ^ ((at as u64) << 32) ^ id as u64) as usize % 256;
                    let price = score * (32 + jitter) * (width + 2 - at.abs_diff(j));
                    pairs.push((Reverse(price), id, at));
                }
            }
        }
        pairs.sort_unstable();
        let mut used = [false; 768];
        pairs
            .into_iter()
            .filter_map(|(_, id, at)| (!std::mem::replace(&mut used[id], true)).then_some((id, at)))
            .collect()
    }
    pub fn extend(&mut self, old: &Layout, new: &Layout, contacts: &[Contact]) {
        let mut more = Self::new(new, contacts);
        let mut next = Vec::new();
        // Keep both the old rank and the original mathematical term in
        // focus when a new projection sends that term to another rank.
        for &k in &self.recent {
            next.push(k);
            next.push(new.key[old.rank[k]]);
        }
        next.sort_unstable();
        next.dedup();
        self.recent = next;
        more.active.append(&mut self.active);
        more.active.truncate(512);
        self.active = more.active;
    }
}
