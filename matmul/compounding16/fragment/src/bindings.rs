//! Permit several input versions for one operand. The first schedule
//! uses the original version of every product. Further proposals repartition
//! the products of one pair of equivalent aliases at a time.
use crate::{input::Raw, Fragment, Mask, M, NIL, T};

#[derive(Clone, Debug, Hash)]
pub(crate) struct Groups {
    limit: usize,
    pairs: Vec<[usize; 4]>,
}

impl Groups {
    pub(crate) fn new(t: &[u32], raw: &[Raw], limit: usize) -> Option<Box<Self>> {
        if limit <= 1 {
            return None;
        }
        let mut pairs = vec![];
        for (i, a) in raw.iter().enumerate() {
            for (j, b) in raw[..i].iter().enumerate() {
                if t[a.origin] == t[b.origin] && a.jobs | b.jobs != 0 {
                    pairs.push([i, j, a.origin, b.origin]);
                }
            }
        }
        (!pairs.is_empty()).then(|| Box::new(Self { limit, pairs }))
    }
}

fn assign(f: &mut Fragment, i: usize, jobs: Mask) -> bool {
    let r = &mut f.raw[i];
    let entry = f.initial.mobile[i] % T as u8;
    let detached = jobs == 0 && r.exit != NIL;
    if jobs == 0 && !detached && r.fixed == 0 {
        // Without any local reader or promised export this input
        // would have to disappear outside the chosen interval.
        return false;
    }
    r.jobs = jobs;
    f.events.retain(|&j| j != i);
    f.base -= r.minimum;
    if detached {
        f.events.push(i);
        f.initial.mobile[i] = entry + T as u8;
        f.base += r.detach(entry);
    } else {
        f.initial.mobile[i] = entry;
        f.base += r.prepare(entry);
    }
    true
}

impl Fragment {
    fn reroute_pair(&self, a: usize, b: usize, left: Mask) -> Option<Self> {
        let all = self.raw[a].jobs | self.raw[b].jobs;
        if left == self.raw[a].jobs || left & !all != 0 {
            return None;
        }
        let mut q = self.clone();
        q.bindings = None;
        if !assign(&mut q, a, left)
            || !assign(&mut q, b, all ^ left)
            || q.groups.len() + q.events.len() > M
        {
            return None;
        }
        for (i, p) in q.products.iter_mut().enumerate() {
            if all & (1 << i) == 0 {
                continue;
            }
            let new = if left & (1 << i) != 0 { a } else { b };
            if p.x == a || p.x == b {
                p.x = new
            } else if p.y == a || p.y == b {
                p.y = new
            } else {
                return None;
            }
        }
        Some(q)
    }
    pub(crate) fn partitions(&self, seed: u64) -> Vec<Self> {
        let Some(g) = &self.bindings else {
            return vec![];
        };
        if self.frozen.is_some()
            || self.destinations.is_some()
            || !self.relays.is_empty()
            || !self.moves.is_empty()
            || !self.partials.is_empty()
        {
            return vec![];
        }
        let mut choices = vec![];
        for &[a, b, x, y] in &g.pairs {
            if self.raw.get(a).is_none_or(|r| r.origin != x)
                || self.raw.get(b).is_none_or(|r| r.origin != y)
            {
                continue;
            }
            let old = self.raw[a].jobs;
            let all = old | self.raw[b].jobs;
            let mut add = |value| {
                if value != old {
                    choices.push((a, b, value))
                }
            };
            add(all ^ old);
            add(0);
            add(all);
            let mut bits = all;
            while bits != 0 {
                let bit = 1 << bits.trailing_zeros();
                bits ^= bit;
                add(old ^ bit);
                let mut other = bits & if old & bit != 0 { all ^ old } else { old };
                while other != 0 {
                    let second = 1 << other.trailing_zeros();
                    other ^= second;
                    add(old ^ bit ^ second);
                }
            }
            if all.count_ones() <= 5 {
                let mut sub = all;
                while sub != 0 {
                    add(sub);
                    sub = (sub - 1) & all;
                }
            }
        }
        choices.sort_unstable();
        choices.dedup();
        let mut variants = vec![];
        for (a, b, mask) in choices {
            if let Some(q) = self.reroute_pair(a, b, mask) {
                let mut hash = seed ^ ((a as u64) << 48) ^ ((b as u64) << 32) ^ mask as u64;
                hash = (hash ^ (hash >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
                hash = (hash ^ (hash >> 27)).wrapping_mul(0x94d049bb133111eb);
                variants.push((q.base, hash, q));
            }
        }
        variants.sort_unstable_by_key(|v| (v.0, v.1));
        variants
            .into_iter()
            .take(g.limit - 1)
            .map(|p| p.2)
            .collect()
    }
}
