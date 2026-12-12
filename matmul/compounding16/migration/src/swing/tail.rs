//! Change the incoming or outgoing allocation of a pinned window.
//! Every paired swap preserves the exterior overlap of the two values.
//! Outside their overlap, the new tier must already have room. A suffix
//! table makes this test constant time even for live ranges spanning
//! thousands of operations. The beam checks all cuts inside the window.
use super::{Motion, Room, Settings, Trace, N, TIERS};
use crate::trace::X;
use sutro_copy_search::Mt;

// Compact u32 entries keep Motion copyable during DP expansion. Tier
// zero is never legal and therefore safely marks an unused entry.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct Change([u32; 24]);
impl Change {
    pub fn new(edits: impl IntoIterator<Item = (usize, usize)>) -> Option<Self> {
        let mut out = Self::default();
        for (i, (v, z)) in edits.into_iter().enumerate() {
            if v > u32::MAX as usize / 32 || !(1..TIERS).contains(&z) {
                return None;
            }
            *out.0.get_mut(i)? = (v * 32 + z) as u32;
        }
        (out.0[0] != 0).then_some(out)
    }
    pub fn edits(&self) -> impl Iterator<Item = (usize, usize)> + '_ {
        self.0
            .iter()
            .take_while(|&&x| x != 0)
            .map(|&x| (x as usize / 32, x as usize % 32))
    }
}
impl Motion {
    pub(super) fn tier(&self, t: &Trace<'_>, v: usize) -> usize {
        if let Some(change) = &self.tail {
            for (other, z) in change.edits() {
                if other == v {
                    return z;
                }
            }
        }
        t.p.tiers[v]
    }
    pub(super) fn capacity(&self, t: &Trace<'_>, cut: usize) -> Room {
        let mut room = t.free[cut];
        if let Some(change) = &self.tail {
            for (v, z) in change.edits() {
                let (a, b, _) = t.life[v];
                if a <= cut && cut < b {
                    room[t.p.tiers[v]] += 1;
                    room[z] -= 1;
                }
            }
        }
        room
    }
}
pub(super) struct Index {
    next: Vec<[usize; TIERS]>,
}
impl Index {
    pub fn new(t: &Trace<'_>, s: &Settings) -> Option<Self> {
        if s.tail == 0 || s.flex == 0 || s.pin == 0 {
            return None;
        }
        let mut next = vec![[X; TIERS]; t.free.len()];
        let mut nearest = [X; TIERS];
        for i in (0..next.len()).rev() {
            for (z, v) in nearest.iter_mut().enumerate().skip(1) {
                if t.free[i][z] == 0 {
                    *v = i
                }
            }
            next[i] = nearest;
        }
        Some(Self { next })
    }
    pub fn expand(
        &self,
        t: &Trace<'_>,
        m: Motion,
        s: &Settings,
        rng: &mut Mt,
        out: &mut Vec<Motion>,
    ) {
        let Some((lo, hi)) = m.region(t.p, s.margin) else {
            return;
        };
        let mut endpoints = Vec::new();
        let mut through = Vec::new();
        let p = t.p;
        for i in lo..hi {
            for v in [p.ops[i].a, p.ops[i].b] {
                if t.life[v].0 <= lo && t.life[v].1 <= hi && !endpoints.contains(&v) {
                    endpoints.push(v);
                }
            }
            if t.life[N + i].1 > hi {
                endpoints.push(N + i);
            }
        }
        // Only a live-through value from a different tier can supply a
        // new boundary slot. Exclude values born beyond the left edge.
        for (v, &(_, b, _)) in t.life[..N + lo].iter().enumerate() {
            if b > hi {
                through.push(v)
            }
        }
        let clear = |z: usize, a: usize, b: usize| a >= b || self.next[a][z] >= b;
        let fits = |v: usize, z: usize, other: usize| {
            let (a, b, _) = t.life[v];
            let (u, w, _) = if other == X { (X, X, 0) } else { t.life[other] };
            let segment = |l: usize, r: usize| clear(z, l, r.min(u)) && clear(z, l.max(w), r);
            segment(a, b.min(lo + 1)) && segment(a.max(hi), b)
        };
        let mut offers = vec![];
        for (index, &v) in endpoints.iter().enumerate() {
            let src = p.tiers[v];
            let reads = t.life[v].2 as i32;
            for z in 1..=(src + 2).min(TIERS - 1) {
                if z == src || !fits(v, z, X) {
                    continue;
                }
                let delta = reads * (z as i32 - src as i32);
                if delta <= 4 {
                    offers.push(((delta, rng.seed32()), Change::new([(v, z)]).unwrap()))
                }
            }
            for &u in endpoints[..index].iter().chain(&through) {
                let z = p.tiers[u];
                if z == src {
                    continue;
                }
                let delta = (reads - t.life[u].2 as i32) * (z as i32 - src as i32);
                if delta > 4 || !fits(v, z, u) || !fits(u, src, v) {
                    continue;
                }
                offers.push((
                    (delta, rng.seed32()),
                    Change::new([(v, z), (u, src)]).unwrap(),
                ));
            }
        }
        // The beam must actually find an ordering that pays this cost.
        offers.sort_unstable_by_key(|x| x.0);
        out.extend(offers.into_iter().take(s.tail).map(|(_, change)| Motion {
            tail: Some(change),
            ..m
        }));
    }
}
