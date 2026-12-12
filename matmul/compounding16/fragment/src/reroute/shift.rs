//! A second variable can move into an adjacent tier while a dormant
//! matrix entry crosses its old slot. Ignore values whose read set is
//! already changed by the rerouting, including the fresh copy source.
use super::{Options, Plan};
use crate::{Trace, T};
use std::collections::BTreeSet;

const BLOCK: usize = 32;
pub(super) struct Index(Vec<Vec<Vec<usize>>>);
#[derive(Clone, Copy)]
pub(super) struct Shift {
    pub id: usize,
    pub z: usize,
    pub saved: i32,
}
impl Index {
    pub fn new(t: &Trace<'_>, c: Options) -> Self {
        if c.reassign == 0 {
            return Self(vec![]);
        }
        let mut a = vec![vec![vec![]; t.free.len().div_ceil(BLOCK)]; T];
        for (u, &(s, e, _)) in t.live.iter().enumerate() {
            let z = t.p.tiers[u];
            for v in &mut a[z][s / BLOCK..e.div_ceil(BLOCK)] {
                v.push(u)
            }
        }
        Self(a)
    }
    pub fn choices(
        &self,
        t: &Trace<'_>,
        p: &Plan,
        events: &[super::plans::Event],
        c: Options,
    ) -> Vec<Shift> {
        if self.0.is_empty() {
            return vec![];
        }
        let mut bad = vec![];
        let mut from = 0;
        let mut demand = 0i16;
        for &(z, end, d) in events {
            if demand > 0 && from < end {
                let Some(cut) = (from..end).find(|&at| i16::from(t.free[at][z]) < demand) else {
                    demand += d;
                    from = end;
                    continue;
                };
                bad.push((cut, z));
                if end > cut + 2 {
                    bad.push((end - 1, z))
                }
            }
            demand += d;
            from = end;
        }
        if p.stage != 0 {
            bad.push((p.at, p.stage))
        }
        let mut candidates = BTreeSet::new();
        for (cut, z) in bad {
            for &id in &self.0[z][cut / BLOCK] {
                let (s, e, w) = t.live[id];
                if cut < s
                    || cut >= e
                    || id == p.v
                    || id == p.old
                    || p.erased
                        .iter()
                        .any(|&a| a == id || t.p.ops[a - crate::N].a == id)
                {
                    continue;
                }
                for y in z.saturating_sub(c.delta).max(1)..=z.saturating_add(c.delta).min(T - 1) {
                    let saved = (z as i32 - y as i32) * w as i32;
                    if z == y || p.gain + saved + c.cfg.extra + c.slack < 0 {
                        continue;
                    }
                    let h = (p.key ^ (id * T + y) as u64).wrapping_mul(0x9e3779b97f4a7c15);
                    candidates.insert((e - s > c.length, saved < 0, h, id, y, saved));
                }
            }
        }
        candidates
            .into_iter()
            .take(c.reassign)
            .map(|(_, _, _, id, z, saved)| Shift { id, z, saved })
            .collect()
    }
}
