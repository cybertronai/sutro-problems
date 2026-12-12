//! Permit one outside interval at a time to change tiers. The full read
//! charge is taken at the start. Only the active interval affects the
//! future, so histories may merge immediately after it dies.
use super::{Cut, Motion, Problem, N};
use std::collections::BTreeMap;

#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Offer {
    pub id: usize,
    pub source: usize,
    pub target: usize,
    pub end: usize,
    pub price: i32,
}
pub(super) fn offers(
    problem: &Problem,
    sites: &[usize],
    raw: &[usize],
    outputs: [usize; 2],
    c: Motion,
    events: &mut BTreeMap<(usize, usize), Cut>,
) -> Vec<Offer> {
    // Index zero denotes no reassignment.
    let mut list = vec![Offer::default()];
    if c.borrow == 0 {
        return list;
    }
    let t = &problem.trace;
    let lo = sites[0].saturating_sub(c.borrow).max(N);
    let hi = (sites[sites.len() - 1] + c.borrow).min(t.p.tiers.len() - 1);
    for id in lo..=hi {
        let tag = problem.groups.tags[id];
        let internal = if tag >> 31 != 0 {
            raw.contains(&(tag as usize & 511))
        } else {
            outputs.contains(&((tag >> 16) as usize))
        };
        if internal {
            continue;
        }
        let (a, b, reads) = problem.groups.lives[id];
        if b > hi - N + 1 {
            continue;
        }
        let z = t.p.tiers[id];
        let first = list.len();
        for y in z.saturating_sub(c.distance).max(1)..=(z + c.distance).min(t.room.k) {
            if z == y {
                continue;
            }
            let price = (y as i32 - z as i32) * reads as i32;
            if price > c.premium {
                continue;
            }
            list.push(Offer {
                id,
                source: z,
                target: y,
                end: b,
                price,
            });
        }
        if first < list.len() {
            let e = events.entry((a, 0)).or_default();
            e.offers = [first, list.len()];
            events.entry((b, 0)).or_default();
        }
    }
    list
}
impl Cut {
    /// Adjust the reservations for every interval between the two cuts.
    /// A target above the ordinary free-slot limit can still absorb an
    /// outside interval if that interval fits without using our budget.
    pub(super) fn trade(&mut self, offer: Offer) -> Option<[usize; 2]> {
        let z = offer.source;
        let y = offer.target;
        let absorb = self.idle >> y & 1 == 0;
        if absorb {
            if self.cap[y] == 0 {
                return None;
            }
            self.cap[y] -= 1;
            if self.cap[y] < 6 {
                self.slots -= 1u128 << (4 * y);
            }
        }
        if self.cap[z] < 6 {
            self.slots += 1u128 << (4 * z);
        }
        self.cap[z] += 1;
        Some([z, if absorb { y } else { 0 }])
    }
}
