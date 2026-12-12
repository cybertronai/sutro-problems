//! At the next locked cut, the old pending products and live tokens
//! must be restored. Count the additions, copies and destination charges
//! forced by that endpoint. Any additional restrictions from input
//! motion or capacity can only make restoration harder.
use super::{Cut, Kind, Source, Tokens};

#[derive(Clone, Copy)]
pub(super) struct Goal {
    owners: [u64; 4],
    left: u64,
    live: u128,
    count: [i32; 4],
    slots: i32,
    charge: i32,
    locked: i32,
}
impl Goal {
    pub fn install(cuts: &mut [Cut], sources: &[Source]) {
        let mut owners = [0; 4];
        for (i, s) in sources.iter().enumerate() {
            let Kind::Product { owner, .. } = s.kind else {
                unreachable!()
            };
            owners[owner as usize] |= 1u64 << i;
        }
        let mut locked = 0;
        let mut goal = None;
        for cut in cuts.iter_mut().rev() {
            if let Some((left, live, z)) = cut.lock {
                let mut count = [0; 4];
                for i in 0..live.len() {
                    count[(live.get(i) & 3) as usize] += 1;
                }
                let charge = (z - 1).max(0);
                goal = Some(Self {
                    owners,
                    left,
                    live,
                    count,
                    slots: 0,
                    charge,
                    locked,
                });
                locked += charge;
            } else {
                cut.restore = goal;
            }
            if let Some(g) = &mut goal {
                g.slots += i32::from(!cut.fence);
            }
        }
    }
    pub fn permits(&self, left: u64) -> bool {
        left & self.left == self.left
    }
    /// Surcharge over the usual one-point charge per product and add.
    /// The caller has already checked that no product after the locked
    /// cut has been issued. A copy consumes one slot and keeps one live
    /// value. It is the only way to change a tier without an addition
    /// or multiplication.
    pub fn quote(&self, left: u64, live: u128) -> Option<i32> {
        if self.live == u128::MAX {
            return None;
        }
        let pending = left ^ self.left;
        let mut have = [0; 4];
        let n = live.len();
        for i in 0..n {
            have[(live.get(i) & 3) as usize] += 1;
        }
        let mut missing = [0; 4];
        let mut extra = 0;
        let mut j = 0;
        // An existing identical token could survive to the checkpoint.
        // Debit only missing token occurrences, including multiplicity.
        for k in 0..self.live.len() {
            let want = self.live.get(k);
            while j < n && live.get(j) < want {
                j += 1;
            }
            if j < n && live.get(j) == want {
                j += 1;
            } else {
                missing[(want & 3) as usize] += 1;
                extra += (want / 4) as i32 - 1;
            }
        }
        let mut copies = 0;
        let mut needed = 0;
        for i in 0..4 {
            let products = (pending & self.owners[i]).count_ones() as i32;
            let additions = have[i] + products - self.count[i];
            if additions < 0 || self.count[i] == 0 && additions != 0 {
                return None;
            }
            copies += (missing[i] - products - additions).max(0);
            needed += products + additions;
        }
        (needed + copies <= self.slots).then_some(extra.max(self.charge) + copies + self.locked)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn goal(live: u128, n: i32, slots: i32) -> Goal {
        Goal {
            owners: [255, 0, 0, 0],
            left: 0,
            live,
            count: [n, 0, 0, 0],
            slots,
            charge: 0,
            locked: 0,
        }
    }
    #[test]
    fn mandatory_copies_and_repeated_tiers() {
        let low = 4u128;
        let high = 20u128;
        let end = high | (high << 7);
        let same = end;
        let mixed = low | (high << 7);
        assert_eq!(goal(end, 2, 0).quote(0, same), Some(0));
        assert_eq!(goal(end, 2, 0).quote(0, mixed), None);
        // Missing the tier-five token requires one copy worth five.
        assert_eq!(goal(end, 2, 1).quote(0, mixed), Some(5));
        assert_eq!(goal(end, 2, 1).quote(1, high), Some(4));
        assert_eq!(goal(end, 2, 2).quote(1, low), Some(9));
        assert_eq!(goal(end, 2, 3).quote(1, 0), None);
        assert_eq!(goal(end, 2, 3).quote(0, low | ((high + 1) << 7)), None);
    }
}
