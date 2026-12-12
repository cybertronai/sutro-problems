//! A bit marks a gap in a sequence of instructions kept in their old order.
//! A schedule prefix can reach many gaps at once. Filling forward through
//! the gaps that have room avoids branching on every possible insertion.
use super::{Key, Mask};
use crate::{Slots, K};

pub type Times = u128;

#[inline]
pub fn before(n: usize) -> Times {
    1u128.checked_shl(n as u32).unwrap_or(0).wrapping_sub(1)
}
#[inline]
pub fn close(mut here: Times, mut legal: Times) -> Times {
    here &= legal;
    let mut distance = 1;
    while legal != 0 && distance < 128 {
        here |= (here << distance) & legal;
        legal &= legal << distance;
        distance *= 2;
    }
    here
}

pub struct Calendar {
    // At tier z the bitset at index i represents having at least i slots.
    slots: [Vec<Times>; K],
    // A long-lived source or outward copy is counted in the nominal load.
    // Once all its chosen jobs and its last fixed read have finished, return
    // this slot to the calendar. Masks and time bounds use the same order.
    refunds: [Vec<(Mask, Times)>; K],
    // A fixed operand of an unselected multiplication must exist by its slot.
    due: Vec<(usize, u8, Times)>,
    pending: Vec<(Mask, Times)>,
    pub all: Times,
    pub end: Times,
}
impl Calendar {
    pub fn new(
        free: &[Slots],
        mut refunds: Vec<(usize, Mask, usize)>,
        due: Vec<(usize, u8, usize)>,
    ) -> Self {
        assert!(!free.is_empty() && free.len() <= 128);
        let all = before(free.len());
        let mut cal = Self {
            pending: vec![],
            slots: std::array::from_fn(|_| vec![all]),
            refunds: std::array::from_fn(|_| vec![]),
            due: due
                .into_iter()
                .map(|(i, f, d)| (i, f, before(d + 1)))
                .collect(),
            all,
            end: 1 << (free.len() - 1),
        };
        for (i, values) in free.iter().enumerate() {
            for (z, &n) in values.iter().enumerate().skip(1) {
                assert!(n >= 0, "skeleton requires too many slots");
                let row = &mut cal.slots[z];
                if row.len() <= n as usize {
                    row.resize(n as usize + 1, 0)
                }
                for bits in &mut row[1..=n as usize] {
                    *bits |= 1 << i
                }
            }
        }
        refunds.sort_unstable_by_key(|r| r.2);
        for (z, m, i) in refunds {
            if i < free.len() {
                cal.refunds[z].push((m, all & !before(i)))
            }
        }
        cal
    }
    #[inline]
    pub fn fits(&self, todo: Mask, z: usize, load: i8) -> Times {
        debug_assert!(load >= 0);
        let mut need = load as usize;
        let slots = &self.slots[z];
        let mut okay = slots.get(need).copied().unwrap_or(0);
        for &(m, after) in &self.refunds[z] {
            if todo & m == 0 && need > 0 {
                need -= 1;
                okay |= after & slots.get(need).copied().unwrap_or(0);
            }
        }
        okay
    }
    pub fn require(&mut self, mask: Mask, by: usize) {
        self.pending.push((mask, before(by + 1)))
    }
    pub fn legal(&self, k: &Key, used: &Slots) -> Times {
        let mut ok = self.all;
        for &(mask, d) in &self.pending {
            if k.todo & mask != 0 {
                ok &= d
            }
        }
        for &(i, bit, d) in &self.due {
            if k.raw[i] & bit == 0 {
                ok &= d
            }
        }
        for (z, &n) in used.iter().enumerate().skip(1) {
            if n > 0 {
                ok &= self.fits(k.todo, z, n);
                if ok == 0 {
                    return 0;
                }
            }
        }
        ok
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn wait_closure_matches_gap_by_gap() {
        assert_eq!(before(128), u128::MAX);
        assert_eq!(close(1, u128::MAX), u128::MAX);
        let mut rng = crate::sweep::Rng(6800);
        for _ in 0..10000 {
            let here = rng.next() as u128 | ((rng.next() as u128) << 64);
            let legal = rng.next() as u128 | ((rng.next() as u128) << 64);
            let mut plain = here & legal;
            for k in 1..128 {
                if (plain & (1 << (k - 1))) != 0 {
                    plain |= legal & (1 << k)
                }
            }
            assert_eq!(close(here, legal), plain);
        }
    }
    #[test]
    fn copies_and_last_reads_are_charged_at_their_cuts() {
        let mut room = vec![[0; K]; 5];
        for line in &mut room {
            line[2] = 1
        }
        let cal = Calendar::new(&room, vec![(2, 1, 1), (2, 2, 3)], vec![(2, 32, 2)]);
        assert_eq!(cal.fits(3, 2, 2), 0);
        assert_eq!(cal.fits(1, 2, 2), 0b11000);
        assert_eq!(cal.fits(2, 2, 2), 0b11110);
        assert_eq!(cal.fits(0, 2, 3), 0b11000);
        let mut key = Key::default();
        assert_eq!(cal.legal(&key, &[0; K]), 0b00111);
        key.raw[2] = 32;
        assert_eq!(cal.legal(&key, &[0; K]), 0b11111);
    }
}
