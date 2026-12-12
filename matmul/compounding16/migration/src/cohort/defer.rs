//! Split a two-product update at either or both addition boundaries.
//!
//! One token stores each computed product and whether it has already
//! been added to the incoming partial. Two tokens of one row may coexist.
//! If both are marked fused, the live value is their single sum, waiting
//! for the incoming partial. In that case both tokens name the same tier.
//! Keeping both tokens allows the input lifetime and dependency masks to
//! recognize both multiplications without spending any further key bits.
use super::{decode, Action, Bounds, Gap, Pending, Search, Settings, State, TIERS};

impl Pending {
    pub(super) fn has_sum(self, index: usize) -> bool {
        self.contains(index | 16, 7 | 16)
    }
    pub(super) fn with_sum(self, index: usize, k: usize, z: usize) -> Self {
        let p = Self {
            index,
            k,
            z,
            fused: true,
            extra: self.slots() as u32,
            ..self
        };
        Self::unpack(p.code())
    }
}
impl Search {
    pub(super) fn delayed(
        &mut self,
        code: usize,
        st: State,
        g: &Gap,
        s: &Settings,
        bounds: &Bounds,
    ) {
        let (mask, b) = decode(code);
        let open = Pending::unpack(code);
        let mut add = |keep: Pending,
                       index: usize,
                       shape: usize,
                       left: usize,
                       right: usize,
                       room: super::Free| {
            let row = &g.rows[index];
            let done = shape == 3;
            let mut tried = 0;
            let range = if done {
                row.exit..row.exit + 1
            } else {
                1..TIERS
            };
            for z in range {
                if room[z] <= 0 {
                    continue;
                }
                let mut room = room;
                room[z] -= 1;
                let dst = if done { row.dest } else { row.mid };
                let after = match shape {
                    0 | 1 => keep.with_sum(index, shape, z),
                    2 => keep.with_sum(index, 0, z).with_sum(index, 1, z),
                    _ => keep,
                };
                self.relax(
                    mask | ((done as usize) << index),
                    b,
                    after,
                    State {
                        previous: code,
                        room,
                        cost: st.cost + z as i32,
                        via: Action::Add {
                            dst,
                            left,
                            right,
                            z,
                        },
                        ..State::default()
                    },
                    bounds,
                );
                tried += 1;
                if tried >= s.pause {
                    break;
                }
            }
        };
        for j in 0..open.count() {
            let (one, others) = open.split(j);
            let i = one.index;
            let row = &g.rows[i];
            let ready = row.entry != 0 && row.ready(one.pass, mask);
            if !one.fused && !others.has_sum(i) && ready {
                // Add this product to the original partial at any later
                // cut, even after its peer has already been computed.
                let mut room = st.room;
                room[one.z] += 1;
                room[row.entry] += 1;
                add(others, i, one.k, row.dots[one.k], row.src, room);
            }
            if one.k != 0 || !others.occupies(i) {
                continue;
            }
            let (two, rest) = (0..others.count())
                .map(|x| others.split(x))
                .find(|x| x.0.index == i)
                .unwrap();
            debug_assert_eq!(two.k, 1);
            let mut room = st.room;
            room[one.z] += 1;
            if one.fused && two.fused {
                // Only one slot held by the pair. Release the source at
                // this cut, where the final addition actually executes.
                debug_assert_eq!(one.z, two.z);
                if ready {
                    room[row.entry] += 1;
                    add(rest, i, 3, row.mid, row.src, room);
                }
            } else {
                room[two.z] += 1;
                if one.fused || two.fused {
                    add(rest, i, 3, row.mid, row.dots[usize::from(one.fused)], room);
                } else {
                    let shape = if row.entry != 0 { 2 } else { 3 };
                    add(rest, i, shape, row.dots[0], row.dots[1], room);
                }
            }
        }
    }
}
