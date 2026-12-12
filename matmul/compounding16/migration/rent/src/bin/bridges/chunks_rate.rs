//! Accumulate two-tier dual bounds while growing the packet order. The
//! old prefix prices remain valid under an order change. A term crossing
//! a packet boundary is charged only when its last read is placed. The
//! birth cut for every emitted SSA name is retained for that purpose.
//! Paths with different birth cuts may still merge. Ranking partial paths
//! this way is a heuristic, not a certificate for unvisited orders.
use super::super::pricing::Prices;
use super::{Edit, Index, Piece, Profile, State, N, W};

#[derive(Clone, Copy)]
pub(super) struct Stamp {
    cursor: u8,
    born: [u8; W],
    bonus: i32,
}
impl Default for Stamp {
    fn default() -> Self {
        Self {
            cursor: 0,
            born: [0; W],
            bonus: 0,
        }
    }
}

pub(super) struct Meter<'a> {
    t: &'a Index<'a>,
    fields: &'a [Prices],
    mode: usize,
    lo: usize,
    hi: usize,
    end: usize,
}
impl<'a> Meter<'a> {
    pub fn new(
        t: &'a Index<'a>,
        fields: &'a [Prices],
        cut: &[usize],
        edit: Edit,
        mode: usize,
    ) -> Self {
        let lo = cut[0];
        let hi = *cut.last().unwrap();
        Self {
            t,
            fields,
            mode,
            lo,
            hi,
            end: hi - edit.count - lo,
        }
    }
    fn old(&self, v: usize) -> i32 {
        let (s, e, w) = self.t.lives[v];
        self.fee(self.t.p.tiers[v], s, e, w)
    }
    fn fee(&self, z: usize, s: usize, e: usize, w: usize) -> i32 {
        self.fields.iter().map(|p| p.extra(z, s, e, w)).sum()
    }
    pub fn start(&self, edit: Edit) -> Stamp {
        let mut stamp = Stamp::default();
        if self.mode == 0 {
            return stamp;
        }
        stamp.bonus = self.fields.iter().map(|p| p.gap).sum();
        if edit.count != 0 {
            for id in edit.ids() {
                stamp.bonus += self.old(id);
            }
            // An input that straddles the whole window never appears
            // in a retirement list. Its read count can still change.
            for v in edit.sources() {
                if v >= N + self.lo || self.t.lives[v].1 <= self.hi {
                    continue;
                }
                let (s, e, w) = edit.life(self.t, v);
                stamp.bonus += self.old(v) - self.fee(self.t.p.tiers[v], s, e, w);
            }
        }
        stamp
    }
    pub fn step(
        &self,
        mut data: Stamp,
        piece: &Piece,
        done: usize,
        profile: Profile,
        next: &mut State,
    ) -> Stamp {
        if self.mode == 0 {
            return data;
        }
        let mut at = [0u8; W];
        for (j, cut) in at[..piece.hi - piece.lo].iter_mut().enumerate() {
            let i = piece.lo + j;
            if piece.edit.hidden(i) {
                continue;
            }
            data.cursor += 1;
            *cut = if data.cursor as usize == self.end {
                (self.hi - self.lo) as u8
            } else {
                data.cursor
            };
            let v = if let Some((_, name, _)) = piece.exchange.filter(|&(issued, _, _)| issued == i)
            {
                N + name
            } else if let Some((name, _)) = piece
                .roles
                .iter()
                .find(|r| r.applies(i))
                .and_then(|r| r.placed(done))
            {
                N + name
            } else {
                N + i
            };
            data.born[v - N - self.lo] = *cut;
            let (_, end, w) = piece.edit.life(self.t, v);
            if end > self.hi {
                let z = next.assignment.tiers[j] as usize;
                data.bonus += self.old(v) - self.fee(z, self.lo + *cut as usize, end, w);
            }
        }
        for &(j, k, w) in &piece.internal {
            let z = next.assignment.tiers[j] as usize;
            data.bonus += self.old(N + piece.lo + j)
                - self.fee(z, self.lo + at[j] as usize, self.lo + at[k] as usize, w);
        }
        for (j, input) in piece.incoming.iter().enumerate() {
            if profile.release >> j & 1 == 0 {
                continue;
            }
            let v = input.current;
            let (prior, _, w) = piece.edit.life(self.t, v);
            let start = if v < N + self.lo {
                prior
            } else {
                let offset = data.born[v - N - self.lo];
                debug_assert!(offset > 0);
                self.lo + offset as usize
            };
            let end = self.lo + at[input.at] as usize;
            debug_assert!(start < end);
            let z = profile.tier(input.tier, input.channel);
            data.bonus += self.old(v) - self.fee(z, start, end, w);
        }
        let nominal = next.gain + piece.edit.gain;
        next.projected = nominal + data.bonus;
        next.rank = match self.mode {
            1 => [nominal, next.projected],
            2 => [next.projected, nominal],
            _ => [next.projected + nominal, next.projected],
        };
        data
    }
}

/// Independent recomputation over every interval in the emitted program,
/// using the physical parent even for a merged-capacity proposal.
#[cfg(test)]
pub(super) fn check(t: &Index<'_>, fields: &[Prices], q: &super::Patch, projected: i32) {
    let p = t.p;
    let candidate = q.draft(p);
    let delta = q.hi - q.lo - q.order.len();
    let map = |i: usize| {
        if i >= q.lo + q.order.len() {
            i + delta
        } else {
            i
        }
    };
    let mut total = p.score() as i32 - candidate.score() as i32;
    let lives = candidate.lives();
    for field in fields {
        total += field.gap;
        for (i, &(s, e, w)) in t.lives.iter().enumerate() {
            total += field.extra(p.tiers[i], s, e, w);
        }
        for (i, &(s, e, w)) in lives.iter().enumerate() {
            total -= field.extra(candidate.tiers[i], map(s), map(e), w);
        }
    }
    assert_eq!(projected, total, "price replay on [{},{})", q.lo, q.hi);
}
