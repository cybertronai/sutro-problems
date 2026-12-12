//! An old term may leave the interval, taking the place of an existing
//! exported result. Its former consumer gets a same-output replacement
//! from the packet inventory. Swap the two emitted SSA names so later
//! operations and final outputs keep their old bindings and tiers.
use super::{random, Code, Config, Edit, Index, Piece, N};
use std::cmp::Reverse;

#[derive(Clone, Copy, Default)]
pub(super) struct Exchange {
    pub promote: usize,
    pub replace: usize,
}
impl Exchange {
    pub fn enabled(self) -> bool {
        self.promote != 0
    }
    pub fn born(self, id: usize) -> usize {
        if id == self.promote {
            self.replace
        } else if id == self.replace {
            self.promote
        } else {
            id
        }
    }
    pub fn install(self, t: &Index<'_>, pieces: &mut [Piece], cut: &[usize]) -> Option<()> {
        for id in [self.promote, self.replace] {
            let issuer = cut.partition_point(|&x| N + x <= id) - 1;
            let name = self.born(id);
            let z = t.p.tiers[name];
            let piece = &mut pieces[issuer];
            let at = id - N;
            let pos = at - piece.lo;
            let (_, old) = piece.fixed.iter_mut().find(|(i, _)| *i == pos)?;
            piece.out[*old] -= 1;
            piece.out[z] += 1;
            *old = z;
            piece.bound |= 1u64 << pos;
            piece.base.tiers[pos] = z as u8;
            piece.exchange = Some((at, name - N, piece.edit.op(t.p.ops[at])));
        }
        Some(())
    }
}

pub(super) fn choices(t: &Index<'_>, cut: &[usize], c: &Config) -> Vec<Edit> {
    let lo = cut[0];
    let end = *cut.last().unwrap();
    let edits = super::delete::choices(t, lo, end, c);
    let cfg = c.chunks;
    if cfg.exits == 0 {
        return edits;
    }
    let mut list = vec![];
    for edit in edits {
        let mut terms = vec![];
        for (group, bounds) in cut.windows(2).enumerate() {
            for i in bounds[0]..bounds[1] {
                let id = N + i;
                let code = t.p.ops[i].code;
                if code == Code::Copy {
                    continue;
                }
                let (_, last, w) = edit.life(t, id);
                if w != 1 {
                    continue;
                }
                if last <= bounds[1] && cfg.local & (if code == Code::Mul { 1 } else { 2 }) == 0 {
                    continue;
                }
                terms.push((t.tags[id] >> 16, last > end, id, group));
            }
        }
        terms.sort_unstable();
        let mut cases = vec![];
        for group in terms.chunk_by(|a, b| a.0 == b.0) {
            let middle = group.partition_point(|term| !term.1);
            let (inner, outer) = group.split_at(middle);
            for &(_, _, a, h) in inner {
                if outer.len() == 1 && t.p.ops[a - N].code == Code::Mul {
                    continue;
                }
                for &(_, _, b, k) in outer {
                    if h == k {
                        continue;
                    }
                    // Prefer deferring the start of an expensive exterior
                    // lifetime, or randomize all priorities on request.
                    let effect =
                        (a as i32 - b as i32) * (t.p.tiers[b] as i32 - t.p.tiers[a] as i32);
                    let value = if cfg.enabled(256) { 0 } else { effect };
                    let key = random(c.stream.seed as u64 ^ ((a as u64) << 16) ^ b as u64);
                    cases.push((Reverse(value), key, a, b));
                }
            }
        }
        cases.sort_unstable();
        for (_, _, promote, replace) in cases.into_iter().take(cfg.exits) {
            let mut selected = edit;
            selected.exit = Exchange { promote, replace };
            list.push(selected);
        }
        if cfg.enabled(128) {
            list.push(edit);
        }
    }
    list
}
