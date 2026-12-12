//! Expose a neighboring copy as a second clock. It may be delayed past
//! the packet without changing any other event. If its entire lifetime
//! fits in the packet window, the optional broader mode can reassign its
//! tier or feed every consumer directly from the source.
use super::*;

pub(super) const BYPASS: u8 = K as u8;
const RETIRED: u8 = BYPASS + 1;

#[derive(Clone, Copy)]
pub(super) struct Peer {
    pub index: usize,
    source: usize,
    from: u8,
    to: u8,
    born: usize,
    release: usize,
    first: usize,
    end: usize,
    reads: i32,
    flexible: bool,
    lower: i32,
}

impl Peer {
    pub fn all(t: &Trace<'_>, ix: &Index, spec: Pair, p: &Params) -> Vec<Option<Self>> {
        if p.peer == 0 && p.loans == 0 {
            return vec![None];
        }
        let start = spec.mul[0].saturating_sub(p.window);
        let stop = (spec.add + 1 + p.window).min(spec.user);
        let mut list = vec![];
        for i in start..stop {
            let v = N + i;
            let source = t.p.ops[i].a;
            if t.p.ops[i].code != Code::Copy
                || t.tags[v] >> 31 == 0
                || p.peer != 0 && i + 1 != p.peer
            {
                continue;
            }
            let role = (t.tags[v] & 511) as usize;
            if spec
                .k
                .iter()
                .any(|&k| role == (spec.label & !15) + k || role == 256 + 16 * k + spec.label % 16)
            {
                continue;
            }
            let from = t.p.tiers[source] as u8;
            let to = t.p.tiers[v] as u8;
            if p.peer == 0 && to as usize > p.tier {
                continue;
            }
            let born = t.live[source].0;
            let release = ix.reads[source]
                .iter()
                .rev()
                .copied()
                .find(|&at| at != i)
                .map_or(born, |at| at + 1);
            let first = ix.reads[v][0];
            let end = t.live[v].1;
            let reads = t.live[v].2 as i32;
            let flexible = p.linked && end <= stop && reads <= 3;
            let old = from as i32 + reads * to as i32;
            let lower = if flexible {
                (reads * from as i32).min(from as i32 + reads)
            } else {
                old
            };
            let peer = Self {
                index: i,
                source,
                from,
                to,
                born,
                release,
                first,
                end,
                reads,
                flexible,
                lower,
            };
            let priority = (from != 2 * to || reads != 2, i.abs_diff(spec.add), i);
            list.push((priority, Some(peer)));
        }
        list.sort_unstable_by_key(|x| x.0);
        list.into_iter()
            .take(p.loans.max(1))
            .map(|(_, x)| x)
            .collect()
    }
    pub fn credit(self) -> i32 {
        self.from as i32 + self.reads * self.to as i32 - self.lower
    }
    pub fn original(self, room: &mut Room, at: usize) {
        if self.release <= at && at <= self.index {
            room.add(self.from as usize)
        }
        if self.index < at && at < self.end {
            room.add(self.to as usize)
        }
    }
    pub fn eligible(self, at: usize) -> bool {
        self.born <= at && at <= self.first
    }
    pub fn birth(self, d: &Cut, base: Candidate, next: &mut Row, cap: i32) {
        let mut slots = d.room.raw.one;
        if !self.flexible {
            slots &= 1 << self.to
        }
        while slots != 0 {
            let z = slots.trailing_zeros() as u8;
            slots &= slots - 1;
            let mut item = base;
            item.cost += self.from as i32 + self.reads * z as i32 - self.lower;
            item.prev.op = Action::Transfer;
            item.prev.tier = z;
            item.key.peer = z;
            next.push(d, item, cap)
        }
        if self.flexible {
            let mut item = base;
            item.cost += self.reads * self.from as i32 - self.lower;
            item.prev.op = Action::Transfer;
            item.prev.tier = BYPASS;
            item.key.peer = BYPASS;
            next.push(d, item, cap)
        }
    }
    pub fn install(self, p: &Program, patch: &mut Patch, at: usize, tier: u8) -> Value {
        patch.delete(self.index);
        let id = if tier == BYPASS {
            self.source
        } else {
            patch.insert(at, self.source, tier as usize)
        };
        for (i, act) in p
            .ops
            .iter()
            .enumerate()
            .skip(self.first)
            .take(self.end - self.first)
        {
            if act.a == N + self.index {
                patch.read(i, 0, id)
            }
            if act.b == N + self.index {
                patch.read(i, 1, id)
            }
        }
        json!([
            "peer",
            self.index,
            at,
            self.from,
            self.to,
            if tier == BYPASS { 0 } else { tier }
        ])
    }
    pub fn guard(self, at: usize) -> Hold {
        Hold {
            required: at > self.first,
            retired: at >= self.end,
            source: if self.release <= at { self.from } else { 0 },
        }
    }
}

#[derive(Clone, Copy, Default)]
pub(super) struct Hold {
    required: bool,
    retired: bool,
    source: u8,
}
impl Hold {
    pub fn reserve(self, room: &mut Room, status: &mut u8) -> bool {
        if *status == 0 && self.required {
            return false;
        }
        if self.retired {
            *status = RETIRED
        }
        match *status {
            RETIRED => true,
            0 | BYPASS => room.take(self.source),
            z => room.take(z),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn passing_the_first_use_requires_a_transfer_or_direct_reads() {
        let mut empty = Room::default();
        let h = Hold {
            source: 4,
            required: true,
            retired: false,
        };
        let mut pending = 0;
        assert!(!h.reserve(&mut empty, &mut pending));
        let mut direct = BYPASS;
        assert!(!h.reserve(&mut empty, &mut direct));
        empty.add(4);
        assert!(h.reserve(&mut empty, &mut direct));
        assert_eq!(empty.raw.one, 0);
        let mut moved = 2;
        empty.add(2);
        assert!(h.reserve(&mut empty, &mut moved));
        assert_eq!(empty.raw.one, 0);
        assert!(Hold { retired: true, ..h }.reserve(&mut empty, &mut direct));
        assert_eq!(direct, RETIRED);
    }
}
