//! Split a raw input's reader list across its predecessor and a captured
//! copy. Before the copy is written all selected consumers use the
//! predecessor. Afterwards they use the copy until the last such read.
use super::{Edits, Event, Problem, Read, Removal, Source, N};
use sutro16::{Code, Op};

#[derive(Clone, Copy, Default)]
pub(super) struct Capture {
    pub users: u64,
    pub price: i32,
    pub parent: usize,
    first: usize,
    last: usize,
    tiers: u32,
    low: i32,
    pub fixed: usize,
    pub adjustment: i32,
    force: bool,
    pub forward: bool,
    pub last_user: usize,
    child_deadline: usize,
    old_tier: i32,
}
pub(super) const DONE: u8 = 31;
impl Capture {
    pub fn new(
        p: &Problem,
        source: &[Source],
        remove: Option<Removal>,
        reach: usize,
        ignore: usize,
    ) -> Self {
        let Some(r) = remove.filter(|r| r.capture > 0) else {
            return Self::default();
        };
        let u = r.parent;
        let first = N + p.groups.lives[u].0;
        let v = r.copy;
        let old_tier = p.trace.p.tiers[if r.trigger.is_some() { u } else { v }];
        let mut users = 0;
        for (i, s) in source.iter().enumerate() {
            let op = p.trace.p.ops[s.op - N];
            let has = |id| op.a == id || op.b == id;
            if r.source(s.op, op).is_some() || r.redirect && has(u) && s.op.abs_diff(v) <= reach {
                users |= 1u64 << i;
            }
        }
        let mut fixed = 0;
        let mut adjustment = 0;
        let mut deadline = v + reach + 1;
        let mut last_user = 0;
        if r.external {
            for id in Self::outside(p, source, r) {
                if id == ignore {
                    continue;
                }
                let actual = r.source(id, p.trace.p.ops[id - N]).unwrap();
                adjustment += p.trace.p.tiers[actual] as i32 - old_tier as i32;
                if !r.forward {
                    deadline = deadline.min(id);
                }
                last_user = last_user.max(id);
                fixed += 1;
            }
        }
        let price = p.trace.p.tiers[u] as i32;
        // The ideal quote ignores availability and assumes the cheapest
        // possible captured tier for every reader. Consolidate the
        // remainder of that charge once the capture tier is known.
        let tiers = ((1u32 << (r.capture + 1)) - 2) | (1 << old_tier);
        Self {
            users,
            price,
            parent: u,
            first: first.max(v.saturating_sub(reach)),
            last: deadline,
            fixed,
            adjustment,
            force: fixed > 0 && !r.forward,
            forward: r.forward,
            last_user,
            child_deadline: 0,
            old_tier: old_tier as i32,
            tiers,
            low: price.min(tiers.trailing_zeros() as i32),
        }
    }
    /// Readers outside the selected reductions keep their times and
    /// use the capture. In forward mode they read the active source
    /// at their original cut. Otherwise the first is a deadline. The last can be
    /// the point at which the captured slot becomes free.
    pub fn outside<'a>(
        p: &'a Problem,
        source: &'a [Source],
        r: Removal,
    ) -> impl Iterator<Item = usize> + 'a {
        let label = p.groups.tags[r.parent] as usize & 511;
        p.trace.uses(label).filter_map(move |(v, _, _)| {
            let op = p.trace.p.ops[v - N];
            (r.source(v, op).is_some() && source.binary_search_by_key(&v, |s| s.op).is_err())
                .then_some(v)
        })
    }
    pub fn charge(self, tier: u8) -> i32 {
        self.price
            + if self.forward {
                0
            } else {
                self.fixed as i32 * (tier as i32 - self.old_tier)
            }
    }
    pub fn options(self, e: &Event, left: u64) -> u32 {
        let at = e.v + usize::from(e.after);
        if (self.force
            || self.forward && e.v < self.last_user.max(self.child_deadline)
            || left & self.users != 0)
            && (self.first..=self.last).contains(&at)
        {
            self.tiers
        } else {
            0
        }
    }
    pub fn discount(self, bit: u64) -> i32 {
        if bit & self.users != 0 {
            self.low - self.price
        } else {
            0
        }
    }
    pub fn surcharge(self, bit: u64, tier: u8) -> i32 {
        if tier != 0 && bit & self.users != 0 {
            tier as i32 - self.price
        } else {
            0
        }
    }
    pub fn lower(self, left: u64, tier: u8) -> i32 {
        let k = (left & self.users).count_ones() as i32;
        if tier == 0 && self.force {
            let z = self.tiers.trailing_zeros() as u8;
            self.charge(z) + k * (z as i32 - self.low)
        } else if tier == 0 {
            self.price.min(k * (self.price - self.low))
        } else {
            k * (tier as i32 - self.low)
        }
    }
    pub fn assign(self, mut read: Read, tier: u8, site: usize) -> Read {
        if tier != 0 && read.bit & self.users != 0 {
            assert_ne!(site, usize::MAX);
            let fee = self.surcharge(read.bit, tier);
            if read.op.a == self.parent {
                read.op.a = site;
                read.fee[0] += fee;
            } else {
                assert_eq!(read.op.b, self.parent);
                read.op.b = site;
                read.fee[1] += fee;
            }
        }
        read
    }
    pub fn insert(self, edits: &mut Edits, e: &Event, z: u8) -> usize {
        let op = Op {
            code: Code::Copy,
            a: self.parent,
            b: self.parent,
        };
        if e.after {
            let v = edits.q.tiers.len() + edits.inserted.len();
            edits.inserted.push((e.v + 1, op, z as usize));
            v
        } else {
            edits.drop[e.v] = false;
            edits.q.ops[e.v - N] = op;
            edits.q.tiers[e.v] = z as usize;
            e.v
        }
    }
}

/// Two independent input copies. Each byte of a state records either
/// an unused link, its residence tier, or a finished mandatory copy.
#[derive(Clone, Copy)]
pub(super) struct Decisions {
    pub copies: [Capture; 2],
    pub fork: bool,
    pub siblings: bool,
}
pub(super) fn level(word: u16, i: usize) -> u8 {
    (word >> (i * 8)) as u8
}
pub(super) fn active(word: u16) -> u8 {
    u8::from(word & 255 != 0) | u8::from(word > 255) << 1
}
impl Decisions {
    /// A fork is a linked pair of captures, the second sourced from the first.
    /// Old readers of the second may read the original predecessor until both
    /// captures have happened. The internal copy is an event, never a fence.
    pub fn new(p: &Problem, source: &[Source], remove: [Option<Removal>; 2], reach: usize) -> Self {
        let child = match remove {
            [Some(a), Some(b)] if a.copy == b.parent => b.copy,
            _ => 0,
        };
        let siblings = matches!(remove,[Some(a),Some(b)] if a.parent==b.parent);
        // An internal edge in the original DAG disappears regardless
        // of which direction we choose for the new pair.
        let mut captures: [Capture; 2] = std::array::from_fn(|i| {
            Capture::new(
                p,
                source,
                remove[i],
                reach,
                remove[1 - i].map_or(0, |r| r.copy),
            )
        });
        if siblings {
            // A nearby old user of the predecessor is eligible for at
            // most one switch, even when both timing neighborhoods overlap.
            captures[1].users &= !captures[0].users;
        }
        if child != 0 {
            if remove[0].is_some_and(|r| r.rewire) {
                captures[0].child_deadline = captures[1].last_user;
            }
            captures[0].users |= captures[1].users;
            captures[0].force |= captures[1].force;
            captures[1].first = child.saturating_sub(reach).max(N);
        }
        Self {
            copies: captures,
            fork: child != 0,
            siblings,
        }
    }

    /// The current tier and defining operation for a reader outside the
    /// active outputs. A linked capture can have three successive sources.
    pub fn outside(&self, i: usize, word: u16, sites: [usize; 2]) -> (usize, i32) {
        let first = if self.fork { 0 } else { i };
        let j = if level(word, i) != 0 { i } else { first };
        let z = level(word, j);
        let (source, price) = if z == 0 {
            (self.copies[j].parent, self.copies[j].price)
        } else {
            (sites[j], z as i32)
        };
        (source, price - self.copies[i].old_tier)
    }
    pub fn read_cost(&self, flags: u8, target: u16) -> i32 {
        let mut delta = 0;
        for i in 0..2 {
            if flags & (1 << i) != 0 {
                delta += self.outside(i, target, [0; 2]).1;
            }
        }
        delta
    }
    pub fn flags(&self, f: impl Fn(Capture) -> bool) -> u8 {
        u8::from(f(self.copies[0])) | u8::from(f(self.copies[1])) << 1
    }
    pub fn remaining(&self, v: usize, users: u64) -> (u64, u8) {
        if self.siblings && v == self.copies[0].parent {
            return (users & !self.copies[0].users & !self.copies[1].users, 3);
        }
        if self.fork {
            if v == self.copies[1].parent {
                return (0, 0);
            }
            // The first capture retires the original input. Readers fixed
            // on either branch require it until that point.
            if v == self.copies[0].parent {
                return (users & !self.copies[0].users, 3);
            }
        }
        for (i, c) in self.copies.iter().enumerate() {
            if c.tiers != 0 && v == c.parent {
                return (users & !c.users, 1 << i);
            }
        }
        (users, 0)
    }
    pub fn discount(&self, bit: u64) -> i32 {
        if self.fork {
            return self.copies[0].discount(bit);
        }
        self.copies.iter().map(|c| c.discount(bit)).sum()
    }
    fn supplier(&self, bit: u64, target: u16) -> usize {
        usize::from(self.copies[1].users & bit != 0 && level(target, 1) != 0)
    }
    pub fn surcharge(&self, bit: u64, target: u16) -> i32 {
        if self.fork {
            return self.copies[0].surcharge(bit, level(target, self.supplier(bit, target)));
        }

        self.copies
            .iter()
            .enumerate()
            .map(|(i, c)| c.surcharge(bit, level(target, i)))
            .sum()
    }
    pub fn lower(&self, left: u64, target: u16) -> i32 {
        if self.fork {
            let [a, b] = self.copies;
            let x = level(target, 0);
            let y = level(target, 1);
            // Tier one is an optimistic choice while a capture is pending.
            let mut floor = 0;
            if a.force && x == 0 {
                floor += a.charge(1);
            }
            if b.force && y == 0 {
                floor += b.charge(1) + x.max(1) as i32 - b.price;
            }
            return floor
                + (x.saturating_sub(1) as i32) * (left & a.users & !b.users).count_ones() as i32
                + (y.saturating_sub(1) as i32) * (left & b.users).count_ones() as i32;
        }

        self.copies
            .iter()
            .enumerate()
            .map(|(i, c)| c.lower(left, level(target, i)))
            .sum()
    }
    pub fn charge(&self, create: u16, current: u16) -> i32 {
        let i = usize::from(create > 255);
        let mut fee = self.copies[i].charge(level(create, i));
        if self.fork && i == 1 {
            fee += level(current, 0) as i32 - self.copies[i].price;
        }
        fee
    }
    pub fn assign(&self, mut read: Read, target: u16, sites: [usize; 2]) -> Read {
        if self.fork {
            let i = self.supplier(read.bit, target);
            return self.copies[0].assign(read, level(target, i), sites[i]);
        }

        for (i, c) in self.copies.iter().enumerate() {
            read = c.assign(read, level(target, i), sites[i]);
        }
        read
    }
    pub fn advance(
        &self,
        current: u16,
        create: u16,
        left: u64,
        required: u8,
        external: u8,
    ) -> Option<u16> {
        let mut next = current | create;
        if self.fork && level(create, 1) != 0 && matches!(level(current, 0), 0 | DONE) {
            return None;
        }
        if active(next) & required != required {
            return None;
        }
        for (i, c) in self.copies.iter().enumerate() {
            let mut waiting = left & c.users;
            let mut fixed = external & (1 << i) != 0;
            if self.fork && i == 0 {
                if level(next, 1) == 0 {
                    fixed |= external & 2 != 0;
                } else {
                    waiting &= !self.copies[1].users;
                }
            }
            if level(next, i) != 0 && waiting == 0 && !fixed {
                next &= !(255u16 << (i * 8));
                if c.force {
                    next |= (DONE as u16) << (i * 8);
                }
            }
        }
        Some(next)
    }
}
