//! Give each multiplication a window in the original instruction order.
//! The issued subsets determine which suppliers have had their last read.
//! This makes their free space part of the state without remembering the
//! individual dates of earlier products.
use super::{
    choices, first, fits, live, put, sums, z, End, Key, Layer, Link, Pair, Schedule, Stock,
};

// Here each output needs just eight four-bit term counts. Bits 32..47
// identify issued products, 48..53 encode a high final slot as in the
// fixed-date search, and the rest hold the total number of live terms.
impl Key {
    fn visible(self) -> Self {
        Self(self.0.map(|q| q & (u32::MAX as u64 | 63 << 48)))
    }
    fn issued(self, axis: usize) -> u16 {
        (self.0[axis] >> 32) as u16
    }
    fn count(self, axis: usize) -> usize {
        (self.0[axis] >> 54) as usize
    }
    fn done(self, axis: usize) -> bool {
        self.issued(axis) == u16::MAX && self.count(axis) == 1
    }
    fn issue(mut self, axis: usize, k: usize) -> Self {
        self.0[axis] |= 1 << (32 + k);
        self.0[axis] += 1 << 54;
        self
    }
    fn sum(mut self, axis: usize, terms: u64) -> Self {
        let issued = self.issued(axis) as u64;
        let count = self.count(axis) as u64;
        self.0[axis] = terms | issued << 32 | (count - 1) << 54;
        self
    }
    fn premium(self, exit: End) -> u32 {
        for k in 0..2 {
            if self.done(k) {
                return (exit.except(self.visible().final_tier(k)) - 1) as u32;
            }
        }
        (exit.one + exit.two - 2) as u32
    }
}

#[derive(Default, Clone, Copy)]
struct Gap {
    open: [u16; 2],
    due: [u16; 2],
    active: u64,
    room: Stock,
    free: u64,
    end: End,
    changed: bool,
}
impl Gap {
    fn pack(room: &Stock, tiers: usize) -> u64 {
        (1..=tiers).fold(0, |v, z| v | (room[z].min(7) as u64) << (4 * (z - 1)))
    }
}

struct Carrier {
    value: usize,
    tier: usize,
    users: u32,
    first: usize,
    last: usize,
}

struct Dates {
    gaps: Vec<Gap>,
    supplies: Vec<Carrier>,
    first: usize,
    tiers: usize,
}

impl Dates {
    fn new(model: &Pair, distance: usize) -> Self {
        let n = model.room.len();
        let tiers = model.limits.tiers;
        let src = model.src;
        let p = src.index.p;
        let mut gaps = model
            .room
            .iter()
            .map(|&room| Gap {
                room,
                ..Gap::default()
            })
            .collect::<Vec<_>>();
        let mut supplies = Vec::<Carrier>::new();
        let mut first = n;
        let mut end = [0; 2];
        for (i, products) in model.product.iter().enumerate() {
            for (j, &t) in products.iter().enumerate() {
                let op = model.product_op(t);
                let lo = t
                    .saturating_sub(distance)
                    .max(1)
                    .max(src.lives[op.a].0)
                    .max(src.lives[op.b].0);
                let hi = (t + distance).min(n - 1);
                first = first.min(lo);
                end[i] = end[i].max(lo);
                gaps[lo].changed = true;
                for g in &mut gaps[lo..=hi] {
                    g.open[i] |= 1 << j;
                }
                gaps[hi].due[i] |= 1 << j;
                for r in [op.a, op.b] {
                    let bit = 1 << (16 * i + j);
                    if let Some(q) = supplies.iter_mut().find(|q| q.value == r) {
                        q.users |= bit;
                        q.first = q.first.max(lo);
                        q.last = q.last.max(hi);
                    } else {
                        supplies.push(Carrier {
                            value: r,
                            tier: p.tiers[r],
                            users: bit,
                            first: lo,
                            last: hi,
                        });
                    }
                }
            }
        }

        // Release just the suffix that might actually move. A supplier
        // shared by both outputs can die only after its last chosen use
        // on both sides and its last read in the fixed instructions.
        for (id, r) in supplies.iter().enumerate() {
            let (a, b, _) = src.lives[r.value];
            let outside = src.uses[r.value]
                .iter()
                .rev()
                .copied()
                .find(|t| model.product.iter().all(|u| u.binary_search(t).is_err()))
                .unwrap_or(a);
            let start = outside.max(r.first);
            if start > r.last {
                continue;
            }
            for g in &mut gaps[start..b] {
                g.room[r.tier] += 1;
            }
            gaps[start].changed = true;
            for g in &mut gaps[start..=r.last] {
                g.active |= 1 << id;
            }
        }
        let mut possible = [u8::MAX; 32];
        for t in (first..n).rev() {
            let (earlier, rest) = gaps.split_at_mut(t);
            let g = &mut rest[0];
            g.free = Gap::pack(&g.room, tiers);
            if t >= end[0].min(end[1]) {
                for (value, &free) in possible.iter_mut().zip(&g.room) {
                    *value = (*value).min(free);
                }
                g.end = End::from(&possible, tiers)
            }
            // A delayed input can compete with a permanent high slot.
            // It can also make a change above the seven-term capacity
            // limit visible again after subtracting the pending uses.
            if g.active != 0 {
                let prev = &earlier[t - 1].room;
                let hidden = (1..=tiers).any(|z| {
                    g.room[z] != prev[z]
                        && g.room[z].min(prev[z]) >= 7
                        && supplies
                            .iter()
                            .enumerate()
                            .any(|(i, r)| r.tier == z && g.active & (1 << i) != 0)
                });
                g.changed |= hidden || g.room[tiers + 1..] != prev[tiers + 1..];
            }
        }
        Self {
            gaps,
            supplies,
            first,
            tiers,
        }
    }

    fn room(&self, g: &Gap, key: Key) -> Option<(u64, End)> {
        let mut bits = g.active;
        if bits == 0 {
            return Some((g.free, g.end));
        }
        let seen = key.issued(0) as u32 | ((key.issued(1) as u32) << 16);
        let mut available = g.room;
        while bits != 0 {
            let r = &self.supplies[bits.trailing_zeros() as usize];
            bits &= bits - 1;
            if r.users & !seen != 0 {
                available[r.tier] = available[r.tier].checked_sub(1)?;
            }
        }
        let mut end = g.end;
        for i in 0..2 {
            if key.done(i) {
                let z = key.visible().final_tier(i);
                if z > self.tiers {
                    available[z] = available[z].checked_sub(1)?;
                }
            }
        }
        if end.high < 32 && available[end.high] == 0 {
            end.high = 32
        }
        Some((Gap::pack(&available, self.tiers), end))
    }
}

impl Pair<'_, '_> {
    pub(super) fn retime<const TRACE: bool>(&self, distance: usize) -> Schedule {
        let dates = Dates::new(self, distance);
        let exit = dates.gaps.last().unwrap().end;
        let mut best = Schedule {
            cost: self.budget,
            ..Schedule::default()
        };
        let mut links = vec![(0, Link::default())];
        let mut ending = None;
        let mut from = 0;
        // Every product and addition advances by one operation. Iterate
        // in that order to permit any interleaving within a single gap.
        let mut layers = vec![Layer::default(); 63];
        layers[0].insert(Key([0, 0]), (0, 0));
        for t in dates.first..dates.gaps.len() {
            let g = &dates.gaps[t];
            let prev = &dates.gaps[t - 1];
            if !g.changed && g.due == [0, 0] && g.free == prev.free && g.end == prev.end {
                continue;
            }
            let gain = g.changed || !fits(g.free, prev.free) || g.end != prev.end;
            let mut count = 0;
            for progress in 0..62 {
                if layers[progress].is_empty() {
                    continue;
                }
                let (left, right) = layers.split_at_mut(progress + 1);
                let src = &mut left[progress];
                let dst = &mut right[0];
                src.retain(|&key, _| {
                    dates
                        .room(g, key)
                        .is_some_and(|(free, _)| fits(key.visible().load(), free))
                });
                count += src.len();
                if !gain {
                    continue;
                }
                let need = (61 - progress) as u32;
                for (&key, &(c, tail)) in src.iter() {
                    let view = key.visible();
                    let (free, last) = dates.room(g, key).unwrap();
                    for i in 0..2 {
                        let j = 1 - i;
                        let n = key.count(i);
                        if n < self.limits.width && n + key.count(j) < 7 {
                            let mut todo = g.open[i] & !key.issued(i);
                            let floor = c + need + key.premium(exit);
                            while todo != 0 && floor + 1 < best.cost {
                                let rank = todo.trailing_zeros() as usize;
                                todo &= todo - 1;
                                let advanced = key.issue(i, rank);
                                let post = dates.room(g, advanced).unwrap().0;
                                let mut slots = choices(view.load(), post);
                                while slots != 0 {
                                    let bit = first(slots);
                                    slots ^= bit;
                                    let level = z(bit);
                                    if floor + level as u32 >= best.cost {
                                        break;
                                    }
                                    let mut next = advanced;
                                    next.0[i] += bit >> 3;
                                    put::<TRACE>(
                                        self.limits.seed,
                                        dst,
                                        &mut links,
                                        next,
                                        c + level as u32,
                                        i,
                                        Link {
                                            time: t,
                                            x: 0,
                                            y: rank,
                                            z: level,
                                            tail,
                                        },
                                    );
                                }
                            }
                        }
                        if n < 2 {
                            continue;
                        }
                        let complete = key.issued(i) == u16::MAX && n == 2;
                        if complete && key.done(j) {
                            let level = last.except(view.final_tier(j));
                            let cost = c + level as u32;
                            let tie = (t, i, key, level);
                            if level < 32
                                && (cost < best.cost
                                    || TRACE
                                        && cost == best.cost
                                        && ending.is_some_and(|x| tie < x))
                            {
                                best.cost = cost;
                                ending = Some(tie);
                                if TRACE {
                                    let q = view.term(i);
                                    let x = first(live(q));
                                    let y = first(live(q - (x >> 3)));
                                    from = links.len();
                                    links.push((
                                        i,
                                        Link {
                                            time: t,
                                            x: z(x),
                                            y: z(y),
                                            z: level,
                                            tail,
                                        },
                                    ));
                                }
                            }
                            continue;
                        }
                        let premium = if complete {
                            exit.one as u32 - 1
                        } else {
                            key.premium(exit)
                        };
                        let bound = c + need + premium;
                        if bound + 1 >= best.cost {
                            continue;
                        }
                        sums(
                            view,
                            i,
                            free,
                            complete.then_some(last),
                            best.cost - bound,
                            |x, y, state, level| {
                                let next = key.sum(i, state);
                                put::<TRACE>(
                                    self.limits.seed,
                                    dst,
                                    &mut links,
                                    next,
                                    c + level as u32,
                                    i,
                                    Link {
                                        time: t,
                                        x,
                                        y,
                                        z: level,
                                        tail,
                                    },
                                )
                            },
                        );
                    }
                }
            }
            if g.due != [0, 0] {
                for layer in &mut layers {
                    layer.retain(|&key, _| (0..2).all(|i| key.issued(i) & g.due[i] == g.due[i]))
                }
            }
            best.peak = best.peak.max(count);
            best.states += count;
            if count == 0 {
                break;
            }
            if self.limits.cap > 0 && count > self.limits.cap {
                best.clip = true;
                break;
            }
        }
        while from != 0 {
            let action = links[from];
            from = action.1.tail;
            best.actions.push(action);
        }
        best.actions.reverse();
        best
    }
}

#[cfg(test)]
mod tests;
