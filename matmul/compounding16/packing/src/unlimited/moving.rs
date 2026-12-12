//! Price alternative product dates and unrestricted input copies together.
//! The forward pass only needs one path to an endpoint. Its lower bounds
//! and transition indices are reused in the exact backward search.
use super::{first, layer::Origins, low, Epoch, Layer, Rents, Singles, INF, N};
use std::collections::BTreeMap;

const NONE: usize = usize::MAX;
const TAKE: u32 = 1 << 31;

#[derive(Clone, Copy, Debug)]
pub struct Offer {
    pub at: usize,
    pub user: usize,
    pub slot: usize,
    // Subtracted when this date is chosen.
    pub credit: i64,
}

#[derive(Clone, Debug, Default)]
pub struct Variable {
    pub cost: i64,
    pub choices: [u8; 16],
    pub clipped: bool,
    pub states: u64,
    pub peak: usize,
    pub labels: u64,
}

// For each prefix, label the set of users already served and an upper
// bound on its number of moved reads. At a charged event without a read,
// the only possible transition keeps that label. A mandatory last date
// cannot be skipped by a prefix that has yet to serve the user.
struct Label {
    users: u32,
    budget: usize,
    skip: usize,
    take: usize,
    reach: [i64; N],
    floor: i64,
}

impl Label {
    fn new(users: u32, budget: usize, initial: i64) -> Self {
        Self {
            users,
            budget,
            skip: NONE,
            take: NONE,
            reach: [initial; N],
            floor: initial,
        }
    }
    fn bound(&self, mask: u32, unit: i64) -> i64 {
        debug_assert_ne!(mask, 0);
        let mut least = INF;
        let mut hardest = -INF;
        let mut bits = mask;
        while bits != 0 {
            let fee = self.reach[low(bits)];
            hardest = hardest.max(fee);
            least = least.min(fee);
            bits &= bits - 1;
        }
        hardest.max(least + i64::from(mask.count_ones() - 1) * unit)
    }
}
struct Frame {
    rows: Vec<Label>,
    event: usize,
    request: Option<Offer>,
}

impl Rents {
    // Follow one carrier through every earlier event. If the read is
    // provided by a different path, that path has to pay its own rent
    // before the read, plus the read price. The other live branches
    // also need at least one separate paid copy each.
    fn transfer(
        &self,
        from: &Label,
        to: &mut Label,
        e: &Epoch,
        read: Option<Offer>,
        separate: i64,
    ) {
        let mut send = INF;
        for z in 1..=self.k {
            let tier = z as i64 * self.unit;
            let charge = read.map_or(0, |r| tier.min(separate) - r.credit);
            let f = from.reach[z] + e.before[z] + e.after[z] + charge;
            to.reach[z] = to.reach[z].min(f);
            to.floor = to.floor.min(f);
            send = send.min(f + tier);
        }
        for f in &mut to.reach[1..=self.k] {
            *f = (*f).min(send);
        }
    }

    /// Each user gets exactly one date, and each date belongs to one user.
    /// Slot numbers are local to the user. The original slot is identical
    /// for all users of one raw input. A cost equal to the ceiling means
    /// there was no strict improvement. A clipped result is inconclusive.
    pub fn moving(
        &self,
        offers: &[Offer],
        original: usize,
        radius: usize,
        ceiling: i64,
        limit: usize,
    ) -> Variable {
        assert!(!offers.is_empty() && original < 16 && radius <= 16);
        let mut last = [0; 16];
        let mut all = 0u32;
        let mut previous = 0;
        for e in offers {
            assert!(
                e.at > previous
                    && e.at % 2 == 0
                    && e.at < self.horizon
                    && e.slot < 16
                    && e.user < 16
            );
            previous = e.at;
            last[e.user] = e.at;
            all |= 1 << e.user;
        }
        let bounded = radius < all.count_ones() as usize;
        let budget = if bounded { radius } else { 0 };
        let mut report = Variable {
            cost: ceiling,
            ..Variable::default()
        };
        let mut frames = Vec::with_capacity(self.epochs.len() + offers.len());
        let initial = &self.epochs[0];
        let mut rows = Vec::with_capacity(budget + 1);
        for b in 0..=budget {
            let mut first = Label::new(0, b, INF);
            self.transfer(&Label::new(0, b, 0), &mut first, initial, None, INF);
            rows.push(first);
        }
        let blank = Epoch::default();
        let mut at = 1;
        let mut j = 0;
        // Bound the amount of storage even for atypical layouts with
        // all 16 users' date ranges overlapping.
        const LABEL_CAP: u64 = 3_000_000;
        while j < offers.len() {
            let scheduled = self.epochs.get(at).map_or(NONE, |e| e.at);
            let t = offers[j].at.min(scheduled);
            let event = if scheduled == t {
                at += 1;
                at - 1
            } else {
                NONE
            };
            let e = self.epochs.get(event).unwrap_or(&blank);
            let offer = if offers[j].at == t {
                j += 1;
                Some(offers[j - 1])
            } else {
                None
            };
            let separate = if offer.is_some() {
                (1..=self.k)
                    .map(|z| e.before[z] + z as i64 * self.unit)
                    .min()
                    .unwrap()
            } else {
                INF
            };
            let mut next = Vec::<Label>::with_capacity(rows.len());
            if let Some(q) = offer {
                let bit = 1 << q.user;
                let changed = usize::from(bounded && q.slot != original);
                let mut lookup = BTreeMap::new();
                for row in &mut rows {
                    for take in [false, true] {
                        if take && (row.users & bit != 0 || row.budget + changed > budget) {
                            continue;
                        }
                        if !take && row.users & bit == 0 && t == last[q.user] {
                            continue;
                        }
                        let users = if take { row.users | bit } else { row.users };
                        let count = row.budget + if take { changed } else { 0 };
                        let dest = *lookup.entry((users, count)).or_insert_with(|| {
                            next.push(Label::new(users, count, INF));
                            next.len() - 1
                        });
                        if take {
                            row.take = dest;
                        } else {
                            row.skip = dest;
                        }
                        self.transfer(
                            row,
                            &mut next[dest],
                            e,
                            if take { offer } else { None },
                            separate,
                        );
                    }
                }
            } else {
                for (idx, row) in rows.iter_mut().enumerate() {
                    row.skip = idx;
                    let mut dest = Label::new(row.users, row.budget, INF);
                    self.transfer(row, &mut dest, e, None, separate);
                    next.push(dest);
                }
            }
            report.labels += rows.len() as u64;
            if report.labels > LABEL_CAP {
                report.clipped = true;
                return report;
            }
            frames.push(Frame {
                rows,
                event,
                request: offer,
            });
            rows = next;
        }
        type Entry = (u32, i64, u64);
        let mut after = vec![Vec::<Entry>::new(); rows.len()];
        for (idx, label) in rows.iter().enumerate() {
            if label.users == all && label.budget == budget {
                after[idx].push((0, 0, 0));
            }
        }
        let mut before: Vec<Vec<Entry>> = Vec::new();
        let mut candidates = Origins::start();
        for frame in frames.into_iter().rev() {
            let e = self.epochs.get(frame.event).unwrap_or(&blank);
            let mut rate = [0; N];
            let mut tokens = e.charged;
            while tokens != 0 {
                let z = low(tokens);
                rate[z] = e.before[z] + e.after[z];
                tokens &= tokens - 1;
            }
            let paid = |mut mask: u32, mut fee: i64| {
                mask &= e.charged;
                while mask != 0 {
                    fee += rate[low(mask)];
                    mask &= mask - 1;
                }
                fee
            };
            let mut size = 0;
            if before.len() < frame.rows.len() {
                before.resize_with(frame.rows.len(), Vec::new);
            }
            for (idx, row) in frame.rows.iter().enumerate() {
                let out = &mut before[idx];
                out.clear();
                let same = after.get(row.skip).map_or(&[][..], |s| s.as_slice());
                let take = after.get(row.take).map_or(&[][..], |s| s.as_slice());
                if same.is_empty() && take.is_empty() {
                    continue;
                }
                if same.first().is_some_and(|s| s.0 == 0) {
                    debug_assert_eq!(same.len(), 1);
                    debug_assert!(take.is_empty());
                    out.push((0, 0, 0));
                    size += 1;
                    continue;
                }
                candidates.clear();
                let mut scratch = Singles::new();
                for (i, &(mask, fee, _)) in same.iter().enumerate() {
                    let due = paid(mask, fee);
                    if due + row.floor >= ceiling {
                        continue;
                    }
                    self.close(
                        mask,
                        due,
                        e.charged,
                        false,
                        i as u32,
                        &mut candidates,
                        &mut scratch,
                    );
                }
                scratch.flush(e.charged, self.unit, &mut candidates);
                if !take.is_empty() {
                    let mut scratch = Singles::new();
                    let q = frame.request.unwrap();
                    for (i, &(mask, fee, _)) in take.iter().enumerate() {
                        let due = paid(mask, fee) - q.credit;
                        let source = i as u32 | TAKE;
                        if mask != 0 {
                            let cost = due + low(mask) as i64 * self.unit;
                            if cost + row.floor < ceiling {
                                self.close(
                                    mask,
                                    cost,
                                    self.full,
                                    true,
                                    source,
                                    &mut candidates,
                                    &mut scratch,
                                );
                            }
                        }
                        let mut available = self.full & first(mask).wrapping_sub(1);
                        let floor = row.floor + i64::from(mask.count_ones()) * self.unit;
                        while available != 0 {
                            let z = low(available);
                            let price = due + z as i64 * self.unit;
                            if price + floor >= ceiling {
                                break;
                            }
                            let cost = price + e.before[z];
                            if cost + row.reach[z].max(floor) < ceiling {
                                self.close(
                                    mask | 1 << z,
                                    cost,
                                    self.full,
                                    true,
                                    source,
                                    &mut candidates,
                                    &mut scratch,
                                );
                            }
                            available &= available - 1;
                        }
                    }
                    scratch.flush(self.full, self.unit, &mut candidates);
                }
                candidates.each(|m, fee, src, _| {
                    // With no optional read here, new proposals can only
                    // introduce charged tiers. An untouched mask still has
                    // the earlier layer's dominance and feasibility tests.
                    if (frame.request.is_some() || e.charged & m != 0)
                        && (fee + row.bound(m, self.unit) >= ceiling
                            || candidates.dominated(m, fee))
                    {
                        return;
                    }
                    let path = if src & TAKE == 0 {
                        same[src as usize].2
                    } else {
                        let q = frame.request.unwrap();
                        take[(src ^ TAKE) as usize].2 | ((q.slot as u64) << (4 * q.user))
                    };
                    out.push((m, fee, path));
                });
                size += out.len();
            }
            report.states += size as u64;
            report.peak = report.peak.max(size);
            if size > limit || report.states > limit as u64 * 1000 {
                report.clipped = true;
                return report;
            }
            if size == 0 {
                return report;
            }
            std::mem::swap(&mut before, &mut after);
        }
        for bucket in after.iter().take(budget + 1) {
            for &(m, fee, path) in bucket {
                if m.count_ones() != 1 {
                    continue;
                }
                let final_cost = fee + initial.after[low(m)];
                if final_cost < report.cost {
                    report.cost = final_cost;
                    report.choices = std::array::from_fn(|i| ((path >> (4 * i)) & 15) as u8);
                }
            }
        }
        report
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn exact_against_enumeration_of_all_date_assignments() {
        let mut seed = 88412617u64;
        let mut random = |n: usize| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((seed >> 32) as usize) % n
        };
        let mut tested = 0;
        for trial in 0..800 {
            let users = 1 + random(5);
            let slots = 1 + random(3);
            let original = random(slots);
            let n = users * slots;
            let unit = 1 + random(12) as i64;
            let k = 1 + random(5);
            let density = 1 + random(6);
            let mut rents = vec![vec![0; 4 * n + 3]; k + 1];
            for v in rents.iter_mut().skip(1) {
                for t in 0..4 * n + 2 {
                    v[t + 1] = v[t]
                        + if random(density) == 0 {
                            random(45) as i64
                        } else {
                            0
                        };
                }
            }
            let mut offers = Vec::new();
            for user in 0..users {
                for slot in 0..slots {
                    offers.push(Offer {
                        user,
                        slot,
                        at: 0,
                        credit: random(80) as i64 - 30,
                    });
                }
            }
            for i in 0..n {
                let b = i + random(n - i);
                offers.swap(i, b);
                offers[i].at = 4 * i + 2 + 2 * random(2);
            }
            let r = Rents::new(&rents, unit);
            let mut best = [INF; 6];
            let eval = |chosen: &[u8; 16]| {
                let mut dates = Vec::new();
                let mut credit = 0;
                for o in &offers {
                    if usize::from(chosen[o.user]) == o.slot {
                        dates.push(o.at);
                        credit += o.credit;
                    }
                }
                assert_eq!(dates.len(), users);
                r.run::<false, false>(&dates, INF, 999).cost - credit
            };
            for mut x in 0..slots.pow(users as u32) {
                let mut chosen = [0; 16];
                let mut distance = 0;
                for j in &mut chosen[..users] {
                    *j = (x % slots) as u8;
                    distance += usize::from(x % slots != original);
                    x /= slots;
                }
                let fee = eval(&chosen);
                for b in &mut best[distance..=users] {
                    *b = (*b).min(fee);
                }
                tested += 1;
            }
            for (radius, &value) in best.iter().take(users + 1).enumerate() {
                for ceiling in [INF, value + 1, value, value - 1] {
                    let out = r.moving(&offers, original, radius, ceiling, 10000);
                    assert!(!out.clipped);
                    assert_eq!(out.cost,value.min(ceiling),"trial {trial} {offers:?} original {original} radius {radius} ceil {ceiling} unit {unit} rents {rents:?}");
                    if out.cost < ceiling {
                        assert!(
                            out.choices[..users]
                                .iter()
                                .filter(|&&slot| slot as usize != original)
                                .count()
                                <= radius
                        );
                        assert_eq!(eval(&out.choices), out.cost);
                    }
                }
            }
        }
        assert!(tested > 10000);
    }
}
