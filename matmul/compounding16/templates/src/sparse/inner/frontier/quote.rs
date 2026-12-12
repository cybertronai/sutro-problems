//! Pruning bounds for one independent line. A role is allowed all the
//! slots in the line, without regard to use by other roles. It pays the
//! cheapest source for each chosen read. A product event's fixed credit
//! is paid back once across roles. This is safe because every legal
//! complete path uses every product event exactly once.
use super::*;

const HIGH: i32 = 1 << 23;
type Prices = [i32; 17];
#[derive(Default)]
struct Row {
    bit: u16,
    future: u16,
    slots: TierSet,
    after: TierSet,
    credit: i32,
    total: i32,
    counts: Map<TierSet, Prices>,
    exact: [Map<u64, i32>; 2],
}
pub(super) struct Bounds {
    rows: Vec<Row>,
    precise: bool,
}
impl Bounds {
    pub fn build(line: &Line, level: usize) -> Self {
        let mut dead = [HIGH; 17];
        dead[0] = 0;
        let mut end = Row::default();
        end.counts.insert(0, dead);
        let mut rows = vec![end];
        let mut frequencies = [0; 16];
        for e in line.events.iter().rev() {
            let next = rows.last().unwrap();
            let credit = if e.bit != 0 {
                e.before.trailing_zeros() as i32
            } else {
                0
            };
            let mut row = Row {
                bit: e.bit,
                future: next.future | e.bit,
                slots: e.slots,
                after: e.room.one,
                credit,
                total: next.total + credit,
                ..Row::default()
            };
            // A count-only relaxation allows the same output position
            // more than once. At a cut between completed groups, every
            // remaining position still requires exactly one use per role.
            if e.bit != 0 {
                frequencies[e.bit.trailing_zeros() as usize] += 1;
            }
            let boundary = frequencies.iter().all(|&n| n == 0 || n == line.width);
            let mut mask = e.before;
            row.counts.insert(0, dead);
            while mask != 0 {
                let alive = mask & row.after;
                let src = mask.trailing_zeros() as i32;
                let later = next.counts[&alive];
                let mut fees = later;
                if e.bit != 0 {
                    for j in 1..=16 {
                        fees[j] = fees[j].min(later[j - 1] + src - credit)
                    }
                } else {
                    let mut add = row.slots & !alive;
                    while add != 0 {
                        let bit = add & add.wrapping_neg();
                        add ^= bit;
                        let copy = &next.counts[&(alive | bit)];
                        for j in 1..=16 {
                            fees[j] = fees[j].min(copy[j] + src)
                        }
                    }
                }
                if boundary {
                    let required = row.future.count_ones() as usize;
                    for (i, fee) in fees.iter_mut().enumerate() {
                        if i != required {
                            *fee = HIGH
                        }
                    }
                }
                row.counts.insert(mask, fees);
                mask = (mask - 1) & e.before;
            }
            rows.push(row);
        }
        rows.reverse();
        Self {
            rows,
            precise: level == 2,
        }
    }
    // A second relaxation requires exactly one event per remaining
    // output position. Use it lazily for crowded layers with either no
    // credit or a credit of the cheapest tier available at each event.
    fn remaining(&mut self, j: usize, live: TierSet, need: u16, priced: usize) -> i32 {
        if need == 0 {
            return 0;
        }
        let row = &self.rows[j];
        if live == 0 || need & !row.future != 0 {
            return HIGH;
        }
        let key = live as u64 | (need as u64) << 32;
        if let Some(&v) = row.exact[priced].get(&key) {
            return v;
        }
        let after = live & row.after;
        let bit = row.bit;
        let mut add = row.slots & !live;
        let src = live.trailing_zeros() as i32;
        let credit = row.credit * priced as i32;
        let mut best = self.remaining(j + 1, after, need, priced);
        if bit == 0 {
            while add != 0 {
                let u = add & add.wrapping_neg();
                add ^= u;
                best = best.min(src + self.remaining(j + 1, after | u, need, priced));
            }
        } else if need & bit != 0 {
            best = best.min(src - credit + self.remaining(j + 1, after, need ^ bit, priced));
        }
        self.rows[j].exact[priced].insert(key, best);
        best
    }
    pub fn reject(&mut self, j: usize, s: &State, n: usize, cap: i32) -> bool {
        let row = &self.rows[j];
        let mut lower = row.total;
        for i in 0..WIDTH {
            if s.seen[i] != DONE {
                lower += row.counts[&s.names[i]][(!s.seen[i]).count_ones() as usize];
            }
        }
        if lower >= cap {
            return true;
        }
        if self.precise && n > 800 {
            for priced in 0..=usize::from(n > 2500) {
                let mut fee = self.rows[j].total * priced as i32;
                for i in 0..WIDTH {
                    fee += self.remaining(j, s.names[i], !s.seen[i], priced);
                }
                if fee >= cap {
                    return true;
                }
            }
        }
        false
    }
}
