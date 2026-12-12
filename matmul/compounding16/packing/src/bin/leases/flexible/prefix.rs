use super::{Action, Instance, Reserve, FULL, MAX};
/// Lower bounds for the prefix that the reverse search has yet to visit.
/// Split the rent immediately before each candidate date between the read
/// and the tier that spans the gap. A skipped read receives no credit.
/// Each remaining customer needs one date, including its credit. Several
/// active tiers also need distinct origins, and any one of them must be
/// reachable by a chain of transfers from the root.
#[derive(Clone, Default)]
pub(super) struct Prefix {
    minimum: [i64; 16],
    keep: [i64; 16],
    reach: [i64; 32],
    recent: [i64; 32],
    extra: [i64; 32],
    pub(super) seen: u64,
    standard: u64,
}
impl Prefix {
    pub(super) fn build(data: &Instance, fees: &Reserve, events: &[Action], k: usize) -> Vec<Self> {
        let mut p = Prefix::default();
        p.minimum.fill(MAX);
        let mut history = Vec::with_capacity(events.len());
        let mut costs = vec![];
        let mut previous = 0;
        for e in events {
            history.push(p.clone());
            let mut rents = [0; 32];
            let mut read = MAX;
            let mut best = MAX;
            let max = data.price.k + 1;
            for z in 1..=max {
                rents[z] = (data.rents[e.at][z] - data.rents[previous][z]) * fees.scale;
                let rate = rents[z] + z as i64 * fees.unit;
                read = read.min(rate);
                best = best.min(p.reach[z] + rate);
            }
            if e.copy() {
                costs.push(read);
                costs.sort_unstable();
                for (j, &v) in costs.iter().take(31).enumerate() {
                    p.extra[j + 1] = p.extra[j] + v;
                }
            } else {
                let x = e.local;
                p.minimum[x] = p.minimum[x].min(read - e.delta);
                p.seen |= 1 << x;
                if e.dest == k {
                    p.standard |= 1 << x;
                    p.keep[x] = read;
                }
            }
            for z in 1..=max {
                let residual = rents[z] - (read - z as i64 * fees.unit).max(0);
                debug_assert!(residual >= 0);
                p.reach[z] += residual;
                if e.copy() {
                    p.reach[z] = p.reach[z].min(best);
                    p.recent[z] = 0;
                } else {
                    p.recent[z] += residual;
                }
            }
            previous = e.at;
        }
        history
    }
    pub(super) fn table(&self) -> [[i64; 256]; 2] {
        let mut out = [[0; 256]; 2];
        for (h, row) in out.iter_mut().enumerate() {
            for i in 1..256usize {
                let price = self.minimum[8 * h + i.trailing_zeros() as usize];
                row[i] = row[i & (i - 1)] + if price == MAX { 0 } else { price };
            }
        }
        out
    }
    pub(super) fn reads(&self, user: u64, radius: usize, table: &[[i64; 256]; 2]) -> i64 {
        let rest = FULL ^ (user & FULL);
        let mut amount = table[0][rest as usize & 255] + table[1][rest as usize >> 8];
        if radius == 16 {
            return amount;
        }
        let room = radius - (user >> 16) as usize;
        if rest.count_ones() as usize <= room {
            return amount;
        }
        let mut standard = rest & self.standard;
        let forced = (rest & !standard).count_ones() as usize;
        if room < forced {
            return MAX;
        }
        // Select the smallest penalties for the reads that must stay put.
        let mut bids = [0; 16];
        let mut n = 0;
        while standard != 0 {
            let x = standard.trailing_zeros() as usize;
            standard &= standard - 1;
            let v = self.keep[x] - self.minimum[x];
            if v > 0 {
                bids[n] = v;
                n += 1;
            }
        }
        let allowed = room - forced;
        if n > allowed {
            if allowed != 0 {
                bids[..n].sort_unstable();
            }
            for &v in &bids[..n - allowed] {
                amount += v;
            }
        }
        amount
    }
    pub(super) fn extra_rent(&self, mut m: u32, rent: &[i64; 32]) -> i64 {
        if m == 0 {
            return 0;
        }
        let mut due = 0;
        let mut path = self.extra[m.count_ones() as usize - 1];
        while m != 0 {
            let z = m.trailing_zeros() as usize;
            m &= m - 1;
            due += rent[z] + self.recent[z];
            path = path.max(self.reach[z] - self.recent[z]);
        }
        due + path
    }
}
