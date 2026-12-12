//! Keep exact insertion gaps near selected events. Consecutive gaps
//! between them can be represented by one capacity constraint. No
//! movable instruction may execute in a merged interval. Timing rebates
//! and deadlines have a constant truth value throughout every interval.
use super::*;

pub(super) struct Grid {
    pub starts: Vec<usize>,
    pub open: Times,
}
impl Grid {
    pub fn new(points: &[usize], events: &[usize], n: usize) -> Option<Self> {
        if n <= 128 {
            return Some(Self {
                starts: (0..n).collect(),
                open: calendar::before(n),
            });
        }
        let mut cuts = vec![false; n + 1];
        cuts[0] = true;
        cuts[1] = true;
        cuts[n - 1] = true;
        cuts[n] = true;
        for &t in points {
            if t <= n {
                cuts[t] = true
            }
        }
        for &t in events {
            cuts[t] = true;
            cuts[t + 1] = true;
        }
        let mut count = cuts.iter().filter(|&&b| b).count() - 1;
        if count > 128 {
            return None;
        }
        let mut seeds = events.to_vec();
        seeds.sort_unstable();
        seeds.dedup();
        for offset in 1..n {
            if count == 128 {
                break;
            }
            for &j in &seeds {
                for i in [j.saturating_sub(offset), (j + offset + 1).min(n)] {
                    if !cuts[i] && count < 128 {
                        cuts[i] = true;
                        count += 1;
                    }
                }
            }
        }
        let starts = cuts[..n]
            .iter()
            .enumerate()
            .filter_map(|(i, &b)| b.then_some(i))
            .collect::<Vec<_>>();
        let mut open = 0;
        for (i, &j) in starts.iter().enumerate() {
            if cuts[j + 1] {
                open |= 1 << i
            }
        }
        Some(Self { starts, open })
    }
    pub fn position(&self, j: usize) -> usize {
        self.starts.partition_point(|&v| v < j)
    }
    pub fn compress(&self, table: &mut Vec<Slots>) {
        if table.len() == self.starts.len() {
            return;
        }
        let stop = table.len();
        for (i, &first) in self.starts.iter().enumerate() {
            let last = self.starts.get(i + 1).copied().unwrap_or(stop);
            let mut row = table[first];
            for v in &table[first + 1..last] {
                for (u, &z) in row.iter_mut().zip(v) {
                    *u = (*u).min(z)
                }
            }
            table[i] = row;
        }
        table.truncate(self.starts.len());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn merged_slots_include_the_full_intervening_pressure() {
        let g = Grid::new(&[181, 212], &[18, 375], 401).unwrap();
        assert_eq!(g.starts.len(), 128);
        let mut table = vec![[2; K]; 401];
        for row in &mut table[190..197] {
            row[2] = 0
        }
        g.compress(&mut table);
        let middle = g.position(181);
        assert_eq!(g.starts[middle], 181);
        assert_eq!(table[middle][2], 0);
        assert_eq!(g.open & (1 << middle), 0);
        assert_ne!(g.open & (1 << g.position(375)), 0);
        assert_eq!(g.starts[g.position(375)], 375);
        assert_eq!(g.position(401), 128);
    }
}
