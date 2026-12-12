//! Two-tier reallocation from a potentially invalid pair of loads.
//! At each cut, assigning E ranges to the more expensive tier requires
//! L <= E <= U. A backward unit arc buys an expensive placement for one
//! range, and a forward arc carries slack E-L. Telescoping differences of
//! L are supplies and demands. Every initial price is nonnegative, so
//! shortest augmenting paths solve the integral problem directly.
use super::{Item, Room};
use std::cmp::Reverse;
use std::collections::BinaryHeap;

#[derive(Clone, Copy)]
struct Edge {
    to: usize,
    rev: usize,
    left: i32,
    price: i32,
}
struct Flow {
    edges: Vec<Vec<Edge>>,
}
impl Flow {
    fn add(&mut self, u: usize, v: usize, left: i32, price: i32) -> usize {
        let i = self.edges[u].len();
        let j = self.edges[v].len();
        self.edges[u].push(Edge {
            to: v,
            rev: j,
            left,
            price,
        });
        self.edges[v].push(Edge {
            to: u,
            rev: i,
            left: 0,
            price: -price,
        });
        i
    }
    fn send(&mut self, source: usize, sink: usize, mut amount: i32) -> Option<()> {
        let n = self.edges.len();
        let mut dist = vec![0; n];
        let mut potential = vec![0; n];
        let mut pred = vec![(0, 0); n];
        let mut heap = BinaryHeap::new();
        while amount > 0 {
            dist.fill(i32::MAX);
            dist[source] = 0;
            heap.clear();
            heap.push(Reverse((0, source)));
            while let Some(Reverse((d, u))) = heap.pop() {
                if d != dist[u] {
                    continue;
                }
                if u == sink {
                    break;
                }
                for (i, e) in self.edges[u].iter().enumerate() {
                    if e.left <= 0 {
                        continue;
                    }
                    let v = e.to;
                    let cost = d + e.price + potential[u] - potential[v];
                    debug_assert!(cost >= d);
                    if cost < dist[v] {
                        dist[v] = cost;
                        pred[v] = (u, i);
                        heap.push(Reverse((cost, v)));
                    }
                }
            }
            if dist[sink] == i32::MAX {
                return None;
            }
            for (p, &d) in potential.iter_mut().zip(&dist) {
                *p += d.min(dist[sink]);
            }
            let mut part = amount;
            let mut at = sink;
            while at != source {
                let (u, i) = pred[at];
                part = part.min(self.edges[u][i].left);
                at = u;
            }
            amount -= part;
            at = sink;
            while at != source {
                let (u, i) = pred[at];
                let j = self.edges[u][i].rev;
                self.edges[at][j].left += part;
                self.edges[u][i].left -= part;
                at = u;
            }
        }
        Some(())
    }
}

/// The result is a delta in weighted reads and a list of item indexes
/// with replacement tiers. Unlisted values keep their original tiers.
pub(super) fn solve(
    items: &[Item],
    room: &[Room],
    lo: usize,
    hi: usize,
) -> Option<(i32, Vec<(usize, usize)>)> {
    let n = room.len();
    let mut active = vec![[0i32; 2]; n + 1];
    let mut chosen = vec![];
    for (i, item) in items.iter().enumerate() {
        if item.tier != lo && item.tier != hi {
            continue;
        }
        let j = usize::from(item.tier == hi);
        active[item.a][j] += 1;
        active[item.b][j] -= 1;
        chosen.push(i);
    }
    if chosen.is_empty() {
        return None;
    }
    let mut need = 0;
    let (source, sink) = (n + 1, n + 2);
    let mut net = Flow {
        edges: vec![vec![]; n + 3],
    };
    let mut last = 0;
    let mut count = [0; 2];
    for (k, c) in active.iter().enumerate() {
        count[0] += c[0];
        count[1] += c[1];
        let mut min = 0;
        if k < n {
            let lower = count[0] + room[k][lo] as i32;
            let upper = count[1] + room[k][hi] as i32;
            min = (count[0] + count[1] - lower).max(0);
            let max = upper.min(count[0] + count[1]);
            if min > max {
                return None;
            }
            if min < max {
                net.add(k, k + 1, max - min, 0);
            }
        }
        if min > last {
            net.add(k, sink, min - last, 0);
            need += min - last;
        }
        if min < last {
            net.add(source, k, last - min, 0);
        }
        last = min;
    }
    let mut edges = Vec::new();
    // In a tie, prefer not to evict a cheap incumbent.
    let scale = chosen.len() as i32 + 1;
    for &i in &chosen {
        let v = items[i];
        let cost = v.reads as i32 * scale + i32::from(v.tier == lo);
        edges.push(net.add(v.b, v.a, 1, cost));
    }
    net.send(source, sink, need)?;
    let mut edits = vec![];
    let mut delta = 0;
    for (&i, j) in chosen.iter().zip(edges) {
        let v = items[i];
        let z = if net.edges[v.b][j].left == 0 { hi } else { lo };
        if z != v.tier {
            edits.push((i, z));
            delta += (z as i32 - v.tier as i32) * v.reads as i32;
        }
    }
    Some((delta, edits))
}

#[cfg(test)]
mod tests {
    use super::*;
    use sutro_copy_search::Mt;
    #[test]
    fn exact_against_all_assignments_including_overflow() {
        let mut rng = Mt::native(984307);
        for _ in 0..240 {
            let mut room = vec![[0; 32]; 8];
            for r in &mut room {
                r[1] = rng.below(3) as i8;
                r[4] = rng.below(4) as i8;
            }
            let mut items = vec![];
            for i in 0..7 {
                let a = rng.below(8);
                let b = a + 1 + rng.below(8 - a);
                let tier = [1, 4][rng.below(2)];
                for r in &mut room[a..b] {
                    r[tier] -= 1
                }
                items.push(Item {
                    v: i,
                    a,
                    b,
                    tier,
                    reads: 1 + rng.below(5),
                });
            }
            let exact = (0..128)
                .filter_map(|mask| {
                    let mut free = room.clone();
                    let mut delta = 0;
                    for (i, v) in items.iter().enumerate() {
                        let z = [1, 4][(mask >> i) & 1usize];
                        for r in &mut free[v.a..v.b] {
                            r[v.tier] += 1;
                            r[z] -= 1
                        }
                        delta += (z as i32 - v.tier as i32) * v.reads as i32;
                    }
                    free.iter().all(|r| r[1] >= 0 && r[4] >= 0).then_some(delta)
                })
                .min();
            assert_eq!(solve(&items, &room, 1, 4).map(|p| p.0), exact);
        }
    }
}
