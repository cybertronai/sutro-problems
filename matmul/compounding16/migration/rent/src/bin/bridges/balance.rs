//! A provisional local rewrite may borrow one position in one tier.
//! Clip the overloaded segments back to capacity, then send a residual
//! flow between their endpoints to restore the missing space. Both
//! tiers' exterior lifetimes can move. A bounded shortest-path search
//! may miss repairs, so failed paths are not lower-bound certificates.
use super::{Program, Z};
use std::collections::VecDeque;

#[derive(Default, Clone, Copy)]
pub struct Options {
    pub smooth: usize,
    pub tighten: usize,
    pub feedback: usize,
    pub chase: usize,
    pub levels: [[usize; 2]; 4],
    pub reflow: usize,
    pub tier: usize,
    pub pool: bool,
    pub exact: bool,
    pub debt: usize,
    pub partner: usize,
    pub distance: usize,
    pub limit: usize,
    pub scans: usize,
}
impl Options {
    pub fn pairs(self) -> impl Iterator<Item = (usize, usize)> {
        std::iter::once((self.tier, self.partner)).chain(
            self.levels
                .into_iter()
                .filter(|x| x[0] != 0)
                .map(|[a, b]| (a, b)),
        )
    }
    pub fn multi(self) -> bool {
        self.levels[0][0] != 0
    }
    pub fn disjoint(self) -> bool {
        let mut used = [false; Z];
        for (z, w) in self.pairs() {
            if z == 0 || z >= w || w >= Z || used[z] || used[w] {
                return false;
            }
            used[z] = true;
            used[w] = true;
        }
        true
    }
    pub fn fields(self, p: &Program) -> Vec<super::pricing::Prices> {
        if self.pool {
            self.pairs()
                .map(|(z, w)| super::pricing::Prices::select(p, z, w, self.smooth))
                .collect()
        } else {
            vec![]
        }
    }
}
#[derive(Default)]
pub struct Counts {
    pub candidates: usize,
    pub screened: usize,
    pub probes: usize,
    pub repaired: usize,
}
#[derive(Debug)]
pub struct Repair {
    pub price: i32,
    pub moves: Vec<(usize, usize)>,
}
#[derive(Clone, Copy)]
struct Arc {
    to: usize,
    next: usize,
    cap: i32,
    cost: i32,
}
struct Network {
    edges: Vec<Arc>,
    head: Vec<usize>,
}
const NONE: usize = usize::MAX;
impl Network {
    fn new(n: usize) -> Self {
        Self {
            edges: vec![],
            head: vec![NONE; n],
        }
    }
    fn arc(&mut self, a: usize, b: usize, cap: i32, cost: i32) -> usize {
        let id = self.edges.len();
        self.edges.push(Arc {
            to: b,
            next: self.head[a],
            cap,
            cost,
        });
        self.head[a] = id;
        self.edges.push(Arc {
            to: a,
            next: self.head[b],
            cap: 0,
            cost: -cost,
        });
        self.head[b] = id + 1;
        id
    }
    fn route<const CANCEL: bool>(
        &mut self,
        a: usize,
        b: usize,
        n: i32,
        allowance: i32,
        scans: usize,
    ) -> Option<()> {
        let size = self.head.len();
        let mut left = allowance;
        let mut limit = size.saturating_mul(scans);
        let mut dist = vec![0i32; size];
        let mut pred = vec![NONE; size];
        let mut queued = vec![false; size];
        let mut q = VecDeque::new();
        let mut path = vec![];
        let mut used = vec![false; size];
        let mut missing = n;
        'augment: while missing > 0 {
            dist.fill(i32::MAX);
            pred.fill(NONE);
            q.clear();
            queued.fill(false);
            dist[a] = 0;
            q.push_back(a);
            queued[a] = true;
            while let Some(u) = q.pop_front() {
                queued[u] = false;
                if limit == 0 {
                    break;
                }
                limit -= 1;
                let mut id = self.head[u];
                while id != NONE {
                    let e = self.edges[id];
                    let v = e.to;
                    let d = dist[u] + e.cost;
                    if e.cap > 0 && v != a && d < dist[v] {
                        // A locally changed schedule can create negative
                        // cycles in the old allocation. Cancel a cycle
                        // as soon as its last arc closes, before it can
                        // corrupt the path back to a demand endpoint.
                        // High-volume contractions skip this optional
                        // pass and reject a cyclic witness below.
                        if CANCEL && pred[v] != NONE && v != b {
                            let mut x = u;
                            while x != a && x != v {
                                x = self.edges[pred[x] ^ 1].to;
                            }
                            if x == v {
                                let mut edge = id;
                                let mut total = 0;
                                loop {
                                    self.edges[edge].cap -= 1;
                                    self.edges[edge ^ 1].cap += 1;
                                    total += self.edges[edge].cost;
                                    let prev = self.edges[edge ^ 1].to;
                                    if prev == v {
                                        break;
                                    }
                                    edge = pred[prev];
                                }
                                debug_assert!(total < 0);
                                left -= total;
                                continue 'augment;
                            }
                        }
                        pred[v] = id;
                        dist[v] = d;
                        if v != b && !queued[v] {
                            queued[v] = true;
                            if q.front().is_some_and(|&other| d < dist[other]) {
                                q.push_front(v);
                            } else {
                                q.push_back(v);
                            }
                        }
                    }
                    id = e.next;
                }
                // A valid last path suffices. Additional negative cycles
                // may exist elsewhere but cannot invalidate this witness.
                if missing == 1 && dist[b] <= left {
                    break;
                }
            }
            path.clear();
            used.fill(false);
            let mut u = b;
            while u != a {
                let id = pred[u];
                if id == NONE || used[u] {
                    return None;
                }
                path.push(id);
                used[u] = true;
                u = self.edges[id ^ 1].to;
            }
            missing -= 1;
            for &id in &path {
                self.edges[id].cap -= 1;
                self.edges[id ^ 1].cap += 1;
                left -= self.edges[id].cost;
            }
        }
        (left >= 0).then_some(())
    }
}
type Life = (usize, usize, usize);
pub(super) fn attempt<const CANCEL: bool>(
    lives: &[Life],
    ids: &[Vec<usize>],
    z: usize,
    w: usize,
    allowance: i32,
    scans: usize,
) -> Option<Repair> {
    let mut time = vec![];
    for &v in ids[z].iter().chain(&ids[w]) {
        let (a, b, _) = lives[v];
        time.extend([a, b]);
    }
    time.sort_unstable();
    time.dedup();
    let n = time.len();
    let mut rank = vec![0; time.last()? + 1];
    for (i, &x) in time.iter().enumerate() {
        rank[x] = i;
    }
    let mut diff = vec![[0i32; 2]; n];
    let mut net = Network::new(n + 2);
    let mut arcs = vec![];
    for (side, (old, new)) in [(z, w), (w, z)].into_iter().enumerate() {
        for &v in &ids[old] {
            let (a, b, r) = lives[v];
            let (a, b) = (rank[a], rank[b]);
            diff[a][side] += 1;
            diff[b][side] -= 1;
            let price = (new as i32 - old as i32) * r as i32;
            let (u, vv) = if side == 0 { (a, b) } else { (b, a) };
            let arc = net.arc(u, vv, 1, price);
            arcs.push((arc, v, new));
        }
    }
    let (a, b) = (n, n + 1);
    let (mut oz, mut ow, mut last, mut units) = (0, 0, 0, 0);
    let cz = (2 * z - 1) as i32;
    let cw = (2 * w - 1) as i32;
    for (i, [u, v]) in diff.into_iter().enumerate() {
        oz += u;
        ow += v;
        // A pooled order can also overfill the dearer tier.
        // Transfer in the opposite direction in those segments.
        if oz + ow > cz + cw {
            return None;
        }
        let debt = (oz - cz).max(0).min(cw - ow);
        let free_z = cz - oz + debt;
        let free_w = cw - ow - debt;
        if free_w < 0 {
            return None;
        }
        if debt > last {
            net.arc(a, i, debt - last, 0);
            units += debt - last;
        }
        if debt < last {
            net.arc(i, b, last - debt, 0);
        }
        last = debt;
        if i + 1 < n {
            if free_z > 0 {
                net.arc(i, i + 1, free_z, 0);
            }
            if free_w > 0 {
                net.arc(i + 1, i, free_w, 0);
            }
        }
    }
    net.route::<CANCEL>(a, b, units, allowance, scans)?;
    let mut price = 0;
    let mut moves = vec![];
    for (arc, v, new) in arcs {
        if net.edges[arc].cap == 0 {
            price += net.edges[arc].cost;
            moves.push((v, new));
        }
    }
    if price > allowance {
        return None;
    }
    Some(Repair { price, moves })
}
pub fn restore(q: &Program, c: Options, counts: &mut Counts, allowance: i32) -> Option<Repair> {
    if counts.candidates >= c.limit {
        return None;
    }
    counts.candidates += 1;
    let lives = q.lives();
    let mut ids = vec![vec![]; Z];
    let z = c.tier;
    for (v, &k) in q.tiers.iter().enumerate() {
        if k == z || k.abs_diff(z) <= c.distance || k == c.partner {
            ids[k].push(v);
        }
    }
    for d in 1..Z {
        for w in [z.saturating_sub(d), z + d] {
            if w == 0
                || w >= Z
                || (c.partner > 0 && w != c.partner)
                || (c.partner == 0 && d > c.distance)
            {
                continue;
            }
            counts.probes += 1;
            let flow = if c.pool {
                attempt::<false>(&lives, &ids, z, w, allowance, c.scans)
            } else {
                attempt::<true>(&lives, &ids, z, w, allowance, c.scans)
            };
            if let Some(repair) = flow {
                counts.repaired += 1;
                return Some(repair);
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    fn solve(lives: &[Life], tiers: &[usize], allow: i32) -> Option<Repair> {
        let mut ids = vec![vec![]; Z];
        for (i, &z) in tiers.iter().enumerate() {
            ids[z].push(i);
        }
        let result = attempt::<true>(lives, &ids, 1, 2, allow, 20)?;
        let mut after = tiers.to_vec();
        let mut price = 0;
        for &(v, z) in &result.moves {
            price += (z as i32 - after[v] as i32) * lives[v].2 as i32;
            after[v] = z;
        }
        assert_eq!(price, result.price);
        assert!(price <= allow);
        for at in 0..=lives.iter().map(|x| x.1).max().unwrap() {
            for tier in [1, 2] {
                let occupied = after
                    .iter()
                    .enumerate()
                    .filter(|(i, z)| **z == tier && lives[*i].0 <= at && at < lives[*i].1)
                    .count();
                assert!(occupied < 2 * tier);
            }
        }
        Some(result)
    }
    #[test]
    fn charge_a_slot_only_when_needed() {
        let life = [(0, 4, 1), (1, 3, 1)];
        assert!(solve(&life, &[1, 1], 0).is_none());
        assert_eq!(solve(&life, &[1, 1], 1).unwrap().price, 1);
        let full = [(0, 4, 1); 5];
        assert!(solve(&full, &[1, 1, 2, 2, 2], 3).is_none());
    }
    #[test]
    fn exterior_exchange_covers_a_local_conflict() {
        let life = [(0, 4, 1), (1, 3, 1), (0, 1, 1), (3, 4, 1)];
        let repair = solve(&life, &[1, 1, 2, 2], 0).unwrap();
        assert!(repair.moves.len() >= 2);
    }
    #[test]
    fn accepted_flows_are_valid_on_separated_overloads() {
        let life = [(0, 5, 1), (1, 2, 1), (3, 4, 1)];
        assert!(solve(&life, &[1, 1, 1], 2).is_some());
        let mut passed = 0;
        for seed in 0..300usize {
            let mut rng = seed;
            let mut draw = || {
                rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
                rng >> 9
            };
            let mut t = vec![];
            let mut life = vec![];
            for _ in 0..6 {
                let a = draw() % 5;
                life.push((a, a + 1 + draw() % 4, 1 + draw() % 3));
                t.push(1 + draw() % 2);
            }
            passed += usize::from(solve(&life, &t, 4).is_some());
        }
        assert!(passed > 50);
    }
}
