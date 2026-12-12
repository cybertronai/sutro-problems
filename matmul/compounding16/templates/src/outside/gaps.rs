//! Price a temporary capacity deficit. For a fixed tier pair the
//! original allocation gives feasible vertex potentials. From each
//! endpoint we only need destinations with a smaller potential, and
//! only paths whose reduced cost is below that difference.
use super::*;

pub(crate) struct Gap {
    pub start: usize,
    pub end: usize,
    pub tier: usize,
    pub other: usize,
    pub moves: Vec<(usize, usize)>,
    pub gain: i32,
}
#[derive(Default)]
pub(crate) struct Stats {
    pairs: usize,
    skipped: usize,
    sources: usize,
    expanded: usize,
    limited: usize,
    found: usize,
    direct: usize,
}
impl Stats {
    pub fn json(&self) -> Value {
        json!({"pairs":self.pairs,"skipped":self.skipped,"sources":self.sources,"expanded":self.expanded,
            "limited":self.limited,"profitable":self.found,"feasible":self.direct})
    }
}
pub(crate) struct Scan {
    pub first: usize,
    pub stop: usize,
    pub length: usize,
    pub life: usize,
    pub budget: usize,
    pub side: usize,
}
impl Dijkstra {
    fn bounded(&mut self, net: &Net, source: usize, limit: i32, budget: usize, life: usize) {
        self.dist.resize(net.head.len(), INF);
        self.prev.resize(net.head.len(), (NONE, NONE));
        for v in self.touched.drain(..) {
            self.dist[v] = INF;
        }
        self.heap.clear();
        self.touched.push(source);
        self.dist[source] = 0;
        self.heap.push(Reverse((0, source)));
        let mut count = 0;
        while let Some(Reverse((d, v))) = self.heap.pop() {
            if self.dist[v] != d {
                continue;
            }
            if count >= budget {
                self.limited += 1;
                break;
            }
            count += 1;
            let mut k = net.head[v];
            while k != NONE {
                let j = k;
                let e = &net.edges[k];
                k = e.next;
                if e.v != NONE && v.abs_diff(e.to) < life {
                    continue;
                }
                let next = d + e.fee + net.potential[v] - net.potential[e.to];
                debug_assert!(next >= d);
                if next < limit && next < self.dist[e.to] {
                    if self.dist[e.to] == INF {
                        self.touched.push(e.to)
                    }
                    self.dist[e.to] = next;
                    self.prev[e.to] = (v, j);
                    self.heap.push(Reverse((next, e.to)));
                }
            }
        }
        self.expanded += count;
    }
    fn changes(
        &self,
        net: &Net,
        t: &Trace<'_>,
        src: usize,
        goal: usize,
        sum: usize,
    ) -> Vec<(usize, usize)> {
        let mut path = vec![];
        let mut j = goal;
        while j != src {
            let (prior, index) = self.prev[j];
            let v = net.edges[index].v;
            if v != NONE {
                path.push((v, sum - t.p.tiers[v]))
            }
            j = prior;
        }
        path.sort_unstable();
        path
    }
}
impl Scan {
    pub fn pair(
        &self,
        t: &Trace<'_>,
        low: usize,
        high: usize,
        stats: &mut Stats,
        out: &mut Vec<Gap>,
    ) {
        let Some(net) = Net::build(t, low, high) else {
            stats.skipped += 1;
            return;
        };
        stats.pairs += 1;
        let mut paths = Dijkstra::default();
        let mut seen = std::collections::BTreeSet::new();
        let levels = &net.potential;
        let delta = high - low;
        for src in self.first..self.stop {
            let a = src.saturating_sub(self.length).max(self.first);
            let b = (src + self.length + 1).min(self.stop);
            let destinations = || (a..b).filter(|&j| self.side & (1 << usize::from(src < j)) != 0);
            let limit = destinations()
                .map(|j| levels[src] - levels[j])
                .max()
                .unwrap_or(0);
            if limit <= 0 {
                continue;
            }
            stats.sources += 1;
            paths.bounded(&net, src, limit, self.budget, self.life);
            for j in destinations() {
                let benefit = levels[src] - levels[j] - paths.dist[j];
                if benefit <= 0 {
                    continue;
                }
                let moves = paths.changes(&net, t, src, j, low + high);
                if !seen.insert(moves.clone()) {
                    continue;
                }
                stats.found += 1;
                let tier = if src > j { low } else { high };
                let gain = benefit * delta as i32;
                debug_assert_eq!(
                    gain,
                    moves
                        .iter()
                        .map(|&(v, z)| (t.p.tiers[v] as i32 - z as i32) * t.live[v].2 as i32)
                        .sum::<i32>()
                );
                let mut start = NONE;
                let mut end = 0;
                for u in src.min(j)..src.max(j) {
                    let need = moves
                        .iter()
                        .map(|&(v, z)| {
                            let (birth, death, _) = t.live[v];
                            if !(birth..death).contains(&u) {
                                0
                            } else if z == tier {
                                1
                            } else {
                                -1
                            }
                        })
                        .sum::<i32>();
                    if need > t.room[u][tier] as i32 {
                        debug_assert_eq!(need, 1);
                        start = start.min(u);
                        end = u + 1;
                    }
                }
                if start == NONE {
                    stats.direct += 1;
                    continue;
                }
                out.push(Gap {
                    start,
                    end,
                    tier,
                    other: low + high - tier,
                    moves,
                    gain,
                });
            }
        }
        stats.expanded += paths.expanded;
        stats.limited += paths.limited;
    }
}
