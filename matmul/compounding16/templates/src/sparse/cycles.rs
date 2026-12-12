//! An overfull cut costs one unit per missing slot and instruction.
//! One saved read has a configurable integer weight. Negative residual
//! cycles can therefore expose capacity deficits at several distant
//! points. Removing one of their arcs gives alternative proposals.
use super::*;
use std::collections::VecDeque;

#[derive(Clone, Debug)]
pub(super) struct Range {
    pub a: usize,
    pub b: usize,
    pub tier: usize,
}
#[derive(Clone, Debug)]
pub(super) struct Deal {
    pub moves: Vec<(usize, usize)>,
    pub deficit: Vec<Range>,
    pub gain: i32,
    pub duration: usize,
}
#[derive(Clone, Debug)]
pub struct Params {
    pub weight: usize,
    pub attempts: usize,
    pub min: usize,
    pub max: usize,
    pub ban: usize,
    pub pad: usize,
}
impl Default for Params {
    fn default() -> Self {
        Self {
            weight: 8,
            attempts: 32,
            min: 2,
            max: 6,
            ban: 1,
            pad: 2,
        }
    }
}
impl Params {
    pub fn valid(&self) -> bool {
        self.weight <= 1024
            && self.attempts <= 20000
            && self.max <= 64
            && self.min <= self.max
            && self.ban <= 3
            && self.pad <= 128
    }
}
#[derive(Default)]
pub(super) struct Stats {
    pairs: usize,
    attempts: usize,
    work: usize,
    cycles: usize,
    over: usize,
    single: usize,
    short: usize,
    unchanged: usize,
}
impl Stats {
    pub fn json(&self) -> Value {
        json!({"pairs":self.pairs,"attempts":self.attempts,"scanned":self.work,
            "cycles":self.cycles,"direct":self.unchanged,"over":self.over,"single":self.single,
            "short":self.short})
    }
}
#[derive(Clone, Copy)]
struct Arc {
    from: usize,
    to: usize,
    fee: i64,
    id: usize,
    debt: usize,
    off: bool,
}
struct Network {
    lo: usize,
    hi: usize,
    points: Vec<usize>,
    edges: Vec<Arc>,
    graph: Vec<Vec<usize>>,
    dist: Vec<i64>,
    prev: Vec<usize>,
    mark: Vec<usize>,
    active: Vec<bool>,
    queue: VecDeque<usize>,
}
impl Network {
    fn arc(&mut self, from: usize, to: usize, fee: i64, id: usize, debt: usize) {
        self.graph[from].push(self.edges.len());
        self.edges.push(Arc {
            from,
            to,
            fee,
            id,
            debt,
            off: false,
        });
    }
    fn new(t: &Trace<'_>, lo: usize, hi: usize, c: &Options) -> Self {
        let mut points = vec![0, t.p.ops.len() + 1];
        let mut values = vec![];
        for (v, &z) in t.p.tiers.iter().enumerate() {
            if z != lo && z != hi {
                continue;
            }
            let (a, b, _) = t.live[v];
            points.extend([a, b]);
            if b - a >= c.gates.life {
                values.push(v)
            }
        }
        points.sort_unstable();
        points.dedup();
        let n = points.len();
        let mut net = Self {
            lo,
            hi,
            points,
            edges: vec![],
            graph: vec![vec![]; n],
            dist: vec![0; n],
            prev: vec![NONE; n],
            mark: vec![NONE; n],
            active: vec![false; n],
            queue: VecDeque::new(),
        };
        for v in values {
            let (a, b, count) = t.live[v];
            let u = net.points.binary_search(&a).unwrap();
            let w = net.points.binary_search(&b).unwrap();
            let fee = (count * c.chains.weight * (hi - lo)) as i64;
            if t.p.tiers[v] == lo {
                net.arc(u, w, fee, v, 0)
            } else {
                net.arc(w, u, -fee, v, 0)
            }
        }
        for i in 0..n - 1 {
            let a = net.points[i];
            let gap = net.points[i + 1] - a;
            for (tier, u, v, bit) in [(lo, i, i + 1, 1), (hi, i + 1, i, 2)] {
                if t.room[a][tier] > 0 {
                    net.arc(u, v, 0, NONE, 0)
                } else if gap <= c.gates.length && c.gates.side & bit != 0 {
                    net.arc(u, v, gap as i64, NONE, tier)
                }
            }
        }
        net
    }
    fn extract(&mut self) -> Option<Vec<usize>> {
        self.mark.fill(NONE);
        for i in 0..self.graph.len() {
            let mut j = i;
            while self.mark[j] == NONE && self.prev[j] != NONE {
                self.mark[j] = i;
                j = self.edges[self.prev[j]].from;
            }
            if self.mark[j] != i {
                continue;
            }
            let root = j;
            let mut path = vec![];
            loop {
                path.push(self.prev[j]);
                j = self.edges[self.prev[j]].from;
                if j == root {
                    break;
                }
            }
            assert!(path.iter().map(|&id| self.edges[id].fee).sum::<i64>() < 0);
            return Some(path);
        }
        None
    }
    fn find(&mut self, stats: &mut Stats, r: &mut Rng, shuffle: bool) -> Option<Vec<usize>> {
        stats.attempts += 1;
        self.dist.fill(0);
        self.prev.fill(NONE);
        self.active.fill(true);
        self.queue.clear();
        let n = self.graph.len();
        let mut budget = n;
        if shuffle {
            let k = r.draw(n);
            self.queue.extend((0..n).rev().map(|i| (i + k) % n));
        } else {
            self.queue.extend((0..n).rev())
        }
        while let Some(u) = self.queue.pop_front() {
            self.active[u] = false;
            stats.work += 1;
            for j in 0..self.graph[u].len() {
                let id = self.graph[u][j];
                let e = self.edges[id];
                let price = self.dist[u] + e.fee;
                if e.off || self.dist[e.to] <= price {
                    continue;
                }
                self.prev[e.to] = id;
                self.dist[e.to] = price;
                if !self.active[e.to] {
                    self.active[e.to] = true;
                    if self.queue.front().is_some_and(|&j| self.dist[j] > price) {
                        self.queue.push_front(e.to)
                    } else {
                        self.queue.push_back(e.to)
                    }
                }
                budget -= 1;
                if budget == 0 {
                    if let Some(path) = self.extract() {
                        return Some(path);
                    }
                    budget = n;
                }
            }
        }
        None
    }
    fn deal(&self, t: &Trace<'_>, path: &[usize]) -> Deal {
        let mut moves = vec![];
        let mut loss = vec![];
        let mut gain = 0;
        for &idx in path {
            let e = self.edges[idx];
            if e.id != NONE {
                let z = t.p.tiers[e.id];
                let new = self.lo + self.hi - z;
                moves.push((e.id, new));
                gain += (z as i32 - new as i32) * t.live[e.id].2 as i32;
            } else if e.debt != 0 {
                let start = self.points[e.from.min(e.to)];
                let end = self.points[e.from.max(e.to)];
                loss.push((start, end, e.debt));
            }
        }
        moves.sort_unstable();
        loss.sort_unstable();
        let mut deficit = Vec::<Range>::new();
        let mut duration = 0;
        for (a, b, tier) in loss {
            duration += b - a;
            if let Some(last) = deficit.last_mut() {
                if last.tier == tier && last.b == a {
                    last.b = b;
                    continue;
                }
            }
            deficit.push(Range { a, b, tier });
        }
        Deal {
            moves,
            deficit,
            gain,
            duration,
        }
    }
    fn suppress(&mut self, path: &[usize], c: &Options, r: &mut Rng) {
        if c.chains.ban == 3 {
            for &i in path {
                if self.edges[i].debt != 0 || self.edges[i].id != NONE {
                    self.edges[i].off = true
                }
            }
            return;
        }
        let mut options = vec![];
        for &i in path {
            let e = self.edges[i];
            if e.debt > 0 && c.chains.ban != 2 || e.id != NONE && c.chains.ban != 1 {
                options.push(i)
            }
        }
        let id = if options.is_empty() {
            r.pick(path)
        } else {
            r.pick(&options)
        };
        self.edges[id].off = true;
    }
}
pub(super) fn all(
    t: &Trace<'_>,
    ix: &Index,
    args: &Args,
    c: &Options,
    stats: &mut Stats,
) -> Vec<Deal> {
    let mut list = vec![];
    let mut rng = Rng(args.cfg.seed);
    let mut seen = std::collections::BTreeSet::new();
    for lo in c.gates.low..c.gates.high {
        for hi in lo + 1..=(lo + c.gates.distance).min(c.gates.high) {
            let mut net = Network::new(t, lo, hi, c);
            stats.pairs += 1;
            for _ in 0..c.chains.attempts {
                let Some(path) = net.find(stats, &mut rng, c.shuffle) else {
                    break;
                };
                let q = net.deal(t, &path);
                net.suppress(&path, c, &mut rng);
                stats.cycles += 1;
                if q.deficit.is_empty() {
                    stats.unchanged += 1;
                    continue;
                }
                if q.deficit.len() < c.chains.min {
                    stats.single += 1;
                    continue;
                }
                if q.deficit.len() > c.chains.max
                    || q.deficit.iter().any(|d| d.b - d.a > c.gates.length)
                {
                    stats.over += 1;
                    continue;
                }
                let range_ok = q.deficit.iter().all(|d| {
                    let a = ix.rank[d.a];
                    let b = ix.rank[d.b.min(t.p.ops.len())].min(4095);
                    a >= args.from && b < args.to && !targets::intersects(a, b + 1, c)
                });
                if !range_ok
                    || q.moves.len() < c.gates.min_moves
                    || q.gain < c.gates.min_gain
                    || q.deficit.last().unwrap().b - q.deficit[0].a < c.gates.extend
                {
                    stats.short += 1;
                    continue;
                }
                if seen.insert(q.moves.clone()) {
                    list.push(q)
                }
            }
        }
    }
    list.sort_by_key(|d| {
        (
            d.duration * 100 / d.gain as usize,
            d.deficit.len(),
            d.moves.len(),
        )
    });
    if c.shuffle {
        rng.shuffle(&mut list)
    }
    list
}
