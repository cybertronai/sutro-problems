//! An integral complementary price field of minimum total variation.
//! Heights are feasible if h[v] <= h[u] + d on every constraint.
//! Raise a chosen set of vertices by one. Tight constraints are
//! implications v -> u. The change in |h[i]-h[i+1]| is a unary cost
//! if they differ and a cut cost of 1 if they agree.
//!
//! When no such move decreases variation the field is optimal. To see
//! this, compare any feasible h' with h and add a constant to h' so
//! d = h'-h is nonnegative. Every set {i: d[i] >= j} respects every
//! tight implication. Sum the one-step variation changes of these
//! sets. They sum exactly on equal neighbors, and lower-bound the
//! total change on unequal neighbors by convexity of absolute value.
use sutro16::Program;

#[derive(Clone, Copy)]
struct Arc {
    to: usize,
    cap: i32,
    fee: i32,
    open: bool,
    next: usize,
}
const END: usize = usize::MAX;
struct Graph {
    head: Vec<usize>,
    arcs: Vec<Arc>,
    level: Vec<usize>,
    queue: Vec<usize>,
    cursor: Vec<usize>,
    path: Vec<usize>,
}
impl Graph {
    fn new(n: usize) -> Self {
        Self {
            head: vec![END; n],
            arcs: Vec::with_capacity(n * 6),
            level: vec![END; n],
            queue: Vec::with_capacity(n),
            cursor: vec![END; n],
            path: Vec::with_capacity(n),
        }
    }
    fn clear(&mut self) {
        self.head.fill(END);
        self.arcs.clear();
    }
    fn edge(&mut self, a: usize, b: usize, cap: i32, back: i32) {
        for (u, to, w) in [(a, b, cap), (b, a, back)] {
            let next = self.head[u];
            self.head[u] = self.arcs.len();
            self.arcs.push(Arc {
                to,
                cap: w,
                next,
                fee: 0,
                open: true,
            });
        }
    }
    fn scan(&mut self, src: usize, sink: usize) -> bool {
        self.level.fill(END);
        self.queue.clear();
        self.level[src] = 0;
        self.queue.push(src);
        let mut i = 0;
        while i < self.queue.len() {
            let u = self.queue[i];
            i += 1;
            if self.level[u] >= self.level[sink] {
                break;
            }
            let mut k = self.head[u];
            while k != END {
                let arc = self.arcs[k];
                if arc.cap > 0 && arc.open && self.level[arc.to] == END {
                    self.level[arc.to] = self.level[u] + 1;
                    self.queue.push(arc.to);
                }
                k = arc.next;
            }
        }
        self.level[sink] != END
    }
    fn augment(&mut self, src: usize, sink: usize) -> i32 {
        self.path.clear();
        let mut u = src;
        while u != sink {
            let mut k = self.cursor[u];
            while k != END {
                let arc = self.arcs[k];
                if arc.cap > 0 && arc.open && self.level[arc.to] == self.level[u] + 1 {
                    break;
                }
                k = arc.next;
            }
            self.cursor[u] = k;
            if k != END {
                self.path.push(k);
                u = self.arcs[k].to;
            } else if let Some(last) = self.path.pop() {
                self.level[u] = END;
                u = self.arcs[last ^ 1].to;
                self.cursor[u] = self.arcs[last].next;
            } else {
                return 0;
            }
        }
        let count = self.path.iter().map(|&i| self.arcs[i].cap).min().unwrap();
        for &i in &self.path {
            self.arcs[i].cap -= count;
            self.arcs[i ^ 1].cap += count;
        }
        count
    }
    fn cut(&mut self, src: usize, sink: usize) -> i32 {
        let mut total = 0;
        while self.scan(src, sink) {
            self.cursor.copy_from_slice(&self.head);
            loop {
                let sent = self.augment(src, sink);
                if sent == 0 {
                    break;
                }
                total += sent;
            }
        }
        total
    }
}

type Limits = Vec<(usize, usize, i32)>;
fn constraints(p: &Program, z: usize, w: usize, cap: Option<i32>) -> Limits {
    let n = p.ops.len() + 2;
    let mut lines = Vec::with_capacity(3 * n);
    let mut used = vec![[0i32; 2]; n];
    for (&tier, (a, b, r)) in p.tiers.iter().zip(p.lives()) {
        if tier != z && tier != w {
            continue;
        }
        let i = usize::from(tier == w);
        used[a][i] += 1;
        used[b][i] -= 1;
        let d = ((w - z) * r) as i32;
        lines.push(if i == 0 { (a, b, d) } else { (b, a, -d) });
    }
    let mut load = [0i32; 2];
    for (i, &delta) in used[..n - 1].iter().enumerate() {
        for (k, tier) in [z, w].into_iter().enumerate() {
            load[k] += delta[k];
            let room = load[k] < (2 * tier - 1) as i32;
            if room || cap.is_some() {
                lines.push((i + k, i + 1 - k, if room { 0 } else { cap.unwrap() }));
            }
        }
    }
    lines
}

fn minimize(h: &mut [i32], lines: &Limits) -> usize {
    let n = h.len();
    let (src, sink) = (n, n + 1);
    let inf = 2 * n as i32 + 1;
    let mut g = Graph::new(n + 2);
    let mut delta = vec![0i32; n];
    let mut rounds = 0;
    loop {
        g.clear();
        delta.fill(0);
        for &(u, v, d) in lines {
            debug_assert!(h[v] <= h[u] + d);
            if h[v] == h[u] + d {
                g.edge(v, u, inf, 0);
            }
        }
        for i in 1..n {
            let dir = (h[i] - h[i - 1]).signum();
            if dir == 0 {
                g.edge(i - 1, i, 1, 1);
            } else {
                delta[i - 1] -= dir;
                delta[i] += dir;
            }
        }
        let mut base = 0;
        for (i, &v) in delta.iter().enumerate() {
            if v < 0 {
                base -= v;
                g.edge(src, i, -v, 0);
            } else if v > 0 {
                g.edge(i, sink, v, 0);
            }
        }
        let reduction = base - g.cut(src, sink);
        if reduction == 0 {
            return rounds;
        }
        let up = |i: usize| g.level[i] != END;
        let mut step = inf;
        for &(u, v, d) in lines {
            if up(v) && !up(u) {
                step = step.min(h[u] + d - h[v]);
            }
        }
        for i in 1..n {
            let d = h[i] - h[i - 1];
            if d > 0 && up(i - 1) && !up(i) {
                step = step.min(d);
            } else if d < 0 && up(i) && !up(i - 1) {
                step = step.min(-d);
            }
        }
        debug_assert!(step > 0 && step < inf);
        for (i, x) in h.iter_mut().enumerate() {
            if up(i) {
                *x += step;
            }
        }
        rounds += 1;
    }
}
/// Complementary price minimization can also be viewed as circulation.
/// Each height constraint has an unlimited arc costing its right-hand
/// side. Each adjacent pair carries up to one unit in either direction
/// for free. Saturate all negative reduced-cost arcs. As the input is
/// feasible, these are all free neighbor arcs. Restore conservation by
/// pushing on zero reduced-cost paths from excess to deficit. If no such
/// path remains, subtract distances to the nearest deficit from *all*
/// heights simultaneously. Feasibility persists and multiple disjoint
/// paths can open at once.
fn circulate(h: &mut [i32], lines: &Limits) -> usize {
    let n = h.len();
    let mut g = Graph::new(n + 2);
    let inf = 2 * n as i32 + 1;
    let mut load = vec![0i32; n];
    for &(u, v, d) in lines {
        debug_assert!(h[v] <= h[u] + d);
        g.edge(u, v, inf, 0);
        let id = g.arcs.len() - 2;
        g.arcs[id].fee = d;
        g.arcs[id + 1].fee = -d;
    }
    for i in 1..n {
        let f = (h[i] - h[i - 1]).signum();
        load[i - 1] -= f;
        load[i] += f;
        g.edge(i - 1, i, 1 - f, 1 + f);
    }
    let rounds = restore(&mut g, h, &load).expect("residual reduction of a circulation");
    debug_assert!(lines.iter().all(|&(u, v, d)| h[v] <= h[u] + d));
    rounds
}

fn restore(g: &mut Graph, h: &mut [i32], load: &[i32]) -> Option<usize> {
    let n = h.len();
    let (src, sink) = (n, n + 1);
    let edges = g.arcs.len();
    let mut left = 0;
    for (i, &w) in load.iter().enumerate() {
        if w > 0 {
            left += w;
            g.edge(src, i, w, 0);
        } else if w < 0 {
            g.edge(i, sink, -w, 0);
        }
    }
    let mut d = vec![i32::MAX; n];
    let mut queued = vec![false; n];
    let mut queue = std::collections::VecDeque::with_capacity(n);
    let mut rounds = 0;
    while left > 0 {
        d.fill(i32::MAX);
        let mut j = g.head[sink];
        while j != END {
            if g.arcs[j ^ 1].cap > 0 {
                let v = g.arcs[j].to;
                d[v] = 0;
                queued[v] = true;
                queue.push_back(v);
            }
            j = g.arcs[j].next;
        }
        while let Some(u) = queue.pop_front() {
            queued[u] = false;
            let mut j = g.head[u];
            while j != END {
                let rev = g.arcs[j ^ 1];
                let v = g.arcs[j].to;
                if j < edges && rev.cap > 0 {
                    let cost = rev.fee + h[v] - h[u];
                    debug_assert!(cost >= 0);
                    let cand = d[u] + cost;
                    if cand < d[v] {
                        d[v] = cand;
                        if !queued[v] {
                            queued[v] = true;
                            if queue.front().is_some_and(|&a| d[a] > cand) {
                                queue.push_front(v);
                            } else {
                                queue.push_back(v);
                            }
                        }
                    }
                }
                j = g.arcs[j].next;
            }
        }
        let max = d
            .iter()
            .copied()
            .filter(|&v| v < i32::MAX)
            .max()
            .unwrap_or(0);
        for (x, v) in h.iter_mut().zip(&d) {
            *x -= (*v).min(max);
        }
        for pair in g.arcs[..edges].chunks_exact_mut(2) {
            let open = h[pair[1].to] + pair[0].fee == h[pair[0].to];
            pair[0].open = open;
            pair[1].open = open;
        }
        let push = g.cut(src, sink);
        if push == 0 {
            return None;
        }
        left -= push;
        rounds += 1;
    }
    Some(rounds)
}
/// A two-way residual network for reusing a complementary field on an
/// edited schedule. Initial residual costs must be nonnegative. Every
/// node imbalance is a fixed supply (positive) or demand (negative).
pub struct Transport(Graph);
impl Transport {
    pub fn new(n: usize) -> Self {
        Self(Graph::new(n + 2))
    }
    /// Add a residual pair. The reverse cost is the negative of fee.
    pub fn edge(&mut self, a: usize, b: usize, cap: i32, back: i32, fee: i32) -> usize {
        let g = &mut self.0;
        assert!(a < g.head.len() - 2 && b < g.head.len() - 2 && cap >= 0 && back >= 0);
        let id = g.arcs.len();
        g.edge(a, b, cap, back);
        g.arcs[id].fee = fee;
        g.arcs[id + 1].fee = -fee;
        id / 2
    }
    /// Cost of one unit of additional flow is fee + h[u] - h[v].
    /// Returns final forward residual capacities and the round count.
    pub fn settle(mut self, h: &mut [i32], load: &[i32]) -> Option<(Vec<i32>, usize)> {
        let n = h.len();
        if self.0.head.len() != n + 2 || load.len() != n || load.iter().sum::<i32>() != 0 {
            return None;
        }
        let edges = self.0.arcs.len();
        for pair in self.0.arcs.chunks_exact(2) {
            let reduced = pair[0].fee + h[pair[1].to] - h[pair[0].to];
            if reduced < 0 && pair[0].cap > 0 || reduced > 0 && pair[1].cap > 0 {
                return None;
            }
        }
        let steps = restore(&mut self.0, h, load)?;
        let spare = self.0.arcs[..edges]
            .chunks_exact(2)
            .map(|p| p[0].cap)
            .collect();
        Some((spare, steps))
    }
}

/// Minimize total price variation for a given complementary field.
/// The optional cap bounds each step. Set faster to use circulation,
/// or clear it for successive cuts. The initial field must satisfy
/// complementarity and the requested cap.
pub fn minimize_prices(
    p: &Program,
    z: usize,
    w: usize,
    cap: Option<i32>,
    faster: bool,
    a: &mut [i32],
    b: &mut [i32],
) -> usize {
    let limits = constraints(p, z, w, cap);
    let mut h = a
        .iter()
        .zip(b.iter())
        .map(|(&x, &y)| x - y)
        .collect::<Vec<_>>();
    assert!(a.len() == b.len() && a.len() == p.ops.len() + 2 && a[0] == 0 && b[0] == 0);
    assert!(limits.iter().all(|&(u, v, d)| h[v] <= h[u] + d));
    let rounds = if faster {
        circulate(&mut h, &limits)
    } else {
        minimize(&mut h, &limits)
    };
    for i in 1..h.len() {
        a[i] = a[i - 1] + (h[i] - h[i - 1]).max(0);
        b[i] = b[i - 1] + (h[i - 1] - h[i]).max(0);
    }
    rounds
}

/// Prefer the span-ramp solution when optimal. If no bounded ramp has
/// zero gap, keep the best available field without changing its gap.
pub fn smooth_circulation(p: &Program, z: usize, w: usize) -> (Vec<i32>, Vec<i32>) {
    let mut r = super::Prices::smooth_span(p, z, w).expect("valid marginal tiers");
    if r.gap != 0 {
        r = super::Prices::smooth_min(p, z, w).expect("valid marginal tiers");
    }
    if r.gap == 0 {
        let slope = (w - z) as i32;
        let fits = r
            .low
            .windows(2)
            .chain(r.high.windows(2))
            .all(|v| v[1] - v[0] <= slope);
        minimize_prices(
            p,
            z,
            w,
            fits.then_some(slope),
            true,
            &mut r.low,
            &mut r.high,
        );
    }
    (r.low, r.high)
}

/// Minimize variation on the active endpoints only. A stretch without
/// any pooled birth or retirement has constant occupancy. Its optimal
/// variation is the absolute height difference of its two ends. A
/// per-cut slope cap becomes a bound proportional to stretch length.
/// When both tiers have room the two endpoint heights coincide and
/// can be identified. Reconstruction allocates the steps as late as
/// possible (0), evenly (1), or as early as possible (2).
pub fn compact_prices(
    p: &Program,
    z: usize,
    w: usize,
    cap: Option<i32>,
    placement: usize,
    a: &mut [i32],
    b: &mut [i32],
) -> usize {
    let n = p.ops.len() + 2;
    assert!(a.len() == n && b.len() == n && a[0] == 0 && b[0] == 0 && z > 0 && z < w);
    if a[n - 1] + b[n - 1] == 0 {
        return 0;
    }
    let mut present = vec![false; n];
    let mut diff = vec![[0i32; 2]; n];
    present[0] = true;
    present[n - 1] = true;
    let mut lines = Vec::new();
    for (&tier, (l, r, reads)) in p.tiers.iter().zip(p.lives()) {
        if tier != z && tier != w {
            continue;
        }
        let j = usize::from(tier == w);
        let d = ((w - z) * reads) as i32;
        present[l] = true;
        present[r] = true;
        diff[l][j] += 1;
        diff[r][j] -= 1;
        lines.push(if j == 0 { (l, r, d) } else { (r, l, -d) });
    }
    let edges = lines.len();
    let mut rank = vec![0; n];
    let mut h = vec![0i32];
    let slots = [(2 * z - 1) as i32, (2 * w - 1) as i32];
    let mut used = [0i32; 2];
    let mut l = 0;
    for r in 1..n {
        if !present[r] {
            continue;
        }
        for k in 0..2 {
            used[k] += diff[l][k];
        }
        let tight = [used[0] == slots[0], used[1] == slots[1]];
        let v = h.len() - 1;
        if tight[0] || tight[1] {
            h.push(a[r] - b[r]);
            for (k, &full) in tight.iter().enumerate() {
                if full && cap.is_none() {
                    continue;
                }
                let bound = if full {
                    cap.unwrap() * (r - l) as i32
                } else {
                    0
                };
                lines.push((v + k, v + 1 - k, bound));
            }
        } else {
            debug_assert_eq!(a[r] - b[r], h[v]);
        }
        rank[r] = h.len() - 1;
        l = r;
    }
    for (x, y, _) in &mut lines[..edges] {
        *x = rank[*x];
        *y = rank[*y];
    }
    lines.retain(|&(x, y, d)| x != y || d < 0);
    assert!(lines.iter().all(|&(u, v, d)| h[v] <= h[u] + d));
    let rounds = circulate(&mut h, &lines);
    let mut l = 0;
    for r in 1..n {
        if !present[r] {
            continue;
        }
        let delta = h[rank[r]] - h[rank[l]];
        let amount = delta.abs();
        let limit = cap.unwrap_or(amount);
        let width = (r - l) as i32;
        for i in l + 1..=r {
            let passed = (i - l) as i32;
            let share = match placement {
                1 => {
                    ((i64::from(amount) * i64::from(passed) + i64::from(width) / 2)
                        / i64::from(width)) as i32
                }
                2 => amount.min(limit * passed),
                _ => 0.max(amount - limit * (width - passed)),
            };
            a[i] = a[l] + if delta > 0 { share } else { 0 };
            b[i] = b[l] + if delta < 0 { share } else { 0 };
        }
        l = r;
    }
    rounds
}

#[cfg(test)]
mod tests {
    use super::*;
    fn tv(h: &[i32]) -> i32 {
        h.windows(2).map(|p| (p[1] - p[0]).abs()).sum()
    }
    #[test]
    fn exact_against_all_small_height_assignments() {
        let mut seed = 193u64;
        let mut draw = |n: usize| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            (seed >> 32) as usize % n
        };
        let mut improved = 0;
        for n in 3..=6 {
            for _ in 0..128 {
                let mut h = vec![0];
                let mut lines = vec![];
                for i in 1..n {
                    h.push(draw(4) as i32);
                    lines.extend([(0, i, 3), (i, 0, 0)]);
                }
                for _ in 0..n * 3 {
                    let u = draw(n);
                    let v = draw(n);
                    if u != v {
                        lines.push((u, v, h[v] - h[u] + draw(3) as i32));
                    }
                }
                let mut best = tv(&h);
                let mut other = vec![0; n];
                for mask in 0..1usize << (2 * n - 2) {
                    for (i, y) in other[1..].iter_mut().enumerate() {
                        *y = (mask >> (i * 2) & 3) as i32;
                    }
                    if lines.iter().all(|&(u, v, d)| other[v] <= other[u] + d) {
                        best = best.min(tv(&other));
                    }
                }
                let mut second = h.clone();
                circulate(&mut second, &lines);
                assert_eq!(tv(&second), best);
                improved += usize::from(minimize(&mut h, &lines) > 0);
                assert!(lines.iter().all(|&(u, v, d)| h[v] <= h[u] + d));
                assert_eq!(tv(&h), best);
            }
        }
        assert!(improved > 200);
    }
    #[test]
    fn contracted_timeline_has_the_same_minimum_as_full_height_search() {
        let p = Program::parse(include_str!("../../../../seeds/best_62036.ir")).unwrap();
        let mut tested = 0;
        for z in [1, 2, 3, 7, 10, 20, 24, 28] {
            let base = super::super::Prices::smooth_span(&p, z, z + 1).unwrap();
            if base.gap != 0 {
                continue;
            }
            for cap in [Some(1), None] {
                let mut reference = base.clone();
                minimize_prices(
                    &p,
                    z,
                    z + 1,
                    cap,
                    true,
                    &mut reference.low,
                    &mut reference.high,
                );
                let value =
                    |q: &super::super::Prices| q.low.last().unwrap() + q.high.last().unwrap();
                for placement in 0..3 {
                    let mut field = base.clone();
                    compact_prices(
                        &p,
                        z,
                        z + 1,
                        cap,
                        placement,
                        &mut field.low,
                        &mut field.high,
                    );
                    let h = field
                        .low
                        .iter()
                        .zip(&field.high)
                        .map(|(&x, &y)| x - y)
                        .collect::<Vec<_>>();
                    assert!(constraints(&p, z, z + 1, cap)
                        .iter()
                        .all(|&(u, v, d)| h[v] <= h[u] + d));
                    assert_eq!(value(&field), value(&reference));
                    tested += 1;
                }
            }
        }
        assert!(tested >= 6);
    }
    #[test]
    fn pair_prices_retain_zero_gap_when_already_feasible() {
        let p = Program::parse(include_str!("../../../../seeds/best_62036.ir")).unwrap();
        let mut checked = 0;
        for z in [1, 2, 3, 7, 10, 20, 24, 28] {
            let base = super::super::Prices::smooth_span(&p, z, z + 1).unwrap();
            if base.gap == 0 {
                let smoother =
                    super::super::Prices::with_heights(&p, z, z + 1, smooth_circulation).unwrap();
                assert_eq!(smoother.gap, 0);
                assert!(
                    smoother.low.last().unwrap() + smoother.high.last().unwrap()
                        <= base.low.last().unwrap() + base.high.last().unwrap()
                );
                checked += 1;
            }
        }
        assert!(checked > 0);
    }
}
