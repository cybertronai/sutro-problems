//! Lift a product and any immediate chain of consumer additions. Search
//! gaps next to other products reading the same logical input, even if a
//! different alias was live there. The receiving and vacated windows can
//! be far apart. Both share one global allocation and score objective.
use crate::{Bounds, Config, Life, Prices, N};
use sutro16::{Code, Program};

pub struct Index {
    tags: Vec<u32>,
    lives: Vec<Life>,
    aliases: Vec<Vec<usize>>,
    uses: Vec<Vec<usize>>,
    peers: Vec<Vec<usize>>,
}

#[derive(Clone, Copy)]
struct Plan {
    i: usize,
    width: usize,
    gap: usize,
    raw: [usize; 2],
}

impl Index {
    pub fn new(p: &Program) -> Result<Self, String> {
        let tags = p.tags()?;
        let lives = p.lives();
        let mut aliases = vec![vec![]; N];
        let mut peers = vec![vec![]; N];
        let mut uses = vec![vec![]; tags.len()];
        for (v, &tag) in tags.iter().enumerate() {
            if tag >> 31 != 0 {
                aliases[tag as usize % N].push(v)
            }
        }
        for (i, op) in p.ops.iter().enumerate() {
            uses[op.a].push(i + 1);
            if op.code != Code::Copy {
                uses[op.b].push(i + 1);
            }
            if op.code == Code::Mul {
                peers[tags[op.a] as usize % N].push(i);
                peers[tags[op.b] as usize % N].push(i);
            }
        }
        for &v in &p.outputs {
            uses[v].push(p.ops.len() + 1);
        }
        Ok(Self {
            tags,
            lives,
            aliases,
            uses,
            peers,
        })
    }

    fn width(p: &Program, i: usize) -> usize {
        let mut w = 1;
        while w < 4 && i + w < p.ops.len() {
            let op = p.ops[i + w];
            if op.code != Code::Add || ![op.a, op.b].contains(&(N + i + w - 1)) {
                break;
            }
            w += 1;
        }
        w
    }

    fn plan(&self, p: &Program, i: usize, width: usize, gap: usize) -> Option<Plan> {
        if i >= p.ops.len()
            || p.ops[i].code != Code::Mul
            || width == 0
            || width > Self::width(p, i)
            || gap > p.ops.len()
            || (i..=i + width).contains(&gap)
        {
            return None;
        }
        let mut raw = [p.ops[i].a, p.ops[i].b];
        for v in &mut raw {
            let old = *v;
            if self.lives[old].2 > 1 {
                if let Some(q) = self.aliases[self.tags[old] as usize % N]
                    .iter()
                    .copied()
                    .filter(|&x| self.lives[x].0 <= gap && gap < self.lives[x].1)
                    .min_by_key(|&x| (p.tiers[x], x != old, x))
                {
                    *v = q;
                }
            }
            if self.lives[*v].0 > gap {
                return None;
            }
        }
        for j in i..i + width {
            if self.uses[N + j].iter().any(|&t| t > i + width && t <= gap) {
                return None;
            }
            if j > i {
                let op = p.ops[j];
                if [op.a, op.b]
                    .iter()
                    .any(|&x| x < N + i && self.lives[x].0 > gap)
                {
                    return None;
                }
            }
        }
        Some(Plan { i, width, gap, raw })
    }

    /// Score on the old timeline, compressing packet-internal cuts.
    /// This ranks trials only. The integer search uses the exact edges.
    fn estimate(&self, p: &Program, r: &Prices, plan: Plan) -> f64 {
        let Plan { i, width, gap, raw } = plan;
        let mut touched = vec![];
        let mut new_uses = vec![];
        for j in i..i + width {
            let op = p.ops[j];
            touched.extend([N + j, op.a, op.b]);
            if i == j {
                new_uses.extend(raw);
            } else {
                new_uses.extend([op.a, op.b]);
            }
        }
        touched.extend(raw);
        touched.sort_unstable();
        touched.dedup();
        let mut gain = 0.;
        for v in touched {
            let mut end = 0;
            let mut count = 0;
            for &t in &self.uses[v] {
                if t <= i || t > i + width {
                    end = end.max(t);
                    count += 1;
                }
            }
            for &x in &new_uses {
                if x == v {
                    end = end.max(gap);
                    count += 1;
                }
            }
            let begin = if (N + i..N + i + width).contains(&v) {
                gap
            } else {
                self.lives[v].0
            };
            debug_assert!(count > 0 && begin <= end);
            gain += r.cheapest(self.lives[v]) - r.cheapest((begin, end, count));
        }
        gain
    }

    /// A balanced exchange retains every intermediate operation index.
    /// Both packets must have legal suppliers at the receiving position.
    pub fn exchange(
        &self,
        p: &Program,
        i: usize,
        width: usize,
        j: usize,
        c: &Config,
    ) -> Result<(Program, Vec<Bounds>), String> {
        if j.saturating_add(width) > p.ops.len() || i.saturating_add(width) >= j {
            return Err("invalid displacement".into());
        }
        let a = self
            .plan(p, i, width, j + width)
            .ok_or("dependent operations")?;
        let b = self.plan(p, j, width, i).ok_or("dependent operations")?;
        let mut q = p.clone();
        for plan in [a, b] {
            q.ops[plan.i].a = plan.raw[0];
            q.ops[plan.i].b = plan.raw[1];
        }
        let ids = (j..j + width)
            .chain(i + width..j)
            .chain(i..i + width)
            .collect::<Vec<_>>();
        crate::order::Order::apply((i, j + width), &mut q, &ids);
        q.tags().map_err(|_| "dependent operations")?;
        if q.lives().iter().any(|life| life.2 == 0) {
            return Err("dependent operations".into());
        }
        let mut windows = [i, j]
            .map(|at| (at.saturating_sub(1), (at + width + 1).min(q.ops.len())))
            .to_vec();
        if windows[0].1.saturating_add(2 * c.margin) >= windows[1].0 {
            windows[0].1 = windows[1].1;
            windows.pop();
        }
        Ok((q, windows))
    }

    pub fn candidates(&self, p: &Program, r: &Prices, c: &Config) -> Vec<String> {
        let mut best = vec![];
        for (i, op) in p.ops.iter().enumerate() {
            if op.code != Code::Mul {
                continue;
            }
            let mut gaps = vec![];
            for v in [op.a, op.b] {
                for &j in &self.peers[self.tags[v] as usize % N] {
                    if j.abs_diff(i) <= c.reach + 4 {
                        if c.exchange {
                            gaps.push(j);
                        } else {
                            gaps.extend([j, j + 1, j + Self::width(p, j)]);
                        }
                    }
                }
            }
            gaps.sort_unstable();
            gaps.dedup();
            let mut options = vec![];
            for width in 1..=Self::width(p, i) {
                if c.jump_kind == 1 && width != 1 || c.jump_kind == 2 && width == 1 {
                    continue;
                }
                for &gap in &gaps {
                    if c.exchange {
                        let j = gap;
                        if j <= i + width
                            || j - i < c.minimum
                            || j - i > c.reach
                            || width > Self::width(p, j)
                        {
                            continue;
                        }
                        if let (Some(a), Some(b)) =
                            (self.plan(p, i, width, j + width), self.plan(p, j, width, i))
                        {
                            let gain = self.estimate(p, r, a) + self.estimate(p, r, b);
                            options.push((gain, i, width, j));
                        }
                        continue;
                    }
                    let dist = if gap < i {
                        i - gap
                    } else {
                        gap.saturating_sub(i + width)
                    };
                    if dist < c.minimum || dist > c.reach {
                        continue;
                    }
                    if let Some(plan) = self.plan(p, i, width, gap) {
                        options.push((self.estimate(p, r, plan), i, width, gap));
                    }
                }
            }
            options.sort_by(|x, y| y.0.total_cmp(&x.0).then(y.2.cmp(&x.2)).then(x.3.cmp(&y.3)));
            best.extend(options.into_iter().take(c.per_site));
        }
        best.sort_by(|x, y| y.0.total_cmp(&x.0).then(y.2.cmp(&x.2)).then(x.1.cmp(&y.1)));
        let kind = if c.exchange { "swap" } else { "jump" };
        best.into_iter()
            .map(|(_, i, w, g)| format!("{kind},{i},{w},{g}"))
            .collect()
    }
    pub fn apply(
        &self,
        p: &Program,
        r: &Prices,
        i: usize,
        width: usize,
        gap: usize,
        c: &Config,
    ) -> Result<(Program, Vec<Bounds>, Prices), String> {
        let plan = self.plan(p, i, width, gap).ok_or("dependent operations")?;
        let mut q = p.clone();
        q.ops[i].a = plan.raw[0];
        q.ops[i].b = plan.raw[1];
        let next = if gap < i { gap } else { gap - width };
        let by = next as i32 - i as i32;
        let (q, _) = crate::mutate::shift(&q, i, width, by)?;
        let hole = i + usize::from(next < i) * width;
        let hole_lo = hole.saturating_sub(1).min(q.ops.len() - 2);
        let mut regions = vec![
            (next.saturating_sub(1), (next + width + 1).min(q.ops.len())),
            (hole_lo, hole_lo + 2),
        ];
        regions.sort_unstable();
        if regions[0].1.saturating_add(2 * c.margin) >= regions[1].0 {
            regions[0].1 = regions[0].1.max(regions[1].1);
            regions.pop();
        }
        let mut prefix = r.prefix.clone();
        prefix.drain(i + 1..=i + width);
        let a = prefix[next];
        let b = prefix[next + 1];
        for j in 1..=width {
            let f = j as f64 / (width + 1) as f64;
            prefix.insert(next + j, std::array::from_fn(|z| a[z] + f * (b[z] - a[z])));
        }
        Ok((q, regions, Prices { prefix }))
    }
}

/// A raw input can have several aliases. Force a block of reads from one
/// alias to another whose last read was earlier, so its original lifetime
/// can no longer supply those reads. Reorder the old and new endpoints
/// together. This crosses the boundary of Bindings' live-alias pool.
impl Index {
    pub fn revives(&self, rents: &Prices, c: &Config) -> Vec<String> {
        let mut selected = vec![];
        for pool in &self.aliases {
            for &src in pool {
                let t = &self.uses[src];
                if t.len() < 2 {
                    continue;
                }
                let (a, b, w) = self.lives[src];
                for &dst in pool {
                    if src == dst {
                        continue;
                    }
                    let (u, v, k) = self.lives[dst];
                    if b <= v {
                        continue;
                    }
                    let base = rents.cheapest((u, v, k)) + rents.cheapest((a, b, w));
                    let mut group = vec![];
                    for (left, &i) in t.iter().enumerate() {
                        if i <= v {
                            continue;
                        }
                        for (right, &j) in t.iter().enumerate().skip(left) {
                            if j - v < c.minimum || j - v > c.reach {
                                continue;
                            }
                            let count = right + 1 - left;
                            if count == w {
                                continue;
                            }
                            let end = if j == b { t[left - 1] } else { b };
                            let net = base
                                - rents.cheapest((u, j, k + count))
                                - rents.cheapest((a, end, w - count));
                            group.push((net, count, src, dst, i - 1, j - 1));
                        }
                    }
                    group.sort_by(|x, y| {
                        y.0.total_cmp(&x.0).then(y.1.cmp(&x.1)).then(x.5.cmp(&y.5))
                    });
                    selected.extend(group.into_iter().take(c.per_site));
                }
            }
        }
        selected.sort_by(|x, y| y.0.total_cmp(&x.0).then(y.1.cmp(&x.1)).then(x.2.cmp(&y.2)));
        selected
            .into_iter()
            .map(|(_, _, s, d, i, j)| format!("revive,{s},{d},{i},{j}"))
            .collect()
    }
    pub fn revive(
        &self,
        p: &Program,
        src: usize,
        dst: usize,
        range: Bounds,
        c: &Config,
    ) -> Result<(Program, Vec<Bounds>), String> {
        let (i, j) = range;
        if src >= self.tags.len()
            || dst >= self.tags.len()
            || src == dst
            || self.tags[src] >> 31 == 0
            || self.tags[src] != self.tags[dst]
            || i > j
            || i < self.lives[dst].1
            || j >= p.ops.len()
            || !self.uses[src].contains(&(i + 1))
            || !self.uses[src].contains(&(j + 1))
        {
            return Err("invalid revival".into());
        }
        let end = self.uses[src]
            .iter()
            .rev()
            .copied()
            .find(|&x| x <= i || x > j + 1)
            .ok_or("invalid revival")?;
        let mut q = p.clone();
        for op in &mut q.ops[i..=j] {
            if op.a == src {
                op.a = dst;
            }
            if op.b == src {
                op.b = dst;
            }
        }
        q.tags()?;
        let mut points = vec![self.lives[dst].1, j + 1];
        if end != self.lives[src].1 {
            points.push(end);
        }
        points.sort_unstable();
        let mut regions = Vec::<Bounds>::new();
        for point in points {
            let at = point.saturating_sub(1).min(q.ops.len() - 2);
            if let Some(last) = regions.last_mut() {
                if at <= last.1 + 2 * c.margin {
                    last.1 = at + 2;
                    continue;
                }
            }
            regions.push((at, at + 2));
        }
        Ok((q, regions))
    }
}
