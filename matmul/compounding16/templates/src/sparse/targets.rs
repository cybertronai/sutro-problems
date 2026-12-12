//! Candidate regions are sorted by a concrete source of excess charge.
//! Two final multiplies at tier z can potentially use a copy to tier 1,
//! reducing 2z to z+2. A multiply next to an alias transfer can sometimes
//! use that same transfer, at the price of changing when the slot is needed.
use super::*;

#[derive(Clone, Debug)]
pub(super) struct Target {
    pub v: usize,
    pub first: usize,
    pub last: usize,
    pub kind: &'static str,
    pub near: usize,
    pub benefit: i32,
    pub labels: Vec<usize>,
    pub pattern: slab::Pattern,
    pub gate: Option<usize>,
    pub anchor: Option<(usize, usize)>,
}
fn distance(i: usize) -> usize {
    [0, 640, 1280, 2048, 2816, 3456, 4096]
        .into_iter()
        .map(|b| i.abs_diff(b))
        .min()
        .unwrap()
}
fn label(t: &Trace<'_>, i: usize) -> usize {
    (t.tags[i + N] >> 16) as usize
}
pub(super) fn intersects(a: usize, b: usize, c: &Options) -> bool {
    a < c.exclude.1 && b > c.exclude.0
}
impl Target {
    pub fn all(t: &Trace<'_>, ix: &Index, args: &Args, c: &Options) -> Vec<Self> {
        if matches!(c.kind.as_str(), "spill" | "coupled") {
            return spill::all(t, ix, args, c);
        }
        if c.kind == "arch" {
            return arches::all(t, ix, args, c);
        }
        if c.kind == "sum" {
            return pending::all(t, ix, args, c);
        }
        if matches!(c.kind.as_str(), "slab" | "absolute") {
            return slab::all(t, args, c);
        }
        let mut list = vec![];
        for (v, uses) in ix.reads.iter().enumerate() {
            let z = t.p.tiers[v] as i32;
            if t.tags[v] >> 31 == 0
                || z < c.min_tier as i32 && c.kind != "release"
                || uses.len() < 2
            {
                continue;
            }
            let hi = uses.len();
            for pair in uses[hi.saturating_sub(c.depth + 1)..].windows(2) {
                let a = pair[0];
                let b = pair[1];
                let first = ix.rank[a];
                let last = ix.rank[b] + usize::from(t.p.ops[b].code == Code::Mul);
                if first < args.from
                    || first >= args.to
                    || last <= first
                    || last - first > c.gap
                    || intersects(first, last, c)
                {
                    continue;
                }
                let mut labels = vec![];
                for op in [a, b] {
                    if t.p.ops[op].code == Code::Mul {
                        labels.push(label(t, op))
                    }
                }
                let near = distance(first).min(distance(last));
                let (kind, benefit) = match (t.p.ops[a].code, t.p.ops[b].code) {
                    (Code::Mul, Code::Mul) => ("mm", z - 2),
                    (Code::Mul, Code::Copy)
                        if c.kind == "release"
                            && z <= 2
                            && t.p.tiers[N + b] > z as usize
                            && t.live[v].1 == b + 1 =>
                    {
                        ("release", t.p.tiers[N + b].min(6) as i32 - z)
                    }
                    (Code::Mul, Code::Copy) => ("mc", z - (t.p.tiers[N + b] as i32).min(2)),
                    (Code::Copy, Code::Mul) => ("cm", z - (t.p.tiers[N + a] as i32).min(2)),
                    (Code::Copy, Code::Copy) if c.kind == "cc" => {
                        for i in [a, b] {
                            for &next in &ix.reads[N + i] {
                                if t.p.ops[next].code == Code::Mul {
                                    labels.push(label(t, next))
                                }
                            }
                        }
                        labels.sort_unstable();
                        labels.dedup();
                        if labels.is_empty() {
                            continue;
                        }
                        ("cc", z - 1)
                    }
                    _ => continue,
                };
                if !match c.kind.as_str() {
                    "all" => true,
                    "edge" => near <= c.edge,
                    "inner" => near > c.edge,
                    "copy" => kind != "mm",
                    s => kind == s,
                } {
                    continue;
                }
                list.push(Self {
                    v,
                    first,
                    last,
                    kind,
                    near,
                    benefit,
                    labels,
                    pattern: slab::Pattern::default(),
                    gate: None,
                    anchor: None,
                })
            }
        }
        let mut r = Rng(args.cfg.seed);
        if c.shuffle {
            r.shuffle(&mut list)
        } else {
            list.sort_by_key(|s| {
                (
                    (s.last - s.first) as i32 * 100 / s.benefit.max(1),
                    s.near,
                    s.first,
                )
            })
        }
        list.truncate(args.count);
        list
    }
    pub fn choose(
        &self,
        t: &Trace<'_>,
        attempt: usize,
        c: &Options,
        r: &mut Rng,
    ) -> Option<Selection> {
        let (left, right) = if attempt == 0 {
            (c.radius, c.radius)
        } else {
            (r.draw(c.radius + 1), r.draw(c.radius + 1))
        };
        let start = self.first.saturating_sub(left);
        let stop = (self.last + right).min(t.slots.len());
        if intersects(start, stop, c) {
            return None;
        }
        if self.kind == "arch" {
            return Some(Selection {
                start,
                stop,
                labels: self.labels.clone(),
            });
        }
        let mut freq = [0usize; 256];
        let mut sides = [false; N];
        let id = |v: usize| t.tags[v] as usize & 511;
        for &u in &t.slots[start..stop] {
            let out = label(t, u);
            freq[out] += 1;
            if self.labels.contains(&out) {
                let op = t.p.ops[u];
                sides[id(op.a)] = true;
                sides[id(op.b)] = true;
            }
        }
        let mut labels = self.labels.clone();
        let mut count = labels.iter().map(|&j| freq[j]).sum::<usize>();
        if count > c.active {
            return None;
        }
        let kind = if attempt == 0 { 0 } else { r.draw(7) };
        let mut extra = vec![];
        let mut scored = [0i32; 256];
        let mut seen = [false; 256];
        for i in start..stop {
            let u = t.slots[i];
            let out = label(t, u);
            if labels.contains(&out) {
                continue;
            }
            seen[out] = true;
            let op = t.p.ops[u];
            let shared = i32::from(sides[id(op.a)] || sides[id(op.b)]);
            let bill = (t.p.tiers[op.a] + t.p.tiers[op.b]) as i32;
            let dist = i.abs_diff(self.first).min(i.abs_diff(self.last - 1)) as i32;
            let rank = match kind {
                0 => 120 * shared + 2 * bill - dist,
                1 => 45 * shared + bill + r.draw(48) as i32,
                2 => r.draw(140) as i32,
                3 => 120 - 6 * dist + r.draw(20) as i32,
                4 => 10 * bill + r.draw(40) as i32,
                5 => 120 * shared + r.draw(100) as i32,
                _ => 0,
            };
            scored[out] = scored[out].max(rank);
        }
        if kind != 6 {
            for j in 0..256 {
                if seen[j] {
                    extra.push((std::cmp::Reverse(scored[j]), j))
                }
            }
            extra.sort_unstable();
            for (_, j) in extra {
                if count + freq[j] <= c.active {
                    labels.push(j);
                    count += freq[j]
                }
            }
        }
        labels.sort_unstable();
        Some(Selection {
            start,
            stop,
            labels,
        })
    }
}
