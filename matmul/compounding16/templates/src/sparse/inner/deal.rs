//! Temporarily exchange one reserved input slot with another tier.
//! Either the second line makes the opposite exchange or a residual
//! path through unrelated operands pays its exact price.
use super::*;
use crate::outside::{Cut, Price, Router};
use std::cmp::Reverse;
#[derive(Clone, Copy, Debug, Ord, PartialOrd, Eq, PartialEq)]
pub(super) struct Offer {
    pub line: usize,
    pub v: usize,
    pub a: usize,
    pub b: usize,
    pub z: usize,
    pub dst: usize,
}
struct Keep {
    pair: [usize; 2],
}
impl Cut for Keep {
    fn bounds(&self) -> (usize, usize) {
        (0, 0)
    }
    fn slack(&self) -> bool {
        true
    }
    fn allows(&self, t: &Trace<'_>, v: usize) -> bool {
        let tag = t.tags[v] as usize;
        if tag >> 31 == 0 {
            return true;
        }
        let id = tag & 511;
        let k = if id < 256 { id % 16 } else { (id - 256) / 16 };
        !self.pair.contains(&k)
    }
}
impl Offer {
    pub fn all(
        t: &Trace<'_>,
        ix: &Index,
        pair: [usize; 2],
        c: &Options,
        args: &Args,
        r: &mut Rng,
    ) -> Vec<Self> {
        let p = &c.inner;
        let mut list = vec![];
        for line in 0..32 {
            let roots = pair.map(|k| {
                if line < 16 {
                    16 * line + k
                } else {
                    256 + 16 * k + line - 16
                }
            });
            let mut times = vec![];
            for id in roots {
                for &v in &ix.aliases[id] {
                    times.extend(ix.reads[v].iter().map(|&i| i + 1));
                }
            }
            times.sort_unstable();
            times.dedup();
            for id in roots {
                for &v in &ix.aliases[id] {
                    let z = t.p.tiers[v];
                    if z > p.tier {
                        continue;
                    }
                    let (lo, hi, n) = t.live[v];
                    let uses = &ix.reads[v];
                    let mut bounds = vec![lo];
                    bounds.extend(times.iter().copied().filter(|&x| lo < x && x <= hi));
                    for (i, &a) in bounds.iter().enumerate() {
                        for &b in &bounds[i + 1..] {
                            let last = ix.rank[b - 1];
                            if last < args.from
                                || last >= args.to
                                || targets::intersects(last, last + 1, c)
                            {
                                continue;
                            }
                            if p.shape == 0 && (a != lo || b != hi)
                                || p.shape == 1 && b != hi
                                || p.shape == 2 && a != lo
                            {
                                continue;
                            }
                            let reads =
                                uses.partition_point(|&j| j < b) - uses.partition_point(|&j| j < a);
                            for dst in z.saturating_sub(2).max(1)..=(z + 2).min(p.tier) {
                                if dst == z || p.sign & (1 << usize::from(dst > z)) == 0 {
                                    continue;
                                }
                                let head = usize::from(a == lo);
                                let tail = usize::from(b == hi);
                                let boost = if dst < z {
                                    4 * reads
                                } else {
                                    4 * (n - reads).min(4)
                                };
                                let priority = r.draw(48)
                                    + boost
                                    + 5 * (head + tail)
                                    + if z < 5 { 10 } else { 0 };
                                list.push((
                                    Reverse(priority),
                                    Offer {
                                        line,
                                        v,
                                        a,
                                        b,
                                        z,
                                        dst,
                                    },
                                ));
                            }
                        }
                    }
                }
            }
        }
        list.sort_unstable();
        list.into_iter().take(p.loans).map(|q| q.1).collect()
    }
    pub fn price(&self, t: &Trace<'_>, router: &mut Router, pair: [usize; 2]) -> Option<Price> {
        router.price(
            t,
            &Keep { pair },
            (self.a, self.b),
            (self.z, self.dst),
            false,
        )
    }
    pub fn details(&self, x: &Price) -> Value {
        json!({"line":self.line,"v":self.v,"from":self.a,"to":self.b,"old":self.z,"new":self.dst,"gain":x.gain,"moves":x.moves})
    }
}

#[derive(Clone, Copy, Debug, Ord, PartialOrd, Eq, PartialEq)]
pub(super) struct Exchange(pub Offer, pub Option<Offer>);
impl Exchange {
    pub fn all(
        t: &Trace<'_>,
        ix: &Index,
        pair: [usize; 2],
        c: &Options,
        args: &Args,
        r: &mut Rng,
    ) -> Vec<Self> {
        let p = &c.inner;
        if !p.linked {
            return Offer::all(t, ix, pair, c, args, r)
                .into_iter()
                .map(|a| Self(a, None))
                .collect();
        }
        let mut aliases = vec![];
        for line in 0..32 {
            for k in pair {
                let raw = if line < 16 {
                    16 * line + k
                } else {
                    256 + 16 * k + line - 16
                };
                for &v in &ix.aliases[raw] {
                    let z = t.p.tiers[v];
                    if z <= p.tier {
                        aliases.push((z, line, v));
                    }
                }
            }
        }
        aliases.sort_unstable();
        let mut list = vec![];
        for (i, &(z, x, u)) in aliases.iter().enumerate() {
            let (f, g, _) = t.live[u];
            for &(q, y, v) in &aliases[..i] {
                if x == y
                    || q == z
                    || z - q > p.distance
                    || p.sign & (1 << usize::from(x / 16 == y / 16)) == 0
                {
                    continue;
                }
                let (h, j, _) = t.live[v];
                let lo = f.max(h);
                let hi = g.min(j);
                if lo >= hi {
                    continue;
                }
                let mut times = vec![lo, hi];
                if p.shape != 0 {
                    for &d in ix.reads[u].iter().chain(&ix.reads[v]) {
                        if d + 1 > lo && d + 1 < hi {
                            times.push(d + 1)
                        }
                    }
                    times.sort_unstable();
                    times.dedup();
                }
                for (idx, &a) in times.iter().enumerate() {
                    for &b in &times[idx + 1..] {
                        let last = ix.rank[b - 1];
                        if last < args.from
                            || last >= args.to
                            || targets::intersects(last, last + 1, c)
                            || p.shape == 1 && b != hi
                            || p.shape == 2 && a != lo
                        {
                            continue;
                        }
                        let count = |v: usize| {
                            let s = &ix.reads[v];
                            s.partition_point(|&d| d < b) - s.partition_point(|&d| d < a)
                        };
                        let reads = count(u);
                        let lost = count(v);
                        if reads == 0 && lost == 0 {
                            continue;
                        }
                        let priority = r.draw(44) as i32
                            + 6 * (reads as i32 - lost as i32)
                            + 6 * i32::from(a == lo)
                            + 6 * i32::from(b == hi)
                            + 8 * i32::from(q <= 2);
                        let left = Offer {
                            line: x,
                            v: u,
                            a,
                            b,
                            z,
                            dst: q,
                        };
                        let right = Offer {
                            line: y,
                            v,
                            a,
                            b,
                            z: q,
                            dst: z,
                        };
                        list.push((Reverse(priority), Self(left, Some(right))));
                    }
                }
            }
        }
        list.sort_unstable();
        list.into_iter().take(p.loans).map(|x| x.1).collect()
    }
    pub fn details(&self, x: &Price) -> Value {
        let mut v = self.0.details(x);
        if let Some(y) = self.1 {
            v["peer"] = json!([y.line, y.v]);
        }
        v
    }
}
