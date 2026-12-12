//! Candidate exchanges at independently chosen cuts. A raw swap is legal
//! when one copy of each name is live and both trees have consumed the
//! same opposite lines. A reduction swap needs two live values with
//! identical sets of inner indices.
use super::{system::Bits, Options, Switch, AFTER, BEFORE};
use crate::{Trace, N};
use sutro16::{Code, Program};

pub(super) struct Labels {
    pub(super) raw: Vec<Vec<usize>>,
    pub(super) sums: Vec<Vec<usize>>,
    descendants: Vec<u16>,
}
impl Labels {
    pub fn new(t: &Trace<'_>, mask: usize) -> Self {
        let mut raw = vec![vec![]; N];
        let mut sums = vec![vec![]; 256];
        for (u, &tag) in t.tags.iter().enumerate() {
            if tag >> 31 != 0 {
                raw[(tag & 511) as usize].push(u);
            } else if t.reads[u]
                .first()
                .is_none_or(|&i| t.p.ops[i].code != Code::Copy)
            {
                // A copied partial can have several names. Use the last
                // one, whose sole consumer is an addition or the exit.
                sums[(tag >> 16) as usize].push(u);
            }
        }
        let mut labels = Self {
            raw,
            sums,
            descendants: vec![],
        };
        if mask & (super::BRANCH | super::BRANCH_ONLY | super::PICK | super::PICK_ONLY) != 0 {
            labels.descendants.resize(t.tags.len(), 0);
            for u in (0..t.tags.len()).rev() {
                if t.tags[u] >> 31 != 0 {
                    labels.descendants[u] = labels.suffix(t, u, 0);
                }
            }
        }
        labels
    }
    /// Products reachable through the *remaining* direct reads of u.
    /// A child alias made before the cut starts an independent branch.
    fn suffix(&self, t: &Trace<'_>, u: usize, cut: usize) -> u16 {
        let mut terms = 0;
        for &i in t.reads[u].iter().rev() {
            if i < cut {
                break;
            }
            terms |= self.child(t, u, i);
        }
        terms
    }
    pub(super) fn child(&self, t: &Trace<'_>, u: usize, i: usize) -> u16 {
        match t.p.ops[i].code {
            Code::Copy => self.descendants[i + N],
            Code::Mul => {
                let dot = t.tags[i + N] >> 16;
                let line = if t.tags[u] & 256 == 0 {
                    dot % 16
                } else {
                    dot / 16
                };
                1 << line
            }
            Code::Add => unreachable!(),
        }
    }
    pub fn choices(&self, t: &Trace<'_>, c: Options, id: usize) -> Vec<Switch> {
        let col = id >= 256;
        let i = id / 16 % 16;
        let j = id % 16;
        let dot = |u: usize, m: usize| if col { m * 16 + u } else { u * 16 + m };
        let shelf = |u: usize, k: usize| &self.raw[usize::from(col) * 256 + dot(u, k)];
        let mut out = vec![];
        let mut input = |group: [&Vec<usize>; 2], k: usize, col: bool, first: bool| {
            let mut visits = vec![(0, 0, None)];
            for (s, vs) in group.iter().enumerate() {
                for &v in vs.iter() {
                    for &p in &t.reads[v] {
                        let m = if t.p.ops[p].code == Code::Mul {
                            let name = t.tags[p + N] >> 16;
                            Some(if col { name / 16 } else { name % 16 })
                        } else {
                            None
                        };
                        visits.push((p + 1, s, m));
                    }
                }
            }
            visits.sort_unstable();
            let mut pending = [u16::MAX; 2];
            let mut used = std::collections::BTreeSet::new();
            let bits = |m| {
                if first {
                    Bits::raw(k, m)
                } else {
                    Bits::output(k, m)
                }
            };
            for (cut, s, m) in visits {
                if let Some(m) = m {
                    pending[s] &= !(1 << m);
                }
                if pending[0] == 0 || pending[1] == 0 {
                    continue;
                }
                let live = |vs: &Vec<usize>| {
                    let mut a = vs
                        .iter()
                        .copied()
                        .filter(|&v| t.live[v].0 <= cut && cut < t.live[v].1);
                    let x = a.next()?;
                    a.next().is_none().then_some(x)
                };
                if let (Some(x), Some(y)) = (live(group[0]), live(group[1])) {
                    if pending[0] == pending[1] {
                        let s = Switch::new(x, y, cut, first, bits(pending[0]));
                        s.prices(t, c, &mut out)
                    }
                } else if c.mask & (super::BRANCH | super::BRANCH_ONLY) != 0 {
                    let alive = |u: usize| t.live[u].0 <= cut && cut < t.live[u].1;
                    for &x in group[0].iter().filter(|&&u| alive(u)) {
                        let mx = self.suffix(t, x, cut);
                        for &y in group[1].iter().filter(|&&u| alive(u)) {
                            if mx == 0 || mx != self.suffix(t, y, cut) || !used.insert((x, y, mx)) {
                                continue;
                            }
                            let mut s = Switch::new(x, y, cut, first, bits(mx));
                            s.branch = true;
                            s.prices(t, c, &mut out)
                        }
                    }
                }
            }
            if c.mask & (super::PICK | super::PICK_ONLY) != 0 {
                self.pick(t, c, group, k, first, &mut out);
            }
        };
        if id >= 512 {
            for h in 0..16 {
                input(
                    [&self.raw[h * 16 + i], &self.raw[h * 16 + j]],
                    h,
                    false,
                    true,
                );
                input(
                    [&self.raw[256 + i * 16 + h], &self.raw[256 + j * 16 + h]],
                    h,
                    true,
                    false,
                );
            }
            return out;
        }
        for k in 0..16 {
            input([shelf(i, k), shelf(j, k)], k, col, true)
        }
        for m in 0..16 {
            for &x in &self.sums[dot(i, m)] {
                for &y in &self.sums[dot(j, m)] {
                    if t.tags[x] as u16 != t.tags[y] as u16 {
                        continue;
                    }
                    let cut = t.live[x].0.max(t.live[y].0);
                    if cut >= t.live[x].1.min(t.live[y].1) {
                        continue;
                    }
                    let s = Switch::new(x, y, cut, false, Bits::output(m, t.tags[x] as u16));
                    s.prices(t, c, &mut out)
                }
            }
        }
        out
    }
}
impl Switch {
    fn new(x: usize, y: usize, cut: usize, first: bool, bits: Bits) -> Self {
        Self {
            x,
            y,
            cut,
            first,
            bits,
            ..Default::default()
        }
    }
    pub fn common(self, s: Self) -> bool {
        self.x == s.x || self.x == s.y || self.y == s.x || self.y == s.y
    }
    pub(super) fn prices(self, t: &Trace<'_>, c: Options, out: &mut Vec<Switch>) {
        let (x, y) = (self.x, self.y);
        let (zx, zy) = (t.p.tiers[x], t.p.tiers[y]);
        let (sx, ex, wx) = t.live[x];
        let (sy, ey, wy) = t.live[y];
        if zx == zy || ex == ey && ex > t.p.ops.len() {
            out.push(self);
            return;
        }
        let before = |v: usize| t.reads[v].partition_point(|&i| i < self.cut);
        let (a, b) = (before(x), before(y));
        for reverse in [false, true] {
            let (flag, l, r, z, w, n, m) = if reverse {
                (BEFORE, sx, sy, zy, zx, a, b)
            } else {
                (AFTER, ex, ey, zx, zy, wx - a, wy - b)
            };
            let gain = (zx as i32 - zy as i32) * (n as i32 - m as i32);
            let impact = match l.cmp(&r) {
                std::cmp::Ordering::Less => Some((l, r, z, w)),
                std::cmp::Ordering::Greater => Some((r, l, w, z)),
                _ => None,
            };
            // Interchange the two initial addresses as a free relabel.
            // This option is always present for the initial pair.
            if (gain != 0 || impact.is_some()) && (c.mask & flag == 0 || l.abs_diff(r) > c.length) {
                continue;
            }
            out.push(Self {
                gain,
                impact,
                reverse,
                ..self
            });
        }
    }
    pub fn change(self, q: &mut Program) {
        let (x, y) = (self.x, self.y);
        if self.reverse {
            q.tiers.swap(x, y);
        }
        if self.pick.active() {
            self.pick.rewire(q, x, y);
            return;
        }
        let map = |v: &mut usize| {
            if *v == x {
                *v = y
            } else if *v == y {
                *v = x
            }
        };
        for op in &mut q.ops[self.cut..] {
            map(&mut op.a);
            map(&mut op.b);
        }
        if !self.first {
            for u in &mut q.outputs {
                map(u)
            }
        }
    }
}
