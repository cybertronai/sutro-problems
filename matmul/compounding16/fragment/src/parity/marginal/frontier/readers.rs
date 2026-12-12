//! Same-label consumers may exchange the identity of the next retired
//! slot. Every earlier raw access can use the least expensive live
//! alias, including fixed aliases that survive the access.
use super::{sources, Layer, Machine, Patch, Read, Trace, EMPTY, N, NONE, START};
use sutro16::Code;

#[derive(Default)]
pub(super) struct Readers {
    pub(super) mode: usize,
    pub(super) old: Vec<usize>,
    pub(super) fixed: Vec<Vec<usize>>,
}
fn label(tag: u32) -> usize {
    if tag >> 31 != 0 {
        tag as usize & (N - 1)
    } else {
        N + (tag >> 16) as usize
    }
}
impl Readers {
    pub(super) fn new(t: &Trace<'_>, pair: [usize; 2], mask: usize) -> Self {
        let mode = mask & 12;
        if mode == 0 {
            return Self::default();
        }
        let old = t.tags.iter().map(|&x| label(x)).collect::<Vec<_>>();
        let mut fixed = vec![vec![]; N];
        if mode & 8 != 0 {
            for (v, &tag) in old.iter().enumerate() {
                if tag < N && !pair.contains(&t.p.tiers[v]) {
                    fixed[tag].push(v)
                }
            }
        }
        Self { mode, old, fixed }
    }
    pub(super) fn local(
        &self,
        t: &Trace<'_>,
        p: &Patch,
        alias: impl Fn(usize) -> usize,
        last: &[usize],
        exits: &[usize],
        pair: [usize; 2],
    ) -> Window {
        if self.mode == 0 {
            return Window::default();
        }
        let mut w = Window {
            lo: p.lo,
            hi: p.hi,
            ..Default::default()
        };
        for (i, &(op, tier)) in p.ops.iter().enumerate() {
            let tag = |x: usize| {
                let v = alias(x);
                if v >= START {
                    w.names[v - START]
                } else {
                    self.old[v]
                }
            };
            let name = if op.code == Code::Mul {
                let x = tag(op.a);
                let y = tag(op.b);
                N + (x.min(y) & 240) + (x.max(y) & 15)
            } else {
                tag(op.a)
            };
            w.names.push(name);
            if self.mode & 8 == 0 {
                continue;
            }
            if name < N && !pair.contains(&tier) {
                let end = if exits[i] == NONE { last[i] } else { NONE };
                w.created.push((name, i + 1, end, tier));
            }
            for v in sources(op).map(&alias) {
                if v < START
                    && self.old[v] < N
                    && t.live[v].1 <= p.hi
                    && !pair.contains(&t.p.tiers[v])
                {
                    if let Some(slot) = w.ends.iter_mut().find(|x| x.0 == v) {
                        slot.1 = i + 1;
                    } else {
                        w.ends.push((v, i + 1))
                    }
                }
            }
        }
        w
    }
}
#[derive(Default)]
pub(super) struct Window {
    lo: usize,
    hi: usize,
    names: Vec<usize>,
    created: Vec<(usize, usize, usize, usize)>,
    ends: Vec<(usize, usize)>,
}
impl Window {
    fn end(&self, id: usize) -> usize {
        self.ends.iter().find(|x| x.0 == id).map_or(0, |x| x.1)
    }
}
pub(super) struct Tick<'a, 'p> {
    pub t: &'a Trace<'p>,
    pub local: Option<&'a Window>,
    pub at: usize,
}
impl Tick<'_, '_> {
    fn tag(&self, r: &Readers, id: usize) -> usize {
        if id < START {
            r.old[id]
        } else {
            self.local.unwrap().names[id - START]
        }
    }
    fn outside(&self, r: &Readers, name: usize) -> usize {
        let time = self.at;
        let mut result = NONE;
        for &v in &r.fixed[name] {
            let (s, e, _) = self.t.live[v];
            let available = if let Some(w) = self.local {
                s <= w.lo && (e > w.hi || w.end(v) > time)
            } else {
                s < time && time < e
            };
            if available {
                result = result.min(self.t.p.tiers[v])
            }
        }
        if let Some(w) = self.local {
            for &(id, s, e, z) in &w.created {
                if id == name && s < time && time < e {
                    result = result.min(z)
                }
            }
        }
        result
    }
}
impl Layer {
    /// Minimize over permutations within a label at a cut. A canonical
    /// representative packs its cheap slots first. Assignment outside
    /// the label and the number of cheap members stay fixed.
    fn permute(&mut self, m: &mut Machine, group: usize) {
        let s = &m.sets[self.live.len()];
        let canonical = |mask: usize| {
            let mut k = (mask & group).count_ones();
            let mut a = mask & !group;
            let mut left = group;
            while k > 0 {
                a |= left & left.wrapping_neg();
                left &= left - 1;
                k -= 1;
            }
            s.ids[a]
        };
        m.temp.clear();
        m.temp.resize(self.lines.len(), EMPTY);
        for (&mask, &entry) in s.masks.iter().zip(&self.lines) {
            let j = canonical(mask);
            if entry.better(m.temp[j]) {
                m.temp[j] = entry
            }
        }
        for (&mask, line) in s.masks.iter().zip(&mut self.lines) {
            *line = m.temp[canonical(mask)]
        }
    }
    pub(super) fn access(
        &mut self,
        m: &mut Machine,
        r: &mut Read,
        tick: Tick<'_, '_>,
        v: usize,
        z: usize,
        mut retire: bool,
    ) -> Result<(), String> {
        if m.readers.mode == 0 {
            return self.price(m, r, v, z, retire);
        }
        let name = tick.tag(&m.readers, v);
        if name < N && m.readers.mode & 8 == 0 {
            return self.price(m, r, v, z, retire);
        }
        let paired = m.tier.contains(&z);
        if !paired {
            if name >= N {
                return self.price(m, r, v, z, false);
            }
            if v < START {
                if let Some(w) = tick.local {
                    retire = w.end(v) == tick.at
                }
            }
            if retire {
                return self.price(m, r, v, z, false);
            }
        }
        let mut group = 0;
        for (i, &x) in self.live.iter().enumerate() {
            if tick.tag(&m.readers, x) == name {
                group |= 1usize << i
            }
        }
        if retire {
            if group.count_ones() > 1 {
                self.permute(m, group)
            }
        } else if name < N && group != 0 {
            let [a, b] = m.tier;
            let base = b.min(tick.outside(&m.readers, name));
            r.fixed += base;
            let change = base.saturating_sub(a);
            if change > 0 {
                r.extra[r.n] = (group, change as i32);
                r.n += 1;
            }
            return Ok(());
        }
        self.price(m, r, v, z, retire)
    }
}
