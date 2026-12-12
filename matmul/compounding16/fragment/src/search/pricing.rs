//! Beam ranking using two cumulative tier prices. The path still
//! carries its exact nominal cost for replay. Only a separate score
//! uses the original cut prices. A provisional slot overdraw is legal
//! if both tiers together have room after every emitted instruction.
use super::{Move, Node, Route};
use crate::{Fragment, Slots, Trace, P, T};

#[derive(Clone, Copy)]
struct Cut {
    base: [i8; 2],
    cents: [i32; 2],
}
#[derive(Clone, Copy)]
enum Job {
    Product(usize),
    Tail(usize, usize),
    Operand,
    One,
}
pub(crate) struct Guide {
    pub(super) limit: usize,
    penalty: bool,
    jobs: Vec<Job>,
    cuts: Vec<Cut>,
    tier: [usize; 2],
    which: [u8; T],
    left: [i8; 3],
    parts: [u8; P],
    slack: i8,
}
impl Guide {
    pub(crate) fn new(
        t: &Trace<'_>,
        f: &Fragment,
        p: &crate::parity::marginal::Prices,
        slack: i8,
        scale: i32,
    ) -> Self {
        let [a, b] = p.tier;
        let penalty = scale < 0;
        let scale = scale.abs();
        let mut cuts = vec![];
        for i in f.lo..f.hi {
            cuts.push(Cut {
                base: [t.free[i][a] + slack, t.free[i][b] + slack],
                cents: [
                    scale * (p.low[i + 1] - p.low[i] + i32::from(penalty)),
                    scale * (p.high[i + 1] - p.high[i] + i32::from(penalty)),
                ],
            });
        }
        let mut which = [2; T];
        which[a] = 0;
        which[b] = 1;
        let jobs = f
            .products
            .iter()
            .map(|x| Job::Product(f.groups[x.g].start))
            .collect();
        Self {
            limit: 1,
            penalty,
            jobs,
            cuts,
            tier: [a, b],
            which,
            left: [0; 3],
            parts: [0; P],
            slack,
        }
    }
    pub(super) fn configure(&mut self, f: &Fragment) {
        for g in &f.groups {
            self.jobs.push(Job::Tail(
                g.start,
                g.inputs.len() + g.jobs.count_ones() as usize,
            ))
        }
        self.jobs.extend(f.events.iter().map(|_| Job::Operand));
        self.jobs.extend(f.partials.iter().map(|_| Job::One));
        self.jobs.extend(f.relays.iter().map(|_| Job::Operand));
        self.jobs.extend(f.moves.iter().map(|_| Job::One));
    }
    fn slots(&self, free: Slots) -> [i8; 3] {
        [free[self.tier[0]], free[self.tier[1]], 0]
    }
    pub(super) fn begin(&mut self, v: &Node) {
        self.left = self.slots(v.free);
        self.parts = v.key.parts;
    }
    pub(super) fn quote(&self, v: &mut Node) -> bool {
        let after = self.slots(v.free);
        if i16::from(after[0]) + i16::from(after[1]) < 2 * i16::from(self.slack) {
            return false;
        }
        let mut q = Pending {
            guide: self,
            left: self.left,
            tick: v.tick,
            fee: v.quote,
        };
        let m = v.step.action;
        let valid = match self.jobs[m.job] {
            Job::Product(start) => q.product(m, start),
            Job::Tail(start, limit) => q.finish(m, &self.parts[start..start + limit]),
            Job::Operand => q.copies(m.x, true),
            Job::One => {
                if m.merge != 0 {
                    q.charge()
                }
                q.left = after;
                true
            }
        };
        if !valid {
            return false;
        }
        debug_assert_eq!(q.left[..2], after[..2]);
        if v.key.todo == 0 && v.key.tails == 0 {
            q.left = after;
            while q.tick < self.cuts.len() {
                q.charge()
            }
        }
        v.quote = q.fee;
        v.tick = q.tick;
        true
    }
}
struct Pending<'a> {
    guide: &'a Guide,
    left: [i8; 3],
    tick: usize,
    fee: i32,
}
impl Pending<'_> {
    #[inline]
    fn charge(&mut self) {
        if let Some(c) = self.guide.cuts.get(self.tick) {
            for k in 0..2 {
                let excess = if self.guide.penalty {
                    (self.guide.slack - self.left[k]).max(0)
                } else {
                    c.base[k] - self.left[k]
                };
                self.fee += c.cents[k] * i32::from(excess);
            }
            self.tick += 1;
        }
    }
    #[inline]
    fn issue(&mut self, x: u8, y: u8, z: u8) -> bool {
        self.charge();
        let k = &self.guide.which;
        self.left[k[x as usize] as usize] += 1;
        self.left[k[y as usize] as usize] += 1;
        self.left[k[z as usize] as usize] -= 1;
        i16::from(self.left[0]) + i16::from(self.left[1]) >= 2 * i16::from(self.guide.slack)
    }
    #[inline]
    fn copies(&mut self, r: Route, terminal: bool) -> bool {
        let mut origin = r.take;
        let fork = if r.fork { 2 } else { 0 };
        for z in [r.stage, r.write, r.second, fork] {
            if z != 0 {
                if !self.issue(origin, 0, z) {
                    return false;
                }
                origin = 0;
            }
        }
        if terminal {
            self.left[self.guide.which[r.release as usize] as usize] += 1;
        }
        true
    }
    fn product(&mut self, m: Move, start: usize) -> bool {
        let (x, y) = if m.reverse { (m.y, m.x) } else { (m.x, m.y) };
        if !self.copies(x, false)
            || !self.copies(y, false)
            || !self.issue(x.release, y.release, m.prod)
        {
            return false;
        }
        let mut current = m.prod;
        let mut merge = m.merge;
        while merge != 0 {
            let z = self.guide.parts[start + merge.trailing_zeros() as usize];
            merge &= merge - 1;
            let next = if merge == 0 { m.dst } else { z.min(current) };
            if !self.issue(current, z, next) {
                return false;
            }
            current = next;
        }
        true
    }
    fn finish(&mut self, m: Move, parts: &[u8]) -> bool {
        let n = parts.iter().take_while(|&&z| z != 0).count();
        if n == 1 {
            return self.issue(parts[0], 0, m.dst);
        }
        let mut current = parts[0];
        let mut next = current.min(m.prod);
        for (i, &z) in parts.iter().enumerate().take(n).skip(1) {
            next = if i + 1 == n { m.dst } else { z.min(next) };
            if !self.issue(current, z, next) {
                return false;
            }
            current = next;
        }
        true
    }
}
