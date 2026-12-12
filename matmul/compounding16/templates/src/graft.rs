//! An exact local interface in a second program can survive hundreds of
//! unrelated changes to long-lived values. Match only crossing dependencies,
//! then assign interior tiers from the recipient's capacity calendar.
use crate::emit::{apply, Edit, LOCAL};
use crate::sweep::{select, Args, ResultSet};
use crate::trace::Trace;
use crate::{Slots, K, N};
use serde_json::json;
use sutro16::{Code, Op, Program};

#[derive(Clone, Copy, Debug)]
pub struct Options {
    pub min_width: usize,
    pub trim: bool,
    pub only_direct: bool,
    pub same_keys: bool,
}
#[derive(Default)]
struct Stats {
    aligned: usize,
    compared: usize,
    compatible: usize,
    affordable: usize,
    searched: usize,
    nodes: usize,
    direct: usize,
    improved: usize,
    limit: usize,
}
#[derive(Clone)]
struct Cut {
    lo: usize,
    hi: usize,
    sources: Vec<usize>,
    exports: Vec<usize>,
    bill: i32,
}
fn domain(tag: u32, exact: bool) -> u32 {
    if tag >> 31 != 0 || exact {
        tag
    } else {
        tag & 0xffff0000
    }
}
impl Cut {
    fn new(t: &Trace<'_>, lo: usize, hi: usize, exact: bool) -> Self {
        let p = t.p;
        let mut sources = vec![];
        let mut exports = vec![];
        let mut bill = 0;
        for i in lo..hi {
            let op = p.ops[i];
            for v in [op.a, op.b] {
                if v < N + lo {
                    sources.push(v)
                }
                bill += p.tiers[v] as i32;
                if op.code == Code::Copy {
                    break;
                }
            }
            if t.live[i + N].1 > hi {
                exports.push(i + N)
            }
        }
        let key = |&v: &usize| (domain(t.tags[v], exact), p.tiers[v], t.live[v].1, v);
        sources.sort_unstable_by_key(key);
        sources.dedup();
        exports.sort_unstable_by_key(key);
        Self {
            lo,
            hi,
            sources,
            exports,
            bill,
        }
    }
    fn matches(&self, p: &Trace<'_>, other: &Self, d: &Trace<'_>, exact: bool) -> bool {
        self.sources.len() == other.sources.len()
            && self.exports.len() == other.exports.len()
            && self
                .sources
                .iter()
                .chain(&self.exports)
                .zip(other.sources.iter().chain(&other.exports))
                .all(|(&x, &y)| domain(p.tags[x], exact) == domain(d.tags[y], exact))
    }
}
fn cuts(t: &Trace<'_>, i: usize, j: usize, o: Options) -> Vec<Cut> {
    let lo = t.slots[i];
    let begin = if i == 0 { 0 } else { t.slots[i - 1] + 1 };
    let end = t.slots[j - 1] + 1;
    let hi = t.slots.get(j).copied().unwrap_or(t.p.ops.len());
    if !o.trim {
        return vec![Cut::new(t, lo, hi, o.same_keys)];
    }
    let mut list = vec![];
    for a in begin..=lo {
        for b in (end..=hi).rev() {
            list.push(Cut::new(t, a, b, o.same_keys));
        }
    }
    list
}
#[derive(Clone, Copy)]
struct Job {
    a: usize,
    b: usize,
    w: i32,
    z: usize,
}
impl Job {
    fn fits(self, room: &[Slots], z: usize) -> bool {
        room[self.a..self.b].iter().all(|v| v[z] > 0)
    }
    fn put(self, room: &mut [Slots], z: usize, delta: i8) {
        for v in &mut room[self.a..self.b] {
            v[z] += delta
        }
    }
    fn min(self, room: &[Slots]) -> usize {
        (1..K).find(|&z| self.fits(room, z)).unwrap_or(K)
    }
}
/// Depth-first interval coloring with a lower bound from every as-yet
/// uncolored value. Try inexpensive short intervals and high fan-out first.
struct Paint {
    room: Vec<Slots>,
    jobs: Vec<Job>,
    dest: Vec<usize>,
    left: usize,
}
impl Paint {
    fn search(&mut self, n: usize, budget: i32) -> Option<i32> {
        if n == 0 {
            return Some(budget);
        }
        if self.left == 0 {
            return None;
        }
        self.left -= 1;
        let mut free = budget;
        let mut best = (0i32, 0i32, 0usize, 0usize);
        let mut first = 0;
        for (i, &j) in self.jobs[..n].iter().enumerate() {
            let z = j.min(&self.room);
            free -= j.w * z as i32;
            if free < 0 || z == K {
                return None;
            }
            let key = (100 * j.w / (j.b - j.a) as i32, j.w, usize::MAX - j.a, i);
            if key > best {
                best = key;
                first = z;
            }
        }
        let pos = best.3;
        self.jobs.swap(n - 1, pos);
        let j = self.jobs[n - 1];
        for z in first..K {
            if (z - first) as i32 * j.w > free || self.left == 0 {
                break;
            }
            if !j.fits(&self.room, z) {
                continue;
            }
            j.put(&mut self.room, z, -1);
            let got = self.search(n - 1, budget - z as i32 * j.w);
            j.put(&mut self.room, z, 1);
            if let Some(value) = got {
                self.dest[j.a - 1] = z;
                self.jobs.swap(n - 1, pos);
                return Some(value);
            }
        }
        self.jobs.swap(n - 1, pos);
        None
    }
}
struct Import<'a, 'b> {
    p: &'a Trace<'b>,
    d: &'a Trace<'b>,
    donor: &'a str,
    opts: Options,
    args: &'a Args,
    names: Vec<usize>,
    last: Vec<usize>,
}
impl Import<'_, '_> {
    fn adapt(&mut self, x: &Cut, y: &Cut, stats: &mut Stats, i: usize, j: usize) -> Option<Edit> {
        stats.compared += 1;
        let p = self.p;
        let d = self.d;
        if !x.matches(p, y, d, self.opts.same_keys) {
            return None;
        }
        stats.compatible += 1;
        let len = y.hi - y.lo;
        let mut room = vec![p.room[x.lo]; len + 1];
        let mut dest = vec![0; len];
        let mut outside = vec![];
        let mut jobs = vec![];
        let mut bill = 0;
        for (&a, &b) in x.sources.iter().zip(&y.sources) {
            self.names[b] = a;
            self.last[b] = 0;
        }
        for (&a, &b) in x.exports.iter().zip(&y.exports) {
            let idx = b - N - y.lo;
            let z = p.p.tiers[a];
            dest[idx] = z;
            outside.push((a, LOCAL + idx));
        }
        let mut ops = vec![];
        for k in 0..len {
            let v = N + y.lo + k;
            let op = d.p.ops[v - N];
            for src in [op.a, op.b] {
                self.last[src] = k + 1;
                if src < N + y.lo {
                    bill += p.p.tiers[self.names[src]] as i32
                } else {
                    bill += dest[src - N - y.lo] as i32
                }
                if op.code == Code::Copy {
                    break;
                }
            }
            ops.push((
                Op {
                    code: op.code,
                    a: self.names[op.a],
                    b: self.names[op.b],
                },
                0,
            ));
            self.names[v] = LOCAL + k;
            if dest[k] == 0 {
                let (_, end, reads) = d.live[v];
                jobs.push(Job {
                    a: k + 1,
                    b: end - y.lo,
                    w: reads as i32,
                    z: d.p.tiers[v],
                });
            } else {
                for q in &mut room[k + 1..] {
                    q[dest[k]] -= 1;
                }
            }
        }
        for (&a, &b) in x.sources.iter().zip(&y.sources) {
            if p.live[a].1 <= x.hi {
                for q in &mut room[self.last[b]..] {
                    q[p.p.tiers[a]] += 1;
                }
            }
        }
        debug_assert_eq!(room[len], p.room[x.hi]);
        if room.iter().any(|q| q.iter().any(|&v| v < 0)) {
            return None;
        }
        let budget = x.bill + self.args.cfg.extra.min(0) - bill;
        if budget < jobs.iter().map(|j| j.w).sum::<i32>() {
            return None;
        }
        stats.affordable += 1;
        let fixed = jobs.iter().map(|j| j.w * j.z as i32).sum::<i32>();
        let mut direct = false;
        if fixed <= budget {
            for j in &jobs {
                j.put(&mut room, j.z, -1)
            }
            direct = room.iter().all(|r| r.iter().all(|&n| n >= 0));
            for j in &jobs {
                j.put(&mut room, j.z, 1)
            }
        }
        let mut paint = Paint {
            room,
            jobs,
            dest,
            left: self.args.cfg.beam,
        };
        let gain = if direct {
            stats.direct += 1;
            for j in &paint.jobs {
                paint.dest[j.a - 1] = j.z
            }
            x.bill - bill - fixed
        } else {
            if self.opts.only_direct {
                return None;
            }
            stats.searched += 1;
            let got = paint.search(paint.jobs.len(), budget);
            stats.nodes += self.args.cfg.beam - paint.left;
            if paint.left == 0 {
                stats.limit += 1
            }
            got? - self.args.cfg.extra.min(0)
        };
        if gain > 0 {
            stats.improved += 1;
        }
        for (pair, z) in ops.iter_mut().zip(paint.dest) {
            pair.1 = z;
        }
        Some(Edit {
            retime: Default::default(),
            lo: x.lo,
            hi: x.hi,
            gain,
            guard: x.hi,
            left: x.lo,
            flips: vec![],
            remove: vec![],
            reuse: vec![],
            ops,
            outside,
            details: json!({"at":i,"stop":j,"lo":x.lo,"hi":x.hi,"foreign":[y.lo,y.hi],
            "inputs":x.sources.len(),"outputs":x.exports.len(),"donor":self.donor,"saving":gain,"direct":direct}),
        })
    }
}
fn mix(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}
pub fn search(
    p: &Program,
    donors: &[(String, Program)],
    args: &Args,
    o: Options,
) -> Result<ResultSet, String> {
    let t = Trace::new(p)?;
    let mut stats = Stats::default();
    let mut choices = vec![];
    let mut possible = vec![];
    for (hash, q) in donors {
        let d = Trace::new(q)?;
        let mut worker = Import {
            p: &t,
            d: &d,
            donor: hash,
            args,
            opts: o,
            names: vec![0; d.p.tiers.len()],
            last: vec![0; d.p.tiers.len()],
        };
        for i in args.from..args.to.min(4096) {
            let mut fp = 0u64;
            let mut diff = 0usize;
            for k in i..(i + args.width).min(4096) {
                let a = t.tags[t.slots[k] + N];
                let b = d.tags[d.slots[k] + N];
                fp ^= mix(a as u64) ^ mix(b as u64);
                diff += usize::from(a != b);
                let j = k + 1;
                if fp != 0 || j - i < o.min_width {
                    continue;
                }
                stats.aligned += 1;
                let dst = cuts(&t, i, j, o);
                let src = cuts(&d, i, j, o);
                let mut best = None;
                for x in &dst {
                    for y in &src {
                        if let Some(e) = worker.adapt(x, y, &mut stats, i, j) {
                            if e.gain == 0 && diff == 0 {
                                continue;
                            }
                            if best.as_ref().is_none_or(|old: &Edit| old.gain < e.gain) {
                                best = Some(e);
                            }
                        }
                    }
                }
                if let Some(e) = best {
                    if e.gain > 0 {
                        possible.push([i, j, e.gain as usize])
                    }
                    choices.push((e, diff))
                }
            }
        }
    }
    let raw = choices.len();
    let edits = select(choices);
    let q = if edits.is_empty() {
        p.clone()
    } else {
        apply(p, &edits)?
    };
    let data = json!({"donors":donors.iter().map(|(h,_)|h).collect::<Vec<_>>(),
        "aligned":stats.aligned,"compared":stats.compared,"compatible":stats.compatible,
        "affordable":stats.affordable,"direct":stats.direct,"paint":stats.searched,
        "nodes":stats.nodes,"limited":stats.limit,"strict_count":stats.improved,
        "proposals":raw,"selected":edits.len(),"strict":possible});
    Ok(ResultSet { q, edits, data })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn charge_frequent_reader_at_the_cheapest_tier() {
        let mut room = vec![[0i8; K]; 5];
        for cut in &mut room {
            cut[1] = 1;
            cut[2] = 1;
        }
        let mut paint = Paint {
            room: room.clone(),
            dest: vec![0; 4],
            left: 60,
            jobs: vec![
                Job {
                    a: 1,
                    b: 3,
                    w: 1,
                    z: 1,
                },
                Job {
                    a: 2,
                    b: 4,
                    w: 3,
                    z: 2,
                },
            ],
        };
        assert_eq!(paint.search(2, 4), None);
        assert_eq!(paint.search(2, 5), Some(0));
        assert_eq!(&paint.dest[..2], &[2, 1]);
        assert_eq!(paint.room, room);
    }
}
