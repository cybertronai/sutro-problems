//! Small donor fragments. Match the exact set of active partial sums
//! between two programs. A fragment can alter both copies and arithmetic.
//! Its incoming last reads and live outputs must admit an exact relabeling.
//! The program outside the chosen interval is unchanged.
use crate::{
    trace::{birth, sources, Change, Patch, Trace, N, STEP},
    Config,
};
use std::collections::{BTreeMap, BTreeSet, HashSet};
use sutro16::{Code, Op};

struct View<'a> {
    f: &'a Trace,
    tag: Vec<u32>,
    aggregate: bool,
    // The lower endpoint follows one arithmetic instruction. The upper
    // endpoint includes any copies before the next arithmetic instruction.
    gaps: Vec<(usize, usize)>,
}

impl<'a> View<'a> {
    fn new(f: &'a Trace, aggregate: bool) -> Self {
        let mut gaps = vec![(0, 0)];
        for (i, op) in f.p.ops.iter().enumerate() {
            if op.code == Code::Copy {
                gaps.last_mut().unwrap().1 += 1
            } else {
                gaps.push((i + 1, i + 1))
            }
        }
        Self {
            f,
            tag: f.p.tags().unwrap(),
            aggregate,
            gaps,
        }
    }
    fn toggle(&self, index: usize, diff: &mut BTreeSet<u32>) {
        let v = self.gaps[index].0 + N - 1;
        let mut mark = |v: usize| {
            if !diff.insert(self.tag[v]) {
                diff.remove(&self.tag[v]);
            }
        };
        let op = self.f.original(v).op;
        mark(v);
        if op.code == Code::Add {
            mark(op.a);
            mark(op.b)
        }
    }

    fn signature(&self, v: usize) -> (u32, u32, u32, usize, usize) {
        let op = self.f.original(v).op;
        (
            self.tag[v],
            self.tag[op.a],
            self.tag[op.b],
            v - op.a,
            v - op.b,
        )
    }
    fn identity(&self, v: usize) -> u32 {
        if self.aggregate && self.f.owner[v] >= N {
            self.tag[v] & 0xffff0000
        } else {
            self.tag[v]
        }
    }
    fn ports(&self, a: usize, b: usize) -> Ports {
        let mut q = Ports::default();
        for v in N + a..N + b {
            for u in sources(self.f.original(v).op) {
                if u >= N + a {
                    continue;
                }
                let set = if self.f.lives[u].b > STEP * b {
                    &mut q.held
                } else {
                    &mut q.last
                };
                set.insert((self.identity(u), u));
            }
            if self.f.lives[v].b > STEP * b {
                q.produced.insert((self.identity(v), v));
            }
        }
        q
    }
}
#[derive(Default)]
struct Ports {
    last: BTreeSet<(u32, usize)>,
    held: BTreeSet<(u32, usize)>,
    produced: BTreeSet<(u32, usize)>,
}
fn align_ports(
    dst: &BTreeSet<(u32, usize)>,
    src: &BTreeSet<(u32, usize)>,
    ids: &mut BTreeMap<usize, usize>,
) -> Option<()> {
    if dst.len() != src.len() {
        return None;
    }
    for (&(x, v), &(y, w)) in dst.iter().zip(src) {
        if x != y {
            return None;
        }
        ids.insert(w, v);
    }
    Some(())
}

/// Keep a longest common subsequence of operation tags at their old times.
/// A changed number of instructions sometimes leaves insufficient space
/// between matched times. Clip the targets in order and reserve room for
/// every remaining operation before the fragment's end.
fn align_time(old: &[u32], new: &[u32]) -> Vec<usize> {
    let (m, n) = (old.len(), new.len());
    let mut dp = vec![0u16; (m + 1) * (n + 1)];
    let ix = |i: usize, j: usize| i * (n + 1) + j;
    for i in 1..=m {
        for j in 1..=n {
            dp[ix(i, j)] = if old[i - 1] == new[j - 1] {
                dp[ix(i - 1, j - 1)] + 1
            } else {
                dp[ix(i - 1, j)].max(dp[ix(i, j - 1)])
            }
        }
    }
    let (mut i, mut j) = (m, n);
    let mut target = vec![0; n + 1];
    while i != 0 && j != 0 {
        if old[i - 1] == new[j - 1] {
            target[j] = STEP * i;
            i -= 1;
            j -= 1
        } else if dp[ix(i - 1, j)] >= dp[ix(i, j - 1)] {
            i -= 1
        } else {
            j -= 1
        }
    }
    let mut last = 0;
    for j in 1..=n {
        if target[j] == 0 && j < n {
            continue;
        }
        if target[j] == 0 {
            target[j] = STEP * m
        }
        target[j] = target[j].clamp(target[last] + j - last, STEP * m - (n - j));
        for w in last + 1..j {
            target[w] = target[last] + (target[j] - target[last]) * (w - last) / (j - last)
        }
        last = j;
    }
    target
}

fn splice(
    f: &View,
    d: &View,
    ab: (usize, usize),
    cd: (usize, usize),
    align: bool,
) -> Option<Patch> {
    let (a, b) = ab;
    let (c, e) = cd;
    if b <= a || e <= c || e - c > (b - a) * STEP {
        return None;
    }
    let old = f.ports(a, b);
    let new = d.ports(c, e);
    let mut ids = BTreeMap::new();
    align_ports(&old.last, &new.last, &mut ids)?;
    align_ports(&old.produced, &new.produced, &mut ids)?;
    for &(tag, v) in &new.held {
        let g = d.f.owner[v];
        let &choice = f.f.groups[g]
            .iter()
            .rev()
            .find(|&&w| f.tag[w] == tag && birth(w) <= STEP * a && f.f.lives[w].b > STEP * b)?;
        ids.insert(v, choice);
    }
    let mut free = (N + a..N + b)
        .filter(|v| !ids.values().any(|w| v == w))
        .collect::<BTreeSet<_>>();
    let mut extra = f.f.lives.len();
    let target = (align && (b - a).max(e - c) <= 1024)
        .then(|| align_time(&f.tag[N + a..N + b], &d.tag[N + c..N + e]));
    let at = |v: usize| {
        STEP * a
            + if let Some(times) = &target {
                times[v + 1 - N - c]
            } else {
                STEP * (b - a) * (v + 1 - N - c) / (e - c)
            }
    };
    for v in N + c..N + e {
        if ids.contains_key(&v) {
            continue;
        }
        let w = at(v) / STEP + N - 1;
        if at(v) % STEP == 0 && free.remove(&w) {
            ids.insert(v, w);
        }
    }
    for v in N + c..N + e {
        ids.entry(v).or_insert_with(|| {
            free.pop_first().unwrap_or_else(|| {
                let w = extra;
                extra += 1;
                w
            })
        });
    }
    let mut changes = vec![];
    for v in N + c..N + e {
        let op = d.f.original(v).op;
        let op = Op {
            a: ids[&op.a],
            b: ids[&op.b],
            ..op
        };
        changes.push(Change {
            v: ids[&v],
            at: at(v),
            op,
        });
    }
    for v in free {
        changes.push(Change {
            at: 0,
            ..f.f.original(v)
        })
    }
    f.f.patch("donor", changes)
}

fn common(f: &View, d: &View) -> Vec<usize> {
    let mut anchors = vec![0];
    let mut diff = BTreeSet::new();
    let mut counts = [0i32; 256];
    for i in 1..f.gaps.len() {
        if f.aggregate {
            // A partial sum is consumed exactly once, by another add for
            // the same output or by exit. Inside each output the terms
            // may therefore be repartitioned. Match the set of products
            // already formed and the number of outstanding partials.
            for (p, sign) in [(f, 1), (d, -1)] {
                let v = p.gaps[i].0 + N - 1;
                let output = p.f.owner[v] - N;
                if p.f.original(v).op.code == Code::Mul {
                    counts[output] += sign;
                    p.toggle(i, &mut diff)
                } else {
                    counts[output] -= sign
                }
            }
        } else {
            f.toggle(i, &mut diff);
            d.toggle(i, &mut diff);
        }
        if diff.is_empty() && (!f.aggregate || counts == [0; 256]) {
            anchors.push(i)
        }
    }
    anchors
}
fn different(f: &View, d: &View, i: usize, j: usize) -> bool {
    let (a, b) = (f.gaps[i].0, f.gaps[j].1);
    let (c, e) = (d.gaps[i].0, d.gaps[j].1);
    b - a != e - c || (0..b - a).any(|x| f.signature(N + a + x) != d.signature(N + c + x))
}
fn boundaries(f: &View, d: &View, i: usize, both: bool) -> Vec<(usize, usize)> {
    let (a, b) = f.gaps[i];
    let (c, e) = d.gaps[i];
    let mut q = vec![(a, c)];
    if b != a || e != c {
        q.push((b, e))
    }
    if both && b != a && e != c {
        q.extend([(a, e), (b, c)])
    }
    q
}

pub(super) fn generate(f: &Trace, cfg: &Config, out: &mut impl FnMut(Patch)) {
    let base = View::new(f, cfg.aggregate);
    let mut seen = HashSet::new();
    for donor in &cfg.donors {
        let trace = Trace::new(donor.clone()).unwrap();
        let d = View::new(&trace, cfg.aggregate);
        let anchors = common(&base, &d);
        let mut pairs = BTreeSet::new();
        for j in 1..anchors.len() {
            let (ix, iy) = (anchors[j - 1], anchors[j]);
            let (x, y) = (base.gaps[ix].0, base.gaps[iy].1);
            if y < cfg.first
                || x + 1 >= cfg.stop
                || y - x > cfg.distance
                || !different(&base, &d, ix, iy)
            {
                continue;
            }
            for h in 0..=cfg.width {
                for i in 0..=h {
                    if i >= j || j + h - i >= anchors.len() {
                        continue;
                    }
                    let lo = anchors[j - 1 - i];
                    let hi = anchors[j + h - i];
                    if !pairs.insert((lo, hi)) || base.gaps[hi].1 - base.gaps[lo].0 > cfg.distance {
                        continue;
                    }
                    for (a, c) in boundaries(&base, &d, lo, cfg.both) {
                        for (b, e) in boundaries(&base, &d, hi, cfg.both) {
                            let Some(patch) = splice(&base, &d, (a, b), (c, e), cfg.align) else {
                                continue;
                            };
                            if seen.insert(patch.changes.clone()) {
                                out(patch)
                            }
                        }
                    }
                }
            }
        }
    }
}
