//! Reassign a two-use raw copy to another row (or column) that reads
//! its partner directly twice. The direct and shared terms switch roles
//! in each affected output pair. Build the two reduction inventories
//! independently, then assign local storage across the whole interface.
use super::{
    classify, source, Code, Config, Engine, Index, Inventory, Op, Plan, Role, Scanner, Scratch,
    Span, Work, N, W,
};
type Overlay = Vec<(usize, usize, Op)>;

struct Exchange {
    role: Role,
    alias: usize,
    old: usize,
    new: usize,
    columns: [usize; 2],
    shared: [usize; 2],
    direct: [usize; 2],
    saving: i32,
}
impl Exchange {
    fn side(
        &self,
        t: &Index<'_>,
        c: &Config,
        s: &mut Scratch,
        span: (usize, usize),
        side: usize,
    ) -> Vec<Overlay> {
        let (lo, hi) = span;
        let x = self.shared[side];
        let y = self.direct[side];
        let role = Role {
            mask: 1 << self.columns[side],
            ..self.role
        };
        let Some(mut data) = Inventory::new(t, role, lo, hi) else {
            return vec![];
        };
        let context = Span { role, lo, hi, x, y };
        let mut changed = (1u64 << (x - lo)) | (1u64 << (y - lo));
        let mut swap = [usize::MAX; W];
        swap[x - lo] = N + self.alias;
        swap[y - lo] = self.old;
        let mut extras = vec![];
        if c.roles.width > 1 {
            let mut first = [usize::MAX; 16];
            for e in &data.jobs {
                if e.op.code != Code::Mul || e.pos == x || e.pos == y {
                    continue;
                }
                let k = (t.tags[N + e.pos] as u16).trailing_zeros() as usize;
                if first[k] == usize::MAX {
                    first[k] = e.pos;
                } else {
                    let donor = source(t, role.axis, e.pos);
                    if t.lives[donor].0 <= first[k] {
                        extras.push((first[k], e.pos));
                    }
                }
            }
        }
        let mut levels = vec![];
        let mut seen = vec![];
        for depth in 0..c.roles.width.min(extras.len() + 1) {
            if depth > 0 {
                let (u, v) = extras[depth - 1];
                swap[u - lo] = source(t, role.axis, v);
                swap[v - lo] = source(t, role.axis, u);
                changed |= (1u64 << (u - lo)) | (1u64 << (v - lo));
            }
            data.enumerate(changed, lo, c.roles.weave);
            let mut options = vec![];
            'mode: for mode in 0..8 {
                for labels in &data.options {
                    let Some(hash) = context.wire(t, s, &data, &swap, labels, mode) else {
                        continue;
                    };
                    if seen.contains(&hash) {
                        continue;
                    }
                    seen.push(hash);
                    let overlay = data
                        .jobs
                        .iter()
                        .map(|e| {
                            let at = e.pos - lo;
                            let id = s.order[at];
                            (at, id, s.graph[id])
                        })
                        .collect::<Overlay>();
                    options.push(overlay);
                    if options.len() == c.roles.weave {
                        break 'mode;
                    }
                }
            }
            if !options.is_empty() {
                levels.push(options);
            }
        }
        // Interleave k choices so the first few combinations include
        // narrow and wide substitutions, even under a small limit.
        let mut all = vec![];
        for j in 0..c.roles.weave {
            for group in &mut levels {
                if let Some(item) = group.get_mut(j) {
                    all.push(std::mem::take(item));
                }
            }
        }
        all
    }
    fn run(&self, t: &Index<'_>, c: &Config, s: &mut Scanner<'_>, lo: usize, hi: usize) {
        if hi - lo > W {
            return;
        }
        let a = self.side(t, c, &mut s.scratch, (lo, hi), 0);
        if a.is_empty() {
            return;
        }
        let b = self.side(t, c, &mut s.scratch, (lo, hi), 1);
        if b.is_empty() {
            return;
        }
        s.work.paired += 1;
        let mut tried = 0;
        let x = self.shared[0].min(self.direct[0]).min(self.direct[1]);
        let y = self.shared[1].max(self.direct[0]).max(self.direct[1]);
        let plan = Plan {
            left: t.chain(x, 0),
            right: t.chain(y, 0),
            source: self.new,
            gap: self.alias,
            plain: true,
            rotate: false,
            closed: true,
            split: 32 + self.role.axis,
            extra: None,
            double: None,
            invert: false,
            offset: self.saving,
        };
        s.scratch.graph[lo..hi].copy_from_slice(&t.p.ops[lo..hi]);
        s.scratch.graph[self.alias] = Op {
            code: Code::Copy,
            a: self.new,
            b: self.new,
        };
        s.scratch.order.clear();
        s.scratch.order.extend(lo..hi);
        for sum in 0..a.len() + b.len() - 1 {
            for (i, p) in a.iter().enumerate().take(sum + 1) {
                let Some(q) = b.get(sum - i) else {
                    continue;
                };
                for &(at, id, op) in p.iter().chain(q) {
                    s.scratch.order[at] = id;
                    s.scratch.graph[id] = op;
                }
                s.scratch.place(
                    (t, s.engine, c),
                    self.role,
                    plan,
                    (lo, hi),
                    &mut s.work,
                    &mut s.target,
                );
                tried += 1;
                if tried >= c.roles.share {
                    return;
                }
            }
        }
    }
    fn expand(&self, t: &Index<'_>, c: &Config, s: &mut Scanner<'_>) {
        let start = self.alias.min(self.direct[0]).min(self.direct[1]);
        let stop = self.shared[1].max(self.direct[0]).max(self.direct[1]) + 1;
        if stop - start > W {
            return;
        }
        let width = (start + W).min(t.p.ops.len());
        let belongs = |i: usize| self.role.key(t.tags[N + i]).is_some();
        let mut left = vec![start];
        left.extend(
            (stop.saturating_sub(W)..start)
                .rev()
                .filter(|&j| belongs(j))
                .take(c.roles.edges),
        );
        let mut right = vec![stop];
        right.extend(
            (stop..width)
                .filter(|&j| belongs(j))
                .take(c.roles.edges)
                .map(|j| j + 1),
        );
        for &lo in &left {
            for &hi in &right {
                self.run(t, c, s, lo, hi);
            }
        }
    }
}
pub(super) fn search(t: &Index<'_>, e: &mut Engine, c: &Config, target: i32) -> Work {
    e.activate(t.p, None);
    let mut scan = Scanner {
        scratch: Scratch::new(t),
        engine: e,
        work: Work::default(),
        target,
    };
    let p = t.p;
    let key = |a: usize, b: usize, k: usize| a * 256 + (b - 16) * 16 + k;
    for axis in 1..=2 {
        if c.roles.axis & axis == 0 {
            continue;
        }
        let mut products = vec![usize::MAX; 4096];
        for (i, o) in p.ops.iter().enumerate() {
            if o.code == Code::Mul {
                let tag = t.tags[N + i];
                let (r, col) = classify(tag, axis).unwrap();
                let k = (tag as u16).trailing_zeros() as usize;
                products[key(r, col, k)] = i;
            }
        }
        for (i, o) in p.ops.iter().enumerate() {
            if o.code != Code::Copy || t.tags[N + i] >> 31 == 0 {
                continue;
            }
            let Some((r, k)) = classify(t.tags[N + i], axis) else {
                continue;
            };
            let (_, end, reads) = t.lives[N + i];
            if reads != 2 || end - i > W || end > p.ops.len() {
                continue;
            }
            let mut found = (i + 1..end).filter(|&j| {
                let x = p.ops[j];
                x.code == Code::Mul && (x.a == N + i || x.b == N + i)
            });
            let (Some(a), Some(b)) = (found.next(), found.next()) else {
                continue;
            };
            let columns = [a, b].map(|j| classify(t.tags[N + j], axis).unwrap().1);
            for s in 0..16 {
                if r == s {
                    continue;
                }
                let [x, y] = columns.map(|col| products[key(s, col, k)]);
                let first = a.min(x).min(y);
                if !(c.low..c.high).contains(&t.rank[first]) {
                    continue;
                }
                if b.max(x).max(y) - i.min(x).min(y) >= W {
                    continue;
                }
                let old = o.a;
                let new = source(t, axis, x);
                if new != source(t, axis, y) || t.lives[new].0 > i || t.lives[old].0 > x.min(y) {
                    continue;
                }
                scan.work.closed += 1;
                let saving = p.tiers[new] as i32 - p.tiers[old] as i32;
                if saving != 0 {
                    scan.work.repriced += 1;
                }
                if c.roles.mode & 1 != 0 && saving <= 0 || c.roles.mode & 4 != 0 && saving < 0 {
                    continue;
                }
                let role = Role {
                    axis,
                    lines: [r, s, 16],
                    n: 2,
                    step: 1,
                    mask: (1 << columns[0]) | (1 << columns[1]),
                };
                Exchange {
                    role,
                    alias: i,
                    old,
                    new,
                    columns,
                    shared: [a, b],
                    direct: [x, y],
                    saving,
                }
                .expand(t, c, &mut scan);
            }
        }
    }
    scan.work
}
