//! Permute two or three local row or column roles. The two sides of a closed
//! rectangle must contain precisely the same (other line, k) products.
//! Match input and output ports without requiring individual old partial
//! masks to agree. Swapping the entire rectangle preserves the multiset
//! of products eventually delivered to each dot.
use super::{Code, Config, Engine, Index, Patch, Plan, N, W};
use sutro16::Op;
#[path = "tight.rs"]
pub(crate) mod tight;
#[path = "weave.rs"]
mod weave;
#[derive(Clone, Copy)]
pub struct Params {
    pub width: usize,
    pub axis: usize,
    pub edges: usize,
    pub mode: usize,
    pub cycle: usize,
    pub motion: usize,
    pub regroup: usize,
    pub relay: usize,
    pub weave: usize,
    pub tight: usize,
    pub share: usize,
    pub subset: usize,
    pub flex: usize,
}
impl Default for Params {
    fn default() -> Self {
        Self {
            width: 0,
            axis: 1,
            edges: 1,
            mode: 0,
            cycle: 2,
            motion: 0,
            regroup: 0,
            relay: 0,
            weave: 0,
            tight: 0,
            share: 0,
            subset: 0,
            flex: 0,
        }
    }
}
impl Params {
    pub fn valid(self) -> bool {
        self.width <= 24
            && (1..=3).contains(&self.axis)
            && self.edges <= 6
            && self.mode <= 7
            && (2..=3).contains(&self.cycle)
            && self.motion <= 8
            && self.regroup <= 64
            && self.relay <= 64
            && self.tight <= 128
            && (self.tight == 0 || self.width > 0 && self.relay > 0)
            && self.share <= 4096
            && (self.share == 0 || self.weave > 0 && self.relay == 0 && self.mode & 2 == 0)
            && self.weave <= 128
            && (self.weave == 0
                || self.width > 0
                    && self.cycle == 2
                    && self.flex == 0
                    && self.subset == 0
                    && (self.mode == 0 || self.share > 0))
            && self.subset <= 1
            && self.flex <= 2
    }
}
#[derive(Default)]
pub struct Work {
    pub best: Option<Patch>,
    pub closed: usize,
    pub paired: usize,
    pub tried: usize,
    pub repriced: usize,
    pub unsymmetric: usize,
}
#[derive(Clone, Copy)]
struct Role {
    axis: usize,
    lines: [usize; 3],
    n: usize,
    step: usize,
    mask: u32,
}
fn classify(tag: u32, axis: usize) -> Option<(usize, usize)> {
    let t = tag as usize;
    if tag >> 31 != 0 {
        let r = t % N;
        match axis {
            1 if r < 256 => Some((r / 16, r % 16)),
            2 if r >= 256 => Some((r % 16, (r - 256) / 16)),
            _ => None,
        }
    } else {
        let r = (t >> 16) % 256;
        Some(if axis == 1 {
            (r / 16, 16 + r % 16)
        } else {
            (r % 16, 16 + r / 16)
        })
    }
}
impl Role {
    fn next(self, i: usize) -> usize {
        (i + self.step) % self.n
    }
    fn key(self, tag: u32) -> Option<(usize, usize)> {
        let (r, k) = classify(tag, self.axis)?;
        if self.mask >> k & 1 == 0 {
            return None;
        }
        if r == self.lines[0] {
            Some((0, k))
        } else if r == self.lines[1] {
            Some((1, k))
        } else if r == self.lines[2] {
            Some((2, k))
        } else {
            None
        }
    }
}
struct Raw {
    versions: Vec<Vec<usize>>,
    wants: Vec<(usize, usize, usize)>,
    must: Vec<usize>,
    choices: [usize; W],
}
impl Raw {
    fn new(t: &Index<'_>) -> Self {
        let mut r = Self {
            versions: vec![vec![]; N],
            wants: Vec::with_capacity(W),
            must: Vec::with_capacity(W),
            choices: [0; W],
        };
        for (i, &tag) in t.tags.iter().enumerate() {
            if tag >> 31 != 0 {
                r.versions[tag as usize % N].push(i)
            }
        }
        for v in &mut r.versions {
            v.sort_unstable_by_key(|&u| (t.p.tiers[u], u));
        }
        r
    }
    fn begin(&mut self) {
        self.wants.clear();
        self.must.clear();
        self.choices.fill(0)
    }
    fn request(&mut self, t: &Index<'_>, v: usize, want: usize, i: usize, hi: usize) {
        self.wants.push((want, i, v));
        if t.lives[v].1 <= hi && !self.must.contains(&v) {
            self.must.push(v)
        }
    }
    /// Preserve every entering value which had its last read inside
    /// the region. All other demands can use any compatible live-in.
    fn arrange(&mut self, t: &Index<'_>, lo: usize, hi: usize, reverse: bool) -> Option<i32> {
        self.wants.sort_unstable();
        let mut at = 0;
        let mut gain = 0;
        while at < self.wants.len() {
            let name = self.wants[at].0;
            let mut end = at + 1;
            while end < self.wants.len() && self.wants[end].0 == name {
                end += 1
            }
            let words = &self.versions[name];
            let best = *words
                .iter()
                .find(|&&v| t.lives[v].0 <= lo && t.lives[v].1 > lo)?;
            let mut used = at;
            for &v in words {
                let (s, f, _) = t.lives[v];
                if s <= lo && lo < f && f <= hi {
                    if used >= end {
                        return None;
                    }
                    let idx = self.must.iter().position(|&x| x == v)?;
                    self.must.swap_remove(idx);
                    let j = if reverse { end - 1 - (used - at) } else { used };
                    self.choices[self.wants[j].1 - lo] = v + 1;
                    used += 1;
                }
            }
            for &(_, i, v) in &self.wants[at..end] {
                let slot = &mut self.choices[i - lo];
                if *slot == 0 {
                    *slot = best + 1
                }
                gain += t.p.tiers[v] as i32 - t.p.tiers[*slot - 1] as i32;
            }
            at = end;
        }
        self.must.is_empty().then_some(gain)
    }
}

struct Scratch {
    raw: Raw,
    map: Vec<usize>,
    graph: Vec<Op>,
    order: Vec<usize>,
    ports: [Vec<(usize, usize)>; 3],
    list: Vec<(usize, usize)>,
    left: Vec<usize>,
    right: Vec<usize>,
}
impl Scratch {
    fn new(t: &Index<'_>) -> Self {
        Self {
            map: (0..t.p.tiers.len()).collect(),
            raw: Raw::new(t),
            graph: {
                let mut rows = t.p.ops.clone();
                rows.push(rows[0]);
                rows
            },
            order: Vec::with_capacity(W),
            ports: [(); 3].map(|_| Vec::with_capacity(W)),
            list: Vec::with_capacity(512),
            left: Vec::with_capacity(8),
            right: Vec::with_capacity(8),
        }
    }
    fn attempt(
        &mut self,
        data: (&Index<'_>, &mut Engine, &Config),
        role: Role,
        span: [usize; 4],
        work: &mut Work,
        target: &mut i32,
    ) {
        let (t, e, c) = data;
        let [lo, hi, x, y] = span;
        if hi - lo > W {
            return;
        }
        let p = t.p;
        self.raw.begin();
        for ports in &mut self.ports {
            ports.clear()
        }
        for i in lo..hi {
            let o = p.ops[i];
            for v in [o.a, o.b]
                .into_iter()
                .take(if o.code == Code::Copy { 1 } else { 2 })
            {
                if v >= N + lo {
                    continue;
                }
                if let Some((r, k)) = role.key(t.tags[v]) {
                    if c.roles.flex > 0 && k < 16 {
                        let sibling = role.lines[role.next(r)];
                        let name = if role.axis == 1 {
                            sibling * 16 + k
                        } else {
                            256 + k * 16 + sibling
                        };
                        self.raw.request(t, v, name, i, hi);
                    } else {
                        self.ports[r].push((k, v));
                    }
                }
            }
            if t.lives[N + i].1 > hi {
                if let Some((r, k)) = role.key(t.tags[N + i]) {
                    self.ports[r].push((32 + k, N + i));
                }
            }
        }
        for ports in &mut self.ports {
            ports.sort_unstable();
            ports.dedup();
        }
        let mut mismatch = false;
        for r in 1..role.n {
            let l = &self.ports[0];
            let right = &self.ports[r];
            if l.len() != right.len() || l.iter().zip(right).any(|(x, y)| x.0 != y.0) {
                return;
            }
            mismatch |= l.iter().zip(right).any(|(&(_, u), &(_, v))| {
                t.tags[u] >> 31 == 0 && t.tags[u] as u16 != t.tags[v] as u16
            });
        }
        let Some(change) = self.raw.arrange(t, lo, hi, c.roles.flex == 2) else {
            return;
        };
        work.paired += 1;
        if mismatch {
            work.unsymmetric += 1
        }
        if c.roles.mode & 2 != 0 && !mismatch {
            return;
        }
        for r in 0..role.n {
            for (&(_, u), &(_, v)) in self.ports[r].iter().zip(&self.ports[role.next(r)]) {
                self.map[u] = v;
            }
        }
        self.order.clear();
        let mut delta = change;
        let mut raw = change;
        for i in lo..hi {
            let a = p.ops[i];
            let j = self.map[N + i] - N;
            self.order.push(j);
            let pick = |v: usize| {
                let raw = self.raw.choices[i - lo];
                if raw > 0 && v < N + lo && t.tags[v] >> 31 != 0 && role.key(t.tags[v]).is_some() {
                    raw - 1
                } else {
                    self.map[v]
                }
            };
            self.graph[j] = Op {
                code: a.code,
                a: pick(a.a),
                b: pick(a.b),
            };
            for v in [a.a, a.b]
                .into_iter()
                .take(if a.code == Code::Copy { 1 } else { 2 })
            {
                if v < N + lo {
                    let d = p.tiers[v] as i32 - p.tiers[self.map[v]] as i32;
                    delta += d;
                    if t.tags[v] >> 31 != 0 {
                        raw += d
                    }
                }
            }
        }
        for ports in &self.ports {
            for &(_, v) in ports {
                self.map[v] = v;
            }
        }
        if raw != 0 {
            work.repriced += 1
        }
        if c.roles.mode & 1 != 0 && raw <= 0 || c.roles.mode & 4 != 0 && delta < 0 {
            return;
        }
        let first = p.ops[x];
        let source = if role.key(t.tags[first.a]).is_some() {
            first.a
        } else {
            first.b
        };
        let plan = Plan {
            left: t.chain(x, 0),
            right: t.chain(y, 0),
            source,
            gap: lo,
            plain: true,
            rotate: false,
            closed: true,
            split: role.axis + 2 * (role.n - 2) + 4 * (role.step - 1),
            extra: None,
            double: None,
            invert: mismatch,
            offset: delta,
        };
        if c.roles.relay > 0 {
            self.extend((t, e, c), role, plan, (lo, hi), work, target);
        } else {
            self.place((t, e, c), role, plan, (lo, hi), work, target);
        }
    }
    /// A role exchange can bring a raw read alongside an existing
    /// use just outside the permutation. Add a dedicated alias for both
    /// reads and reprice the enlarged region as one proposal.
    fn extend(
        &mut self,
        data: (&Index<'_>, &mut Engine, &Config),
        role: Role,
        plan: Plan,
        span: (usize, usize),
        work: &mut Work,
        target: &mut i32,
    ) {
        let (t, e, c) = data;
        let (lo, hi) = span;
        let p = t.p;
        let core = self.order.clone();
        let lower = lo.saturating_sub(c.roles.relay);
        let upper = (hi + c.roles.relay).min(p.ops.len());
        for &i in &core {
            let op = self.graph[i];
            if op.code != Code::Mul {
                continue;
            }
            let Some(v) = [op.a, op.b]
                .into_iter()
                .find(|&v| v < N + lo && p.tiers[v] >= 3 && role.key(t.tags[v]).is_some())
            else {
                continue;
            };
            for j in (lower..lo).chain(hi..upper) {
                let a = lo.min(j);
                let b = hi.max(j + 1);
                let o = p.ops[j];
                if b - a >= W || o.code != Code::Mul || o.a != v && o.b != v {
                    continue;
                }
                self.graph[a..lo].copy_from_slice(&p.ops[a..lo]);
                self.graph[hi..b].copy_from_slice(&p.ops[hi..b]);
                self.graph[b] = Op {
                    code: Code::Copy,
                    a: v,
                    b: v,
                };
                for k in [i, j] {
                    let m = &mut self.graph[k];
                    if m.a == v {
                        m.a = N + b
                    } else {
                        m.b = N + b
                    }
                }
                self.order.clear();
                self.order.extend(a..lo);
                self.order.extend_from_slice(&core);
                self.order.extend(hi..b);
                let pos = self
                    .order
                    .iter()
                    .position(|&id| id == i || id == j)
                    .unwrap();
                self.order.insert(pos, b);
                let expanded = Plan {
                    source: v,
                    gap: a + pos,
                    plain: false,
                    split: 64 + plan.split,
                    left: t.chain(i.min(j), 0),
                    right: t.chain(i.max(j), 0),
                    ..plan
                };
                self.place((t, e, c), role, expanded, (a, b), work, target);
                for next in tight::orders(&self.graph, &self.order, a, b, c.roles.tight) {
                    let gap = a + next.iter().position(|&id| id == b).unwrap();
                    self.order = next;
                    self.place(
                        (t, e, c),
                        role,
                        Plan { gap, ..expanded },
                        (a, b),
                        work,
                        target,
                    );
                }
                self.graph[i] = op;
            }
        }
        self.order = core;
    }
    fn place(
        &mut self,
        data: (&Index<'_>, &mut Engine, &Config),
        role: Role,
        plan: Plan,
        span: (usize, usize),
        work: &mut Work,
        target: &mut i32,
    ) {
        let (t, e, c) = data;
        let (lo, hi) = span;
        self.price((t, e, c), plan, (lo, hi), work, target);
        if c.roles.regroup == 0 {
            return;
        }
        let mut tries = 0;
        for pos in 1..self.order.len() {
            let root = self.order[pos];
            let out = self.graph[root];
            if out.code != Code::Add || role.key(t.tags[N + root]).is_none() {
                continue;
            }
            for (mid, other) in [(out.a, out.b), (out.b, out.a)] {
                if mid < N + lo || t.lives[mid].2 != 1 {
                    continue;
                }
                let inner = mid - N;
                let op = self.graph[inner];
                if op.code != Code::Add {
                    continue;
                }
                // The old intermediate has just one consumer, so placing
                // it next to its parent is topologically valid in either
                // association, even if the sibling used to appear later.
                let i = self.order[..pos].iter().position(|&x| x == inner).unwrap();
                self.order[i..pos].rotate_left(1);
                for (u, v) in [(op.a, op.b), (op.b, op.a)] {
                    self.graph[inner] = Op {
                        code: Code::Add,
                        a: u,
                        b: other,
                    };
                    self.graph[root] = Op {
                        code: Code::Add,
                        a: mid,
                        b: v,
                    };
                    self.price((t, e, c), plan, (lo, hi), work, target);
                    tries += 1;
                    if tries == c.roles.regroup {
                        break;
                    }
                }
                self.order[i..pos].rotate_right(1);
                self.graph[inner] = op;
                self.graph[root] = out;
                if tries >= c.roles.regroup {
                    return;
                }
            }
        }
    }
    fn price(
        &self,
        data: (&Index<'_>, &mut Engine, &Config),
        plan: Plan,
        span: (usize, usize),
        work: &mut Work,
        target: &mut i32,
    ) {
        let (t, e, c) = data;
        let (lo, hi) = span;
        work.tried += 1;
        if let Some(q) = e.splice(
            t,
            plan,
            *target,
            c.nodes,
            (lo, hi, &self.order),
            &self.graph,
        ) {
            *target = q.saving + 1;
            work.best = Some(q);
        }
        if c.roles.motion == 0 {
            return;
        }
        let state = super::motion::State::new(t, &self.graph, &self.order, lo, hi);
        let mut list = [0usize; W];
        let mut hashes = [0u64; 8];
        for mode in 0..c.roles.motion {
            state.choose(mode, &mut list);
            let order = &list[..self.order.len()];
            if order == self.order {
                continue;
            }
            let code = order
                .iter()
                .fold(0u64, |acc, &v| acc.wrapping_mul(67).wrapping_add(v as u64));
            if hashes[..mode].contains(&code) {
                continue;
            }
            hashes[mode] = code;
            work.tried += 1;
            if let Some(q) = e.splice(t, plan, *target, c.nodes, (lo, hi, order), &self.graph) {
                *target = q.saving + 1;
                work.best = Some(q);
            }
        }
    }
}
pub fn search(t: &Index<'_>, e: &mut Engine, c: &Config, mut target: i32) -> Work {
    if c.roles.weave > 0 {
        return weave::search(t, e, c, target);
    }
    let mut scratch = Scratch::new(t);
    let mut out = Work::default();
    let p = t.p;
    e.activate(p, None);
    for axis in 1..=2 {
        if c.roles.axis & axis == 0 {
            continue;
        }
        let mut all = [(); 16].map(|_| Vec::<(usize, usize)>::new());
        for (i, o) in p.ops.iter().enumerate() {
            if o.code == Code::Mul {
                let tag = t.tags[N + i];
                let (r, k) = classify(tag, axis).unwrap();
                all[r].push((i, (k - 16) * 16 + (tag as u16).trailing_zeros() as usize));
            }
        }
        for a in 0..15 {
            for b in a + 1..16 {
                let choices = if c.roles.cycle == 2 {
                    16..17
                } else {
                    b + 1..16
                };
                for z in choices {
                    let mut role = Role {
                        axis,
                        lines: [a, b, z],
                        n: c.roles.cycle,
                        step: 1,
                        mask: u32::MAX,
                    };
                    scratch.list.clear();
                    scratch.list.extend_from_slice(&all[a]);
                    scratch.list.extend_from_slice(&all[b]);
                    if z != 16 {
                        scratch.list.extend_from_slice(&all[z])
                    }
                    scratch.list.sort_unstable();
                    let n = scratch.list.len();
                    for start in 0..n - 1 {
                        let first = scratch.list[start].0;
                        if t.rank[first] < c.low || t.rank[first] >= c.high {
                            continue;
                        }
                        let mut parity = [0u64; 4];
                        role.mask = if c.roles.subset > 0 { 0 } else { u32::MAX };
                        let mut other = [0u64; 4];
                        for j in start..(start + role.n * c.roles.width).min(n) {
                            let (last, k) = scratch.list[j];
                            if last - first >= W {
                                break;
                            }
                            role.mask |= (1 << (k % 16)) | (1 << (16 + k / 16));
                            let bit = 1u64 << (k % 64);
                            if role.n == 2 {
                                parity[k / 64] ^= bit
                            } else {
                                let tag = t.tags[N + last];
                                let lane = role.key(tag).unwrap().0;
                                if lane != 2 {
                                    parity[k / 64] ^= bit
                                }
                                if lane != 1 {
                                    other[k / 64] ^= bit
                                }
                            }
                            if parity != [0; 4] || other != [0; 4] {
                                continue;
                            }
                            out.closed += 1;
                            let before = if start > 0 {
                                scratch.list[start - 1].0 + 1
                            } else {
                                0
                            };
                            let after = if j + 1 < n {
                                scratch.list[j + 1].0
                            } else {
                                p.ops.len()
                            };
                            scratch.left.clear();
                            scratch.right.clear();
                            scratch.left.push(first);
                            scratch.right.push(last + 1);
                            if c.roles.edges > 0 {
                                for i in (first.saturating_sub(c.prior).max(before)..first).rev() {
                                    if role.key(t.tags[N + i]).is_some() {
                                        scratch.left.push(i);
                                        if scratch.left.len() > c.roles.edges {
                                            break;
                                        }
                                    }
                                }
                                for i in last + 1..(last + c.prior + 1).min(after) {
                                    if role.key(t.tags[N + i]).is_some() {
                                        scratch.right.push(i + 1);
                                        if scratch.right.len() > c.roles.edges {
                                            break;
                                        }
                                    }
                                }
                            }
                            for il in 0..scratch.left.len() {
                                for ih in 0..scratch.right.len() {
                                    let span = [scratch.left[il], scratch.right[ih], first, last];
                                    for step in 1..role.n {
                                        scratch.attempt(
                                            (t, e, c),
                                            Role { step, ..role },
                                            span,
                                            &mut out,
                                            &mut target,
                                        );
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use sutro16::Program;
    #[test]
    fn swapping_roles_preserves_the_full_output_product_set() {
        let p = Program::parse(include_str!("../../../../../seeds/best_62036.ir")).unwrap();
        let t = Index::new(&p).unwrap();
        for (cycle, flex) in [(2, 0), (2, 1), (2, 2), (3, 1)] {
            let c = Config {
                roles: Params {
                    width: 7,
                    axis: 3,
                    edges: 1,
                    mode: 0,
                    cycle,
                    motion: 3,
                    regroup: 2,
                    relay: 0,
                    weave: 0,
                    tight: 0,
                    share: 0,
                    subset: 1,
                    flex,
                },
                ..Default::default()
            };
            let r = search(&t, &mut Engine::new(&p, c.loan), &c, 0);
            assert!(r.closed >= r.paired && r.paired > 0);
            let q = r.best.unwrap().apply(&p).unwrap();
            assert!(q.verify().unwrap() <= p.score());
            assert_ne!(q.ops, p.ops);
        }
    }
}
