//! Move a mobile copy to a different inner index. The old products
//! now read the exterior input, and one corresponding product per
//! affected output reads the new copy. The more general rule can
//! serve an unrelated group of products. Every product still reads
//! the same two raw labels.
use super::{sources, substitute, Code, Op, Trace, N, T};

#[derive(Default)]
pub(super) struct Pivot {
    pub redirected: bool,
    source: usize,
    alias: usize,
    target: usize,
    selected: Vec<usize>,
}
impl Pivot {
    pub fn choices(t: &Trace<'_>, mobile: &[bool; T], gap: usize) -> Vec<Vec<Self>> {
        let mut choices: Vec<Vec<Self>> = (0..t.p.ops.len()).map(|_| vec![]).collect();
        if gap == 0 {
            return choices;
        }
        let side = |v: usize| ((t.tags[v] >> 8) & 1) as usize;
        let output = |id: usize| (t.tags[N + id] >> 16) as usize;
        let mut direct = vec![vec![]; 512];
        for (i, &op) in t.p.ops.iter().enumerate() {
            if op.code == Code::Mul {
                for v in sources(op) {
                    if !mobile[t.p.tiers[v]] {
                        direct[256 * side(v) + output(i)].push((v, i));
                    }
                }
            }
        }
        for (i, &op) in t.p.ops.iter().enumerate() {
            let alias = N + i;
            if op.code != Code::Copy || !mobile[t.p.tiers[alias]] || t.tags[alias] >> 31 == 0 {
                continue;
            }
            let reads = &t.reads[alias];
            let Some(&first) = reads.first() else {
                continue;
            };
            if reads
                .iter()
                .any(|&u| t.p.ops[u].code != Code::Mul || u.abs_diff(i) > gap)
            {
                continue;
            }
            let row = |u| &direct[256 * side(alias) + output(u)];
            for &(target, a) in row(first) {
                if t.tags[target] == t.tags[alias] || a.abs_diff(i) > gap {
                    continue;
                }
                let selected: Vec<_> = reads
                    .iter()
                    .filter_map(|&u| {
                        row(u)
                            .iter()
                            .find(|&&(v, b)| v == target && b.abs_diff(i) <= gap)
                            .map(|p| p.1)
                    })
                    .collect();
                if selected.len() == reads.len() {
                    choices[i].push(Self {
                        redirected: false,
                        source: op.a,
                        alias,
                        target,
                        selected,
                    });
                }
            }
        }
        choices
    }
    /// Keep a mobile copy tick, send its users to the exterior
    /// parent and serve any consecutive group of direct products
    /// of another exterior value instead. A group can cross rows
    /// or columns and need not share an output with the old users.
    pub fn extend(
        t: &Trace<'_>,
        mobile: &[bool; T],
        gap: usize,
        size: usize,
        choices: &mut [Vec<Self>],
    ) {
        if gap == 0 {
            return;
        }
        for (i, &op) in t.p.ops.iter().enumerate() {
            let alias = N + i;
            if op.code != Code::Copy || !mobile[t.p.tiers[alias]] || t.tags[alias] >> 31 == 0 {
                continue;
            }
            let reads = &t.reads[alias];
            if reads.is_empty() || reads.iter().any(|&u| u.abs_diff(i) > gap) {
                continue;
            }
            let count = if size == 0 { reads.len() } else { size };
            let mut candidates = std::collections::BTreeMap::<usize, Vec<usize>>::new();
            let end = t.p.ops.len().min(i.saturating_add(gap).saturating_add(1));
            for id in i.saturating_sub(gap)..end {
                let product = t.p.ops[id];
                if product.code != Code::Mul {
                    continue;
                }
                for v in sources(product) {
                    if v != op.a && !mobile[t.p.tiers[v]] {
                        candidates.entry(v).or_default().push(id);
                    }
                }
            }
            let matched = choices[i].len();
            for (target, indices) in candidates {
                for selected in indices.windows(count) {
                    if selected.iter().any(|u| reads.contains(u)) {
                        continue;
                    }
                    if choices[i][..matched].iter().any(|p| {
                        p.target == target
                            && p.selected.len() == count
                            && p.selected.iter().all(|u| selected.contains(u))
                    }) {
                        continue;
                    }
                    choices[i].push(Self {
                        redirected: true,
                        source: op.a,
                        alias,
                        target,
                        selected: selected.to_vec(),
                    });
                }
            }
        }
    }
    fn group<'a>(&'a self, t: &'a Trace<'_>) -> impl Iterator<Item = usize> + 'a {
        t.reads[self.alias].iter().chain(&self.selected).copied()
    }
    pub fn ready(&self, t: &Trace<'_>, done: impl Fn(usize) -> bool) -> bool {
        self.group(t).all(|u| !done(u))
    }
    pub fn closes(&self, t: &Trace<'_>, id: usize, done: impl Fn(usize) -> bool) -> bool {
        self.group(t).all(|u| u == id || done(u))
    }
    pub fn last(&self, t: &Trace<'_>, v: usize, done: impl Fn(usize) -> bool) -> bool {
        if v == self.alias {
            return self.selected.iter().all(|&u| done(u));
        }
        if v == self.target {
            return t.reads[v]
                .iter()
                .all(|&u| done(u) || self.selected.contains(&u));
        }
        t.reads[v].iter().all(|&u| done(u))
            && (v != self.source || t.reads[self.alias].iter().all(|&u| done(u)))
    }
    pub fn redirect(&self, op: Op, id: usize) -> Op {
        if id + N == self.alias {
            return substitute(op, 0, self.target);
        }
        for (k, v) in sources(op).enumerate() {
            if v == self.alias {
                return substitute(op, k, self.source);
            }
            if v == self.target && self.selected.contains(&id) {
                return substitute(op, k, self.alias);
            }
        }
        op
    }
    pub fn apply(&self, t: &Trace<'_>, ops: &mut [Op], used: &mut [bool]) -> Result<(), String> {
        for i in std::iter::once(self.alias - N).chain(self.group(t)) {
            if used[i] {
                return Err("intersecting raw pivot".into());
            }
            used[i] = true;
            ops[i] = self.redirect(ops[i], i);
        }
        Ok(())
    }
}
