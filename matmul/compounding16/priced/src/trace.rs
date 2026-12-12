//! An edit is a small graph substitution. Assign a unique time slot to each
//! new operation, preserve the surrounding graph, and recompute every life
//! incident to the substitution. Storage tiers are chosen by a separate model.
use std::collections::{BTreeMap, BTreeSet};
use sutro16::{Code, Op, Program};

pub const N: usize = 512;
pub const STEP: usize = 4;
pub const U: usize = usize::MAX;
pub const RAW: u32 = 1 << 31;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, Ord, PartialOrd)]
pub struct Life {
    pub v: usize,
    pub a: usize,
    pub b: usize,
    pub w: usize,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct Change {
    pub v: usize,
    /// Zero deletes the old instruction.
    pub at: usize,
    pub op: Op,
}

#[derive(Clone, Debug)]
pub struct Patch {
    pub kind: &'static str,
    pub changes: Vec<Change>,
    pub inputs: Vec<(usize, usize)>,
    pub outputs: Vec<(usize, usize)>,
    /// Exclusive access to rewritten ops, old/new sources and empty slots.
    pub locks: Vec<usize>,
    /// Retire the old lives in this list. Unchanged lives remain flexible.
    pub retire: Vec<usize>,
    pub create: Vec<Life>,
}

pub struct Trace {
    pub p: Program,
    pub lives: Vec<Life>,
    pub uses: Vec<Vec<usize>>,
    pub owner: Vec<usize>,
    pub groups: Vec<Vec<usize>>,
    pub exit: usize,
    pub k: usize,
    /// Free slots in the incumbent immediately after an instruction.
    pub free: Vec<Vec<i32>>,
}

pub fn sources(op: Op) -> impl Iterator<Item = usize> {
    [op.a, if op.code == Code::Copy { U } else { op.b }]
        .into_iter()
        .filter(|v| *v != U)
}
pub fn birth(v: usize) -> usize {
    v.saturating_sub(N - 1) * STEP
}

impl Trace {
    pub fn new(p: Program) -> Result<Self, String> {
        let tags = p.tags()?;
        let owner = tags
            .iter()
            .map(|&x| {
                if x & RAW != 0 {
                    (x ^ RAW) as usize
                } else {
                    N + (x >> 16) as usize
                }
            })
            .collect::<Vec<_>>();
        let mut groups = vec![vec![]; N + 256];
        let k = p.tiers.iter().copied().max().ok_or("no tiers")? + 1;
        if k > 40 {
            return Err("only traces using <=39 tiers are supported".into());
        }
        let mut uses = vec![Vec::new(); p.tiers.len()];
        for (i, &op) in p.ops.iter().enumerate() {
            for x in sources(op) {
                uses[x].push(N + i)
            }
            if op.a == op.b && op.code != Code::Copy {
                return Err("duplicate operand".into());
            }
            if op.code == Code::Copy && owner[N + i] >= N {
                return Err("copies of partial sums are unsupported".into());
            }
        }
        let exit = (p.ops.len() + 1) * STEP;
        for &v in &p.outputs {
            uses[v].push(U)
        }
        let mut lives = vec![];
        let mut free = vec![vec![0; exit + 1]; k + 1];
        for v in 0..p.tiers.len() {
            let w = uses[v].len();
            if w == 0 || (owner[v] >= N && w != 1) {
                return Err("expected used inputs and single-use reductions".into());
            }
            let b = if uses[v][w - 1] == U {
                exit
            } else {
                birth(uses[v][w - 1])
            };
            let a = birth(v);
            lives.push(Life { v, a, b, w });
            groups[owner[v]].push(v);
            let z = p.tiers[v];
            free[z][a] -= 1;
            free[z][b] += 1;
        }
        for (z, row) in free.iter_mut().enumerate().skip(1) {
            let mut r = 2 * z as i32 - 1;
            for x in row {
                r += *x;
                if r < 0 {
                    return Err("incumbent is over capacity".into());
                }
                *x = r;
            }
        }
        Ok(Self {
            p,
            lives,
            uses,
            owner,
            groups,
            exit,
            k,
            free,
        })
    }
    pub fn original(&self, v: usize) -> Change {
        Change {
            v,
            at: birth(v),
            op: self.p.ops[v - N],
        }
    }

    /// Check chronological feasibility of one candidate and compute its
    /// signed interval changes without walking the unchanged program.
    pub fn patch(&self, kind: &'static str, mut changes: Vec<Change>) -> Option<Patch> {
        let n = self.lives.len();
        if changes.iter().any(|c| c.v < N) {
            return None;
        }
        changes.retain(|c| c.v >= n || c.at != birth(c.v) || c.op != self.p.ops[c.v - N]);
        if changes.is_empty() {
            return None;
        }
        changes.sort_unstable_by_key(|c| c.v);
        let mut locks = vec![];
        let mut extra = n;
        let mut slots = vec![];
        for (i, c) in changes.iter().enumerate() {
            let v = c.v;
            if v < N || (i > 0 && changes[i - 1].v == v) || c.at >= self.exit {
                return None;
            }
            if v == extra {
                if c.at == 0 {
                    return None;
                }
                extra += 1
            } else if v > extra {
                return None;
            }
            if c.at != 0 && (v >= n || c.at != birth(v)) {
                if c.at % STEP == 0 {
                    let displaced = N - 1 + c.at / STEP;
                    if !changes.iter().any(|x| x.v == displaced && x.at != c.at) {
                        return None;
                    }
                }
                if slots.contains(&c.at) {
                    return None;
                }
                slots.push(c.at)
            }
            if v < n {
                locks.push(v);
                let old = self.original(v);
                for x in sources(old.op) {
                    if c.at != old.at || !sources(c.op).any(|w| w == x) {
                        locks.push(x)
                    }
                }
            }
            if c.at != 0 {
                if c.op.code != Code::Copy && c.op.a == c.op.b {
                    return None;
                }
                for x in sources(c.op) {
                    if x >= n {
                        continue;
                    }
                    if v >= n || c.at != birth(v) || !sources(self.p.ops[v - N]).any(|w| w == x) {
                        locks.push(x)
                    }
                }
            }
        }
        for c in &changes {
            if c.at != 0 && sources(c.op).any(|x| x >= extra) {
                return None;
            }
        }
        locks.sort_unstable();
        locks.dedup();
        let mut retire = vec![];
        let mut create = vec![];
        for v in locks.iter().copied().chain(n..extra) {
            let a = changes
                .iter()
                .find(|c| c.v == v)
                .map_or_else(|| birth(v), |c| c.at);
            let mut w = 0;
            let mut b = 0;
            if v < n {
                for &dst in &self.uses[v] {
                    if changes.iter().any(|c| c.v == dst) {
                        continue;
                    }
                    let t = if dst == U { self.exit } else { birth(dst) };
                    if a >= t {
                        return None;
                    }
                    b = b.max(t);
                    w += 1;
                }
            }
            for c in &changes {
                if c.at > 0 && sources(c.op).any(|x| x == v) {
                    if a >= c.at {
                        return None;
                    }
                    b = b.max(c.at);
                    w += 1;
                }
            }
            let dead = v >= N && a == 0;
            if dead != (w == 0) {
                return None;
            }
            let life = Life { v, a, b, w };
            if v < n && life == self.lives[v] {
                continue;
            }
            if v < n {
                retire.push(v)
            }
            if w != 0 {
                create.push(life)
            }
        }
        if retire.is_empty() && create.is_empty() {
            return None;
        }
        locks.extend(slots.into_iter().map(|t| t + n));
        Some(Patch {
            kind,
            changes,
            locks,
            retire,
            create,
            inputs: vec![],
            outputs: vec![],
        })
    }

    /// Apply a compatible set of edits simultaneously, renumber SSA values
    /// chronologically, then check the selected intervals against the result.
    pub fn build(
        &self,
        patches: &[&Patch],
        tiers: &BTreeMap<Life, usize>,
    ) -> Result<Program, String> {
        let out = self.uncolored(patches, tiers)?;
        out.addresses()?;
        Ok(out)
    }

    pub fn uncolored(
        &self,
        patches: &[&Patch],
        tiers: &BTreeMap<Life, usize>,
    ) -> Result<Program, String> {
        let n = self.lives.len();
        let mut lives = self.lives.clone();
        let mut occupied = BTreeSet::new();
        let mut active = (N..n).map(|v| self.original(v)).collect::<Vec<_>>();
        let mut z = self.p.tiers.clone();
        for (&q, &tier) in tiers {
            if q.v < n && q == lives[q.v] {
                z[q.v] = tier
            }
        }
        let mut input = (0..N).collect::<Vec<_>>();
        let mut output = (0..256).collect::<Vec<_>>();
        for patch in patches {
            for &(i, j) in &patch.inputs {
                input[i] = j
            }
            for &(i, j) in &patch.outputs {
                output[i] = j
            }
            if patch.locks.iter().any(|&v| !occupied.insert(v)) {
                return Err("incompatible substitutions".into());
            }
            let off = active.len() + N - n;
            let remap = |v: usize| if v >= n { v + off } else { v };
            for c in &patch.changes {
                let v = remap(c.v);
                let op = Op {
                    code: c.op.code,
                    a: remap(c.op.a),
                    b: remap(c.op.b),
                };
                let x = Change { v, at: c.at, op };
                if v >= n {
                    if v != active.len() + N {
                        return Err("non-contiguous insertion".into());
                    }
                    active.push(x);
                    lives.push(Life {
                        v,
                        a: 0,
                        b: 0,
                        w: 0,
                    });
                    z.push(0);
                } else {
                    active[v - N] = x
                }
            }
            for &q in &patch.create {
                let v = remap(q.v);
                lives[v] = Life { v, ..q };
                z[v] = *tiers.get(&q).ok_or("unassigned replacement life")?;
            }
        }
        active.retain(|c| c.at > 0);
        active.sort_unstable_by_key(|c| c.at);
        let mut ids = vec![U; z.len()];
        ids[..N].copy_from_slice(&input);
        let mut out = Program {
            ops: vec![],
            tiers: z[..N].to_vec(),
            outputs: vec![],
        };
        let mut clock = vec![0];
        let mut names = vec![U; N];
        for i in 0..N {
            out.tiers[input[i]] = z[i];
            names[input[i]] = i
        }
        if names.contains(&U) {
            return Err("invalid permutation of inputs".into());
        }
        for c in active {
            if *clock.last().unwrap() >= c.at || ids[c.op.a] == U || ids[c.op.b] == U {
                return Err("invalid schedule".into());
            }
            clock.push(c.at);
            names.push(c.v);
            ids[c.v] = out.tiers.len();
            out.tiers.push(z[c.v]);
            out.ops.push(Op {
                a: ids[c.op.a],
                b: ids[c.op.b],
                code: c.op.code,
            });
        }
        clock.push(self.exit);
        out.outputs = vec![U; 256];
        for (i, &v) in self.p.outputs.iter().enumerate() {
            out.outputs[output[i]] = ids[v]
        }
        out.verify()?;
        for (i, (a, b, w)) in out.lives().into_iter().enumerate() {
            let v = names[i];
            if lives[v]
                != (Life {
                    v,
                    a: clock[a],
                    b: clock[b],
                    w,
                })
            {
                return Err(format!("wrong life for {v}"));
            }
        }
        Ok(out)
    }
}
