//! Combine neutral line schedules at their original coordinates. Each
//! candidate uses distinct raw identities and operation sites. Capacity
//! is still shared, so the complete assembly is checked after each step.
use super::{json, Code, Config, Index, Op, Program, Task, Value, N};
use std::cmp::Reverse;
pub(super) struct Draft {
    pub task: Task,
    pub tie: u64,
    pub exchanges: usize,
    pub saved: i32,
    pub edits: Vec<(usize, Op)>,
    pub added: Vec<[usize; 4]>,
    pub removed: Vec<usize>,
    pub tiers: Vec<[usize; 2]>,
}
impl Draft {
    fn sites(&self) -> impl Iterator<Item = usize> + '_ {
        self.edits
            .iter()
            .map(|x| x.0)
            .chain(self.added.iter().map(|x| x[0]))
            .chain(self.removed.iter().copied())
            .chain(self.tiers.iter().map(|x| x[0]))
    }
    fn names(&self, t: &Index<'_>) -> Vec<usize> {
        let [axis, _, k, l] = self.task.0;
        let mut names = vec![];
        for i in self.task.lines() {
            names.extend([k, l].map(|key| {
                if axis == 1 {
                    16 * i + key
                } else {
                    256 + 16 * key + i
                }
            }));
        }
        for &(at, op) in &self.edits {
            let old = t.p.ops[at];
            for (x, y) in [(old.a, op.a), (old.b, op.b)] {
                if x != y {
                    names.push(t.tags[x] as usize % N);
                    if y < t.tags.len() {
                        names.push(t.tags[y] as usize % N);
                    }
                }
            }
        }
        names
    }
}
/// Synthetic ids are local to a single contraction pair. Allocate a
/// separate namespace per retained script before renumbering surviving
/// old operations. Checking the result also detects accidental overlap.
fn join(p: &Program, chosen: &[Draft]) -> Result<Program, String> {
    let n = p.ops.len();
    let mut raw = vec![None; n];
    let mut removed = vec![false; n];
    let mut ops = p.ops.clone();
    let mut tiers = p.tiers.clone();
    for (i, d) in chosen.iter().enumerate() {
        let local = |v: usize| if v >= N + n { v + i * 32 } else { v };
        for &(at, mut op) in &d.edits {
            op.a = local(op.a);
            op.b = local(op.b);
            ops[at] = op;
        }
        for &[at, v, parent, z] in &d.added {
            raw[at] = Some((local(v), local(parent), z));
        }
        for &at in &d.removed {
            removed[at] = true;
        }
        for &[at, z] in &d.tiers {
            tiers[N + at] = z;
        }
    }
    let mut map = vec![usize::MAX; N + n + 32 * chosen.len()];
    for (i, v) in map[..N].iter_mut().enumerate() {
        *v = i;
    }
    let mut q = Program {
        ops: Vec::with_capacity(n),
        tiers: tiers[..N].to_vec(),
        outputs: vec![],
    };
    q.tiers.reserve(n);
    for (i, mut op) in ops.into_iter().enumerate() {
        if let Some((id, v, z)) = raw[i] {
            let a = map[v];
            if a == usize::MAX {
                return Err("dangling synthetic supplier".into());
            }
            map[id] = q.tiers.len();
            q.ops.push(Op {
                code: Code::Copy,
                a,
                b: a,
            });
            q.tiers.push(z);
        }
        if removed[i] {
            continue;
        }
        op.a = map[op.a];
        op.b = map[op.b];
        if op.a == usize::MAX || op.b == usize::MAX {
            return Err("dangling old supplier".into());
        }
        map[N + i] = q.tiers.len();
        q.ops.push(op);
        q.tiers.push(tiers[N + i]);
    }
    q.outputs = p.outputs.iter().map(|&v| map[v]).collect();
    if q.verify()? != p.score()
        || p.ops.len() as i32 - q.ops.len() as i32 != chosen.iter().map(|x| x.saved).sum::<i32>()
    {
        return Err("combined reverse schedule changed cost or copy count".into());
    }
    Ok(q)
}

pub(super) fn select(
    t: &Index<'_>,
    c: &Config,
    mut pool: Vec<Draft>,
) -> Result<(Program, Vec<Value>), String> {
    let mut q = t.p.clone();
    let mut occupied = vec![false; t.p.ops.len()];
    let mut raw = [false; N];
    let mut plans = vec![];
    let mut kept = vec![];
    pool.sort_unstable_by_key(|x| {
        let k = usize::from(c.align_bias & 1 != 0 && x.exchanges > 0);
        let b = usize::from(c.align_bias & 2 != 0 && !x.added.is_empty());
        Reverse((x.saved, k + b, x.tie))
    });
    for draft in pool {
        let names = draft.names(t);
        if names.iter().any(|&v| raw[v]) || draft.sites().any(|i| occupied[i]) {
            continue;
        }
        kept.push(draft);
        let next = join(t.p, &kept)?;
        if c.align_probe > 0 && next == q || next.addresses().is_err() {
            kept.pop();
            continue;
        }
        q = next;
        for v in names {
            raw[v] = true;
        }
        let d = kept.last().unwrap();
        for at in d.sites() {
            occupied[at] = true;
        }
        plans.push(json!({"task":d.task.ids(),"pairs":d.exchanges,"edits":d.edits.len(),"added":d.added.len(),"dropped":d.removed.len(),"tiers":d.tiers.len()}));
        if plans.len() >= c.align_stage {
            break;
        }
    }
    Ok((q, plans))
}
