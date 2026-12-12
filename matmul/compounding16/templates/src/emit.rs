//! Record an independent cut replacement. Reattach outgoing names only
//! after every local producer and its final-use charge have been checked.
use crate::carrier::{FIRST, NAMES, SOURCE, TEMP};
use crate::solve::Plan;
use crate::trace::Tile;
use crate::N;
use serde_json::{json, Value};
use sutro16::{Code, Op, Program};
const NONE: usize = usize::MAX;
pub(crate) const LOCAL: usize = 1 << 27;

/// At a later cut a postponed partial sum may be emitted just before
/// the original instruction. A pulled addition instead disappears and its
/// old result name aliases the output already constructed by the edit.
#[derive(Clone, Copy, Debug, Default)]
pub struct Retime {
    pub skip: Option<(usize, usize)>,
    pub add: Option<(usize, usize, usize)>,
}
pub struct Edit {
    pub retime: Retime,
    pub lo: usize,
    pub hi: usize,
    pub gain: i32,
    pub guard: usize,
    pub left: usize,
    pub flips: Vec<(usize, usize)>,
    pub remove: Vec<usize>,
    pub reuse: Vec<(usize, usize)>,
    pub(crate) ops: Vec<(Op, usize)>,
    pub(crate) outside: Vec<(usize, usize)>,
    pub details: Value,
}
impl Edit {
    fn push(&mut self, code: Code, a: usize, b: usize, z: u8) -> usize {
        let id = LOCAL + self.ops.len();
        self.ops.push((Op { code, a, b }, z as usize));
        id
    }
    pub fn new(t: &Tile, plan: &Plan) -> Result<Self, String> {
        let mut names = vec![[NONE; NAMES]; t.raw.len()];
        let mut state = vec![];
        for (i, r) in t.raw.iter().enumerate() {
            state.push(r.policy.initial);
            names[i][if r.policy.initial != 0 { TEMP } else { SOURCE }] = r.origin;
        }
        let mut parts = t
            .groups
            .iter()
            .map(|g| {
                g.from
                    .iter()
                    .enumerate()
                    .map(|(i, &v)| (t.parts[g.start + i], v))
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        let mut e = Edit {
            retime: Retime::default(),
            lo: t.lo,
            hi: t.hi,
            gain: plan.gain,
            guard: t.hi,
            left: t.lo,
            flips: vec![],
            remove: vec![],
            reuse: vec![],
            ops: vec![],
            outside: vec![],
            details: Value::Null,
        };
        let mut todo = t.visibility();
        let mut bill = 0;
        let mut labels = vec![];
        for step in &plan.steps {
            let i = step.id as usize;
            let task = t.tasks[i];
            labels.push(task.product);
            let mut loads = [(0, task.a, step.left), (1, task.b, step.right)];
            if step.rev {
                loads.reverse()
            }
            let mut src = [NONE; 2];
            for (port, j, a) in loads {
                let r = &t.raw[j];
                let n = (r.mask & todo).count_ones() as usize;
                let route = r.policy.offers(n, state[j])[a as usize];
                let active = &mut names[j];
                active[4..].fill(NONE);
                for c in &route.up[..route.count as usize] {
                    let u = active[c.from as usize];
                    if u == NONE {
                        return Err("missing local raw source".into());
                    }
                    let new = e.push(Code::Copy, u, u, c.z);
                    active[c.name as usize] = new;
                    if (FIRST..FIRST + 2).contains(&(c.name as usize)) {
                        e.outside.push((r.exits[c.name as usize - FIRST], new))
                    }
                }
                src[port] = active[route.port as usize];
                if src[port] == NONE {
                    return Err("missing product input".into());
                }
                active[TEMP] = if (route.held as usize) < NAMES {
                    active[route.held as usize]
                } else {
                    NONE
                };
                state[j] = route.next;
                bill += route.cost;
            }
            todo ^= 1u32 << i;
            let mut remaining = step.merge;
            let mut z = if remaining > 0 { step.first } else { step.dst };
            let mut v = e.push(Code::Mul, src[0], src[1], z);
            bill += z as i32;
            let group = &t.groups[task.row];
            let row = &mut parts[task.row];
            let mut skip = 0;
            while remaining > 0 {
                let at = remaining.trailing_zeros() as usize;
                remaining &= remaining - 1;
                let (w, u) = row.remove(at - skip);
                skip += 1;
                z = if remaining == 0 { step.dst } else { w.min(z) };
                bill += z as i32;
                v = e.push(Code::Add, v, u, z);
            }
            if group.mask & todo == 0 {
                if !row.is_empty() || z != group.dst {
                    return Err("unfinished output".into());
                }
                e.outside.push((group.end, v))
            } else {
                let j = row.partition_point(|&(w, _)| w <= z);
                row.insert(j, (z, v));
            }
        }
        if todo != 0 || t.paid - bill != plan.gain {
            return Err(format!(
                "local bill mismatch {} - {bill} != {}",
                t.paid, plan.gain
            ));
        }
        e.details = json!({"at":t.start,"lo":t.lo,"hi":t.hi,"products":labels,"pattern":plan.donor,"mode":format!("{:?}",plan.mode),"saving":plan.gain,"before":t.paid,"after":bill});
        Ok(e)
    }
}
pub fn apply(p: &Program, edits: &[Edit]) -> Result<Program, String> {
    let mut q = Program {
        tiers: p.tiers[..N].to_vec(),
        ops: vec![],
        outputs: vec![],
    };
    let mut names = vec![NONE; p.tiers.len()];
    for (i, n) in names[..N].iter_mut().enumerate() {
        *n = i
    }
    let mut exterior = p.tiers.clone();
    let mut remove = vec![false; p.ops.len()];
    let mut stop = 0;
    let mut events = vec![Retime::default(); p.ops.len() + 1];
    for edit in edits {
        if edit.left < stop {
            return Err("overlapping exterior lifetimes".into());
        }
        stop = edit.guard;
        if let Some((j, v)) = edit.retime.skip {
            events[j].skip = Some((j, v));
        }
        if let Some((j, v, u)) = edit.retime.add {
            events[j].add = Some((j, v, u));
        }
        for &(id, z) in &edit.flips {
            if (N + edit.lo..N + edit.hi).contains(&id) || exterior[id] != p.tiers[id] {
                return Err("duplicate or local interval change".into());
            }
            exterior[id] = z;
        }
        for &j in &edit.remove {
            if p.ops[j].code != Code::Copy || remove[j] {
                return Err("invalid skipped copy".into());
            }
            remove[j] = true;
        }
    }
    q.tiers.copy_from_slice(&exterior[..N]);
    let mut pos = 0;
    let mut cost = p.score() as i32;
    let copy = |t: usize, q: &mut Program, names: &mut [usize]| -> Result<(), String> {
        let event = events[t];
        if let Some((_, v, u)) = event.add {
            let a = names[v];
            let b = names[u];
            if a == NONE || b == NONE {
                return Err("deferred operands are not live".into());
            }
            let dst = if event.skip.is_some_and(|(_, x)| x == v) {
                N + t
            } else {
                v
            };
            names[v] = q.tiers.len();
            q.ops.push(Op {
                code: Code::Add,
                a,
                b,
            });
            q.tiers.push(exterior[dst]);
        }
        if t == p.ops.len() {
            return Ok(());
        }
        let op = p.ops[t];
        if let Some((_, v)) = event.skip {
            if op.code != Code::Add || ![op.a, op.b].contains(&v) || names[v] == NONE {
                return Err("invalid pulled addition".into());
            }
            names[t + N] = names[v];
            return Ok(());
        }
        let (a, b) = (names[op.a], names[op.b]);
        if a == NONE || b == NONE {
            return Err("missing outward binding".into());
        }
        if remove[t] {
            names[t + N] = a;
            return Ok(());
        }
        names[t + N] = q.tiers.len();
        q.ops.push(Op { a, b, ..op });
        q.tiers.push(exterior[t + N]);
        Ok(())
    };
    for e in edits {
        if e.lo < pos {
            return Err("overlapping edits".into());
        }
        for j in pos..e.lo {
            copy(j, &mut q, &mut names)?
        }
        let base = q.tiers.len();
        for &(op, z) in &e.ops {
            let id = |v: usize| {
                if v >= LOCAL {
                    base + v - LOCAL
                } else {
                    names[v]
                }
            };
            let (a, b) = (id(op.a), id(op.b));
            if a >= q.tiers.len() || b >= q.tiers.len() {
                return Err("non-topological replacement".into());
            }
            q.ops.push(Op { a, b, ..op });
            q.tiers.push(z)
        }
        for &(v, u) in &e.outside {
            if names[v] != NONE && v >= e.lo + N {
                return Err("duplicate export".into());
            }
            names[v] = base + u - LOCAL;
        }
        for &(v, u) in &e.reuse {
            if names[u] == NONE || names[v] != NONE {
                return Err("invalid reused alias".into());
            }
            names[v] = names[u]
        }
        pos = e.hi;
        cost -= e.gain;
    }
    for j in pos..p.ops.len() {
        copy(j, &mut q, &mut names)?
    }
    copy(p.ops.len(), &mut q, &mut names)?;
    q.outputs = p.outputs.iter().map(|&v| names[v]).collect();
    if q.verify()? as i32 != cost {
        return Err("predicted cost differs from assembled program".into());
    }
    q.addresses()?;
    Ok(q)
}
