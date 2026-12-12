use crate::{input::Route, search::Move, Fragment, State, N, NIL};
use sutro16::{Code, Op, Program};

pub(crate) const START: usize = usize::MAX / 2;
#[derive(Clone)]
pub struct Patch {
    pub lo: usize,
    pub hi: usize,
    pub gain: i32,
    pub order: Vec<usize>,
    /// Old operation index, old tier and new tier for private values
    /// whose storage changed within a fixed gap.
    pub recolored: Vec<(usize, usize, usize)>,
    pub(crate) incoming: Vec<(usize, usize)>,
    pub(crate) ops: Vec<(Op, usize)>,
    pub(crate) exports: Vec<(usize, usize)>,
}
impl Patch {
    /// External labels read when restoring the original operations.
    pub(crate) fn outer_sources(&self) -> impl Iterator<Item = usize> + '_ {
        self.ops
            .iter()
            .flat_map(|(op, _)| [op.a, if op.code == Code::Copy { NIL } else { op.b }])
            .filter(|&id| id < START)
    }

    /// Number of instructions emitted in place of the half-open interval.
    pub fn operations(&self) -> usize {
        self.ops.len()
    }

    /// A partition may leave one old input as an outgoing partial.
    pub(crate) fn forward(&mut self, end: usize, source: usize) {
        self.exports.push((end, source))
    }
    /// Move an outgoing definition to a synthetic SSA label, retaining
    /// the pre-window meaning of its old label for any local reads.
    pub(crate) fn remap(&mut self, old: usize, new: usize) -> Result<(), String> {
        let pair = self
            .exports
            .iter_mut()
            .find(|(v, _)| *v == old)
            .ok_or("missing partition result")?;
        pair.0 = new;
        Ok(())
    }

    /// Old definition, previous tier, new tier and last-use cut for
    /// each reassigned value crossing the right boundary.
    pub fn outgoing(&self, t: &crate::Trace<'_>) -> Vec<(usize, usize, usize, usize)> {
        self.exports
            .iter()
            .filter_map(|&(id, v)| {
                if v < START || id >= t.live.len() || t.live[id].1 <= self.hi {
                    return None;
                }
                let old = t.p.tiers[id];
                let new = self.ops[v - START].1;
                (old != new).then_some((id, old, new, t.live[id].1))
            })
            .collect()
    }

    pub(crate) fn erase(id: usize) -> Self {
        Self {
            exports: vec![],
            ..Self::redirect(id, id)
        }
    }

    pub(crate) fn substitute(p: &Program, at: usize, old: usize, new: usize) -> Self {
        let mut op = p.ops[at];
        if op.a == old {
            op.a = new
        }
        if op.b == old {
            op.b = new
        }
        Self::replace(at + N, op, p.tiers[at + N])
    }

    pub(crate) fn copy_before(p: &Program, at: usize, u: usize, v: usize, z: usize) -> Self {
        Self {
            ops: vec![
                (
                    Op {
                        code: Code::Copy,
                        a: u,
                        b: u,
                    },
                    z,
                ),
                (p.ops[at], p.tiers[at + N]),
            ],
            exports: vec![(v, START), (at + N, START + 1)],
            ..Self::erase(at + N)
        }
    }
    // Companion patches for a transfer. The transfer's main window
    // includes their full change of price in its effective budget.
    pub(crate) fn redirect(id: usize, source: usize) -> Self {
        Self {
            lo: id - N,
            hi: id - N + 1,
            gain: 0,
            order: vec![],
            recolored: vec![],
            incoming: vec![],
            ops: vec![],
            exports: vec![(id, source)],
        }
    }
    pub(crate) fn replace(id: usize, op: Op, tier: usize) -> Self {
        Self {
            ops: vec![(op, tier)],
            ..Self::redirect(id, START)
        }
    }
    pub(crate) fn insert_before(p: &Program, id: usize, e: usize, x: usize, tmp: usize) -> Self {
        let mut op = p.ops[id - N];
        if op.a == e {
            op.a = START
        } else {
            op.b = START
        }
        Self {
            ops: vec![
                (
                    Op {
                        code: Code::Add,
                        a: e,
                        b: x,
                    },
                    tmp,
                ),
                (op, p.tiers[id]),
            ],
            ..Self::redirect(id, START + 1)
        }
    }
    fn operand(
        &mut self,
        f: &Fragment,
        key: &mut State,
        mobile: &mut [usize],
        i: usize,
        r: Route,
    ) -> Result<usize, String> {
        let x = &f.raw[i];
        let pending =
            key.mobile[i] >= crate::T as u8 || x.exports.is_none() && key.todo & x.jobs == x.jobs;
        let mut u = if !(key.mobile[i] as usize).is_multiple_of(crate::T) {
            mobile[i]
        } else {
            x.permanent_id(pending)
        };
        if u == NIL {
            return Err("inactive input".into());
        }
        if r.stage != 0 {
            u = self.push(Code::Copy, u, u, r.stage)
        }
        if r.write != 0 {
            let v = self.push(Code::Copy, u, u, r.write);
            self.exports.push((x.exit, v));
            if r.use_write {
                u = x.exit
            }
        }
        if r.second != 0 {
            let v = self.push(Code::Copy, u, u, r.second);
            self.exports.push((x.secondary, v));
        }
        key.mobile[i] = r.next;
        mobile[i] = if r.fork {
            self.push(Code::Copy, u, u, 2)
        } else {
            u
        };
        Ok(u)
    }
    fn push(&mut self, code: Code, a: usize, b: usize, tier: u8) -> usize {
        let id = START + self.ops.len();
        self.ops.push((Op { code, a, b }, tier as usize));
        id
    }
    pub(crate) fn new(
        f: &Fragment,
        actions: Vec<Move>,
        bill: i32,
        plans: &crate::disjoint::Assignments,
    ) -> Result<Self, String> {
        let mut patch = Self {
            lo: f.lo,
            hi: f.hi,
            gain: f.bill - bill,
            order: vec![],
            recolored: vec![],
            incoming: vec![],
            ops: vec![],
            exports: vec![],
        };
        let mut key = f.initial;
        key.tails = f.tails();
        let mut parts: Vec<Vec<(u8, usize)>> = f
            .groups
            .iter()
            .map(|g| {
                g.inputs
                    .iter()
                    .enumerate()
                    .map(|(i, &v)| (key.parts[g.start + i], v))
                    .collect()
            })
            .collect();
        let mut mobile = f.raw.iter().map(|r| r.origin).collect::<Vec<_>>();
        let mut charge = 0;
        for mv in actions {
            let j = mv.job;
            if j >= f.size() {
                let i = j - f.size();
                if i == crate::M - 1 {
                    if let Some(gap) = &f.frozen {
                        let first = patch.ops.len();
                        for (k, &(op, z)) in gap.ops.iter().enumerate() {
                            let at = gap.start + k;
                            patch.exports.push((at + N, START + patch.ops.len()));
                            patch.ops.push((op, z));
                            if op.code == Code::Mul {
                                patch.order.push(at);
                            }
                        }
                        let (cost, change) = gap.replay(mv.merge, plans);
                        for (k, z) in change {
                            let old = std::mem::replace(&mut patch.ops[first + k].1, z);
                            if old != z {
                                patch.recolored.push((gap.start + k, old, z));
                            }
                        }
                        charge += cost;
                        key.tails ^= crate::disjoint::BARRIER;
                        continue;
                    }
                }
                if i >= f.move_start() {
                    if mv.merge != 0 {
                        let idx = f.moves[i - f.move_start()];
                        let terms = &mut parts[idx];
                        let (_, u) = terms.remove(mv.merge.trailing_zeros() as usize);
                        let v = patch.push(Code::Copy, u, u, mv.dst);
                        charge += mv.dst as i32;
                        if mv.hold {
                            let at = terms.partition_point(|(w, _)| *w <= mv.dst);
                            terms.insert(at, (mv.dst, v));
                        } else {
                            if !terms.is_empty() {
                                return Err("unfinished relay".into());
                            }
                            patch.exports.push((f.groups[idx].end, v));
                        }
                    }
                    key.tails ^= 1 << i;
                    continue;
                }
                let start = f.groups.len() + f.events.len() + f.partials.len();
                if i >= start {
                    if mv.x.stage != 0 {
                        let id = f.relays[i - start];
                        patch.operand(f, &mut key, &mut mobile, id, mv.x)?;
                        charge += mv.x.fee;
                    }
                    key.tails ^= 1 << i;
                    continue;
                }
                if i >= f.groups.len() + f.events.len() {
                    if mv.merge != 0 {
                        let group = f.partials[i - f.groups.len() - f.events.len()];
                        let terms = &mut parts[group];
                        let left = mv.merge.trailing_zeros() as usize;
                        let right = (mv.merge & (mv.merge - 1)).trailing_zeros() as usize;
                        let (_, b) = terms.remove(right);
                        let (_, a) = terms.remove(left);
                        let result = patch.push(Code::Add, a, b, mv.dst);
                        charge += mv.dst as i32;
                        let pos = terms.partition_point(|(w, _)| *w <= mv.dst);
                        terms.insert(pos, (mv.dst, result));
                    }
                    key.tails ^= 1 << i;
                    continue;
                }
                if i >= f.groups.len() {
                    let id = f.events[i - f.groups.len()];
                    patch.operand(f, &mut key, &mut mobile, id, mv.x)?;
                    charge += mv.x.fee;
                    key.tails ^= 1 << i;
                    continue;
                }
                let terms = &mut parts[i];
                if terms.is_empty() {
                    return Err("missing delayed sum".into());
                }
                let (mut z, mut acc) = terms.remove(0);
                if terms.is_empty() {
                    acc = patch.push(Code::Copy, acc, acc, mv.dst);
                    charge += mv.dst as i32;
                }
                z = z.min(mv.prod);
                while !terms.is_empty() {
                    let (w, t) = terms.remove(0);
                    z = if terms.is_empty() { mv.dst } else { z.min(w) };
                    acc = patch.push(Code::Add, acc, t, z);
                    charge += z as i32;
                }
                if mv.hold {
                    terms.push((mv.dst, acc));
                } else {
                    patch.exports.push((f.groups[i].end, acc));
                }
                key.tails ^= 1 << i;
                continue;
            }
            let p = f.products[j];
            patch.order.push(p.id - N);
            let mut src = [NIL; 2];
            let mut inp = [(0, p.x, mv.x), (1, p.y, mv.y)];
            if mv.reverse {
                inp.reverse()
            }
            for (port, i, r) in inp {
                src[port] = patch.operand(f, &mut key, &mut mobile, i, r)?;
                charge += r.fee;
            }
            let g = &f.groups[p.g];
            let mut cur = patch.push(Code::Mul, src[0], src[1], mv.prod);
            charge += mv.prod as i32;
            let mut z = mv.prod;
            let mut todo = mv.merge;
            let terms = &mut parts[p.g];
            let mut skip = 0;
            while todo != 0 {
                let i = todo.trailing_zeros() as usize;
                todo &= todo - 1;
                let (w, t) = terms.remove(i - skip);
                skip += 1;
                z = if todo == 0 { mv.dst } else { w.min(z) };
                cur = patch.push(Code::Add, cur, t, z);
                charge += z as i32;
            }
            key.todo ^= 1 << j;
            if key.todo & g.jobs == 0 && key.tails & (1 << p.g) == 0 && !mv.hold {
                if !terms.is_empty() || z != g.tier && !g.output && f.destinations.is_none() {
                    return Err("unfinished sum".into());
                }
                patch.exports.push((g.end, cur));
            } else {
                let pos = terms.partition_point(|(w, _)| *w <= z);
                terms.insert(pos, (z, cur));
            }
        }
        if charge != bill || key.todo != 0 || key.tails != 0 {
            return Err(format!("fragment accounting mismatch {charge} {bill}"));
        }
        Ok(patch)
    }
}
/// Undo any subset of an ordered batch of ordinary solves. A later
/// inverse reads the prior patch's new labels. If that patch is undone
/// too, apply() rebinds those reads to the restored definitions.
pub(crate) fn inverses(p: &Program, patches: &[Patch]) -> Result<Vec<Patch>, String> {
    let mut renamed = vec![NIL; p.tiers.len()];
    let mut old = 0;
    let mut offset = 0;
    let mut out = vec![];
    for edit in patches {
        if edit.lo < old || !edit.incoming.is_empty() {
            return Err("unsupported inverse patch".into());
        }
        let lo = offset + edit.lo - old;
        let hi = lo + edit.ops.len();
        for (i, u) in renamed
            .iter_mut()
            .enumerate()
            .take(N + edit.lo)
            .skip(if old == 0 { 0 } else { N + old })
        {
            *u = offset + i - old;
        }
        let mut undo = Patch {
            lo,
            hi,
            gain: -edit.gain,
            order: vec![],
            incoming: vec![],
            recolored: vec![],
            ops: vec![],
            exports: vec![],
        };
        for i in edit.lo..edit.hi {
            let mut op = p.ops[i];
            let bind = |v: usize| {
                if v >= N + edit.lo {
                    START + (v - N - edit.lo)
                } else {
                    renamed[v]
                }
            };
            op.a = bind(op.a);
            op.b = bind(op.b);
            if op.a == NIL || op.b == NIL {
                return Err("missing original input in inverse".into());
            }
            undo.ops.push((op, p.tiers[i + N]));
        }
        for &(id, v) in &edit.exports {
            if !(N + edit.lo..N + edit.hi).contains(&id) || v < START {
                return Err("nonlocal inverse export".into());
            }
            let u = N + lo + (v - START);
            undo.exports.push((u, START + (id - N - edit.lo)));
            renamed[id] = u;
        }
        old = edit.hi;
        offset = hi;
        out.push(undo)
    }
    Ok(out)
}
/// Rebind temporary definitions after a collection of disjoint fragments.
/// Complete physical replay checks the symbolic result and the exact bill.
pub fn apply(p: &Program, patches: Vec<&Patch>) -> Result<Program, String> {
    let child = assemble_verified_graph(p, patches)?;
    let physical = child.emit()?;
    if Program::parse(&physical)?.verify()? != child.score() {
        return Err("physical replay mismatch".into());
    }
    Ok(child)
}

/// The pooled beam can exceed an individual tier before physical
/// recovery. Keep this helper private to the crate. It never allows an
/// unverified polynomial or an incorrect predicted cost through.
pub(crate) fn assemble_verified_graph(
    p: &Program,
    mut patches: Vec<&Patch>,
) -> Result<Program, String> {
    patches.sort_by_key(|x| x.lo);
    let mut old = 0;
    let mut map = vec![NIL; 2 * p.tiers.len()];
    let mut child = Program {
        tiers: p.tiers[..N].to_vec(),
        ops: vec![],
        outputs: vec![],
    };
    for (i, v) in map[..N].iter_mut().enumerate() {
        *v = i
    }
    let mut expected = p.score() as i32;
    let append_old = |i: usize, child: &mut Program, map: &mut [usize]| -> Result<(), String> {
        let mut op = p.ops[i];
        op.a = map[op.a];
        op.b = map[op.b];
        if op.a == NIL || op.b == NIL {
            return Err("missing exterior binding".into());
        }
        map[i + N] = child.tiers.len();
        child.ops.push(op);
        child.tiers.push(p.tiers[i + N]);
        Ok(())
    };
    for patch in patches {
        if patch.lo < old {
            return Err("overlapping edits".into());
        }
        for i in old..patch.lo {
            append_old(i, &mut child, &mut map)?
        }
        let at = child.tiers.len();
        for &(id, z) in &patch.incoming {
            let target = map[id];
            if target >= at {
                return Err("missing repriced entry".into());
            }
            child.tiers[target] = z;
        }
        for &(id, local) in &patch.exports {
            map[id] = if local < START {
                map[local]
            } else {
                at + (local - START)
            }
        }
        for &(mut op, z) in &patch.ops {
            let bind = |v: usize| if v >= START { at + (v - START) } else { map[v] };
            op.a = bind(op.a);
            op.b = bind(op.b);
            if op.a >= child.tiers.len() || op.b >= child.tiers.len() {
                return Err("unavailable source".into());
            }
            child.tiers.push(z);
            child.ops.push(op);
        }
        old = patch.hi;
        expected -= patch.gain;
    }
    for i in old..p.ops.len() {
        append_old(i, &mut child, &mut map)?
    }
    child.outputs = p.outputs.iter().map(|&v| map[v]).collect();
    let actual = child.verify()?;
    if actual as i32 != expected {
        return Err(format!("expected {expected}, verified {actual}"));
    }
    Ok(child)
}
