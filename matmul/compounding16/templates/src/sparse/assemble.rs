use super::*;
use crate::carrier::{FIRST, NAMES, SOURCE, TEMP};
use crate::emit::{Edit, LOCAL};
use solve::Plan;
use sutro16::Op;

fn push(out: &mut Edit, code: Code, a: usize, b: usize, z: u8) -> usize {
    let id = LOCAL + out.ops.len();
    out.ops.push((Op { code, a, b }, z as usize));
    id
}
fn insert(row: &mut Vec<(u8, usize)>, z: u8, v: usize) {
    let j = row.partition_point(|&(u, _)| u <= z);
    row.insert(j, (z, v))
}
impl Window {
    pub(super) fn build(&self, t: &Trace<'_>, s: &Selection, plan: &Plan) -> Result<Edit, String> {
        let mut out = Edit {
            lo: self.lo,
            hi: self.hi,
            left: self.lo,
            guard: self.hi,
            flips: vec![],
            remove: vec![],
            reuse: vec![],
            retime: Default::default(),
            ops: vec![],
            outside: vec![],
            gain: plan.gain,
            details: Value::Null,
        };
        let off = N + self.lo;
        let tier = |v| self.profile.tier(t.p, v) as u8;
        for &(v, nz) in &self.profile.moves {
            let (a, b, _) = t.live[v];
            out.left = out.left.min(a.saturating_sub(1));
            out.guard = out.guard.max(b);
            if v < off || v >= N + self.hi {
                out.flips.push((v, nz))
            }
        }
        let mut map = vec![NONE; self.hi - self.lo];
        let value = |id: usize, map: &[usize]| -> Result<usize, String> {
            let v = if id < off || id >= LOCAL {
                id
            } else {
                map[id - off]
            };
            if v == NONE {
                Err(format!("missing input {id} at {}", s.start))
            } else {
                Ok(v)
            }
        };
        let mut mobile = vec![[NONE; NAMES]; self.raw.len()];
        for (i, r) in self.raw.iter().enumerate() {
            mobile[i][if r.policy.initial == 0 { SOURCE } else { TEMP }] = r.origin
        }
        let mut parts = self
            .groups
            .iter()
            .map(|g| {
                g.from
                    .iter()
                    .enumerate()
                    .map(|(i, &v)| (self.initial.parts[g.start + i], v))
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        let mut key = self.initial;
        let mut cursor = 0;
        let mut bill = 0;
        let mut ord = vec![];
        let mut times = vec![];
        let mut shifts = 0;
        let mut copies = vec![];
        let mut partials = vec![];
        let copy_fixed = |i: usize, out: &mut Edit, map: &mut [usize]| -> Result<(), String> {
            let op = t.p.ops[i];
            let u = push(
                out,
                op.code,
                value(op.a, map)?,
                value(op.b, map)?,
                tier(N + i),
            );
            map[i - self.lo] = u;
            Ok(())
        };
        for &(at, m) in &plan.moves {
            while cursor < at {
                copy_fixed(self.fixed[cursor], &mut out, &mut map)?;
                cursor += 1;
            }
            let z = m.z;
            if m.kind != 3 {
                bill += z as i32;
            }
            if m.kind >= 4 {
                let g = m.id as usize;
                let row = &mut parts[g];
                let (_, a) = row.remove(m.i as usize);
                let u = value(a, &map)?;
                let v = push(&mut out, Code::Copy, u, u, z);
                insert(row, z, v);
                partials.push((at, self.groups[g].end, z, m.kind));
            } else if m.kind == 0 {
                let row = &mut parts[m.id as usize];
                let (_, b) = row.remove(m.j as usize);
                let (_, a) = row.remove(m.i as usize);
                let v = push(&mut out, Code::Add, value(a, &map)?, value(b, &map)?, z);
                insert(row, z, v)
            } else {
                let job = m.id as usize;
                let task = &self.tasks[job];
                let mut seq = [(0, task.x, m.i), (1, task.y, m.j)];
                if m.kind == 2 {
                    seq.reverse()
                }
                let mut inputs = [NONE; 2];
                for (port, i, opt) in seq {
                    if i == NONE {
                        continue;
                    }
                    let r = &self.raw[i];
                    let n = (r.mask & key.todo).count_ones() as usize;
                    let action = &r.policy.offers(n, key.raw[i])[opt as usize];
                    let active = &mut mobile[i];
                    active[4..].fill(NONE);
                    for c in &action.up[..action.count as usize] {
                        let source = value(active[c.from as usize], &map)?;
                        let v = push(&mut out, Code::Copy, source, source, c.z);
                        let name = c.name as usize;
                        active[name] = v;
                        if (FIRST..FIRST + 2).contains(&name) {
                            let old = r.exits[name - FIRST];
                            map[old - off] = v
                        }
                    }
                    inputs[port] = value(active[action.port as usize], &map)?;
                    active[TEMP] = active.get(action.held as usize).copied().unwrap_or(NONE);
                    key.raw[i] = action.next;
                    bill += action.cost;
                }
                key.todo ^= 1 << job;
                if m.kind == 3 {
                    let v = push(&mut out, Code::Copy, inputs[0], inputs[0], z);
                    map[task.op - self.lo] = v;
                    copies.push(task.op);
                } else {
                    let v = push(&mut out, Code::Mul, inputs[0], inputs[1], z);
                    insert(&mut parts[task.g], z, v);
                }
                ord.push(task.op);
                times.push(at);
                shifts += usize::from(at != self.fixed.partition_point(|&i| i < task.op))
            }
        }
        while cursor < self.fixed.len() {
            copy_fixed(self.fixed[cursor], &mut out, &mut map)?;
            cursor += 1;
        }
        for (g, tokens) in self.groups.iter().zip(parts) {
            if tokens.len() != 1 || tokens[0].0 != g.z {
                return Err("wrong sparse sum tier".into());
            }
            map[g.end - off] = tokens[0].1
        }
        for (j, &v) in map.iter().enumerate() {
            if t.live[j + off].1 > self.hi {
                if v == NONE {
                    return Err("unbound sparse export".into());
                }
                out.outside.push((j + off, v))
            }
        }
        if bill != self.paid - plan.gain - self.profile.penalty || key.todo != 0 {
            return Err("sparse route accounting mismatch".into());
        }
        out.details = json!({"at":s.start,"stop":s.stop,"labels":s.labels,"lo":self.lo,"hi":self.hi,
        "jobs":self.tasks.len()-copies.len(),"mobile":copies,"future":self.future.len(),"sum_copies":partials,"old_optional":self.old_relays,"sums":self.count-self.tasks.len(),"fixed":self.fixed.len(),"writable":self.grid.open.count_ones(),"paid":self.paid,"lower":self.lower,
        "retier":self.profile.moves,"aliases":self.profile.aliases,"penalty":self.profile.penalty,
        "saving":plan.gain,"inversions":plan.inversions,"shifts":shifts,"order":ord,"gaps":times});
        Ok(out)
    }
}
