//! Weighted interval scheduling and exact whole-trace reconstruction.
use crate::{native::Patch, rng::Rng};
use sutro16::{Code, Op, Program, sha256};

pub struct Candidate {
    pub program: Program,
    pub text: String,
    pub sha: String,
    pub score: usize,
}
impl Candidate {
    pub fn parse(text: String) -> Result<Self, String> {
        let program = Program::parse(&text)?;
        let score = program.verify()?;
        let sha = sha256(&text);
        Ok(Self {
            program,
            text,
            sha,
            score,
        })
    }
}

pub fn select<'a>(
    patches: impl Iterator<Item = &'a Patch>,
    rng: &mut Rng,
    limit: usize,
) -> Vec<&'a Patch> {
    let mut order = patches.map(|p| (p, rng.tie())).collect::<Vec<_>>();
    order.sort_by_key(|(p, key)| (p.hi, *key));
    let mut best = vec![0; order.len() + 1];
    let mut prev = vec![None; order.len()];
    for (i, (q, _)) in order.iter().enumerate() {
        let k = order[..i].partition_point(|(x, _)| x.hi <= q.lo);
        let value = best[k] + q.saved();
        best[i + 1] = value.max(best[i]);
        if value > best[i] {
            prev[i] = Some(k)
        }
    }
    let mut at = order.len();
    let mut chosen = Vec::new();
    while at > 0 {
        at -= 1;
        if let Some(k) = prev[at] {
            chosen.push(order[at].0);
            at = k;
        }
    }
    if limit > 0 {
        let mut rest = order
            .iter()
            .filter_map(|(q, _)| (q.saved() <= 0).then_some(*q))
            .collect::<Vec<_>>();
        rng.shuffle(&mut rest);
        let initial = chosen.len();
        for q in rest {
            if chosen.iter().all(|p| p.hi <= q.lo || q.hi <= p.lo) {
                chosen.push(q);
                if chosen.len() - initial == limit {
                    break;
                }
            }
        }
    }
    chosen.sort_by_key(|p| p.lo);
    chosen
}

#[derive(Debug)]
enum Failure {
    Conflict(String),
    Invalid(String),
}
impl Failure {
    fn explain(self) -> String {
        match self {
            Self::Conflict(s) | Self::Invalid(s) => s,
        }
    }
}
fn assemble(p: &Program, chosen: &[&Patch]) -> Result<Candidate, Failure> {
    let n = p.tiers.len();
    let mut tiers = p.tiers.clone();
    let mut ops = Vec::with_capacity(n);
    let mut cursor = 512;
    let mut expected = p.score() as i32;
    for patch in chosen {
        if patch.lo < cursor {
            return Err(Failure::Invalid("overlapping operation ranges".into()));
        }
        ops.extend((cursor..patch.lo).map(|id| (id, p.ops[id - 512])));
        expected -= patch.saved();
        for &(id, k) in &patch.incoming {
            if tiers[id] != p.tiers[id] {
                return Err(Failure::Conflict(format!("multiple assignments to {id}")));
            }
            tiers[id] = k;
        }
        // The worker allocates a private block of temporary identifiers
        // per interval. Relabel these before combining different batches.
        let mut temp = [usize::MAX; 512];
        for &[dest, kind, x, y, k] in &patch.ops {
            let resolve = |v: usize| if v < n { v } else { temp[(v - n) % 512] };
            let a = resolve(x as usize);
            let b = if y < 0 { a } else { resolve(y as usize) };
            if a == usize::MAX || b == usize::MAX {
                return Err(Failure::Invalid("missing temporary".into()));
            }
            let code = match kind {
                0 => Code::Copy,
                1 => Code::Mul,
                2 => Code::Add,
                _ => unreachable!(),
            };
            let mut id = dest as usize;
            if id >= n {
                temp[(id - n) % 512] = tiers.len();
                id = tiers.len();
                tiers.push(k as usize);
            } else {
                tiers[id] = k as usize;
            }
            ops.push((id, Op { code, a, b }));
        }
        cursor = patch.hi;
    }
    ops.extend((cursor..n).map(|id| (id, p.ops[id - 512])));
    // Remove unused input copies, then number the retained definitions in
    // trace order so the shared allocator can reclaim slots on the last read.
    let mut needed = vec![false; tiers.len()];
    for &v in &p.outputs {
        needed[v] = true
    }
    for &(id, op) in ops.iter().rev() {
        if needed[id] {
            needed[op.a] = true;
            needed[op.b] = true;
        } else if op.code != Code::Copy {
            return Err(Failure::Invalid(format!(
                "unused arithmetic definition {id}"
            )));
        }
    }
    let mut remap = vec![usize::MAX; tiers.len()];
    for (i, v) in remap[..512].iter_mut().enumerate() {
        *v = i
    }
    let mut q = Program {
        ops: Vec::with_capacity(ops.len()),
        tiers: tiers[..512].to_vec(),
        outputs: Vec::new(),
    };
    for (id, mut op) in ops {
        if !needed[id] {
            continue;
        }
        op.a = remap[op.a];
        op.b = remap[op.b];
        if op.a == usize::MAX || op.b == usize::MAX || remap[id] != usize::MAX {
            return Err(Failure::Invalid(format!("SSA mismatch at {id}")));
        }
        remap[id] = q.tiers.len();
        q.tiers.push(tiers[id]);
        q.ops.push(op);
    }
    q.outputs = p.outputs.iter().map(|&v| remap[v]).collect();
    let score = q.verify().map_err(Failure::Invalid)?;
    if score as i32 > expected {
        return Err(Failure::Conflict(format!(
            "joint exterior read cost {score} exceeds {expected}"
        )));
    }
    let text = q.emit().map_err(|s| {
        if s.starts_with("tier ") {
            Failure::Conflict(s)
        } else {
            Failure::Invalid(s)
        }
    })?;
    let sha = sha256(&text);
    Ok(Candidate {
        program: q,
        text,
        sha,
        score,
    })
}

struct Packing<'a> {
    chosen: Vec<&'a Patch>,
    result: Option<Candidate>,
}
impl<'a> Packing<'a> {
    fn extend(&mut self, parent: &Program, batch: &[&'a Patch]) -> Result<(), String> {
        let mut plan = self.chosen.clone();
        plan.extend_from_slice(batch);
        plan.sort_by_key(|p| p.lo);
        match assemble(parent, &plan) {
            Ok(new) => {
                self.chosen = plan;
                self.result = Some(new);
            }
            Err(Failure::Conflict(_)) if batch.len() > 1 => {
                let (left, right) = batch.split_at(batch.len() / 2);
                self.extend(parent, left)?;
                self.extend(parent, right)?;
            }
            Err(Failure::Conflict(_)) if !self.chosen.is_empty() => {
                assemble(parent, batch).map_err(Failure::explain)?;
            }
            Err(e) => return Err(e.explain()),
        }
        Ok(())
    }
}
pub fn compatible<'a>(
    parent: &Program,
    mut chosen: Vec<&'a Patch>,
) -> Result<(Candidate, Vec<&'a Patch>), String> {
    chosen.sort_by_key(|p| -p.saved());
    let mut pack = Packing {
        chosen: Vec::new(),
        result: None,
    };
    pack.extend(parent, &chosen)?;
    let result = pack.result.ok_or("no compatible edits")?;
    let replay = Program::parse(&result.text)?;
    if replay != result.program || replay.verify()? != result.score {
        return Err("emitted physical assignment disagrees with the verified program".into());
    }
    Ok((result, pack.chosen))
}
