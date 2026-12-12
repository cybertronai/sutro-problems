//! Serialize transfers that the pricing relaxation performs simultaneously.
//! All searches preserve operands, data dependencies and storage tiers.
//! The default also preserves arithmetic order. In free mode any ready
//! operation may run. Every intermediate live set has to fit. Reaching
//! a node limit leaves that window unresolved.
use std::collections::HashSet;
use sutro16::{Code, Program};

const INPUTS: usize = 512;

pub fn read_proposal(path: &str) -> Result<Program, String> {
    use serde_json::Value;
    use sutro16::Op;
    let v: Value = serde_json::from_slice(&std::fs::read(path).map_err(|e| e.to_string())?)
        .map_err(|e| e.to_string())?;
    let ops: Vec<(String, usize, usize)> =
        serde_json::from_value(v["ops"].clone()).map_err(|e| e.to_string())?;
    let p = Program {
        tiers: serde_json::from_value(v["tiers"].clone()).map_err(|e| e.to_string())?,
        outputs: serde_json::from_value(v["outputs"].clone()).map_err(|e| e.to_string())?,
        ops: ops
            .into_iter()
            .map(|(op, a, b)| {
                let code = match op.as_str() {
                    "mul" => Code::Mul,
                    "add" => Code::Add,
                    "copy" if a == b => Code::Copy,
                    _ => return Err("invalid operation"),
                };
                Ok(Op { code, a, b })
            })
            .collect::<Result<Vec<_>, _>>()?,
    };
    if p.tiers.iter().any(|&v| v > 64)
        || p.verify()? != (v["score"].as_u64().ok_or("missing cost")? as usize)
        || p.lives().iter().any(|r| r.2 == 0)
    {
        return Err("invalid relaxed program".into());
    }
    Ok(p)
}

#[derive(Clone, Copy)]
struct Task {
    needs: u128,
    src: [usize; 2],
    reads: usize,
    tier: usize,
}
impl Task {
    fn sources(&self) -> &[usize] {
        &self.src[..self.reads]
    }
}

struct Search<'a> {
    tasks: Vec<Task>,
    tiers: &'a [usize],
    occupied: Vec<usize>,
    left: Vec<usize>,
    seen: HashSet<u128>,
    result: Vec<usize>,
    limit: usize,
}
impl Search<'_> {
    // At fixed entry and exit, the subset uniquely determines the remaining
    // use counts and hence occupied tiers. Never revisit another ordering
    // of exactly that subset.
    fn arrange(&mut self, pending: u128) -> bool {
        if pending == 0 {
            return true;
        }
        if self.seen.len() >= self.limit || !self.seen.insert(pending) {
            return false;
        }
        let mut todo = pending;
        while todo != 0 {
            let at = todo.trailing_zeros() as usize;
            todo &= todo - 1;
            let t = self.tasks[at];
            if t.needs & pending != 0 {
                continue;
            }
            if self.occupied[t.tier] >= 2 * t.tier - 1
                && !t
                    .sources()
                    .iter()
                    .any(|&v| self.left[v] == 1 && self.tiers[v] == t.tier)
            {
                continue;
            }
            for &v in t.sources() {
                self.left[v] -= 1;
                if self.left[v] == 0 {
                    self.occupied[self.tiers[v]] -= 1;
                }
            }
            self.occupied[t.tier] += 1;
            if self.arrange(pending ^ (1u128 << at)) {
                self.result.push(at);
                return true;
            }
            self.occupied[t.tier] -= 1;
            for &v in t.sources() {
                if self.left[v] == 0 {
                    self.occupied[self.tiers[v]] += 1;
                }
                self.left[v] += 1;
            }
            if self.seen.len() >= self.limit {
                break;
            }
        }
        false
    }
}
/// New index of each old operation. Values before and after the window keep
/// their IDs but a suffix read may refer to a reordered value.
fn permute(p: &Program, lo: usize, order: &[usize]) -> Program {
    let mut map = (0..p.tiers.len()).collect::<Vec<_>>();
    for (new, &old) in order.iter().enumerate() {
        map[lo + INPUTS + old] = lo + INPUTS + new;
    }
    let mut q = p.clone();
    for (i, op) in p.ops.iter().copied().enumerate().skip(lo) {
        let v = map[i + INPUTS];
        q.ops[v - INPUTS] = sutro16::Op {
            code: op.code,
            a: map[op.a],
            b: map[op.b],
        };
        q.tiers[v] = p.tiers[i + INPUTS];
    }
    for v in &mut q.outputs {
        *v = map[*v]
    }
    q
}

fn capacity(p: &Program) -> Vec<usize> {
    vec![0; p.tiers.iter().copied().max().unwrap_or(1) + 1]
}
pub fn conflicts(p: &Program) -> Vec<(usize, usize)> {
    let mut occupied = capacity(p);
    for &z in &p.tiers[..INPUTS] {
        occupied[z] += 1;
    }
    let live = p.lives();
    let mut bad = vec![];
    for (i, op) in p.ops.iter().enumerate() {
        for v in [op.a, op.b]
            .into_iter()
            .take(if op.code == Code::Copy { 1 } else { 2 })
        {
            if live[v].1 == i + 1 {
                occupied[p.tiers[v]] -= 1;
            }
        }
        let z = p.tiers[INPUTS + i];
        occupied[z] += 1;
        if occupied[z] > 2 * z - 1 {
            bad.push((i, z));
        }
    }
    bad
}

pub fn window(p: &Program, lo: usize, hi: usize, limit: usize) -> (Option<Program>, usize) {
    search_window(p, lo, hi, limit, true)
}

/// Reorder the complete dataflow in a window, still respecting every
/// dependency, tier and use count. The fixed-order proof does not cover it.
pub fn freely_order(p: &Program, lo: usize, hi: usize, limit: usize) -> (Option<Program>, usize) {
    search_window(p, lo, hi, limit, false)
}
fn search_window(
    p: &Program,
    lo: usize,
    hi: usize,
    limit: usize,
    arithmetic_order: bool,
) -> (Option<Program>, usize) {
    assert!(lo < hi && hi <= p.ops.len() && hi - lo <= 128);
    let mut occupied = capacity(p);
    let mut left = p.lives().into_iter().map(|(_, _, n)| n).collect::<Vec<_>>();
    for op in &p.ops[..lo] {
        left[op.a] -= 1;
        if op.code != Code::Copy {
            left[op.b] -= 1;
        }
    }
    for i in 0..lo + INPUTS {
        if left[i] > 0 {
            occupied[p.tiers[i]] += 1;
        }
    }
    if (1..occupied.len()).any(|z| occupied[z] > 2 * z - 1) {
        return (None, 0);
    }
    let mut tasks = vec![];
    let mut barrier = 0;
    for (i, op) in p.ops[lo..hi].iter().enumerate() {
        let mut task = Task {
            needs: 0,
            src: [op.a, op.b],
            reads: if op.code == Code::Copy { 1 } else { 2 },
            tier: p.tiers[lo + i + INPUTS],
        };
        for v in [op.a, op.b].into_iter().take(task.reads) {
            if v >= lo + INPUTS {
                task.needs |= 1u128 << (v - lo - INPUTS);
            }
        }
        if arithmetic_order && op.code != Code::Copy {
            task.needs |= barrier;
            barrier = 1u128 << i;
        }
        tasks.push(task);
    }
    let mut s = Search {
        tasks,
        tiers: &p.tiers,
        occupied,
        left,
        seen: HashSet::new(),
        result: vec![],
        limit,
    };
    let success = s.arrange(u128::MAX >> (128 - (hi - lo)));
    let work = s.seen.len();
    s.result.reverse();
    (success.then(|| permute(p, lo, &s.result)), work)
}
pub fn repair(p: &Program, limit: usize) -> Result<Program, String> {
    let target = p.verify()?;
    let mut q = p.clone();
    let mut through = None;
    let mut tries = 0;
    while let Some(&(i, z)) = conflicts(&q).first() {
        if through.is_some_and(|last| last >= i) {
            return Err("repair made no progress".into());
        }
        through = Some(i);
        let mut next = None;
        for radius in [2, 4, 8, 12, 20, 32, 48, 64] {
            let lo = i.saturating_sub(radius);
            let hi = (i + radius).min(q.ops.len());
            let (new, n) = window(&q, lo, hi, limit);
            tries += n;
            if new.is_some() {
                next = new;
                break;
            }
        }
        q = next.ok_or_else(|| {
            format!("could not serialize tier {z} at op {i} after {tries} subsets")
        })?;
    }
    if q.verify()? != target {
        return Err("retiming changed fee".into());
    }
    q.addresses()?;
    Ok(q)
}

#[cfg(test)]
mod tests {
    use super::*;
    use sutro16::Op;
    fn copy(v: usize) -> Op {
        Op {
            code: Code::Copy,
            a: v,
            b: v,
        }
    }
    fn fixture() -> Program {
        // All unnamed inputs are assumed to live in independent high tiers.
        let mut tiers = (1..=512).map(|i| i + 4).collect::<Vec<_>>();
        tiers[0] = 1;
        tiers[1] = 3;
        tiers.extend([1, 2, 4, 3]);
        Program {
            tiers,
            ops: vec![
                copy(1),
                copy(0),
                copy(512),
                Op {
                    code: Code::Add,
                    a: 513,
                    b: 514,
                },
            ],
            outputs: vec![515],
        }
    }
    #[test]
    fn frees_tier_before_loading_another_value() {
        let p = fixture();
        assert_eq!(conflicts(&p), vec![(0, 1)]);
        assert!(window(&p, 0, 1, 16).0.is_none());
        let (answer, _) = window(&p, 0, 3, 16);
        let q = answer.unwrap();
        assert!(conflicts(&q).is_empty());
        assert_eq!(p.score(), q.score());
        assert_eq!(q.ops[0], copy(0));
        assert_eq!(q.ops[3].a, 512);
        assert_eq!(q.ops[3].b, 514);
    }
    #[test]
    fn arithmetic_order_can_be_the_only_obstruction() {
        let mut p = fixture();
        p.ops[0] = Op {
            code: Code::Mul,
            a: 1,
            b: 13,
        };
        p.ops[1] = Op {
            code: Code::Mul,
            a: 0,
            b: 12,
        };
        assert_eq!(conflicts(&p), vec![(0, 1)]);
        assert!(window(&p, 0, 4, 64).0.is_none());
        let (q, n) = freely_order(&p, 0, 4, 64);
        let q = q.unwrap();
        assert_eq!(q.ops[0], p.ops[1]);
        assert!(conflicts(&q).is_empty());
        assert_eq!(q.score(), p.score());
        assert_eq!(q.ops[2].a, 513);
        assert!(n < 64);
        assert!(freely_order(&p, 0, 4, 1).0.is_none());
    }
    #[test]
    fn no_slot_during_full_cycle() {
        let mut p = fixture();
        p.tiers[1] = 2;
        p.tiers[2] = 2;
        p.tiers[3] = 2;
        p.outputs.extend([2, 3]);
        assert!(window(&p, 0, 4, 128).0.is_none());
    }
    #[test]
    fn optional_copy_may_cross_arithmetic_but_arithmetic_order_must_hold() {
        let mut p = fixture();
        p.ops[1] = Op {
            code: Code::Mul,
            a: 0,
            b: 12,
        };
        let q = window(&p, 0, 4, 16).0.unwrap();
        assert_eq!(q.ops[0].code, Code::Mul);
        assert_eq!(q.ops[3].code, Code::Add);
        assert_eq!(q.score(), p.score());
        assert!(window(&p, 0, 4, 0).0.is_none());
    }
}
