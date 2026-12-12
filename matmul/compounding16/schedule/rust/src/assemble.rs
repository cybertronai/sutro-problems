//! Combine disjoint modifications. A patch owns all cuts touched by any
//! changed exterior lifetime, even when only a few instructions move.
use crate::ties::Ties;
use std::collections::BTreeMap;
use sutro16::{Code, Op, Program};

pub const INPUTS: usize = 512;

#[derive(Clone, Copy, Debug)]
pub struct Row {
    pub id: usize,
    pub op: Op,
    pub tier: usize,
}

#[derive(Debug)]
pub struct Patch {
    pub start: usize,
    pub end: usize,
    pub charge: usize,
    pub rows: Vec<Row>,
}

#[derive(Debug)]
pub struct Candidate {
    pub lo: usize,
    pub hi: usize,
    pub gain: i32,
    pub changes: Vec<(usize, usize)>,
    pub route: Option<(usize, usize)>,
    pub patches: Vec<Patch>,
}

impl Candidate {
    pub fn from_parts(
        gain: i32,
        changes: Vec<(usize, usize)>,
        route: Option<(usize, usize)>,
        patches: Vec<Patch>,
        lives: &[(usize, usize, usize)],
    ) -> Result<Self, String> {
        let mut lo = lives.len();
        let mut hi = 0;
        for &(id, k) in &changes {
            if id >= lives.len() || !(1..32).contains(&k) {
                return Err(format!("invalid exterior assignment {id} -> {k}"));
            }
            lo = lo.min(id);
            hi = hi.max(INPUTS + lives[id].1);
        }
        let mut prev = INPUTS;
        for part in &patches {
            if part.start < prev || part.start >= part.end || part.end > lives.len() {
                return Err("invalid or overlapping patches".into());
            }
            lo = lo.min(part.start);
            hi = hi.max(part.end);
            prev = part.end;
        }
        if lo >= hi {
            return Err("empty edit".into());
        }
        if let Some((a, b)) = route {
            if a < INPUTS || a > b || b >= lives.len() || changes.len() < 2 || a <= changes[1].0 {
                return Err("invalid transfer bounds".into());
            }
        }
        Ok(Self {
            lo,
            hi,
            gain,
            changes,
            route,
            patches,
        })
    }
}

/// Maximum-weight interval selection. Only after the strict winners are
/// fixed do we draw disjoint equal or worse diversification moves.
pub fn select(options: &[Candidate], rng: &mut Ties, limit: usize) -> Vec<usize> {
    let mut order: Vec<_> = options
        .iter()
        .enumerate()
        .map(|(i, q)| (q.hi, rng.tie(), i))
        .collect();
    order.sort_unstable();
    let mut best = vec![0i32; order.len() + 1];
    let mut prior = vec![None; order.len()];
    for (j, &(_, _, id)) in order.iter().enumerate() {
        let q = &options[id];
        let k = order[..j].partition_point(|&(hi, _, _)| hi <= q.lo);
        let value = best[k] + q.gain;
        if value > best[j] {
            best[j + 1] = value;
            prior[j] = Some(k);
        } else {
            best[j + 1] = best[j];
        }
    }
    let mut selected = BTreeMap::new();
    let mut j = order.len();
    while j > 0 {
        j -= 1;
        if let Some(k) = prior[j] {
            let id = order[j].2;
            selected.insert(options[id].lo, id);
            j = k;
        }
    }
    if limit > 0 {
        let mut remaining: Vec<_> = order
            .iter()
            .map(|x| x.2)
            .filter(|&i| options[i].gain <= 0)
            .collect();
        rng.shuffle(&mut remaining);
        let mut n = 0;
        for id in remaining {
            let q = &options[id];
            if selected
                .range(..q.hi)
                .next_back()
                .is_none_or(|(_, &o)| options[o].hi <= q.lo)
            {
                selected.insert(q.lo, id);
                n += 1;
                if n == limit {
                    break;
                }
            }
        }
    }
    selected.into_values().collect()
}

fn move_reads(original: &mut [Op], q: &Candidate) -> Result<(), String> {
    let Some((start, end)) = q.route else {
        return Ok(());
    };
    let (src, dst) = (q.changes[0].0, q.changes[1].0);
    let mut read = false;
    for op in &mut original[start - INPUTS..=end - INPUTS] {
        if op.a == src {
            op.a = dst;
            read = true;
        }
        if op.b == src {
            op.b = dst;
            read = true;
        }
    }
    if !read {
        return Err("transfer would not change a read".into());
    }
    Ok(())
}

fn append_patch(
    patch: &Patch,
    original_len: usize,
    tiers: &mut Vec<usize>,
    stream: &mut Vec<(usize, Op)>,
) -> Result<(), String> {
    // Temporary names are local to each region. Assign globally distinct
    // names so that a later region can reuse the same local identifiers.
    // The tree kernel starts each region's temporaries at n + 512 * index.
    // The deadline kernel starts at n. Keep a compact table for both.
    let first = patch
        .rows
        .iter()
        .map(|r| r.id)
        .filter(|&id| id >= original_len)
        .min()
        .unwrap_or(original_len);
    let mut fresh = Vec::new();
    let mut charge = 0;
    for row in &patch.rows {
        let resolve = |v: usize| -> Result<usize, String> {
            if v < original_len {
                return Ok(v);
            }
            fresh
                .get(v.wrapping_sub(first))
                .copied()
                .filter(|&id| id != usize::MAX)
                .ok_or_else(|| format!("unavailable local name {v}"))
        };
        let mut op = row.op;
        op.a = resolve(op.a)?;
        op.b = resolve(op.b)?;
        charge += tiers[op.a];
        if !matches!(op.code, Code::Copy) {
            charge += tiers[op.b];
        }
        let mut dst = row.id;
        if dst >= original_len {
            let j = dst - first;
            if j > patch.rows.len() {
                return Err(format!("out-of-range temporary {j}"));
            }
            if fresh.len() <= j {
                fresh.resize(j + 1, usize::MAX);
            }
            if fresh[j] != usize::MAX {
                return Err("temporary defined twice".into());
            }
            dst = tiers.len();
            fresh[j] = dst;
            tiers.push(row.tier);
        } else {
            if !(patch.start..patch.end).contains(&dst) {
                return Err("definition outside patch".into());
            }
            tiers[dst] = row.tier;
        }
        stream.push((dst, op));
    }
    if charge != patch.charge {
        return Err(format!(
            "local read charge at {}..{} is {charge}, expected {}",
            patch.start, patch.end, patch.charge
        ));
    }
    Ok(())
}

/// Remove unused copies, then number the surviving operations in execution
/// order. A value may be read before its original SSA number after retiming.
pub(crate) fn compact(
    mut stream: Vec<(usize, Op)>,
    tiers: &[usize],
    outputs: &[usize],
) -> Result<Program, String> {
    const MISSING: usize = usize::MAX;
    let mut needed = vec![false; tiers.len()];
    for &v in outputs {
        needed[v] = true;
    }
    for &mut (ref mut dest, op) in stream.iter_mut().rev() {
        if needed[*dest] {
            needed[op.a] = true;
            needed[op.b] = true;
        } else if matches!(op.code, Code::Copy) {
            *dest = MISSING;
        } else {
            return Err(format!("lost arithmetic output {dest}"));
        }
    }
    let mut remap = vec![MISSING; tiers.len()];
    for (i, u) in remap.iter_mut().take(INPUTS).enumerate() {
        *u = i;
    }
    let mut ops = Vec::with_capacity(stream.len());
    let mut z = Vec::with_capacity(tiers.len());
    z.extend_from_slice(&tiers[..INPUTS]);
    for (dest, mut op) in stream {
        if dest == MISSING {
            continue;
        }
        if remap[dest] != MISSING {
            return Err(format!("duplicate output {dest}"));
        }
        op.a = remap[op.a];
        op.b = remap[op.b];
        if op.a == MISSING || op.b == MISSING {
            return Err(format!("missing input at {dest}"));
        }
        remap[dest] = INPUTS + ops.len();
        ops.push(op);
        z.push(tiers[dest]);
    }
    let outputs: Vec<_> = outputs.iter().map(|&v| remap[v]).collect();
    if outputs.contains(&MISSING) {
        return Err("missing final result".into());
    }
    Ok(Program {
        ops,
        tiers: z,
        outputs,
    })
}

pub fn assemble(p: &Program, options: &[Candidate], chosen: &[usize]) -> Result<Program, String> {
    let n = p.tiers.len();
    let mut original = p.ops.clone();
    let mut tiers = p.tiers.clone();
    let mut stream = Vec::with_capacity(n);
    let mut cursor = INPUTS;
    let mut previous = 0;
    for &id in chosen {
        let q = &options[id];
        if q.lo < previous {
            return Err("overlapping supports".into());
        }
        previous = q.hi;
        for &(v, k) in &q.changes {
            tiers[v] = k;
        }
        move_reads(&mut original, q)?;
    }
    for &id in chosen {
        for patch in &options[id].patches {
            if patch.start < cursor {
                return Err("overlapping replacements".into());
            }
            stream.extend((cursor..patch.start).map(|v| (v, original[v - INPUTS])));
            append_patch(patch, n, &mut tiers, &mut stream)?;
            cursor = patch.end;
        }
    }
    stream.extend((cursor..n).map(|v| (v, original[v - INPUTS])));
    compact(stream, &tiers, &p.outputs)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn interval(lo: usize, hi: usize, gain: i32) -> Candidate {
        Candidate {
            lo,
            hi,
            gain,
            changes: vec![],
            route: None,
            patches: vec![],
        }
    }
    #[test]
    fn disjoint_maximum() {
        let edits = vec![
            interval(0, 6, 6),
            interval(0, 3, 4),
            interval(3, 8, 4),
            interval(9, 12, 0),
            interval(7, 11, 0),
            interval(10, 12, -2),
        ];
        let mut rng = Ties::new(44);
        assert_eq!(select(&edits, &mut rng, 0), [1, 2]);
        let extra = select(&edits, &mut rng, 2);
        assert_eq!(&extra[..2], &[1, 2]);
        assert_eq!(extra.len(), 3);
        assert!(extra[2] == 3 || extra[2] == 5);
    }
    #[test]
    fn sparse_temporary_ids() {
        let p = Program::parse(include_str!("../../../seeds/best_62036.ir")).unwrap();
        let i = p
            .ops
            .windows(2)
            .enumerate()
            .find_map(|(i, x)| {
                let v = INPUTS + i;
                (x[0].code == Code::Mul && x[1].code == Code::Add && (x[1].a == v || x[1].b == v))
                    .then_some(i)
            })
            .unwrap();
        let v = INPUTS + i;
        let temp = p.tiers.len() + 512 * 57;
        let mut add = p.ops[i + 1];
        if add.a == v {
            add.a = temp;
        } else {
            add.b = temp;
        }
        let rows = vec![
            Row {
                id: temp,
                op: p.ops[i],
                tier: p.tiers[v],
            },
            Row {
                id: v + 1,
                op: add,
                tier: p.tiers[v + 1],
            },
        ];
        let charge = p.ops[i..=i + 1]
            .iter()
            .map(|q| p.tiers[q.a] + p.tiers[q.b])
            .sum();
        let patch = Patch {
            start: v,
            end: v + 2,
            charge,
            rows,
        };
        let candidate = Candidate::from_parts(0, vec![], None, vec![patch], &p.lives()).unwrap();
        assert_eq!(assemble(&p, &[candidate], &[0]).unwrap(), p);
    }
    #[test]
    fn stable_identity() {
        let p = Program::parse(include_str!("../../../seeds/best_62036.ir")).unwrap();
        let q = assemble(&p, &[], &[]).unwrap();
        assert_eq!(q.verify().unwrap(), 62036);
        assert_eq!(q.emit().unwrap(), p.emit().unwrap());
    }
}
