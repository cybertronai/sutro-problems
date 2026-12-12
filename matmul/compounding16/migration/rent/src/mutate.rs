use crate::{Bounds, N};
use sutro16::{Code, Op, Program};

/// Insert a relay just before operation cut. Every later reference
/// (including the output list) will use the new copy.
pub fn stage(p: &Program, i: usize, cut: usize) -> Result<(Program, Bounds), String> {
    if i >= cut || cut > p.ops.len() || p.lives()[i + N].1 <= cut {
        return Err("invalid insertion".into());
    }
    let x = i + N;
    let mut q = p.clone();
    q.ops.insert(
        cut,
        Op {
            code: Code::Copy,
            a: x,
            b: x,
        },
    );
    q.tiers.insert(cut + N, q.tiers[x]);
    q.tiers[x] = 1;
    let map = |v: usize| {
        if v == x {
            cut + N
        } else {
            v + usize::from(v >= cut + N)
        }
    };
    for op in &mut q.ops[cut + 1..] {
        op.a = map(op.a);
        op.b = map(op.b);
    }
    for v in &mut q.outputs {
        *v = map(*v);
    }
    q.tags()?;
    Ok((q, (i, cut + 1)))
}

/// Move one contiguous topological packet. Existing copy and arithmetic
/// edges are retained, and the empty slots close without changing length.
pub fn shift(p: &Program, i: usize, width: usize, by: i32) -> Result<(Program, Bounds), String> {
    let next = i.checked_add_signed(by as isize).ok_or("negative target")?;
    let lo = i.min(next);
    let hi = i.max(next).saturating_add(width);
    if width == 0 || hi > p.ops.len() || by == 0 {
        return Err("invalid displacement".into());
    }
    let mid = if by > 0 { i + width } else { i };
    if p.ops[mid..hi].iter().any(|op| {
        [op.a, op.b]
            .into_iter()
            .any(|v| (lo + N..mid + N).contains(&v))
    }) {
        return Err("dependent operations".into());
    }
    let mut q = p.clone();
    let mut id = (0..p.tiers.len()).collect::<Vec<_>>();
    for (j, k) in (mid..hi).chain(lo..mid).enumerate() {
        q.ops[lo + j] = p.ops[k];
        q.tiers[lo + j + N] = p.tiers[k + N];
        id[k + N] = lo + j + N;
    }
    for op in &mut q.ops[lo..] {
        op.a = id[op.a];
        op.b = id[op.b];
    }
    for v in &mut q.outputs {
        *v = id[*v];
    }
    q.tags()?;
    Ok((q, (lo, hi)))
}

/// Remove one existing copy, aliasing all direct users to its parent.
/// A subsequent dynamic binding pass may route them elsewhere.
pub fn drop_copy(p: &Program, i: usize) -> Result<(Program, Bounds), String> {
    let op = p.ops.get(i).ok_or("invalid copy")?;
    if op.code != Code::Copy {
        return Err("invalid copy".into());
    }
    let mut q = p.clone();
    q.ops.remove(i);
    q.tiers.remove(i + N);
    let id = |v: usize| {
        if v == i + N {
            op.a
        } else {
            v - usize::from(v > i + N)
        }
    };
    for x in &mut q.ops[i..] {
        x.a = id(x.a);
        x.b = id(x.b);
    }
    for v in &mut q.outputs {
        *v = id(*v);
    }
    q.tags()?;
    Ok((q, (i.saturating_sub(1), (i + 1).min(p.ops.len() - 1))))
}
