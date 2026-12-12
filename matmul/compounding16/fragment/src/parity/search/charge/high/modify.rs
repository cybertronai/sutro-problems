//! Bypass a high copy via its original input. Another input may release
//! its initial slot, then write a new relay from one of its later uses.
use super::{Code, Exchange, Program, Trace, N};
use sutro16::Op;

pub(super) struct Stage {
    pub p: Program,
    pub original: Vec<usize>,
    pub points: Vec<usize>,
}

pub(super) fn stage(t: &Trace<'_>, c: Exchange, floor: usize) -> Result<Stage, String> {
    let p = t.p;
    let n = p.ops.len();
    let mut points = vec![];
    let mut replace = vec![None; p.tiers.len()];
    let mut register = |u: usize| {
        if u >= N {
            points.push(u - N)
        }
    };
    for &i in &c.remove {
        if i >= n
            || p.ops[i].code != Code::Copy
            || p.tiers[N + i] < floor
            || t.tags[N + i] >> 31 == 0
        {
            return Err("remove expects a high raw copy".into());
        }
        let symbol = t.tags[N + i] as usize & (N - 1);
        if p.tiers[symbol] < floor {
            return Err("bypass requires a high input".into());
        }
        replace[N + i] = Some(symbol);
        register(N + i);
        if c.trim {
            let src = p.ops[i].a;
            if src >= N && p.tiers[src] < floor && t.reads[src].len() <= 2 {
                register(src);
                replace[src] = Some(p.ops[src - N].a);
            }
        }
    }
    let mut moves = vec![];
    let standard = c.split.iter().map(|&(i, j)| (i, j, floor, true));
    let adaptive = c.relays.iter().map(|&[i, j, z]| (i, j, z, false));
    for (issue, after, tier, standard) in standard.chain(adaptive) {
        if issue >= n
            || after >= n
            || after < issue
            || tier == 0
            || tier >= super::T
            || p.ops[issue].code != Code::Copy
            || t.tags[N + issue] >> 31 == 0
            || p.tiers[N + issue] >= floor
            || replace[N + issue].is_some()
        {
            return Err("split expects a surviving cheap raw copy".into());
        }
        let mut symbol = t.tags[N + issue] as usize & (N - 1);
        if !standard {
            symbol = p.ops[issue].a;
            while symbol >= N && t.reads[symbol].iter().all(|&j| j <= after) {
                symbol = p.ops[symbol - N].a
            }
        }
        let source = t.reads[symbol]
            .iter()
            .copied()
            .find(|&j| j > after)
            .ok_or("relay needs a later use of its ancestor")?;
        if (standard && p.tiers[symbol] < floor)
            || replace[symbol].is_some()
            || moves.iter().any(|&(_, _, other, _, _)| other == symbol)
        {
            return Err("relays require distinct surviving ancestors".into());
        }
        register(N + issue);
        register(N + after);
        moves.push((N + issue, after, symbol, source, tier));
    }
    let mut raw = Program {
        ops: vec![],
        tiers: p.tiers[..N].to_vec(),
        outputs: vec![],
    };
    let mut ids = vec![usize::MAX; p.tiers.len()];
    for (i, u) in ids.iter_mut().take(N).enumerate() {
        *u = i
    }
    let mut old = vec![];
    let mut pending = vec![None; p.tiers.len()];
    for (j, &item) in p.ops.iter().enumerate() {
        if let Some(v) = replace[N + j] {
            ids[N + j] = ids[v];
            continue;
        }
        let map = |v: usize| {
            if let Some((at, x)) = pending[v] {
                if j >= at {
                    return x;
                }
            }
            ids[v]
        };
        let [a, b] = [map(item.a), map(item.b)];
        let op = Op { a, b, ..item };
        raw.ops.push(op);
        old.push(j);
        ids[N + j] = raw.tiers.len();
        raw.tiers.push(p.tiers[N + j]);
        for &(src, after, symbol, at, tier) in &moves {
            if after == j {
                let s = ids[src];
                pending[symbol] = Some((at, raw.tiers.len()));
                raw.ops.push(Op {
                    code: Code::Copy,
                    a: s,
                    b: s,
                });
                raw.tiers.push(tier);
                old.push(j);
            }
        }
    }
    raw.outputs = p.outputs.iter().map(|&v| ids[v]).collect();
    if pending.iter().filter(|s| s.is_some()).count() != moves.len() {
        return Err("missing split site".into());
    }
    // Drop unused transfers, including any ancestor whose sole user
    // disappeared in the rewrite. Arithmetic cannot become unreachable.
    let mut needed = vec![false; raw.tiers.len()];
    for &v in &raw.outputs {
        needed[v] = true
    }
    for (j, op) in raw.ops.iter().enumerate().rev() {
        if needed[N + j] {
            needed[op.a] = true;
            needed[op.b] = true
        }
    }
    let mut q = Program {
        ops: vec![],
        tiers: raw.tiers[..N].to_vec(),
        outputs: vec![],
    };
    let mut ids = (0..raw.tiers.len()).collect::<Vec<_>>();
    let mut original = vec![0; n + 1];
    let mut cursor = 0;
    for (j, &item) in raw.ops.iter().enumerate() {
        while cursor <= old[j] {
            original[cursor] = q.ops.len();
            cursor += 1
        }
        if !needed[N + j] {
            if item.code != Code::Copy {
                return Err("lost arithmetic during reroute".into());
            }
            continue;
        }
        ids[N + j] = q.tiers.len();
        q.tiers.push(raw.tiers[N + j]);
        q.ops.push(Op {
            a: ids[item.a],
            b: ids[item.b],
            ..item
        });
    }
    original[cursor..].fill(q.ops.len());
    q.outputs = raw.outputs.iter().map(|&v| ids[v]).collect();
    q.tags()?;
    Ok(Stage {
        p: q,
        original,
        points,
    })
}

/// Move existing operations to specified gaps. Every edge must still
/// point forward. Return a translation from input to output op indices.
pub(super) fn relocate(
    p: &mut Program,
    old: &[usize],
    shifts: &[[usize; 2]],
) -> Result<Vec<usize>, String> {
    let n = p.ops.len();
    let mut order = (0..n).collect::<Vec<_>>();
    for &[a, b] in shifts {
        if a >= old.len() - 1
            || b >= old.len() - 1
            || a == b
            || old[a] >= old[a + 1]
            || old[b] >= old[b + 1]
        {
            return Err("unsupported operation relocation".into());
        }
        let source = old[a];
        let after = old[b];
        let i = order
            .iter()
            .position(|&x| x == source)
            .ok_or("lost source")?;
        order.remove(i);
        let target = order
            .iter()
            .position(|&x| x == after)
            .ok_or("lost destination")?;
        order.insert(target + 1, source);
    }
    let mut index = vec![0; n + 1];
    let mut q = Program {
        ops: vec![],
        tiers: p.tiers[..N].to_vec(),
        outputs: vec![],
    };
    let mut ids = vec![usize::MAX; p.tiers.len()];
    for (i, u) in ids.iter_mut().take(N).enumerate() {
        *u = i
    }
    for v in order {
        index[v] = q.ops.len();
        let item = p.ops[v];
        if ids[item.a] == usize::MAX || ids[item.b] == usize::MAX {
            return Err("relocation broke dependency".into());
        }
        ids[N + v] = q.tiers.len();
        q.tiers.push(p.tiers[N + v]);
        q.ops.push(Op {
            a: ids[item.a],
            b: ids[item.b],
            ..item
        });
    }
    index[n] = n;
    q.outputs = p.outputs.iter().map(|&v| ids[v]).collect();
    *p = q;
    Ok(index)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parity::search::charge::tests::seed;

    #[test]
    fn relay_uses_nearest_live_ancestor_and_maps_only_later_reads() {
        let p = seed();
        let t = Trace::new(&p).unwrap();
        let (j, op) = p
            .ops
            .iter()
            .enumerate()
            .find(|&(j, op)| {
                op.code == Code::Copy
                    && t.tags[N + j] >> 31 != 0
                    && p.tiers[N + j] < 14
                    && op.a >= N
                    && t.reads[op.a].iter().any(|&u| u > j)
            })
            .unwrap();
        let x = Exchange {
            relays: vec![[j, j, 14]],
            ..Default::default()
        };
        let result = stage(&t, x.clone(), 14).unwrap();
        let q = &result.p;
        assert_eq!(q.ops.len(), p.ops.len() + 1);
        assert_eq!(q.ops[j], *op);
        assert_eq!(q.ops[j + 1].a, N + j);
        let fresh = N + j + 1;
        for &u in &t.reads[op.a] {
            let item = &q.ops[result.original[u]];
            assert!([item.a, item.b].contains(&if u <= j { op.a } else { fresh }))
        }
        let duplicated = Exchange {
            relays: vec![x.relays[0]; 2],
            ..Default::default()
        };
        assert!(stage(&t, duplicated, 14).is_err());
    }
}
