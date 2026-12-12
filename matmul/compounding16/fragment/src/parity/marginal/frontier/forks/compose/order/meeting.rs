//! Move two products of a common exterior operand toward each
//! other. The old last use of one opposite operand and the birth
//! of the next indicate a cut at which both might be available.
use super::{jumps::Policy, Options, Trace, N};
use crate::parity::search::mix;
use sutro16::Code;

pub(super) const TIER3: usize = 1 << 17;
const TIER4: usize = 1 << 18;
const OTHER: usize = 1 << 19;
const LOADS: usize = 1 << 20;
const SPAN: usize = 1 << 21;
const WIDE: usize = 1 << 22;
#[derive(Clone, Copy)]
struct Pair {
    early: usize,
    late: usize,
    end: usize,
    birth: usize,
}

fn candidates(t: &Trace<'_>, lo: usize, hi: usize, p: Policy) -> Vec<Pair> {
    let mut pairs = vec![];
    for (v, &tag) in t.tags.iter().enumerate() {
        let class = match t.p.tiers[v] {
            1 | 2 => continue,
            3 => TIER3,
            4 => TIER4,
            _ => OTHER,
        };
        if tag >> 31 == 0 || p.mask & class == 0 {
            continue;
        }
        let mut previous: Option<(usize, usize)> = None;
        for &id in &t.reads[v] {
            if id < lo || id >= hi {
                continue;
            }
            let op = t.p.ops[id];
            if op.code != Code::Mul {
                continue;
            }
            let x = if op.a == v { op.b } else { op.a };
            if p.mask & WIDE == 0 && t.p.tiers[x] > 2 {
                continue;
            }
            if let Some((a, end)) = previous {
                let distance = id - a;
                if distance >= p.min_gap && distance <= p.max_gap {
                    pairs.push(Pair {
                        early: a,
                        late: id,
                        end: end.min(id),
                        birth: x.saturating_sub(N).max(a),
                    });
                }
            }
            previous = Some((id, *t.reads[x].last().unwrap()));
        }
    }
    pairs
}

pub(super) fn sites(t: &Trace<'_>, mask: usize, gap: usize) -> Vec<usize> {
    let p = Policy {
        mask,
        min_gap: 3,
        max_gap: gap.saturating_mul(2),
        ..Default::default()
    };
    candidates(t, 0, t.p.ops.len(), p)
        .into_iter()
        .map(|p| p.early)
        .collect()
}

fn packet(t: &Trace<'_>, i: usize, hi: usize, pad: usize) -> Vec<usize> {
    let mut ids = vec![i];
    let mut prev = i;
    for _ in 0..pad {
        let [next] = t.reads[N + prev][..] else {
            break;
        };
        if next >= hi || t.p.ops[next].code != Code::Add || next - prev > 8 {
            break;
        }
        ids.push(next);
        prev = next;
    }
    ids
}

pub(super) fn links(
    t: &Trace<'_>,
    cfg: Options,
    p: Policy,
    out: &mut Vec<[usize; 2]>,
) -> Result<(), String> {
    if p.mask & (TIER3 - 1) != 0
        || p.mask & (TIER3 | TIER4 | OTHER) == 0
        || p.mask >= 2 * WIDE
        || p.pad > 3
        || p.width == 0
        || p.width > 24
        || p.min_gap > p.max_gap
    {
        return Err("invalid product meeting options".into());
    }
    let stop = cfg.hi.min(t.p.ops.len());
    let mut pairs = candidates(t, cfg.lo, stop, p);
    pairs.sort_unstable_by_key(|x| {
        let gap = x.birth.saturating_sub(x.end);
        if cfg.seed == 0 {
            (gap, x.early as u64)
        } else {
            (
                usize::from(gap > p.width + cfg.lead + cfg.lag),
                mix(cfg.seed ^ ((x.early as u64) << 32) ^ x.late as u64),
            )
        }
    });
    let mut occupied = vec![false; stop];
    let mut count = 0;
    for Pair {
        early,
        late,
        end,
        birth,
    } in pairs
    {
        if count == p.limit && p.limit != 0 {
            break;
        }
        let center = (end + birth).div_ceil(2);
        let mut low = center.saturating_sub(p.width).max(early);
        let mut high = center.saturating_add(p.width).min(late);
        if p.mask & SPAN != 0 {
            low = early;
            high = late;
        }
        let left = packet(t, early, stop, p.pad);
        let right = packet(t, late, stop, p.pad);
        let max = (*right.last().unwrap())
            .max(*left.last().unwrap())
            .max((high + p.pad).min(stop - 1));
        if occupied[early..=max].iter().any(|&v| v) {
            continue;
        }
        occupied[early..=max].fill(true);
        count += 1;
        for group in [left, right] {
            for (shift, id) in group.into_iter().enumerate() {
                for at in (low + shift)..=(high + shift).min(stop - 1) {
                    out.push([at, id]);
                }
            }
        }
        if p.mask & LOADS != 0 && birth > early && t.p.ops[birth].code == Code::Copy {
            for at in low..=high {
                out.push([at, birth]);
            }
        }
    }
    Ok(())
}
