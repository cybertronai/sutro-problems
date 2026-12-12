//! Change which consumer retires a low-tier raw operand. Move the
//! displaced multiplication's partner and its add after that new
//! retirement. The old retiring multiplication stays in the schedule.
use super::{remote, Code, Config, Engine, Index, Patch, Plan, N};

pub struct Sweep {
    pub tried: usize,
    pub pairs: usize,
    pub offers: usize,
    pub best: Option<Patch>,
}

pub fn search(t: &Index<'_>, e: &mut Engine, c: &Config, mut target: i32) -> Result<Sweep, String> {
    let p = t.p;
    let mut tasks = vec![];
    for (pivot, op) in p.ops.iter().enumerate() {
        if op.code != Code::Mul || t.rank[pivot] < c.low || t.rank[pivot] >= c.high {
            continue;
        }
        let tail = t.chain(pivot, (pivot + c.margin + 4).min(p.ops.len()));
        if tail.len < 2 {
            continue;
        }
        let add = p.ops[tail.ids[1]];
        let v = if add.a == N + pivot { add.b } else { add.a };
        let Some(j) = v.checked_sub(N) else {
            continue;
        };
        if j >= pivot || pivot - j > c.reach || p.ops[j].code == Code::Copy {
            continue;
        }
        let right = t.chain(j, (pivot + c.margin + 4).min(p.ops.len()));
        if right.len < 2 || right.ids[1] != tail.ids[1] {
            continue;
        }
        for src in [op.a, op.b] {
            // With --axis 1 we move rows to change a B retirement.
            let axis = if (t.tags[src] as usize % N) < 256 {
                2
            } else {
                1
            };
            if c.axis & axis == 0 || t.lives[src].1 != pivot + 1 || p.tiers[src] > c.retire {
                continue;
            }
            for i in t.lives[src].0.max(pivot.saturating_sub(c.reach))..pivot {
                let use_i = p.ops[i];
                if use_i.code != Code::Mul
                    || ![use_i.a, use_i.b].contains(&src)
                    || p.tiers[N + i] <= p.tiers[src]
                    || c.pair.is_some_and(|pair| pair != [i, pivot])
                {
                    continue;
                }
                let left = t.chain(i, (pivot + c.margin + 4).min(p.ops.len()));
                tasks.push((pivot, src, left, right));
            }
        }
    }
    let mut windows = tasks
        .iter()
        .map(|(pivot, _, left, right)| (left.head().min(right.head()), pivot + 1))
        .collect::<Vec<_>>();
    windows.sort_unstable();
    windows.dedup();
    let routes = remote::collect(p, c, windows)?;
    let mut out = Sweep {
        best: None,
        tried: 0,
        pairs: tasks.len(),
        offers: routes.values().map(Vec::len).sum(),
    };
    for (pivot, source, left, right) in tasks {
        let offers = routes.get(&(left.head().min(right.head()), pivot + 1));
        for offer in std::iter::once(None).chain(offers.into_iter().flatten().map(Some)) {
            e.activate(p, offer);
            for l in 1..=left.len.min(c.chain) {
                for r in 1..=right.len.min(c.chain) {
                    for gap in (pivot + 1)..=(pivot + 1 + c.margin).min(p.ops.len()) {
                        if gap > pivot + 1
                            && (left.slice()[..l].contains(&(gap - 1))
                                || right.slice()[..r].contains(&(gap - 1)))
                        {
                            continue;
                        }
                        for invert in [true, false] {
                            let plan = Plan {
                                left: left.prefix(l),
                                right: right.prefix(r),
                                extra: None,
                                double: None,
                                source,
                                plain: true,
                                rotate: false,
                                closed: false,
                                split: 0,
                                gap,
                                invert,
                                offset: 0,
                            };
                            out.tried += 1;
                            if let Some(q) = e.try_plan(t, plan, target, c.nodes) {
                                target = q.saving + 1;
                                out.best = Some(q);
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(out)
}
