//! Shorten the lifetime of a stored partial by delaying its add until
//! its sole consumer. To keep the older operand live, locate the first
//! overfull cut of that tier. Move a later release together with the
//! independent chain that computes it before that cut.
use super::{remote, Code, Config, Engine, Index, Patch, Plan, N, W};

struct Task {
    plan: Plan,
    lo: usize,
    hi: usize,
    moves: Vec<(usize, usize, usize)>,
    product: usize,
}
fn collect(t: &Index<'_>, c: &Config) -> Vec<Task> {
    let p = t.p;
    let mut tasks = vec![];
    for (i, u) in p.ops.iter().enumerate() {
        if u.code != Code::Add
            || t.rank[i] < c.low
            || t.rank[i] >= c.high
            || p.tiers[N + i] < c.lift_tier
        {
            continue;
        }
        let (_, end, w) = t.lives[N + i];
        if w != 1 || end > p.ops.len() || end <= i + 2 || end > i + 1 + c.lift {
            continue;
        }
        let j = end - 1;
        if p.ops[j].code != Code::Add || c.pair.is_some_and(|pair| pair != [i, j]) {
            continue;
        }
        for (x, y) in [(u.a, u.b), (u.b, u.a)] {
            let z = p.tiers[x];
            if t.lives[x].1 != i + 1 || t.lives[x].2 != 1 || t.lives[y].2 != 1 {
                continue;
            }
            let birth = t.lives[y].0.saturating_sub(1);
            let lo = i
                .saturating_sub(c.pad)
                .min(if i - birth <= c.prior { birth } else { i });
            let hi = (j + 1 + c.extend).min(p.ops.len());
            if hi - lo > W {
                continue;
            }
            let mut moves = vec![(0, 0, 0)];
            let conflict = (i + 1..=j).find(|&at| t.free[at][z] == 0);
            if let Some(at) = conflict.filter(|_| c.repair > 0) {
                for release in at..j {
                    let v = p.ops[release];
                    if ![v.a, v.b]
                        .into_iter()
                        .any(|id| p.tiers[id] == z && t.lives[id].1 == release + 1)
                    {
                        continue;
                    }
                    // Include adjacent dependencies, then try moving
                    // the smallest and largest releasing packets.
                    let mut start = release;
                    loop {
                        for gap in (at - 1).saturating_sub(c.repair - 1).max(lo)..at {
                            if gap < start {
                                moves.push((start, release + 1, gap));
                            }
                        }
                        if start <= at || release - start >= 4 {
                            break;
                        }
                        let prev = N + start - 1;
                        if !(start..=release).any(|s| [p.ops[s].a, p.ops[s].b].contains(&prev)) {
                            break;
                        }
                        start -= 1;
                    }
                }
            }
            let plan = Plan {
                left: t.chain(i, i),
                right: t.chain(j, j),
                extra: None,
                double: None,
                source: x,
                gap: j,
                plain: true,
                rotate: true,
                closed: false,
                split: 0,
                invert: true,
                offset: 0,
            };
            tasks.push(Task {
                plan,
                lo,
                hi,
                moves,
                product: birth,
            });
        }
    }
    tasks
}
pub struct Work {
    pub best: Option<Patch>,
    pub pairs: usize,
    pub tried: usize,
    pub offers: usize,
}

pub fn search(t: &Index<'_>, e: &mut Engine, c: &Config, mut target: i32) -> Result<Work, String> {
    let tasks = collect(t, c);
    let mut windows = tasks.iter().map(|q| (q.lo, q.hi)).collect::<Vec<_>>();
    windows.sort_unstable();
    windows.dedup();
    let routes = remote::collect(t.p, c, windows)?;
    let mut work = Work {
        best: None,
        pairs: tasks.len(),
        tried: 0,
        offers: routes.values().map(Vec::len).sum(),
    };
    let mut order = Vec::with_capacity(W);
    for task in tasks {
        let i = task.plan.left.head();
        let j = task.plan.right.head();
        let offers = routes.get(&(task.lo, task.hi));
        let product = task.product;
        let last = if product >= task.lo && t.p.ops[product].code == Code::Mul {
            (product + c.move_product).min(j)
        } else {
            product
        };
        for offer in std::iter::once(None).chain(offers.into_iter().flatten().map(Some)) {
            e.activate(t.p, offer);
            for &(start, stop, gap) in &task.moves {
                for place in product..=last {
                    if place == product + 1 {
                        continue;
                    }
                    order.clear();
                    for at in task.lo..task.hi {
                        if at == gap {
                            order.extend(start..stop);
                        }
                        if at == place {
                            order.push(product);
                        }
                        if at == j {
                            order.push(i);
                        }
                        if at != i && at != product && !(start..stop).contains(&at) {
                            order.push(at);
                        }
                    }
                    work.tried += 1;
                    if let Some(patch) = e.schedule(t, task.plan, target, c.nodes, task.lo, &order)
                    {
                        target = patch.saving + 1;
                        work.best = Some(patch);
                    }
                }
            }
        }
    }
    Ok(work)
}
