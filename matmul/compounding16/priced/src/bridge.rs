//! Rebuild one or two links crossing idle periods of an input. An old hot
//! alias can send a new copy to a distant consumer and can serve two distant
//! consumers from the same relay. Collapse orphaned old copy chains.
use crate::{
    offers::redirect,
    rents::Prices,
    trace::{birth, Change, Patch, Trace, N, STEP},
    Config,
};
use sutro16::{Code, Op};

#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd)]
struct Route {
    source: usize,
    stamp: usize,
}
type Demand = (usize, usize);

fn candidates(f: &Trace, g: usize, w: usize, distance: usize) -> Vec<Route> {
    let mut list = vec![];
    let t = birth(w);
    for &source in &f.groups[g] {
        let a = birth(source);
        if a >= t {
            break;
        }
        list.push(Route { source, stamp: 0 });
        if source < N {
            continue;
        }
        let mut push = |stamp| {
            if a < stamp && stamp + distance < t {
                list.push(Route { source, stamp })
            }
        };
        push(a + 1);
        for &u in &f.uses[source] {
            if u >= w {
                break;
            }
            push(birth(u) - 1)
        }
    }
    list.sort_unstable();
    list.dedup();
    list
}

fn reroute(f: &Trace, g: usize, plans: &[(Demand, Route)]) -> Option<Patch> {
    let group = &f.groups[g];
    let mut cnt = group.iter().map(|&v| f.uses[v].len()).collect::<Vec<_>>();
    let n = f.lives.len();
    let mut changes = vec![];
    let mut inserted = vec![];
    let at = |v: usize| group.binary_search(&v).unwrap();
    for &((old, w), r) in plans {
        let now = if r.stamp == 0 {
            r.source
        } else {
            if let Some(i) = inserted.iter().position(|&s| s == r) {
                n + i
            } else {
                let v = n + inserted.len();
                changes.push(Change {
                    v,
                    at: r.stamp,
                    op: Op {
                        code: Code::Copy,
                        a: r.source,
                        b: r.source,
                    },
                });
                cnt[at(r.source)] += 1;
                inserted.push(r);
                v
            }
        };
        if now == old {
            return None;
        }
        changes.push(redirect(f, w, old, now));
        cnt[at(old)] -= 1;
        if now < n {
            cnt[at(now)] += 1
        }
    }
    // Old copy times are topologically ordered, including after redirection.
    for i in (1..group.len()).rev() {
        if cnt[i] != 0 {
            continue;
        }
        let v = group[i];
        let op = if let Some(j) = changes.iter().position(|c| c.v == v) {
            changes.swap_remove(j)
        } else {
            f.original(v)
        };
        if op.op.a >= n {
            return None;
        }
        cnt[at(op.op.a)] -= 1;
        changes.push(Change {
            at: 0,
            ..f.original(v)
        })
    }
    if cnt[0] == 0 {
        return None;
    }
    let kind = if plans.len() == 1 {
        "relay"
    } else if inserted.len() == 1 && plans[0].1 == plans[1].1 {
        "fork"
    } else {
        "cascade"
    };
    f.patch(kind, changes)
}

pub fn generate(f: &Trace, prices: &Prices, cfg: &Config, out: &mut impl FnMut(Patch)) {
    let d = cfg.distance * STEP;
    for g in 0..N {
        let mut far = vec![];
        for &v in &f.groups[g] {
            let mut last = birth(v);
            for &w in &f.uses[v] {
                if birth(w) - last >= d {
                    far.push(((v, w), candidates(f, g, w, d)));
                }
                last = birth(w)
            }
        }
        let inside = |w: usize| (cfg.first..cfg.stop).contains(&(birth(w) / STEP));
        if !far.iter().any(|&((_, w), _)| inside(w)) {
            continue;
        }
        let mut seen = std::collections::HashSet::new();
        let mut pool = vec![];
        let mut seed = cfg.seed ^ (g as u64).wrapping_mul(0x9E3779B97F4A7C15);
        let mut visit = |rows: &[(Demand, Route)]| {
            let Some(patch) = reroute(f, g, rows) else {
                return;
            };
            let old = patch
                .retire
                .iter()
                .map(|&v| prices.fee(f.lives[v], f.p.tiers[v]))
                .sum::<f64>();
            let new = patch.create.iter().map(|&q| prices.best(q)).sum::<f64>();
            if new - old > cfg.limit + 1e-7 {
                return;
            }
            if !seen.insert(patch.changes.clone()) {
                return;
            }
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            pool.push((new - old, seed, patch))
        };
        for (i, (a, ua)) in far.iter().enumerate() {
            for &u in ua {
                if inside(a.1) {
                    visit(&[(*a, u)])
                }
                if cfg.size == 2 {
                    continue;
                }
                for (b, ub) in &far[..i] {
                    if !inside(a.1) && !inside(b.1) {
                        continue;
                    }
                    for &v in ub {
                        visit(&[(*a, u), (*b, v)])
                    }
                }
            }
        }
        if cfg.keep > 0 && pool.len() > cfg.keep {
            pool.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
            pool[cfg.keep / 2..].sort_unstable_by_key(|q| q.1);
            pool.truncate(cfg.keep)
        }
        for (_, _, patch) in pool {
            out(patch)
        }
    }
}
