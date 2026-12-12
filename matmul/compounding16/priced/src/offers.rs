use crate::{
    trace::{birth, Change, Patch, Trace, N, STEP, U},
    Config,
};
use sutro16::{Code, Op};

pub(crate) fn redirect(f: &Trace, v: usize, old: usize, new: usize) -> Change {
    let mut c = f.original(v);
    assert!(c.op.a == old || c.op.b == old);
    if c.op.a == old {
        c.op.a = new
    }
    if c.op.b == old {
        c.op.b = new
    }
    c
}

fn consecutive(len: usize, min: usize) -> impl Iterator<Item = (usize, usize)> {
    (0..len).flat_map(move |i| (i + min..=len).map(move |end| (i, end)))
}

/// Every changed read is checked against the exact birth times by Trace::patch.
pub fn generate(
    f: &Trace,
    prices: &crate::rents::Prices,
    cfg: &Config,
    mut offer: impl FnMut(Patch),
) {
    let n = f.lives.len();
    let inside = |i: usize| i >= N && i != U && (cfg.first..cfg.stop).contains(&(i + 1 - N));
    if cfg.moves.contains('g') {
        crate::donor::generate(f, cfg, &mut offer)
    }
    if cfg.moves.chars().any(|m| "iovztu".contains(m)) {
        crate::panels::generate(f, prices, cfg, &mut offer);
    }
    if cfg.moves.chars().any(|m| "pjkx".contains(m)) {
        crate::product::generate(f, prices, cfg, &mut offer);
    }
    if cfg.moves.contains('l') {
        crate::bridge::generate(f, prices, cfg, &mut offer);
    }
    if cfg.moves.contains('h') {
        for v in N..n {
            if inside(v) && f.original(v).op.code == Code::Add {
                reductions(f, prices, cfg, v, &mut offer);
            }
        }
    }
    let mut send = |kind, changes| {
        if let Some(p) = f.patch(kind, changes) {
            offer(p)
        }
    };
    for v in 0..n {
        let g = f.owner[v];
        if inside(v) {
            let c = f.original(v);
            if cfg.moves.contains('y') {
                root_grafts(f, v, &mut send)
            }
            if cfg.moves.contains('q') {
                grafts(f, cfg, v, &mut send)
            }
            let mode = match c.op.code {
                Code::Copy => 'c',
                Code::Mul => 'm',
                Code::Add => 'a',
            };
            if cfg.moves.contains('b') {
                let first = birth(c.op.a.max(c.op.b)) + 1;
                let dst = f.uses[v][0];
                if first != 1 || c.op.code == Code::Add {
                    send("at-birth", vec![Change { at: first, ..c }])
                }
                if dst != U {
                    send(
                        "at-use",
                        vec![Change {
                            at: birth(dst) - 1,
                            ..c
                        }],
                    )
                }
            }
            if cfg.moves.contains(mode) {
                let j = birth(v) / STEP;
                for d in 1..=cfg.width {
                    // Crossing d operations in either direction.
                    if d < j {
                        send(
                            "earlier",
                            vec![Change {
                                at: (j - d) * STEP - 1,
                                ..c
                            }],
                        )
                    }
                    if j + d < f.exit / STEP {
                        send(
                            "later",
                            vec![Change {
                                at: (j + d) * STEP + 1,
                                ..c
                            }],
                        )
                    }
                }
            }
        }
        let row = &f.uses[v];
        if !inside(v) && !row.iter().copied().any(inside) {
            continue;
        }
        if g < N {
            if cfg.moves.contains('r') {
                // Reparent an interval of uses through any existing alias.
                // Transferring all uses removes the old copy altogether.
                for &u in &f.groups[g] {
                    if u == v {
                        continue;
                    }
                    for (i, j) in consecutive(row.len(), 1) {
                        if birth(u) >= birth(row[i]) {
                            continue;
                        }
                        let erase = j - i == row.len();
                        if v < N && erase {
                            continue;
                        }
                        if !inside(v) && !inside(row[i]) && !inside(row[j - 1]) {
                            continue;
                        }
                        let mut changes = row[i..j]
                            .iter()
                            .map(|&x| redirect(f, x, v, u))
                            .collect::<Vec<_>>();
                        if erase {
                            changes.push(Change {
                                at: 0,
                                ..f.original(v)
                            })
                        }
                        send(if erase { "collapse" } else { "redirect" }, changes)
                    }
                }
            }
            if cfg.moves.contains('s') {
                for (i, j) in consecutive(row.len(), 2) {
                    if !inside(row[i]) && !inside(row[j - 1]) {
                        continue;
                    }
                    let mut changes = row[i..j]
                        .iter()
                        .map(|&x| redirect(f, x, v, n))
                        .collect::<Vec<_>>();
                    changes.push(Change {
                        v: n,
                        at: birth(row[i]) - 1,
                        op: Op {
                            code: Code::Copy,
                            a: v,
                            b: v,
                        },
                    });
                    send("split", changes);
                }
            }
            if cfg.moves.contains('f') && v >= N {
                // Exchange the order of two captures along a branch and
                // fold a subset of the second capture's uses into the first.
                let c = f.original(v);
                let u = c.op.a;
                if u >= N && f.uses[u].len() > 1 {
                    let p = f.original(u).op.a;
                    for cut in 0..=row.len() {
                        let mut changes = vec![redirect(f, v, u, p)];
                        for &x in &row[..cut] {
                            changes.push(redirect(f, x, v, u))
                        }
                        if cut == row.len() {
                            changes[0].at = 0
                        }
                        send("fold", changes)
                    }
                }
            }
        } else if cfg.moves.contains('w') && row[0] != U {
            let end = row[0];
            // Rewire two live terms for the same output. Coefficients and
            // the set of summed products are preserved by single consumption.
            for &u in &f.groups[g] {
                if u <= v || u >= end {
                    continue;
                }
                let other = f.uses[u][0];
                if other == U || other == end {
                    continue;
                }
                let cv = redirect(f, end, v, u);
                let cu = redirect(f, other, u, v);
                send("rotate", vec![cv, cu]);
                if cfg.moves.contains('d') {
                    for (a, b) in [(cv, cu), (cu, cv)] {
                        let lower = birth(a.op.a.max(a.op.b)) + 1;
                        if lower != a.at - STEP + 1 {
                            send("rotate-early", vec![Change { at: lower, ..a }, b])
                        }
                    }
                }
            }
        }
    }
}

/// Replace a connected path of additions by a tree over its exposed leaves.
/// Internal values may be stored until the next product burst or folded
/// immediately, changing the fees of intervals far beyond a local window.
fn reductions(
    f: &Trace,
    prices: &crate::rents::Prices,
    cfg: &Config,
    start: usize,
    out: &mut impl FnMut(Patch),
) {
    let m = cfg.size;
    let mut nodes = vec![start];
    let mut leaves = vec![];
    while nodes.len() < m {
        let v = f.uses[*nodes.last().unwrap()][0];
        if v == U {
            return;
        }
        nodes.push(v)
    }
    for &v in &nodes {
        let op = f.original(v).op;
        for x in [op.a, op.b] {
            if !nodes.contains(&x) {
                leaves.push(x)
            }
        }
    }
    leaves.sort_unstable();
    assert_eq!(leaves.len(), m + 1);
    let mut forms = vec![];
    tree_forms(&nodes, &mut leaves, &mut vec![], &mut forms);
    let mut pool = vec![];
    let mut seen = std::collections::HashSet::new();
    let mut seed = cfg.seed ^ (start as u64).wrapping_mul(0x9E3779B97F4A7C15);
    let mut consider = |candidate: Vec<Change>| {
        let Some(patch) = f.patch("reduce", candidate) else {
            return;
        };
        if !seen.insert(patch.changes.clone()) {
            return;
        }
        let old = patch
            .retire
            .iter()
            .map(|&v| prices.fee(f.lives[v], f.p.tiers[v]))
            .sum::<f64>();
        let new = patch.create.iter().map(|&q| prices.best(q)).sum::<f64>();
        if new - old > cfg.limit + 1e-7 {
            return;
        }
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        pool.push((new - old, seed, patch))
    };
    for shape in forms {
        // A mask forces selected internal nodes to their earliest slots.
        for mask in 0..1 << (m - 1) {
            let mut placed = shape.clone();
            for j in 0..m - 1 {
                if mask & (1 << j) == 0 {
                    continue;
                }
                let at = |v: usize| {
                    placed[..j]
                        .iter()
                        .find(|c| c.v == v)
                        .map_or_else(|| birth(v), |c| c.at)
                };
                let mut t = at(placed[j].op.a).max(at(placed[j].op.b)) + 1;
                while t % STEP == 0 || placed[..j].iter().any(|c| c.at == t) {
                    t += 1
                }
                placed[j].at = t
            }
            consider(placed);
        }
        let mut placed = shape;
        for j in (0..m - 1).rev() {
            let v = placed[j].v;
            let mut t = placed[j + 1..]
                .iter()
                .find(|c| c.op.a == v || c.op.b == v)
                .unwrap()
                .at
                - 1;
            while t % STEP == 0 || placed[j + 1..].iter().any(|c| c.at == t) {
                t -= 1
            }
            placed[j].at = t;
            consider(placed.clone());
        }
    }
    if cfg.keep > 0 && pool.len() > cfg.keep {
        pool.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        pool[cfg.keep / 2..].sort_unstable_by_key(|q| q.1);
        pool.truncate(cfg.keep)
    }
    for (_, _, p) in pool {
        out(p)
    }
}

fn tree_forms(
    nodes: &[usize],
    live: &mut Vec<usize>,
    current: &mut Vec<Change>,
    out: &mut Vec<Vec<Change>>,
) {
    if current.len() == nodes.len() {
        out.push(current.clone());
        return;
    }
    let v = nodes[current.len()];
    for j in 1..live.len() {
        let b = live.remove(j);
        for i in 0..j {
            let a = live.remove(i);
            current.push(Change {
                v,
                at: birth(v),
                op: Op {
                    code: Code::Add,
                    a,
                    b,
                },
            });
            live.push(v);
            tree_forms(nodes, live, current, out);
            live.pop();
            current.pop();
            live.insert(i, a)
        }
        live.insert(j, b)
    }
}

/// Detach the branch a of add(a,b) and graft it before another read of
/// a term c. The original consumer can now read b directly. There is no
/// need for b and c to have overlapping lifetimes in the incumbent.
fn grafts(f: &Trace, cfg: &Config, v: usize, out: &mut impl FnMut(&'static str, Vec<Change>)) {
    let old = f.original(v);
    let next = f.uses[v][0];
    if old.op.code != Code::Add || next == U {
        return;
    }
    for (a, b) in [(old.op.a, old.op.b), (old.op.b, old.op.a)] {
        for &c in &f.groups[f.owner[v]] {
            if c == a || c == b || c == v {
                continue;
            }
            let dst = f.uses[c][0];
            if dst == U || dst == next || dst == v {
                continue;
            }
            let earliest = birth(a.max(c));
            let latest = birth(dst);
            if earliest >= latest {
                continue;
            }
            let mut add = redirect(f, v, b, c);
            let take = redirect(f, dst, c, v);
            let give = redirect(f, next, v, b);
            for at in [earliest + 2, latest - 1, old.at, earliest + 1]
                .into_iter()
                .take(cfg.size)
            {
                if at <= earliest || at >= latest {
                    continue;
                }
                add.at = at;
                out("graft", vec![add, take, give])
            }
        }
    }
}

/// A final addition has no ordinary consumer to redirect. Keep its identity
/// at exit by promoting the other child's old instruction to the root, and
/// reuse that child for the earlier merge. A direct child read of c is then
/// redirected in the promoted instruction itself.
fn root_grafts(f: &Trace, v: usize, out: &mut impl FnMut(&'static str, Vec<Change>)) {
    if f.uses[v][0] != U {
        return;
    }
    let root = f.original(v);
    if root.op.code != Code::Add {
        return;
    }
    for (a, b) in [(root.op.a, root.op.b), (root.op.b, root.op.a)] {
        if a >= b || f.original(b).op.code != Code::Add {
            continue;
        }
        for &c in &f.groups[f.owner[v]] {
            let dst = f.uses[c][0];
            if dst > b || dst <= a {
                continue;
            }
            let take = redirect(f, dst, c, b);
            let op = if dst == b { take.op } else { f.original(b).op };
            for at in [birth(a.max(c)) + 2, birth(dst) - 1] {
                let merge = Change {
                    v: b,
                    at,
                    op: Op {
                        code: Code::Add,
                        a,
                        b: c,
                    },
                };
                for end in [birth(b), birth(v)] {
                    let mut changes = vec![merge, Change { v, at: end, op }];
                    if dst != b {
                        changes.push(take)
                    }
                    out("root-graft", changes)
                }
            }
        }
    }
}
