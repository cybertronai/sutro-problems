//! Pair an input-copy edit with a second value that releases a slot.
//! Predict congestion in the original coordinates and recompute it on
//! the actual mutated trace before assigning the bounded repair.
use super::{Draft, Edit, Profile, Revision};
use std::collections::BinaryHeap;
use sutro_windows::{experiment::Plan, rng::Rng};
use sutro16::{Code, Program};

type Pressure = (usize, usize, usize);
type Span = (usize, usize, usize); // tier, first cut, last cut (inclusive)
const EMPTY: Span = (0, 0, 0);
const BUCKET: usize = 32;

fn merge(x: Option<Pressure>, y: Option<Pressure>) -> Option<Pressure> {
    match (x, y) {
        (Some((a, b, c)), Some((d, e, f))) => Some((a.min(d), b.max(e), c + f)),
        (None, p) | (p, None) => p,
    }
}

#[derive(Clone, Copy, Debug)]
struct Effect {
    root: usize,
    add: Span,
    remove: [Span; 2],
}
impl Effect {
    fn new(rev: Revision, profile: &Profile, p: &Program, root: &[usize]) -> Self {
        let span = |v: usize| (p.tiers[v], 512.max(v + 1), *profile.uses[v].last().unwrap());
        match rev.edit {
            Edit::Split {
                source,
                first,
                last,
            } => {
                let (old, _, stop) = span(source);
                let free = if stop == last {
                    (old, first, last)
                } else {
                    EMPTY
                };
                Self {
                    root: root[source],
                    add: (rev.tier, first, last),
                    remove: [free, EMPTY],
                }
            }
            Edit::Contract { copy } => {
                let x = p.ops[copy - 512].a;
                let old = span(x);
                let y = span(copy);
                Self {
                    root: root[x],
                    add: (rev.tier, old.1, old.2.max(y.2)),
                    remove: [old, y],
                }
            }
            Edit::Reprice { value } => {
                let old = span(value);
                Self {
                    root: root[value],
                    add: (rev.tier, old.1, old.2),
                    remove: [old, EMPTY],
                }
            }
            Edit::Exchange { x, y, early, late } => Self {
                root: x,
                add: (rev.tier, x + 1, late),
                remove: [span(x), (p.tiers[y], early + 1, late)],
            },
        }
    }

    fn releases(self, k: usize, t: usize) -> bool {
        // The two positive effects use distinct target tiers.
        self.remove
            .iter()
            .any(|&(tier, a, b)| k == tier && a <= t && t <= b)
    }

    fn pressure(self, profile: &Profile, other: [Span; 2]) -> Option<Pressure> {
        let (k, mut start, stop) = self.add;
        let mut removed = [self.remove[0], self.remove[1], other[0], other[1]];
        removed.sort_unstable_by_key(|s| s.1);
        let mut total = None;
        for (tier, a, b) in removed {
            if k != tier || b < start || a > stop {
                continue;
            }
            if a > start {
                total = merge(total, profile.pressure(k, start, a - 1));
            }
            start = b + 1;
            if start > stop {
                return total;
            }
        }
        merge(total, profile.pressure(k, start, stop))
    }
}

impl Revision {
    fn after(mut self, edit: Edit) -> Self {
        let rename = |v: usize| match edit {
            Edit::Split { first, .. } => v + usize::from(v >= first),
            Edit::Contract { copy } => v - usize::from(v > copy),
            Edit::Reprice { .. } | Edit::Exchange { .. } => v,
        };
        self.edit = match self.edit {
            Edit::Split {
                source,
                first,
                last,
            } => Edit::Split {
                source: rename(source),
                first: rename(first),
                last: rename(last),
            },
            Edit::Contract { copy } => Edit::Contract { copy: rename(copy) },
            Edit::Reprice { value } => Edit::Reprice {
                value: rename(value),
            },
            Edit::Exchange { x, y, early, late } => Edit::Exchange {
                x: rename(x),
                y: rename(y),
                early: rename(early),
                late: rename(late),
            },
        };
        self
    }
}

fn congestion(q: &Program, tiers: [usize; 2]) -> Option<Pressure> {
    let n = q.tiers.len();
    let mut deltas = vec![[0i32; 2]; n + 2];
    for ((start, stop, _), &tier) in q.lives().into_iter().zip(&q.tiers) {
        if let Some(i) = tiers.iter().position(|&x| x == tier) {
            deltas[start + 512][i] += 1;
            deltas[stop + 512][i] -= 1;
        }
    }
    let mut lag = tiers.map(|k| 1 - 2 * k as i32);
    let mut total = None;
    for (t, row) in deltas.iter().enumerate().take(n + 1).skip(512) {
        lag[0] += row[0];
        lag[1] += row[1];
        if lag[0] > 0 || lag[1] > 0 {
            total = merge(total, Some((t, t, 1)));
        }
    }
    total
}

impl Draft {
    pub(super) fn materialize(self, p: &Program) -> (Program, Revision) {
        let mut rev = self.primary;
        let mut q = rev.materialize(p);
        if let Some(second) = self.partner {
            q = second.after(rev.edit).materialize(&q);
            rev.delta += second.delta;
            rev.congestion = congestion(&q, [rev.tier, second.tier]);
        }
        (q, rev)
    }
}

pub(super) fn select(
    profile: &Profile,
    p: &Program,
    plan: &Plan,
    tier_limit: usize,
    toll: i32,
    rng: &mut Rng,
) -> Vec<Draft> {
    let n = p.tiers.len();
    let radius = if plan.paired_radius == 0 {
        640
    } else {
        plan.paired_radius
    };
    let mut root = (0..n).collect::<Vec<_>>();
    for (i, op) in p.ops.iter().enumerate() {
        if op.code == Code::Copy {
            root[i + 512] = root[op.a];
        }
    }
    let mut pool = profile.changes(p, &plan.kind, None, tier_limit, toll.max(0) + 10);
    let count = pool.len();
    for (v, &old) in p.tiers.iter().enumerate() {
        let degree = profile.uses[v].len() as i32;
        let first = 512.max(v + 1);
        let last = *profile.uses[v].last().unwrap();
        for k in 1..=tier_limit.max(old + 1).min(31) {
            if k == old {
                continue;
            }
            let delta = degree * (k as i32 - old as i32);
            if delta > toll.max(0) + 10 {
                break;
            }
            pool.push(Revision {
                edit: Edit::Reprice { value: v },
                tier: k,
                delta,
                congestion: None,
                center: first,
            });
        }
        debug_assert!(first <= last);
    }
    let effects = pool
        .iter()
        .map(|&r| Effect::new(r, profile, p, &root))
        .collect::<Vec<_>>();
    let mut buckets = vec![vec![Vec::<u32>::new(); n / BUCKET + 1]; 32];
    for (i, e) in effects.iter().enumerate() {
        for &(k, a, b) in &e.remove {
            if k == 0 {
                continue;
            }
            for bucket in &mut buckets[k][a / BUCKET..=b / BUCKET] {
                if bucket.last() != Some(&(i as u32)) {
                    bucket.push(i as u32);
                }
            }
        }
    }

    // Sample pairs without building a table of every feasible combination.
    // Always visit the direct strict gains ahead of any search proposals.
    let mut heap = BinaryHeap::<(i32, u64, usize, usize)>::new();
    let mut seen = vec![usize::MAX; pool.len()];
    for i in 0..count {
        let e = effects[i];
        let k = e.add.0;
        let Some((a, b, _)) = e.pressure(profile, [EMPTY; 2]) else {
            continue;
        };
        if b - a > radius {
            continue;
        }
        for t in [a, b, a + (b - a) / 2] {
            for &id in &buckets[k][t / BUCKET] {
                let j = id as usize;
                if seen[j] == i {
                    continue;
                }
                let f = effects[j];
                if let Edit::Exchange { y, .. } = pool[i].edit
                    && (j < count || f.root == y)
                {
                    continue;
                }
                if f.root == e.root || f.add.0 == k || !f.releases(k, t) {
                    continue;
                }
                seen[j] = i;
                let delta = pool[i].delta + pool[j].delta;
                if delta > toll {
                    continue;
                }
                let residual = merge(e.pressure(profile, f.remove), f.pressure(profile, e.remove));
                let mut rank = 0;
                match residual {
                    Some((lo, hi, num)) => {
                        // Inserting or removing two instructions may move
                        // either endpoint by up to two positions.
                        if hi - lo > plan.width + 2 || lo <= 512 || hi >= n {
                            continue;
                        }
                        if plan.stride > 1 {
                            rank = rng.below(180) as i32
                                + (hi - lo + 3 * num) as i32
                                + 12 * delta.max(-4);
                        }
                    }
                    None if delta <= plan.extra => rank = -10000 + delta,
                    None if plan.stride > 1 => rank = rng.below(200) as i32 + 20 * delta,
                    None => {}
                }
                let entry = (rank, rng.tie(), i, j);
                if plan.count == 0 || heap.len() < plan.count {
                    heap.push(entry);
                } else if &entry < heap.peek().unwrap() {
                    *heap.peek_mut().unwrap() = entry;
                }
            }
        }
    }
    heap.into_sorted_vec()
        .into_iter()
        .map(|(_, _, i, j)| Draft {
            primary: pool[i],
            partner: Some(pool[j]),
        })
        .collect()
}
