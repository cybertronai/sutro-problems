//! Return every minimum-cost input assignment as a layered graph.
//!
//! The single-plan pricer can keep the cheapest minimizing tier. Here
//! ties matter for recovering a feasible allocation. For a carrier with
//! a fixed lifetime and number of reads, all minimizing tiers must be
//! considered. A cost-optimal assignment has no overlapping copies of
//! one input on the same tier. Removing the younger one would spare
//! at least its creation read. A strictly costlier active source is
//! never used while a cheaper one is live. Otherwise redirect that read
//! and trim the old lifetime (rents are nonnegative).
use super::{Action, Bounds, Group, Menus, Plan, Stats, INF, SKIP};
use std::collections::HashMap;

/// Each level chooses one state. Bits indicate the occupied tiers on
/// the interval ending with this event. The final state is empty.
#[derive(Debug)]
pub struct Choice {
    pub mask: u64,
    pub next: Vec<usize>,
    /// Nonnegative additional price of each outgoing edge after
    /// subtracting shortest prefix distances. Sums to plan cost - optimum.
    pub extra: Vec<i64>,
}
pub struct Graph {
    pub cost: i64,
    pub levels: Vec<Vec<Choice>>,
}

impl Menus {
    fn tied(g: &Group, prefix: &[Vec<i64>], unit: i64, slack: i64) -> Self {
        let n = g.events.len();
        let mut birth = vec![0; n + 1];
        let mut expire = vec![0; n];
        let mut live = vec![0; n + 1];
        for i in 0..n {
            if i > 0 && !g.events[i - 1].copy {
                continue;
            }
            let a = if i == 0 { 0 } else { g.events[i - 1].time };
            let mut candidates = 0;
            for j in (i..n).rev() {
                let b = g.events[j].time;
                let mut supported = 0;
                let mut end = prefix.len() - 1;
                for w in 1..=j - i + 1 {
                    let mut min = INF;
                    let mut lowest = 0;
                    let mut ties = 0;
                    let weight = w as i64 * unit;
                    for (z, row) in prefix.iter().enumerate().take(end + 1).skip(1) {
                        let cost = row[b] - row[a] + weight * z as i64;
                        if cost < min {
                            min = cost;
                            ties = 0;
                            lowest = z;
                        }
                        if cost == min {
                            ties |= 1u64 << z;
                        }
                    }
                    if slack > 0 {
                        for (z, row) in prefix.iter().enumerate().take(end + 1).skip(1) {
                            if row[b] - row[a] + weight * z as i64 <= min + slack {
                                ties |= 1u64 << z;
                            }
                        }
                    }
                    supported |= ties;
                    // Track the possible excess beyond the smallest
                    // minimizer. Each increment of weight adds at least
                    // (z-lowest)*unit to the difference for larger z.
                    end = end.min(lowest + (slack / unit) as usize);
                    if end == 1 {
                        break;
                    }
                }
                candidates |= supported;
                expire[j] |= supported;
                live[j] |= candidates;
            }
            birth[i] = candidates;
        }
        Self {
            birth,
            expire,
            live,
        }
    }
}
#[derive(Default)]
struct Entry {
    mask: u64,
    cost: i64,
    parents: Vec<(usize, i64)>,
}

impl Group {
    /// Construct all minimizing paths with adjusted cost at most
    /// 'budget'. A complete absence means the threshold was too low.
    pub fn all_best(
        &self,
        prefix: &[Vec<i64>],
        unit: i64,
        budget: i64,
        stats: &mut Stats,
    ) -> Option<Graph> {
        self.within(prefix, unit, budget, 0, stats)
    }

    /// Return canonical paths up to min(budget, optimum + slack).
    /// If slack is less than one read these are all qualifying paths.
    /// For larger slack we still cover the physically optimal solutions:
    /// removing an overlapping alias on the same tier or redirecting
    /// a read to a cheaper active tier strictly reduces physical cost
    /// without increasing occupancy. Each retained lifetime must be
    /// within slack of its individual adjusted minimum, since the
    /// unconstrained pricing problem can move it to a minimizing tier.
    /// The graph can combine legal edges into more expensive paths.
    /// Callers must bound the total extra over the chosen edges.
    pub fn within(
        &self,
        prefix: &[Vec<i64>],
        unit: i64,
        budget: i64,
        slack: i64,
        stats: &mut Stats,
    ) -> Option<Graph> {
        assert!(
            (2..=64).contains(&prefix.len())
                && unit > 0
                && budget < INF
                && (0..INF).contains(&slack)
        );
        let b = Bounds::new(self, prefix, unit);
        let menus = Menus::tied(self, prefix, unit, slack);
        let n = self.events.len();
        let mut root = vec![];
        for z in 1..prefix.len() {
            let mask = 1 << z;
            if menus.birth[0] & mask != 0 && b.lower(prefix, mask, 0) <= budget {
                root.push(Entry {
                    mask,
                    ..Default::default()
                });
            }
        }
        let mut layers = vec![root];
        let mut index = HashMap::<u64, usize>::new();
        for (i, e) in self.events.iter().enumerate() {
            let mut next = Vec::<Entry>::new();
            index.clear();
            let current = layers.last().unwrap();
            stats.largest = stats.largest.max(current.len());
            stats.expanded += current.len();
            for (prev, s) in current.iter().enumerate() {
                let z = s.mask.trailing_zeros() as usize;
                let fee = s.cost + b.gap(prefix, s.mask, i);
                let mut offer = |mask: u64, cost: i64| {
                    stats.generated += 1;
                    if mask & !menus.live[i + 1] != 0
                        || cost + b.lower(prefix, mask, i + 1) > budget
                    {
                        stats.pruned += 1;
                        return;
                    }
                    let k = *index.entry(mask).or_insert_with(|| {
                        let at = next.len();
                        next.push(Entry {
                            mask,
                            cost,
                            parents: vec![],
                        });
                        at
                    });
                    let item = &mut next[k];
                    if cost < item.cost {
                        if cost + slack < item.cost {
                            item.parents.clear();
                        }
                        item.cost = cost;
                    }
                    if cost <= item.cost + slack {
                        item.parents.push((prev, cost));
                    }
                };
                if e.copy {
                    offer(s.mask, fee);
                }
                let adjusted = fee + z as i64 * unit;
                if adjusted > budget {
                    continue;
                }
                let mut candidates = if e.copy {
                    menus.birth[i + 1] & !s.mask
                } else {
                    1
                };
                while candidates != 0 {
                    let q = candidates.trailing_zeros();
                    candidates &= candidates - 1;
                    let via = if q > 0 { s.mask | 1u64 << q } else { s.mask };
                    if i + 1 < n {
                        offer(via, adjusted);
                    }
                    if menus.expire[i] & (1 << z) != 0 {
                        offer(via ^ (1 << z), adjusted);
                    }
                }
            }
            if next.is_empty() {
                return None;
            }
            layers.push(next);
        }
        let goal = &layers[n];
        assert_eq!(goal.len(), 1);
        assert_eq!(goal[0].mask, 0);
        let cost = goal[0].cost;
        // A backward pass with reduced costs removes all edges that
        // cannot belong to a qualifying path. Preserve discovery order
        // for deterministic encoding and replay.
        let room = slack.min(budget - cost);
        let mut outgoing: Vec<Vec<(usize, i64, i64)>> = vec![vec![]];
        let mut levels = vec![];
        for i in (0..=n).rev() {
            let mut row = vec![];
            let mut parent = if i == 0 {
                vec![]
            } else {
                vec![vec![]; layers[i - 1].len()]
            };
            for (x, next) in layers[i].iter().zip(outgoing) {
                if next.is_empty() && i != n {
                    continue;
                }
                let tail = next.iter().map(|t| t.2).min().unwrap_or(0);
                for &(j, arrival) in &x.parents {
                    let delta = arrival - x.cost;
                    debug_assert!(delta >= 0);
                    if tail + delta <= room {
                        parent[j].push((row.len(), delta, tail + delta));
                    }
                }
                let (next, extra) = next.into_iter().map(|(k, d, _)| (k, d)).unzip();
                row.push(Choice {
                    mask: x.mask,
                    next,
                    extra,
                })
            }
            outgoing = parent;
            levels.push(row);
        }
        levels.reverse();
        Some(Graph { cost, levels })
    }
}
impl Graph {
    pub fn plan(&self, g: &Group, selected: &[usize]) -> Plan {
        assert_eq!(self.levels.len(), selected.len());
        let masks = self
            .levels
            .iter()
            .zip(selected)
            .map(|(row, &i)| row[i].mask)
            .collect::<Vec<_>>();
        let mut actions = vec![];
        let mut fee = self.cost;
        for (i, pair) in masks.windows(2).enumerate() {
            let state = &self.levels[i][selected[i]];
            let edge = state
                .next
                .iter()
                .position(|&k| k == selected[i + 1])
                .expect("invalid pricing path");
            fee += state.extra[edge];
            let (prev, next) = (pair[0], pair[1]);
            if g.events[i].copy && prev == next {
                actions.push(SKIP);
                continue;
            }
            let source = prev.trailing_zeros() as usize;
            let made = next & !prev;
            let new_tier = if made == 0 {
                0
            } else {
                made.trailing_zeros() as usize
            };
            let last = next & (1 << source) == 0;
            assert_eq!(new_tier != 0, g.events[i].copy);
            actions.push(Action {
                source,
                new_tier,
                last,
            });
        }
        Plan {
            root: g.root,
            fee,
            initial: masks[0].trailing_zeros() as usize,
            actions,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::forest::Event;
    use std::collections::BTreeMap;

    #[derive(Copy, Clone)]
    struct Alias {
        birth: usize,
        end: usize,
        tier: usize,
        uses: usize,
    }
    type Paths = BTreeMap<Vec<u64>, i64>;
    /// Enumerate explicit providers, including dominated ones, without
    /// relying on the cheapest-source or minimum-tier observations.
    fn brute(
        g: &Group,
        p: &[Vec<i64>],
        unit: i64,
        i: usize,
        aliases: &mut Vec<Alias>,
        out: &mut Paths,
    ) {
        if i == g.events.len() {
            let mut fee = 0;
            let mut trace = vec![0u64; g.events.len() + 1];
            for v in aliases {
                if v.uses == 0 {
                    return;
                }
                fee += p[v.tier][v.end] - p[v.tier][v.birth] + unit * (v.tier * v.uses) as i64;
                for (j, e) in g.events.iter().enumerate() {
                    if v.birth < e.time && e.time <= v.end {
                        trace[j] |= 1 << v.tier;
                    }
                }
            }
            out.entry(trace)
                .and_modify(|cost| *cost = (*cost).min(fee))
                .or_insert(fee);
            return;
        }
        let ev = g.events[i];
        if ev.copy {
            brute(g, p, unit, i + 1, aliases, out)
        }
        for j in 0..aliases.len() {
            let prev = aliases[j];
            aliases[j].end = ev.time;
            aliases[j].uses += 1;
            if ev.copy {
                for tier in 1..p.len() {
                    aliases.push(Alias {
                        birth: ev.time,
                        end: ev.time,
                        tier,
                        uses: 0,
                    });
                    brute(g, p, unit, i + 1, aliases, out);
                    aliases.pop();
                }
            } else {
                brute(g, p, unit, i + 1, aliases, out);
            }
            aliases[j] = prev;
        }
    }
    fn paths(
        graph: &Graph,
        g: &Group,
        p: &[Vec<i64>],
        unit: i64,
        ids: &mut Vec<usize>,
        out: &mut Paths,
    ) {
        let Some(&j) = ids.last() else { return };
        let i = ids.len() - 1;
        if i == g.events.len() {
            let plan = graph.plan(g, ids);
            let fee = g.decode(&plan).fee(p, unit);
            assert_eq!(plan.fee, fee);
            let trace = ids
                .iter()
                .enumerate()
                .map(|(i, &x)| graph.levels[i][x].mask)
                .collect::<Vec<_>>();
            assert_eq!(out.insert(trace, fee), None);
            return;
        }
        for &k in &graph.levels[i][j].next {
            ids.push(k);
            paths(graph, g, p, unit, ids, out);
            ids.pop();
        }
    }

    #[test]
    fn exact_and_fractional_price_paths() {
        let mut seed = 120287312u64;
        let mut rand = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            seed >> 23
        };
        let mut mult = 0;
        let mut extra = 0;
        for case in 0..1650 {
            let k = 2 + (rand() % 3) as usize;
            let n = 2 + (rand() % 6) as usize;
            let unit = 2 + (rand() % 5) as i64;
            let mut copies = 0;
            let mut p = vec![vec![0i64; 2 * n + 1]; k + 1];
            for row in p.iter_mut().skip(1) {
                for j in 1..=2 * n {
                    let toll = if rand() % 3 == 0 {
                        0
                    } else {
                        (rand() % (unit as u64 * 3)) as i64
                    };
                    row[j] = row[j - 1] + toll;
                }
            }
            let g = Group {
                root: 0,
                members: vec![0],
                events: (1..=n)
                    .map(|t| {
                        let copy = t < n && copies < 3 && rand() % 2 == 1;
                        copies += usize::from(copy);
                        Event {
                            time: t * 2,
                            copy,
                            port: 0,
                            input: 0,
                        }
                    })
                    .collect(),
            };
            let mut out = Paths::new();
            for tier in 1..=k {
                brute(
                    &g,
                    &p,
                    unit,
                    0,
                    &mut vec![Alias {
                        birth: 0,
                        end: 0,
                        uses: 0,
                        tier,
                    }],
                    &mut out,
                );
            }
            let least = *out.values().min().unwrap();
            let ties = out.values().filter(|&&c| c == least).count();
            mult += usize::from(ties > 1);
            let mut stats = Stats::default();
            assert!(g.all_best(&p, unit, least - 1, &mut stats).is_none());
            for tolerance in [0, unit - 1] {
                let cap = least + tolerance;
                let graph = g.within(&p, unit, cap, tolerance, &mut stats).unwrap();
                assert_eq!(graph.cost, least);
                let mut actual = Paths::new();
                for j in 0..graph.levels[0].len() {
                    paths(&graph, &g, &p, unit, &mut vec![j], &mut actual)
                }
                actual.retain(|_, v| *v <= cap);
                let mut wanted = out.clone();
                wanted.retain(|_, v| *v <= cap);
                assert_eq!(actual, wanted, "test {case} {g:?} {p:?} {unit} {tolerance}");
                extra += usize::from(actual.len() > ties);
            }
        }
        assert!(
            mult > 30 && extra > 100,
            "{mult} tied and {extra} near cases"
        );
    }
}
