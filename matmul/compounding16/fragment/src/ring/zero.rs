//! Compound cost-neutral circuits that require a local resynthesis.
//!
//! Once longest-path potentials exist, every arc in a zero-gain cycle
//! is tight. Start at a tight edge involving a replanned fragment and
//! find a tight return path. Reserve the touched zones to keep circuits
//! disjoint, then charge the entire set again under the joint assignment.
use super::{json, Counts, Layout, Network, Options, Program, Trace, Value, VecDeque, NIL};
use std::collections::BTreeSet;

impl Network {
    fn rotations(&self, pot: &[i32], l: &Layout, c: Options) -> Vec<Vec<usize>> {
        let mut seeds = vec![];
        let mut tight = vec![vec![]; self.arcs.len()];
        let mut rand = c.cfg.seed;
        for (i, e) in self.edges.iter().enumerate() {
            if e.blocked || pot[e.b] != pot[e.a] + e.gain {
                continue;
            }
            tight[e.a].push(i);
            if e.repair || !self.bonuses[e.b].is_empty() {
                rand = rand.wrapping_mul(6364136223846793005).wrapping_add(1);
                seeds.push((rand, i));
            }
        }
        seeds.sort_unstable();
        let mut seen = vec![0; self.arcs.len()];
        let mut prev = vec![NIL; self.arcs.len()];
        let mut taken = vec![false; l.zones.len()];
        let mut cycles = vec![];
        let mut queue = VecDeque::new();
        for (_, root) in seeds {
            if cycles.len() >= c.rotate {
                break;
            }
            let edge = self.edges[root];
            let available = |i: usize| {
                let e = self.edges[i];
                let b = self.arcs[e.b];
                !taken[b.from] && !taken[b.to] && self.bonuses[e.b].iter().all(|&(j, _)| !taken[j])
            };
            if !available(root) {
                continue;
            }
            let epoch = root + 1;
            queue.clear();
            queue.push_back(edge.b);
            seen[edge.b] = epoch;
            'search: while let Some(v) = queue.pop_front() {
                for &i in &tight[v] {
                    let w = self.edges[i].b;
                    if seen[w] == epoch || !available(i) {
                        continue;
                    }
                    seen[w] = epoch;
                    prev[w] = i;
                    if w == edge.a {
                        break 'search;
                    }
                    queue.push_back(w);
                }
            }
            if seen[edge.a] != epoch {
                continue;
            }
            let mut cycle = vec![root];
            let mut v = edge.a;
            while v != edge.b {
                let i = prev[v];
                cycle.push(i);
                v = self.edges[i].a;
            }
            for &i in &cycle {
                let e = self.edges[i];
                taken[self.arcs[e.b].from] = true;
                for &(j, _) in &self.bonuses[e.b] {
                    taken[j] = true
                }
            }
            cycles.push(cycle);
        }
        cycles
    }
    pub(super) fn neutral(
        &self,
        t: &Trace<'_>,
        l: &Layout,
        c: Options,
        s: &mut Counts,
        pot: &[i32],
    ) -> Result<Option<(Program, Value)>, String> {
        let mut cycles = self.rotations(pot, l, c);
        s.neutral += cycles.len();
        while !cycles.is_empty() {
            let ids = cycles.iter().flatten().copied().collect::<Vec<_>>();
            let count = cycles.len();
            if let Some((mut q, mut d)) = self.settle(t, l, c, &ids, s)? {
                d["neutral_circuits"] = json!(count);
                if c.flow > 0 {
                    let stats = sutro16::flow::improve(&mut q, 1, c.flow, 3)?;
                    d["flow_savings"] = json!(stats.savings);
                }
                if c.polish > 0 {
                    // Focus the follow-up search on altered prices and orders.
                    // Alignment is by product identity, independent of copies.
                    let old = price_map(t);
                    let changed = Trace::new(&q)?
                        .with_delay(t.delay)
                        .with_forks(t.forks)
                        .with_late_exports(t.late)
                        .with_alias_slots(t.alias_slots);
                    let mut candidates = BTreeSet::new();
                    for (j, m) in changed.mul.iter().enumerate() {
                        let id = changed.tags[m.at + crate::N];
                        let op = q.ops[m.at];
                        let cost = q.tiers[op.a] + q.tiers[op.b] + q.tiers[m.at + crate::N];
                        if old[&id] == (j, cost) {
                            continue;
                        }
                        for back in [2, c.polish / 2, c.polish.saturating_sub(2)] {
                            candidates.insert(j.saturating_sub(back));
                        }
                    }
                    let mut edits = vec![];
                    let mut seen = vec![];
                    for j in candidates {
                        let Some(f) = changed.extract(j, j + c.polish) else {
                            continue;
                        };
                        if edits.last().is_some_and(|p: &crate::Patch| p.hi > f.lo) {
                            continue;
                        }
                        s.followed += 1;
                        let (p, a) = crate::solve(&f, crate::Config { extra: -1, ..c.cfg })?;
                        s.work.add(a);
                        if let Some(p) = p {
                            seen.push((f.lo, f.hi, p.gain));
                            edits.push(p);
                        }
                    }
                    d["polish"] = json!(seen);
                    if !edits.is_empty() {
                        q = crate::apply(&q, edits.iter().collect())?
                    }
                }
                let gain = t.p.score() as i32 - q.verify()? as i32;
                d["gain"] = json!(gain);
                s.applied += count;
                return Ok(Some((q, d)));
            }
            // A through load can interact with other circuits. Retry with
            // a smaller prefix. Full physical replay remains mandatory.
            s.failed += 1;
            cycles.truncate(cycles.len() / 2);
        }
        Ok(None)
    }
}
fn price_map(t: &Trace<'_>) -> std::collections::HashMap<u32, (usize, usize)> {
    t.mul
        .iter()
        .enumerate()
        .map(|(j, m)| {
            let op = t.p.ops[m.at];
            (
                t.tags[m.at + crate::N],
                (
                    j,
                    t.p.tiers[op.a] + t.p.tiers[op.b] + t.p.tiers[m.at + crate::N],
                ),
            )
        })
        .collect()
}
