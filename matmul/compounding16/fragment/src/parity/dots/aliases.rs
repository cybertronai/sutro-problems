//! Joint prices, arithmetic readers and input alias assignment.
//! Preserve the tick of each raw retirement. Its producer may change.
//! Other reads can use any surviving equivalent alias. A first unit
//! of cheap inventory gets the entire saving on these extra reads.
use super::{allocate, gather, next, tick, Item, Life, Plan as Prices, RAW};
use crate::{Trace, N, T};
use sutro16::{Code, Program};
#[derive(Clone, Debug)]
pub struct Plan {
    pub prices: Prices,
    /// Zero-based instruction, old raw operand, new raw operand.
    pub operands: Vec<(usize, usize, usize)>,
}
impl From<Prices> for Plan {
    fn from(prices: Prices) -> Self {
        Self {
            prices,
            operands: vec![],
        }
    }
}
impl std::ops::Deref for Plan {
    type Target = Prices;
    fn deref(&self) -> &Prices {
        &self.prices
    }
}
impl Plan {
    pub fn changes(&self) -> usize {
        self.prices.changes() + self.operands.len()
    }
    pub fn apply(&self, p: &mut Program) {
        self.prices.apply(p);
        for &(at, from, to) in &self.operands {
            let op = &mut p.ops[at];
            if op.a == from {
                op.a = to;
                if op.code == Code::Copy {
                    op.b = to;
                }
            } else {
                debug_assert!(op.code != Code::Copy && op.b == from);
                op.b = to;
            }
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Access {
    time: usize,
    source: usize,
    outside: Option<(usize, usize)>,
}
impl Access {
    pub fn credit(&self, (a, b): (usize, usize)) -> usize {
        self.outside.map_or(b, |(z, _)| b.min(z)).saturating_sub(a)
    }
    pub fn read(&self, live: &[Vec<usize>; 2], (a, b): (usize, usize), plan: &mut Plan) {
        let Some((_, producer)) = [(a, &live[1]), (b, &live[0])]
            .iter()
            .filter_map(|&(z, ids)| {
                ids.first().map(|&v| {
                    (
                        z,
                        if ids.contains(&self.source) {
                            self.source
                        } else {
                            v
                        },
                    )
                })
            })
            .chain(self.outside)
            .min_by_key(|&(z, v)| (z, v != self.source))
        else {
            return;
        };
        if producer != self.source {
            plan.operands.push((self.time - 1, self.source, producer))
        }
    }
}

pub(super) struct Uses<'a> {
    slots: Vec<Vec<Access>>,
    pub tiers: &'a [usize],
}
impl<'a> Uses<'a> {
    fn new(
        p: &'a Program,
        tags: &[u32],
        life: &[Life],
        pair: (usize, usize),
        vars: &mut [Item],
    ) -> Self {
        let mut bins = vec![vec![]; N];
        for (i, &tag) in tags.iter().enumerate() {
            if tag >> 31 != 0 {
                bins[tag as usize & (N - 1)].push(i)
            }
        }
        let mut active = [false; N];
        let mut fixed = vec![vec![]; N];
        for v in vars {
            let tag = tags[v.id];
            if tag >> 31 == 0 {
                continue;
            }
            let i = tag as usize & (N - 1);
            if bins[i].len() > 1 {
                v.dot = RAW + i;
                active[i] = true;
            }
        }
        for (i, ids) in bins.iter().enumerate() {
            if active[i] {
                for &v in ids {
                    let z = p.tiers[v];
                    if z != pair.0 && z != pair.1 {
                        fixed[i].push(v);
                    }
                }
            }
        }
        let mut slots = vec![vec![]; N];
        for (at, op) in p.ops.iter().enumerate() {
            let t = at + 1;
            let mut add = |id: usize| {
                let tag = tags[id];
                let i = tag as usize & (N - 1);
                if tag >> 31 == 0 || !active[i] || life[id].1 == t {
                    return;
                }
                let outside = fixed[i]
                    .iter()
                    .copied()
                    .filter(|&v| life[v].0 < t && t < life[v].1)
                    .map(|v| (p.tiers[v], v))
                    .min_by_key(|&(z, v)| (z, v != id));
                slots[i].push(Access {
                    time: t,
                    source: id,
                    outside,
                });
            };
            add(op.a);
            if op.code != Code::Copy {
                add(op.b)
            }
        }
        Self {
            slots,
            tiers: &p.tiers,
        }
    }
    pub fn visits(&self, dot: usize) -> &[Access] {
        if dot < RAW {
            &[]
        } else {
            &self.slots[dot - RAW]
        }
    }
    pub fn account(&self, plan: &mut Plan) {
        if plan.operands.is_empty() {
            return;
        }
        let mut tiers = self.tiers.to_vec();
        for &(v, z) in &plan.edits {
            tiers[v] = z
        }
        for &(_, x, y) in &plan.operands {
            plan.prices.savings += tiers[x] as i32 - tiers[y] as i32;
        }
    }
}
pub(super) fn take<'a>(input: &mut &'a [Access], time: usize) -> &'a [Access] {
    let n = input.partition_point(|s| tick(s.time) < time);
    let (a, b) = input.split_at(n);
    *input = b;
    a
}

/// Optimize the primary bill and use signed secondary preferences on
/// cheap births. Empty weights favor a different allocation.
pub fn ranked(t: &Trace<'_>, a: usize, b: usize, weights: &[i16], seed: u64) -> Option<Plan> {
    if a == 0 || a >= b || b >= T || !weights.is_empty() && weights.len() != t.tags.len() {
        return None;
    }
    let mut vars = gather(&t.p.tiers, &t.tags, &t.live, (a, b), |id, z| {
        if weights.is_empty() {
            if z == a {
                -1
            } else {
                1
            }
        } else {
            weights[id] as i64
        }
    })?;
    let uses = Uses::new(t.p, &t.tags, &t.live, (a, b), &mut vars);
    allocate(vars, (a, b), seed, true, Some(&uses))
}

/// Pooled assignment with the same tie rules as dots::assign. The
/// selected tiers can initially be individually infeasible.
pub fn assign(
    p: &mut Program,
    a: usize,
    b: usize,
    mut seed: u64,
    tie: usize,
) -> Result<usize, String> {
    let tags = p.tags()?;
    let lives = p.lives();
    let mut vars = gather(&p.tiers, &tags, &lives, (a, b), |_, z| {
        let bits = next(&mut seed) as i64;
        let sign = if z == a { 1 } else { -1 };
        match tie {
            0 => sign,
            1 => 15 - bits % 31,
            _ => -(8 + bits % 8) * sign,
        }
    })
    .ok_or("unsupported alias lifetime")?;
    let uses = Uses::new(p, &tags, &lives, (a, b), &mut vars);
    let hit =
        allocate(vars, (a, b), seed, tie != 0, Some(&uses)).ok_or("infeasible alias assignment")?;
    let before = p.score();
    hit.apply(p);
    if p.score() as i32 + hit.savings != before as i32 {
        return Err("alias assignment cost mismatch".into());
    }
    Ok(hit.changes())
}

#[cfg(test)]
mod tests {
    use super::super::FIXED;
    use super::*;

    fn evaluate(
        v: &[Item],
        prices: &[usize],
        ends: &[usize],
        uses: &Uses<'_>,
    ) -> Option<(i32, i64)> {
        let mut occupancy = [[0usize; 3]; 14];
        let mut score = (0i32, 0i64);
        for (i, p) in v.iter().enumerate() {
            let z = prices[i];
            if p.start >= ends[i] {
                return None;
            }
            for h in &mut occupancy[p.start..ends[i]] {
                h[z] += 1;
                if h[z] >= 2 * z {
                    return None;
                }
            }
            let reads = if p.dot == RAW { 1 } else { p.reads };
            score.0 += (p.old as i32 - z as i32) * reads as i32;
            if z == 1 {
                score.1 += p.reward
            }
        }
        for u in &uses.slots[0] {
            let price = v
                .iter()
                .enumerate()
                .filter(|(i, p)| p.dot == RAW && p.start < u.time && u.time < ends[*i])
                .map(|(i, _)| prices[i])
                .chain(u.outside.map(|(z, _)| z))
                .min()?;
            score.0 += uses.tiers[u.source] as i32 - price as i32;
        }
        Some(score)
    }
    fn brute(
        v: &[Item],
        uses: &Uses<'_>,
        ends: &mut [usize],
        k: usize,
        seen: usize,
    ) -> Option<(i32, i64)> {
        if k == v.len() {
            let mut prices = [0; 8];
            return (0..1 << v.len())
                .filter_map(|m: usize| {
                    for (j, p) in prices.iter_mut().enumerate() {
                        *p = 1 + ((m >> j) & 1)
                    }
                    evaluate(v, &prices, ends, uses)
                })
                .max();
        }
        let mut best = None;
        for (j, r) in v.iter().enumerate() {
            if r.dot == v[k].dot
                && (r.dot != FIXED || k == j)
                && r.end > v[k].start
                && seen >> j & 1 == 0
            {
                ends[k] = r.end;
                best = best.max(brute(v, uses, ends, k + 1, seen | 1 << j));
            }
        }
        best
    }
    #[test]
    fn exact_against_alias_matchings_and_early_reads() {
        let mut seed = 1209;
        let mut accepted = 0;
        let mut changes = 0;
        for _ in 0..180 {
            let mut v = vec![];
            let mut taken = [false; 14];
            for i in 0..3 + next(&mut seed) % 5 {
                let start = next(&mut seed) % 6;
                let mut end = start + 1 + next(&mut seed) % 5;
                let dot = if i < 2 || i == 2 && next(&mut seed) & 1 == 1 {
                    RAW
                } else if i == 3 || i == 4 {
                    0
                } else {
                    FIXED
                };
                if dot == RAW {
                    while taken[end] {
                        end += 1
                    }
                    taken[end] = true;
                }
                v.push(Item {
                    id: 0,
                    start,
                    end,
                    reads: if dot == FIXED {
                        1 + next(&mut seed) % 3
                    } else {
                        1
                    },
                    dot,
                    old: 1 + next(&mut seed) % 2,
                    reward: (next(&mut seed) % 13) as i64 - 6,
                });
            }
            v.sort_by_key(|r| r.start);
            for (i, q) in v.iter_mut().enumerate() {
                q.id = i
            }
            let mut tiers = v.iter().map(|q| q.old).collect::<Vec<_>>();
            tiers.push(1 + next(&mut seed) % 5);
            let mut uses = Uses {
                slots: vec![vec![]; N],
                tiers: &tiers,
            };
            for (time, &terminal) in taken.iter().enumerate() {
                if terminal {
                    continue;
                }
                let active = v
                    .iter()
                    .filter(|p| p.dot == RAW && p.start < time && time < p.end)
                    .map(|p| p.id)
                    .collect::<Vec<_>>();
                if active.is_empty() {
                    continue;
                }
                let outside = (next(&mut seed) & 1 == 1).then_some((tiers[v.len()], v.len()));
                let source = if outside.is_some() && next(&mut seed) & 1 == 1 {
                    v.len()
                } else {
                    active[next(&mut seed) % active.len()]
                };
                if source < v.len() {
                    v[source].reads += 1
                }
                uses.slots[0].push(Access {
                    time,
                    source,
                    outside,
                })
            }
            let expected = brute(&v, &uses, &mut [0; 8], 0, 0);
            let actual = allocate(v.clone(), (1, 2), seed, true, Some(&uses)).map(|hit| {
                let mut z = tiers.clone();
                for &(id, p) in &hit.edits {
                    z[id] = p
                }
                let mut ends = v.iter().map(|q| q.end).collect::<Vec<_>>();
                for &(old, new) in &hit.reads {
                    ends[new] = v[old].end
                }
                for &(at, old, new) in &hit.operands {
                    if old < v.len() && v[old].end == at + 1 {
                        ends[new] = at + 1
                    }
                }
                let s = evaluate(&v, &z, &ends, &uses).unwrap();
                assert_eq!(s.0, hit.savings);
                accepted += 1;
                changes += usize::from(!hit.operands.is_empty());
                s
            });
            assert_eq!(actual, expected, "{v:?} {:?}", uses.slots[0]);
        }
        assert!(accepted > 40 && changes > 10);
    }
}
