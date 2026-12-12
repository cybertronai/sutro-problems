//! Expose short arithmetic or raw lifetimes on additional tiers to
//! the carrier DP. These exterior tiers can also host any other
//! mobile value whenever there is a vacancy. A chosen lifetime
//! consumes no exterior capacity, and storage must fit the actual
//! available slots on every cut of the proposed order.
use super::{order, restore, Solver, Trace};
use crate::parity::search::mix;
use crate::{N, T};
use sutro16::{Code, Program};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Loans {
    /// Up to three slots from this tier, or up to five when last is zero.
    pub first: usize,
    /// Optional more expensive tier, with one shared slot.
    pub last: usize,
    pub width: usize,
    /// Maximum old lifetime, zero removes the limit.
    pub age: usize,
    /// 1 products, 2 other arithmetic, 4 raw, 8 weight by reads, 16 varied.
    pub mask: usize,
    pub seed: u64,
}
impl Default for Loans {
    fn default() -> Self {
        Self {
            first: 3,
            last: 0,
            width: 1,
            age: 4,
            mask: 1,
            seed: 0,
        }
    }
}

impl Loans {
    pub fn projection(self, t: &Trace<'_>) -> Result<(Program, [usize; 2]), String> {
        if self.first < 3
            || self.first >= T
            || self.last >= T
            || self.last != 0 && self.last <= self.first
            || self.width == 0
            || self.width > if self.last == 0 { 5 } else { 3 }
            || self.mask > 31
        {
            return Err("invalid shared slot settings".into());
        }
        let mut labels = (3..T)
            .rev()
            .filter(|z| *z != self.first && *z != self.last && !t.p.tiers.contains(z));
        let low = labels.next().ok_or("no spare first shared tier label")?;
        let high = if self.last == 0 {
            0
        } else {
            labels.next().ok_or("no spare second shared tier label")?
        };
        let mut p = t.p.clone();
        for (z, label, count) in [
            (self.first, low, self.width),
            (self.last, high, usize::from(high != 0)),
        ] {
            for _ in 0..count {
                self.choose(t, &mut p, &[z], label);
            }
        }
        Ok((p, [low, high]))
    }

    /// One maximum-weight nonoverlapping set per shared slot.
    /// The resulting old graph always has a feasible assignment.
    pub(super) fn choose(self, t: &Trace<'_>, p: &mut Program, tiers: &[usize], label: usize) {
        let n = t.p.ops.len() + 1;
        let mut heads = vec![vec![]; n + 1];
        for (id, &(s, e, reads)) in t.live.iter().enumerate() {
            if !tiers.contains(&p.tiers[id]) || self.age != 0 && e - s > self.age {
                continue;
            }
            let key = if t.tags[id] >> 31 != 0 {
                4
            } else if t.p.ops[id - N].code == Code::Mul {
                1
            } else {
                2
            };
            if self.mask & key == 0 {
                continue;
            }
            let weight = if self.mask & 8 != 0 { reads as u64 } else { 1 };
            let rand = if self.mask & 16 != 0 {
                1 + (mix(self.seed ^ id as u64) & 65535)
            } else {
                1
            };
            heads[s].push((e, id, weight * rand));
        }
        let mut value = vec![0u64; n + 1];
        let mut take = vec![None; n + 1];
        for i in 0..n {
            if value[i + 1] < value[i] {
                value[i + 1] = value[i];
                take[i + 1] = None;
            }
            for &(e, id, weight) in &heads[i] {
                if value[e] < value[i] + weight {
                    value[e] = value[i] + weight;
                    take[e] = Some(id);
                }
            }
        }
        let mut i = n;
        while i > 0 {
            if let Some(id) = take[i] {
                p.tiers[id] = label;
                i = t.live[id].0;
            } else {
                i -= 1;
            }
        }
    }
}

/// Optimize the entire finite schedule for this fixed set of eligible
/// mobile values. The subset selection before the solve is heuristic.
pub fn reorder(
    t: &Trace<'_>,
    loans: Loans,
    options: order::Options,
    flex: order::Flexibility,
) -> Result<order::Outcome, String> {
    reorder_bands(t, loans, options, flex, &[[options.lo, options.hi]])
}
pub fn reorder_bands(
    t: &Trace<'_>,
    loans: Loans,
    options: order::Options,
    flex: order::Flexibility,
    bands: &[[usize; 2]],
) -> Result<order::Outcome, String> {
    reorder_linked(
        t,
        loans,
        options,
        flex,
        bands,
        order::jumps::Links::default(),
    )
}
/// Also admit explicit or generated sparse placements.
pub fn reorder_linked(
    t: &Trace<'_>,
    loans: Loans,
    options: order::Options,
    flex: order::Flexibility,
    bands: &[[usize; 2]],
    links: order::jumps::Links<'_>,
) -> Result<order::Outcome, String> {
    let (p, [lo, hi]) = loans.projection(t)?;
    let mut engine = Solver::setup(
        [1, 2, lo, hi],
        [1, 2, loans.first, loans.last],
        [1, 3, loans.width, usize::from(hi != 0)],
    );
    engine.quota = 1;
    order::run(
        &Trace::new(&p)?,
        &mut engine,
        [0; T],
        (options, bands, links),
        flex,
        t.p.score(),
        |m, v, bill| restore(m, v, true, bill),
    )
}

/// A projected line exchange can overfill the initial schedule. The
/// loan projection has already identified old values eligible to move.
pub(in crate::parity) fn restore_capacity(
    t: &Trace<'_>,
    [label, donor, width]: [usize; 3],
    options: order::Options,
    flex: order::Flexibility,
    bands: &[[usize; 2]],
) -> Result<Option<order::Outcome>, String> {
    let c = Loans {
        first: donor,
        width,
        ..Default::default()
    };
    reserve_slots(t, [label, 0], c, options, flex, bands, ([0; T], None))
}
/// Admit explicit old donors and a fixed reserve on unrelated tiers.
pub(in crate::parity) fn reserve_slots(
    t: &Trace<'_>,
    [a, b]: [usize; 2],
    c: Loans,
    options: order::Options,
    flex: order::Flexibility,
    bands: &[[usize; 2]],
    reserve: ([i8; T], Option<&mut serde_json::Value>),
) -> Result<Option<order::Outcome>, String> {
    let mut engine = Solver::setup(
        [1, 2, a, b],
        [1, 2, c.first, c.last],
        [1, 3, c.width, usize::from(b != 0)],
    );
    engine.quota = 1;
    let result = order::run_observed(
        t,
        &mut engine,
        reserve,
        (options, bands, order::jumps::Links::default()),
        flex,
        usize::MAX,
        |m, v, bill| restore(m, v, true, bill),
    );
    order::capacity_result(result)
}

/// Pick nonoverlapping search bands by recognizable local features.
/// Only the selection is heuristic. The subsequent schedule and
/// carrier solution observes every one of these bands simultaneously.
#[derive(Clone, Copy, Debug)]
pub struct Sweep {
    /// 1 raw pivots, 2 short products, 4 transfers, 8 vacancies, 16 any product,
    /// 32 delayed sums, 64 paired product groups, 128 shared aliases,
    /// 256 tier-3 product meetings, 512 tier-4 product meetings.
    pub sites: usize,
    /// Number of instructions to the left of the detected feature.
    pub pad: usize,
    /// Total width in the order after internal copies are erased.
    pub width: usize,
    pub limit: usize,
    pub gap: usize,
    pub seed: u64,
}
impl Default for Sweep {
    fn default() -> Self {
        Self {
            sites: 3,
            pad: 1,
            width: 31,
            limit: 4,
            gap: 16,
            seed: 0,
        }
    }
}
impl Loans {
    pub fn bands(self, t: &Trace<'_>, c: Sweep) -> Result<Vec<[usize; 2]>, String> {
        let (p, labels) = self.projection(t)?;
        self.select_bands(&p, labels, c)
    }
    pub(super) fn select_bands(
        self,
        p: &Program,
        [lo, hi]: [usize; 2],
        c: Sweep,
    ) -> Result<Vec<[usize; 2]>, String> {
        if c.sites > 1023 || c.width == 0 || c.pad >= c.width {
            return Err("invalid order site mask or width".into());
        }
        let labels = [1, 2, lo, hi];
        let lo = if lo == 0 { hi } else { lo };
        let mut sites = vec![];
        if c.sites & 4 != 0 {
            let mut k = 0;
            let mut roots = vec![0usize; p.tiers.len()];
            for (id, op) in p.ops.iter().enumerate() {
                if op.code == Code::Copy
                    && labels.contains(&p.tiers[id + N])
                    && labels.contains(&p.tiers[op.a])
                {
                    roots[id + N] = roots[op.a];
                    sites.push(roots[op.a]);
                } else {
                    roots[id + N] = k;
                    k += 1;
                }
            }
        }
        let q = super::collapse(&Trace::new(p)?, &labels);
        let u = Trace::build(&q, false)?;
        if c.sites & 1 != 0 {
            sites.extend(order::pivot_sites(&u, &labels, c.gap));
        }
        if c.sites & 224 != 0 {
            sites.extend(order::feature_sites(&u, (c.sites & 224) << 7, c.gap));
        }
        if c.sites & 768 != 0 {
            sites.extend(order::meeting_sites(&u, (c.sites & 768) << 9, c.gap));
        }
        let n = q.ops.len();
        if c.sites & 26 != 0 {
            for (i, op) in q.ops.iter().enumerate() {
                if op.code != Code::Mul {
                    continue;
                }
                let v = N + i;
                if c.sites & 16 != 0 || c.sites & 8 != 0 && u.free[i][self.first] > 0 {
                    sites.push(i);
                }
                if c.sites & 2 == 0
                    || ![self.first, lo].contains(&q.tiers[v])
                    || u.live[v].1 - i > 5
                {
                    continue;
                }
                let col = |v: usize| (u.tags[v] >> 16) & 15;
                if let Some(j) = (i.saturating_sub(c.gap)..i).find(|&j| {
                    let x = N + j;
                    q.ops[j].code == Code::Mul
                        && q.tiers[x] <= 2
                        && col(v) == col(x)
                        && u.live[x].1 - j >= 6
                }) {
                    sites.push(j);
                }
            }
        }
        sites.sort_unstable();
        sites.dedup();
        if c.seed != 0 {
            sites.sort_unstable_by_key(|&i| mix(c.seed ^ i as u64));
        }
        let mut selected = Vec::<[usize; 2]>::new();
        for at in sites {
            if selected.len() >= c.limit {
                break;
            }
            let end = at.saturating_sub(c.pad).saturating_add(c.width).min(n);
            let start = end.saturating_sub(c.width);
            if selected.iter().all(|&[a, b]| end <= a || b <= start) {
                selected.push([start, end]);
            }
        }
        selected.sort_unstable();
        Ok(selected)
    }
}

#[cfg(test)]
mod tests {
    use super::super::super::super::tests::program;
    use super::*;
    #[test]
    fn one_shared_slot_improves_the_server_seed() {
        let p = program();
        let t = Trace::new(&p).unwrap();
        let c = order::Options {
            lead: 4,
            lag: 4,
            ..Default::default()
        };
        let f = order::Flexibility {
            terms: true,
            ..Default::default()
        };
        let q = reorder(&t, Loans::default(), c, f).unwrap();
        assert_eq!(q.counts.score, 61995);
        let ir = q.assignment.program.emit().unwrap();
        assert!(sutro16::sha256(&ir).starts_with("737b1c3ba63b1bbb"));
        assert_eq!(Program::parse(&ir).unwrap().verify().unwrap(), 61995);
    }
    #[test]
    fn disjoint_bands_preserve_all_other_positions() {
        let p = program();
        let t = Trace::new(&p).unwrap();
        let c = order::Options {
            lead: 5,
            lag: 4,
            seed: 173,
            ..Default::default()
        };
        let f = order::Flexibility {
            terms: true,
            pivot_gap: 16,
            ..Default::default()
        };
        let loans = Loans {
            last: 4,
            mask: 15,
            age: 10,
            ..Default::default()
        };
        let ranges = [[100, 118], [118, 126], [155, 180], [222, 257]];
        let x = reorder_bands(&t, loans, c, f, &ranges).unwrap();
        for [to, from] in x.changes {
            assert!(ranges
                .iter()
                .any(|&[a, b]| (a..b).contains(&to) && (a..b).contains(&from)));
        }
        let ir = x.assignment.program.emit().unwrap();
        assert_eq!(
            Program::parse(&ir).unwrap().verify().unwrap(),
            x.counts.score
        );
        assert!(reorder_bands(&t, loans, c, f, &[[100, 108], [107, 120]]).is_err());
    }
    #[test]
    fn a_vacant_slot_cannot_make_a_fixed_program_worse() {
        let p = program();
        let t = Trace::new(&p).unwrap();
        let c = order::Options {
            lead: 2,
            lag: 2,
            seed: 126,
            ..Default::default()
        };
        let f = order::Flexibility {
            terms: true,
            ..Default::default()
        };
        let a = order::reorder_with(&t, [1, 2], c, f).unwrap();
        let b = reorder(
            &t,
            Loans {
                mask: 0,
                ..Default::default()
            },
            c,
            f,
        )
        .unwrap();
        assert!(b.counts.score <= a.counts.score);
    }
}
