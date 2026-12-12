//! Joint prices for a carrier that may use any of several exterior
//! tiers. It retains its physical tier until an explicit transfer,
//! retirement, or discard of a redundant raw copy. A second carrier,
//! if selected, uses a dedicated lower-priced exterior tier.
use super::{
    loans::{Loans, Sweep},
    order, restore, Solver, Trace,
};
use crate::T;
use sutro16::Program;

#[derive(Clone, Copy, Debug)]
pub struct Shared<'a> {
    /// Sorted, distinct tiers for the flexible carrier.
    pub tiers: &'a [usize],
    /// Optional separate slot on a tier below all alternatives.
    pub first: usize,
    /// Filters for exposing original intervals, as in Loans.
    pub age: usize,
    pub mask: usize,
    pub seed: u64,
}
impl Default for Shared<'_> {
    fn default() -> Self {
        Self {
            tiers: &[3, 4],
            first: 0,
            age: 4,
            mask: 1,
            seed: 0,
        }
    }
}
impl Shared<'_> {
    fn rule(self) -> Loans {
        Loans {
            first: if self.first == 0 {
                self.tiers[0]
            } else {
                self.first
            },
            age: self.age,
            mask: self.mask,
            seed: self.seed,
            ..Default::default()
        }
    }

    /// One independent set across the alternative tiers. The original
    /// location of each interval is therefore an admissible solution.
    pub fn projection(self, t: &Trace<'_>) -> Result<(Program, [usize; 2]), String> {
        if self.tiers.is_empty()
            || self.tiers.len() > 7
            || self.tiers[0] < 3
            || self.tiers.iter().any(|&v| v >= T)
            || self.tiers.windows(2).any(|p| p[0] >= p[1])
            || self.first != 0 && !(3..self.tiers[0]).contains(&self.first)
            || self.mask > 31
        {
            return Err(
                "expected one to seven increasing tier choices and an optional cheaper tier".into(),
            );
        }
        let mut labels = (3..T)
            .rev()
            .filter(|z| *z != self.first && !self.tiers.contains(z) && !t.p.tiers.contains(z));
        let mut p = t.p.clone();
        let fixed = if self.first == 0 {
            0
        } else {
            let z = labels.next().ok_or("no spare first shared tier label")?;
            self.rule().choose(t, &mut p, &[self.first], z);
            z
        };
        let spare = labels.next().ok_or("no spare flexible carrier label")?;
        self.rule().choose(t, &mut p, self.tiers, spare);
        Ok((p, [fixed, spare]))
    }
    pub fn bands(self, t: &Trace<'_>, c: Sweep) -> Result<Vec<[usize; 2]>, String> {
        let (p, labels) = self.projection(t)?;
        self.rule().select_bands(&p, labels, c)
    }
}
pub fn reorder(
    t: &Trace<'_>,
    s: Shared<'_>,
    options: order::Options,
    flex: order::Flexibility,
) -> Result<order::Outcome, String> {
    reorder_linked(
        t,
        s,
        options,
        flex,
        &[[options.lo, options.hi]],
        Default::default(),
    )
}
pub fn reorder_linked(
    t: &Trace<'_>,
    s: Shared<'_>,
    options: order::Options,
    flex: order::Flexibility,
    bands: &[[usize; 2]],
    links: order::jumps::Links<'_>,
) -> Result<order::Outcome, String> {
    let (p, [lo, hi]) = s.projection(t)?;
    let mut engine = Solver::with_homes(
        [1, 2, lo, hi],
        [1, 2, s.first, 0],
        [1, 3, usize::from(lo != 0), 1],
        s.tiers,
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

#[cfg(test)]
mod tests {
    use super::super::super::super::tests::program;
    use super::super::{compose::Engine, State, INF, NO};
    use super::*;
    use sutro16::Program;

    #[test]
    fn changing_occupied_tiers_has_a_price() {
        let mut s = Solver::with_homes([1, 2, 0, 31], [1, 2, 0, 0], [1, 3, 0, 1], &[3, 4, 7]);
        s.quota = 1;
        let mut vacant = [0; T];
        for i in [3, 4, 7] {
            vacant[i] = 1;
        }
        s.pressure(&vacant);
        let set = &s.sets[5];
        let index = |home| set.ids[&State([1, 14, 0, 16], home)] as usize;
        let mut costs = vec![INF; set.states.len()];
        let mut path = vec![NO; costs.len()];
        costs[index(3)] = 0;
        s.queue
            .close::<false>(set, 0, &mut costs, &mut path, s.quota);
        assert_eq!(costs[index(4)], 3);
        assert_eq!(costs[index(7)], 3);
        // Losing a vacancy forces migration before this cut.
        // An already-overfull state cannot start a paid transfer.
        costs.fill(INF);
        costs[index(3)] = 0;
        let quota = s.quota & !(1 << (8 + 3));
        s.queue.close::<false>(set, 0, &mut costs, &mut path, quota);
        assert!(costs.iter().all(|&x| x == INF));
    }

    #[test]
    fn one_choice_is_the_single_loan_special_case() {
        let p = program();
        let t = Trace::new(&p).unwrap();
        let cfg = order::Options {
            lead: 4,
            lag: 4,
            ..Default::default()
        };
        let flex = order::Flexibility {
            terms: true,
            ..Default::default()
        };
        let x = reorder(
            &t,
            Shared {
                tiers: &[3],
                ..Default::default()
            },
            cfg,
            flex,
        )
        .unwrap();
        assert_eq!(x.counts.score, 61995);
        let ir = x.assignment.program.emit().unwrap();
        assert!(sutro16::sha256(&ir).starts_with("737b1c3ba63b1bbb"));
        assert_eq!(Program::parse(&ir).unwrap().verify().unwrap(), 61995);
        for tiers in [
            &[][..],
            &[1, 2],
            &[3, 3],
            &[4, 3],
            &[3, 4, 5, 6, 7, 8, 9, 10],
        ] {
            let choice = Shared {
                tiers,
                ..Default::default()
            };
            assert!(choice.projection(&t).is_err());
        }
    }

    #[test]
    fn a_single_flexible_third_slot_uses_both_tiers() {
        let p = program();
        let t = Trace::new(&p).unwrap();
        let cfg = order::Options {
            lead: 4,
            lag: 4,
            ..Default::default()
        };
        let flex = order::Flexibility {
            terms: true,
            ..Default::default()
        };
        let shared = Shared {
            tiers: &[3, 4],
            first: 0,
            age: 4,
            mask: 7,
            seed: 0,
        };
        let a = reorder(&t, shared, cfg, flex).unwrap();
        assert_eq!(a.counts.score, 61991);
        let ir = a.assignment.program.emit().unwrap();
        assert!(sutro16::sha256(&ir).starts_with("22a4e7876367664f"));
        assert_eq!(Program::parse(&ir).unwrap().verify().unwrap(), 61991);
    }
}
