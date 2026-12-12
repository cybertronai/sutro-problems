//! Treat a forced repeated input use exactly like the entry of a
//! projected line walk. Each trial gets a complete ordering solve
//! before ordinary local probes see this schedule.
use super::{charge::lift, mix, Program, Search};

impl Search<'_> {
    pub(super) fn products(
        &mut self,
        mut parent: Program,
        mut cfg: lift::Settings,
    ) -> Result<Program, String> {
        let c = self.c;
        let mut best = parent.clone();
        let mut phase = 0;
        while self.tally.lines < c.lines {
            let t = c.trace(&parent)?;
            cfg.order.seed = if phase == 0 {
                c.seed
            } else {
                mix(c.seed ^ phase)
            };
            phase += 1;
            let offers = lift::proposals(&t, cfg)?;
            self.tally.eligible += offers.len();
            let mut next = None;
            for (i, m) in offers.into_iter().enumerate() {
                if c.variant.is_some_and(|j| j != i) || c.pair.is_some_and(|j| j != m.line) {
                    continue;
                }
                if self.tally.lines == c.lines {
                    break;
                }
                self.tally.lines += 1;
                let Some(entry) = lift::attempt(&t, cfg, m, &mut self.tally.lifts)? else {
                    continue;
                };
                self.tally.choices += 1;
                let q = self.attempt(entry, m.line, i, m.seed)?;
                if q.score() <= best.score() {
                    best = q
                }
                if best.score() < self.before
                    || c.limit != 0 && self.tally.paid + self.tally.equal >= c.limit
                {
                    return Ok(best);
                }
                if c.chain && best != parent {
                    self.tally.accepted += 1;
                    next = Some(best.clone());
                    break;
                }
            }
            let Some(chosen) = next else { break };
            parent = chosen;
            self.base = super::Layout::new(&parent)?;
        }
        Ok(best)
    }
}
