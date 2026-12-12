//! Whole-input columns for `rent --trees`. One variable replaces every
//! member of an input together. Use the existing owner inequalities to
//! exclude individual tier transfers whenever a complete plan is active.
//! Reprice against the sum of those owner duals. The remaining adjustment
//! comes from a signed list of changed occupancy intervals.
use super::*;
use sutro_pack::forest::{self, Group, Replacement, Stats};
pub(super) const TREE: usize = usize::MAX;

#[derive(Default)]
pub(super) struct Inventory {
    pub compact: bool,
    pub locked: Vec<bool>,
    // A crossing row can be entered with either sign, according to
    // which raw input is moving. Ordinary movement rows are positive.
    pub negative: std::collections::HashSet<(usize, usize)>,
    pub group: Vec<Group>,
    // A moved tree must supply every moved product port it claims.
    pub moved: Vec<Vec<(Vec<(usize, Row)>, Group)>>,
    pub binding: Vec<Vec<(usize, Row)>>,
    // Covered values can be excluded from scalar pricing altogether.
    pub pooled: Vec<bool>,
    pub first: usize,
    pub count: usize,
    pub jobs: usize,
    pub variants: Vec<Replacement>,
    pub bundle: bool,
    pub expanded: usize,
    pub pricing_seconds: f64,
}
impl Inventory {
    pub(super) fn sign(&self, root: usize, idx: usize) -> f64 {
        if self.negative.contains(&(root, idx)) {
            -1.0
        } else {
            1.0
        }
    }
    pub fn new(
        p: &Program,
        scope: Scope,
        jobs: usize,
        pool: bool,
        skip: &[bool],
    ) -> Result<Self, String> {
        let group = forest::groups_skipping(p, skip)?;
        let mut pooled = vec![false; p.tiers.len()];
        if pool {
            // Each active tree already optimizes every tier assignment for
            // this input. One row for the root is sufficient to enforce
            // mutual exclusion when no scalar columns touch its members.
            for i in 0..scope.count {
                for &v in &group[(scope.first + i) % 512].members {
                    pooled[v] = true;
                }
            }
        }
        Ok(Self {
            group,
            moved: vec![vec![]; 512],
            pooled,
            first: scope.first,
            count: scope.count,
            jobs,
            ..Self::default()
        })
    }
    /// One equality per operand ensures the tree chosen for each
    /// source requests that operand at the selected multiplication time.
    pub(super) fn schedule(
        &mut self,
        extra: &[Vec<usize>],
        ports: &[Option<[(usize, Row); 2]>],
        limit: usize,
    ) -> Result<(), String> {
        for g in &self.group {
            for (links, next) in sutro_pack::clock::requests::shifted(g, extra, limit)? {
                let binding = links
                    .iter()
                    .map(|&(time, port)| ports[time].expect("missing product link")[port])
                    .collect();
                self.moved[g.root].push((binding, next));
            }
        }
        Ok(())
    }
    pub fn price(
        &mut self,
        p: &Program,
        live: &[Life],
        duals: &[f64],
        round: &RoundPrices<'_>,
    ) -> Vec<(usize, usize)> {
        if self.group.is_empty() {
            return vec![];
        }
        let clock = Instant::now();
        let prefix = round.prefix;
        let prices = round.ticks();
        let jobs = self.jobs.min(self.count);
        let fee = if self.compact {
            UNIT / compact::SCALE
        } else {
            0
        };
        let run = |offset: usize| {
            let mut stats = Stats::default();
            let mut choices = vec![];
            for i in (offset..self.count).step_by(jobs) {
                let g = &self.group[(self.first + i) % 512];
                if self.locked.get(g.root) == Some(&true) {
                    continue;
                }
                let target: f64 = g
                    .members
                    .iter()
                    .map(|&v| {
                        let (a, b, w) = live[v];
                        let z = p.tiers[v];
                        (z * w) as f64 + prefix[z][b] - prefix[z][a] - duals[v]
                    })
                    .sum();
                let list = if self.bundle {
                    &[][..]
                } else {
                    &self.moved[g.root][..]
                };
                for (id, bind, g) in std::iter::once((0, &[][..], g)).chain(
                    list.iter()
                        .enumerate()
                        .map(|(j, (links, group))| (j + 1, &links[..], group)),
                ) {
                    let target = target + ((g.members.len() - 1) as i64 * fee) as f64 / UNIT as f64
                        - bind
                            .iter()
                            .map(|&(index, _)| duals[index] * self.sign(g.root, index))
                            .sum::<f64>();
                    let limit = ((target - EPS) * UNIT as f64).floor() as i64;
                    if let Some(plan) = g.price_with_copy_fee(prices, UNIT, limit, &mut stats, fee)
                    {
                        let alt = g.decode(&plan);
                        let extra = (alt.values.len() - 1) as i64 * fee;
                        assert_eq!(alt.fee(prices, UNIT) + extra, plan.fee);
                        let actual: f64 = alt
                            .values
                            .iter()
                            .map(|&(_, z, a, b, w)| (z * w) as f64 + prefix[z][b] - prefix[z][a])
                            .sum();
                        if actual + (extra as f64 / UNIT as f64) < target - EPS {
                            choices.push(((i, id), bind.to_vec(), alt))
                        }
                    }
                }
            }
            (choices, stats.expanded)
        };
        let mut choices = vec![];
        let chunks = if jobs == 1 {
            vec![run(0)]
        } else {
            std::thread::scope(|s| {
                let handles = (0..jobs)
                    .map(|j| s.spawn(move || run(j)))
                    .collect::<Vec<_>>();
                handles
                    .into_iter()
                    .map(|h| h.join().unwrap())
                    .collect::<Vec<_>>()
            })
        };
        for (mut part, cnt) in chunks {
            choices.append(&mut part);
            self.expanded += cnt;
        }
        choices.sort_unstable_by_key(|item| item.0);
        let mut out = vec![];
        for (_, bind, alt) in choices {
            self.binding.push(bind);
            out.push((TREE, self.variants.len()));
            self.variants.push(alt)
        }
        self.pricing_seconds += clock.elapsed().as_secs_f64();
        out
    }
}
impl Columns {
    pub(super) fn tree_column(
        &mut self,
        lp: &mut Model,
        prices: &Prices,
        p: &Program,
        live: &[Life],
        index: usize,
    ) {
        let alt = &self.trees.variants[index];
        let g = &self.trees.group[alt.root];
        let mut terms = vec![];
        for &(idx, row) in &self.trees.binding[index] {
            terms.push((row, self.trees.sign(g.root, idx)))
        }
        let mut delta = BTreeMap::<(usize, usize), i32>::new();
        let mut savings = self.trees.binding[index]
            .iter()
            .map(|&(idx, _)| -self.blocks.bias.get(idx).copied().unwrap_or_default())
            .sum::<f64>();
        let mut change = |z, a, b: usize, w, sign: i32| {
            *delta.entry((z, a)).or_default() += sign;
            *delta.entry((z, b)).or_default() -= sign;
            savings -= sign as f64 * ((z * w) as f64 + prices.diff(z, a, b));
        };
        for &v in &g.members {
            let (a, b, w) = live[v];
            if v == g.root || !self.trees.pooled[v] {
                terms.push((self.owner[v], 1.));
            }
            change(p.tiers[v], a, b, w, -1)
        }
        for &(_, z, a, b, w) in &alt.values {
            change(z, a, b, w, 1)
        }
        if self.trees.compact {
            savings += (g.members.len() - alt.values.len()) as f64 / compact::SCALE as f64;
        }
        self.interval_column(lp, prices, terms, delta, savings, (TREE, index));
    }
}
