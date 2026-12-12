//! A column reserves all 31 partial intervals of a single reduction.
//! Mixing with the original fixed-time columns is safe because each
//! affected owner is locked. The sum flow cancels internally. If a
//! product moves, both of its input requests must still be matched.
use super::*;
use sutro_pack::clock::{Dot, Plan};
use sutro_pack::forest::{Group, Replacement, Stats};

pub(super) const BLOCK: usize = usize::MAX - 1;

#[derive(Default)]
pub(super) struct Blocks {
    pub bias: Vec<f64>,
    pub graphs: Vec<Dot>,
    /// Optional equalities selecting both reductions of a slot exchange.
    pub bind: Vec<Vec<(usize, Row, f64)>>,
    pub graph_of: Vec<usize>,
    /// For mixed arithmetic swaps only, one output number per graph.
    pub output: Vec<usize>,
    pub exchanges: Vec<Vec<usize>>,
    pub first_graph: Vec<usize>,
    /// Retain the neighborhood of all candidates during a split.
    pub neighborhood: Vec<usize>,
    /// Optional bonus on the first half of a single forced exchange.
    /// Its equality with the second half charges a complete swap once.
    pub crossing_reward: i64,
    pub crossing_graph: usize,
    pub plans: Vec<Plan>,
    pub elapsed: f64,
    pub relays: bool,
    pub bundle: bool,
    pub inputs: Vec<Vec<Replacement>>,
    pub links: BTreeMap<usize, f64>,
    pub cache_hits: usize,
    /// Pricing incentives by shifted product time. The sign specifies
    /// the tested binary branch. Never included in the program score.
    pub incentives: BTreeMap<usize, i64>,
    /// Original block cost without any conditional bonus.
    pub neutral: BTreeMap<usize, f64>,
    pub cache_misses: usize,
    cache: BTreeMap<usize, (Vec<i64>, Replacement)>,
    /// (plan, original birth) -> chosen multi-tier reservation. Its SSA
    /// value is already renamed to match the selected execution time.
    pub chains: BTreeMap<(usize, usize), relays::Chain>,
}

impl Blocks {
    pub(super) fn coupling(&self, plan: usize) -> &[(usize, Row, f64)] {
        self.bind
            .get(self.graph_of[plan])
            .map(Vec::as_slice)
            .unwrap_or_default()
    }
    pub fn stride(&self) -> usize {
        1 + usize::from(self.relays)
    }
    pub fn incentive(&self, j: usize) -> i64 {
        if self.crossing_reward != 0 {
            return if self.graph_of[j] == self.crossing_graph {
                self.crossing_reward
            } else {
                0
            };
        }
        self.plans[j]
            .intervals
            .iter()
            .map(|(arc, _)| self.incentives.get(&arc.from).copied().unwrap_or_default())
            .sum()
    }
    pub fn physical_cost(&self, j: usize) -> usize {
        self.plans[j]
            .intervals
            .iter()
            .map(|(arc, z)| self.chains.get(&(j, arc.owner)).map_or(*z, |c| c.reads))
            .sum()
    }
}

/// Each product of a reduction uses a different A and a different B.
/// With at most one shifted request per input we can absorb its entire
/// tree into the output plan. Charge the change in each tree's optimum
/// as a credit at that product. A chosen plan locks every input it moves.
/// Other outputs can still use those same inputs at their original times.
///
/// Optional copy times and product requests never change for a given
/// link index. Only the prefix prices at these events affect its plan.
fn moved_tree(g: &Group, price: &[Vec<i64>], stats: &mut Stats) -> Replacement {
    let last = g.events.last().unwrap().time;
    let single = price
        .iter()
        .enumerate()
        .skip(1)
        .map(|(z, r)| 16 * z as i64 * UNIT + r[last] - r[0])
        .min()
        .unwrap();
    // Serving all 16 products with the root alone is always feasible in
    // the priced subproblem. Some choices may have no physical room.
    let plan = g
        .price(price, UNIT, single + 1, stats)
        .expect("no root-only alternative");
    let alt = g.decode(&plan);
    assert_eq!(alt.fee(price, UNIT), plan.fee);
    alt
}

impl Columns {
    fn move_credits(
        &mut self,
        p: &Program,
        live: &[Life],
        dual: &[f64],
        prefix: &[Vec<f64>],
        prices: &[Vec<i64>],
    ) {
        let mut stats = Stats::default();
        for list in &self.trees.moved {
            let Some((_, group)) = list.first() else {
                continue;
            };
            let old = self.trees.group[group.root]
                .members
                .iter()
                .map(|&v| {
                    let (a, b, w) = live[v];
                    let z = p.tiers[v];
                    (z * w) as f64 + prefix[z][b] - prefix[z][a] - dual[v]
                })
                .sum::<f64>();
            for (links, g) in list {
                assert_eq!(links.len(), 1);
                let idx = &links[0].0;
                let key: Vec<i64> = prices
                    .iter()
                    .skip(1)
                    .flat_map(|r| g.events.iter().map(move |e| r[e.time]))
                    .collect();
                if self
                    .blocks
                    .cache
                    .get(idx)
                    .is_none_or(|(stored, _)| stored != &key)
                {
                    let alt = moved_tree(g, prices, &mut stats);
                    self.blocks.cache.insert(*idx, (key, alt));
                    self.blocks.cache_misses += 1;
                } else {
                    self.blocks.cache_hits += 1;
                }
                let alt = &self.blocks.cache[idx].1;
                let new = alt
                    .values
                    .iter()
                    .map(|&(_, z, a, b, w)| (z * w) as f64 + prefix[z][b] - prefix[z][a])
                    .sum::<f64>();
                self.blocks.links.insert(*idx, old - new);
            }
        }
        self.trees.expanded += stats.expanded;
    }

    /// Shift both sides of each request equality. These terms cancel
    /// exactly in a feasible solution, changing only the starting dual.
    pub(super) fn center_links(&mut self, data: &serde_json::Value) -> Result<(), String> {
        if let Some(raw) = data.get("traffic") {
            let links: Vec<(usize, usize, i64, i64)> =
                serde_json::from_value(raw.clone()).map_err(|e| e.to_string())?;
            self.blocks.bias = vec![0.; self.offset];
            for (time, port, n, d) in links {
                let Some(Some(ports)) = self.ports.get(time * self.blocks.stride()) else {
                    return Err("invalid warm request time".into());
                };
                if port > 1 || d <= 0 {
                    return Err("invalid warm request price".into());
                }
                self.blocks.bias[ports[port].0] = n as f64 / d as f64;
            }
        }
        Ok(())
    }
    pub(super) fn block_prices(
        &mut self,
        p: &Program,
        live: &[Life],
        dual: &[f64],
        round: &RoundPrices<'_>,
        todo: &mut Vec<(usize, usize)>,
    ) {
        if self.blocks.graphs.is_empty() {
            return;
        }
        let clock = Instant::now();
        let scale = |v: f64| (v * UNIT as f64).round() as i64;
        let prefix = round.prefix;
        let price = round.ticks();
        let rents = self.blocks.relays.then(|| round.transfers());
        // A rotation only changes a fraction of the interval endpoints.
        // Partial sums with the same birth and consumer share one path
        // regardless of the owning reduction or the price of its links.
        let mut memo = std::collections::HashMap::new();
        if self.blocks.bundle {
            self.move_credits(p, live, dual, prefix, price);
        }
        let mut link = vec![0.; self.ports.len()];
        for (t, row) in self.ports.iter().enumerate() {
            if let Some(ports) = row {
                link[t] = ports
                    .iter()
                    .map(|(idx, _)| {
                        if self.blocks.bundle {
                            self.blocks.links[idx]
                        } else {
                            dual[*idx]
                        }
                    })
                    .sum();
            }
        }
        for (&time, &amount) in &self.blocks.incentives {
            link[time] += amount as f64;
        }
        let credits = link.iter().copied().map(scale).collect::<Vec<_>>();
        for (graph, dot) in self.blocks.graphs.iter().enumerate() {
            let offset = self
                .blocks
                .bind
                .get(graph)
                .into_iter()
                .flatten()
                .map(|&(i, _, sign)| sign * dual[i])
                .sum::<f64>();
            let incumbent = dot
                .events
                .iter()
                .map(|e| {
                    let v = e.time + 511;
                    let (a, b, _) = live[v];
                    let z = p.tiers[v];
                    z as f64 + prefix[z][b] - prefix[z][a] - dual[v]
                })
                .sum::<f64>()
                - offset
                + if graph == self.blocks.crossing_graph {
                    self.blocks.crossing_reward as f64
                } else {
                    0.
                };
            let plan = if let Some(balance) = &rents {
                let fees = dot
                    .intervals
                    .iter()
                    .map(|arc| {
                        let path = memo
                            .entry((arc.from, arc.until))
                            .or_insert_with(|| balance.private(arc.from, &[arc.until]));
                        (path.fee, path.legs[0].tier)
                    })
                    .collect::<Vec<_>>();
                dot.choose(&fees, &credits)
            } else {
                dot.price(price, UNIT, &credits)
            };
            let mut actual = 0.;
            let mut chains = vec![];
            let id = self.blocks.plans.len();
            for &(arc, z) in &plan.intervals {
                actual -= link[arc.from];
                if rents.is_some() {
                    let path = &memo[&(arc.from, arc.until)];
                    assert_eq!(z, path.legs[0].tier);
                    if path.legs.len() > 1 {
                        let mut chain = relays::Chain {
                            v: 511 + arc.from,
                            end: arc.until,
                            reads: 0,
                            legs: vec![],
                        };
                        let mut a = arc.from;
                        for step in &path.legs {
                            let z = step.tier;
                            let b = (step.through + 1) / 2;
                            assert!(a < b && (b % 2 == 1 || b == arc.until));
                            actual += z as f64 + prefix[z][b] - prefix[z][a];
                            chain.legs.push((z, a, b, 1));
                            chain.reads += z;
                            a = b;
                        }
                        assert_eq!(a, arc.until);
                        chains.push(((id, arc.owner), chain));
                        continue;
                    }
                }
                actual += z as f64 + prefix[z][arc.until] - prefix[z][arc.from];
            }
            debug_assert!((actual - plan.price as f64 / UNIT as f64).abs() < 1e-5);
            if actual < incumbent - EPS {
                let mut inputs = vec![];
                if self.blocks.bundle {
                    for (arc, _) in &plan.intervals {
                        if let Some(ports) = self.ports[arc.from] {
                            for (idx, _) in ports {
                                let raw = &self.blocks.cache[&idx].1;
                                assert!(inputs
                                    .iter()
                                    .all(|tree: &Replacement| tree.root != raw.root));
                                inputs.push(raw.clone());
                            }
                        }
                    }
                }
                self.screen
                    .include(511 + plan.intervals[0].0.owner, incumbent - actual);
                self.blocks.inputs.push(inputs);
                self.blocks.chains.extend(chains);
                todo.push((BLOCK, id));
                self.blocks.graph_of.push(graph);
                self.blocks.plans.push(plan);
            }
        }
        self.blocks.elapsed += clock.elapsed().as_secs_f64();
    }

    pub(super) fn block_column(
        &mut self,
        lp: &mut Model,
        prices: &Prices,
        p: &Program,
        live: &[Life],
        index: usize,
    ) {
        let plan = &self.blocks.plans[index];
        let mut terms = vec![];
        terms.extend(
            self.blocks
                .coupling(index)
                .iter()
                .map(|&(_, row, s)| (row, s)),
        );
        let mut delta = BTreeMap::<(usize, usize), i32>::new();
        let mut savings = 0.;
        let mut adjustment = self.blocks.incentive(index) as f64;
        let mut change = |z: usize, a, b, reads: usize, sign: i32| {
            *delta.entry((z, a)).or_default() += sign;
            *delta.entry((z, b)).or_default() -= sign;
            savings -= sign as f64 * ((reads * z) as f64 + prices.diff(z, a, b));
        };
        for &(arc, z) in &plan.intervals {
            let v = arc.owner + 511;
            terms.push((self.owner[v], 1.));
            if let Some(ports) = self.ports[arc.from] {
                for (idx, row) in ports {
                    if self.blocks.bundle {
                        continue;
                    }
                    adjustment += self.blocks.bias.get(idx).copied().unwrap_or_default();
                    terms.push((row, -1.));
                }
            }
            change(p.tiers[v], arc.owner, live[v].1, 1, -1);
            if let Some(chain) = self.blocks.chains.get(&(index, arc.owner)) {
                for &(tier, a, b, w) in &chain.legs {
                    assert_eq!(w, 1);
                    change(tier, a, b, w, 1);
                }
            } else {
                change(z, arc.from, arc.until, 1, 1);
            }
        }
        for alt in &self.blocks.inputs[index] {
            for &v in &self.trees.group[alt.root].members {
                let (a, b, w) = live[v];
                terms.push((self.owner[v], 1.));
                change(p.tiers[v], a, b, w, -1);
            }
            for &(_, z, a, b, w) in &alt.values {
                change(z, a, b, w, 1);
            }
        }
        if !self.blocks.incentives.is_empty() {
            self.blocks.neutral.insert(
                index,
                savings + adjustment - self.blocks.incentive(index) as f64,
            );
        }
        self.interval_column(
            lp,
            prices,
            terms,
            delta,
            savings + adjustment,
            (BLOCK, index),
        );
    }

    /// Signed endpoint events collapse overlapping intervals into one
    /// coefficient per cut. HiGHS rejects duplicate entries in a column.
    pub(super) fn interval_column(
        &mut self,
        lp: &mut Model,
        prices: &Prices,
        mut terms: Vec<(Row, f64)>,
        delta: BTreeMap<(usize, usize), i32>,
        savings: f64,
        item: (usize, usize),
    ) {
        let first = terms.len();
        let mut edges = vec![];
        let (mut prev, mut start, mut run) = (0, 0, 0);
        for ((z, t), value) in delta {
            if run != 0 {
                assert_eq!(prev, z);
                let d = run as f64;
                prices.add_interval(&mut terms, z, start, t, d);
                edges.push((z, start, t, d))
            }
            run += value;
            prev = z;
            start = t;
        }
        assert_eq!(run, 0);
        prices.merge(&mut terms, first);
        let col = lp.add_col(savings, 0.., terms);
        for (z, a, b, d) in edges {
            self.by_tier[z].push((col, a, b, d))
        }
        assert_eq!(col.index(), self.items.len() + prices.col_base());
        self.ids.push(col);
        self.items.push(item);
    }
}
