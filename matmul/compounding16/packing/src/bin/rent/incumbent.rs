//! Supply feasible single-exchange columns before pricing. They transpose
//! the original uses and births without changing the operand tree. If a
//! use comes before its definition, the ordinary optimizer must find a
//! different tree. Alternatives differing at one touched tier can let a
//! mixed-integer solve restore room without repricing a tied schedule.
use super::*;
use sutro_pack::clock::{Interval, Plan};
use sutro_pack::forest::Replacement;

fn rotate(t: usize, slots: &[usize], backwards: bool) -> usize {
    let Some(i) = slots.iter().position(|&slot| 2 * slot == t) else {
        return t;
    };
    let step = if backwards { slots.len() - 1 } else { 1 };
    2 * slots[(i + step) % slots.len()]
}

impl Columns {
    pub fn warm_exchanges(
        &mut self,
        lp: &mut Model,
        prices: &Prices,
        p: &Program,
        live: &[Life],
        orig: &[relays::Chain],
    ) -> Result<(), String> {
        if self.blocks.exchanges.is_empty() {
            return Err("no mixed exchanges to seed".into());
        }
        let lookup = orig
            .iter()
            .map(|chain| (chain.v, chain))
            .collect::<BTreeMap<_, _>>();
        'graph: for i in 0..self.blocks.graphs.len() {
            let id = self.blocks.first_graph.partition_point(|&g| g <= i) - 1;
            let slots = &self.blocks.exchanges[id];
            let mut intervals = vec![];
            let mut paths = vec![];
            let mut touched = vec![];
            for e in &self.blocks.graphs[i].events {
                let old = rotate(e.time, slots, true);
                let v = old + 511;
                let end = rotate(live[v].1, slots, false);
                if e.time >= end || live[v].2 != 1 {
                    continue 'graph;
                }
                let arc = Interval {
                    owner: e.time,
                    from: e.time,
                    until: end,
                };
                if let Some(path) = lookup.get(&v) {
                    let mut legs = path.legs.clone();
                    legs[0].1 = e.time;
                    legs.last_mut().unwrap().2 = end;
                    if legs.iter().any(|&(_, a, b, _)| a >= b) {
                        continue 'graph;
                    }
                    intervals.push((arc, legs[0].0));
                    paths.push((e.time, end, legs));
                } else {
                    if e.time != old || end != live[v].1 {
                        touched.push(intervals.len());
                    }
                    intervals.push((arc, p.tiers[v]));
                }
            }
            // Retain original transfers, with only the first or last
            // segment moved. Every owner is a slot in the *new* order.
            let mut variants = vec![intervals.clone()];
            for j in touched {
                let z = intervals[j].1;
                for alt in z.saturating_sub(2).max(1)..=(z + 2).min(prices.k) {
                    if alt != z {
                        let mut q = intervals.clone();
                        q[j].1 = alt;
                        variants.push(q);
                    }
                }
            }
            for intervals in variants {
                let id = self.blocks.plans.len();
                for (at, end, legs) in &paths {
                    self.blocks.chains.insert(
                        (id, *at),
                        relays::Chain {
                            v: 511 + *at,
                            end: *end,
                            reads: legs.iter().map(|e| e.0).sum(),
                            legs: legs.clone(),
                        },
                    );
                }
                self.blocks.graph_of.push(i);
                self.blocks.inputs.push(vec![]);
                self.blocks.plans.push(Plan {
                    intervals,
                    price: 0,
                });
                self.add(lp, prices, p, live, blocks::BLOCK, id);
            }
        }
        let mut input = vec![];
        for (root, list) in self.trees.moved.iter().enumerate() {
            'moved: for (links, group) in list {
                let mut values = vec![];
                let mut touched = vec![];
                for &v in &group.members {
                    let (a, b, w) = live[v];
                    let mut last = 0;
                    let mut uses = 0;
                    for e in &group.events {
                        if e.input == v {
                            if e.time <= a {
                                continue 'moved;
                            }
                            last = last.max(e.time);
                            uses += 1;
                        }
                    }
                    if uses == 0 || uses != w {
                        continue 'moved;
                    }
                    if last != b {
                        touched.push(values.len());
                    }
                    values.push((v, p.tiers[v], a, last, uses));
                }
                let mut variants = vec![values.clone()];
                for j in touched {
                    let z = values[j].1;
                    for alt in z.saturating_sub(2).max(1)..=(z + 2).min(prices.k) {
                        if z != alt {
                            let mut q = values.clone();
                            q[j].1 = alt;
                            variants.push(q);
                        }
                    }
                }
                for values in variants {
                    let bindings = group
                        .events
                        .iter()
                        .map(|e| (e.time, e.port, e.input))
                        .collect();
                    input.push((
                        links.clone(),
                        Replacement {
                            root,
                            values,
                            bindings,
                        },
                    ));
                }
            }
        }
        for (links, alt) in input {
            let j = self.trees.variants.len();
            self.trees.binding.push(links);
            self.trees.variants.push(alt);
            self.add(lp, prices, p, live, trees::TREE, j);
        }
        Ok(())
    }
}
