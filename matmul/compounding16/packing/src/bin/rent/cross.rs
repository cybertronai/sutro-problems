//! Synchronize a change in output membership across two complete
//! reduction plans and between two and four raw input trees.
//! All occupied slots retain their operator type. Only the two output
//! identities and the multiplication operands at the slots can change.
//! A pair of selected plans uses the original union of owners exactly,
//! so ordinary single-owner columns cannot overlap either reduction.
use super::*;
use sutro_pack::cross::Catalog;

impl Columns {
    pub(super) fn check_crossings(&self, x: &[f64]) -> Result<(), String> {
        let mut net = BTreeMap::<usize, f64>::new();
        for (&(kind, index), &amount) in self.items.iter().zip(x) {
            if amount < 0.5 {
                continue;
            }
            if kind == blocks::BLOCK {
                for &(idx, _, sign) in self.blocks.coupling(index) {
                    *net.entry(idx).or_default() += sign;
                }
            } else if kind == trees::TREE {
                for &(idx, _) in &self.trees.binding[index] {
                    *net.entry(idx).or_default() +=
                        self.trees.sign(self.trees.variants[index].root, idx);
                }
            }
        }
        if net.values().any(|&v| v != 0.) {
            return Err("integer exchange has unmatched output or input choices".into());
        }
        Ok(())
    }

    pub(super) fn crossings(
        &mut self,
        model: &mut ColProblem,
        p: &Program,
        live: &[Life],
        data: &serde_json::Value,
    ) -> Result<(), String> {
        let pairs: std::collections::BTreeSet<[usize; 4]> =
            serde_json::from_value(data.clone()).map_err(|e| e.to_string())?;
        if pairs.is_empty() || !self.blocks.graphs.is_empty() || !self.birth.is_empty() {
            return Err("Supply pairs without other output motion".into());
        }
        let cat = Catalog::new(p, live)?;
        let terms = cat
            .terms
            .iter()
            .map(|&x| (x.time / 2, x))
            .collect::<BTreeMap<_, _>>();
        self.ports = vec![None; p.ops.len() + 2];
        for [left, right, x, y] in pairs {
            let &a = terms.get(&left).ok_or("Missing left product")?;
            let &b = terms.get(&right).ok_or("Missing right product")?;
            let carry = x != 0 || y != 0;
            if left >= right
                || a.output == b.output
                || carry && (x == 0 || y == 0 || a.add / 2 != x || b.add / 2 != y)
            {
                return Err("Incorrect product exchange".into());
            }
            let mut add = || {
                let id = self.offset;
                self.offset += 1;
                (id, model.add_row(0..=0))
            };
            let (id, link) = add();
            let mut bind = vec![(id, link, 1.)];
            for side in 0..2 {
                if a.raw(side) == b.raw(side) {
                    continue;
                }
                for (from, to) in [(a, b), (b, a)] {
                    let root = from.raw(side);
                    let other = to.raw(side);
                    let port = self.trees.group[other]
                        .events
                        .iter()
                        .find(|e| !e.copy && e.time == to.time)
                        .ok_or("Missing destination port")?
                        .port;
                    let mut group = self.trees.group[root].clone();
                    let read = group
                        .events
                        .iter_mut()
                        .find(|e| !e.copy && e.time == from.time)
                        .ok_or("Missing input port")?;
                    read.time = to.time;
                    read.port = port;
                    group.events.sort_unstable_by_key(|e| e.time);
                    while group.events.last().unwrap().copy {
                        group.events.pop();
                    }
                    let row = add();
                    bind.push((row.0, row.1, -1.));
                    self.trees.moved[root].push((vec![row], group));
                }
            }
            self.blocks.bind.push(bind);
            self.blocks.bind.push(vec![(id, link, -1.)]);
            self.blocks.graphs.push(cat.shifted(a, b, carry)?);
            self.blocks.graphs.push(cat.shifted(b, a, carry)?);
        }
        Ok(())
    }
}
