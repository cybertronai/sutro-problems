//! A raw value in tier 2q can directly serve two reads for cost 4q.
//! Copying it to q and charging two reads there also costs 4q. Either
//! choice helps only when its lifetime changes what other values can
//! fit. Look for an adjacent product and addition landing back at 2q,
//! and prioritize cases where the two product terms together cost more.
use super::*;
use std::cmp::Reverse;
use targets::{intersects, Target};

#[derive(Default)]
pub(super) struct Family {
    aliases: usize,
    rows: Vec<Value>,
}
impl Family {
    pub fn all(&mut self, t: &Trace<'_>, ix: &Index, args: &Args, c: &Options) -> Vec<Target> {
        let mut list = vec![];
        let p = t.p;
        let mut seen = std::collections::BTreeSet::new();
        for (i, copy) in p.ops.iter().enumerate() {
            let v = N + i;
            let source = copy.a;
            let z = p.tiers[source];
            if copy.code != Code::Copy
                || t.tags[v] >> 31 == 0
                || z < c.min_tier
                || z != 2 * p.tiers[v]
            {
                continue;
            }
            let users = &ix.reads[v];
            if users.len() != 2 || users.iter().any(|&u| p.ops[u].code != Code::Mul) {
                continue;
            }
            self.aliases += 1;
            for &u in users {
                let add = t.live[N + u].1 - 1;
                if add >= p.ops.len() || p.ops[add].code != Code::Add || p.tiers[N + add] != z {
                    continue;
                }
                let op = p.ops[add];
                let peer = if op.a == N + u { op.b } else { op.a };
                if p.ops[peer - N].code != Code::Mul
                    || u.max(peer - N) + 1 != add
                    || !seen.insert(add)
                {
                    continue;
                }
                let terms = p.tiers[N + u] + p.tiers[peer];
                let label = (t.tags[N + add] >> 16) as usize;
                let id = (t.tags[source] & 511) as usize;
                let first = ix.rank[i.min(peer - N)];
                let last = ix.rank[add].max(ix.rank[users[1]] + 1);
                let delta = terms as i32 - z as i32;
                self.rows.push(
                    json!({"after":ix.rank[add],"output":label,"owner":add,"addition_tier":z,
                    "input":id,"copy":i,"products":[ix.rank[u],ix.rank[peer-N]],
                    "tiers":[p.tiers[N+u],p.tiers[peer]],"excess":delta}),
                );
                if last - first > c.gap
                    || intersects(first, last, c)
                    || ix.rank[add] < args.from
                    || ix.rank[add] >= args.to
                {
                    continue;
                }
                let labels = users
                    .iter()
                    .map(|&j| (t.tags[N + j] >> 16) as usize)
                    .collect::<Vec<_>>();
                list.push(Target {
                    v: source,
                    first,
                    last,
                    labels,
                    kind: "balance",
                    benefit: delta,
                    near: ix.rank[add],
                    pattern: slab::Pattern::default(),
                    gate: None,
                    anchor: None,
                });
            }
        }
        let order = |s: &Target| (Reverse(s.benefit), s.near);
        if c.shuffle {
            Rng(args.cfg.seed).shuffle(&mut list)
        } else {
            list.sort_by_key(order)
        }
        list.truncate(args.count);
        list
    }
    pub fn data(&self) -> Value {
        let mut counts = std::collections::BTreeMap::new();
        for row in &self.rows {
            *counts.entry(row["excess"].as_i64().unwrap()).or_insert(0) += 1;
        }
        json!({"aliases":self.aliases,"counts":counts,"rows":self.rows})
    }
}
