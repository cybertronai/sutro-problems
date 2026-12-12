//! An early terminal read can consume the primary alias while the next
//! products wait. Try distributing those products between one or two
//! additional copies. With no added copy, the same move just changes
//! which partial sum holds a cheap slot between those products.
use super::{Body, Code, Config, Engine, Index, Op, Plan, Work, N, W};
pub(super) struct Run<'a, 'b> {
    pub t: &'a Index<'b>,
    pub e: &'a mut Engine,
    pub c: &'a Config,
    pub out: &'a mut Work,
    pub target: &'a mut i32,
}
impl Run<'_, '_> {
    pub fn price(&mut self, g: &Body, plan: Plan, order: &[usize], graph: &[Op]) {
        self.out.tried += 1;
        if let Some(q) = self.e.splice(
            self.t,
            plan,
            *self.target,
            self.c.nodes,
            (g.lo, g.hi, order),
            graph,
        ) {
            *self.target = q.saving + 1;
            self.out.best = Some(q);
        }
    }
    pub fn stages(
        &mut self,
        g: &Body,
        plan: Plan,
        pivot: usize,
        order: &[usize],
        graph: &mut [Op],
    ) {
        let limit = self.c.collapse_stage;
        if limit == 0 {
            return;
        }
        let primary = N + g.entry;
        let row = &g.ready[pivot];
        let at = order.iter().position(|&id| id == row[0]).unwrap();
        let mut uses = [0usize; W];
        let mut originals = [graph[g.entry]; W];
        let mut count = 0;
        for (i, &id) in order[..at].iter().enumerate() {
            let op = graph[id];
            if op.code == Code::Mul && (op.a == primary || op.b == primary) {
                uses[count] = i;
                originals[count] = op;
                count += 1;
            }
        }
        let mut tested = 0;
        let mut list = Vec::with_capacity(W);
        for sweep in 0..count {
            let from = if sweep & 1 == 0 {
                count - 1 - sweep / 2
            } else {
                sweep / 2
            };
            let cut = uses[from];
            // Retire just before the pivot, optionally restoring the
            // cheaper tier at a later product rather than immediately.
            for mode in [1, 2, 0, 3, 4] {
                let copies = mode.min(2);
                if g.hi - g.lo + copies > W {
                    continue;
                }
                let promote = if mode >= 2 {
                    let k = from + mode - 2;
                    if k >= count {
                        continue;
                    }
                    Some(k)
                } else {
                    None
                };
                list.clear();
                list.extend_from_slice(&order[..cut]);
                let mut next = plan;
                next.gap = g.lo + cut;
                next.split = 56 + plan.split % 4;
                if copies > 0 {
                    next.plain = false;
                    next.split += 40;
                    graph[g.hi] = Op {
                        code: Code::Copy,
                        a: primary,
                        b: primary,
                    };
                    list.push(g.hi);
                }
                list.extend_from_slice(row);
                let mut cursor = cut;
                if let Some(k) = promote {
                    let start = uses[k];
                    next.double = Some((N + g.hi, self.t.chain(order[start], 0), true));
                    graph[g.hi + 1] = Op {
                        code: Code::Copy,
                        a: N + g.hi,
                        b: N + g.hi,
                    };
                    list.extend_from_slice(&order[cut..start]);
                    list.push(g.hi + 1);
                    cursor = start;
                }
                list.extend_from_slice(&order[cursor..at]);
                list.extend_from_slice(&order[at + row.len()..]);
                if copies > 0 {
                    for (k, &pos) in uses[..count].iter().enumerate().skip(from) {
                        let slot = N + g.hi + usize::from(promote.is_some_and(|j| j <= k));
                        let op = &mut graph[order[pos]];
                        if op.a == primary {
                            op.a = slot;
                        } else {
                            op.b = slot;
                        }
                    }
                }
                self.price(g, next, &list, graph);
                if copies > 0 {
                    for k in from..count {
                        graph[order[uses[k]]] = originals[k];
                    }
                }
                tested += 1;
                if tested >= limit {
                    return;
                }
            }
        }
    }
}
