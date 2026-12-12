//! Bounded groups of additions can select any still-available
//! exterior inputs from their own group. All other demands use the
//! ordinary mobile inventory. An exterior operand is single-use, so
//! we only store the difference between its original and actual
//! consumption bit. The executed mask supplies the original bit.
//!
//! Bits are indexed by the old position of that operand's consumer
//! and port, relative to the moving order band. The dispersion of a
//! group is at most gap, so no change to a past bit can be pending
//! beyond lag+gap and no future bit is touched past lead+gap.
use super::{sources, Flexibility, Inventory, Op, Options, Trace, N};
use sutro16::Code;

pub(super) const OPEN: usize = 64_000;

#[derive(Clone, Copy)]
struct Variant {
    op: Op,
    mask: u128,
    code: usize,
}
struct Owner {
    id: usize,
    mask: u128,
}
struct Rule {
    initial: u128,
    inputs: Vec<(usize, u128)>,
    owners: Vec<Owner>,
    choices: Vec<Variant>,
}

#[derive(Clone, Copy, Debug)]
pub struct SumGroups {
    /// Old separation of the two outer adds.
    pub min_gap: usize,
    /// Zero disables the selection.
    pub max_gap: usize,
    /// Number of additions per group, including both endpoints.
    pub size: usize,
    /// Maximum groups whose order intervals overlap.
    pub width: usize,
}
impl Default for SumGroups {
    fn default() -> Self {
        Self {
            min_gap: 1,
            max_gap: 0,
            size: 2,
            width: 2,
        }
    }
}
pub(super) struct Groups {
    absolute: bool,
    pub count: usize,
    rules: Vec<Option<Box<Rule>>>,
    pub outputs: [bool; 256],
    limit: usize,
}
impl Groups {
    pub fn new(t: &Trace<'_>, inv: &Inventory, c: Options, f: Flexibility) -> Result<Self, String> {
        let gap = f.group_gap;
        if gap != 0 && f.sum_groups.max_gap != 0 {
            return Err("select either relative or absolute sum groups".into());
        }
        let mut policy = Self {
            rules: vec![],
            absolute: false,
            count: 0,
            outputs: [false; 256],
            limit: f.group_limit,
        };
        if gap == 0 {
            return Ok(policy);
        }
        if gap > 31 || c.lead + c.lag + 2 * gap > 63 {
            return Err("lead + lag + 2 * group-gap must be at most 63".into());
        }
        let mut sums = vec![vec![]; 256];
        for (i, &op) in t.p.ops.iter().enumerate() {
            if op.code == Code::Add {
                sums[(t.tags[N + i] >> 16) as usize].push(i);
            }
        }
        policy.rules.resize_with(t.p.ops.len(), || None);
        for (output, row) in sums.iter().enumerate() {
            let mut first = 0;
            while first < row.len() {
                let mut end = first + 1;
                while end < row.len() && row[end] - row[first] <= gap {
                    end += 1;
                }
                let group = &row[first..end];
                first = end;
                if group.len() < 2
                    || group
                        .iter()
                        .all(|&id| sources(t.p.ops[id]).all(|v| inv.contains(v)))
                {
                    continue;
                }
                policy.insert(t, inv, output, group, |id, consumer, port| {
                    1u128 << (2 * (consumer + gap - id) + port)
                })?;
            }
        }
        Ok(policy)
    }
    fn insert(
        &mut self,
        t: &Trace<'_>,
        inv: &Inventory,
        output: usize,
        group: &[usize],
        seat: impl Fn(usize, usize, usize) -> u128,
    ) -> Result<(), String> {
        self.count += 1;
        self.outputs[output] = true;
        for &id in group {
            let mut owners = vec![];
            let mut inputs = vec![];
            let mut initial = 0;
            for &consumer in group {
                let mut mask = 0;
                for (port, v) in sources(t.p.ops[consumer]).enumerate() {
                    if !inv.contains(v) {
                        let bit = seat(id, consumer, port);
                        inputs.push((v, bit));
                        mask |= bit;
                    }
                }
                if id == consumer {
                    initial = mask;
                }
                owners.push(Owner { id: consumer, mask });
            }
            let mut choices = vec![Variant {
                op: t.p.ops[id],
                mask: initial,
                code: 0,
            }];
            let mut emit = |a: usize, b: usize, mask: u128| {
                if mask != initial {
                    let code = OPEN + choices.len();
                    choices.push(Variant {
                        op: Op {
                            code: Code::Add,
                            a,
                            b,
                        },
                        mask,
                        code,
                    });
                }
            };
            if let Some(mobile) = inv.sample(output) {
                emit(mobile, mobile, 0);
                for &(v, bit) in &inputs {
                    emit(mobile, v, bit);
                }
            }
            for (i, &(x, a)) in inputs.iter().enumerate() {
                for &(y, b) in &inputs[i + 1..] {
                    emit(x, y, a | b);
                }
            }
            if OPEN + choices.len() > super::bridges::OPEN {
                return Err("too many grouped term choices".into());
            }
            self.rules[id] = Some(Box::new(Rule {
                initial,
                inputs,
                owners,
                choices,
            }));
        }

        Ok(())
    }

    /// The bit for each exterior term remains reserved throughout
    /// the allowed positions of the whole group. Several groups
    /// can coexist and a bit can be reused after the last deadline.
    pub fn select(
        &mut self,
        t: &Trace<'_>,
        inv: &Inventory,
        clock: &super::jumps::Clock,
        cfg: Options,
        f: SumGroups,
    ) -> Result<(), String> {
        if f.max_gap == 0 {
            return Ok(());
        }
        if f.min_gap > f.max_gap || !(2..=15).contains(&f.size) || !(1..=64).contains(&f.width) {
            return Err("invalid sum-group distance, size or concurrency".into());
        }
        let n = t.p.ops.len();
        self.absolute = true;
        self.rules.resize_with(n, || None);
        let mut sums = vec![vec![]; 256];
        for i in cfg.lo..cfg.hi.min(n) {
            if t.p.ops[i].code == Code::Add {
                sums[(t.tags[N + i] >> 16) as usize].push(i);
            }
        }
        let mut pairs = vec![];
        for (c, row) in sums.iter().enumerate() {
            for (i, &a) in row.iter().enumerate() {
                for (j, &b) in row.iter().enumerate().skip(i + 1) {
                    if b - a > f.max_gap {
                        break;
                    }
                    if b - a < f.min_gap {
                        continue;
                    }
                    // Admit the two endpoints and up to size-2
                    // intervening additions nearest to the latter.
                    let first = (i + 1).max((j + 2).saturating_sub(f.size));
                    let weight = if cfg.seed == 0 {
                        (b - a) as u64
                    } else {
                        crate::parity::search::mix(cfg.seed ^ ((a as u64) << 32) ^ b as u64)
                    };
                    pairs.push((weight, c, a, first, j));
                }
            }
        }
        pairs.sort_unstable();
        let mut pressure = vec![(0u128, 0usize); n];
        for (_, output, a, first, j) in pairs {
            let mut group = vec![a];
            group.extend_from_slice(&sums[output][first..=j]);
            if group.iter().any(|&id| self.active(id)) {
                continue;
            }
            let mut lo = n;
            let mut hi = 0;
            let mut seats = Vec::new();
            for &id in &group {
                let (l, r) = clock.range(id, cfg);
                lo = lo.min(l);
                hi = hi.max(r);
                for (port, v) in sources(t.p.ops[id]).enumerate() {
                    if !inv.contains(v) {
                        seats.push((id, port));
                    }
                }
            }
            if seats.is_empty() {
                continue;
            }
            let active = &mut pressure[lo..=hi];
            let mut available = u128::MAX;
            if active.iter().any(|&(used, count)| {
                available &= !used;
                count == f.width
            }) || (available.count_ones() as usize) < seats.len()
            {
                continue;
            }
            let mut bits = 0u128;
            let assigned: Vec<_> = seats
                .into_iter()
                .map(|pos| {
                    let bit = available & available.wrapping_neg();
                    available ^= bit;
                    bits |= bit;
                    (pos, bit)
                })
                .collect();
            for (mask, load) in active {
                *mask |= bits;
                *load += 1;
            }
            self.insert(t, inv, output, &group, |_, id, port| {
                assigned.iter().find(|p| p.0 == (id, port)).unwrap().1
            })?;
        }
        Ok(())
    }

    pub fn active(&self, id: usize) -> bool {
        !self.rules.is_empty() && self.rules[id].is_some()
    }
    pub fn offers(
        &self,
        id: usize,
        original: (Op, usize),
        state: u128,
        offset: usize,
        done: impl Fn(usize) -> bool,
    ) -> Choices<'_> {
        let mut out = Choices {
            normal: None,
            variants: &[],
            old: state,
            initial: 0,
            shift: if self.absolute { 0 } else { 2 * offset },
            absolute: self.absolute,
            available: 0,
            required: 0,
            limit: self.limit,
        };
        if !self.active(id) {
            if self.absolute {
                out.normal = Some((original.0, original.1, state));
            } else if state & 3 == 0 {
                out.normal = Some((original.0, original.1, state >> 2));
            }
            return out;
        }
        debug_assert_eq!(original.1, 0);
        let rule = self.rules[id].as_ref().unwrap();
        out.initial = rule.initial;
        out.variants = &rule.choices;
        let mut spent = 0u128;
        let mut remaining = 0;
        for owner in &rule.owners {
            if done(owner.id) {
                spent |= owner.mask;
            } else if owner.id != id {
                remaining += 2;
            }
        }
        let changes = state >> out.shift;
        let mut unspent = 0usize;
        for &(v, bit) in &rule.inputs {
            if (spent ^ changes) & bit == 0 {
                unspent += 1;
                if done(v - N) {
                    out.available |= bit;
                }
            }
        }
        // Every still-unspent exterior operand needs a future seat.
        out.required = unspent.saturating_sub(remaining);
        out
    }
    pub fn restore(
        &self,
        ops: &mut [Op],
        edits: &[[usize; 2]],
        selected: &[usize],
    ) -> Result<usize, String> {
        if self.rules.is_empty() {
            return Ok(0);
        }
        let mut order = (0..ops.len()).collect::<Vec<_>>();
        for &[to, from] in edits {
            order[to] = from;
        }
        let mut count = 0;
        for (&code, &id) in selected.iter().zip(&order) {
            if !(OPEN..super::bridges::OPEN).contains(&code) {
                continue;
            }
            let rule = self.rules[id].as_ref().ok_or("lost group rule")?;
            ops[id] = rule.choices.get(code - OPEN).ok_or("lost group choice")?.op;
            count += 1;
        }
        Ok(count)
    }
}

pub(super) struct Choices<'a> {
    normal: Option<(Op, usize, u128)>,
    variants: &'a [Variant],
    old: u128,
    initial: u128,
    shift: usize,
    absolute: bool,
    available: u128,
    required: usize,
    limit: usize,
}
impl Iterator for Choices<'_> {
    type Item = (Op, usize, u128);
    fn next(&mut self) -> Option<Self::Item> {
        if let Some(v) = self.normal.take() {
            return Some(v);
        }
        while let Some((&v, tail)) = self.variants.split_first() {
            self.variants = tail;
            if v.mask & !self.available != 0 || (v.mask.count_ones() as usize) < self.required {
                continue;
            }
            let next = self.old ^ ((self.initial ^ v.mask) << self.shift);
            if !self.absolute && next & 3 != 0
                || self.limit != 0 && next.count_ones() as usize > self.limit
            {
                continue;
            }
            return Some((v.op, v.code, if self.absolute { next } else { next >> 2 }));
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::super::super::super::super::tests::program;
    use super::super::reorder_with;
    use super::*;
    #[test]
    fn bounded_and_unbounded_group_states_recover_the_same_saving() {
        let p = program();
        let t = Trace::new(&p).unwrap();
        let c = Options {
            lead: 4,
            lag: 4,
            ..Default::default()
        };
        let mut states = Vec::new();
        for group_limit in [1, 2, 0] {
            let f = Flexibility {
                group_gap: 16,
                group_limit,
                ..Default::default()
            };
            let r = reorder_with(&t, [1, 2], c, f).unwrap();
            assert_eq!(r.counts.grouped, 4);
            assert_eq!(r.counts.score, 61998);
            let q = r.assignment.program;
            assert_eq!(q.verify().unwrap(), 61998);
            assert!(sutro16::sha256(&q.emit().unwrap()).starts_with("a33a054beeecf02b"));
            states.push(r.counts.orders);
        }
        assert!(states.windows(2).all(|s| s[0] < s[1]));
        let wide = Flexibility {
            group_gap: 28,
            ..Default::default()
        };
        assert!(reorder_with(&t, [1, 2], c, wide).is_err());
    }
}
