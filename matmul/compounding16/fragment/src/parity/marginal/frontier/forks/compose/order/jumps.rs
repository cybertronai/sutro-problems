//! Additional legal positions for a sparse set of operations.
//!
//! Each operation owns one bit from its first legal position to
//! its last. The bit can be reused after that deadline. Long moves
//! have no distance cutoff, only the number of overlapping lifetimes
//! matters. Outside the lifetime, membership of the executed set is
//! already known. At the deadline the operation is either done or is
//! the only valid choice for the current position.
use super::{groups::Groups, permitted, Options, Trace, N};
use crate::parity::search::mix;
use std::collections::BTreeMap;
use sutro16::Code;

/// Explicit links and optional feature-based position generation.
/// Each pair is [new position, old operation], in the collapsed order.
/// A link adds a choice and never forces the operation to move.
#[derive(Clone, Copy, Debug, Default)]
pub struct Links<'a> {
    pub extra: &'a [[usize; 2]],
    pub policy: Policy,
}

/// Generate nonoverlapping pairs of short blocks. Every operation in
/// either block can occupy a position in the other. Bit 64 also
/// admits all intermediate positions. Alternatively, select
/// individual operations by class and extend their position ranges.
#[derive(Clone, Copy, Debug)]
pub struct Policy {
    /// 1 shared raw operand, 2 common raw label, 4 same output,
    /// 8 raw loads with the same label, 16 load and product,
    /// 32 same inner index, 64 enable intermediate positions.
    /// Independent ranges use 128 copies, 256 products, 512 adds.
    /// Add 1024 for advances only, or 2048 for delays only.
    /// Feature filters use 4096 delayed sums, 8192 round boundaries,
    /// 16384 shared aliases, 32768 all paired products. Add 65536
    /// to generate positions separately in each selected band.
    /// For meetings, 131072 tier 3, 262144 tier 4 or 524288 higher.
    /// Add 1048576 to move the later opposite load too, 2097152 for
    /// the entire span, 4194304 to admit higher opposite tiers.
    pub mask: usize,
    pub min_gap: usize,
    pub max_gap: usize,
    pub width: usize,
    pub pad: usize,
    /// Maximum number of paired blocks. Zero selects all disjoint ones.
    pub limit: usize,
}
impl Default for Policy {
    fn default() -> Self {
        Self {
            mask: 0,
            min_gap: 16,
            max_gap: 160,
            width: 2,
            pad: 0,
            limit: 80,
        }
    }
}
impl Policy {
    /// Greedily select a bounded number of overlapping ranges.
    /// Only position generation is heuristic. The solver minimizes
    /// the bill over all feasible orders using the generated ranges.
    fn ranges(self, t: &Trace<'_>, cfg: Options, out: &mut Vec<[usize; 2]>) -> Result<(), String> {
        if self.mask & 127 != 0
            || self.mask > 65535
            || self.mask & (896 | 61440) == 0
            || self.mask & 3072 == 3072
            || self.width == 0
            || self.width > 64
            || self.min_gap > self.max_gap
            || self.pad != 0
        {
            return Err("invalid extended placement ranges".into());
        }
        let stop = cfg.hi.min(t.p.ops.len());
        let selection = (self.mask & 61440 != 0).then(|| {
            let gap = self
                .max_gap
                .saturating_add(cfg.lead)
                .saturating_add(cfg.lag);
            super::features::Selection::new(t, cfg.lo, stop, self.mask, gap)
        });
        let mut ids: Vec<_> = (cfg.lo..stop)
            .filter(|&i| {
                let bit = match t.p.ops[i].code {
                    Code::Copy => 128,
                    Code::Mul => 256,
                    Code::Add => 512,
                };
                (self.mask & 896 == 0 || self.mask & bit != 0)
                    && selection.as_ref().is_none_or(|s| s.priority[i] != 0)
            })
            .collect();
        if cfg.seed != 0 {
            ids.sort_unstable_by_key(|&i| mix(cfg.seed ^ i as u64));
        }
        if let Some(s) = selection {
            ids.sort_by_key(|&i| std::cmp::Reverse(s.priority[i]));
        }
        let mut load = vec![0usize; stop];
        let mut count = 0;
        for id in ids {
            if self.limit != 0 && count >= self.limit {
                break;
            }
            let a = if self.mask & 2048 == 0 {
                id.saturating_sub(self.max_gap).max(cfg.lo)
            } else {
                id
            };
            let b = if self.mask & 1024 == 0 {
                id.saturating_add(self.max_gap).min(stop - 1)
            } else {
                id
            };
            if (id - a).max(b - id) < self.min_gap || load[a..=b].contains(&self.width) {
                continue;
            }
            for (i, u) in load[a..=b].iter_mut().enumerate() {
                *u += 1;
                let at = a + i;
                if at.abs_diff(id) >= self.min_gap {
                    out.push([at, id]);
                }
            }
            count += 1;
        }
        Ok(())
    }

    fn generate(
        self,
        t: &Trace<'_>,
        cfg: Options,
        out: &mut Vec<[usize; 2]>,
    ) -> Result<(), String> {
        if self.mask == 0 {
            return Ok(());
        }
        if self.mask >= super::meeting::TIER3 {
            return super::meeting::links(t, cfg, self, out);
        }
        if self.mask >= 128 {
            return self.ranges(t, cfg, out);
        }
        if self.mask > 127
            || self.mask == 64
            || self.min_gap > self.max_gap
            || self.width == 0
            || self.width > 31
            || self.pad >= self.width
        {
            return Err("invalid sparse placement settings".into());
        }
        let mut classes = BTreeMap::<(usize, usize), Vec<(usize, bool)>>::new();
        let mut pairs = Vec::new();
        let stop = cfg.hi.min(t.p.ops.len());
        for i in cfg.lo..stop {
            let op = t.p.ops[i];
            let product = op.code == Code::Mul;
            let mut visit = |family: usize, key: usize| {
                if self.mask & family == 0 {
                    return;
                }
                let row = classes.entry((family, key)).or_default();
                for &(j, prev) in row.iter().rev() {
                    let d = i - j;
                    if d > self.max_gap {
                        break;
                    }
                    if d >= self.min_gap.max(self.width) && (family != 16 || product != prev) {
                        pairs.push([j, i]);
                    }
                }
                row.push((i, product));
            };
            let tag = |v: usize| t.tags[v] as usize;
            if product {
                for v in [op.a, op.b] {
                    visit(1, v);
                    visit(2, tag(v));
                    visit(16, tag(v));
                }
                visit(4, tag(N + i) >> 16);
                visit(32, tag(N + i) & 65535);
            } else if op.code == Code::Copy && t.tags[N + i] >> 31 != 0 {
                visit(8, tag(N + i));
                visit(16, tag(N + i));
            }
        }
        pairs.sort_unstable();
        pairs.dedup();
        if cfg.seed != 0 {
            pairs.sort_unstable_by_key(|&[a, b]| mix(cfg.seed ^ (a as u64) << 32 ^ b as u64));
        }
        let mut used = vec![false; stop];
        let mut count = 0;
        for [a, b] in pairs {
            if self.limit != 0 && count >= self.limit {
                break;
            }
            if a < cfg.lo + self.pad {
                continue;
            }
            let a = a - self.pad;
            let b = b - self.pad;
            let end = b + self.width;
            if end > stop || used[a..end].iter().any(|&v| v) {
                continue;
            }
            used[a..end].fill(true);
            count += 1;
            for (here, there) in [(a, b), (b, a)] {
                let target = if self.mask & 64 != 0 {
                    a..end
                } else {
                    there..there + self.width
                };
                for id in here..here + self.width {
                    for at in target.clone() {
                        out.push([at, id]);
                    }
                }
            }
        }
        Ok(())
    }
}

#[derive(Clone, Copy)]
struct Span {
    start: usize,
    end: usize,
    bit: u64,
    category: usize,
}
#[derive(Clone)]
struct Step {
    allowed: u64,
    expire: u64,
    extra: u64,
    ids: [u16; 64],
}
pub(super) struct Clock {
    dense: Vec<u64>,
    lag: usize,
    steps: Vec<Step>,
    span: Vec<Span>,
    pub peak: usize,
    pub links: Vec<[usize; 2]>,
}
impl Clock {
    pub fn range(&self, id: usize, c: Options) -> (usize, usize) {
        if self.sparse() {
            let s = self.span[id];
            (s.start, s.end)
        } else {
            (
                id.saturating_sub(c.lead),
                (id + c.lag).min(self.dense.len() - 1),
            )
        }
    }
    pub fn new(
        t: &Trace<'_>,
        cfg: Options,
        bands: &[[usize; 2]],
        links: Links<'_>,
        groups: &Groups,
    ) -> Result<Self, String> {
        let n = t.p.ops.len();
        let dense = permitted(n, cfg, bands)?;
        let mut all = links.extra.to_vec();
        if links.policy.mask & 65536 != 0 {
            let mut p = links.policy;
            p.mask &= !65536;
            for &[a, b] in bands {
                let c = Options {
                    lo: a.max(cfg.lo),
                    hi: b.min(cfg.hi),
                    ..cfg
                };
                if c.lo < c.hi {
                    p.generate(t, c, &mut all)?;
                }
            }
        } else {
            links.policy.generate(t, cfg, &mut all)?;
        }
        if !links.extra.is_empty() && links.extra.iter().any(|&[at, id]| at >= n || id >= n) {
            return Err("sparse link outside collapsed order".into());
        }
        let far =
            |at: usize, id: usize| groups.active(id) && (at > id + cfg.lag || id > at + cfg.lead);
        if links.extra.iter().any(|&[at, id]| far(at, id)) {
            return Err("a grouped add cannot move past its ordinary displacement".into());
        }
        all.retain(|&[at, id]| !far(at, id));
        let mut c = Self {
            dense,
            lag: cfg.lag,
            steps: vec![],
            span: vec![],
            peak: 0,
            links: vec![],
        };
        if all.is_empty() {
            return Ok(c);
        }
        if n > u16::MAX as usize {
            return Err("sparse order needs fewer than 65536 operations".into());
        }
        all.sort_unstable();
        all.dedup();
        for [at, id] in all {
            if !c.ordinary(at, id) {
                c.links.push([at, id]);
            }
        }
        if c.links.is_empty() {
            return Ok(c);
        }
        c.span = (0..n)
            .map(|id| Span {
                start: id,
                end: id,
                bit: 0,
                category: match t.p.ops[id].code {
                    Code::Copy => 1024,
                    Code::Mul => 2048,
                    Code::Add => 4096,
                },
            })
            .collect();
        c.steps = vec![
            Step {
                allowed: 0,
                expire: 0,
                extra: 0,
                ids: [0; 64]
            };
            n
        ];
        let mut options = vec![vec![]; n];
        for (at, row) in options.iter_mut().enumerate() {
            let mut q = c.dense[at];
            while q != 0 {
                let offset = q.trailing_zeros() as usize;
                q &= q - 1;
                row.push(at + offset - cfg.lag);
            }
        }
        for &[at, id] in &c.links {
            options[at].push(id);
        }
        for (at, row) in options.iter().enumerate() {
            for &id in row {
                let s = &mut c.span[id];
                s.start = s.start.min(at);
                s.end = s.end.max(at);
            }
        }
        let mut occupied = 0u64;
        for (at, row) in options.iter().enumerate() {
            for &id in row {
                let s = &mut c.span[id];
                if s.start == at {
                    if occupied == u64::MAX {
                        return Err(
                            "sparse order exceeds 64 overlapping operation intervals".into()
                        );
                    }
                    s.bit = 1 << occupied.trailing_ones();
                    occupied |= s.bit;
                    c.steps[s.end].expire |= s.bit;
                }
                let slot = s.bit.trailing_zeros() as usize;
                let bit = s.bit;
                let jump = !c.ordinary(at, id);
                let entry = &mut c.steps[at];
                entry.allowed |= bit;
                if jump {
                    entry.extra |= bit;
                }
                entry.ids[slot] = id as u16;
            }
            c.peak = c.peak.max(occupied.count_ones() as usize);
            occupied &= !c.steps[at].expire;
        }
        Ok(c)
    }
    fn ordinary(&self, at: usize, id: usize) -> bool {
        id + self.lag >= at
            && id + self.lag - at < 64
            && self.dense[at] & (1 << (id + self.lag - at)) != 0
    }
    pub fn initial(&self) -> u64 {
        if self.steps.is_empty() {
            (1 << self.lag) - 1
        } else {
            0
        }
    }
    pub fn identity(&self, at: usize) -> usize {
        if self.steps.is_empty() {
            self.lag
        } else {
            self.span[at].bit.trailing_zeros() as usize
        }
    }
    pub fn sparse(&self) -> bool {
        !self.steps.is_empty()
    }
    pub fn category(&self, at: usize, id: usize) -> usize {
        if self.sparse() && self.steps[at].extra & self.span[id].bit != 0 {
            self.span[id].category
        } else {
            0
        }
    }
    pub fn allowed(&self, at: usize) -> u64 {
        self.steps[at].allowed
    }
    pub fn candidates(&self, at: usize, bits: u64) -> u64 {
        if self.steps.is_empty() {
            let all = self.dense[at];
            if bits & 1 == 0 {
                all & 1
            } else {
                all & !bits
            }
        } else {
            let s = &self.steps[at];
            let due = s.expire & !bits;
            if due == 0 {
                s.allowed & !bits
            } else if due.is_power_of_two() {
                due
            } else {
                0
            }
        }
    }
    pub fn done(&self, at: usize, bits: u64, op: usize) -> bool {
        if self.steps.is_empty() {
            return super::done(bits, at, self.lag, op);
        }
        self.span
            .get(op)
            .is_some_and(|s| at > s.end || at >= s.start && bits & s.bit != 0)
    }
    pub fn id(&self, at: usize, slot: usize) -> usize {
        if self.steps.is_empty() {
            at + slot - self.lag
        } else {
            self.steps[at].ids[slot] as usize
        }
    }
    pub fn next(&self, at: usize, marked: u64) -> u64 {
        if self.steps.is_empty() {
            marked >> 1
        } else {
            marked & !self.steps[at].expire
        }
    }
    pub fn jumped(&self, at: usize, id: usize) -> bool {
        !self.ordinary(at, id)
    }
}

#[cfg(test)]
mod tests {
    use super::super::super::super::super::tests::program;
    use super::super::{Inventory, T};
    use super::*;
    #[test]
    fn deadlines_clear_before_the_same_bit_can_be_reassigned() {
        let p = program();
        let t = Trace::new(&p).unwrap();
        let cfg = Options {
            lead: 0,
            lag: 0,
            ..Default::default()
        };
        let groups = Groups::new(
            &t,
            &Inventory::new(&t, &[false; T], false),
            cfg,
            Default::default(),
        )
        .unwrap();
        let links = Links {
            extra: &[[0, 140], [140, 0], [150, 260], [260, 150]],
            ..Default::default()
        };
        let c = Clock::new(&t, cfg, &[], links, &groups).unwrap();
        assert_eq!(c.peak, 3);
        let mut bits = c.initial();
        for at in 0..280 {
            let id = match at {
                0 => 140,
                140 => 0,
                150 => 260,
                260 => 150,
                _ => at,
            };
            assert!(c.candidates(at, bits) & c.span[id].bit != 0);
            assert!(!c.done(at, bits, id));
            if (1..=140).contains(&at) {
                assert!(!c.done(at, bits, 0));
                assert!(c.done(at, bits, 140));
            }
            bits = c.next(at, bits | c.span[id].bit);
        }
        assert_eq!(bits, 0);
        let extra: Vec<_> = (0..65).map(|id| [90, id]).collect();
        assert!(Clock::new(
            &t,
            cfg,
            &[],
            Links {
                extra: &extra,
                ..Default::default()
            },
            &groups
        )
        .is_err());
    }
}
