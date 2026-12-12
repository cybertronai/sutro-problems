//! Match full finite row and column domains by agreement in a 16 by
//! 16 Boolean matrix. Arc consistency is exact on each shared bit, and
//! bounded branching resolves the remaining cycles. The score for any
//! newly shared operand or reduction belongs to a single domain.
use super::{Basis, Tables};
use crate::parity::{
    projection::Targets,
    search::{excess, mix},
    Bits, Counts, Options, Plan, Switch, DIRECT, PROJECTION, RETIRE, UNSEEN,
};
use crate::{Trace, N};
use std::cmp::Reverse;
use std::collections::BTreeSet;

const FRESH: u8 = 1;
const LOAN: u8 = 2;
fn peer(i: usize, j: usize) -> usize {
    (i ^ 16) & 16 | j
}
#[derive(Clone, Copy, Debug, Default)]
struct Value {
    mask: u16,
    gain: i32,
    weight: usize,
    penalty: usize,
    noise: u64,
    flags: u8,
    selected: u64,
}
impl Value {
    fn rank(self) -> (Reverse<i32>, Reverse<usize>, usize, u64) {
        (
            Reverse(self.gain),
            Reverse(self.weight),
            self.penalty,
            self.noise,
        )
    }
}
#[derive(Default)]
struct Domain {
    values: Vec<Value>,
    actions: Vec<Switch>,
    links: Vec<(u16, usize)>,
}
impl Domain {
    fn finish(&mut self, seed: u64) {
        for v in &mut self.values {
            v.weight = self
                .links
                .iter()
                .filter(|(u, _)| (u & v.mask).count_ones() == 1)
                .map(|p| p.1)
                .sum();
            v.noise = mix(seed ^ v.selected.rotate_left(32) ^ v.mask as u64);
        }
        self.values.sort_unstable_by_key(|v| (v.mask, v.rank()));
        self.values.dedup_by_key(|v| v.mask);
        self.values.sort_unstable_by_key(|v| v.rank());
    }
    fn arithmetic(&mut self, list: &[Switch], column: usize, c: Options) {
        let mut basis = Basis::default();
        let mut charged = vec![];
        self.values.push(Value::default());
        let limit = (64 + c.budget.min(32) * 32).min(1024);
        for &s in list {
            if s.x < N || s.first || s.bits.first().is_none_or(|j| j % 16 != column) {
                continue;
            }
            let mask = (0..16).fold(0u16, |m, k| {
                m | (u16::from(s.bits.get(k * 16 + column)) << k)
            });
            if s.impact.is_some() || s.gain != 0 {
                charged.push((s, mask));
            } else if basis.insert(mask) {
                let pick = 1 << self.actions.len();
                self.actions.push(s);
                for i in 0..self.values.len() {
                    let v = self.values[i];
                    self.values.push(Value {
                        mask: v.mask ^ mask,
                        selected: v.selected | pick,
                        ..v
                    });
                }
                if self.values.len() > limit {
                    self.values
                        .sort_unstable_by_key(|v| (v.mask != 0, mix(c.cfg.seed ^ v.mask as u64)));
                    self.values.truncate(limit)
                }
            }
        }
        // At most one nonfree exchange in this column, with no common
        // endpoint among the selected uncharged exchanges.
        let count = self.values.len();
        let seed = c.cfg.seed;
        charged.sort_unstable_by_key(|(s, _)| {
            (
                Reverse(s.gain),
                s.impact.map_or(0, |(a, b, _, _)| b - a),
                mix(s.key() ^ seed),
            )
        });
        for (s, m) in charged.into_iter().take(c.bases.saturating_mul(4).min(32)) {
            let incompatible = self
                .actions
                .iter()
                .enumerate()
                .fold(0u64, |v, (j, &q)| v | (u64::from(q.common(s)) << j));
            let pick = 1 << self.actions.len();
            self.actions.push(s);
            for j in 0..count {
                let p = self.values[j];
                if p.selected & incompatible != 0 {
                    continue;
                }
                self.values.push(Value {
                    mask: p.mask ^ m,
                    gain: s.gain,
                    penalty: s.impact.map_or(0, |(a, b, _, _)| b - a),
                    selected: p.selected | pick,
                    ..Value::default()
                });
            }
        }
    }
}

#[derive(Clone, Copy, Default)]
struct Fixed {
    one: [u16; 32],
    known: [u16; 32],
}
impl Fixed {
    fn mark(&mut self, i: usize, known: u16, one: u16, queue: &mut u32) -> bool {
        if (self.one[i] ^ one) & known & self.known[i] != 0 {
            return false;
        }
        let mut change = known & !self.known[i];
        self.known[i] |= change;
        self.one[i] |= change & one;
        while change != 0 {
            let j = change.trailing_zeros() as usize;
            change &= change - 1;
            let k = peer(i, j);
            let bit = 1 << (i % 16);
            let value = if one & (1 << j) != 0 { bit } else { 0 };
            if self.known[k] & bit != 0 {
                if self.one[k] & bit != value {
                    return false;
                }
            } else {
                self.known[k] |= bit;
                self.one[k] |= value;
                *queue |= 1 << k;
            }
        }
        true
    }
    fn agrees(&self, i: usize, m: u16) -> bool {
        (m ^ self.one[i]) & self.known[i] == 0
    }
}
#[derive(Default)]
struct Envelope {
    count: [usize; 32],
    first: [usize; 32],
    gain: [i32; 32],
    weight: [usize; 32],
    flags: [u8; 32],
}
impl Envelope {
    fn resolve(f: &mut Fixed, domains: &[Domain; 32]) -> Option<Self> {
        let mut q = Self::default();
        let mut queue = u32::MAX;
        while queue != 0 {
            let i = queue.trailing_zeros() as usize;
            queue &= queue - 1;
            let mut size = 0;
            let mut all = u16::MAX;
            let mut any = 0u16;
            let mut first = 0;
            let mut flags = 0;
            for (j, &v) in domains[i].values.iter().enumerate() {
                if !f.agrees(i, v.mask) {
                    continue;
                }
                if size == 0 {
                    first = j
                }
                size += 1;
                flags |= v.flags;
                all &= v.mask;
                any |= v.mask;
            }
            if size == 0 || !f.mark(i, !any | all, all, &mut queue) {
                return None;
            }
            let leader = domains[i].values[first];
            q.first[i] = first;
            q.count[i] = size;
            q.flags[i] = flags;
            q.gain[i] = leader.gain;
            q.weight[i] = leader.weight;
        }
        Some(q)
    }
}

struct Search<'a, 'p> {
    t: &'a Trace<'p>,
    id: usize,
    c: Options,
    tables: &'a Tables,
    domains: [Domain; 32],
    left: usize,
    n: &'a mut Counts,
    seen: BTreeSet<[u16; 16]>,
    plans: Vec<Plan>,
}
impl Search<'_, '_> {
    fn record(&mut self, e: &Envelope, gain: i32, weight: usize) {
        let masks: [u16; 16] = std::array::from_fn(|i| self.domains[i].values[e.first[i]].mask);
        let count = masks.iter().map(|m| m.count_ones()).sum::<u32>();
        if count == 0 || count == 256 {
            return;
        }
        self.n.combinations += 1;
        let mirror = masks.map(|m| !m);
        if !self.seen.insert(masks.min(mirror)) {
            return;
        }
        let mut key = self.c.cfg.seed;
        let mut switches = vec![];
        for (i, d) in self.domains.iter().enumerate() {
            let v = d.values[e.first[i]];
            if v.mask == 0 && v.selected == 0 {
                continue;
            }
            key = mix(key ^ v.noise);
            if i < self.tables.0.len() {
                let table = &self.tables.0[i];
                let r = table.get(v.mask).unwrap();
                let first = i < 16;
                switches.push(Switch {
                    x: table.roots[0],
                    y: table.roots[1],
                    cut: v.mask as usize,
                    first,
                    branch: v.mask != u16::MAX,
                    gain: v.gain,
                    impact: r.loan.map(|a| a.impact()),
                    bits: if first {
                        Bits::raw(i, v.mask)
                    } else {
                        Bits::output(i - 16, v.mask)
                    },
                    ..Default::default()
                });
            } else {
                let mut selected = v.selected;
                while selected != 0 {
                    let j = selected.trailing_zeros() as usize;
                    selected &= selected - 1;
                    switches.push(d.actions[j]);
                }
            }
        }
        if self.c.mask & PROJECTION != 0 {
            key = (weight as u64) << 32 | key & 0xffff_ffff;
        }
        switches.sort_unstable_by_key(|s| Reverse((s.cut, !s.reverse, s.x, s.y)));
        let Some(bad) = excess(self.t, &switches) else {
            return;
        };
        if self.c.mask & super::super::DEFICIT != 0 && bad.is_empty() {
            return;
        }
        self.n.matches += 1;
        self.plans.push(Plan {
            id: self.id,
            partner: None,
            switches,
            changed: count * 2,
            bad,
            gain,
            key,
        });
        self.plans
            .sort_unstable_by_key(|p| (Reverse(p.gain), Reverse(p.key >> 32), p.bad.len(), p.key));
        self.plans.truncate(self.c.cap);
    }
    fn visit(&mut self, mut fixed: Fixed) {
        if self.left == 0 {
            return;
        }
        self.left -= 1;
        self.n.mask_nodes += 1;
        let Some(e) = Envelope::resolve(&mut fixed, &self.domains) else {
            return;
        };
        let flags = e.flags.iter().fold(0, |v, f| v | f);
        let gain = e.gain.into_iter().sum::<i32>();
        let weight = e.weight.into_iter().sum::<usize>();
        let projected = self.c.mask & PROJECTION != 0;
        if self.c.mask & UNSEEN != 0 && flags & FRESH == 0
            || self.c.mask & RETIRE != 0 && flags & LOAN == 0
            || self.c.mask & DIRECT != 0 && gain <= 0
            || gain + self.c.cfg.extra + self.c.slack < 0
        {
            return;
        }
        if self.plans.len() >= self.c.cap {
            let last = self.plans.last().unwrap();
            if gain < last.gain
                || projected && gain == last.gain && weight < (last.key >> 32) as usize
            {
                return;
            }
        }
        let next = (0..32).filter(|&i| e.count[i] > 1).min_by_key(|&i| {
            (
                e.count[i],
                Reverse(e.weight[i]),
                fixed.known[i].count_ones(),
                i,
            )
        });
        let Some(i) = next else {
            if !projected || weight > 0 {
                self.record(&e, gain, weight)
            }
            return;
        };
        for j in e.first[i]..self.domains[i].values.len() {
            let m = self.domains[i].values[j].mask;
            if !fixed.agrees(i, m) {
                continue;
            }
            let mut child = fixed;
            if child.mark(i, u16::MAX, m, &mut 0) {
                self.visit(child)
            }
            if self.left == 0 {
                break;
            }
        }
    }
}

fn objective(domains: &mut [Domain; 32], targets: Targets) {
    for item in targets.0 {
        let [a, b] = item.bits;
        // Opposite-line products at the very same coordinate must
        // flip together. They cannot create a new link.
        if a == b {
            continue;
        }
        let (i, x, y) = if a / 16 == b / 16 {
            (a / 16, a % 16, b % 16)
        } else {
            debug_assert_eq!(a % 16, b % 16);
            (16 + a % 16, a / 16, b / 16)
        };
        domains[i].links.push(((1 << x) | (1 << y), item.weight));
    }
}
impl Tables {
    pub fn match_masks(
        &self,
        t: &Trace<'_>,
        id: usize,
        c: Options,
        list: &[Switch],
        n: &mut Counts,
    ) -> Vec<Plan> {
        let targets = Targets::new(t, id, c);
        if c.mask & PROJECTION != 0 && targets.0.is_empty() {
            return vec![];
        }
        let mut domains: [Domain; 32] = std::array::from_fn(|_| Domain::default());
        objective(&mut domains, targets);
        for (i, d) in domains.iter_mut().enumerate() {
            if i < self.0.len() {
                let table = &self.0[i];
                d.values.push(Value::default());
                for r in table.rows.iter().filter(|r| r.mask != 0) {
                    let flags = (u8::from(table.legacy.reduce(r.mask) != 0) * FRESH)
                        | (u8::from(r.loan.is_some()) * LOAN);
                    d.values.push(Value {
                        mask: r.mask,
                        gain: r.gain,
                        flags,
                        penalty: r.loan.map_or(0, |l| l.last - l.first),
                        ..Value::default()
                    });
                }
                n.branches += d.values.len() - 1;
            } else {
                d.arithmetic(list, i - 16, c);
            }
            d.finish(mix(c.cfg.seed ^ i as u64));
            n.switches += d.values.len() - 1;
        }
        let left = 64 + 8 * c.budget.min(256) * (1 + c.bases.min(4));
        let mut s = Search {
            t,
            id,
            c,
            tables: self,
            domains,
            left,
            n,
            seen: BTreeSet::new(),
            plans: vec![],
        };
        s.visit(Fixed::default());
        if s.left == 0 {
            s.n.mask_limits += 1
        }
        s.plans
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sutro16::Program;
    #[test]
    fn propagation_matches_all_three_by_three_tables() {
        fn count(d: &[Domain; 32], mut fixed: Fixed) -> usize {
            let Some(e) = Envelope::resolve(&mut fixed, d) else {
                return 0;
            };
            let Some(i) = e.count.iter().position(|&n| n > 1) else {
                return 1;
            };
            d[i].values
                .iter()
                .map(|v| {
                    let mut next = fixed;
                    if next.mark(i, u16::MAX, v.mask, &mut 0) {
                        count(d, next)
                    } else {
                        0
                    }
                })
                .sum()
        }
        for seed in 0..96u64 {
            let mut rng = seed;
            let d = std::array::from_fn(|i| {
                let active = i % 16 < 3;
                let mut v = Domain::default();
                rng = mix(rng.wrapping_add(1));
                for j in 0..if active { 8 } else { 1 } {
                    if !active || rng & (1 << j) != 0 {
                        v.values.push(Value {
                            mask: j,
                            ..Default::default()
                        })
                    }
                }
                v
            });
            let expected = (0..512u16)
                .filter(|&m| {
                    (0..6).all(|i| {
                        let line = if i < 3 {
                            (m >> (i * 3)) & 7
                        } else {
                            (0..3).fold(0, |v, k| v | (((m >> (3 * k + i - 3)) & 1) << k))
                        };
                        d[if i < 3 { i } else { i + 13 }]
                            .values
                            .iter()
                            .any(|v| v.mask == line)
                    })
                })
                .count();
            assert_eq!(count(&d, Fixed::default()), expected);
        }
    }

    #[test]
    fn projected_links_separate_into_domain_scores() {
        let p = Program::parse(include_str!("../../../../seeds/best_62036.ir")).unwrap();
        let t = Trace::new(&p).unwrap();
        let mut seed = 1625117u64;
        for id in [1, 39, 86, 257, 280, 513, 619] {
            let c = Options {
                mask: super::super::super::PROJECT,
                width: 10,
                ..Default::default()
            };
            let targets = Targets::new(&t, id, c);
            let mut domains = std::array::from_fn(|_| Domain::default());
            objective(&mut domains, Targets::new(&t, id, c));
            for _ in 0..30 {
                let mut bits = Bits::default();
                for i in 0..16 {
                    seed = mix(seed);
                    bits = bits.xor(Bits::raw(i, seed as u16));
                }
                let mut local = 0;
                for (i, d) in domains.iter_mut().enumerate() {
                    let mask = (0..16).fold(0u16, |v, j| {
                        v | (u16::from(bits.get(if i < 16 { i * 16 + j } else { j * 16 + i - 16 }))
                            << j)
                    });
                    d.values.clear();
                    d.values.push(Value {
                        mask,
                        ..Default::default()
                    });
                    d.finish(seed);
                    local += d.values[0].weight;
                }
                assert_eq!(targets.score(bits), local);
            }
        }
    }
}
