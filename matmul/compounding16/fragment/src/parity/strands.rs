//! Reassign an entire chronological sequence of raw users. A slot
//! names an original lifetime, not a required SSA definition. A last
//! read may exchange its retirement with another live alias of the
//! same tier. Earlier reads may use any alias at its actual price.
//! The two products bearing a given opposite index must either both
//! change line or both keep their old line.
use super::{search::mix, switches::Labels, Bits, Options, Plan, Switch};
use crate::{Trace, N};
use serde_json::{json, Value};
use std::cmp::Reverse;
use sutro16::{Code, Program};
mod matrix;

const NONE: usize = usize::MAX;
const SLOTS: usize = 32;
#[derive(Clone, Copy, Debug)]
struct Choice {
    slot: usize,
    gain: i32,
    exchange: Option<Loan>,
}
#[derive(Clone, Copy, Debug)]
struct Loan {
    slot: usize,
    first: usize,
    last: usize,
    longer: usize,
    shorter: usize,
}
impl Loan {
    fn impact(self) -> (usize, usize, usize, usize) {
        (self.first, self.last, self.longer, self.shorter)
    }
    fn rebate(self) -> i32 {
        self.shorter as i32 - self.longer as i32
    }
}
struct Event {
    at: usize,
    source: usize,
    original: usize,
    side: u32,
    retire: bool,
    birth: usize,
    bit: u16,
    second: bool,
    choices: Vec<Choice>,
}

fn timeline(t: &Trace<'_>, labels: &Labels, roots: [usize; 2], c: Options) -> Option<Vec<Event>> {
    let mut order = vec![];
    for (side, v) in roots.into_iter().enumerate() {
        for &u in &labels.raw[v] {
            for &at in &t.reads[u] {
                order.push((at, u, side));
            }
        }
    }
    order.sort_unstable();
    let mut slots = [NONE; SLOTS];
    slots[..2].copy_from_slice(&roots);
    let mut seen = 0u16;
    let mut events = vec![];
    for (at, source, side) in order {
        let original = slots.iter().position(|&x| x == source)?;
        let retire = t.live[source].1 == at + 1;
        let old = t.p.tiers[source];
        let choices = slots
            .iter()
            .enumerate()
            .filter_map(|(slot, &v)| {
                if v == NONE {
                    return None;
                }
                let gain = old as i32 - t.p.tiers[v] as i32;
                let exchange = if retire && gain != 0 {
                    let last = t.live[v].1;
                    if c.mask & super::RETIRE == 0 || last - at - 1 > c.length {
                        return None;
                    }
                    Some(Loan {
                        slot,
                        first: at + 1,
                        last,
                        longer: old,
                        shorter: t.p.tiers[v],
                    })
                } else {
                    None
                };
                Some(Choice {
                    slot,
                    gain,
                    exchange,
                })
            })
            .collect::<Vec<_>>();
        if retire {
            slots[original] = NONE
        }
        let mut birth = NONE;
        let mut bit = 0;
        if t.p.ops[at].code == Code::Copy {
            birth = slots.iter().position(|&x| x == NONE)?;
            slots[birth] = N + at;
        } else {
            let dot = (t.tags[N + at] >> 16) as usize;
            bit = 1 << if roots[0] < 256 { dot % 16 } else { dot / 16 };
        }
        let second = bit & seen != 0;
        seen |= bit;
        events.push(Event {
            at,
            source,
            original,
            side: side as u32,
            retire,
            birth,
            bit,
            second,
            choices,
        });
    }
    debug_assert_eq!(seen, u16::MAX);
    debug_assert!(slots.iter().all(|&x| x == NONE));
    Some(events)
}

#[derive(Clone, Copy, Debug)]
struct Row {
    labels: u32,
    mask: u16,
    gain: i32,
    path: usize,
    key: u64,
    swap: bool,
    loan: Option<Loan>,
}
impl Row {
    fn pending(self, at: usize) -> Option<Loan> {
        self.loan.filter(|v| v.last > at)
    }
    fn estimate(self, at: usize) -> i32 {
        self.gain + self.pending(at).map_or(0, Loan::rebate)
    }
    fn phase(self, at: usize) -> usize {
        if self.loan.is_none() {
            0
        } else {
            self.pending(at).map_or(1, |v| 2 + v.slot * 32 + v.longer)
        }
    }
    fn take(mut self, e: &Event, c: Choice) -> Option<Self> {
        if let Some(loan) = self.pending(e.at) {
            // Until this later retirement, keep the borrowed alias in
            // its slot. Every use pays its new price.
            if e.retire && (c.slot == loan.slot || e.original == loan.slot) && c.slot != e.original
            {
                return None;
            }
            if c.slot == loan.slot {
                self.gain += loan.rebate();
            }
        }
        if let Some(debt) = c.exchange {
            if self.loan.is_some() {
                return None;
            }
            self.loan = Some(debt);
        }
        let side = (self.labels >> c.slot) & 1;
        if e.bit != 0 {
            let flip = side != e.side;
            if e.second && flip != (self.mask & e.bit != 0) {
                return None;
            }
            if flip {
                self.mask |= e.bit;
            }
        }
        if e.retire {
            let source = (self.labels >> e.original) & 1;
            self.labels &= !((1 << e.original) | (1 << c.slot));
            if c.slot != e.original {
                self.labels |= source << c.slot
            }
        }
        if e.birth != NONE {
            self.labels |= side << e.birth
        }
        self.gain += c.gain;
        Some(self)
    }
}
struct Hop {
    parent: usize,
    index: usize,
    slot: usize,
}
#[derive(Default)]
struct Basis([u16; 16]);
impl Basis {
    fn reduce(&self, mut v: u16) -> u16 {
        while v != 0 {
            let b = self.0[v.trailing_zeros() as usize];
            if b == 0 {
                break;
            }
            v ^= b;
        }
        v
    }
    fn insert(&mut self, v: u16) -> bool {
        let b = self.reduce(v);
        if b == 0 {
            return false;
        }
        self.0[b.trailing_zeros() as usize] = b;
        true
    }
}
struct Table {
    roots: [usize; 2],
    events: Vec<Event>,
    hops: Vec<Hop>,
    rows: Vec<Row>,
    legacy: Basis,
}
impl Table {
    fn build(t: &Trace<'_>, labels: &Labels, c: Options, roots: [usize; 2]) -> Option<Self> {
        let events = timeline(t, labels, roots, c)?;
        let mut hops = vec![];
        let mut rows = vec![Row {
            labels: 2,
            mask: 0,
            gain: 0,
            path: NONE,
            key: 0,
            swap: false,
            loan: None,
        }];
        let cap = c.budget.saturating_mul(16).clamp(64, 2048);
        let mut next = vec![];
        for (index, e) in events.iter().enumerate() {
            next.clear();
            for r in rows.drain(..) {
                for &u in &e.choices {
                    let Some(mut item) = r.take(e, u) else {
                        continue;
                    };
                    if item.estimate(e.at + 1) < -c.slack {
                        continue;
                    }
                    if u.slot != e.original {
                        item.path = hops.len();
                        item.key = mix(r.key ^ c.cfg.seed ^ ((e.at as u64) << 6) ^ u.slot as u64);
                        hops.push(Hop {
                            parent: r.path,
                            index,
                            slot: u.slot,
                        });
                    }
                    next.push(item);
                }
            }
            if next.len() > 1 {
                next.sort_unstable_by_key(|r| {
                    (
                        r.mask,
                        r.labels,
                        r.phase(e.at + 1),
                        Reverse(r.gain),
                        Reverse(r.key),
                    )
                });
                next.dedup_by_key(|r| (r.mask, r.labels, r.phase(e.at + 1)));
                if next.len() > cap {
                    next.select_nth_unstable_by_key(cap, |r| {
                        (Reverse(r.estimate(e.at + 1)), r.mask.count_ones(), r.key)
                    });
                    next.truncate(cap);
                }
            }
            std::mem::swap(&mut rows, &mut next);
        }
        for i in 0..rows.len() {
            let r = rows[i];
            debug_assert_eq!(r.labels, 0);
            rows.push(Row {
                mask: !r.mask,
                swap: true,
                ..r
            });
        }
        rows.sort_unstable_by_key(|r| {
            (
                r.mask,
                Reverse(r.gain),
                r.loan.is_some(),
                Reverse(r.key),
                r.swap,
            )
        });
        rows.dedup_by_key(|r| r.mask);
        Some(Self {
            events,
            roots,
            rows,
            hops,
            legacy: Basis::default(),
        })
    }
    fn get(&self, mask: u16) -> Option<Row> {
        self.rows
            .binary_search_by_key(&mask, |r| r.mask)
            .ok()
            .map(|j| self.rows[j])
    }
    fn add(&self, list: &mut Vec<Switch>, i: usize, first: bool, seed: u64) {
        // We only need a linearly independent subset to expose the
        // mask space. Its span is an outer approximation. Every XOR
        // selected by elimination is looked up in this table again.
        let mut rows = self.rows.iter().filter(|r| r.mask != 0).collect::<Vec<_>>();
        rows.sort_unstable_by_key(|r| {
            (
                Reverse(r.gain),
                r.mask.count_ones(),
                mix(seed ^ r.mask as u64),
            )
        });
        let mut basis = Basis::default();
        for r in rows {
            if !basis.insert(r.mask) {
                continue;
            }
            let bits = if first {
                Bits::raw(i, r.mask)
            } else {
                Bits::output(i, r.mask)
            };
            list.push(Switch {
                x: self.roots[0],
                y: self.roots[1],
                cut: r.mask as usize,
                bits,
                first,
                branch: r.mask != u16::MAX,
                gain: r.gain,
                impact: r.loan.map(Loan::impact),
                ..Default::default()
            });
        }
    }
    fn edit(&self, r: Row, q: &mut Program) -> Result<Value, String> {
        let [a, b] = self.roots;
        let mut current = [NONE; SLOTS];
        current[0] = a;
        current[1] = b;
        if r.swap {
            current.swap(0, 1);
            q.tiers.swap(a, b)
        }
        let mut turns = vec![];
        let mut h = r.path;
        while h != NONE {
            let e = &self.hops[h];
            turns.push((e.index, e.slot));
            h = e.parent;
        }
        let mut rewired = 0;
        let mut retired = 0;
        let mut chosen = 0;
        for (i, e) in self.events.iter().enumerate() {
            let pick = if turns.last().is_some_and(|x| x.0 == i) {
                chosen += 1;
                turns.pop().unwrap().1
            } else {
                e.original
            };
            let v = current[pick];
            if v == NONE {
                return Err("unbound parity source".into());
            }
            if e.source != v {
                let op = &mut q.ops[e.at];
                if op.a == e.source {
                    op.a = v
                } else if op.b == e.source {
                    op.b = v
                } else {
                    return Err("conflicting raw operand".into());
                }
                if op.code == Code::Copy {
                    op.b = op.a
                }
                rewired += 1;
            }
            if e.retire {
                retired += usize::from(pick != e.original);
                current[pick] = current[e.original];
                current[e.original] = NONE;
            }
            if e.birth != NONE {
                current[e.birth] = e.at + N
            }
        }
        let mut info = json!({"inputs":self.roots,"swapped":r.swap,"mask":r.mask,"gain":r.gain,"retirements":retired,"choices":chosen,"rewired":rewired,"novel":self.legacy.reduce(r.mask)!=0});
        if let Some(loan) = r.loan {
            info["interval"] = json!(loan.impact())
        }
        Ok(info)
    }
}

pub(super) struct Tables(Vec<Table>);
impl Tables {
    pub fn new(
        t: &Trace<'_>,
        labels: &Labels,
        id: usize,
        c: Options,
        list: &mut Vec<Switch>,
    ) -> Option<Self> {
        let axis = id / 256;
        let x = id / 16 % 16;
        let y = id % 16;
        let mut tables = Vec::<Table>::new();
        let mut append = |i: usize, first: bool, roots: [usize; 2]| -> Option<()> {
            let mut table = Table::build(t, labels, c, roots)?;
            for s in list.iter() {
                if s.first != first || s.gain != 0 || s.impact.is_some() || s.pick.active() {
                    continue;
                }
                let mask = (0..16).fold(0u16, |v, j| {
                    v | (u16::from(s.bits.get(if first { i * 16 + j } else { j * 16 + i })) << j)
                });
                if mask.count_ones() == s.bits.weight() {
                    table.legacy.insert(mask);
                }
            }
            tables.push(table);
            Some(())
        };
        for i in 0..16 {
            match axis {
                0 => append(i, true, [16 * x + i, 16 * y + i])?,
                1 => append(i, true, [256 + 16 * i + x, 256 + 16 * i + y])?,
                _ => append(i, true, [16 * i + x, 16 * i + y])?,
            }
        }
        if axis == 2 {
            for i in 0..16 {
                append(i, false, [256 + 16 * x + i, 256 + 16 * y + i])?;
            }
        }
        list.retain(|s| axis != 2 && !s.first);
        for (i, tbl) in tables.iter().enumerate() {
            tbl.add(list, i % 16, i < 16, c.cfg.seed);
        }
        Some(Self(tables))
    }
    fn masks(&self, p: &Plan) -> [u16; 32] {
        let mut out = [0u16; 32];
        for s in p.switches.iter().filter(|s| s.x < N) {
            let i = self.0.iter().position(|q| q.roots[0] == s.x).unwrap();
            out[i] ^= s.cut as u16;
        }
        out
    }
    pub fn compatible(&self, t: &Trace<'_>, p: &mut Plan, c: Options) -> bool {
        let mut gain = p
            .switches
            .iter()
            .filter(|s| s.x >= N)
            .map(|s| s.gain)
            .sum::<i32>();
        let mut fresh = false;
        let mut any_loan = false;
        let mut actual = vec![];
        for (i, (table, mask)) in self.0.iter().zip(self.masks(p)).enumerate() {
            if mask != 0 {
                let Some(r) = table.get(mask) else {
                    return false;
                };
                gain += r.gain;
                fresh |= table.legacy.reduce(mask) != 0;
                if c.mask & super::RETIRE != 0 {
                    any_loan |= r.loan.is_some();
                    let bits = if i < 16 {
                        Bits::raw(i, mask)
                    } else {
                        Bits::output(i - 16, mask)
                    };
                    actual.push(Switch {
                        x: table.roots[0],
                        y: table.roots[1],
                        cut: mask as usize,
                        first: i < 16,
                        branch: mask != u16::MAX,
                        gain: r.gain,
                        impact: r.loan.map(Loan::impact),
                        bits,
                        ..Default::default()
                    });
                }
            }
        }
        if c.mask & super::RETIRE != 0 {
            if !any_loan {
                return false;
            }
            p.switches.retain(|s| s.x >= N);
            p.switches.extend(actual);
            let Some(bad) = super::search::excess(t, &p.switches) else {
                return false;
            };
            p.bad = bad;
        }
        p.gain = gain;
        (c.mask & super::UNSEEN == 0 || fresh) && gain + c.slack + c.cfg.extra >= 0
    }
    pub fn edit(&self, p: &Plan, q: &mut Program) -> Result<Vec<Value>, String> {
        let mut edits = vec![];
        for (table, mask) in self.0.iter().zip(self.masks(p)) {
            if mask != 0 {
                edits.push(table.edit(
                    table.get(mask).ok_or("missing chronological source plan")?,
                    q,
                )?);
            }
        }
        Ok(edits)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn chronological_routes_preserve_labels_and_predict_pressure() {
        let p = Program::parse(include_str!("../../../seeds/best_62036.ir")).unwrap();
        let t = Trace::new(&p).unwrap();
        let labels = Labels::new(&t, super::super::BRANCH);
        let mut tested = 0;
        let mut crossed = 0;
        for i in 0..52 {
            let roots = match i % 3 {
                0 => [i * 3, i * 3 + 16],
                1 => [256 + 4 * i, 257 + 4 * i],
                _ => [256 + 4 * i, 272 + 4 * i],
            };
            let c = Options {
                mask: super::super::RETIRE,
                length: 300,
                slack: 2,
                ..Default::default()
            };
            let table = Table::build(&t, &labels, c, roots).unwrap();
            for row in table.rows.iter().take(6) {
                tested += 1;
                let mut q = p.clone();
                table.edit(*row, &mut q).unwrap();
                assert_eq!(q.score() as i32 + row.gain, p.score() as i32);
                // Trace just these copies. Reductions have not yet
                // received the corresponding changes on the other side.
                let mut side = vec![NONE; p.tiers.len()];
                side[roots[0]] = 0;
                side[roots[1]] = 1;
                for e in &table.events {
                    let before = p.ops[e.at];
                    let op = q.ops[e.at];
                    let id = if before.a == e.source { op.a } else { op.b };
                    let s = side[id];
                    assert!(s < 2);
                    if op.code == Code::Copy {
                        assert_eq!(op.a, op.b);
                        side[e.at + N] = s;
                    } else {
                        assert_eq!(s != e.side as usize, row.mask & e.bit != 0);
                    }
                }
                // Compare exact occupancy events with the predicted
                // single exchanged interval, including root relabeling.
                let mut events = std::collections::BTreeMap::new();
                let mut change = |z, s, e, a: i32| {
                    *events.entry((z, s)).or_insert(0) += a;
                    *events.entry((z, e)).or_insert(0) -= a;
                };
                for (id, (s, e, w)) in q.lives().into_iter().enumerate() {
                    let (u, v, _) = t.live[id];
                    assert!(w > 0);
                    if s != u || e != v || p.tiers[id] != q.tiers[id] {
                        change(p.tiers[id], u, v, -1);
                        change(q.tiers[id], s, e, 1);
                    }
                }
                if let Some(loan) = row.loan {
                    crossed += 1;
                    let (l, r, a, b) = loan.impact();
                    change(a, l, r, -1);
                    change(b, l, r, 1);
                }
                assert!(events.values().all(|&x| x == 0));
            }
        }
        assert!(tested >= 100 && crossed > 0);
    }
}
