//! Price a whole scalar reduction at once, including private execution slots.
//!
//! Once the births of the remaining terms are known, no earlier choice
//! affects future legal additions. Each product contributes a distinct k,
//! every term can be consumed only once, and two pending terms are always
//! disjoint. A storage price is paid exactly when a term is consumed.
//! The state consequently needs neither k masks nor addresses.
//!
//! Compile the acyclic graph once, then use a shortest path for each new
//! set of prices. Unlike separate interval pricing this never supplies
//! both operands of an addition from different fractional copies of the
//! same term. A carried product and addition also always move together.
pub mod exact;
pub mod motion;
pub mod requests;
use std::collections::HashMap;
use sutro16::{Code, Program};

const NONE: usize = usize::MAX;
const INF: i64 = i64::MAX / 4;

#[derive(Clone, Debug)]
pub struct Event {
    /// Original execution time on the expanded timeline.
    pub time: usize,
    pub product: bool,
    /// Original time, then all private alternatives for this event.
    pub choices: Vec<usize>,
    /// This sum moves in lockstep with the immediately preceding product.
    pub paired: bool,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Interval {
    pub owner: usize,
    pub from: usize,
    pub until: usize,
}

#[derive(Debug)]
struct Step {
    prev: usize,
    next: usize,
    at: usize,
    consumed: [usize; 2],
}

#[derive(Debug)]
pub struct Dot {
    pub events: Vec<Event>,
    pub intervals: Vec<Interval>,
    pub states: usize,
    pub max_depth: usize,
    edges: Vec<Step>,
    sink: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Plan {
    /// Includes the product credits for any shifted input requests.
    pub price: i64,
    pub intervals: Vec<(Interval, usize)>,
}

impl Plan {
    pub fn physical_cost(&self) -> usize {
        self.intervals.iter().map(|&(_, z)| z).sum()
    }
}

impl Dot {
    /// The order of these events is part of the domain. Choices may
    /// only overlap those for the paired product and addition, and
    /// that pair uses consecutive private slots.
    pub fn new(events: Vec<Event>, exit: usize) -> Result<Self, String> {
        Self::spaced(events, exit, 1)
    }
    /// A stride of two reserves a transfer slot between arithmetic events.
    pub fn spaced(events: Vec<Event>, exit: usize, stride: usize) -> Result<Self, String> {
        if !(1..=2).contains(&stride) {
            return Err("unsupported arithmetic spacing".into());
        }
        let mut origin = HashMap::new();
        let mut last = 0;
        for (i, e) in events.iter().enumerate() {
            if e.choices.first() != Some(&e.time) || e.time == 0 || e.time >= exit {
                return Err("invalid original time".into());
            }
            if e.paired
                && (e.product
                    || i == 0
                    || !events[i - 1].product
                    || e.choices.len() != events[i - 1].choices.len()
                    || e.choices
                        .iter()
                        .zip(&events[i - 1].choices)
                        .enumerate()
                        .any(|(j, (&y, &x))| y <= x || (j > 0 && y != x + stride)))
            {
                return Err("inconsistent product and sum pair".into());
            }
            for &t in &e.choices {
                if t == 0
                    || t >= exit
                    || (!e.paired && t <= last)
                    || origin.insert(t, e.time).is_some()
                {
                    return Err("overlapping or invalid dot times".into());
                }
            }
            last = *e.choices.iter().max().unwrap();
        }
        let mut layers = vec![(vec![], 0usize)];
        let mut table = HashMap::<(usize, usize), usize>::new();
        let mut intervals = vec![];
        let mut intern = |from: usize, until: usize| {
            *table.entry((from, until)).or_insert_with(|| {
                let key = intervals.len();
                intervals.push(Interval {
                    owner: origin[&from],
                    from,
                    until,
                });
                key
            })
        };
        let mut edges = vec![];
        let mut states = 1;
        let mut max_depth = 0;
        for (i, e) in events.iter().enumerate() {
            let mut ids = HashMap::new();
            let mut next = vec![];
            for (prev_live, prev) in layers {
                let mut offer = |t: usize, consumed: [usize; 2], mut live: Vec<usize>| {
                    live.push(t);
                    max_depth = max_depth.max(live.len());
                    let to = *ids.entry(live.clone()).or_insert_with(|| {
                        let id = states;
                        states += 1;
                        next.push((live, id));
                        id
                    });
                    edges.push(Step {
                        prev,
                        next: to,
                        at: t,
                        consumed,
                    });
                };
                if !e.product && prev_live.len() < 2 {
                    return Err("addition has fewer than two earlier terms".into());
                }
                for (choice, &t) in e.choices.iter().enumerate() {
                    // The original operations may be separated on the
                    // expanded timeline by slots for other outputs.
                    if e.paired && prev_live.last().copied() != Some(events[i - 1].choices[choice])
                    {
                        continue;
                    }
                    if e.product {
                        offer(t, [NONE, NONE], prev_live.clone());
                    } else {
                        for i in 0..prev_live.len() - 1 {
                            for j in i + 1..prev_live.len() {
                                let mut live = prev_live.clone();
                                let b = live.remove(j);
                                let a = live.remove(i);
                                offer(t, [intern(a, t), intern(b, t)], live);
                            }
                        }
                    }
                }
                // Refuse to certify a truncated graph.
                if states > 2_000_000 || edges.len() > 8_000_000 {
                    return Err("dot schedule graph exceeds the exact pricing budget".into());
                }
            }
            layers = next;
        }
        let sink = states;
        states += 1;
        for (live, prev) in layers {
            if live.len() != 1 {
                return Err("incomplete dot reduction".into());
            }
            edges.push(Step {
                prev,
                next: sink,
                at: exit,
                consumed: [intern(live[0], exit), NONE],
            });
        }
        Ok(Self {
            events,
            edges,
            intervals,
            states,
            sink,
            max_depth,
        })
    }

    pub fn transitions(&self) -> usize {
        self.edges.len()
    }

    /// Prefix rows contain nonnegative rents. Include a final free row
    /// for the first unpriced tier. Credits are charged at multiplication
    /// time only and cancel the two request prices on the input side.
    pub fn price(&self, prefix: &[Vec<i64>], unit: i64, credits: &[i64]) -> Plan {
        debug_assert!(unit > 0 && prefix.len() >= 2);
        let fees = self
            .intervals
            .iter()
            .map(|e| {
                prefix
                    .iter()
                    .enumerate()
                    .skip(1)
                    .map(|(z, r)| (unit * z as i64 + r[e.until] - r[e.from], z))
                    .min()
                    .unwrap()
            })
            .collect::<Vec<_>>();
        self.choose(&fees, credits)
    }
    /// Jointly select event times and reduction edges from the supplied
    /// optimal interval costs. The second value is the tier at birth.
    pub fn choose(&self, fees: &[(i64, usize)], credits: &[i64]) -> Plan {
        assert_eq!(fees.len(), self.intervals.len());
        let mut costs = vec![INF; self.states];
        let mut picked = vec![NONE; self.states];
        costs[0] = 0;
        for (j, e) in self.edges.iter().enumerate() {
            let [a, b] = e.consumed;
            let fee = if a == NONE {
                -credits[e.at]
            } else if b == NONE {
                fees[a].0
            } else {
                fees[a].0 + fees[b].0
            };
            let trial = costs[e.prev] + fee;
            if trial < costs[e.next] {
                costs[e.next] = trial;
                picked[e.next] = j;
            }
        }
        let mut intervals = Vec::with_capacity(self.events.len());
        let mut now = self.sink;
        while now != 0 {
            let edge = &self.edges[picked[now]];
            for &k in &edge.consumed {
                if k != NONE {
                    intervals.push((self.intervals[k], fees[k].1));
                }
            }
            now = edge.prev;
        }
        intervals.sort_unstable_by_key(|r| r.0.owner);
        debug_assert_eq!(intervals.len(), self.events.len());
        Plan {
            price: costs[self.sink],
            intervals,
        }
    }
}

/// Collect private execution times by expanded original time. The
/// caller supplies the same dummy-slot insertion map as the input trees.
pub fn options(
    p: &Program,
    lift: &[usize],
    slots: &[(usize, usize)],
    products: bool,
    carry: bool,
) -> Result<Vec<Vec<usize>>, String> {
    let n = p.ops.len();
    if lift.len() != n + 2
        || lift[n + 1] != n + 1 + slots.len()
        || (carry && (!products || slots.len() % 2 != 0))
    {
        return Err("inconsistent timing scope".into());
    }
    let mut extra = vec![vec![]; lift[n + 1] + 1];
    validate_slots(p, slots, products, carry)?;
    for (i, &(gap, old)) in slots.iter().enumerate() {
        extra[lift[old]].push(gap + i + 1);
    }
    Ok(extra)
}

/// Validate a set of slots in original instruction coordinates. Its actual
/// expansion may also include optional copies and further transfer epochs.
pub fn validate_slots(
    p: &Program,
    slots: &[(usize, usize)],
    products: bool,
    carry: bool,
) -> Result<(), String> {
    let n = p.ops.len();
    if carry && (!products || slots.len() % 2 != 0) {
        return Err("invalid product pair count".into());
    }
    for (i, &(gap, old)) in slots.iter().enumerate() {
        if gap >= n
            || old == 0
            || old > n
            || (i > 0 && slots[i - 1].0 > gap)
            || p.ops[old - 1].code == Code::Copy
            || (!products && p.ops[old - 1].code != Code::Add)
        {
            return Err("invalid gap or timing owner".into());
        }
        if carry
            && (if i % 2 == 0 {
                p.ops[old - 1].code != Code::Mul || slots[i + 1] != (gap, old + 1)
            } else {
                p.ops[old - 1].code != Code::Add
            })
        {
            return Err("illegal paired timing".into());
        }
    }
    Ok(())
}

/// Arithmetic events on the expanded timeline, excluding dummy copies.
pub fn reductions(
    p: &Program,
    live: &[(usize, usize, usize)],
    extra: &[Vec<usize>],
    carry: bool,
) -> Result<Vec<Dot>, String> {
    reductions_spaced(p, live, extra, carry, 1)
}

pub fn reductions_spaced(
    p: &Program,
    live: &[(usize, usize, usize)],
    extra: &[Vec<usize>],
    carry: bool,
    stride: usize,
) -> Result<Vec<Dot>, String> {
    let tags = p.tags()?;
    let mut outputs = vec![vec![]; 256];
    if live.len() != p.tiers.len() || extra.len() != p.ops.len() + 2 {
        return Err("inconsistent event and price domains".into());
    }
    for (i, op) in p.ops.iter().enumerate() {
        let v = i + 512;
        if op.code == Code::Copy {
            if tags[v] >> 31 == 0 {
                return Err("only raw copies supported".into());
            }
            continue;
        }
        if live[v].2 != 1 {
            return Err("partial value is not single use".into());
        }
        let mut choices = vec![i + 1];
        choices.extend_from_slice(&extra[i + 1]);
        let product = op.code == Code::Mul;
        outputs[(tags[v] >> 16) as usize].push(Event {
            time: i + 1,
            product,
            paired: carry && !product && choices.len() > 1,
            choices,
        });
    }
    outputs
        .into_iter()
        .map(|events| {
            if events.len() != 31 || events.iter().filter(|e| e.product).count() != 16 {
                return Err("expected 16 products and 15 additions per output".into());
            }
            Dot::spaced(events, p.ops.len() + 1, stride)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::matching;

    // Choose all event times first, then solve the whole matching over
    // consumption slots with the Hungarian method. No DP states shared.
    fn exhaustive(events: &[Event], prefix: &[Vec<i64>], credits: &[i64], unit: i64) -> i64 {
        let exit = credits.len() - 1;
        let mut best = INF;
        let mut choice = vec![0; events.len()];
        loop {
            let time = events
                .iter()
                .zip(&choice)
                .map(|(e, &j)| e.choices[j])
                .collect::<Vec<_>>();
            let mut pay = Vec::new();
            let mut discount = 0;
            for (i, e) in events.iter().enumerate() {
                if e.product {
                    discount += credits[time[i]];
                } else {
                    pay.extend([time[i]; 2]);
                }
            }
            pay.push(exit);
            let costs = time
                .iter()
                .map(|&a| {
                    pay.iter()
                        .map(|&b| {
                            if b <= a {
                                return matching::INF;
                            }
                            prefix
                                .iter()
                                .enumerate()
                                .skip(1)
                                .map(|(z, r)| (z as i64 * unit + r[b] - r[a]) as i128)
                                .min()
                                .unwrap()
                        })
                        .collect::<Vec<_>>()
                })
                .collect::<Vec<_>>();
            best = best.min(matching::optimal(&costs).unwrap().cost as i64 - discount);
            let mut done = true;
            for i in 0..choice.len() {
                if events[i].paired {
                    choice[i] = choice[i - 1];
                    continue;
                }
                if done {
                    choice[i] = (choice[i] + 1) % events[i].choices.len();
                    done = choice[i] == 0;
                }
            }
            if done {
                break;
            }
        }
        best
    }

    fn e(t: usize, prod: bool, options: &[usize], paired: bool) -> Event {
        Event {
            time: t,
            product: prod,
            choices: std::iter::once(t).chain(options.iter().copied()).collect(),
            paired,
        }
    }
    #[test]
    fn exact_against_fixed_time_assignment() {
        let mut seed = 113045u64;
        let mut draw = |n: usize| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((seed >> 32) as usize) % n
        };
        for _ in 0..725 {
            let mut events = vec![e(2, true, &[3], false)];
            let count = 2 + draw(5);
            let mut products = 1;
            let mut active = 1;
            let mut t = 6;
            while products < count || active > 1 {
                let other = [t + 1];
                if active == 1 || (products < count && draw(3) != 0) {
                    products += 1;
                    active += 1;
                    if draw(5) == 0 {
                        events.push(e(t, true, &[t + 4], false));
                        events.push(e(t + 2, false, &[t + 5], true));
                        active -= 1;
                        t += 8;
                        continue;
                    }
                    events.push(e(
                        t,
                        true,
                        if draw(4) == 0 { &other[..] } else { &[] },
                        false,
                    ));
                } else {
                    active -= 1;
                    events.push(e(
                        t,
                        false,
                        if draw(2) == 0 { &other[..] } else { &[] },
                        false,
                    ));
                }
                t += 4;
            }
            let mut prefix = vec![vec![0; t + 1]; 5];
            for r in &mut prefix[1..4] {
                for j in 1..=t {
                    r[j] = r[j - 1] + draw(7) as i64;
                }
            }
            let credits = (0..=t).map(|_| draw(19) as i64 - 9).collect::<Vec<_>>();
            let unit = 2 + draw(14) as i64;
            let expected = exhaustive(&events, &prefix, &credits, unit);
            let d = Dot::new(events, t).unwrap();
            let plan = d.price(&prefix, unit, &credits);
            assert_eq!(plan.price, expected);
            let mut paid = 0;
            let mut slots = vec![0; t + 1];
            for (event, &(arc, z)) in d.events.iter().zip(&plan.intervals) {
                assert_eq!(arc.owner, event.time);
                assert!(event.choices.contains(&arc.from) && arc.until > arc.from);
                slots[arc.until] += 1;
                if event.product {
                    paid -= credits[arc.from];
                } else {
                    slots[arc.from] -= 2;
                }
                paid += z as i64 * unit + prefix[z][arc.until] - prefix[z][arc.from];
            }
            assert_eq!(paid, plan.price);
            assert_eq!(slots[t], 1);
            assert!(slots[..t].iter().all(|&x| x == 0));
        }
    }

    #[test]
    fn malformed_timing_domains_fail() {
        let a = e(1, true, &[], false);
        let b = e(2, true, &[6], false);
        let c = e(4, false, &[7], true);
        let ok = Dot::new(vec![a.clone(), b.clone(), c], 9);
        assert!(ok.is_ok());
        assert!(Dot::new(vec![a.clone(), b.clone(), e(4, false, &[8], true)], 9).is_err());
        assert!(Dot::new(vec![a.clone(), b.clone(), e(4, false, &[7], false)], 9).is_err());
        assert!(Dot::new(vec![a.clone(), b.clone()], 9).is_err());
        assert!(Dot::new(vec![a.clone(), e(3, false, &[], false), b], 9).is_err());
        assert!(Dot::new(vec![a.clone(), a], 9).is_err());
    }
}
