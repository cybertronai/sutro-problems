//! Lower bounds for the competition over the single tier-one address.
//!
//! A local product which is not an output by itself needs an intermediate
//! value. If one operand occupies tier one through the multiply, that
//! intermediate costs at least two. Charge one extra unit to the route
//! that retained the operand. The two operands are different, so only
//! one of them can receive that charge on any multiplication.
//!
//! A second bound prices each use of a tier-one multiplication operand
//! at a premium of one. At most one operand per product can pay this
//! premium. Deducting one per remaining product gives another lower bound.
//! Both relaxations ignore competition over other storage. Choose the
//! stronger one at the root and update it only for the two affected
//! inputs after each multiplication.
mod lock;
use crate::{Config, Fragment, T};

/// Enable tier-one bounds in `Config.mode`. Bit zero remains the paired
/// search's choice of which endpoint to solve first.
pub const RESERVE: usize = 1 << 8;
/// Also price partial sums retained across consecutive multiplications.
/// The premium is then allowed to vary across the input incidence graph.
pub const JOINT_BOUND: usize = 1 << 9;
/// Strengthen the joint bound when tier one cannot be released for
/// the remainder of this solve. Also screen paired transitions against
/// the price of their other endpoint before solving the first.
pub const OCCUPIED: usize = 1 << 26;
pub(crate) const MODES: usize = RESERVE | JOINT_BOUND | OCCUPIED;

/// A bill lower bound at the initial state, including optional timing.
pub fn occupied(f: &Fragment, cfg: Config) -> i32 {
    let updated = f.timed(cfg);
    let f = updated.as_ref().unwrap_or(f);
    let c = Credit::strongest(f, true);
    let extra = if f.frozen.is_none() && f.free[1] == 0 {
        let mut k = f.initial;
        k.tails = f.tails();
        c.locked(f, &k)
    } else {
        0
    };
    // A fixed interior can release tier one. Recoloring may save more
    // than the allowance used to keep the pre-gap beam inexpensive.
    let rebate = f.frozen.as_ref().map_or(0, |g| g.savings_bound());
    f.base + c.total + extra - rebate
}

const STRIDE: usize = 2 * T;
#[derive(Default)]
pub(crate) struct Credit {
    pub(crate) total: i32,
    premium: u32,
    pub(crate) track: bool,
    hard: u32,
    offsets: Vec<usize>,
    costs: Vec<i32>,
}

impl Credit {
    #[inline]
    pub(crate) fn premium(&self, j: usize) -> i32 {
        ((self.premium >> j) & 1) as i32
    }

    #[inline]
    pub(crate) fn take(&self, j: usize, group: u32, remaining: u32, holding: bool) -> i32 {
        self.premium(j)
            - i32::from(self.track && holding)
            - i32::from(self.hard & (1 << j) != 0 && self.hard & group & remaining != 0)
    }
    #[inline]
    pub(crate) fn at(&self, input: usize, n: usize, code: u8) -> i32 {
        if n == 0 {
            0
        } else {
            self.costs[self.offsets[input] + n * STRIDE + code as usize]
        }
    }

    fn new(f: &Fragment, premium: i32, retention: bool) -> Self {
        let mut offsets = Vec::with_capacity(f.raw.len());
        let mut len = STRIDE;
        // After the last use, every code has zero remaining charge.
        // Share that row through a shortcut in the lookup below.
        for r in &f.raw {
            offsets.push(len - STRIDE);
            len += r.jobs.count_ones() as usize * STRIDE;
        }
        let mut costs = vec![0; len];
        let mut total = -(f.products.len() as i32) * premium;
        let mut standalone = 0u32;
        for g in &f.groups {
            if g.jobs.count_ones() == 1 && g.inputs.is_empty() {
                standalone |= g.jobs
            }
        }
        for (i, r) in f.raw.iter().enumerate() {
            let d = r.jobs.count_ones() as usize;
            if d == 0 {
                continue;
            }
            let offset = offsets[i];
            // Products sharing an input may run in any order. If even one
            // can be an output by itself, waive the retention charge for
            // this input. This makes the relaxation conservative.
            let retain = i32::from(retention && r.jobs & standalone == 0);
            let prices = r.prices((2 * premium + retain) as usize, || {
                let mut costs = vec![0; d * STRIDE].into_boxed_slice();
                for n in 1..=d {
                    let base = (n - 1) * STRIDE;
                    let count = if r.exports.is_some() {
                        // Visit states after the copy before the states which
                        // can choose that copy as their next action.
                        STRIDE
                    } else if n == d && !r.reusable() {
                        1
                    } else if r.late && r.out != 0 {
                        STRIDE
                    } else {
                        T
                    };
                    for k in 0..count {
                        let code = if n == d && r.exports.is_none() && !r.reusable() {
                            f.initial.mobile[i]
                        } else {
                            k as u8
                        };
                        let routes = r.options(n, code);
                        let waiting = code >= T as u8;
                        let writes = if waiting && r.exports.is_some() {
                            r.exported(n, code)
                        } else {
                            &[]
                        };
                        if routes.is_empty() && writes.is_empty() {
                            continue;
                        }
                        let m = code % T as u8;
                        let source = if m == 0 {
                            r.permanent(n == d && r.exports.is_none() || waiting)
                        } else {
                            m
                        };
                        let mut best = i32::MAX;
                        for route in writes {
                            best = best.min(route.extra + costs[base + route.next as usize]);
                        }
                        for route in routes {
                            if route.extra >= best {
                                break;
                            }
                            let operand = if route.use_write {
                                route.write
                            } else if route.stage != 0 {
                                route.stage
                            } else {
                                source
                            };
                            let extra = if operand == 1 {
                                premium + retain * i32::from(route.release != 1)
                            } else {
                                0
                            };
                            let future = if n == 1 {
                                0
                            } else {
                                costs[base - STRIDE + route.next as usize]
                            };
                            best = best.min(route.extra + extra + future);
                        }
                        costs[base + code as usize] = best;
                    }
                }
                costs
            });
            let start = offset + STRIDE;
            costs[start..start + prices.len()].copy_from_slice(prices);
            total += costs[offset + d * STRIDE + f.initial.mobile[i] as usize];
        }
        Self {
            total,
            premium: if premium == 0 { 0 } else { f.initial.todo },
            track: false,
            hard: 0,
            offsets,
            costs,
        }
    }
    fn start(&self, f: &Fragment, i: usize) -> i32 {
        self.at(i, f.raw[i].jobs.count_ones() as usize, f.initial.mobile[i])
    }
    fn replace(&mut self, f: &Fragment, i: usize, other: Option<&Self>) {
        let start = self.offsets[i] + STRIDE;
        let end = start + f.raw[i].jobs.count_ones() as usize * STRIDE;
        if let Some(other) = other {
            self.costs[start..end].copy_from_slice(&other.costs[start..end])
        } else {
            self.costs[start..end].fill(0)
        }
    }
    /// Products without an available raw retention credit have to pay
    /// for each unfinished result except the last one per group. Storing
    /// a result at tier two pays now. Storing at tier one blocks the next
    /// product of this group and defers the payment. The one live partial
    /// in tier one, if there is one, represents exactly that obligation.
    fn account(f: &Fragment, higher: u32, charged: u32, raw: i32) -> i32 {
        let mut total = raw - higher.count_ones() as i32;
        for g in &f.groups {
            if g.jobs != 0 {
                total += (g.jobs & !charged).count_ones().saturating_sub(1) as i32;
                total += i32::from(f.initial.parts[g.start] == 1);
            }
        }
        total
    }
    fn joint(f: &Fragment, mut a: Self, mut b: Self) -> Self {
        let premium_only = Self::new(f, 1, false);
        let mut active_a = 0;
        let mut active_b = 0;
        let mut raw_a = 0;
        let mut raw_b = 0;
        let mut increase = [0i32; crate::M];
        for (i, r) in f.raw.iter().enumerate() {
            let x = a.start(f, i);
            let y = b.start(f, i);
            raw_a += x;
            raw_b += y;
            increase[i] = y - x;
            if x == 0 {
                a.replace(f, i, None)
            } else {
                active_a |= r.jobs
            }
            if y == premium_only.start(f, i) {
                b.replace(f, i, Some(&premium_only))
            } else {
                active_b |= r.jobs
            }
        }
        // Buy the premium first where every multiplication uses tier one
        // in a cheapest route. Once an edge pays the premium, its other
        // endpoint can claim the same premium for free. Try that closure
        // as well as both uniform choices.
        let mut chosen = 0;
        let mut paid = 0;
        let mut raw = raw_a;
        loop {
            let prior = chosen;
            for (i, r) in f.raw.iter().enumerate() {
                if chosen & (1 << i) == 0
                    && increase[i] > 0
                    && increase[i] >= (r.jobs & !paid).count_ones() as i32
                {
                    chosen |= 1 << i;
                    paid |= r.jobs;
                    raw += increase[i]
                }
            }
            if prior == chosen {
                break;
            }
        }
        let all = f.initial.todo;
        let mut active = 0;
        for (i, r) in f.raw.iter().enumerate() {
            if chosen & (1 << i) != 0 && b.start(f, i) > premium_only.start(f, i) {
                active |= r.jobs
            }
        }
        // On a premium product a one-unit charge assigned to an
        // unpriced endpoint is covered by the premium itself.
        active |= active_a & !paid;
        a.track = true;
        b.track = true;
        a.total = Self::account(f, 0, active_a, raw_a);
        b.total = Self::account(f, all, active_b, raw_b);
        a.hard = all & !active_a;
        b.hard = all & !active_b;
        let mixed = Self::account(f, paid, active, raw);
        if mixed > a.total.max(b.total) {
            for i in 0..f.raw.len() {
                if chosen & (1 << i) != 0 {
                    a.replace(f, i, Some(&b))
                }
            }
            a.total = mixed;
            a.premium = paid;
            a.hard = all & !active;
            return a;
        }
        if a.total >= b.total {
            a
        } else {
            b
        }
    }
    pub(crate) fn strongest(f: &Fragment, joint: bool) -> Self {
        let a = Self::new(f, 0, true);
        let b = Self::new(f, 1, true);
        if joint {
            return Self::joint(f, a, b);
        }
        if a.total >= b.total {
            a
        } else {
            b
        }
    }
}

/// Extra units above the independent-operand relaxation. The pair gives
/// the retention-only bound followed by the tier-one premium bound.
pub fn bounds(f: &Fragment) -> (i32, i32) {
    (Credit::new(f, 0, true).total, Credit::new(f, 1, true).total)
}

/// Extra units for the combined operand and partial-sum bound.
pub fn joint(f: &Fragment) -> i32 {
    Credit::strongest(f, true).total
}
