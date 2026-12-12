//! Independent forward separation of input schedules. The state contains
//! active tiers and the set of outputs that still require their product.
//! No path choices or prices from the backward search are used. In the
//! full-dates mode all 256 read opportunities appear in the timeline.
use super::{Action, Answer, Instance, Map, Reserve, EMPTY, FULL, MAX};
use sutro_pack::forest::{Event, Group, Menus};

/// Every remaining customer needs a read. Find the largest possible
/// credit and earliest possible date for each one. An unchanged date
/// is compulsory whenever the rest exhaust the radius budget.
struct Suffix {
    avail: u64,
    keep: u64,
    credits: [i64; 16],
    first: [usize; 16],
    usual: [usize; 16],
    unit: i64,
}
impl Suffix {
    fn new(e: &[Action], i: usize, k: usize, unit: i64) -> Self {
        let mut s = Suffix {
            avail: 0,
            keep: 0,
            credits: [-MAX; 16],
            first: [0; 16],
            usual: [0; 16],
            unit,
        };
        for j in (i..e.len()).rev() {
            let a = e[j];
            if a.copy() {
                continue;
            }
            s.avail |= 1 << a.local;
            s.first[a.local] = j;
            s.credits[a.local] = s.credits[a.local].max(a.delta);
            if a.dest == k {
                s.keep |= 1 << a.local;
                s.usual[a.local] = j;
            }
        }
        s
    }
    fn bound(&self, rest: u64, left: usize) -> (i64, usize) {
        if rest & !self.avail != 0 {
            return (MAX, 0);
        }
        let forced = (rest & !self.keep).count_ones() as usize;
        if forced > left {
            return (MAX, 0);
        }
        let mut n = 0;
        let mut last = 0;
        let mut requested = rest;
        let mut discount = [0i64; 16];
        let mut dates = [0; 16];
        let mut pay = self.unit * rest.count_ones() as i64;
        while requested != 0 {
            let x = requested.trailing_zeros() as usize;
            requested &= requested - 1;
            last = last.max(self.first[x]);
            if self.keep & (1 << x) != 0 && left < 16 {
                discount[n] = self.credits[x];
                dates[n] = self.usual[x];
                n += 1;
            } else {
                pay -= self.credits[x];
            }
        }
        if n > 0 {
            let m = (left - forced).min(n);
            if m < n {
                dates[..n].sort_unstable();
                last = last.max(dates[n - 1 - m]);
                if m > 0 {
                    discount[..n].sort_unstable();
                }
            }
            pay -= discount[n - m..n].iter().sum::<i64>();
        }
        (pay, last)
    }
}

/// Prepay an extra z-1 units for the first use of every current tier z.
/// All remaining products already include one unit. The cheapest carrier
/// must be consumed first, so the nth active tier pays rent through at
/// least n more events. Some active tier has a descendant at the last
/// required event. Starting from a prepaid tier, transferring to w costs
/// at least w additional units including the new tier's first use.
struct Reach {
    n: usize,
    fees: Vec<[i64; 32]>,
}
impl Reach {
    fn new(e: &[Action], data: &Instance, fees: &Reserve) -> Self {
        let n = e.len();
        let k = data.price.k + 1;
        let mut bill = vec![[0i64; 32]; n * n];
        for last in 0..n {
            for i in (0..=last).rev() {
                let start = if i > 0 { e[i - 1].at } else { 0 };
                let transfer = if i < last && e[i].copy() {
                    (1..=k)
                        .map(|w| w as i64 * fees.unit + bill[(i + 1) * n + last][w])
                        .min()
                        .unwrap()
                } else {
                    MAX
                };
                for z in 1..=k {
                    let rest = if i == last {
                        0
                    } else {
                        transfer.min(bill[(i + 1) * n + last][z])
                    };
                    bill[i * n + last][z] =
                        rest + (data.rents[e[i].at][z] - data.rents[start][z]) * fees.scale;
                }
            }
        }
        Reach { n, fees: bill }
    }
    fn extra(
        &self,
        mut active: u32,
        i: usize,
        last: usize,
        e: &[Action],
        data: &Instance,
        fees: &Reserve,
    ) -> i64 {
        if i + active.count_ones() as usize > e.len() {
            return MAX;
        }
        let path = &self.fees[i * self.n + last];
        let mut add = MAX;
        let mut total = 0;
        let mut until = i;
        let start = if i == 0 { 0 } else { e[i - 1].at };
        while active != 0 {
            let z = active.trailing_zeros() as usize;
            active &= active - 1;
            let rent = (data.rents[e[until].at][z] - data.rents[start][z]) * fees.scale;
            until += 1;
            total += rent + (z as i64 - 1) * fees.unit;
            add = add.min((path[z] - rent).max(0));
        }
        total + add
    }
}

pub(super) fn solve(
    data: &Instance,
    fees: &Reserve,
    r: usize,
    radius: usize,
    limit: usize,
    full: bool,
) -> Answer {
    let k = if r < 256 { r % 16 } else { (r - 256) / 16 };
    let mut list = Vec::<Action>::new();
    let mut earlier = [-MAX; 16];
    for bid in &data.offer[r] {
        let mut a = Action {
            at: bid.time,
            local: bid.local,
            dest: k,
            delta: 0,
        };
        if a.copy() {
            earlier.fill(-MAX);
        } else {
            if bid.change != EMPTY {
                a.dest = bid.change % 16;
                a.delta = fees.charged[bid.change + if r < 256 { 0 } else { 65536 }];
                if radius == 0 || (!full && earlier[a.local] >= a.delta) {
                    continue;
                }
            }
            earlier[a.local] = earlier[a.local].max(a.delta);
        }
        list.push(a);
    }
    let g = Group {
        root: r,
        members: vec![],
        events: list
            .iter()
            .map(|a| Event {
                copy: a.copy(),
                time: a.at,
                port: 0,
                input: 0,
            })
            .collect(),
    };
    let menu = Menus::new(&g, &data.price.prefix, data.price.unit);
    let reach = Reach::new(&list, data, fees);
    let mut front = Map::default();
    let mut next = Map::default();
    let mut cache = std::collections::HashMap::<
        u64,
        (i64, usize),
        std::hash::BuildHasherDefault<super::Mix>,
    >::default();
    let encode = |mask: u32, users: u64| (users << 32) | mask as u64;
    let mut result = Answer {
        events: list.len(),
        ..Answer::default()
    };
    let mut best = (fees.base[r], 0u64);
    let mut start = 0;
    let mut raw = menu.birth[0] as u32;
    while raw != 0 {
        let b = raw & raw.wrapping_neg();
        raw -= b;
        front.insert(encode(b, FULL), (0, 0));
    }
    for (i, &e) in list.iter().enumerate() {
        let mut rent = [0; 32];
        for z in 1..=data.price.k + 1 {
            rent[z] = (data.rents[e.at][z] - data.rents[start][z]) * fees.scale;
        }
        start = e.at;
        next.clear();
        cache.clear();
        let suffix = Suffix::new(&list, i + 1, k, fees.unit);
        let mut emit = |m: u32, users: u64, cost: i64, path: u64| {
            if users & FULL == 0 {
                if m == 0 {
                    best = best.min((cost, path));
                }
                return;
            }
            if m == 0 || m & !(menu.live[i + 1] as u32) != 0 {
                return;
            }
            let (due, last) = *cache
                .entry(users)
                .or_insert_with(|| suffix.bound(users & FULL, radius - ((users >> 16) as usize)));
            if due == MAX || due + cost >= best.0 {
                return;
            }
            let amount = reach.extra(m, i + 1, last, &list, data, fees);
            if due + amount + cost >= best.0 {
                return;
            }
            let item = (cost, path);
            let at = next.entry(encode(m, users)).or_insert(item);
            *at = (*at).min(item);
        };
        for (&state, &(cost, path)) in &front {
            let mask = state as u32;
            let users = state >> 32;
            let mut bill = cost;
            let mut live = mask;
            while live != 0 {
                bill += rent[live.trailing_zeros() as usize];
                live &= live - 1;
            }
            emit(mask, users, bill, path);
            let low = mask & mask.wrapping_neg();
            let price = bill + fees.unit * low.trailing_zeros() as i64;
            let may_retire = menu.expire[i] as u32 & low != 0;
            if e.copy() {
                let mut options = (menu.birth[i + 1] as u32) & !mask;
                while options != 0 {
                    let new = options & options.wrapping_neg();
                    options -= new;
                    emit(mask | new, users, price, path);
                    if may_retire {
                        emit((mask ^ low) | new, users, price, path);
                    }
                }
            } else if users & (1 << e.local) != 0 {
                let extra = u64::from(radius < 16 && e.dest != k);
                if (users >> 16) + extra > radius as u64 {
                    continue;
                }
                let pending = (users ^ (1 << e.local)) + (extra << 16);
                let choices = path | ((e.dest as u64) << (4 * e.local));
                emit(mask, pending, price - e.delta, choices);
                if may_retire {
                    emit(mask ^ low, pending, price - e.delta, choices);
                }
            }
        }
        std::mem::swap(&mut front, &mut next);
        result.peak = result.peak.max(front.len());
        result.total += front.len() as u64;
        if front.len() > limit {
            result.clipped = true;
            break;
        }
        if front.is_empty() {
            break;
        }
    }
    if best.0 < fees.base[r] {
        result.delta = best.0 - fees.base[r];
        for x in 0..16 {
            let d = ((best.1 >> (4 * x)) & 15) as usize;
            if d != k {
                result.edits.push([
                    if r < 256 {
                        16 * (r / 16) + x
                    } else {
                        16 * x + r % 16
                    },
                    k,
                    d,
                ]);
            }
        }
    }
    result
}
