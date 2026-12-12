//! Schedule all additions for an output with fixed product positions.
//!
//! Our state just before each new product contains one or two surviving
//! partial sums. The product raises the live count to at most three. Within
//! the gap to the next product we minimize over zero, one or two merges at
//! arbitrary cuts, including several merges immediately after one event.
//!
//! Let h be the last cut where every initial slot can be held, and d the
//! earliest cut from which the desired result can be held to the gap end.
//! One merge works if d <= h. For two merges choose a surviving operand s.
//! If d <= h, both can run at any cut in [d, h] with room for s and an
//! intermediate k. Otherwise s and k have to span [h, d]. Their feasibility
//! follows from range OR or AND on two occupancy bitsets. This removes the
//! need to enumerate all pairs of merge positions within a long gap.
use std::cmp::{max, min};

pub const K: usize = 32;
pub const INF: i32 = 1_000_000;
pub type Slots = [i8; K];
type Cut = u16;
const NONE: usize = usize::MAX;

#[derive(Clone, Copy, Debug, Default)]
pub struct Counters {
    pub calls: u64,
    pub states: u64,
    pub transitions: u64,
    pub compressed: u64,
    pub gaps: u64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Move {
    pub at: Cut,
    /// Tier that survives the first merge. Zero means the two available
    /// operands are both used by this addition.
    pub survivor: u8,
    pub dest: u8,
}
#[derive(Clone, Copy, Debug, Default)]
pub struct Step {
    pub at: Cut,
    pub tier: u8,
    pub first: Move,
    pub second: Move,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Event {
    pub at: usize,
    /// Both are zero for a product, positive for the two consumed tiers.
    pub left: u8,
    pub right: u8,
    pub tier: u8,
}
#[derive(Clone, Debug)]
pub struct Plan {
    pub cost: i32,
    pub events: Vec<Event>,
}
#[derive(Clone, Copy, Debug)]
pub struct Claim {
    pub start: usize,
    pub end: usize,
    pub tier: usize,
    pub amount: i8,
}
fn commit(out: &mut Vec<Claim>, start: usize, end: usize, level: &Slots) {
    if start == end {
        return;
    }
    for (k, &amount) in level.iter().enumerate().skip(1) {
        if amount > 0 {
            out.push(Claim {
                start,
                end,
                tier: k,
                amount,
            });
        }
    }
}
impl Plan {
    /// Conservative peak occupancy for each individual cut. This permits
    /// several independent plans to insert additions in the same gap.
    pub fn claims(&self, end: usize) -> Vec<Claim> {
        let mut out = Vec::with_capacity(96);
        let mut live = [0i8; K];
        let mut peak = [0i8; K];
        let mut prev = 0;
        for e in &self.events {
            let at = e.at;
            if at != prev {
                if prev > 0 {
                    commit(&mut out, prev, prev + 1, &peak);
                }
                commit(&mut out, prev + 1, at, &live);
                peak = live;
                prev = at;
            }
            if e.left > 0 {
                live[e.left as usize] -= 1;
                live[e.right as usize] -= 1;
            }
            live[e.tier as usize] += 1;
            peak[e.tier as usize] = max(peak[e.tier as usize], live[e.tier as usize]);
        }
        commit(&mut out, prev, prev + 1, &peak);
        commit(&mut out, prev + 1, end, &live);
        out
    }
}

#[derive(Clone, Copy, Debug)]
struct Back {
    cost: i32,
    prior: u16,
    action: Step,
}
impl Back {
    const EMPTY: Self = Self {
        cost: INF,
        prior: 0,
        action: Step {
            at: 0,
            tier: 0,
            first: Move {
                at: 0,
                survivor: 0,
                dest: 0,
            },
            second: Move {
                at: 0,
                survivor: 0,
                dest: 0,
            },
        },
    };
}
#[derive(Clone, Copy)]
struct Entry {
    state: usize,
    choice: Back,
}
fn pair(a: usize, b: usize) -> usize {
    max(a, b) * K + min(a, b)
}

#[derive(Default, Clone, Copy)]
struct Interval {
    one: u32,
    two: u32,
}
impl Interval {
    fn cheapest(self, s: usize) -> usize {
        ((self.one & !(1 << s)) | self.two).trailing_zeros() as usize
    }
}

struct Gap {
    low: Cut,
    high: Cut,
    top: usize,
    front: [[Cut; 3]; K],
    back: [[Cut; 2]; K],
    terminal: Vec<usize>,
    masks: Vec<Interval>,
}
impl Gap {
    fn new(room: &[Slots], x: usize, b: usize, top: usize) -> Self {
        let last = (b - 1) as Cut;
        let mut front = [[last; 3]; K];
        let mut back = [[x as Cut; 2]; K];
        let mut masks = Vec::with_capacity(b - x);
        for (off, slots) in room[x..b].iter().enumerate() {
            let t = (x + off) as Cut;
            let mut occ = Interval::default();
            for k in 1..=top {
                let free = slots[k];
                if free >= 1 {
                    occ.one |= 1 << k;
                } else {
                    front[k][0] = min(front[k][0], t - 1);
                    back[k][0] = t + 1;
                }
                if free >= 2 {
                    occ.two |= 1 << k;
                } else {
                    front[k][1] = min(front[k][1], t - 1);
                    back[k][1] = t + 1;
                }
                if free < 3 {
                    front[k][2] = min(front[k][2], t - 1);
                }
            }
            masks.push(occ);
        }
        let terminal = (1..=top).filter(|&k| back[k][0] <= last).collect();
        Self {
            low: x as Cut,
            high: last,
            top,
            front,
            back,
            terminal,
            masks,
        }
    }
    fn available(&self, h: Cut, d: Cut) -> Interval {
        let lo = (min(h, d) - self.low) as usize;
        let hi = (max(h, d) - self.low) as usize;
        let mut mask = self.masks[lo];
        if d <= h {
            for m in &self.masks[lo + 1..hi + 1] {
                mask.one |= m.one;
                mask.two |= m.two;
            }
        } else {
            for m in &self.masks[lo + 1..hi + 1] {
                mask.one &= m.one;
                mask.two &= m.two;
            }
        }
        mask
    }
    fn initial_horizon(&self, a: usize, b: usize) -> Cut {
        if a == 0 {
            self.high
        } else if b == 0 {
            self.front[a][0]
        } else if a == b {
            self.front[a][1]
        } else {
            min(self.front[a][0], self.front[b][0])
        }
    }
}

#[derive(Clone, Copy)]
struct Source {
    cost: i32,
    prior: u16,
    product: u8,
}
impl Source {
    const EMPTY: Self = Self {
        cost: INF,
        prior: 0,
        product: 0,
    };
    fn make(self, at: Cut) -> Back {
        let mut back = Back::EMPTY;
        back.cost = self.cost;
        back.prior = self.prior;
        back.action.at = at;
        back.action.tier = self.product;
        back
    }
}

/// All first merges having the same surviving tier and start deadline have
/// identical continuation options. Retain one minimum cost predecessor.
struct Layer {
    best: Box<[Back; K * K]>,
    sources: Vec<[Source; K]>,
    index: Vec<usize>,
    horizons: Vec<Cut>,
}
impl Layer {
    fn new() -> Self {
        Self {
            best: Box::new([Back::EMPTY; K * K]),
            sources: Vec::new(),
            index: Vec::new(),
            horizons: Vec::new(),
        }
    }
    fn reset(&mut self, g: &Gap) {
        self.best.fill(Back::EMPTY);
        self.horizons.clear();
        self.index.clear();
        self.index.resize((g.high - g.low + 1) as usize, NONE);
        self.sources.clear();
        for row in &g.front[1..=g.top] {
            for &h in row {
                if h < g.low {
                    continue;
                }
                let j = &mut self.index[(h - g.low) as usize];
                if *j == NONE {
                    *j = self.sources.len();
                    self.sources.push([Source::EMPTY; K]);
                    self.horizons.push(h);
                }
            }
        }
        self.horizons.sort_unstable_by(|a, b| b.cmp(a));
    }
    fn advance(
        &mut self,
        old: &[Entry],
        g: &Gap,
        cap: i32,
        last: bool,
        stats: &mut Counters,
    ) -> Vec<Entry> {
        self.reset(g);
        stats.gaps += 1;
        stats.states += old.len() as u64;
        for (prior, entry) in old.iter().enumerate() {
            let (a, b) = (entry.state / K, entry.state % K);
            let until = g.initial_horizon(a, b);
            if until < g.low {
                continue;
            }
            for k in 1..=g.top {
                let fee = entry.choice.cost + k as i32;
                // The new product and all old partials must eventually
                // collapse to one. Each remaining merge costs at least one.
                if fee + i32::from(a != 0) + i32::from(b != 0) > cap {
                    break;
                }
                let count = usize::from(k == a) + usize::from(k == b);
                let h = min(until, g.front[k][count]);
                if h < g.low {
                    continue;
                }
                stats.transitions += 1;
                let origin = Source {
                    cost: fee,
                    prior: prior as u16,
                    product: k as u8,
                };
                if b == 0 && h == g.high && (!last || a == 0) {
                    let target = &mut self.best[pair(a, k)];
                    if target.cost > fee {
                        *target = origin.make(g.low);
                    }
                }
                if a == 0 {
                    continue;
                }
                let u = self.index[(h - g.low) as usize];
                let row = &mut self.sources[u];
                if b == 0 {
                    if row[0].cost > fee {
                        row[0] = origin;
                    }
                } else {
                    for t in [a, b, k] {
                        if row[t].cost > fee {
                            row[t] = origin;
                        }
                    }
                }
            }
        }
        let mut dominant = [INF; K];
        for &h in &self.horizons {
            let u = self.index[(h - g.low) as usize];
            let mut memo = [None; K];
            for (s, lowest) in dominant.iter_mut().enumerate().take(g.top + 1) {
                let origin = self.sources[u][s];
                // A cheaper predecessor surviving longer dominates this one.
                if *lowest <= origin.cost {
                    continue;
                }
                *lowest = origin.cost;
                stats.compressed += 1;
                let back = origin.make(g.low);
                for &z in &g.terminal {
                    let cost = origin.cost + z as i32;
                    if cost + i32::from(s != 0) > cap {
                        break;
                    }
                    let d = g.back[z][0];
                    if s == 0 {
                        let target = &mut self.best[pair(z, 0)];
                        if d <= h && target.cost > cost {
                            let mut q = back;
                            q.cost = cost;
                            q.action.first = Move {
                                at: h,
                                survivor: 0,
                                dest: z as u8,
                            };
                            *target = q;
                        }
                        continue;
                    }
                    if !last && g.front[s][0] == g.high && g.back[z][usize::from(s == z)] <= h {
                        let target = &mut self.best[pair(z, s)];
                        if target.cost > cost {
                            let mut q = back;
                            q.cost = cost;
                            q.action.first = Move {
                                at: h,
                                survivor: s as u8,
                                dest: z as u8,
                            };
                            *target = q;
                        }
                    }
                    let target = &mut self.best[pair(z, 0)];
                    if cost + 1 >= target.cost || d > g.front[s][0] {
                        continue;
                    }
                    let m = memo[z].get_or_insert_with(|| g.available(h, d));
                    let mid = m.cheapest(s);
                    if mid > K - 1 || cost + mid as i32 >= target.cost || cost + mid as i32 > cap {
                        continue;
                    }
                    let mut q = back;
                    q.cost = cost + mid as i32;
                    // If the interval endpoints are reversed, materialize
                    // the joint addition cut only on the chosen path.
                    q.action.first = Move {
                        at: h,
                        survivor: s as u8,
                        dest: mid as u8,
                    };
                    q.action.second = Move {
                        at: d,
                        survivor: 0,
                        dest: z as u8,
                    };
                    *target = q;
                }
            }
        }
        self.best
            .iter()
            .enumerate()
            .filter(|(_, q)| q.cost < INF)
            .map(|(state, &choice)| Entry { state, choice })
            .collect()
    }
}

/// Times are one-based operation indices. A cut t follows operation t and
/// precedes operation t+1. The final cut is included in the caller's room.
pub fn solve(
    room: &[Slots],
    times: &[usize],
    top: usize,
    limit: i32,
    stats: &mut Counters,
) -> Option<Plan> {
    assert!(!times.is_empty() && times[0] > 0 && times.windows(2).all(|p| p[0] < p[1]));
    assert!(
        *times.last().unwrap() < room.len()
            && room.len() <= u16::MAX as usize
            && (1..K).contains(&top)
    );
    stats.calls += 1;
    let mut lower = vec![0; times.len() + 1];
    for (j, &x) in times.iter().enumerate().rev() {
        let k = (1..=top).find(|&k| room[x][k] > 0)?;
        lower[j] = lower[j + 1] + k as i32 + 1;
    }
    if lower[0] - 1 > limit {
        return None;
    }
    let empty = Entry {
        state: 0,
        choice: Back {
            cost: 0,
            ..Back::EMPTY
        },
    };
    let mut history = vec![vec![empty]];
    let mut layer = Layer::new();
    for (j, &x) in times.iter().enumerate() {
        let b = times.get(j + 1).copied().unwrap_or(room.len());
        let g = Gap::new(room, x, b, top);
        let entries = layer.advance(
            history.last().unwrap(),
            &g,
            limit - lower[j + 1],
            j + 1 == times.len(),
            stats,
        );
        if entries.is_empty() {
            return None;
        }
        history.push(entries);
    }
    let final_layer = history.last().unwrap();
    let mut idx = (0..final_layer.len()).min_by_key(|&j| final_layer[j].choice.cost)?;
    let cost = final_layer[idx].choice.cost;
    let mut steps = Vec::with_capacity(times.len());
    for line in history.iter().skip(1).rev() {
        let back = line[idx].choice;
        let mut q = back.action;
        if q.second.dest != 0 && q.first.at > q.second.at {
            let k = q.first.dest as usize;
            let need = 1 + i8::from(q.first.dest == q.first.survivor);
            let t = (q.second.at..=q.first.at)
                .rev()
                .find(|&t| room[t as usize][k] >= need)
                .expect("recorded immediate merge has a feasible cut");
            q.first.at = t;
            q.second.at = t;
        }
        steps.push(q);
        idx = back.prior as usize;
    }
    steps.reverse();
    let mut events = Vec::with_capacity(2 * steps.len() - 1);
    let mut live = Vec::with_capacity(3);
    for step in steps {
        events.push(Event {
            at: step.at as usize,
            left: 0,
            right: 0,
            tier: step.tier,
        });
        live.push(step.tier);
        for m in [step.first, step.second] {
            if m.dest == 0 {
                continue;
            }
            if m.survivor > 0 {
                let pos = live.iter().position(|&k| k == m.survivor).unwrap();
                live.swap_remove(pos);
            }
            assert_eq!(live.len(), 2);
            events.push(Event {
                at: m.at as usize,
                left: live[0],
                right: live[1],
                tier: m.dest,
            });
            live.clear();
            if m.survivor > 0 {
                live.push(m.survivor);
            }
            live.push(m.dest);
        }
    }
    Some(Plan { cost, events })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ties::Ties;
    use std::collections::BTreeMap;
    type States = BTreeMap<Vec<usize>, i32>;

    fn valid(q: &[usize], free: &Slots) -> bool {
        let mut f = *free;
        q.iter().all(|&k| {
            f[k] -= 1;
            f[k] >= 0
        })
    }
    fn relax(map: &mut States, mut q: Vec<usize>, fee: i32, free: &Slots) {
        if valid(&q, free) {
            q.sort_unstable();
            let price = map.entry(q).or_insert(INF);
            *price = min(*price, fee);
        }
    }
    fn brute(room: &[Slots], times: &[usize], top: usize) -> Option<i32> {
        let mut states = States::from([(vec![], 0)]);
        for (t, free) in room.iter().enumerate().skip(1) {
            let mut candidates = States::new();
            for (s, fee) in states {
                if times.contains(&t) {
                    if s.len() == 3 {
                        continue;
                    }
                    for k in 1..=top {
                        let mut q = s.clone();
                        q.push(k);
                        relax(&mut candidates, q, fee + k as i32, free);
                    }
                } else {
                    relax(&mut candidates, s, fee, free);
                }
            }
            for n in [3, 2] {
                let choices = candidates.clone();
                for (s, fee) in choices {
                    if s.len() != n {
                        continue;
                    }
                    for a in 0..n - 1 {
                        for b in a + 1..n {
                            for k in 1..=top {
                                let mut q = s.clone();
                                q.remove(b);
                                q.remove(a);
                                q.push(k);
                                relax(&mut candidates, q, fee + k as i32, free);
                            }
                        }
                    }
                }
            }
            states = candidates;
        }
        states
            .into_iter()
            .filter(|(s, _)| s.len() == 1)
            .map(|p| p.1)
            .min()
    }

    #[test]
    fn exact_on_small_gaps() {
        let mut r = Ties::new(3197);
        let mut stats = Counters::default();
        for trial in 0..500 {
            let top = 1 + r.below(4);
            let n = 1 + r.below(6);
            let mut t = 1;
            let mut times = vec![];
            for _ in 0..n {
                times.push(t);
                t += 1 + r.below(4);
            }
            let mut room = vec![[0i8; K]; t];
            for row in &mut room {
                for (k, slot) in row.iter_mut().enumerate().take(top + 1).skip(1) {
                    *slot = r.below((2 * k).min(4)) as i8;
                }
                if r.below(5) != 0 {
                    row[top] = row[top].max(1);
                }
            }
            let target = brute(&room, &times, top);
            let plan = solve(&room, &times, top, INF, &mut stats);
            assert_eq!(plan.as_ref().map(|p| p.cost), target, "trial {trial}");
            if let Some(q) = plan {
                assert!(solve(&room, &times, top, q.cost - 1, &mut stats).is_none());
                assert_eq!(
                    solve(&room, &times, top, q.cost, &mut stats).unwrap().cost,
                    q.cost
                );
                let mut live = room.clone();
                for cell in q.claims(room.len()) {
                    for row in &mut live[cell.start..cell.end] {
                        row[cell.tier] -= cell.amount;
                        assert!(row[cell.tier] >= 0, "trial {trial}, step {cell:?}");
                    }
                }
            }
        }
        assert!(stats.transitions > 500);
    }
}
