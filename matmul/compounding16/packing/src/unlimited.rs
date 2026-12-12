//! Variable-width input pricing with arbitrary copy times.
//!
//! A state specifies a set of tiers required by the suffix. More than
//! one copy of this input in the same tier never helps under fixed rents.
//! At an open gap any subset of the requirements can be synthesized from
//! the cheapest surviving source x. To create n nonempty new targets pay
//! at least x+n-1. If neither source nor targets include tier 1, n>1
//! needs at least one more unit, attained with a temporary in tier 1.
//! Discard carriers for free. Capacity conflicts during transfers are
//! ignored, exactly as for the one- and two-carrier bounds.
//!
//! After the gap, a cheaper state requiring a subset of tiers dominates.
//! Keep only the undominated sets. If no demand intervenes, closing the
//! next gap only improves predecessors that introduce a *charged* tier.
//! All other transfer sequences could have been performed at the previous
//! gap with no more rent on the intervening segment.
use crate::pairpath::Action;
mod layer;
mod moving;
use layer::{Costs, Layer, Map};
pub use moving::{Offer, Variable};

const N: usize = 32;
const INF: i64 = i64::MAX / 8;

struct Singles {
    cost: [i64; 2],
    source: [u32; 2],
}
impl Singles {
    fn new() -> Self {
        Self {
            cost: [INF; 2],
            source: [0; 2],
        }
    }
    #[inline]
    fn update(&mut self, z: usize, fee: i64, source: u32) {
        if fee < self.cost[z] {
            self.cost[z] = fee;
            self.source[z] = source;
        }
    }
    #[inline]
    fn flush<L: Layer>(self, mut sources: u32, unit: i64, table: &mut L) {
        if L::COMPACT && self.cost[0] < INF {
            while sources != 0 {
                let z = low(sources);
                let idx = usize::from(z != 1);
                table.put(
                    first(sources),
                    self.cost[idx] + z as i64 * unit,
                    self.source[idx],
                    0,
                );
                sources &= sources - 1;
            }
        }
    }
}
#[derive(Clone, Copy, Debug, Default)]
struct Link {
    tail: u32,
    after: u32,
    before: u32,
    at: u32,
    demand: bool,
}
fn unwind(mut from: u32, mut mask: u32, graph: &[Link]) -> Vec<Action> {
    let mut actions = vec![];
    while from != 0 {
        let link = graph[from as usize];
        let time = link.at as usize - 1;
        let mut added = link.before & !mask;
        if added != 0 {
            let mut source = low(mask);
            let mut keep = (link.before >> source) & 1 != 0;
            if source != 1 && added.count_ones() > 1 {
                // Branch in tier 1. It is either already a target or a
                // temporary holding no rent between these transfers.
                actions.push(Action {
                    time,
                    source,
                    dest: 1,
                    last: !keep,
                });
                source = 1;
                keep = added & 2 != 0;
                added &= !2;
            }
            while added != 0 {
                let dest = low(added);
                added &= added - 1;
                actions.push(Action {
                    time,
                    source,
                    dest,
                    last: !keep && added == 0,
                });
            }
        }
        if link.demand {
            actions.push(Action {
                time: time + 1,
                source: low(link.before),
                dest: 0,
                last: link.before != link.after,
            });
        }
        from = link.tail;
        mask = link.after;
    }
    assert_eq!(mask, 0);
    actions
}

fn low(m: u32) -> usize {
    m.trailing_zeros() as usize
}
fn first(m: u32) -> u32 {
    m & m.wrapping_neg()
}

#[derive(Clone, Copy, Default)]
struct Epoch {
    at: usize,
    before: [i64; N],
    after: [i64; N],
    charged: u32,
}
pub struct Rents {
    epochs: Vec<Epoch>,
    // Minimum cost to enter epoch i holding one specified tier, if
    // this input has no preceding product reads. Also include the gap
    // after the last charged epoch. Only the cost pass uses these rows.
    first: Vec<[i64; N]>,
    k: usize,
    unit: i64,
    full: u32,
    horizon: usize,
}
#[derive(Clone, Debug, Default)]
pub struct Report {
    pub cost: i64,
    pub states: u64,
    pub peak: usize,
    pub width: u32,
    pub clipped: bool,
    pub actions: Vec<Action>,
}

impl Rents {
    pub fn new(prefix: &[Vec<i64>], unit: i64) -> Self {
        assert!((2..=N).contains(&prefix.len()) && unit > 0);
        let k = prefix.len() - 1;
        let horizon = prefix[0].len() - 1;
        let mut epochs = vec![];
        for at in (0..horizon).step_by(2) {
            let mut e = Epoch {
                at,
                ..Epoch::default()
            };
            for (z, row) in prefix.iter().enumerate().skip(1) {
                if at > 0 {
                    e.before[z] = row[at] - row[at - 1];
                }
                e.after[z] = row[at + 1] - row[at];
                assert!(e.before[z] >= 0 && e.after[z] >= 0);
                if e.before[z] + e.after[z] > 0 {
                    e.charged |= 1 << z;
                }
            }
            if e.charged != 0 || at == 0 {
                epochs.push(e);
            }
        }
        let full = (u32::MAX >> (N - 1 - k)) & !1;
        let mut first = Vec::with_capacity(epochs.len() + 1);
        let mut path = [0; N];
        first.push(path);
        for e in &epochs {
            // Trace the ancestry of one surviving copy. Before any
            // product read, branches off this path serve no purpose.
            // In a free gap at most one transfer is needed.
            let mut buy = INF;
            for z in 1..=k {
                path[z] += e.before[z] + e.after[z];
                buy = buy.min(path[z] + z as i64 * unit);
            }
            for amount in &mut path[1..=k] {
                *amount = (*amount).min(buy);
            }
            first.push(path);
        }
        Self {
            epochs,
            first,
            k,
            unit,
            full,
            horizon,
        }
    }
    // A lower bound on any prefix sustaining a path to tier z. Follow
    // this path back to the single initial copy. Every product along it
    // costs z, or its separate provider must pay its own read and rent
    // immediately before that event. A transition to z can use the best
    // current single copy. Other live carriers need extra branch edges.
    fn events(&self, reads: &[usize], start: usize) -> Vec<(usize, usize, bool, [i64; N])> {
        let mut before = self.first[start];
        let mut at = start;
        let mut j = 0;
        let mut out = Vec::with_capacity(self.epochs.len() - start + reads.len());
        while j < reads.len() {
            let t = reads[j].min(self.epochs.get(at).map_or(usize::MAX, |e| e.at));
            let hit = self.epochs.get(at).filter(|e| e.at == t);
            let request = reads[j] == t;
            out.push((hit.map_or(usize::MAX, |_| at), t, request, before));
            let blank = Epoch::default();
            let e = hit.unwrap_or(&blank);
            let mut demand = INF;
            if request {
                demand = (1..=self.k)
                    .map(|z| z as i64 * self.unit + e.before[z])
                    .min()
                    .unwrap();
                j += 1;
            }
            let mut send = INF;
            for (z, value) in before.iter_mut().enumerate().take(self.k + 1).skip(1) {
                let read = self.unit * z as i64;
                *value += e.before[z] + e.after[z] + if request { read.min(demand) } else { 0 };
                send = send.min(*value + read);
            }
            for value in before.iter_mut().take(self.k + 1).skip(1) {
                *value = (*value).min(send);
            }
            at += usize::from(hit.is_some());
        }
        out
    }
    // Generate closures from a suffix state. Retained tiers r survive
    // directly. One additional source is sufficient and must be cheaper
    // than every retained tier, otherwise an existing tier can supply all
    // new targets. The old source, if not retained, retires at the gap.
    fn close<L: Layer>(
        &self,
        m: u32,
        base: i64,
        charged: u32,
        all: bool,
        from: u32,
        next: &mut L,
        singles: &mut Singles,
    ) {
        next.put(m, base, from, m);
        if L::COMPACT {
            // With no retained target, a singleton source x pays
            // x + (width - 1) and possibly one extra for a tier-1
            // temporary. Only the two minima for x=1 and x>1 matter.
            // If x is itself a target this offer is redundant: keeping
            // x and creating the other targets never costs more.
            let n = i64::from(m.count_ones());
            let fee = base + (n - 1) * self.unit;
            singles.update(0, fee, from);
            singles.update(
                1,
                fee + if n > 1 && m & 2 == 0 { self.unit } else { 0 },
                from,
            );
            if n == 1 {
                return;
            }
        }
        if !all && charged & !m == 0 {
            return;
        }
        let mut r = m;
        loop {
            r = (r - 1) & m;
            if L::COMPACT && r == 0 {
                break;
            }
            let lost = m ^ r;
            let n = i64::from(lost.count_ones());
            let extra = n > 1 && lost & 2 == 0;
            let mut sources = (charged & !m) & first(r).wrapping_sub(1);
            if all && r != 0 {
                sources |= first(r);
            }
            while sources != 0 {
                let token = first(sources);
                let x = low(token);
                let f = base + (x as i64 + n - 1 + i64::from(extra && x != 1)) * self.unit;
                next.put(r | token, f, from, m);
                sources ^= token;
            }
            if r == 0 {
                break;
            }
        }
    }

    pub fn solve(&self, reads: &[usize], upper: i64, limit: usize) -> Report {
        self.run::<true, false>(reads, upper, limit)
    }
    /// Recover a strict improvement over the supplied upper bound.
    /// No actions are returned when the bound is already tight.
    pub fn price(&self, reads: &[usize], upper: i64, limit: usize) -> Report {
        self.price_below(reads, upper, limit, upper)
    }
    /// Keep the original search bound for reproducible tie breaking,
    /// but omit reconstruction if the exact cost fails a tighter test.
    /// The caller can still use the cost when no actions are returned.
    pub fn price_below(
        &self,
        reads: &[usize],
        upper: i64,
        limit: usize,
        trace_below: i64,
    ) -> Report {
        let fee = self.solve(reads, upper, limit);
        if fee.clipped || fee.cost >= upper.min(trace_below) {
            return fee;
        }
        let traced = self.run::<true, true>(reads, upper, limit);
        assert!(traced.clipped || traced.cost == fee.cost);
        traced
    }
    pub(crate) fn run<const FAST: bool, const TRACE: bool>(
        &self,
        reads: &[usize],
        upper: i64,
        limit: usize,
    ) -> Report {
        if FAST && !TRACE {
            self.search::<FAST, TRACE, Costs>(reads, upper, limit)
        } else {
            self.search::<FAST, TRACE, Map>(reads, upper, limit)
        }
    }

    fn search<const FAST: bool, const TRACE: bool, L: Layer>(
        &self,
        reads: &[usize],
        upper: i64,
        limit: usize,
    ) -> Report {
        assert!(
            !reads.is_empty()
                && reads[0] > 0
                && reads.last().unwrap() < &self.horizon
                && reads.iter().all(|t| t % 2 == 0)
                && reads.windows(2).all(|p| p[0] < p[1])
        );
        let mut result = Report {
            cost: upper,
            ..Report::default()
        };
        let mut states = Vec::with_capacity(256);
        states.push((0u32, 0i64, 0u32));
        let mut graph = vec![Link::default()];
        let mut next = L::start();
        let mut step = Vec::with_capacity(256);
        let start = if L::COMPACT {
            self.epochs.partition_point(|e| e.at < reads[0])
        } else {
            0
        };
        let prefix_epochs = (0..start)
            .rev()
            .map(|i| (i, self.epochs[i].at, false, self.first[i]));
        for (i, t, demand, prefix) in self
            .events(reads, start)
            .into_iter()
            .rev()
            .chain(prefix_epochs)
        {
            let empty = Epoch::default();
            let e = self.epochs.get(i).unwrap_or(&empty);
            let mut singles = Singles::new();
            let floor = if L::COMPACT && demand {
                *prefix[1..=self.k].iter().min().unwrap()
            } else {
                0
            };
            let mut rate = [0; N];
            let mut mask = e.charged;
            while mask != 0 {
                let z = low(mask);
                rate[z] = e.before[z] + e.after[z];
                mask &= mask - 1;
            }
            if i == 0 {
                let mut winner = None;
                for (m, f, from) in states {
                    if m.count_ones() == 1 && f + rate[low(m)] < result.cost {
                        result.cost = f + rate[low(m)];
                        winner = Some((from, m));
                    }
                }
                if TRACE {
                    if let Some((from, m)) = winner {
                        result.actions = unwind(from, m, &graph);
                    }
                }
                return result;
            }
            next.clear();
            let all = demand || !FAST;
            let changed = if all { self.full } else { e.charged };
            for (origin, &(m, f, _)) in states.iter().enumerate() {
                let from = if TRACE { origin as u32 } else { 0 };
                let mut cost = f;
                let mut due = m & e.charged;
                while due != 0 {
                    cost += rate[low(due)];
                    due &= due - 1;
                }
                if demand {
                    if m != 0 {
                        self.close(
                            m,
                            cost + self.unit * low(m) as i64,
                            changed,
                            true,
                            from,
                            &mut next,
                            &mut singles,
                        );
                    }
                    let mut suppliers = self.full & first(m).wrapping_sub(1);
                    while suppliers != 0 {
                        let z = low(suppliers);
                        let read = cost + self.unit * z as i64;
                        let payment = read + e.before[z];
                        if L::COMPACT {
                            // Adding a supplier requires one path to z
                            // and enough paid branches for all of m.
                            // The read price only increases with z.
                            let lower = floor + self.unit * i64::from(m.count_ones());
                            if read + lower >= upper {
                                break;
                            }
                            if payment + prefix[z].max(lower) >= upper {
                                suppliers &= suppliers - 1;
                                continue;
                            }
                        }
                        self.close(
                            m | 1 << z,
                            payment,
                            changed,
                            true,
                            from,
                            &mut next,
                            &mut singles,
                        );
                        suppliers &= suppliers - 1;
                    }
                } else {
                    self.close(m, cost, changed, all, from, &mut next, &mut singles);
                }
            }
            singles.flush(changed, self.unit, &mut next);
            step.clear();
            next.each(|m, f, idx, before| {
                // A singleton before the first read has an exact price.
                // No earlier transfer can improve that prefix, and with
                // no more requests it can never generate a wider state.
                // Wider requirements still need the full backward search.
                if L::COMPACT && t <= reads[0] && m.is_power_of_two() {
                    result.cost = result.cost.min(f + prefix[low(m)]);
                    return;
                }
                // With no request, every new predecessor contains a
                // charged tier. No new subset can dominate an untouched
                // state and its prefix lower bound cannot have risen.
                if !all && (m & e.charged) == 0 {
                    let link = if TRACE { states[idx as usize].2 } else { 0 };
                    step.push((m, f, link));
                    return;
                }
                let width = m.count_ones();
                if FAST {
                    let mut z = m;
                    let mut hardest = 0;
                    let mut easiest = INF;
                    while z != 0 {
                        let amount = prefix[low(z)];
                        hardest = hardest.max(amount);
                        easiest = easiest.min(amount);
                        z &= z - 1;
                    }
                    // Every path is necessary. A spine chosen to follow
                    // the retained source at every live fork also leaves
                    // at least width-1 separate paid copy instructions.
                    let lb = hardest.max(easiest + i64::from(width - 1) * self.unit);
                    if f + lb >= result.cost {
                        return;
                    }
                }
                if !next.dominated(m, f) {
                    result.width = result.width.max(width);
                    let mut link = 0;
                    if TRACE {
                        let (after, _, tail) = states[idx as usize];
                        link = tail;
                        if demand || before != m {
                            link = u32::try_from(graph.len()).expect("large trace");
                            graph.push(Link {
                                at: t as u32,
                                tail,
                                after,
                                before,
                                demand,
                            });
                        }
                    }
                    step.push((m, f, link));
                }
            });
            std::mem::swap(&mut states, &mut step);
            result.states += states.len() as u64;
            result.peak = result.peak.max(states.len());
            if states.len() > limit {
                result.clipped = true;
                return result;
            }
            if states.is_empty() {
                return result;
            }
        }
        unreachable!()
    }
}
