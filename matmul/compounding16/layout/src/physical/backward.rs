//! One raw input, arbitrary branching and transfer dates. A suffix
//! state asks for a set of tiers. Two aliases at the same tier can
//! always share the earlier definition, avoiding a positive copy fee.
//! Every carrier in an irredundant tree has a different remaining read
//! below it, so 16 is enough for all possible branching widths.
use super::{
    calendar::{Index, Input},
    TIERS,
};
use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};

const INF: u32 = u32::MAX / 4;
#[derive(Default)]
struct Mix(u64);
impl Hasher for Mix {
    fn write(&mut self, _: &[u8]) {
        unreachable!()
    }
    fn write_u32(&mut self, m: u32) {
        let z = u64::from(m).wrapping_mul(0x9e3779b97f4a7c15);
        self.0 = z ^ (z >> 23) ^ (z >> 38)
    }
    fn finish(&self) -> u64 {
        self.0
    }
}
pub(super) fn low(m: u32) -> u32 {
    m.trailing_zeros()
}
pub(super) fn first(m: u32) -> u32 {
    m & m.wrapping_neg()
}
/// A gap changes a mask of retained carriers into mid. The product
/// consumes its cheapest carrier, possibly releasing it immediately.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Link {
    pub time: usize,
    pub mid: u32,
    pub after: u32,
    pub tail: u32,
}
#[derive(Clone, Copy, Debug)]
struct State {
    mask: u32,
    cost: u32,
    ptr: u32,
}
#[derive(Clone, Copy)]
struct Step {
    t: usize,
    before: u32,
    after: u32,
    block: [u32; 2],
    force: bool,
    hit: bool,
    prefix: u32,
    lower: [u32; TIERS],
}
type Map = HashMap<u32, (u32, u32, u32), BuildHasherDefault<Mix>>;
fn put(next: &mut Map, m: u32, c: u32, idx: u32, mid: u32) {
    let val = (c, idx, mid);
    let x = next.entry(m).or_insert(val);
    if val < *x {
        *x = val
    }
}
fn dominated(next: &Map, m: u32, c: u32) -> bool {
    let mut s = (m - 1) & m;
    while s != 0 {
        if next.get(&s).is_some_and(|v| v.0 <= c) {
            return true;
        }
        s = (s - 1) & m
    }
    false
}
/// A branch can use the current cheapest source repeatedly, branch
/// from its cheapest new target, or pay for a cheaper temporary hub.
/// Only the first copy must use an incumbent. The other copies can
/// all use the cheapest tier reached. A temporary has to fit in the
/// actual gap, and retires when it writes the last destination.
pub(super) fn transfer(lost: u32, stock: u32, space: u32) -> (u32, u32) {
    let n = lost.count_ones();
    let x = low(stock);
    if n == 1 {
        return (x, 0);
    }
    let direct = (x * n, 0);
    let hub = (x + (n - 1) * low(lost), first(lost));
    let tmp = (x + n * low(space), first(space));
    direct.min(hub).min(tmp)
}
impl Step {
    // Keep any subset of the suffix requirements. One source suffices
    // for the rest. A more expensive extra source is dominated by
    // the cheapest survivor. After a step without a read, moving the
    // transfers to the next gap also works unless we need a newly
    // available tier for the source or a cheaper temporary.
    fn close(&self, m: u32, c: u32, idx: u32, next: &mut Map, source: u32, ceil: u32) {
        let all = self.hit || self.force;
        if c >= ceil {
            return;
        }
        if m & self.block[0] == 0 {
            put(next, m, c, idx, m);
        }
        if c + 1 >= ceil {
            return;
        }
        let mut keep = m;
        loop {
            keep = (keep - 1) & m;
            let lost = m ^ keep;
            let branch = lost.count_ones() > 1 && low(self.before) < low(self.after);
            let mut old =
                (if branch { self.before } else { source }) & !m & first(keep).wrapping_sub(1);
            if (all || branch) && keep != 0 {
                old |= first(keep)
            }
            while old != 0 {
                let bit = first(old);
                old ^= bit;
                if c + low(bit) >= ceil {
                    break;
                }
                let start = keep | bit;
                let fee = c + transfer(lost, start, self.before).0;
                if fee < ceil && start & self.block[0] == 0 {
                    put(next, start, fee, idx, m)
                }
            }
            if keep == 0 {
                break;
            }
        }
    }
    // Follow each retained carrier back to the unique initial copy.
    // The most expensive minimum path and the cheapest path plus
    // at least width-1 additional branches are both lower bounds.
    // Every preceding product also costs at least its cheapest free tier.
    fn ok(&self, m: u32, c: u32, upper: u32) -> bool {
        let mut s = m;
        let mut easiest = INF;
        let mut hardest = 0;
        while s != 0 {
            let fee = self.lower[low(s) as usize];
            easiest = easiest.min(fee);
            hardest = hardest.max(fee);
            s &= s - 1;
        }
        c + self.prefix + hardest.max(easiest + m.count_ones() - 1) < upper
    }
}
#[derive(Default, Debug)]
pub(super) struct Search {
    pub states: u64,
    pub peak: usize,
    pub events: usize,
    pub max_width: u32,
    pub cost: u32,
    pub from: u32,
    pub carrier: u32,
    pub links: Vec<Link>,
}
#[derive(Default)]
pub(super) struct Work {
    pub space: Vec<u32>,
    blocks: Vec<[u32; 2]>,
    steps: Vec<Step>,
    front: Vec<State>,
    temp: Vec<State>,
    next: Map,
}
/// Optionally reserve one carrier position at either side of a gap.
/// These restrictions are used when separating conflicts between two trees.
#[derive(Clone, Copy, Debug)]
pub(super) struct Ban {
    pub i: usize,
    pub side: usize,
    pub bit: u32,
}

impl Work {
    pub fn prepare(&mut self, data: &Index, r: usize) {
        let raw = &data.inputs[r];
        self.plan(raw, &data.free, &[])
    }
    /// Compute the cheapest possible path of transfers to each
    /// tier in a forward sweep. The real search runs backwards.
    pub fn plan(&mut self, raw: &Input, space: &[u32], bans: &[Ban]) {
        let n = *raw.reads.last().unwrap();
        self.space.clear();
        self.space.extend_from_slice(&space[..=n]);
        for &(a, b, z) in &raw.intervals {
            for m in &mut self.space[a.min(n + 1)..b.min(n + 1)] {
                *m |= z
            }
        }
        self.blocks.clear();
        self.blocks.resize(n + 1, [0; 2]);
        for b in bans {
            self.blocks[b.i][b.side] |= b.bit;
        }
        let mut lower = [INF; TIERS];
        let mut initial = self.space[0];
        while initial != 0 {
            lower[low(initial) as usize] = 0;
            initial &= initial - 1
        }
        let mut j = 0;
        let mut prefix = 0;
        self.steps.clear();
        for t in 1..=n {
            let before = self.space[t - 1];
            let after = self.space[t];
            let hit = raw.reads[j] == t;
            let block = self.blocks[t - 1];
            let force = block != [0, 0] || self.blocks[t] != [0, 0];
            if !hit && !force && before == after {
                continue;
            }
            self.steps.push(Step {
                t,
                before,
                after,
                hit,
                prefix,
                lower,
                block,
                force,
            });
            if hit {
                prefix += low(before);
                j += 1
            }
            let mut send = INF;
            let mut m = before;
            while m != 0 {
                let z = low(m) as usize;
                send = send.min(lower[z] + z as u32);
                m &= m - 1
            }
            let mut row = [INF; TIERS];
            let mut m = before & after;
            while m != 0 {
                let z = low(m) as usize;
                row[z] = lower[z].min(send);
                m &= m - 1
            }
            lower = row;
        }
    }
    /// Search strictly below upper. In trace mode retain the chain of
    /// decisions and use sorted masks for deterministic tie breaking.
    pub fn run<const TRACE: bool>(&mut self, width: u32, upper: u32) -> Search {
        let mut result = Search {
            cost: upper,
            ..Default::default()
        };
        if TRACE {
            result.links.push(Link::default())
        }
        let mut states = std::mem::take(&mut self.front);
        let mut temp = std::mem::take(&mut self.temp);
        let next = &mut self.next;
        states.clear();
        states.push(State {
            mask: 0,
            cost: 0,
            ptr: 0,
        });
        for e in self.steps.iter().rev() {
            // Declaring a required tier unavailable on the way back
            // simply filters states. No closure is needed in this case.
            let hit = e.hit;
            let source = if hit || e.force {
                e.before
            } else {
                e.before & !e.after
            };
            result.events += 1;
            result.states += states.len() as u64;
            if !hit && source == 0 {
                states.retain(|s| s.mask & !e.before == 0);
                if states.is_empty() {
                    break;
                }
                continue;
            }
            next.clear();
            let ceil = upper.saturating_sub(e.prefix);
            for (i, s) in states.iter().enumerate() {
                let m = s.mask;
                let c = s.cost;
                if m & (!e.before | e.block[1]) != 0 {
                    continue;
                }
                if hit {
                    if m != 0 {
                        e.close(m, c + low(m), i as u32, next, source, ceil)
                    }
                    if m.count_ones() < width {
                        // An extra carrier may serve the product and die at once.
                        // This can help only if it is cheaper than every survivor.
                        let mut options = e.before & !e.block[1] & first(m).wrapping_sub(1);
                        while options != 0 {
                            let z = low(options);
                            if c + z >= ceil {
                                break;
                            }
                            e.close(m | first(options), c + z, i as u32, next, source, ceil);
                            options &= options - 1;
                        }
                    }
                } else {
                    e.close(m, c, i as u32, next, source, ceil)
                }
            }
            temp.clear();
            for (&m, &(c, i, mid)) in next.iter() {
                if m & e.block[0] != 0 || !e.ok(m, c, upper) || dominated(next, m, c) {
                    continue;
                }
                result.max_width = result.max_width.max(mid.count_ones());
                let mut ptr = 0;
                if TRACE {
                    let tail = states[i as usize];
                    ptr = tail.ptr;
                    if hit || m != mid {
                        ptr = result.links.len() as u32;
                        result.links.push(Link {
                            time: e.t,
                            mid,
                            after: tail.mask,
                            tail: tail.ptr,
                        })
                    }
                }
                temp.push(State {
                    mask: m,
                    cost: c,
                    ptr,
                })
            }
            if TRACE {
                temp.sort_unstable_by_key(|s| s.mask)
            }
            result.peak = result.peak.max(temp.len());
            std::mem::swap(&mut states, &mut temp);
            if states.is_empty() {
                break;
            }
        }
        if let Some(s) = states
            .iter()
            .filter(|s| s.mask.count_ones() == 1)
            .min_by_key(|s| (s.cost, s.mask))
        {
            result.cost = s.cost;
            result.from = s.ptr;
            result.carrier = s.mask;
        }
        self.front = states;
        self.temp = temp;
        result
    }
}
