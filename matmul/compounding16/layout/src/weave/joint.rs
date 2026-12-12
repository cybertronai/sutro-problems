//! Price one crossing of the grid with a single capacity budget shared by
//! the operand pair and the reduction pair. A product can release its
//! operand slot and reuse that same slot for the result. Conversely a
//! newly folded partial sum can release a slot for a later input copy.
pub mod trellis;
use super::{decode, mix, trees::Pair, Board, Problem, Settings, Solution};
use crate::duplex::{self, Block, Edits};
use serde_json::{json, Value};
use std::collections::HashMap;
use sutro16::Program;

#[derive(Clone, Copy, Debug)]
pub struct Limits {
    pub settings: Settings,
    pub width: usize,
    pub budget: i32,
    pub seed: u64,
    pub hold: bool,
    pub free: usize,
    pub sites: usize,
}
#[derive(Clone, Copy, Default)]
struct Position {
    raw: u64,
    sums: u64,
    cost: i32,
    previous: usize,
}
#[derive(Default)]
struct Cut {
    raw: Option<usize>,
    sums: Option<usize>,
    needs: u8,
    cap: [u8; 32],
    space: [u64; 2],
}
const EVEN: u64 = u64::MAX / 3;
impl Cut {
    #[inline]
    fn left(&self, mut sums: u64) -> Option<[u64; 2]> {
        let mut cap = self.cap;
        let mut space = self.space;
        while sums != 0 {
            let z = ((sums >> 1) & 31) as usize;
            if cap[z] == 0 {
                return None;
            }
            cap[z] -= 1;
            if cap[z] < 2 {
                space[cap[z] as usize] &= !(3u64 << (2 * z));
            }
            sums >>= 6;
        }
        Some(space)
    }
}
struct Task {
    raw: Block,
    sums: Pair,
    cuts: Vec<Cut>,
    change: [u16; 2],
    limits: Limits,
}
#[derive(Default)]
pub struct Stats {
    pub peak: usize,
    pub states: usize,
    pub discarded: usize,
    pub edges: usize,
    pub delta: Option<i32>,
    pub fees: [i32; 2],
    pub outside: i32,
}
impl Stats {
    pub fn report(&self) -> Value {
        json!({"peak":self.peak,"states":self.states,"discarded":self.discarded,"edges":self.edges,"delta":self.delta,"fees":self.fees})
    }
}
fn parts(
    problem: &Problem,
    id: usize,
    k: usize,
    m: usize,
    c: Limits,
    free: usize,
) -> Result<(Block, Pair), String> {
    let (axis, pair) = decode(id)?;
    if k >= 16 || m >= 16 || c.width == 0 {
        return Err("invalid crossing".into());
    }
    let t = &problem.trace;
    let mut sums = Pair::new(
        t,
        &problem.groups,
        axis,
        pair,
        m,
        Settings {
            sum_free: 0,
            ..c.settings
        },
    );
    let mut copies = Vec::new();
    for v in sums.positions() {
        if c.sites & 1 != 0 {
            copies.push(v + 1);
        }
        if c.sites & 2 != 0 {
            copies.push(v);
        }
    }
    let raw = Block::with_cuts(
        t,
        axis,
        pair,
        k,
        duplex::Settings {
            slots: c.settings.slots,
            extra: free,
            control: false,
        },
        true,
        &copies,
    );
    let mut sites = Vec::new();
    for v in raw.positions() {
        if c.sites & 4 != 0 {
            sites.push(v);
        }
        if c.sites & 8 != 0 {
            sites.push(v - 1);
        }
    }
    if c.sites & 28 != 0 || free > 0 {
        sums.sites(t, sites, free, c.sites & 16 != 0);
    }
    Ok((raw, sums))
}
impl Task {
    fn new(
        problem: &Problem,
        id: usize,
        k: usize,
        m: usize,
        change: [u16; 2],
        c: Limits,
    ) -> Result<Self, String> {
        let trace = &problem.trace;
        let (raw, mut sums) = parts(problem, id, k, m, c, 0)?;
        let mut events = std::collections::BTreeMap::<(usize, usize), Cut>::new();
        for (i, (a, rank, read)) in raw.slots(change[0]).enumerate() {
            let slot = events.entry((a, rank)).or_default();
            slot.raw = Some(i);
            slot.needs = read;
        }
        for (i, key) in sums.slots().enumerate() {
            events.entry(key).or_default().sums = Some(i);
        }
        let mut cuts = Vec::new();
        let mut need = 0;
        let mut end = trace.room.n;
        for ((at, rank), mut cut) in events.into_iter().rev() {
            let read = cut.needs;
            cut.needs = need;
            need |= read;
            let mut cap = [0u8; 32];
            raw.held(trace, at, &mut cap);
            for (z, v) in cap
                .iter_mut()
                .enumerate()
                .take(c.free.min(trace.room.k) + 1)
                .skip(1)
            {
                *v += trace.room.minimum(z, at, end.max(at + 1), 2) as u8;
            }
            cut.cap = cap;
            cuts.push(cut);
            // A synthetic operation runs *after* an unrelated old
            // operation at this cut, so its sources must still fit before
            // this new operation even when they are consumed by it.
            end = at + usize::from(rank > 0);
        }
        cuts.reverse();
        let mut booked = [0u8; 32];
        for cut in &mut cuts {
            if let Some(i) = cut.sums {
                booked = sums.held(i);
            }
            let mut tiers = 0u32;
            for (z, (&held, v)) in booked.iter().zip(&mut cut.cap).enumerate() {
                *v += held;
                if *v > 0 {
                    tiers |= 1u32 << z;
                    cut.space[0] |= 3u64 << (2 * z);
                    if *v > 1 {
                        cut.space[1] |= 3u64 << (2 * z);
                    }
                }
            }
            if let Some(i) = cut.sums {
                sums.enlarge(i, cut.cap, tiers);
            }
        }
        Ok(Self {
            raw,
            sums,
            cuts,
            change,
            limits: c,
        })
    }
    fn explore(&self, info: &mut Stats) -> Option<Vec<Position>> {
        let mut index = HashMap::<(u64, u64), usize>::new();
        let initial = self
            .raw
            .starts()
            .into_iter()
            .map(|raw| Position {
                raw,
                ..Position::default()
            })
            .collect::<Vec<_>>();
        let mut layers = vec![initial];
        for (t, c) in self.cuts.iter().enumerate() {
            let mut next = Vec::<Position>::new();
            index.clear();
            for (previous, &state) in layers.last().unwrap().iter().enumerate() {
                self.sums
                    .transfer(c.sums, state.sums, self.change[1], |sums, spend| {
                        let Some(space) = c.left(sums) else { return };
                        self.raw.transfer(
                            c.raw,
                            state.raw,
                            self.change[0],
                            space,
                            |mut raw, pay| {
                                if c.needs & 1 != 0 && raw & EVEN == 0
                                    || c.needs & 2 != 0 && raw & (EVEN << 1) == 0
                                {
                                    return;
                                }
                                if c.needs == 0 {
                                    raw = 0;
                                }
                                info.edges += 1;
                                let cost = state.cost + pay + spend;
                                let at = *index.entry((raw, sums)).or_insert(next.len());
                                if at == next.len() {
                                    next.push(Position {
                                        raw,
                                        sums,
                                        cost,
                                        previous,
                                    });
                                } else if next[at].cost > cost {
                                    next[at].cost = cost;
                                    next[at].previous = previous;
                                }
                            },
                        );
                    });
            }
            if next.is_empty() {
                return None;
            }
            info.states += next.len();
            info.peak = info.peak.max(next.len());
            if next.len() > self.limits.width {
                let salt = mix(self.limits.seed ^ t as u64);
                let priority = |p: &Position| {
                    let estimate = (0..2)
                        .map(|h| {
                            if c.needs >> h & 1 == 0 {
                                0
                            } else {
                                (p.raw & (EVEN << h)).trailing_zeros() as i32 / 2
                            }
                        })
                        .sum::<i32>();
                    (
                        p.cost * 2 + estimate,
                        mix(salt ^ p.raw ^ p.sums.rotate_left(17)),
                        p.raw,
                        p.sums,
                    )
                };
                next.select_nth_unstable_by_key(self.limits.width, priority);
                info.discarded += next.len() - self.limits.width;
                next.truncate(self.limits.width);
            }
            layers.push(next);
        }
        let (mut choice, finish) = layers
            .last()?
            .iter()
            .enumerate()
            .filter(|(_, p)| self.sums.finish(p.sums))
            .min_by_key(|(_, p)| p.cost)?;
        let delta = finish.cost - self.raw.price() - self.sums.price();
        info.delta = Some(delta);
        if delta > self.limits.budget {
            return None;
        }
        let mut result = Vec::new();
        for layer in layers.iter().skip(1).rev() {
            let p = layer[choice];
            result.push(p);
            choice = p.previous;
        }
        result.reverse();
        Some(result)
    }
    fn replay(
        mut self,
        p: &Program,
        path: &[Position],
        info: &mut Stats,
        lift: Option<Lift>,
    ) -> Result<Program, String> {
        // Without an input event an alias can only disappear. Charge the
        // earlier input event for exactly the aliases still present at
        // the next one. This can only release additional storage.
        let mut prior = None;
        for (i, c) in self.cuts.iter().enumerate() {
            if let Some(raw) = c.raw {
                if let Some(index) = prior {
                    self.raw.reserve(index, path[i - 1].raw);
                }
                prior = Some(raw);
            }
            if let Some(index) = c.sums {
                self.sums.reserve(index, path[i].sums);
            }
        }
        self.raw.reserve(prior.unwrap(), 0);
        let mut edits = Edits::new(p);
        info.fees[1] = self
            .sums
            .assign(self.change[1], &mut edits, self.limits.seed)?;
        info.fees[0] = self.raw.assign(self.change[0], &mut edits)?;
        info.outside = complete(lift, &mut edits)?;
        let q = edits.build()?;
        let actual = q.verify()? as i32 - p.score() as i32;
        if actual != info.outside + info.fees.iter().sum::<i32>() || actual > info.delta.unwrap() {
            return Err(format!(
                "invalid joint result {actual} vs {:?} {:?}",
                info.delta, info.fees
            ));
        }
        q.addresses()?;
        Ok(q)
    }
}

#[derive(Clone, Copy)]
pub(super) struct Lift<'a> {
    pub(super) board: &'a Board,
    pub(super) solution: Solution,
    pub(super) inner: usize,
    pub(super) opposite: usize,
}
pub(super) fn complete(lift: Option<Lift>, edits: &mut Edits) -> Result<i32, String> {
    let Some(l) = lift else { return Ok(0) };
    extend(l.board, l.solution, [l.inner, l.opposite + 16], edits)
}
pub(super) fn extend(
    board: &Board,
    solution: Solution,
    omitted: [usize; 2],
    edits: &mut Edits,
) -> Result<i32, String> {
    let mut bill = 0;
    for (m, pair) in board.right.iter().enumerate() {
        let v = solution.mask[16 + m];
        if omitted.contains(&(m + 16)) || v == 0 {
            continue;
        }
        if v == u16::MAX {
            let (axis, line) = decode(board.id)?;
            let [a, b] = line.map(|r| axis.out(r, m));
            edits.q.outputs.swap(a, b);
        } else {
            bill += pair.assign(v, edits, 0)?;
        }
    }
    for (k, pair) in board.left.iter().enumerate() {
        let v = solution.mask[k];
        if !omitted.contains(&k) && v != 0 {
            bill += pair.assign(v, edits)?;
        }
    }
    if bill > 0 {
        return Err("lift exceeded the price of the thirty retained tables".into());
    }
    Ok(bill)
}
pub fn solve(
    problem: &Problem,
    id: usize,
    k: usize,
    m: usize,
    c: Limits,
) -> Result<(Option<Program>, Stats), String> {
    quote(problem, id, [k, m], c, false, None)
}

/// Price arbitrary crossing masks. All other factors used in a lift are
/// restricted to their original reservations. The control keeps the two
/// active factors separate and rejects competing claims on an idle slot.
pub fn quote(
    problem: &Problem,
    id: usize,
    [k, m]: [usize; 2],
    c: Limits,
    apart: bool,
    projection: Option<(&Board, Solution)>,
) -> Result<(Option<Program>, Stats), String> {
    if k >= 16 || m >= 16 || projection.as_ref().is_some_and(|(b, _)| b.id != id) {
        return Err("invalid crossing or projection".into());
    }
    let lift = projection.map(|(board, solution)| Lift {
        board,
        solution,
        inner: k,
        opposite: m,
    });
    let change = if let Some(l) = lift {
        [l.solution.mask[k], l.solution.mask[16 + m]]
    } else if c.hold {
        [0, 0]
    } else {
        [1 << m, 1 << k]
    };
    if !apart {
        let task = Task::new(problem, id, k, m, change, c)?;
        let mut info = Stats::default();
        let result = if let Some(path) = task.explore(&mut info) {
            Some(task.replay(&problem.trace.p, &path, &mut info, lift)?)
        } else {
            None
        };
        return Ok((result, info));
    }
    let t = &problem.trace;
    let (raw, sums) = parts(problem, id, k, m, c, c.free)?;
    let [u, v] = change;
    let mut stats = Stats::default();
    let Some(a) = raw.fixed(u) else {
        return Ok((None, stats));
    };
    let (b, count) = sums.fixed(v, c.settings.states);
    stats.states = count;
    let Some(b) = b else { return Ok((None, stats)) };
    stats.delta = Some(a + b);
    stats.fees = [a, b];
    if a + b > c.budget {
        return Ok((None, stats));
    }
    let mut edits = Edits::new(&t.p);
    sums.assign(v, &mut edits, c.seed)?;
    raw.assign(u, &mut edits)?;
    stats.outside = complete(lift, &mut edits)?;
    let q = edits.build()?;
    if q.verify()? as i32 != t.p.score() as i32 + a + b + stats.outside {
        return Err("separate prices disagree with output".into());
    }
    if q.addresses().is_err() {
        return Ok((None, stats));
    }
    Ok((Some(q), stats))
}
