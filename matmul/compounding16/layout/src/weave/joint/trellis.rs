//! Search the two active masks during scheduling. On the first occurrence
//! of an operand or output choice, advance one edge of a binary trellis.
//! Repeated uses must agree. A prefix can survive only if some suffix
//! completes it to a mask that satisfies the other thirty price tables.
use super::{mix, quote, Lift, Limits, Position, Problem, Stats, Task, EVEN};
use crate::weave::{
    factors::project::{Code, Span},
    Projection,
};
use serde_json::{json, Value};
use std::collections::HashMap;
use sutro16::Program;

#[derive(Clone, Copy, Default)]
pub(crate) struct Gate {
    first: u32,
    pub(crate) open: u32,
    future: [u16; 2],
    full: u32,
    ordinary: u32,
    single: u32,
    possible: Span,
    baseline: Span,
    last: bool,
}
pub(crate) type Request = (Option<(u32, usize)>, u32);
impl Gate {
    fn new(task: &Task, code: &Code) -> Vec<Self> {
        let requests = task
            .cuts
            .iter()
            .map(|c| {
                (
                    c.raw.and_then(|i| task.raw.request(i)),
                    c.sums.map_or(0, |i| task.sums.request(i)),
                )
            })
            .collect::<Vec<_>>();
        Self::compile(&requests, code, 31)
    }
    pub(crate) fn compile(requests: &[Request], code: &Code, expected: usize) -> Vec<Self> {
        let mut open = 0;
        let mut v = Vec::new();
        for &(read, sum) in requests {
            let raw = read.map_or(0, |p| p.0);
            let first = (raw | sum) & !open;
            open ^= raw | sum;
            v.push(Self {
                first,
                open,
                full: code.full.reduce(first),
                ordinary: code.ordinary.reduce(first),
                single: code.ordinary.reduce(code.single),
                ..Self::default()
            });
        }
        assert_eq!(open, 0);
        let mut possible = Span::default();
        let mut baseline = Span::default();
        let mut future = [0; 2];
        let mut remaining = 0;
        for (gate, &(read, _)) in v.iter_mut().zip(requests).rev() {
            gate.future = future;
            gate.last = remaining == 0;
            if let Some((b, owner)) = read {
                future[owner] |= b as u16;
            }
            if gate.first != 0 {
                gate.possible = possible;
                gate.baseline = baseline;
                possible.insert(gate.full);
                baseline.insert(gate.ordinary);
                remaining += 1;
            }
        }
        assert_eq!(remaining, expected);
        v
    }
    pub(crate) fn needed(&self, raw: u16) -> u8 {
        let [a, b] = self.future;
        let x = a & !raw | b & raw;
        let y = b & !raw | a & raw;
        u8::from(x != 0) | (u8::from(y != 0) << 1)
    }
}

/// A prefix that can still finish as an ordinary solution or a lone
/// crossing needs its coset modulo the smaller code. All other prefixes
/// need only their coset modulo the full code. In either case the open
/// bits handle repeated product occurrences independently.
#[derive(Clone, Copy, Default)]
pub(crate) struct Prefix {
    pub(crate) mask: u32,
    full: u32,
    ordinary: u32,
    pub(crate) novel: bool,
}
impl Prefix {
    pub(crate) fn group(self) -> u64 {
        if self.novel {
            (1 << 32) | self.full as u64
        } else {
            self.ordinary as u64
        }
    }
    pub(crate) fn branch(&self, g: &Gate, flip: bool) -> Option<Self> {
        self.advance(g, flip, true)
    }
    pub(crate) fn advance(&self, g: &Gate, flip: bool, force: bool) -> Option<Self> {
        if g.first == 0 {
            return (!flip).then_some(*self);
        }
        let mut p = *self;
        if flip {
            p.mask |= g.first;
            p.full ^= g.full;
            p.ordinary ^= g.ordinary;
        }
        if g.possible.reduce(p.full) != 0 {
            return None;
        }
        if !p.novel {
            p.novel =
                g.baseline.reduce(p.ordinary) != 0 && g.baseline.reduce(p.ordinary ^ g.single) != 0;
        }
        (!force || !g.last || p.novel).then_some(p)
    }
}
#[derive(Clone, Copy, Default)]
struct State {
    p: Position,
    prefix: Prefix,
}

fn path(task: &Task, code: &Code, info: &mut Stats) -> Option<(Vec<Position>, u32)> {
    let gates = Gate::new(task, code);
    let mut layers = vec![task
        .raw
        .starts()
        .map(|raw| State {
            p: Position {
                raw,
                ..Position::default()
            },
            prefix: Prefix::default(),
        })
        .to_vec()];
    let mut cache = HashMap::<(u64, u64, u32, u64), usize>::new();
    for (t, (cut, g)) in task.cuts.iter().zip(&gates).enumerate() {
        cache.clear();
        let mut next = Vec::<State>::new();
        for (previous, state) in layers.last().unwrap().iter().enumerate() {
            let p = state.p;
            for flip in [false, true] {
                let Some(prefix) = state.prefix.branch(g, flip) else {
                    continue;
                };
                let change = prefix.mask as u16;
                let need = g.needed(change);
                task.sums.transfer(
                    cut.sums,
                    p.sums,
                    (prefix.mask >> 16) as u16,
                    |sums, bill| {
                        let Some(space) = cut.left(sums) else { return };
                        task.raw
                            .transfer(cut.raw, p.raw, change, space, |mut raw, spend| {
                                if need & 1 != 0 && raw & EVEN == 0
                                    || need & 2 != 0 && raw & (EVEN << 1) == 0
                                {
                                    return;
                                }
                                if need == 0 {
                                    raw = 0;
                                }
                                info.edges += 1;
                                let cost = p.cost + bill + spend;
                                let key = (raw, sums, prefix.mask & g.open, prefix.group());
                                let i = *cache.entry(key).or_insert(next.len());
                                let arrival = State {
                                    p: Position {
                                        raw,
                                        sums,
                                        cost,
                                        previous,
                                    },
                                    prefix,
                                };
                                if i == next.len() {
                                    next.push(arrival);
                                } else if next[i].p.cost > cost {
                                    next[i] = arrival;
                                }
                            })
                    },
                );
            }
        }
        if next.is_empty() {
            return None;
        }
        info.states += next.len();
        info.peak = info.peak.max(next.len());
        let width = task.limits.width;
        if next.len() > width {
            let salt = mix(task.limits.seed ^ t as u64);
            let priority = |v: &State| {
                let p = v.p;
                let need = g.needed(v.prefix.mask as u16);
                let mut estimate = 0;
                for i in 0..2 {
                    if need >> i & 1 != 0 {
                        estimate += (p.raw & (EVEN << i)).trailing_zeros() as i32 / 2;
                    }
                }
                (
                    p.cost * 2 + estimate,
                    mix(salt
                        ^ p.raw
                        ^ p.sums.rotate_left(17)
                        ^ (v.prefix.mask as u64).rotate_left(41)),
                    p.raw,
                    p.sums,
                    v.prefix.mask,
                )
            };
            next.select_nth_unstable_by_key(width, priority);
            info.discarded += next.len() - width;
            next.truncate(width);
        }
        layers.push(next);
    }
    let (mut choice, finish) = layers
        .last()?
        .iter()
        .enumerate()
        .filter(|(_, s)| s.prefix.novel && task.sums.finish(s.p.sums))
        .min_by_key(|(_, s)| s.p.cost)?;
    let delta = finish.p.cost - task.raw.price() - task.sums.price();
    info.delta = Some(delta);
    if delta > task.limits.budget {
        return None;
    }
    let mut path = Vec::new();
    for layer in layers.iter().skip(1).rev() {
        let s = layer[choice];
        path.push(s.p);
        choice = s.p.previous;
    }
    path.reverse();
    Some((path, finish.prefix.mask))
}

pub fn search(
    problem: &Problem,
    projection: &Projection,
    [k, m]: [usize; 2],
    c: Limits,
) -> Result<(Option<Program>, Value), String> {
    let id = projection.board.id;
    if k >= 16 || m >= 16 {
        return Err("invalid crossing".into());
    }
    let code = projection.code(k, m);
    let rank = code.full.rank - code.ordinary.rank;
    let mut report = json!({"rank":rank,"active_rank":code.full.rank,
        "single":code.class,"restricted":projection.restricted, "quotes":[]});
    if (1usize << rank) <= 1 + usize::from(code.class != 0) {
        return Ok((None, report));
    }
    let mut task = Task::new(problem, id, k, m, [0, 0], c)?;
    let mut info = Stats::default();
    let Some((steps, bits)) = path(&task, &code, &mut info) else {
        report["quotes"] = json!([info.report()]);
        return Ok((None, report));
    };
    let (defect, s) = code.lift(bits, c.seed)?;
    if defect == 0 || defect == code.class {
        return Err("lost class exclusion".into());
    }
    task.change = [s.mask[k], s.mask[16 + m]];
    let lift = Lift {
        board: &projection.board,
        solution: s,
        inner: k,
        opposite: m,
    };
    let q = task.replay(&problem.trace.p, &steps, &mut info, Some(lift))?;
    let (control, independent) = quote(problem, id, [k, m], c, true, Some((&projection.board, s)))?;
    let mut quote = info.report();
    quote["class"] = json!(defect);
    quote["products"] = json!(s.flips() * 2);
    quote["active"] = json!([s.mask[k], s.mask[16 + m]]);
    quote["mask"] = json!(&s.mask[..16]);
    quote["outside"] = json!(info.outside);
    quote["apart"] = json!({"delta":independent.delta, "feasible":control.is_some()});
    report["quotes"] = json!([quote]);
    Ok((Some(q), report))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::weave::Settings;

    fn problem() -> (Problem, Projection, Limits) {
        let p = Program::parse(include_str!("../../../../seeds/best_62036.ir")).unwrap();
        let problem = Problem::new(p).unwrap();
        let projection = Projection::new(&problem, 1).unwrap();
        let c = Limits {
            settings: Settings::default(),
            width: 20000,
            budget: 6,
            seed: 0,
            hold: false,
            free: 0,
            sites: 0,
        };
        (problem, projection, c)
    }

    #[test]
    fn adaptive_price_matches_all_fixed_words_without_pruning() {
        let (p, b, c) = problem();
        for [k, m] in [[3, 15], [7, 15], [15, 15]] {
            let code = b.code(k, m);
            let mut prices = Vec::new();
            for bits in code.words() {
                let (defect, s) = code.lift(bits, 0).unwrap();
                let active = s.mask[k] as u32 | ((s.mask[m + 16] as u32) << 16);
                assert!(active == bits || active == !bits);
                if defect == 0 || defect == code.class {
                    continue;
                }
                let task = Task::new(&p, 1, k, m, [s.mask[k], s.mask[m + 16]], c).unwrap();
                let mut n = Stats::default();
                task.explore(&mut n);
                assert_eq!(n.discarded, 0);
                if let Some(price) = n.delta {
                    prices.push(price);
                }
            }
            let task = Task::new(&p, 1, k, m, [0, 0], c).unwrap();
            let mut n = Stats::default();
            let (_, bits) = path(&task, &code, &mut n).unwrap();
            assert_eq!(n.discarded, 0);
            assert_eq!(n.delta, prices.into_iter().min());
            assert_eq!(n.delta, Some(6));
            let (defect, _) = code.lift(bits, 0).unwrap();
            assert_ne!(defect, 0);
            assert_ne!(defect, code.class);
        }
    }

    #[test]
    fn interior_capacity_trade_is_replayed_and_priced() {
        let (p, b, c) = problem();
        let (q, report) = search(&p, &b, [0, 10], c).unwrap();
        let q = q.unwrap();
        let trial = &report["quotes"][0];
        assert_eq!(trial["fees"], json!([2, -1]));
        assert_eq!(trial["apart"]["delta"], 2);
        assert_eq!(trial["products"], 4);
        assert_eq!(q.verify().unwrap(), 62037);
        let ir = q.emit().unwrap();
        assert_eq!(Program::parse(&ir).unwrap(), q);
        assert_eq!(
            sutro16::sha256(&ir),
            "e29848607209f437a31bf32c78f63c6f5d50191c97324e97fd7893b9b26ed5cf"
        );
    }
}
