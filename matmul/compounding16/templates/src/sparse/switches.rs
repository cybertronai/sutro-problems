//! Exchange the remaining work of two rows or two columns. At the cut,
//! every corresponding output must have accumulated the same k set.
//! Rebind live inputs and partial sums there, swap the eventual outputs,
//! and recolor the crossing lifetimes before exposing a candidate.
pub(super) mod color;
mod find;
pub mod pool;
mod relay;
use super::*;
use color::{Coloring, Endpoint};
use find::Turn;

#[derive(Clone, Debug)]
pub struct Params {
    pub axes: usize,
    pub states: usize,
    pub donors: usize,
    pub min_partial: usize,
    pub exact: bool,
    pub identity: bool,
    pub match_arms: bool,
    pub preserve: bool,
    pub open: bool,
    pub locked: bool,
    pub swing: usize,
    pub relay: usize,
    pub relay_kind: usize,
    pub force: bool,
    pub pin: Vec<usize>,
}
impl Default for Params {
    fn default() -> Self {
        Self {
            axes: 3,
            states: 360,
            donors: 0,
            min_partial: 1,
            exact: false,
            identity: false,
            match_arms: false,
            preserve: false,
            open: false,
            locked: false,
            swing: K,
            relay: 0,
            relay_kind: 1,
            force: false,
            pin: vec![],
        }
    }
}
#[derive(Default)]
struct Stats {
    offered: usize,
    attempts: usize,
    eligible: usize,
    nodes: usize,
    limited: usize,
    viable: usize,
    gains: usize,
}
#[derive(Clone)]
struct Alternative {
    turn: Turn,
    map: Vec<(usize, usize)>,
    flips: Vec<(usize, usize)>,
    outputs: Vec<(usize, usize)>,
    moved: usize,
    relay: Option<(usize, usize, usize)>,
    gain: i32,
}
impl Alternative {
    fn apply(&self, p: &Program) -> Result<Program, String> {
        let mut q = p.clone();
        let mut names = (0..p.tiers.len()).collect::<Vec<_>>();
        for &(x, y) in &self.map {
            names[x] = y;
            names[y] = x
        }
        for op in &mut q.ops[self.turn.cut..] {
            op.a = names[op.a];
            op.b = names[op.b]
        }
        for &(x, y) in &self.outputs {
            q.outputs.swap(x, y)
        }
        for &(v, z) in &self.flips {
            q.tiers[v] = z
        }
        if let Some((v, at, z)) = self.relay {
            if v >= N + at || at > q.ops.len() {
                return Err("invalid transfer time".into());
            }
            let new = N + at;
            for op in &mut q.ops[at..] {
                for id in [&mut op.a, &mut op.b] {
                    if *id == v {
                        *id = new
                    } else if *id >= new {
                        *id += 1
                    }
                }
            }
            for id in &mut q.outputs {
                if *id == v {
                    *id = new
                } else if *id >= new {
                    *id += 1
                }
            }
            q.ops.insert(
                at,
                sutro16::Op {
                    code: Code::Copy,
                    a: v,
                    b: v,
                },
            );
            q.tiers.insert(new, z);
        }
        let score = q.verify()?;
        if score as i32 + self.gain != p.score() as i32 {
            return Err("switch price differs from endpoint charge".into());
        }
        q.addresses()?;
        Ok(q)
    }
    fn details(&self) -> Value {
        let u = self.turn;
        json!({"at":u.rank,"cut":u.cut,"axis":u.axis+1,"left":u.a,"right":u.b,"moved":self.moved,
            "relay":self.relay,"map":self.map,"flips":self.flips,"outputs":self.outputs,"gain":self.gain})
    }
}
pub(super) fn search(
    t: &Trace<'_>,
    ix: &Index,
    args: &Args,
    c: &Options,
) -> Result<ResultSet, String> {
    let p = &c.switches;
    if !(1..=3).contains(&p.axes)
        || p.relay > 256
        || p.relay_kind > 3
        || p.states == 0
        || p.donors > 56
        || p.min_partial > 16
        || !p.pin.is_empty() && p.pin.len() != 4
    {
        return Err("invalid row switch parameters".into());
    }
    let mut list = find::all(t, ix, args, c);
    let mut r = Rng(args.cfg.seed);
    let mut stats = Stats {
        offered: list.len(),
        ..Stats::default()
    };
    if c.shuffle {
        r.shuffle(&mut list)
    }
    list.truncate(args.count);
    let mut chosen = None;
    let mut rank = None;
    let mut solver = Coloring::new(t);
    'scan: for u in list {
        for _ in 0..args.tries {
            stats.attempts += 1;
            let Some(base) = u.connect(t, ix, p, &mut r) else {
                continue;
            };
            let Some(items) = base.endpoints(t, ix, p, &mut r) else {
                continue;
            };
            let transfers = relay::options(t, ix, p, u.cut, &items, &mut r);
            for split in transfers
                .into_iter()
                .map(Some)
                .chain((!p.force).then_some(None))
            {
                stats.eligible += 1;
                let Some(result) = solver.solve(
                    t,
                    u.cut,
                    &items,
                    p,
                    &mut r,
                    args.cfg.extra,
                    &mut stats,
                    None,
                    split,
                ) else {
                    continue;
                };
                let mut alt = base.clone();
                alt.flips = result.flips;
                alt.gain = result.gain;
                alt.relay = split
                    .zip(result.relay)
                    .map(|(x, z)| (items[x.index].v, x.at, z));
                if p.identity {
                    alt.map.clear();
                    alt.outputs.clear();
                    alt.moved = 0;
                }
                if alt.map.is_empty() && alt.flips.is_empty() && alt.relay.is_none() {
                    continue;
                }
                stats.viable += 1;
                stats.gains += usize::from(alt.gain > 0);
                let weight = (alt.gain, alt.relay.is_some(), r.next());
                if rank.is_none_or(|old| weight > old) {
                    chosen = Some(alt);
                    rank = Some(weight);
                }
                if c.first {
                    break 'scan;
                }
            }
        }
    }
    let mut data = json!({"sites":stats.offered,"attempts":stats.attempts,"eligible":stats.eligible,
        "search":{"calls":stats.eligible,"expanded":stats.nodes,"limited":stats.limited,"completed":stats.viable},
        "strict":stats.gains,"accepted":usize::from(chosen.is_some())});
    let changed = chosen.is_some();
    let (q, details) = if let Some(x) = chosen {
        let q = x.apply(t.p)?;
        data["at"] = json!(x.turn.rank);
        data["moved"] = json!(x.moved);
        data["tier_changes"] = json!(x.flips.len());
        data["relay"] = json!(x.relay);
        (q, json!([x.details()]))
    } else {
        (t.p.clone(), json!([]))
    };
    Ok(ResultSet {
        q,
        data,
        details,
        changed,
    })
}
