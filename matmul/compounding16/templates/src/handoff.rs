//! An output pattern can be cheap in one panel and infeasible in another
//! because of an input read just after the cut. Price this exterior demand
//! explicitly. A source may split into a new permanent carrier, absorb a
//! redundant export or generate a downstream copy ahead of time.
mod retime;
use super::{K, N};
use crate::calendar::Calendar;
use crate::carrier::{Cache, Shape};
use crate::emit::{apply, Edit};
use crate::model::{Catalogue, Mode, Order, Pattern};
use crate::outside::{Price, Router};
use crate::solve::{Engine, Settings};
use crate::sweep::{delta, randomize, select, Args, ResultSet, Rng};
use crate::trace::{Tile, Trace};
use serde_json::json;
use sutro16::{Code, Program};
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Kind {
    Split,
    Alias,
    Sum,
    Absorb,
    Prefetch,
    Origin,
    Carry,
}
impl Kind {
    fn incoming(self) -> bool {
        matches!(self, Self::Origin | Self::Carry)
    }
    fn is_raw(self) -> bool {
        !matches!(self, Self::Sum | Self::Carry)
    }
}
#[derive(Clone, Copy, Debug)]
struct End {
    kind: Kind,
    i: usize,
    id: usize,
    z: usize,
    stop: usize,
    reads: i32,
}
#[derive(Clone, Copy)]
struct Action {
    end: End,
    dst: usize,
    rebate: i32,
}
struct Offer {
    retime: Option<retime::Shift>,
    changes: Vec<Action>,
    guard: usize,
    external: i32,
    flips: Vec<(usize, usize)>,
}
impl Offer {
    fn new(changes: Vec<Action>) -> Self {
        let guard = changes.iter().map(|x| x.end.stop).max().unwrap();
        let external = changes.iter().map(|x| x.rebate).sum();
        Self {
            retime: None,
            changes,
            guard,
            external,
            flips: vec![],
        }
    }
    fn priced(mut self, p: Price) -> Self {
        self.external += p.gain;
        self.guard = self.guard.max(p.guard);
        self.flips = p.moves;
        self
    }
    fn patch(&self, t: &mut Tile, cache: &mut Cache, tr: &Trace<'_>) {
        t.paid += self.external;
        if let Some(shift) = self.retime {
            shift.patch(t, tr.p)
        }
        for &(id, z) in &self.flips {
            let (a, b, _) = tr.live[id];
            if a <= t.lo && b > t.hi {
                t.free[tr.p.tiers[id]] += 1;
                t.free[z] -= 1
            }
        }
        for action in &self.changes {
            let end = action.end;
            if end.kind.incoming() {
                t.free[end.z] += 1;
                t.free[action.dst] -= 1;
            }
            if end.kind == Kind::Carry {
                let g = &mut t.groups[end.i];
                g.from.sort_unstable_by_key(|&u| {
                    (
                        if u == end.id {
                            action.dst
                        } else {
                            tr.p.tiers[u]
                        },
                        u,
                    )
                });
                for (j, &u) in g.from.iter().enumerate() {
                    t.parts[g.start + j] = if u == end.id {
                        action.dst
                    } else {
                        tr.p.tiers[u]
                    } as u8;
                }
                continue;
            }
            if end.kind == Kind::Sum {
                t.groups[end.i].dst = action.dst as u8;
                t.lower += action.dst as i32 - end.z as i32;
                continue;
            }
            let raw = &mut t.raw[end.i];
            t.lower -= raw.policy.minimum;
            let mut fixed = raw.policy.initial == 0;
            let mut source = tr.p.tiers[raw.origin];
            match end.kind {
                Kind::Split | Kind::Prefetch => {
                    fixed = false;
                    raw.exits.push(end.id)
                }
                Kind::Absorb => {
                    fixed = true;
                    raw.exits.retain(|&v| v != end.id)
                }
                Kind::Origin => {
                    source = action.dst;
                    // Recreate a fixed source as a new export at its original
                    // tier. Its consumers after the interval are unchanged.
                    if fixed {
                        raw.exits.push(raw.origin);
                        fixed = false;
                    }
                }
                Kind::Alias => {}
                Kind::Sum | Kind::Carry => unreachable!(),
            }
            let mut exits = [0u8; 2];
            for (i, &v) in raw.exits.iter().enumerate() {
                exits[i] = if v == end.id && end.kind != Kind::Origin {
                    action.dst
                } else {
                    tr.p.tiers[v]
                } as u8
            }
            raw.policy = cache.policy(Shape {
                z: source as u8,
                fixed,
                exits,
                jobs: raw.mask.count_ones() as u8,
            });
            t.lower += raw.policy.minimum;
        }
    }
    fn finish(&self, e: &mut Edit, t: &Tile) {
        e.guard = self.guard.max(t.hi);
        if let Some(shift) = self.retime {
            shift.finish(e, t)
        }
        e.flips.clone_from(&self.flips);
        for &(v, _) in &self.flips {
            e.left = e.left.min(v.saturating_sub(N))
        }
        e.details["reroute"] = json!(self.flips);
        let mut events = vec![];
        for x in &self.changes {
            let b = x.end;
            match b.kind {
                Kind::Absorb => e.reuse.push((b.id, t.raw[b.i].origin)),
                Kind::Prefetch => e.remove.push(b.stop - 1),
                Kind::Origin | Kind::Carry => {
                    e.left = e.left.min(b.id.saturating_sub(N));
                    e.flips.push((b.id, x.dst));
                }
                _ => {}
            }
            events.push(json!({"kind":format!("{:?}",b.kind),"id":b.id,"old":b.z,"new":x.dst,"stop":b.stop,"reads":b.reads,"external":x.rebate}));
        }
        e.details["contracts"] = json!(events);
        e.details["before"] = json!(t.paid);
        e.details["external"] = json!(self.external);
    }
}
struct Context<'a> {
    tr: Trace<'a>,
    reads: Vec<Vec<usize>>,
    capacity: Calendar,
    sums: Vec<Vec<usize>>,
}
impl Context<'_> {
    fn list(&self, t: &Tile, mask: usize, router: &mut Router) -> Vec<Offer> {
        let p = self.tr.p;
        let mut price = |a, b, z, d| {
            router.price(
                &self.tr,
                t,
                (a, b),
                (z, d),
                z == d || self.capacity.permits(d, a, b),
            )
        };
        let mut ends = vec![];
        let mut offers = vec![];
        let end = |kind, i, id: usize| {
            let r = &self.reads[id];
            End {
                kind,
                i,
                id,
                z: p.tiers[id],
                stop: self.tr.live[id].1,
                reads: (r.len() - r.partition_point(|&v| v <= t.hi)) as i32,
            }
        };
        for (i, r) in t.raw.iter().enumerate() {
            if r.policy.initial == 0 && r.exits.len() < 2 {
                let b = end(Kind::Split, i, r.origin);
                if mask & 1 != 0 {
                    ends.push(b)
                }
                if mask & 16 != 0 {
                    let op = p.ops[b.stop - 1];
                    if op.code == Code::Copy && op.a == r.origin {
                        let dst = p.tiers[N + b.stop - 1];
                        if dst == b.z || self.capacity.permits(dst, t.hi, b.stop) {
                            let rebate = b.reads * b.z as i32 - (b.reads - 1) * dst as i32;
                            offers.push(Offer::new(vec![Action {
                                end: End {
                                    kind: Kind::Prefetch,
                                    ..b
                                },
                                dst,
                                rebate,
                            }]))
                        }
                    }
                }
            }
            for &id in &r.exits {
                if mask & 2 != 0 {
                    ends.push(end(Kind::Alias, i, id))
                }
                if mask & 8 != 0 {
                    let b = end(Kind::Absorb, i, id);
                    let dst = p.tiers[r.origin];
                    let last = self.tr.live[r.origin].1.max(t.hi);
                    if let Some(rate) = price(last, b.stop, b.z, dst) {
                        let rebate = b.reads * (b.z as i32 - dst as i32);
                        offers.push(
                            Offer::new(vec![Action {
                                end: b,
                                dst,
                                rebate,
                            }])
                            .priced(rate),
                        )
                    }
                }
            }
        }
        if mask & 4 != 0 {
            for (i, g) in t.groups.iter().enumerate() {
                ends.push(end(Kind::Sum, i, g.end))
            }
        }
        let choose = |end: End, dst: usize| Action {
            end,
            dst,
            rebate: if end.kind == Kind::Sum {
                0
            } else {
                (end.z as i32 - dst as i32) * end.reads
            },
        };
        if mask & 64 == 0 {
            for &b in &ends {
                for dst in 1..K.min(b.z + 4) {
                    if b.z == dst {
                        continue;
                    }
                    if let Some(rate) = price(t.hi, b.stop, b.z, dst) {
                        offers.push(Offer::new(vec![choose(b, dst)]).priced(rate))
                    }
                }
            }
        }
        if mask & 32 != 0 {
            for (i, &a) in ends.iter().enumerate() {
                for &b in &ends[..i] {
                    if a.z == b.z
                        || a.z.abs_diff(b.z) > 5
                        || a.i == b.i && a.kind != Kind::Sum && b.kind != Kind::Sum
                    {
                        continue;
                    }
                    let (short, long) = if a.stop <= b.stop { (a, b) } else { (b, a) };
                    if let Some(rate) = price(short.stop, long.stop, long.z, short.z) {
                        offers.push(Offer::new(vec![choose(a, b.z), choose(b, a.z)]).priced(rate))
                    }
                }
            }
        }
        // Mirror the same displacement on the left cut. Pairs trade
        // places over their unmatched prefix. A through move keeps one
        // change of tier across both cuts and routes the unmatched
        // demand around the entire region.
        if mask & (2048 | 4096) != 0 {
            let mut inputs = vec![];
            if mask & 2048 != 0 {
                for (i, r) in t.raw.iter().enumerate() {
                    if r.policy.initial == 0 && r.exits.len() >= 2 {
                        continue;
                    }
                    let id = r.origin;
                    inputs.push(End {
                        kind: Kind::Origin,
                        i,
                        id,
                        z: p.tiers[id],
                        stop: self.tr.live[id].0,
                        reads: self.reads[id].partition_point(|&v| v <= t.lo) as i32,
                    });
                }
            }
            if mask & 4096 != 0 {
                for (i, g) in t.groups.iter().enumerate() {
                    for &id in &g.from {
                        inputs.push(End {
                            kind: Kind::Carry,
                            i,
                            id,
                            z: p.tiers[id],
                            stop: self.tr.live[id].0,
                            reads: 1,
                        })
                    }
                }
            }
            if mask & 16384 != 0 {
                offers.clear();
            }
            for (i, &b) in inputs.iter().enumerate() {
                if mask & (64 | 16384) == 0 {
                    for dst in 1..K.min(b.z + 4) {
                        if b.z == dst {
                            continue;
                        }
                        if let Some(rate) = price(b.stop, t.lo, b.z, dst) {
                            offers.push(Offer::new(vec![choose(b, dst)]).priced(rate))
                        }
                    }
                }
                if mask & 32 != 0 && mask & 16384 == 0 {
                    for &a in &inputs[..i] {
                        if a.z == b.z || a.z.abs_diff(b.z) > 5 || a.kind == b.kind && a.i == b.i {
                            continue;
                        }
                        let (early, late) = if a.stop <= b.stop { (a, b) } else { (b, a) };
                        if let Some(rate) = price(early.stop, late.stop, early.z, late.z) {
                            offers
                                .push(Offer::new(vec![choose(a, b.z), choose(b, a.z)]).priced(rate))
                        }
                    }
                }
                if mask & 8192 != 0 {
                    for &a in &ends {
                        if a.z != b.z || a.kind.is_raw() && b.kind.is_raw() && a.i == b.i {
                            continue;
                        }
                        for dst in b.z.saturating_sub(2).max(1)..K.min(b.z + 3) {
                            if b.z == dst {
                                continue;
                            }
                            let change = price(b.stop, a.stop, b.z, dst);
                            let direct = self.capacity.permits(dst, b.stop, t.lo)
                                && self.capacity.permits(dst, t.hi, a.stop);
                            if let Some(rate) = change.or_else(|| direct.then(Price::default)) {
                                offers.push(
                                    Offer::new(vec![choose(a, dst), choose(b, dst)]).priced(rate),
                                );
                            }
                        }
                    }
                }
            }
        }
        if mask & 4194304 != 0 {
            offers.push(Offer {
                retime: None,
                changes: vec![],
                flips: vec![],
                external: 0,
                guard: t.hi,
            });
        }
        if mask & (32768 | 65536 | 131072 | 262144) != 0 {
            retime::append(self, t, mask, &mut offers);
        }
        // Transfer one spare slot from one tier to another for the
        // entire region. The residual path cannot traverse the open
        // interval or touch its operands. It must route through values
        // that are live across both cuts and the outside timeline.
        if mask & 8388608 != 0 {
            for from in 1usize..=16 {
                if t.free[from] == 0 || self.tr.room[t.hi][from] == 0 {
                    continue;
                }
                for to in from.saturating_sub(2).max(1)..=16.min(from + 2) {
                    if from == to {
                        continue;
                    }
                    if let Some(rate) = router.price(&self.tr, t, (t.lo, t.hi), (from, to), false) {
                        let offer = Offer {
                            retime: None,
                            changes: vec![],
                            flips: vec![],
                            external: 0,
                            guard: t.hi,
                        };
                        offers.push(offer.priced(rate));
                    }
                }
            }
        }
        offers
    }
}
pub(super) struct Proposals {
    pub choices: Vec<(Edit, usize)>,
    pub data: serde_json::Value,
}
pub(super) fn generate(
    p: &Program,
    args: &Args,
    cache: &mut Cache,
    debt: Option<i32>,
) -> Result<Proposals, String> {
    let tr = Trace::new(p)?;
    let mut reads = vec![vec![]; p.tiers.len()];
    for (i, op) in p.ops.iter().enumerate() {
        reads[op.a].push(i + 1);
        if op.code != Code::Copy {
            reads[op.b].push(i + 1)
        }
    }
    let capacity = Calendar::new(&tr.room);
    let mut sums = vec![vec![]; 256];
    if args.contracts & (1048576 | 2097152) != 0 {
        for (id, &tag) in tr.tags.iter().enumerate() {
            if tag >> 31 == 0 {
                sums[(tag >> 16) as usize].push(id);
            }
        }
    }
    let c = Context {
        tr,
        reads,
        capacity,
        sums,
    };
    let mut catalogue = Catalogue::default();
    let mut tiles = vec![];
    for i in 0..=4096 - args.width {
        if let Some(t) = c.tr.extract(i, args.width, cache) {
            let pat = Pattern::from(&t);
            catalogue.insert(pat.clone());
            if args.from <= i && i < args.to {
                tiles.push((t, pat))
            }
        }
    }
    let mut rng = Rng(args.cfg.seed);
    rng.shuffle(&mut tiles);
    let mut engine = Engine::default();
    let mut router = Router::new(
        args.reroute,
        args.contracts & (512 | 2048 | 4096 | 8388608) != 0,
    );
    let mut legal = 0;
    let mut queries = 0;
    let mut raw = 0;
    let mut found = vec![];
    let mut strict = vec![];
    for (t, pat) in &tiles {
        if queries >= args.count {
            break;
        }
        let mut donor = catalogue.candidates(pat, args.distance);
        if donor.is_empty() && args.arm == "donor" {
            continue;
        }
        let mut r = Rng(args.cfg.seed ^ ((t.start + 1) as u64).wrapping_mul(0x84222325cbf29ce4));
        let mut shuffle = Rng(r.next());
        shuffle.shuffle(&mut donor);
        let list = c.list(t, args.contracts, &mut router);
        raw += list.len();
        let mut candidates = vec![];
        for item in list {
            if args.contracts & 256 != 0 && item.flips.is_empty() {
                continue;
            }
            let mut next = t.clone();
            item.patch(&mut next, cache, &c.tr);
            if next.free.iter().any(|&v| v < 0) {
                continue;
            }
            if args.contracts & 1024 != 0
                && !item.flips.iter().any(|&(v, _)| c.tr.live[v].0 <= t.lo)
            {
                continue;
            }
            let benefit = next.ceiling(0) - t.ceiling(0);
            if next.ceiling(args.cfg.extra) >= 0 && benefit >= -args.allowance {
                candidates.push((item, next, benefit))
            }
        }
        if candidates.is_empty() {
            continue;
        }
        legal += candidates.len();
        queries += 1;
        r.shuffle(&mut candidates);
        if args.contracts & 128 != 0 {
            candidates.sort_by_key(|(_, _, b)| -b)
        }
        let mut best = None;
        for (i, (offer, target, _)) in candidates.iter().take(args.tries).enumerate() {
            let route = match args.route.as_str() {
                "direct" => Mode::Direct,
                "reverse" => Mode::Reverse,
                "flex" => Mode::Flexible,
                "cycle" => [Mode::Direct, Mode::Reverse, Mode::Flexible][i % 3],
                _ => return Err("unknown --route".into()),
            };
            let order = match args.arm.as_str() {
                "free" => Order::new(target, pat, t.start, Mode::Any),
                "fixed" => Order::new(target, pat, t.start, Mode::Fixed),
                "self" => Order::new(target, pat, t.start, route),
                "donor" => {
                    let (q, k) = donor[i % donor.len()];
                    Order::new(target, q, k, route)
                }
                "random" => Order::new(target, &randomize(pat, &mut shuffle), t.start, route),
                _ => return Err("unknown --arm".into()),
            };
            if let Some(plan) = engine.search(
                target,
                &order,
                Settings {
                    seed: r.next(),
                    ..args.cfg
                },
            ) {
                if debt.is_some_and(|cost| plan.gain != -cost) {
                    continue;
                }
                let mut edit = Edit::new(target, &plan)?;
                offer.finish(&mut edit, t);
                if plan.gain > 0 {
                    strict.push([t.start, plan.gain as usize])
                }
                let priority = (plan.gain, delta(&plan), usize::MAX - edit.guard);
                if best.as_ref().is_none_or(|(key, _)| priority > *key) {
                    best = Some((priority, edit))
                }
            }
        }
        if let Some(((_, n, _), edit)) = best {
            found.push((edit, n))
        }
    }
    let eligible = found.len();
    let data = json!({"windows":tiles.len(),"catalogue":catalogue.size(),"targets":queries,"offers":raw,"outside":router.data(),"eligible":legal,"proposals":eligible,"strict":strict,"search":engine.stats.json()});
    Ok(Proposals {
        choices: found,
        data,
    })
}
pub fn run(p: &Program, args: &Args, cache: &mut Cache) -> Result<ResultSet, String> {
    let Proposals { choices, mut data } = generate(p, args, cache, None)?;
    let edits = select(choices);
    let q = apply(p, &edits)?;
    data["selected"] = json!(edits.len());
    Ok(ResultSet { q, edits, data })
}
