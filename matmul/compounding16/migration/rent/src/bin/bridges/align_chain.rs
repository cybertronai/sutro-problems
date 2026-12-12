//! Combine several contracted transpositions and short tier changes
//! through the exact release and consumption of physical storage slots.
//! Each raw transposition touches a disjoint set of logical raw inputs.
//! Only reads and final-use cuts change. The arithmetic order stays fixed.
use super::{json, Code, Config, Index, Patch, Plan, Port, Program, Site, Value, N};
use crate::Z;
use std::collections::BTreeSet;

type Names = [u64; 8];
fn mark(mask: &mut Names, key: usize) {
    mask[key / 64] |= 1 << (key % 64);
}
#[derive(Clone, Copy, Debug)]
struct Span {
    z: usize,
    a: usize,
    b: usize,
    units: i8,
}
type Events = Vec<(usize, usize, i8)>;
fn impact(out: &mut Events, z: usize, old: usize, new: usize) {
    if old != new {
        out.push((z, old, 1));
        out.push((z, new, -1));
    }
}
fn intervals(events: &mut [(usize, usize, i8)]) -> Vec<Span> {
    events.sort_unstable();
    let mut load = 0;
    let mut spans = vec![];
    for pair in events.windows(2) {
        let (z, a, r) = pair[0];
        let (w, b, _) = pair[1];
        load += r;
        debug_assert!(z == w || load == 0);
        if a < b && load != 0 {
            spans.push(Span {
                z,
                a,
                b,
                units: load,
            });
        }
    }
    spans
}
#[derive(Clone, Copy, Debug)]
struct Edit {
    at: usize,
    old: usize,
    new: usize,
}
#[derive(Debug)]
struct Action {
    names: Names,
    // Any raw move changes a subtree source or a product input.
    edits: Vec<Edit>,
    // A tier edit is a separate action, never sharing an affected raw name.
    tier: Option<(usize, usize)>,
    effect: Vec<Span>,
    gain: i32,
    roots: [usize; 2],
}
#[derive(Clone, Copy)]
struct PortMove {
    src: Port,
    dst: Port,
    limit: usize,
}
#[derive(Default)]
struct Counts {
    sets: usize,
    pairs: usize,
    swaps: usize,
    redirects: usize,
    shifts: usize,
    filtered: usize,
    tried: usize,
    blocked: usize,
    possible: usize,
    complete: usize,
    clipped: usize,
}
struct Catalog<'a, 'b> {
    t: &'a Index<'b>,
    c: &'a Config,
    prior: Vec<usize>,
    aliases: Vec<Vec<usize>>,
    seen: BTreeSet<(usize, usize, usize)>,
    actions: Vec<Action>,
    counts: Counts,
}
impl Catalog<'_, '_> {
    fn active(&self, port: PortMove, x: usize) -> bool {
        let (a, b, _) = self.t.lives[x];
        let gap = if port.limit == usize::MAX && self.c.align_mode & 16 != 0 {
            0
        } else {
            self.c.align_gap
        };
        x < port.limit && a <= port.dst.at && port.dst.at < b + gap
    }
    fn put(&mut self, roots: [usize; 2], moves: &[PortMove], replace: Option<(usize, usize)>) {
        let t = self.t;
        let mut events = Events::with_capacity(moves.len() * 2);
        let mut gain = 0;
        let mut names = [0; 8];
        let mut edits = Vec::with_capacity(moves.len());
        for (i, u) in moves.iter().enumerate() {
            let PortMove { src, dst, .. } = *u;
            let x = src.src;
            let v = replace.filter(|p| p.0 == i).map_or(x, |p| p.1);
            let name = t.tags[x] as usize % N;
            mark(&mut names, name);
            let (_, end, _) = t.lives[x];
            let after = if src.at + 1 == end {
                self.prior[x]
            } else {
                end
            };
            if x == v {
                impact(&mut events, t.p.tiers[x], end, after.max(dst.at + 1));
            } else {
                debug_assert!(after > 0);
                impact(&mut events, t.p.tiers[x], end, after);
                let b = t.lives[v].1;
                impact(&mut events, t.p.tiers[v], b, b.max(dst.at + 1));
                gain += t.p.tiers[x] as i32 - t.p.tiers[v] as i32;
            }
            if v != dst.src {
                edits.push(Edit {
                    at: dst.at,
                    old: dst.src,
                    new: v,
                });
            }
        }
        let effect = intervals(&mut events);
        if effect.iter().any(|d| d.b - d.a > self.c.align_range) {
            self.counts.filtered += 1;
            return;
        }
        if gain <= 0 && !effect.iter().any(|s| s.units < 0) {
            return;
        }
        if roots[0] == roots[1] {
            debug_assert_eq!(edits.len(), 1);
            let e = edits[0];
            if !self.seen.insert((e.at, e.old, e.new)) {
                return;
            }
            self.counts.redirects += 1;
        } else {
            self.counts.swaps += 1;
        }
        self.actions.push(Action {
            names,
            edits,
            tier: None,
            effect,
            gain,
            roots,
        });
    }
    fn transpose(&mut self, a: &Site, b: &Site) {
        let same = a.at == b.at;
        if same && self.c.align_mode & 9 != 0
            || !same && self.c.align_mode & 2 != 0
            || a.at.abs_diff(b.at) > self.c.align_range
        {
            return;
        }
        self.counts.pairs += 1;
        let mut moves = Vec::with_capacity(a.ports.len() * 2);
        let mut impossible = None;
        let roots = [a.at, b.at];
        for (from, to) in [(a, b), (b, a)] {
            for (&src, &dst) in from.ports.iter().zip(&to.ports) {
                if src.at.abs_diff(dst.at) > self.c.align_range {
                    return;
                }
                let limit = if from.at == src.at {
                    N + from.at
                } else {
                    usize::MAX
                };
                let m = PortMove { src, dst, limit };
                if !self.active(m, src.src) && impossible.replace(moves.len()).is_some() {
                    return;
                }
                moves.push(m);
            }
            if same {
                break;
            }
        }
        if !same && impossible.is_none() {
            self.put(roots, &moves, None);
        }
        if self.c.align_mode & 1 != 0 {
            return;
        }
        for (i, &m) in moves.iter().enumerate() {
            let x = m.src.src;
            if impossible.is_some_and(|j| j != i) || self.t.lives[x].2 == 1 {
                continue;
            }
            let key = self.t.tags[x] as usize % N;
            for k in 0..self.aliases[key].len() {
                let v = self.aliases[key][k];
                if v == x
                    || self.t.p.tiers[v] > self.t.p.tiers[x] + self.c.align_loss
                    || !self.active(m, v)
                {
                    continue;
                }
                if same {
                    self.put(roots, &[m], Some((0, v)));
                } else {
                    self.put(roots, &moves, Some((i, v)));
                }
            }
        }
    }
    fn tier_actions(&mut self) {
        let t = self.t;
        let r = self.c.align_shift;
        for (id, &(a, b, w)) in t.lives.iter().enumerate() {
            let z = t.p.tiers[id];
            if b - a > self.c.align_range {
                continue;
            }
            let mut names = [0; 8];
            if t.tags[id] >> 31 != 0 {
                mark(&mut names, t.tags[id] as usize % N);
            }
            for y in z.saturating_sub(r).max(1)..=(z + r).min(Z - 1) {
                let gain = (z as i32 - y as i32) * w as i32;
                if z == y || gain < -(self.c.align_loss as i32) {
                    continue;
                }
                self.counts.shifts += 1;
                self.actions.push(Action {
                    names,
                    edits: vec![],
                    tier: Some((id, y)),
                    gain,
                    roots: [0; 2],
                    effect: vec![
                        Span { z, a, b, units: -1 },
                        Span {
                            z: y,
                            a,
                            b,
                            units: 1,
                        },
                    ],
                });
            }
        }
    }
}
/// Reverse index from a physical slot at a cut to the actions that
/// release it, or to positive actions that could use that slot.
struct Links {
    n: usize,
    ends: Vec<usize>,
    ids: Vec<usize>,
}
impl Links {
    fn new(n: usize, actions: &[Action], releases: bool) -> Self {
        let mut ends = vec![0usize; n * Z + 1];
        let scan = |visit: &mut dyn FnMut(usize, usize)| {
            for (id, a) in actions.iter().enumerate() {
                if !releases && a.gain <= 0 {
                    continue;
                }
                for d in &a.effect {
                    if (d.units < 0) == releases {
                        for i in d.a..d.b {
                            visit(d.z * n + i, id);
                        }
                    }
                }
            }
        };
        scan(&mut |i, _| ends[i + 1] += 1);
        for i in 1..ends.len() {
            ends[i] += ends[i - 1];
        }
        let mut ids = vec![0; ends[n * Z]];
        let mut cursor = ends.clone();
        scan(&mut |i, id| {
            ids[cursor[i]] = id;
            cursor[i] += 1;
        });
        Self { n, ends, ids }
    }
    fn at(&self, z: usize, cut: usize) -> &[usize] {
        let i = z * self.n + cut;
        &self.ids[self.ends[i]..self.ends[i + 1]]
    }
}

struct Search<'a> {
    c: &'a Config,
    actions: &'a [Action],
    gives: Links,
    takes: Links,
    room: Vec<[i16; Z]>,
    path: Vec<usize>,
    names: Names,
    stats: Counts,
    target: i32,
    cutoff: usize,
    best: Option<(i32, Vec<usize>)>,
}
impl Search<'_> {
    fn compatible(&self, id: usize) -> bool {
        let a = &self.actions[id];
        if self.names.iter().zip(a.names).any(|(x, y)| x & y != 0) {
            return false;
        }
        if let Some((v, _)) = a.tier {
            for &j in &self.path {
                if self.actions[j].tier.is_some_and(|(x, _)| x == v) {
                    return false;
                }
            }
        }
        true
    }
    fn apply(&mut self, id: usize, sign: i8) {
        let a = &self.actions[id];
        for (x, y) in self.names.iter_mut().zip(a.names) {
            *x ^= y;
        }
        for d in &a.effect {
            for cut in &mut self.room[d.a..d.b] {
                cut[d.z] -= i16::from(sign) * i16::from(d.units);
            }
        }
    }
    fn deficit(&self) -> Option<(usize, usize)> {
        let mut selected = None;
        let mut min = usize::MAX;
        for &id in &self.path {
            for d in &self.actions[id].effect {
                if d.units <= 0 {
                    continue;
                }
                for i in d.a..d.b {
                    if self.room[i][d.z] >= 0 {
                        continue;
                    }
                    let count = self.gives.at(d.z, i).len();
                    if count < min {
                        selected = Some((d.z, i));
                        min = count;
                    }
                    if count == 0 {
                        return selected;
                    }
                }
            }
        }
        selected
    }
    /// A feasible but unprofitable exchange can release exactly the
    /// short slot needed for another product or older partial.
    fn consume(&mut self, gain: i32) {
        let mut candidates = vec![];
        for &id in &self.path {
            for d in &self.actions[id].effect {
                if d.units >= 0 {
                    continue;
                }
                for i in d.a..d.b {
                    candidates.extend_from_slice(self.takes.at(d.z, i));
                }
            }
        }
        candidates.sort_unstable();
        candidates.dedup();
        for j in candidates {
            if self.stats.tried >= self.cutoff {
                break;
            }
            if self.compatible(j) {
                self.visit(j, gain);
            }
        }
    }
    fn visit(&mut self, id: usize, prior: i32) {
        let gain = prior + self.actions[id].gain;
        if gain < -(self.c.align_loss as i32) {
            return;
        }
        self.stats.tried += 1;
        self.path.push(id);
        self.apply(id, 1);
        let deeper = self.path.len() < self.c.align_chain;
        if let Some((z, i)) = self.deficit() {
            if deeper {
                let mut count = 0;
                for k in 0..self.gives.at(z, i).len() {
                    if self.stats.tried >= self.cutoff {
                        break;
                    }
                    let j = self.gives.at(z, i)[k];
                    if self.compatible(j) {
                        count += 1;
                        self.visit(j, gain);
                    }
                }
                self.stats.blocked += usize::from(count == 0);
            }
        } else {
            self.stats.possible += 1;
            if gain >= self.target {
                self.stats.complete += 1;
                self.best = Some((gain, self.path.clone()));
                self.target = gain + 1;
            }
            if deeper && self.stats.tried < self.cutoff && gain <= 0 {
                self.consume(gain);
            }
        }
        self.apply(id, -1);
        self.path.pop();
    }
    fn run(&mut self) {
        for (i, a) in self.actions.iter().enumerate() {
            if a.tier.is_some() || a.gain <= 0 && self.c.align_shift == 0 && !self.c.neutral {
                continue;
            }
            if self.stats.tried >= self.c.align_limit {
                break;
            }
            self.cutoff = (self.stats.tried + self.c.nodes).min(self.c.align_limit);
            self.visit(i, 0);
            self.stats.clipped += usize::from(self.stats.tried == self.cutoff);
        }
    }
}
fn restore(
    t: &Index<'_>,
    actions: &[Action],
    path: &[usize],
    gain: i32,
) -> Result<(Patch, Value), String> {
    let moves = || {
        path.iter()
            .flat_map(|&id| actions[id].edits.iter().copied())
    };
    let lo = moves().map(|u| u.at).min().ok_or("no raw exchange")?;
    let hi = moves().map(|u| u.at).max().unwrap() + 1;
    let mut ops = t.p.ops[lo..hi].to_vec();
    for edit in moves() {
        let r = &mut ops[edit.at - lo];
        if r.code == Code::Copy {
            if r.a != edit.old {
                return Err("overlapping capture edits".into());
            }
            r.a = edit.new;
            r.b = edit.new;
        } else if r.a == edit.old {
            r.a = edit.new;
        } else if r.b == edit.old {
            r.b = edit.new;
        } else {
            return Err("overlapping label edits".into());
        }
    }
    let products = || {
        moves()
            .filter(|x| t.p.ops[x.at].code == Code::Mul)
            .map(|x| x.at)
    };
    let first = products().min().unwrap_or(lo);
    let last = products().max().unwrap_or(first);
    let roots = path
        .iter()
        .filter_map(|&id| {
            let a = &actions[id];
            a.tier.is_none().then_some(a.roots)
        })
        .collect::<Vec<_>>();
    let source = t.p.ops[roots[0][0]].a;
    let plan = Plan {
        left: t.chain(first, 0),
        right: t.chain(last, 0),
        extra: None,
        double: None,
        source,
        plain: true,
        rotate: false,
        closed: true,
        split: 152,
        gap: lo,
        invert: false,
        offset: 0,
    };
    let balanced = path
        .iter()
        .filter_map(|&i| actions[i].tier)
        .collect::<Vec<_>>();
    let info = json!({"chain":roots,"tiers":balanced,"rank":[t.rank[first]+1,t.rank[last]+1],"cuts":[lo,hi],"raw":t.tags[source] as usize%N,"saving":gain,"changed":moves().count()});
    let patch = Patch {
        plan,
        lo,
        hi,
        order: (lo..hi).collect(),
        ops,
        tiers: t.p.tiers[N + lo..N + hi].to_vec(),
        saving: gain,
        remote: 0,
        flips: vec![],
        balanced,
    };
    Ok((patch, info))
}
pub(super) fn run(p: &Program, c: &Config) -> Result<(Option<Patch>, Value), String> {
    let t = Index::new(p)?;
    let mut aliases = vec![vec![]; N];
    for (v, &tag) in t.tags.iter().enumerate() {
        if tag >> 31 != 0 {
            aliases[tag as usize % N].push(v);
        }
    }
    let mut catalog = Catalog {
        t: &t,
        c,
        prior: super::cut_prices::previous(&t),
        aliases,
        seen: BTreeSet::new(),
        actions: vec![],
        counts: Counts::default(),
    };
    for (_, sites) in super::sites(&t, c) {
        catalog.counts.sets += 1;
        for (i, a) in sites.iter().enumerate() {
            for b in &sites[..=i] {
                catalog.transpose(a, b);
            }
        }
    }
    if c.align_shift > 0 {
        catalog.tier_actions();
    }
    let mut actions = catalog.actions;
    actions.sort_by_key(|a| (a.tier.is_some(), std::cmp::Reverse(a.gain), a.effect.len()));
    let n = t.free.len();
    let mut s = Search {
        c,
        actions: &actions,
        gives: Links::new(n, &actions, true),
        takes: Links::new(n, &actions, false),
        room: t.free.iter().map(|r| r.map(i16::from)).collect(),
        path: vec![],
        names: [0; 8],
        stats: catalog.counts,
        target: i32::from(!c.neutral),
        cutoff: 0,
        best: None,
    };
    s.run();
    let x = s.stats;
    let mut stats = json!({"groups":x.sets,"pairs":x.pairs,"swaps":x.swaps,"redirects":x.redirects,"tiers":x.shifts,
        "filtered":x.filtered,"tried":x.tried,"blocked":x.blocked,"possible":x.possible,"successful":x.complete,
        "clipped":x.clipped,"limit":x.tried>=c.align_limit});
    if let Some((gain, list)) = s.best {
        let (q, info) = restore(&t, &actions, &list, gain)?;
        stats["move"] = info;
        Ok((Some(q), stats))
    } else {
        Ok((None, stats))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn interval_cancellation_keeps_only_the_net_changes() {
        let mut v = vec![];
        impact(&mut v, 1, 1, 8);
        impact(&mut v, 1, 7, 3);
        impact(&mut v, 2, 6, 9);
        let got = intervals(&mut v)
            .into_iter()
            .map(|x| (x.z, x.a, x.b, x.units))
            .collect::<Vec<_>>();
        assert_eq!(got, [(1, 1, 3, 1), (1, 7, 8, 1), (2, 6, 9, 1)]);
    }
    #[test]
    fn a_recovered_chain_survives_the_full_checker() {
        let p = Program::parse(include_str!("../../../../../seeds/best_62036.ir")).unwrap();
        let c = Config {
            axis: 3,
            align: 2,
            align_chain: 4,
            align_shift: 1,
            align_loss: 1,
            align_gap: 64,
            neutral: true,
            ..Config::default()
        };
        let (patch, stats) = run(&p, &c).unwrap();
        assert!(stats["tried"].as_u64().unwrap() > 0);
        let q = patch.unwrap().apply(&p).unwrap();
        assert_ne!(q.ops, p.ops);
        assert!(q.verify().unwrap() <= p.score());
    }
}
