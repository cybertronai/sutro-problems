//! Joint local instruction permutations and tier assignments. Ranks are
//! implicit in a transitive tournament. A value is live after an event
//! iff it has been produced and a later use exists. This directly handles
//! moving any number of uses of the same captured value past each other.
use crate::sat::{Formula, Lit, NO, YES};
use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};
use sutro16::flow::exterior::{self, Offer};
use sutro16::{Code, Op, Program};
use sutro_copy_search::{Cell, Room};

mod copies;
mod links;
mod prices;
mod stream;
use prices::Prices;
const N: usize = 512;
pub struct Trace {
    pub p: Program,
    live: Vec<(usize, usize, usize)>,
    uses: Vec<Vec<usize>>,
    room: Room,
    tags: Vec<u32>,
    aliases: Vec<Vec<usize>>,
    // The paths are only a way to select remote values. The SAT model
    // accounts for the actual occupancy and cost of every selected value.
    offers: BTreeMap<usize, Vec<Offer>>,
    rent: Option<Prices>,
}
#[derive(Clone, Debug)]
pub struct Bounds {
    pub width: usize,
    pub gap: usize,
    pub radius: usize,
    pub pad: usize,
    pub limit: i32,
    pub cost: i32,
    pub motion: usize,
    pub tiers: usize,
    pub routes: bool,
    pub dense: bool,
    pub sums: bool,
    pub drop: bool,
    pub outer: usize,
    pub allowance: i32,
    pub insert: usize,
    pub require: bool,
    pub rent: usize,
    pub credit: usize,
    pub unit: usize,
    pub stream: bool,
}
impl Default for Bounds {
    fn default() -> Self {
        Self {
            width: 12,
            gap: 3,
            radius: 1,
            pad: 0,
            limit: 500,
            cost: -1,
            motion: 0,
            tiers: 0,
            routes: false,
            dense: false,
            sums: false,
            drop: false,
            outer: 0,
            allowance: 0,
            insert: 0,
            require: false,
            rent: 0,
            credit: 0,
            unit: 1,
            stream: false,
        }
    }
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Edits {
    pub first: usize,
    pub place: Vec<(usize, usize)>,
    pub order: Vec<usize>,
    pub tiers: Vec<(usize, usize)>,
    pub links: Vec<(usize, usize, usize)>,
    pub erase: Vec<usize>,
    pub delta: i32,
}
#[derive(Default, Debug)]
pub struct Stats {
    pub vars: u64,
    pub clauses: u64,
    pub capped: usize,
    pub closed: usize,
    pub wins: usize,
    pub calls: usize,
    pub extended: usize,
    pub extra: usize,
    pub paths: usize,
    pub slots: usize,
    pub skipped: usize,
}
struct Relations {
    first: usize,
    last: usize,
    lt: Vec<Vec<Lit>>,
}
impl Relations {
    fn new(f: &mut Formula, l: usize, r: usize, cfg: &Bounds) -> Self {
        let n = r - l + 1;
        let mut lt = vec![vec![NO; n]; n];
        let mut motion = vec![];
        for i in 0..n {
            for j in i + 1..n {
                let x = if j - i <= cfg.gap {
                    let a = f.var();
                    motion.push(a);
                    -a
                } else {
                    YES
                };
                lt[i][j] = x;
                lt[j][i] = -x;
            }
        }
        // A directed tournament is acyclic iff it has no directed triangle.
        for i in 0..n {
            for j in i + 1..(i + cfg.gap + 1).min(n) {
                for k in j + 1..(j + cfg.gap + 1).min(n) {
                    f.clause(&[-lt[i][j], -lt[j][k], lt[i][k]]);
                    f.clause(&[lt[i][j], lt[j][k], -lt[i][k]]);
                }
            }
        }
        if cfg.motion > 0 {
            let lits = motion.iter().map(|&x| -x).collect::<Vec<_>>();
            f.at_most(&lits, lits.len() as i32 - cfg.motion as i32);
        }
        Self {
            first: l,
            last: r,
            lt,
        }
    }
    fn before(&self, a: usize, b: usize) -> Lit {
        if a.max(b) > self.last || a.min(b) < self.first {
            if a < b {
                YES
            } else {
                NO
            }
        } else {
            self.lt[a - self.first][b - self.first]
        }
    }
    fn read(&self, f: &Formula) -> Vec<usize> {
        let mut order = (self.first..=self.last).collect::<Vec<_>>();
        order.sort_unstable_by(|&a, &b| {
            if a == b {
                Ordering::Equal
            } else if f.get(self.before(a, b)) {
                Ordering::Less
            } else {
                Ordering::Greater
            }
        });
        order
    }
}
#[derive(Default)]
struct Capacity {
    static_cuts: Vec<Vec<(usize, Lit, bool)>>,
    window: Vec<Vec<Vec<Lit>>>,
}
impl Capacity {
    fn outside(&mut self, z: usize, a: usize, b: usize, flag: Lit) {
        if a < b {
            self.static_cuts[z].push((a, flag, true));
            self.static_cuts[z].push((b, flag, false));
        }
    }
    fn post(self, room: &Room, f: &mut Formula, l: usize, rent: Option<&Prices>, stream: bool) {
        let mut caps = BTreeMap::new();
        let mut add = |mut vars: Vec<Lit>, cap: i32| {
            if cap >= vars.len() as i32 {
                return;
            }
            let full = vars.iter().filter(|&&v| v == YES).count() as i32;
            vars.retain(|&v| v != YES && v != NO);
            if cap - full >= vars.len() as i32 {
                return;
            }
            vars.sort_unstable();
            let k = caps.entry(vars).or_insert(cap - full);
            *k = (*k).min(cap - full);
        };
        for (z, mut events) in self.static_cuts.into_iter().enumerate().skip(1) {
            if stream && events.len() >= 64 {
                stream::post(&mut events, z, room, f, rent);
                continue;
            }
            let mut active = BTreeMap::<Lit, usize>::new();
            let mut last = 0;
            events.sort_unstable();
            for (at, x, begin) in events {
                if last < at && !active.is_empty() {
                    let size = active.values().sum::<usize>();
                    let cap = room.minimum(z, last, at, size.min(63));
                    if rent.is_some_and(|p| p.charge(z, last, at) > 0) {
                        // Priced exterior cuts were full in the parent.
                        // The original count is constant between events
                        // and therefore equals the minimum residual room.
                        add(
                            active
                                .iter()
                                .flat_map(|(&k, &n)| std::iter::repeat_n(-k, n))
                                .collect(),
                            (size - cap) as i32,
                        );
                    }
                    if cap < size {
                        add(
                            active
                                .iter()
                                .flat_map(|(&k, &n)| std::iter::repeat_n(k, n))
                                .collect(),
                            cap as i32,
                        );
                    }
                }
                if begin {
                    *active.entry(x).or_insert(0) += 1
                } else {
                    let count = active.get_mut(&x).unwrap();
                    *count -= 1;
                    if *count == 0 {
                        active.remove(&x);
                    }
                }
                last = at;
            }
            assert!(active.is_empty());
        }
        for (z, cuts) in self.window.into_iter().enumerate().skip(1) {
            for (j, vars) in cuts.into_iter().enumerate() {
                add(vars, room.count(z, l + j) as i32)
            }
        }
        for (mut vars, k) in caps {
            vars.sort_unstable_by_key(|x| x.abs());
            f.at_most(&vars, k);
        }
    }
}

impl Trace {
    pub fn new(p: Program) -> Result<Self, String> {
        Self::build(p, false)
    }
    fn build(p: Program, templates: bool) -> Result<Self, String> {
        let tags = p.tags()?;
        let mut aliases = vec![vec![]; N];
        for (v, &tag) in tags.iter().enumerate() {
            if tag >> 31 != 0 {
                aliases[(tag & 511) as usize].push(v)
            }
        }
        let n = p.ops.len();
        let k = p.tiers.iter().copied().max().ok_or("no tiers")?;
        if k >= 30 {
            return Err("unsupported tiers".into());
        }
        let mut room = Room::new(k + 1, n + 1);
        let live = p.lives();
        let mut uses = vec![vec![]; live.len()];
        for (v, &(a, b, w)) in live.iter().enumerate() {
            if w == 0 || a >= b {
                if templates && v >= N && a == b && w == 0 && p.ops[v - N].code == Code::Copy {
                    continue;
                }
                return Err("unread operation".into());
            }
            room.change(
                Cell {
                    a,
                    b,
                    z: p.tiers[v],
                },
                false,
            )
        }
        for (t, op) in p.ops.iter().enumerate() {
            if tags[t + N] >> 31 == 0 && live[t + N].2 != 1 {
                return Err("single-use arithmetic required".into());
            }
            uses[op.a].push(t + 1);
            if op.code != Code::Copy {
                uses[op.b].push(t + 1)
            }
        }
        for &v in &p.outputs {
            uses[v].push(n + 1)
        }
        Ok(Self {
            p,
            tags,
            aliases,
            live,
            uses,
            room,
            offers: BTreeMap::new(),
            rent: None,
        })
    }
    pub fn prepare(
        &mut self,
        cfg: &Bounds,
        starts: &[usize],
        stats: &mut Stats,
    ) -> Result<(), String> {
        self.offers.clear();
        if cfg.outer == 0 {
            return Ok(());
        }
        let pairs = (1..=cfg.radius.min(4))
            .flat_map(|d| (1..=self.room.k - d).map(move |lo| (lo, lo + d)))
            .collect::<Vec<_>>();
        let settings = exterior::Options {
            pairs,
            budget: 390,
            cap: usize::MAX,
            allowance: cfg.allowance,
            windows: starts.iter().map(|&l| (l - 1, l + cfg.width - 1)).collect(),
        };
        let (offers, _) = exterior::collect(&self.p, &settings)?;
        stats.paths += offers.len();
        for path in offers {
            self.offers.entry(path.first + 1).or_default().push(path);
        }
        for paths in self.offers.values_mut() {
            paths.sort_by_key(|s| (std::cmp::Reverse(s.gain), s.flips.len(), s.lo, s.hi));
        }
        Ok(())
    }
    pub fn expand(
        &mut self,
        first: usize,
        cfg: &Bounds,
        stats: &mut Stats,
    ) -> Result<Option<Edits>, String> {
        let last = first + cfg.width - 1;
        if first == 0 || last > self.p.ops.len() {
            return Err("invalid order range".into());
        }
        if cfg.insert > 0 {
            return self.with_templates(first, cfg, stats);
        }
        let mut selected = BTreeSet::new();
        for t in first.saturating_sub(cfg.pad).max(1)..=(last + cfg.pad).min(self.p.ops.len()) {
            let op = self.p.ops[t - 1];
            selected.extend([N + t - 1, op.a, op.b]);
            if cfg.routes && t >= first && t <= last && op.code != Code::Add {
                for arg in [op.a, op.b] {
                    if self.tags[arg] >> 31 == 0 {
                        return Err("partial copy in route model".into());
                    }
                    for &v in &self.aliases[(self.tags[arg] & 511) as usize] {
                        if self.live[v].0 <= last && self.live[v].1 >= first {
                            selected.insert(v);
                        }
                    }
                }
            }
        }
        let mut remote = BTreeMap::<usize, BTreeSet<usize>>::new();
        if let Some(paths) = self.offers.get(&first) {
            for path in paths {
                let extra = path
                    .flips
                    .iter()
                    .filter(|v| !selected.contains(v) && !remote.contains_key(v))
                    .count();
                if remote.len() + extra > cfg.outer {
                    continue;
                }
                for &v in &path.flips {
                    if !selected.contains(&v) {
                        let alternatives = remote.entry(v).or_default();
                        alternatives.extend([path.lo, path.hi]);
                    }
                }
            }
        }
        if let Some(prices) = &self.rent {
            prices.plan(self, (first, last), cfg, &selected, &mut remote);
        }
        stats.extended += usize::from(!remote.is_empty());
        stats.extra += remote.len();
        selected.extend(remote.keys().copied());
        let ids = selected.into_iter().collect::<Vec<_>>();
        let book = |room: &mut Room, flag| {
            for &v in &ids {
                let (a, b, _) = self.live[v];
                if a == b {
                    continue;
                }
                room.change(
                    Cell {
                        z: self.p.tiers[v],
                        a,
                        b,
                    },
                    flag,
                );
            }
        };
        book(&mut self.room, true);
        let result = self.solve(first, last, cfg, &ids, &remote, stats);
        book(&mut self.room, false);
        result
    }
    fn solve(
        &self,
        l: usize,
        r: usize,
        cfg: &Bounds,
        ids: &[usize],
        remote: &BTreeMap<usize, BTreeSet<usize>>,
        stats: &mut Stats,
    ) -> Result<Option<Edits>, String> {
        stats.calls += 1;
        let mut f = Formula::default();
        let order = Relations::new(&mut f, l, r, cfg);
        let mut cost = crate::meter::Meter::new(ids.len() + 2 * cfg.width, cfg.dense);
        let wiring = links::Wiring::new(&mut f, self, ids, cfg, &order);
        if cfg.require {
            let used = ids
                .iter()
                .enumerate()
                .filter(|(_, v)| self.live[**v].2 == 0)
                .map(|(i, _)| -wiring.sites[i].erase)
                .collect::<Vec<_>>();
            f.clause(&used);
        }
        let mut limit = (cfg.cost - wiring.baseline) * cfg.unit as i32;
        let mut caps = Capacity {
            window: vec![vec![vec![]; r - l + 1]; self.room.k + 1],
            static_cuts: vec![vec![]; self.room.k + 1],
        };
        let mut choice = vec![];
        let mut modified = vec![];
        for (i, &v) in ids.iter().enumerate() {
            let (a, b, w) = self.live[v];
            let base = self.p.tiers[v];
            let site = &wiring.sites[i];
            let alive = (l..=r)
                .map(|t| site.live(&mut f, &order, t, a))
                .collect::<Vec<_>>();
            let mut zs = vec![];
            let first_z = if w == 0 {
                1
            } else {
                base.saturating_sub(cfg.radius).max(1)
            };
            let (low, high) = if let Some(options) = remote.get(&v) {
                (*options.first().unwrap(), *options.last().unwrap())
            } else {
                (first_z, (base + cfg.radius).min(self.room.k))
            };
            for z in low..=high {
                if remote.get(&v).is_some_and(|options| !options.contains(&z)) {
                    continue;
                }
                if a < l && self.room.end(z, a) < l.min(b) {
                    continue;
                }
                if b > r && self.room.end(z, a.max(r)) < b {
                    continue;
                }
                if a <= r && b >= l && self.room.count(z, l) == 0 {
                    continue;
                }
                zs.push(z)
            }
            if !zs.contains(&base) {
                return Err("parent lost storage".into());
            }
            let external = |z| {
                self.rent.as_ref().map_or(0, |p| {
                    p.charge(z, a, b.min(l)) + p.charge(z, a.max(r + 1), b)
                })
            };
            let charge = |z| cfg.unit * z * site.work + external(z);
            let minimum = zs.iter().copied().map(charge).min().unwrap();
            limit += (cfg.unit * base * w + external(base)) as i32 - minimum as i32;
            let mut vars = vec![];
            for z in zs.iter().copied() {
                let x = if zs.len() == 1 {
                    YES
                } else if z == base {
                    -f.var()
                } else {
                    f.var()
                };
                if z == base && x != YES {
                    modified.push(x);
                    f.clause(&[-site.erase, x]);
                }
                choice.push((i, z, x));
                vars.push(x);
                cost.pay(i, x, charge(z) - minimum);
                if site.raw() {
                    for edge in &site.extra {
                        if z > edge.baseline {
                            let pay = f.and(x, edge.flag);
                            cost.pay(
                                ids.len() + 2 * (edge.at - l) + edge.port,
                                pay,
                                (z - edge.baseline) * cfg.unit,
                            );
                        }
                    }
                }
                caps.outside(z, a, l.min(b), x);
                caps.outside(z, a.max(r + 1), b, x);
                for (j, &live) in alive.iter().enumerate() {
                    if live != NO {
                        let y = f.and(x, live);
                        caps.window[z][j].push(y)
                    }
                }
            }
            f.one_of(&vars);
        }
        caps.post(&self.room, &mut f, l, self.rent.as_ref(), cfg.stream);
        if cfg.tiers > 0 {
            f.at_most(&modified, modified.len() as i32 - cfg.tiers as i32)
        }
        cost.post(&mut f, limit);
        stats.vars += f.vars as u64;
        stats.clauses += f.clauses as u64;
        match f.solve(cfg.limit)? {
            None => {
                stats.capped += 1;
                Ok(None)
            }
            Some(false) => {
                stats.closed += 1;
                Ok(None)
            }
            Some(true) => {
                let mut tiers = vec![];
                let mut delta = 0;
                let mut external_delta = 0i64;
                for (i, z, x) in choice {
                    if !f.get(x) {
                        continue;
                    }
                    let v = ids[i];
                    delta += (z * wiring.sites[i].changed(&f)) as i32
                        - (self.p.tiers[v] * self.live[v].2) as i32;
                    if z != self.p.tiers[v] {
                        tiers.push((v, z));
                        if let Some(prices) = &self.rent {
                            let (a, b, _) = self.live[v];
                            let fee = |tier| {
                                prices.charge(tier, a, b.min(l))
                                    + prices.charge(tier, a.max(r + 1), b)
                            };
                            external_delta += fee(z) as i64 - fee(self.p.tiers[v]) as i64;
                        }
                    }
                }
                let (links, erase) = wiring.recipe(&self.p, &f, ids);
                if external_delta != 0 {
                    return Err("exterior cost shifted".into());
                }
                if delta > cfg.cost {
                    return Err("cost encoding mismatch".into());
                }
                stats.wins += 1;
                Ok(Some(Edits {
                    first: l,
                    place: vec![],
                    order: order.read(&f),
                    links,
                    erase,
                    tiers,
                    delta,
                }))
            }
        }
    }
}
impl Edits {
    pub fn apply(&self, p: &Program) -> Result<Program, String> {
        if !self.place.is_empty() {
            let expanded = copies::insert(p, &self.place)?;
            let mut r = self.clone();
            r.place.clear();
            r.delta -= expanded.score() as i32 - p.score() as i32;
            return r.apply(&expanded);
        }
        if self.first == 0
            || self.order.is_empty()
            || self.first > p.ops.len()
            || self.order.len() > p.ops.len() + 1 - self.first
        {
            return Err("invalid edit interval".into());
        }
        let mut sorted = self.order.clone();
        sorted.sort_unstable();
        if sorted.iter().enumerate().any(|(i, &t)| self.first + i != t)
            || self
                .tiers
                .iter()
                .any(|&(v, z)| v >= p.tiers.len() || !(1..=31).contains(&z))
            || self.links.iter().any(|&(t, slot, v)| {
                t < self.first
                    || t >= self.first + self.order.len()
                    || slot > 1
                    || v >= p.tiers.len()
                    || slot == 1 && p.ops[t - 1].code == Code::Copy
            })
            || self.erase.iter().any(|&v| {
                v < N + self.first - 1
                    || v >= N + self.first - 1 + self.order.len()
                    || p.ops[v - N].code != Code::Copy
            })
        {
            return Err("malformed edit".into());
        }
        let mut change = p.tiers.clone();
        for &(v, z) in &self.tiers {
            change[v] = z
        }
        let mut remap = vec![usize::MAX; p.tiers.len()];
        for (v, x) in remap[..N].iter_mut().enumerate() {
            *x = v;
        }
        let mut source = p.ops.clone();
        for &(t, port, v) in &self.links {
            let op = &mut source[t - 1];
            if port == 0 {
                op.a = v;
                if op.code == Code::Copy {
                    op.b = v
                }
            } else {
                op.b = v
            }
        }
        let mut tiers = change[..N].to_vec();
        let mut ops = Vec::with_capacity(source.len());
        let seq = (1..self.first)
            .chain(self.order.iter().copied())
            .chain(self.first + self.order.len()..=source.len());
        for t in seq {
            let v = N + t - 1;
            if self.erase.contains(&v) {
                continue;
            }
            let op = source[t - 1];
            if remap[op.a] == usize::MAX || remap[op.b] == usize::MAX {
                return Err("unavailable source".into());
            }
            remap[v] = tiers.len();
            tiers.push(change[v]);
            ops.push(Op {
                a: remap[op.a],
                b: remap[op.b],
                code: op.code,
            });
        }
        let q = Program {
            ops,
            tiers,
            outputs: p.outputs.iter().map(|&v| remap[v]).collect(),
        };
        if q.verify()? as i32 != p.score() as i32 + self.delta {
            return Err("rebuild score mismatch".into());
        }
        q.addresses()?;
        Ok(q)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sutro_copy_search::Mt;
    fn seed() -> Program {
        Program::parse(include_str!("../../seeds/best_62036.ir")).unwrap()
    }
    #[test]
    fn ablation() {
        let mut t = Trace::new(seed()).unwrap();
        for (sum, route, gap, radius, expect) in [
            (true, true, 6, 2, true),
            (false, true, 6, 2, false),
            (true, false, 6, 2, true),
            (true, true, 0, 2, false),
            (true, true, 6, 0, false),
        ] {
            let cfg = Bounds {
                width: 19,
                gap,
                radius,
                limit: 0,
                sums: sum,
                drop: route,
                routes: route,
                ..Default::default()
            };
            let mut stats = Stats::default();
            let e = t.expand(1785, &cfg, &mut stats).unwrap();
            assert_eq!(e.is_some(), expect);
            assert_eq!(stats.capped, 0);
            if let Some(e) = e {
                assert!(e.apply(&t.p).unwrap().verify().unwrap() < 62036);
                assert!(!e.links.is_empty() && !e.tiers.is_empty());
            }
        }
    }
    #[test]
    fn remove_copy() {
        // A redundant transfer before the first product. Disable ordering
        // and tier changes so any strict saving must use read redirection.
        let mut p = seed();
        let old = p.ops[0].a;
        for op in &mut p.ops {
            if op.a >= N {
                op.a += 1
            }
            if op.b >= N {
                op.b += 1
            }
        }
        for v in &mut p.outputs {
            *v += 1
        }
        p.ops[0].a = N;
        p.ops.insert(
            0,
            Op {
                code: Code::Copy,
                a: old,
                b: old,
            },
        );
        p.tiers.insert(N, 24);
        assert_eq!(p.verify().unwrap(), 62060);
        let mut t = Trace::new(p).unwrap();
        let cfg = Bounds {
            width: 2,
            radius: 0,
            gap: 0,
            limit: 0,
            cost: -24,
            routes: true,
            drop: true,
            ..Default::default()
        };
        let e = t.expand(1, &cfg, &mut Stats::default()).unwrap().unwrap();
        assert_eq!(e.erase, vec![N]);
        assert_eq!(e.apply(&t.p).unwrap(), seed());
    }
    #[test]
    fn old_graph_is_feasible() {
        let mut t = Trace::new(seed()).unwrap();
        let mut rng = Mt::native(9671);
        for i in 0..50 {
            let cfg = Bounds {
                width: 3 + rng.below(10),
                radius: rng.below(2),
                gap: rng.below(6),
                pad: rng.below(3),
                cost: 0,
                limit: 0,
                routes: i % 2 == 0,
                drop: i % 4 == 0,
                sums: i % 3 != 0,
                ..Default::default()
            };
            let l = match i {
                0 => 1,
                1 => t.p.ops.len() + 1 - cfg.width,
                _ => 1 + rng.below(t.p.ops.len() + 1 - cfg.width),
            };
            let edits = t.expand(l, &cfg, &mut Stats::default()).unwrap().unwrap();
            edits.apply(&t.p).unwrap();
        }
    }
    #[test]
    fn exact_tournament() {
        // Independently enumerate all permutations up to size six. Every
        // inversion must be in range and every required edge must survive.
        fn all(a: &mut [usize], i: usize, seen: &mut Vec<Vec<usize>>) {
            if i == a.len() {
                seen.push(a.to_vec());
                return;
            }
            for j in i..a.len() {
                a.swap(i, j);
                all(a, i + 1, seen);
                a.swap(i, j)
            }
        }
        let mut a = [1, 2, 3, 4, 5, 6];
        let mut permutations = vec![];
        all(&mut a, 0, &mut permutations);
        for gap in 1..=5 {
            let cfg = Bounds {
                width: 6,
                gap,
                ..Default::default()
            };
            let mut f = Formula::default();
            let r = Relations::new(&mut f, 1, 6, &cfg);
            f.clause(&[r.before(2, 5)]);
            let mut expected = BTreeSet::new();
            for p in &permutations {
                let ok = p
                    .iter()
                    .enumerate()
                    .all(|(i, &x)| p[i + 1..].iter().all(|&y| x <= y + gap && (x, y) != (5, 2)));
                if ok {
                    expected.insert(p.clone());
                }
            }
            while f.solve(0).unwrap() == Some(true) {
                let p = r.read(&f);
                assert!(expected.remove(&p));
                f.clause(
                    &p.windows(2)
                        .map(|w| -r.before(w[0], w[1]))
                        .collect::<Vec<_>>(),
                );
            }
            assert!(expected.is_empty());
        }
    }
}
