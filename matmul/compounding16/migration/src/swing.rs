//! Force a product, reduction or nearby input capture to move, then
//! search for a new allocation in the surrounding region. Temporarily
//! overloaded tiers are allowed only while pricing. No invalid program
//! leaves this module. Each two-tier subproblem is solved integrally.
mod excise;
mod feed;
mod flow;
mod pack;
mod paths;
mod pin;
mod rotate;
mod route;
mod stage;
mod tail;

use crate::trace::{Life, Trace, N, TIERS};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use sutro16::{Code, Program};
use sutro_copy_search::Mt;

#[derive(Clone, Debug)]
pub(super) struct Settings {
    pub count: usize,
    pub pad: usize,
    pub span: usize,
    pub mode: usize,
    pub depth: usize,
    pub pin: usize,
    pub feed: usize,
    pub tail: usize,
    pub paths: usize,
    pub flex: usize,
    pub margin: usize,
    pub exact: bool,
    pub pack: bool,
}
impl Default for Settings {
    fn default() -> Self {
        Self {
            count: 0,
            pad: 24,
            span: 9,
            mode: 0,
            depth: 2,
            pin: 0,
            feed: 0,
            tail: 0,
            paths: 0,
            flex: 0,
            margin: 6,
            exact: false,
            pack: false,
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct Motion {
    rank: usize,
    at: usize,
    width: usize,
    by: i32,
    pinned: Option<pin::Order>,
    feed: Option<feed::Feed>,
    route: Option<route::Route>,
    rotate: Option<rotate::Rotate>,
    stage: bool,
    excise: Option<excise::Excise>,
    tail: Option<tail::Change>,
}
impl Motion {
    fn bounds(&self) -> (usize, usize) {
        if let Some(o) = self.pinned {
            return (o.lo, o.lo + o.n);
        }
        if let Some(r) = self.rotate {
            return (r.early, r.late + 1);
        }
        if self.width == 0 && self.excise.is_none() {
            return (self.at, self.at + 1);
        }
        if let Some(d) = self.excise {
            return (d.at, d.last);
        }
        let next = (self.at as i32 + self.by) as usize;
        (self.at.min(next), self.at.max(next) + self.width)
    }
    fn region(&self, p: &Program, margin: usize) -> Option<(usize, usize)> {
        let (begin, end) = self.bounds();
        let limit = 32usize - usize::from(self.stage);
        let extra = limit.checked_sub(end - begin)?;
        let lo = begin.saturating_sub(margin.min(extra / 2));
        let hi = (end + margin).min(lo + limit).min(p.ops.len());
        Some((lo, hi))
    }
    fn op(&self, p: &Program, i: usize) -> sutro16::Op {
        let mut op = p.ops[i];
        if let Some(r) = self.rotate {
            r.edit(i, &mut op);
        }
        if let (Some(route), Some(order)) = (self.route, self.pinned) {
            route.edit(i - order.lo, &mut op);
        }
        if let Some(d) = self.excise {
            d.edit(p, i, &mut op);
        }
        if let Some(f) = self.feed {
            f.edit(i, &mut op)
        }
        op
    }
    fn install(&mut self, p: &Program, order: pin::Order) {
        if let Some(r) = &mut self.route {
            r.finish(p, order, self.stage);
        }
        self.pinned = Some(order);
    }
    fn sequence(&self) -> Vec<usize> {
        let (lo, hi) = self.bounds();
        if let Some(o) = self.pinned {
            return o.seq[..o.n].iter().map(|&j| lo + j as usize).collect();
        }
        let mut order = (lo..hi).collect::<Vec<_>>();
        if self.by > 0 {
            order.rotate_left(self.width)
        } else {
            order.rotate_right(self.width)
        }
        order
    }
    fn allowed(&self, p: &Program) -> bool {
        if self.at as i32 + self.by < 0 {
            return false;
        }
        let (lo, hi) = self.bounds();
        if hi > p.ops.len() {
            return false;
        }
        let mid = if self.by > 0 {
            self.at + self.width
        } else {
            self.at
        };
        p.ops[mid..hi]
            .iter()
            .all(|op| ![op.a, op.b].iter().any(|&v| (lo + N..mid + N).contains(&v)))
    }
    #[cfg(test)]
    fn materialize(&self, p: &Program, edits: &[(usize, usize)]) -> Program {
        materialize(p, [(*self, edits)])
    }
}
fn materialize<'a>(
    p: &Program,
    offers: impl IntoIterator<Item = (Motion, &'a [(usize, usize)])>,
) -> Program {
    let mut out = p.clone();
    let mut id = (0..p.tiers.len()).collect::<Vec<_>>();
    let mut tiers = p.tiers.clone();
    for (motion, edits) in offers {
        for &(v, z) in edits {
            tiers[v] = z
        }
        let (lo, _) = motion.bounds();
        for (i, j) in motion.sequence().into_iter().enumerate() {
            out.ops[lo + i] = motion.op(p, j);
            id[j + N] = lo + i + N;
        }
    }
    for (v, z) in tiers.into_iter().enumerate() {
        out.tiers[id[v]] = z;
    }
    for op in &mut out.ops {
        op.a = id[op.a];
        op.b = id[op.b];
    }
    for v in &mut out.outputs {
        *v = id[*v]
    }
    out
}
/// Identify changed lifetimes in the original SSA numbering. Changing
/// the last use of a raw value can expose a different final reader.
fn refresh(t: &Trace<'_>, m: Motion) -> BTreeMap<usize, Life> {
    let (lo, hi) = m.bounds();
    let mut changed = BTreeMap::new();
    for (j, i) in m.sequence().into_iter().enumerate() {
        if m.excise.is_some_and(|d| d.at == i) {
            // Reserve the last tick as a hole until compaction.
            changed.insert(N + i, (hi, hi, 0));
            continue;
        }
        let op = m.op(t.p, i);
        let tick = lo + j + 1;
        changed.entry(N + i).or_insert(t.life[N + i]).0 = tick;
        for v in [op.a, op.b] {
            if t.life[v].1 <= hi {
                changed.entry(v).or_insert(t.life[v]).1 = tick;
            }
        }
    }
    if let Some(d) = m.excise {
        changed.entry(d.src).or_insert(t.life[d.src]).2 = d.count(d.src, t.life[d.src].2);
    }
    if let Some(r) = m.route {
        for v in [r.src, r.dst()] {
            changed.entry(v).or_insert(t.life[v]).2 = r.count(v, t.life[v].2);
        }
    }
    if let Some(f) = m.feed {
        for v in [f.old, f.new] {
            changed.entry(v).or_insert(t.life[v]).2 = f.count(v, t.life[v].2);
        }
    }
    changed.retain(|&v, life| *life != t.life[v]);
    changed
}
type Room = [i8; TIERS];
#[derive(Clone, Copy, Debug)]
struct Item {
    v: usize,
    a: usize,
    b: usize,
    tier: usize,
    reads: usize,
}
#[derive(Clone)]
struct Window {
    items: Vec<Item>,
    room: Vec<Room>,
    cost: i32,
    outside: Vec<(usize, usize)>,
}
impl Window {
    fn new(t: &Trace<'_>, m: Motion, pad: usize) -> Self {
        let (lo, hi) = m.bounds();
        let a = lo.saturating_sub(pad);
        let b = (hi + pad).min(t.free.len() - 1);
        let mut room = t.free[a..b].to_vec();
        let changed = refresh(t, m);
        for (&v, &life) in &changed {
            for ((u, w, _), k) in [(t.life[v], 1), (life, -1)] {
                let z = t.p.tiers[v];
                for row in &mut room[u.max(a) - a..w.min(b) - a] {
                    row[z] += k
                }
            }
        }
        let first = if a == 0 { 0 } else { N + a - 1 };
        let mut items = vec![];
        for v in first..(N + b - 1).min(t.life.len()) {
            if m.tier(t, v) != t.p.tiers[v] {
                continue;
            }
            let (u, w, reads) = changed.get(&v).copied().unwrap_or(t.life[v]);
            if reads > 0 && u >= a && w <= b {
                items.push(Item {
                    v,
                    a: u - a,
                    b: w - a,
                    tier: t.p.tiers[v],
                    reads,
                });
            }
        }
        let mut out = Self {
            items,
            room,
            outside: vec![],
            cost: m
                .feed
                .map_or(0, |f| t.p.tiers[f.new] as i32 - t.p.tiers[f.old] as i32),
        };
        if let Some(d) = m.excise {
            out.cost += d.price(t);
        }
        if let Some(r) = m.route {
            out.cost += r.price(t);
        }
        if let Some(c) = m.tail {
            for (v, z) in c.edits() {
                let (u, w, n) = changed.get(&v).copied().unwrap_or(t.life[v]);
                let old = t.p.tiers[v];
                out.cost += (z as i32 - old as i32) * n as i32;
                for row in &mut out.room[u.clamp(a, b) - a..w.clamp(a, b) - a] {
                    row[old] += 1;
                    row[z] -= 1;
                }
                out.outside.push((v, z));
            }
        }
        if let Some(o) = m.pinned {
            for i in 0..out.items.len() {
                let v = out.items[i];
                if !(lo + N..hi + N).contains(&v.v) {
                    continue;
                }
                let z = o.tiers[v.v - lo - N] as usize;
                if z != 0 && z != v.tier {
                    let delta = (z as i32 - v.tier as i32) * v.reads as i32;
                    out.apply(delta, &[(i, z)]);
                }
            }
        }
        out
    }
    fn apply(&mut self, cost: i32, changes: &[(usize, usize)]) {
        self.cost += cost;
        for &(i, z) in changes {
            let v = &mut self.items[i];
            for r in &mut self.room[v.a..v.b] {
                r[v.tier] += 1;
                r[z] -= 1
            }
            v.tier = z;
        }
    }
    fn overloads(&self) -> Vec<usize> {
        (1..TIERS)
            .filter(|&z| self.room.iter().any(|r| r[z] < 0))
            .collect()
    }
    fn edits(&self, p: &Program) -> Vec<(usize, usize)> {
        self.items
            .iter()
            .filter(|v| p.tiers[v.v] != v.tier)
            .map(|v| (v.v, v.tier))
            .chain(self.outside.iter().copied())
            .collect()
    }
    fn price(&self, depth: usize, stats: &mut Counts) -> Option<Self> {
        let bad = self.overloads();
        if bad.is_empty() {
            return Some(self.clone());
        }
        if depth == 0 || bad.len() > 2 * depth {
            return None;
        }
        let z = bad[0];
        let mut best = None::<Self>;
        let mut offers = vec![];
        for w in 1..=12.max(z + 2).min(TIERS - 1) {
            if w == z || self.room.iter().any(|r| r[z] + r[w] < 0) {
                continue;
            }
            // If each remaining solve has to remove two conflicts,
            // spending one solve on an unaffected tier cannot help.
            let fixed = 1 + usize::from(bad.contains(&w));
            if bad.len() - fixed > 2 * (depth - 1) {
                continue;
            }
            stats.flows += 1;
            let Some((cost, changes)) = flow::solve(&self.items, &self.room, z.min(w), z.max(w))
            else {
                continue;
            };
            offers.push((cost, changes));
        }
        offers.sort_by_key(|(cost, edits)| (*cost, edits.len()));
        // All pairs with this conflict were priced. Limit only the
        // continuation among several alternative partial repairs.
        for (cost, changes) in offers.into_iter().take(3) {
            let mut next = self.clone();
            next.apply(cost, &changes);
            if let Some(q) = next.price(depth - 1, stats) {
                if best.as_ref().is_none_or(|x| q.cost < x.cost) {
                    best = Some(q)
                }
            }
        }
        best
    }
}

#[derive(Default)]
struct Counts {
    flows: usize,
    tried: usize,
    feasible: usize,
    free: usize,
    scheduled: usize,
}
fn motions(t: &Trace<'_>, s: &Settings, sites: &[usize], target: i32, rng: &mut Mt) -> Vec<Motion> {
    let p = t.p;
    let products = p
        .ops
        .iter()
        .enumerate()
        .filter(|(_, op)| op.code == Code::Mul)
        .map(|(i, _)| i)
        .collect::<Vec<_>>();
    if (12..=14).contains(&s.mode) {
        return stage::candidates(t, s, &products, sites, rng);
    }
    if s.mode == 11 {
        return rotate::candidates(t, s, &products, sites, rng);
    }
    if (8..=9).contains(&s.mode) {
        return route::candidates(t, s, &products, sites, target, rng);
    }
    if (5..=7).contains(&s.mode) {
        return excise::candidates(t, s, &products, sites, rng);
    }
    let mut anchors = sites.to_vec();
    if anchors.is_empty() {
        anchors = (1..=products.len()).collect();
        rng.shuffle(&mut anchors);
        anchors.truncate(s.count.max(16));
    }
    let mut list = vec![];
    if s.mode == 10 {
        if s.pin == 0 || s.flex == 0 {
            return vec![];
        }
        return anchors
            .into_iter()
            .take(s.count)
            .filter_map(|rank| {
                let &at = products.get(rank.wrapping_sub(1))?;
                Some(Motion {
                    rank,
                    at,
                    width: 0,
                    by: 0,
                    pinned: None,
                    feed: None,
                    route: None,
                    rotate: None,
                    stage: false,
                    excise: None,
                    tail: None,
                })
            })
            .collect();
    }
    for rank in anchors {
        let Some(&v) = products.get(rank.wrapping_sub(1)) else {
            continue;
        };
        let first = t.life[N + v].1 - 1;
        let mut tasks = vec![];
        if (s.mode == 0 || s.mode == 1) && first == v + 1 && p.ops[first].code == Code::Add {
            tasks.push((v, 2));
        }
        if s.mode == 0 || s.mode == 2 {
            tasks.push((v, 1));
        }
        if (s.mode == 0 || s.mode == 3) && first < p.ops.len() {
            tasks.push((first, 1));
        }
        if s.mode == 4 {
            for id in [p.ops[v].a, p.ops[v].b] {
                if id >= N && v + N - id <= s.span * 2 {
                    tasks.push((id - N, 1))
                }
            }
        }
        for (at, width) in tasks {
            for by in -(s.span as i32)..=s.span as i32 {
                if by == 0 || target != 0 && target.signum() != by.signum() {
                    continue;
                }
                if s.exact && target != 0 && by != target {
                    continue;
                }
                let candidate = Motion {
                    rank,
                    at,
                    width,
                    by,
                    pinned: None,
                    feed: None,
                    route: None,
                    rotate: None,
                    stage: false,
                    excise: None,
                    tail: None,
                };
                if candidate.allowed(p)
                    || s.pin > 0 && at as i32 + by >= 0 && candidate.bounds().1 <= p.ops.len()
                {
                    let penalty = if target == 0 {
                        0
                    } else {
                        (target - by).unsigned_abs()
                    };
                    list.push(((penalty, rng.seed32()), candidate));
                }
            }
        }
    }
    list.sort_unstable_by_key(|x| x.0);
    list.into_iter().take(s.count).map(|x| x.1).collect()
}
pub(super) fn sweep(p: &Program, c: &crate::Config, seed: u32) -> Result<(Program, Value), String> {
    let t = Trace::new(p)?;
    let mut rng = Mt::native(seed ^ 0x73c2d511);
    let s = &c.swing;
    let mut stats = Counts::default();
    let mut offers = vec![];
    let mut cases = Vec::new();
    let mut variants = vec![];
    let ports = tail::Index::new(&t, s);
    let candidates = motions(&t, s, &c.sites, c.cohort.pivot, &mut rng);
    let links = paths::Paths::new(&t, s, &candidates)?;
    let mut path_count = 0usize;
    for m in candidates {
        variants.extend(feed::expand(&t, m, s, &mut rng));
        if let Some(index) = &ports {
            index.expand(&t, m, s, &mut rng, &mut variants);
        }
        if let Some(index) = &links {
            let start = variants.len();
            index.expand(&t, m, s, &mut rng, &mut variants);
            path_count += variants.len() - start;
        }
    }
    for mut m in variants {
        stats.tried += 1;
        if s.pin > 0 {
            let Some(order) = pin::schedule(&t, m, s, &mut rng, &mut stats.scheduled) else {
                continue;
            };
            m.install(p, order);
        }
        let (free, cost, changes) = if m.stage {
            let (cost, changes) = stage::price(&t, m);
            stats.free += 1;
            (true, cost, changes)
        } else {
            let w = Window::new(&t, m, s.pad);
            let free = w.overloads().is_empty();
            stats.free += usize::from(free);
            let Some(q) = w.price(s.depth, &mut stats) else {
                continue;
            };
            (free, q.cost, q.edits(p))
        };
        stats.feasible += 1;
        if c.detail {
            cases.push(json!([m.rank, m.at, m.width, m.by, cost]));
        }
        if cost > c.cohort.debt as i32 {
            continue;
        }
        let away = if c.cohort.pivot != 0 {
            (m.by - c.cohort.pivot).abs()
        } else {
            0
        };
        let key = (cost, away, free, rng.seed32());
        if (s.mode == 10 || m.route.is_some_and(|r| r.changes == 0))
            && changes.is_empty()
            && m.sequence().into_iter().eq(m.bounds().0..m.bounds().1)
        {
            continue;
        }
        offers.push(pack::Offer::new(&t, key, m, changes));
    }
    let mut out = p.clone();
    let mut chosen = Value::Null;
    let selected = pack::select(offers, s.pack);
    if let Some(first) = selected.first() {
        let m = first.motion;
        let edits = &first.edits;
        let cost = selected.iter().map(|x| x.key.0).sum::<i32>();
        out = if m.stage {
            stage::materialize(p, &selected)
        } else {
            materialize(p, selected.iter().map(|x| (x.motion, x.edits.as_slice())))
        };
        if selected.iter().any(|x| x.motion.excise.is_some()) {
            out = crate::trace::compact(out)?;
        }
        if crate::trace::ordered(&out)? as i32 != p.score() as i32 + cost {
            return Err("swing price mismatch".into());
        }
        out.addresses()?;
        chosen = json!({"stage":m.stage,"rotate":m.rotate.map(|r|[r.early,r.late,r.bring,r.send]),"route":m.route.map(|r|(r.at,r.src,r.delta,r.changes.count_ones())),"excise":m.excise.map(|d|[d.at,d.src,d.users]),"tail":m.tail.map(|x|x.edits().collect::<Vec<_>>()),"feed":m.feed.map(|f|[f.at,f.old,f.new]),"at":m.at,"rank":m.rank,"by":m.by,"width":m.width,"cost":cost,"edits":edits});
        if s.pack {
            if m.route.is_some() {
                chosen["routed"] = json!(selected
                    .iter()
                    .filter_map(|o| o.motion.route)
                    .map(|r| r.changes.count_ones())
                    .sum::<u32>());
            }
            chosen["ranks"] = json!(selected.iter().map(|o| o.motion.rank).collect::<Vec<_>>());
            chosen["count"] = json!(selected.len());
            if c.detail {
                chosen["selected"] = json!(selected
                    .iter()
                    .map(|o| (o.motion.bounds(), o.motion.at, o.motion.by, o.key.0))
                    .collect::<Vec<_>>());
            }
        }
    }
    let log = json!({"paths":path_count,"scheduled":stats.scheduled,"tried":stats.tried,"feasible":stats.feasible,"free":stats.free,"flows":stats.flows,"choice":chosen,"cases":cases});
    Ok((out, log))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn refresh_tracks_reordered_births_and_last_reads() {
        let p = Program::parse(include_str!("../../seeds/best_62036.ir")).unwrap();
        let t = Trace::new(&p).unwrap();
        let mut rng = Mt::native(16900449);
        let mut tested = 0;
        for mode in 0..=4 {
            let s = Settings {
                count: 12,
                mode,
                ..Default::default()
            };
            for mut m in motions(&t, &s, &[], 0, &mut rng) {
                if tested & 1 == 0 {
                    let cfg = Settings {
                        pin: 36,
                        ..s.clone()
                    };
                    m.pinned = Some(pin::schedule(&t, m, &cfg, &mut rng, &mut 0).unwrap());
                }
                let q = m.materialize(&p, &[]);
                let lives = q.lives();
                let changed = refresh(&t, m);
                let mut id = (0..p.tiers.len()).collect::<Vec<_>>();
                let (lo, _) = m.bounds();
                for (j, i) in m.sequence().into_iter().enumerate() {
                    id[i + N] = N + lo + j
                }
                for (v, k) in id.into_iter().enumerate() {
                    assert_eq!(lives[k], changed.get(&v).copied().unwrap_or(t.life[v]));
                }
                tested += 1;
            }
        }
        assert!(tested > 40);
    }
    #[test]
    fn scheduled_local_tiers_match_lifetime_pricing() {
        let p = Program::parse(include_str!("../../seeds/best_62036.ir")).unwrap();
        let t = Trace::new(&p).unwrap();
        let mut rng = Mt::native(17501449);
        let s = Settings {
            count: 70,
            pad: 18,
            pin: 22,
            flex: 3,
            margin: 6,
            ..Default::default()
        };
        let mut tested = 0;
        for mut m in motions(&t, &s, &[], 0, &mut rng) {
            let Some(order) = pin::schedule(&t, m, &s, &mut rng, &mut 0) else {
                continue;
            };
            m.pinned = Some(order);
            let v = Window::new(&t, m, s.pad);
            assert!(v.overloads().is_empty());
            let edits = v.edits(&p);
            let q = m.materialize(&p, &edits);
            let next = Trace::new(&q).unwrap();
            let start = m.bounds().0.saturating_sub(s.pad);
            assert_eq!(v.room, next.free[start..start + v.room.len()]);
            assert_eq!(q.verify().unwrap() as i32, p.score() as i32 + v.cost);
            q.addresses().unwrap();
            tested += 1;
        }
        assert!(tested > 10);
    }
    #[test]
    fn redirected_input_changes_lifetimes_and_read_counts() {
        let p = Program::parse(include_str!("../../seeds/best_62036.ir")).unwrap();
        let t = Trace::new(&p).unwrap();
        let mut rng = Mt::native(17501749);
        let s = Settings {
            count: 190,
            pad: 18,
            pin: 22,
            flex: 3,
            feed: 3,
            margin: 6,
            ..Default::default()
        };
        let mut tested = 0;
        for m in motions(&t, &s, &[], 0, &mut rng) {
            for mut q in feed::expand(&t, m, &s, &mut rng).into_iter().skip(1) {
                let Some(order) = pin::schedule(&t, q, &s, &mut rng, &mut 0) else {
                    continue;
                };
                q.pinned = Some(order);
                let v = Window::new(&t, q, s.pad);
                let child = q.materialize(&p, &v.edits(&p));
                let next = Trace::new(&child).unwrap();
                let start = q.bounds().0.saturating_sub(s.pad);
                assert_eq!(v.room, next.free[start..start + v.room.len()]);
                assert_eq!(child.verify().unwrap() as i32, p.score() as i32 + v.cost);
                tested += 1;
            }
        }
        assert!(tested > 0);
    }
    #[test]
    fn port_exchanges_preserve_exterior_capacity_and_price() {
        let p = Program::parse(include_str!("../../seeds/best_62036.ir")).unwrap();
        let t = Trace::new(&p).unwrap();
        let mut rng = Mt::native(18501749);
        let s = Settings {
            count: 70,
            pad: 18,
            pin: 22,
            flex: 3,
            tail: 3,
            margin: 6,
            ..Default::default()
        };
        let index = tail::Index::new(&t, &s).unwrap();
        let mut tested = 0;
        for m in motions(&t, &s, &[], 0, &mut rng) {
            let mut list = vec![];
            index.expand(&t, m, &s, &mut rng, &mut list);
            for mut q in list {
                let Some(order) = pin::schedule(&t, q, &s, &mut rng, &mut 0) else {
                    continue;
                };
                q.pinned = Some(order);
                let v = Window::new(&t, q, s.pad);
                let child = q.materialize(&p, &v.edits(&p));
                let next = Trace::new(&child).unwrap();
                let start = q.bounds().0.saturating_sub(s.pad);
                assert_eq!(v.room, next.free[start..start + v.room.len()]);
                assert_eq!(child.verify().unwrap() as i32, p.score() as i32 + v.cost);
                tested += 1;
            }
        }
        assert!(tested > 0);
    }
    #[test]
    fn deleted_capture_reschedules_and_finishes_at_same_exterior_cut() {
        let p = Program::parse(include_str!("../../seeds/best_62036.ir")).unwrap();
        let t = Trace::new(&p).unwrap();
        let mut rng = Mt::native(18541911);
        let s = Settings {
            count: 600,
            mode: 7,
            pin: 24,
            flex: 3,
            margin: 6,
            tail: 3,
            ..Default::default()
        };
        let idx = tail::Index::new(&t, &s).unwrap();
        let mut tested = [0; 2];
        for m in motions(&t, &s, &[], 0, &mut rng) {
            let mut list = vec![m];
            idx.expand(&t, m, &s, &mut rng, &mut list);
            for mut q in list {
                let Some(order) = pin::schedule(&t, q, &s, &mut rng, &mut 0) else {
                    continue;
                };
                q.pinned = Some(order);
                let mut v = Window::new(&t, q, s.pad);
                assert!(v.overloads().is_empty());
                let child = crate::trace::compact(q.materialize(&p, &v.edits(&p))).unwrap();
                assert_eq!(child.ops.len() + 1, p.ops.len());
                let next = Trace::new(&child).unwrap();
                let (lo, hi) = q.bounds();
                let start = lo.saturating_sub(s.pad);
                v.room.remove(hi - 1 - start);
                assert_eq!(v.room, next.free[start..start + v.room.len()]);
                assert_eq!(child.verify().unwrap() as i32, p.score() as i32 + v.cost);
                child.addresses().unwrap();
                tested[usize::from(q.excise.unwrap().promoted())] += 1;
                if tested.into_iter().all(|n| n >= 15) {
                    return;
                }
            }
        }
        assert!(tested.into_iter().all(|n| n > 1), "{tested:?}");
    }
    #[test]
    fn simultaneous_motion_preserves_all_cost_changes() {
        let p = Program::parse(include_str!("../../seeds/best_62036.ir")).unwrap();
        for mode in [0, 4, 5, 6, 7, 8, 9, 10, 11] {
            let c = crate::Config {
                swing: Settings {
                    count: 128,
                    pin: 18,
                    flex: 3,
                    tail: 1,
                    feed: 1,
                    pack: true,
                    mode,
                    ..Default::default()
                },
                ..Default::default()
            };
            let (q, log) = sweep(&p, &c, 15818128).unwrap();
            let choice = &log["choice"];
            let count = choice["count"].as_u64().unwrap() as usize;
            assert!(count > 1, "mode {mode}");
            if (5..=7).contains(&mode) {
                assert_eq!(p.ops.len(), q.ops.len() + count);
            }
            assert_eq!(
                q.verify().unwrap() as i64,
                p.score() as i64 + choice["cost"].as_i64().unwrap()
            );
            Trace::new(&q).unwrap();
        }
    }
    #[test]
    fn read_groups_follow_the_moving_transition() {
        let p = Program::parse(include_str!("../../seeds/best_62036.ir")).unwrap();
        let t = Trace::new(&p).unwrap();
        let mut rng = Mt::native(17501780);
        let mut changed = 0;
        for mode in [8, 9] {
            let s = Settings {
                count: 70,
                pin: 22,
                flex: 3,
                tail: 2,
                margin: 6,
                mode,
                ..Default::default()
            };
            let idx = tail::Index::new(&t, &s).unwrap();
            for m in motions(&t, &s, &[], 0, &mut rng) {
                let mut list = vec![m];
                idx.expand(&t, m, &s, &mut rng, &mut list);
                for mut q in list {
                    let Some(o) = pin::schedule(&t, q, &s, &mut rng, &mut 0) else {
                        continue;
                    };
                    q.install(&p, o);
                    if q.route.unwrap().changes == 0 {
                        continue;
                    }
                    let v = Window::new(&t, q, s.pad);
                    assert!(v.overloads().is_empty());
                    let child = q.materialize(&p, &v.edits(&p));
                    let next = Trace::new(&child).unwrap();
                    let start = q.bounds().0.saturating_sub(s.pad);
                    assert_eq!(v.room, next.free[start..start + v.room.len()]);
                    assert_eq!(child.verify().unwrap() as i32, p.score() as i32 + v.cost);
                    child.addresses().unwrap();
                    changed += 1;
                }
            }
        }
        assert!(changed > 5);
    }
    #[test]
    fn remote_path_edits_preserve_all_exterior_capacity() {
        let p = Program::parse(include_str!("../../seeds/best_62036.ir")).unwrap();
        let t = Trace::new(&p).unwrap();
        let mut rng = Mt::native(17501990);
        let mut tested = 0;
        for mode in [10, 7, 8] {
            let s = Settings {
                count: 70,
                pin: 22,
                flex: 3,
                paths: 6,
                margin: 6,
                mode,
                ..Default::default()
            };
            let candidates = motions(&t, &s, &[], 0, &mut rng);
            let idx = paths::Paths::new(&t, &s, &candidates).unwrap().unwrap();
            let before = tested;
            'batch: for m in candidates {
                let mut list = vec![];
                idx.expand(&t, m, &s, &mut rng, &mut list);
                for mut q in list {
                    let Some(o) = pin::schedule(&t, q, &s, &mut rng, &mut 0) else {
                        continue;
                    };
                    q.install(&p, o);
                    let mut v = Window::new(&t, q, s.pad);
                    assert!(v.overloads().is_empty());
                    let mut child = q.materialize(&p, &v.edits(&p));
                    let (lo, hi) = q.bounds();
                    let start = lo.saturating_sub(s.pad);
                    if q.excise.is_some() {
                        child = crate::trace::compact(child).unwrap();
                        v.room.remove(hi - 1 - start);
                    }
                    let next = Trace::new(&child).unwrap();
                    assert_eq!(v.room, next.free[start..start + v.room.len()]);
                    assert_eq!(child.verify().unwrap() as i32, p.score() as i32 + v.cost);
                    child.addresses().unwrap();
                    tested += 1;
                    if tested - before >= 10 {
                        break 'batch;
                    }
                }
            }
        }
        assert!(tested > 4, "{tested}");
    }
    #[test]
    fn temporary_clients_survive_many_disjoint_insertions() {
        let p = Program::parse(include_str!("../../seeds/best_62036.ir")).unwrap();
        let t = Trace::new(&p).unwrap();
        let mut rng = Mt::native(17502220);
        for (mode, margin) in [12, 13, 14]
            .into_iter()
            .flat_map(|m| [4, 9, 16].map(move |k| (m, k)))
        {
            let s = Settings {
                count: 70,
                pin: 22,
                flex: 3,
                tail: 2,
                paths: 2,
                margin,
                mode,
                ..Default::default()
            };
            let candidates = motions(&t, &s, &[], 0, &mut rng);
            let idx = paths::Paths::new(&t, &s, &candidates).unwrap().unwrap();
            let ports = tail::Index::new(&t, &s).unwrap();
            let mut list = vec![];
            for m in candidates {
                idx.expand(&t, m, &s, &mut rng, &mut list);
                ports.expand(&t, m, &s, &mut rng, &mut list);
                list.push(m);
            }
            let mut offers = vec![];
            for mut m in list {
                let Some(o) = pin::schedule(&t, m, &s, &mut rng, &mut 0) else {
                    continue;
                };
                m.install(&p, o);
                let (cost, edits) = stage::price(&t, m);
                let offer = pack::Offer::new(&t, (cost, 0, true, 0), m, edits);
                let child = stage::materialize(&p, std::slice::from_ref(&offer));
                assert_eq!(child.ops.len(), p.ops.len() + 1);
                assert_eq!(child.verify().unwrap() as i32, p.score() as i32 + cost);
                child.addresses().unwrap();
                Trace::new(&child).unwrap();
                offers.push(offer);
                if offers.len() >= 25 {
                    break;
                }
            }
            assert!(offers.len() >= 5, "margin {margin}");
            // Force positive-price offers on this test only. The real
            // packer accepts at most one if every choice costs extra.
            for o in &mut offers {
                o.key.0 -= 1000;
            }
            let mut selected = pack::select(offers, true);
            assert!(selected.len() > 1);
            for o in &mut selected {
                o.key.0 += 1000;
            }
            let delta = selected.iter().map(|o| o.key.0).sum::<i32>();
            let q = stage::materialize(&p, &selected);
            assert_eq!(q.ops.len(), p.ops.len() + selected.len());
            assert_eq!(q.verify().unwrap() as i32, p.score() as i32 + delta);
            q.addresses().unwrap();
            Trace::new(&q).unwrap();
        }
    }
    #[test]
    fn pair_repair_matches_full_allocation() {
        let p = Program::parse(include_str!("../../seeds/best_62036.ir")).unwrap();
        let t = Trace::new(&p).unwrap();
        let mut rng = Mt::native(16901449);
        let mut stats = Counts::default();
        let mut repairs = 0;
        let s = Settings {
            count: 130,
            pad: 18,
            ..Default::default()
        };
        for m in motions(&t, &s, &[], 0, &mut rng) {
            let w = Window::new(&t, m, s.pad);
            let Some(v) = w.price(2, &mut stats) else {
                continue;
            };
            let edits = v.edits(&p);
            let q = m.materialize(&p, &edits);
            let next = Trace::new(&q).unwrap();
            let start = m.bounds().0.saturating_sub(s.pad);
            assert_eq!(v.room, next.free[start..start + v.room.len()]);
            assert_eq!(q.verify().unwrap() as i32, p.score() as i32 + v.cost);
            q.addresses().unwrap();
            repairs += usize::from(!edits.is_empty());
        }
        assert!(repairs > 0);
    }
}
