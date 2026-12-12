use super::{system::*, Counts, Options, Plan, Switch, FOCUS, NEUTRAL, PAIRS, SETTLE, TRIPLES};
use crate::Trace;
use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet};
pub mod charge;
type Charged = (Switch, Bits);
pub(super) fn mix(seed: u64) -> u64 {
    let y = (seed ^ (seed >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    (y ^ (y >> 27)).wrapping_mul(0x94d049bb133111eb)
}
impl Switch {
    pub(super) fn key(self) -> u64 {
        let key = self.cut as u64
            | (self.x as u64) << 16
            | (self.y as u64) << 32
            | (self.reverse as u64) << 48;
        if self.pick.active() {
            key ^ mix((self.pick.masks[0] as u64) << 16 | self.pick.masks[1] as u64)
        } else {
            key
        }
    }
    fn safe(self) -> bool {
        self.impact.is_none() && self.gain == 0 && !self.pick.active()
    }
}
type Excess = (usize, usize, usize);
/// Only the difference between the two start cuts or the two end cuts
/// needs to be examined. Sum both pressure and relief at every price.
pub(super) fn excess(t: &Trace<'_>, charged: &[Switch]) -> Option<Vec<Excess>> {
    let mut events = Vec::with_capacity(charged.len() * 4);
    for &s in charged {
        if s.pick.active() {
            s.pick.pressure(t, s, &mut events);
        }
        if let Some((a, b, z, w)) = s.impact {
            events.extend([(z, a, 1i32), (z, b, -1), (w, a, -1), (w, b, 1)])
        }
    }
    events.sort_unstable();
    let mut bad: Vec<Excess> = vec![];
    let mut from = 0;
    let mut total = 0;
    for (z, until, d) in events {
        if total > 0 {
            for cut in from..until {
                if t.free[cut][z] as i32 >= total {
                    continue;
                }
                if cut == 0 || cut >= t.p.ops.len() {
                    return None;
                }
                if let Some(v) = bad.last_mut().filter(|v| v.2 == z && v.1 == cut) {
                    v.1 += 1
                } else {
                    if bad.len() >= 32 {
                        return None;
                    }
                    bad.push((cut, cut + 1, z))
                }
            }
        }
        total += d;
        from = until
    }
    bad.sort_unstable();
    Some(bad)
}
struct Search<'a, 'p> {
    t: &'a Trace<'p>,
    id: usize,
    c: Options,
    n: &'a mut Counts,
    system: System,
    candidates: Vec<Plan>,
    seen: BTreeSet<Vec<u64>>,
    links: super::projection::Targets,
}
impl Search<'_, '_> {
    fn direct(&self) -> bool {
        self.c.mask & (super::DIRECT | super::FUSE | super::ORBIT) == super::DIRECT
    }
    fn offer(&mut self, charged: &[Charged], neutral: Option<Charged>) {
        if self.direct() && charged.iter().map(|(s, _)| s.gain).sum::<i32>() <= 0 {
            return;
        }
        let mut switches = vec![];
        let mut used = Bits::default();
        for &(s, u) in charged.iter().chain(neutral.iter()) {
            switches.push(s);
            used = used.xor(u);
        }
        self.system.complete(used, &mut switches);
        self.admit(switches)
    }
    fn admit(&mut self, mut switches: Vec<Switch>) {
        if self.c.mask & (super::PICK | super::PICK_ONLY) != 0 {
            if self.c.mask & super::PICK_ONLY != 0 && !switches.iter().any(|s| s.pick.active()) {
                return;
            }
            // A selected read's product incidence is fixed on its side.
            // Other raw edits must preserve both its users and endpoints.
            for (i, &s) in switches.iter().enumerate().filter(|(_, s)| s.pick.active()) {
                if switches.iter().enumerate().any(|(j, &r)| {
                    i != j
                        && (s.common(r)
                            || s.first == r.first && s.bits.common(r.bits) != Bits::default())
                }) {
                    return;
                }
            }
        }
        if self.c.mask & (super::FOREST | super::FOREST_ONLY) != 0 {
            let mut forest = Bits::default();
            for s in switches.iter().filter(|s| s.forest) {
                forest = forest.xor(s.bits)
            }
            if forest == Bits::default() && self.c.mask & super::FOREST_ONLY != 0 {
                return;
            }
            // A second switch within the same branch would need the
            // new partial masks. Exclude overlapping output changes.
            if switches
                .iter()
                .any(|s| !s.first && !s.forest && s.bits.common(forest) != Bits::default())
            {
                return;
            }
        }
        if self.c.mask & super::BRANCH_ONLY != 0 && !switches.iter().any(|s| s.branch) {
            return;
        }
        let gain = switches.iter().map(|s| s.gain).sum::<i32>();
        if gain + self.c.cfg.extra + self.c.slack < 0 || self.direct() && gain <= 0 {
            return;
        }
        self.n.combinations += 1;
        let mut raw = Bits::default();
        for (i, &s) in switches.iter().enumerate() {
            // The input name swap at the origin always runs last. Other
            // tier-changing exchanges require private endpoints.
            if s.first {
                raw = raw.xor(s.bits)
            }
            if s.cut == 0 && s.reverse {
                continue;
            }
            if (!s.safe() || s.reverse)
                && switches
                    .iter()
                    .enumerate()
                    .any(|(j, &r)| i != j && !(r.cut == 0 && r.reverse) && s.common(r))
            {
                return;
            }
        }
        if raw.weight() == 0 || raw.weight() == 256 {
            return;
        }
        self.n.matches += 1;
        let Some(bad) = excess(self.t, &switches) else {
            return;
        };
        if bad.is_empty()
            && gain + self.c.cfg.extra < 0
            && self.c.mask & (FOCUS | SETTLE | super::FUSE | super::ORBIT) == 0
        {
            return;
        }
        if self.c.mask & super::DEFICIT != 0 && self.c.mask & super::ORBIT == 0 && bad.is_empty() {
            return;
        }
        switches.sort_unstable_by_key(|s| Reverse((s.cut, !s.reverse, s.x, s.y)));
        let keys = switches.iter().map(|s| s.key()).collect::<Vec<_>>();
        let mut key = keys.iter().fold(self.c.cfg.seed, |v, &k| mix(v ^ k));
        if self.c.mask & super::PROJECTION != 0 {
            let score = self.links.score(raw);
            if score == 0 {
                return;
            }
            key = ((score as u64) << 32) | (key & 0xffff_ffff);
        }
        if !self.seen.insert(keys) {
            return;
        }
        self.candidates.push(Plan {
            id: self.id,
            partner: None,
            switches,
            changed: raw.weight() * 2,
            bad,
            gain,
            key,
        });
        if self.candidates.len() >= self.c.cap.saturating_mul(4) {
            self.trim()
        }
    }
    /// Completing the basis with priced switches discovers circuits
    /// with arbitrarily many charged edges. Rank by footprint and cost,
    /// then try independent seeded perturbations of that ordering.
    fn bases(&mut self, list: &[Switch], forests: &[[Switch; 2]]) {
        let costs = list
            .iter()
            .map(|&s| {
                let missing = s.impact.map_or(0, |(a, b, z, _)| {
                    self.t.free[a..b]
                        .iter()
                        .filter(|v| v[z] == 0)
                        .take(100)
                        .count() as u64
                });
                let charge = (32 - s.gain.clamp(-32, 32)) as u64;
                (s, missing, charge)
            })
            .collect::<Vec<_>>();
        let mut order = vec![];
        for i in 0..self.c.bases {
            let seed = mix(self.c.cfg.seed ^ i as u64);
            order.clear();
            for &(s, missing, charge) in &costs {
                let noise = mix(seed ^ s.key());
                let rank = match i % 5 {
                    0 => missing * 16 + charge,
                    1 => missing + charge,
                    2 => missing + (noise % 16),
                    3 => missing / 8 + (noise % 8),
                    _ => 0,
                };
                order.push(((!s.safe(), rank, noise), s))
            }
            order.sort_unstable_by_key(|r| r.0);
            let mut basis = System::default();
            for &(_, s) in &order {
                if let Some(used) = basis.insert(s) {
                    if s.safe() {
                        continue;
                    }
                    let mut group = vec![s];
                    basis.complete(used, &mut group);
                    self.n.circuits += 1;
                    self.admit(group)
                }
            }
            for &[a, b] in forests {
                let row = basis.reduce(a.bits.xor(b.bits));
                if row.residual == Bits::default() {
                    let mut group = vec![a, b];
                    basis.complete(row.used, &mut group);
                    self.n.circuits += 1;
                    self.admit(group)
                }
            }
        }
    }
    fn trim(&mut self) {
        self.candidates.sort_unstable_by_key(|p| {
            let excess = if self.c.mask & NEUTRAL != 0 {
                0
            } else {
                p.bad.iter().map(|(a, b, _)| b - a).sum::<usize>()
            };
            let links = if self.c.mask & super::PROJECTION != 0 {
                p.key >> 32
            } else {
                0
            };
            (Reverse(p.gain), excess, Reverse(links), p.key)
        });
        self.candidates.truncate(self.c.cap);
    }
}
pub(super) fn collect(
    t: &Trace<'_>,
    id: usize,
    c: Options,
    mut list: Vec<Switch>,
    forests: &[[Switch; 2]],
    n: &mut Counts,
) -> Vec<Plan> {
    n.switches += list.len();
    n.forests += forests.len();
    n.picks += list.iter().filter(|s| s.pick.active()).count();
    if c.mask & super::PICK_ONLY != 0 && !list.iter().any(|s| s.pick.active()) {
        return vec![];
    }
    if c.mask & super::FOREST_ONLY != 0 && forests.is_empty() {
        return vec![];
    }
    n.branches += list.iter().filter(|s| s.branch).count();
    if c.mask & (super::DIRECT | super::FUSE | super::ORBIT) == super::DIRECT
        && !list.iter().any(|s| s.gain > 0)
    {
        return vec![];
    }
    let mut q = Search {
        t,
        id,
        c,
        n,
        system: Default::default(),
        candidates: vec![],
        seen: Default::default(),
        links: super::projection::Targets::new(t, id, c),
    };
    if c.mask & super::PROJECTION != 0 && q.links.0.is_empty() {
        return vec![];
    }
    let mut free = super::projection::Free::default();
    list.sort_unstable_by_key(|s| (!s.safe(), s.bits.weight(), mix(c.cfg.seed ^ s.key())));
    for &s in list.iter().filter(|s| s.safe()) {
        if let Some(used) = q.system.insert(s) {
            q.n.dependencies += 1;
            if c.mask & super::PROJECT != 0 {
                let mut v = vec![s];
                q.system.complete(used, &mut v);
                free.add(v)
            }
            if c.mask & NEUTRAL != 0 {
                q.offer(&[], Some((s, used)));
            }
        }
    }
    if c.mask & super::PROJECT != 0 {
        for v in free.combinations(&q.links, c, &[]) {
            q.admit(v)
        }
    }
    let mut groups = BTreeMap::<Bits, Vec<Charged>>::new();
    if c.bases != 0 {
        q.bases(&list, forests)
    }
    for s in list.into_iter().filter(|s| !s.safe()) {
        let Row { residual, used } = q.system.reduce(s.bits);
        if residual == Bits::default() {
            q.offer(&[(s, used)], None);
        } else {
            groups.entry(residual).or_default().push((s, used))
        }
    }
    for &[a, b] in forests {
        let row = q.system.reduce(a.bits.xor(b.bits));
        let first = (a, row.used);
        let second = (b, Bits::default());
        if row.residual == Bits::default() {
            q.offer(&[first, second], None)
        }
        if let Some(matches) = groups.get(&row.residual) {
            for &u in matches {
                q.offer(&[first, second, u], None)
            }
        }
        if c.mask & PAIRS != 0 {
            for (&key, items) in &groups {
                let target = row.residual.xor(key);
                if target > key {
                    continue;
                }
                if let Some(peers) = groups.get(&target) {
                    for &p in items {
                        for &r in peers {
                            if !p.0.common(r.0) {
                                q.offer(&[first, second, p, r], None)
                            }
                        }
                    }
                }
            }
        }
    }
    if c.mask & super::FOREST_ONLY != 0 {
        q.trim();
        return q.candidates;
    }
    if c.mask & PAIRS != 0 {
        for g in groups.values() {
            for (i, &s) in g.iter().enumerate() {
                for &r in &g[..i] {
                    if !s.0.common(r.0) {
                        q.offer(&[r, s], None)
                    }
                }
            }
        }
    }
    if c.mask & TRIPLES != 0 {
        for (&a, g) in &groups {
            for (&b, h) in groups.range(..a) {
                let d = a.xor(b);
                if d >= b {
                    continue;
                }
                let Some(v) = groups.get(&d) else { continue };
                for &s in g {
                    for &r in h {
                        if s.0.common(r.0) {
                            continue;
                        }
                        for &u in v {
                            if !s.0.common(u.0) && !r.0.common(u.0) {
                                q.offer(&[s, r, u], None)
                            }
                        }
                    }
                }
            }
        }
    }
    q.trim();
    if c.mask & super::PROJECT != 0 {
        let extra = q
            .candidates
            .iter()
            .take(3)
            .flat_map(|p| free.combinations(&q.links, c, &p.switches))
            .collect::<Vec<_>>();
        for v in extra {
            q.admit(v)
        }
        q.trim();
    }
    q.candidates
}
