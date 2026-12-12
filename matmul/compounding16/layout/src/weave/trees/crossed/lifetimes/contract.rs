//! Reconsider one or two nearby captures while scheduling a shared
//! group of four outputs. The old sites are available for arithmetic.
//! Its predecessor must now cover later reads, possibly in a full tier.
use super::{evaluate, joint, relay::Relay, trade::Trade, Motion, Problem, N};
use serde_json::Value;
use sutro16::{Code, Program};

#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Removal {
    pub trigger: Option<usize>,
    pub copy: usize,
    pub parent: usize,
    pub delta: i32,
    pub rebate: i32,
    pub side: usize,
    pub separate: bool,
    pub rank: usize,
    pub external: bool,
    pub pool: Option<[usize; 2]>,
    pub capture: usize,
    pub redirect: bool,
    pub forward: bool,
    pub share: Option<[usize; 2]>,
    pub shadow: bool,
    pub slope: i32,
    pub resident: Option<[usize; 3]>,
    pub restore: bool,
    pub previous: Option<usize>,
    pub rewire: bool,
    pub(super) segment: Option<Segment>,
    pub trade: Option<Trade>,
    pub relay: Option<Relay>,
    pub fold: Option<super::fold::Pattern>,
    pub fuse: bool,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Segment {
    peer: usize,
    reader: usize,
    moved: usize,
    early: bool,
}
impl Removal {
    /// Which old operand this capture is responsible for at this site.
    /// The two removed instructions themselves never count as readers.
    pub(super) fn source(self, id: usize, op: sutro16::Op) -> Option<usize> {
        let reads = |v| op.a == v || op.b == v;
        if let Some(first) = self.trigger {
            return (id >= first && reads(self.parent)).then_some(self.parent);
        }
        if let Some(t) = self.trade {
            if let Some(aim) = t.target(id) {
                return (aim == t.role).then(|| if reads(self.copy) { self.copy } else { t.peer });
            }
        }
        if let Some(s) = self.segment {
            if id == self.copy || id == s.peer || (id < s.reader) != s.early {
                return None;
            }
            if reads(s.peer) {
                return Some(s.peer);
            }
        }
        reads(self.copy).then_some(self.copy)
    }
}

/// Limit three-tier tables to thirteen active interval labels.
/// Two-tier tables keep the original limit of sixteen labels.
pub fn resident_tiers([a, b, c]: [usize; 3]) -> bool {
    0 < a && a < b && b <= 5 && (c == 0 || b < c && c <= 5 && a + b + c <= 8)
}

/// Alternative old-to-new links for captures of the same raw input.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Links {
    #[default]
    Keep,
    /// Two children of the original source.
    Split,
    /// Feed the later child from the earlier child.
    Chain,
    /// Use the later capture as the first link of a chain.
    Reverse,
}
impl Links {
    fn arrange(self, r: Removal, other: Option<Removal>) -> Result<[Option<Removal>; 2], String> {
        if self == Self::Keep {
            return Ok([Some(r), other]);
        }
        let mut s = other.ok_or("rewiring needs two captures")?;
        if !r.external
            || !s.external
            || !matches!(
                (self, s.parent == r.parent, s.parent == r.copy),
                (Self::Split, false, true)
                    | (Self::Chain, true, false)
                    | (Self::Reverse, true, false)
                    | (Self::Reverse, false, true)
            )
        {
            return Err("select linked or sibling captures for a change of links".into());
        }
        let mut first = r;
        match self {
            Self::Split => s.parent = r.parent,
            Self::Chain => s.parent = r.copy,
            Self::Reverse => {
                // Keep prices of the original removals with their copies.
                // The new first link inherits the shared solver settings.
                first = Removal {
                    copy: s.copy,
                    relay: s.relay,
                    parent: r.parent,
                    rank: s.rank,
                    rebate: s.rebate,
                    delta: s.delta,
                    ..r
                };
                s = Removal {
                    parent: first.copy,
                    ..r
                };
            }
            Self::Keep => unreachable!(),
        }
        first.rewire = true;
        Ok([Some(first), Some(s)])
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Policy {
    pub links: Links,
    pub refetch: bool,
    pub pool: bool,
    pub capture: usize,
    pub redirect: bool,
    pub forward: bool,
    pub share: Option<[usize; 2]>,
    pub shadow: bool,
    pub slope: i32,
    pub resident: Option<[usize; 3]>,
    pub restore: bool,
}

#[derive(Clone, Copy, Debug)]
pub struct Candidate {
    removal: Removal,
    other: Option<Removal>,
    pub outputs: [usize; 4],
}
impl Candidate {
    pub fn copy(&self) -> usize {
        self.removal.copy
    }
    pub fn partner(&self) -> Option<usize> {
        self.other.map(|r| r.copy)
    }
    pub fn search(
        mut self,
        p: &Problem,
        c: joint::Limits,
        motion: Motion,
        policy: Policy,
    ) -> Result<(Option<Program>, Value), String> {
        let Policy {
            links,
            refetch,
            pool,
            capture,
            redirect,
            forward,
            share,
            shadow,
            slope,
            resident,
            restore,
        } = policy;
        if self.removal.trigger.is_some() && (pool || redirect || !forward || capture == 0) {
            return Err(
                "select a new capture with forwarding and no raw-copy pool or redirects".into(),
            );
        }
        if restore && motion.corridor == 0 {
            return Err("select a corridor for restoration".into());
        }
        if (self.removal.segment.is_some() || self.removal.trade.is_some())
            && (redirect || links == Links::Reverse)
        {
            return Err("select one ordered reader division without redirects or reversal".into());
        }
        if resident.is_some_and(|tiers| {
            !resident_tiers(tiers) || pool || share.is_some() || motion.corridor == 0
        }) {
            return Err("select a resident tier, positive corridor and no tier pooling".into());
        }
        if !c.hold
            || motion.slide == 0
            || c.width == 0
            || capture > 30
            || (forward && !self.removal.external)
            || self.removal.external && capture == 0
        {
            return Err("copy contraction requires timed products with fixed output labels".into());
        }
        if share.is_some_and(|[a, b]| a == 0 || a >= b || b > 30 || pool)
            || slope < 0
            || slope > 0 && !shadow
            || shadow && (share.is_none() || !cfg!(feature = "repair"))
        {
            return Err(
                "select one ordered tier pair for --share, and enable repair for --shadow".into(),
            );
        }
        let r = &mut self.removal;
        r.capture = capture;
        r.redirect = redirect;
        r.forward = forward;
        r.share = share;
        r.shadow = shadow;
        r.slope = slope;
        r.resident = resident;
        r.restore = restore;
        r.pool = share;
        if let Some(s) = self.other.as_mut() {
            s.capture = capture;
            s.redirect = redirect;
            s.forward = forward;
        }
        if pool {
            let mut tiers = [p.trace.p.tiers[r.copy], p.trace.p.tiers[r.parent]];
            tiers.sort_unstable();
            if tiers[0] != tiers[1] {
                r.pool = Some(tiers);
            }
        }
        let chosen = links.arrange(*r, self.other)?;
        let (mut q, mut report) = evaluate(p, self.outputs, c, motion, refetch, chosen)?;
        if let Some(t) = r.trade {
            report["trade"] = serde_json::json!(t.terms());
            report["aim"] = serde_json::json!(&t.aim[..t.terms().len()]);
            if t.carry {
                report["carry"] = serde_json::json!(true);
            }
        }
        if let Some(old) = r.previous {
            report["removed"] = serde_json::json!([r.copy, old]);
            let (a, b, _) = p.groups.lives[r.parent];
            let gap = (a + N)
                .saturating_sub(r.copy)
                .max(r.copy.saturating_sub(b + N - 1));
            report["supplier"] = serde_json::json!([
                r.parent,
                p.trace.p.tiers[old],
                p.trace.p.tiers[r.parent],
                gap
            ]);
        }
        if let Some(seg) = r.segment {
            report["division"] = serde_json::json!([seg.reader, seg.moved]);
        }
        if links != Links::Keep {
            let s = self.other.unwrap();
            report["links"] = serde_json::json!(chosen.map(|v| {
                let v = v.unwrap();
                [v.copy, v.parent]
            }));
            report["removed"] = serde_json::json!([r.copy, r.parent]);
            report["partner"] = serde_json::json!([s.copy, s.parent]);
            let correction = if s.parent == r.copy {
                (p.groups.lives[s.copy].2 as i32 - 1) * (r.rebate - s.rebate)
            } else {
                0
            };
            report["raw_delta"] = serde_json::json!(r.delta + s.delta + correction);
            if r.separate {
                report["ranks"] = serde_json::json!([r.rank, s.rank]);
            }
        }
        if let Some([a, b]) = r.pool.filter(|_| pool) {
            // Exact comparator at the original arithmetic times.
            let mut e = super::Edits::new(&p.trace.p);
            for r in [Some(*r), self.other].into_iter().rev().flatten() {
                e.drop[r.copy] = true;
                for op in &mut e.q.ops {
                    if op.a == r.copy {
                        op.a = r.parent;
                    }
                    if op.b == r.copy {
                        op.b = r.parent;
                    }
                }
            }
            // Only the first pair of tiers is pooled. A second bypass
            // may overflow another tier at the original arithmetic times.
            let mut fixed = e.build()?;
            let score = match sutro16::flow::pooled::assign(&mut fixed, a, b, 0, 0)
                .and_then(|_| fixed.addresses())
                .and_then(|_| fixed.verify())
            {
                Ok(n) => n,
                Err(_) if self.other.is_some() || r.previous.is_some() => {
                    report["fixed"] = serde_json::json!({"feasible":false});
                    return Ok((q, report));
                }
                Err(e) => return Err(e),
            };
            report["fixed"] =
                serde_json::json!({"delta":score as i32-p.trace.p.score()as i32,"feasible":true});
            if links == Links::Keep
                && r.segment.is_none()
                && r.relay.is_none()
                && r.trade.is_none()
                && !r.fuse
                && score < p.trace.p.score()
                && q.as_ref().is_none_or(|v| score < v.score())
            {
                report["fallback"] = serde_json::json!(true);
                report["delta"] = report["fixed"]["delta"].clone();
                super::classify(p, &fixed, &mut report)?;
                q = Some(fixed);
            }
        }
        Ok((q, report))
    }
}

/// Rank the other reductions by the overlap of their reservations with
/// the extension of the original input. The first proposed group uses
/// the best fillers. Further groups replace one filler at a time.
fn extras(
    p: &Problem,
    links: [Option<Removal>; 2],
    needed: &[usize],
    users: &[usize],
    n: usize,
) -> Vec<[usize; 4]> {
    if needed.len() == 4 {
        let mut all: [usize; 4] = needed.try_into().unwrap();
        all.sort_unstable();
        return vec![all];
    }
    let mut weights = [0usize; 256];
    for r in links.into_iter().flatten() {
        let begin = p.groups.lives[r.parent].1;
        let end = p.groups.lives[r.copy].1;
        let z = p.trace.p.tiers[r.parent];
        for (v, &(a, b, _)) in p.groups.lives.iter().enumerate().skip(N) {
            let t = p.groups.tags[v];
            if t >> 31 != 0 {
                continue;
            }
            let g = (t >> 16) as usize;
            if p.trace.p.tiers[v] == z {
                weights[g] += 500 * b.min(end).saturating_sub(a.max(begin));
            }
            let lo = a.saturating_sub(12);
            if a <= end + 12 && lo <= begin.max(end) {
                for &u in users {
                    weights[g] += 13usize.saturating_sub((u + 1 - N).abs_diff(a));
                }
            }
        }
        if r.external {
            for &u in users {
                let g = (p.groups.tags[u] >> 16) as usize;
                weights[g] += 50000 / (1 + u.abs_diff(r.copy));
            }
        }
    }
    let mut rest = (0..256).filter(|v| !needed.contains(v)).collect::<Vec<_>>();
    rest.sort_unstable_by_key(|&g| (std::cmp::Reverse(weights[g]), g));
    let take = 4 - needed.len();
    let mut base = [0; 4];
    base[..needed.len()].copy_from_slice(needed);
    base[needed.len()..].copy_from_slice(&rest[..take]);
    let mut groups = Vec::new();
    for i in 0..n {
        let mut group = base;
        if i > 0 {
            let Some(&next) = rest.get(take + (i - 1) / take) else {
                break;
            };
            group[3 - (i - 1) % take] = next;
        }
        group.sort_unstable();
        groups.push(group);
    }
    groups
}

#[derive(Clone, Copy, Debug)]
pub struct Request {
    pub limit: i32,
    pub cohorts: usize,
    pub band: [usize; 2],
    pub carrier: Option<usize>,
    pub outputs: Option<[usize; 4]>,
    pub external: bool,
    pub gap: usize,
    pub fork: bool,
    pub siblings: bool,
    pub separate: usize,
    pub partner: Option<usize>,
    pub birth: usize,
    pub donor: Option<usize>,
    pub trigger: Option<usize>,
    pub relay_gap: usize,
    pub retire: bool,
    pub trade: usize,
    pub terms: Option<[usize; 4]>,
    pub ring: usize,
    pub firm: bool,
    pub carry: bool,
    pub supply: usize,
    pub supplier: Option<usize>,
    pub divide: usize,
    pub reader: Option<usize>,
    pub fold_gap: usize,
    pub join: Option<usize>,
    pub fuse: bool,
}
pub fn candidates(p: &Problem, request: Request) -> Result<Vec<Candidate>, String> {
    let Request {
        limit,
        cohorts,
        band,
        carrier,
        outputs,
        external,
        gap,
        fork,
        siblings,
        separate,
        partner,
        birth,
        donor,
        trigger,
        relay_gap,
        retire,
        trade,
        ring,
        firm,
        terms,
        carry,
        supply,
        supplier,
        divide,
        reader,
        fold_gap,
        join,
        fuse,
    } = request;
    if birth > 0 && (relay_gap == 0 || gap > 0 || trade > 0 || supply > 0 || fold_gap > 0)
        || birth == 0 && (donor.is_some() || trigger.is_some())
    {
        return Err("choose a single new capture near a sum relay".into());
    }
    if relay_gap > 0 && !external || retire && relay_gap == 0 {
        return Err("select a positive relay gap and external readers".into());
    }
    let relays = Relay::all(p, relay_gap, retire);
    if trade > 0
        && (!external
            || !(2..=4).contains(&ring)
            || ring > 2 && gap > 0 && !(fork || siblings)
            || divide > 0
            || supply > 0
            || fold_gap > 0
            || separate > 0)
        || trade == 0 && (carry || terms.is_some() || firm || ring != 2)
    {
        return Err("select one cycle of related aliases or two independent transpositions".into());
    }
    if supply > 0 && (!external || gap > 0 || fold_gap > 0) || supply == 0 && supplier.is_some() {
        return Err("select one capture for an alternative predecessor".into());
    }
    if divide > 0 && !(fork || siblings) || divide == 0 && reader.is_some() {
        return Err("a reader division requires two related captures".into());
    }
    if fold_gap > 0 && (!external || gap > 0) || fold_gap == 0 && (join.is_some() || fuse) {
        return Err("select one raw capture and a positive fold gap".into());
    }
    if (fork || siblings) && (!external || gap == 0)
        || (fork && siblings)
        || separate > 0 && !(fork || siblings)
    {
        return Err("forks require a positive gap and support for fixed readers".into());
    }
    let base = &p.trace.p;
    let mut uses = vec![Vec::<usize>::new(); base.tiers.len()];
    let mut rank = vec![usize::MAX; base.tiers.len()];
    let mut product = Vec::new();
    let mut j = 0;
    for (i, op) in base.ops.iter().enumerate() {
        rank[N + i] = j.min(4095);
        if op.code == Code::Mul {
            product.push(N + i);
            uses[op.a].push(N + i);
            uses[op.b].push(N + i);
            j += 1;
        }
    }
    if outputs.is_some_and(|ids| ids[3] >= 256 || ids.windows(2).any(|w| w[0] >= w[1])) {
        return Err("select four different outputs in increasing order".into());
    }
    let mut links = if birth > 0 {
        super::relay::births(p, &relays, &rank, request)
    } else {
        Vec::new()
    };
    for (v, users) in uses.iter().enumerate().skip(N) {
        if birth > 0 {
            break;
        }
        if !external && (users.is_empty() || users.len() > 4 || users.len() != p.groups.lives[v].2)
        {
            continue;
        }
        if !users.iter().any(|&u| (band[0]..band[1]).contains(&rank[u]))
            && !(external && (band[0]..band[1]).contains(&rank[v]))
        {
            continue;
        }
        let op = base.ops[v - N];
        if op.code != Code::Copy || p.groups.tags[v] >> 31 == 0 {
            continue;
        }
        let z = base.tiers[op.a] as i32;
        let delta = p.groups.lives[v].2 as i32 * (z - base.tiers[v] as i32) - z;
        if supply == 0 && delta > limit {
            continue;
        }
        let relay = relays
            .iter()
            .filter(|r| r.at.abs_diff(v) <= relay_gap)
            .min_by_key(|r| r.at.abs_diff(v))
            .copied();
        if relay_gap > 0 && relay.is_none() {
            continue;
        }
        let r = Removal {
            copy: v,
            trigger: None,
            relay,
            external,
            parent: op.a,
            pool: None,
            capture: 0,
            redirect: false,
            forward: false,
            share: None,
            shadow: false,
            slope: 0,
            resident: None,
            restore: false,
            rewire: false,
            previous: None,
            segment: None,
            trade: None,
            fold: None,
            fuse,
            rebate: z,
            delta,
            side: (p.groups.tags[v] as usize >> 8) & 1,
            separate: separate > 0,
            rank: rank[v],
        };
        links.push(r);
    }
    let catalog = (fold_gap > 0).then(|| super::fold::catalog(base, &p.groups.lives, fold_gap));
    let mut aliases = vec![Vec::<usize>::new(); N];
    if supply > 0 {
        for (v, &tag) in p.groups.tags.iter().enumerate() {
            if tag >> 31 != 0 {
                aliases[tag as usize & 511].push(v);
            }
        }
    }
    let mut keys = Vec::new();
    for (i, &r) in links.iter().enumerate() {
        if carrier.is_some_and(|id| id != r.copy) {
            continue;
        }
        let mut attempt = |r: Removal, other: Option<Removal>| {
            let links = [Some(r), other];
            let mut users = Vec::new();
            for s in links.into_iter().flatten() {
                if external {
                    users.extend(
                        uses[s.copy]
                            .iter()
                            .chain(&uses[s.parent])
                            .copied()
                            .filter(|u| u.abs_diff(s.copy) <= 96),
                    );
                } else {
                    users.extend_from_slice(&uses[s.copy]);
                }
            }
            let mut mandatory = Vec::new();
            if let Some(t) = r.trade {
                for &id in t.terms() {
                    let g = (p.groups.tags[id] >> 16) as usize;
                    if !mandatory.contains(&g) {
                        mandatory.push(g);
                    }
                }
                debug_assert!(mandatory.len() >= 2);
            }
            if let Some(fold) = r.fold {
                mandatory.push((p.groups.tags[fold.join] >> 16) as usize);
            }
            if !external {
                mandatory.extend(users.iter().map(|&u| (p.groups.tags[u] >> 16) as usize));
                mandatory.sort_unstable();
                mandatory.dedup();
                if mandatory.len() > 4 {
                    return;
                }
            }
            if relay_gap > 0 {
                for r in Relay::labels(links) {
                    if !mandatory.contains(&r.output) {
                        mandatory.push(r.output);
                    }
                }
                if mandatory.len() > 4 {
                    return;
                }
            }
            if separate > 0 && outputs.is_none() && relay_gap == 0 {
                // Keep one nearby consumer at either end of the gap.
                // A link without direct multiplication readers gets the
                // nearest surrounding product as its local context.
                for s in links.into_iter().flatten() {
                    let at = uses[s.copy]
                        .iter()
                        .chain(&uses[s.parent])
                        .copied()
                        .min_by_key(|u| u.abs_diff(s.copy))
                        .filter(|u| u.abs_diff(s.copy) <= 32)
                        .unwrap_or(product[s.rank]);
                    let id = (p.groups.tags[at] >> 16) as usize;
                    if !mandatory.contains(&id) {
                        mandatory.push(id);
                    }
                }
            }
            let groups = if let Some(ids) = outputs {
                if mandatory.iter().any(|j| !ids.contains(j)) {
                    return;
                }
                vec![ids]
            } else if relay_gap > 0 {
                super::relay::groups(p, links, &mandatory, cohorts)
            } else {
                extras(p, links, &mandatory, &users, cohorts)
            };
            for outputs in groups {
                keys.push(Candidate {
                    removal: r,
                    other,
                    outputs,
                });
            }
        };
        let mut exchange = |r: Removal, other: Option<Removal>| {
            super::trade::exchange(p, &uses, request, r, other, &mut attempt);
        };
        if supply > 0 {
            // The old source must retain another use. Requiring the new
            // source to precede every old consumer also excludes cycles.
            if p.groups.lives[r.parent].2 < 2 {
                continue;
            }
            let label = p.groups.tags[r.copy] as usize & 511;
            let first = p
                .trace
                .uses(label)
                .find_map(|(id, _, _)| r.source(id, base.ops[id - N]).map(|_| id))
                .unwrap();
            for &v in &aliases[label] {
                if v == r.parent || v == r.copy || v >= first || supplier.is_some_and(|id| id != v)
                {
                    continue;
                }
                let (a, b, _) = p.groups.lives[v];
                if a + N > r.copy + supply || b + N - 1 + supply < r.copy {
                    continue;
                }
                let delta = p.groups.lives[r.copy].2 as i32
                    * (base.tiers[v] as i32 - base.tiers[r.copy] as i32)
                    - r.rebate;
                if delta <= limit {
                    attempt(
                        Removal {
                            parent: v,
                            previous: Some(r.parent),
                            delta,
                            ..r
                        },
                        None,
                    );
                }
            }
        } else if let Some(catalog) = &catalog {
            for &f in &catalog[r.copy] {
                if join.is_none_or(|v| v == f.join) {
                    attempt(Removal { fold: Some(f), ..r }, None);
                }
            }
        } else if gap == 0 {
            exchange(r, None);
        } else {
            for &s in &links[i + 1..] {
                if s.copy - r.copy > gap {
                    break;
                }
                if partner.is_some_and(|v| s.copy != v)
                    || s.rank - r.rank < separate
                    || if siblings {
                        s.parent != r.parent
                    } else if fork {
                        s.parent != r.copy
                    } else {
                        p.groups.tags[r.copy] == p.groups.tags[s.copy]
                    }
                {
                    continue;
                }
                if divide == 0 {
                    exchange(r, Some(s));
                    continue;
                }
                let raw = p.groups.tags[r.copy] as usize & 511;
                let ordered = p
                    .trace
                    .uses(raw)
                    .filter_map(|(id, side, _)| {
                        let op = base.ops[id - N];
                        let source = [op.a, op.b][side];
                        (id != r.copy && id != s.copy && (source == r.copy || source == s.copy))
                            .then_some((id, source))
                    })
                    .collect::<Vec<_>>();
                for j in 1..ordered.len() {
                    let at = ordered[j].0;
                    if reader.is_some_and(|v| v != at) {
                        continue;
                    }
                    let moved = ordered
                        .iter()
                        .enumerate()
                        .filter(|(i, (_, v))| (*i < j) != (*v == r.copy))
                        .count();
                    if moved == 0 || moved > divide {
                        continue;
                    }
                    let part = |link: Removal, peer: usize, early| Removal {
                        segment: Some(Segment {
                            reader: at,
                            moved,
                            peer,
                            early,
                        }),
                        ..link
                    };
                    exchange(part(r, s.copy, true), Some(part(s, r.copy, false)));
                }
            }
        }
    }
    Ok(keys)
}

#[cfg(feature = "repair")]
pub(crate) fn fold_captures(p: &Program, gap: usize) -> Vec<bool> {
    super::fold::catalog(p, &p.lives(), gap)
        .into_iter()
        .map(|g| !g.is_empty())
        .collect()
}

/// Retain the old product frontier and the multiset of partial sums
/// before and after the part of the trace affected by a copy removal.
pub(super) fn corridor(
    p: &Problem,
    outputs: &[usize; 4],
    cuts: &mut [super::Cut],
    removal: [Option<Removal>; 2],
    extra: usize,
) {
    let mut lo = removal
        .iter()
        .flatten()
        .map(|r| r.copy)
        .min()
        .unwrap()
        .saturating_sub(extra);
    let mut hi = removal
        .iter()
        .flatten()
        .map(|r| {
            if r.external {
                r.copy
            } else {
                p.groups.lives[r.copy].1 + N - 1
            }
        })
        .max()
        .unwrap()
        + extra;
    if let Some(t) = removal[0].and_then(|r| r.trade) {
        for &v in t.terms() {
            lo = lo.min(v.saturating_sub(extra));
            hi = hi.max(v + extra);
        }
    }
    for r in Relay::labels(removal) {
        lo = lo.min(r.at.saturating_sub(extra));
        hi = hi.max(r.at + extra);
    }
    let mut tokens = Vec::<u8>::new();
    let mut left = u64::MAX;
    let token = |v: usize| {
        let owner = outputs
            .iter()
            .position(|&id| id == (p.groups.tags[v] >> 16) as usize)
            .unwrap();
        (4 * p.trace.p.tiers[v] + owner) as u8
    };
    for cut in cuts {
        let e = cut.event;
        let mut charge = 0;
        if !e.after
            && !cut.fence
            && !removal
                .iter()
                .flatten()
                .any(|r| r.trigger.is_none() && e.v == r.copy)
        {
            let op = p.trace.p.ops[e.v - N];
            if op.code == Code::Mul {
                left &= left - 1;
            } else {
                let n = 1 + usize::from(op.code == Code::Add);
                for v in [op.a, op.b].into_iter().take(n) {
                    let i = tokens.iter().position(|&t| t == token(v)).unwrap();
                    tokens.remove(i);
                }
            }
            charge = p.trace.p.tiers[e.v] as i32;
            tokens.push(token(e.v));
            tokens.sort_unstable();
        }
        let at = e.v + usize::from(e.after);
        if at < lo
            || at > hi
            || removal[0].unwrap().separate
                && removal.iter().flatten().all(|r| {
                    at.abs_diff(r.copy) > extra && r.relay.is_none_or(|x| x.at.abs_diff(at) > extra)
                })
        {
            let live = if tokens.len() > 18 {
                u128::MAX
            } else {
                tokens.iter().rev().fold(0u128, |m, &t| m << 7 | t as u128)
            };
            cut.lock = Some((left, live, charge));
        }
    }
}
