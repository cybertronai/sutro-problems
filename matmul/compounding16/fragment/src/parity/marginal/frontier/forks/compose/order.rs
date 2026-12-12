//! Exact topological orders subject to bounded absolute displacement.
//!
//! Remove all internal copies on the selected tiers. At step k the
//! chosen operations outside [k-lag,k+lead) are forced. A bit mask
//! describes the chosen operations in that interval. Given the mask,
//! the live component identities and the remaining exterior capacities
//! are independent of order. Thus a table of optimal costs by carrier
//! state suffices for each reachable mask. Moving a carrier costs one
//! read of its source and can happen at any cut.
use super::super::{collapse, restore, sources, Assignment, Catalog, INF};
use super::{Engine, Instruction, Roots, Row, Trace, N, UNSET};
use crate::T;
mod bridges;
mod cover;
mod detour;
pub use cover::Cover;
mod exchanges;
mod exterior;
pub use exterior::{CopyBands, Exterior};
mod features;
mod groups;
pub use groups::SumGroups;
mod guard;
mod holding;
pub mod jumps;
mod meeting;
mod memo;
mod rank;
mod sharing;
mod terms;
use exchanges::Exchanges;
#[derive(Clone, Copy, Debug, Default)]
pub struct Flexibility {
    /// Allow any same-output term on the chosen tiers.
    pub terms: bool,
    /// Allow only tokens whose birth and old user are inside the bands.
    pub local_terms: bool,
    /// Maximum old distance of an arithmetic operand exchange.
    pub term_swaps: usize,
    /// Maximum old distance of an equal-label raw operand exchange.
    pub raw_swaps: usize,
    /// Move one read across the retirement of an equal-label raw alias.
    pub handoff_gap: usize,
    /// Maximum scheduled distance over which two raw aliases can
    /// share demand and deviate from their original live set.
    pub share_gap: usize,
    /// Group exterior raw sources and mobile copies with their direct users.
    pub cover: Cover,
    pub exterior: Exterior,
    /// Select another still-needed raw alias on a nonterminal read.
    pub alias_reads: bool,
    /// Allow a new mobile carrier for multiple exterior users.
    pub bridges: bool,
    /// Omit a raw load or postpone it past an initial direct prefix.
    pub bypass: bool,
    /// Old distance to a term's original add, zero disables relocation.
    pub hold_gap: usize,
    /// Old distance to a raw alias's last direct read. Zero disables.
    pub raw_hold_gap: usize,
    /// Also merge downstream mobile copies when promoting a raw alias.
    pub fold_reloads: bool,
    /// Highest exterior tier allowed as a temporary destination.
    /// Zero only promotes exterior terms to a mobile tier.
    pub max_tier: usize,
    /// Retarget a raw load and its matched products within this old distance.
    pub pivot_gap: usize,
    /// Retarget a load to another raw group within this old distance.
    pub redirect_gap: usize,
    /// Direct products to serve. Zero retains the old read count.
    pub redirect_size: usize,
    /// Old width of groups of same-output adds allowed to choose
    /// exterior or mobile demands, zero disables these choices.
    pub group_gap: usize,
    /// Limit changed exterior consumption bits at each cut. Zero is unlimited.
    pub group_limit: usize,
    /// Alternate grouping by global occupancy, compatible with sparse jumps.
    pub sum_groups: SumGroups,
    /// Secondary rewards among primary optima. Zero preserves old ties.
    pub tie_mask: usize,
    /// Allow up to this much primary cost above the exact minimum
    /// when optimizing the specified secondary reward.
    pub order_slack: usize,
}
use serde_json::{json, Value};
use std::collections::{BTreeMap, HashMap};
use sutro16::{Op, Program};
use terms::Inventory;

pub(in super::super) fn feature_sites(t: &Trace<'_>, mask: usize, gap: usize) -> Vec<usize> {
    features::Selection::new(t, 0, t.p.ops.len(), mask, gap).sites
}

pub(in super::super) fn meeting_sites(t: &Trace<'_>, mask: usize, gap: usize) -> Vec<usize> {
    meeting::sites(t, mask, gap)
}
pub(in super::super) fn pivot_sites(t: &Trace<'_>, labels: &[usize], gap: usize) -> Vec<usize> {
    let mut mobile = [false; T];
    for &z in labels {
        mobile[z] = true;
    }
    Exchanges::pivots(t, &mobile, gap)
}

#[derive(Clone, Copy, Debug)]
pub struct Options {
    /// Maximum advance, measured after erasing internal copies.
    pub lead: usize,
    /// Maximum delay in the same order.
    pub lag: usize,
    /// Only permute operations whose old and new positions are in [lo,hi).
    pub lo: usize,
    pub hi: usize,
    /// Zero prefers smaller final displacements on equal costs.
    /// Positive values vary the tie order deterministically.
    pub seed: u64,
}
impl Default for Options {
    fn default() -> Self {
        Self {
            lead: 2,
            lag: 2,
            lo: 0,
            hi: usize::MAX,
            seed: 0,
        }
    }
}

#[derive(Default, Debug)]
pub struct Counts {
    pub orders: usize,
    pub transitions: usize,
    pub peak: usize,
    pub visits: usize,
    pub decisions: usize,
    pub erased: usize,
    pub rebindings: usize,
    pub cache_hits: usize,
    pub cache_misses: usize,
    pub exchanges: usize,
    pub handoffs: usize,
    pub shared_reads: usize,
    pub cover_groups: usize,
    pub cover_crossings: usize,
    pub cover_both: usize,
    pub cover_double: usize,
    pub cover_reads: usize,
    pub cover_added: usize,
    pub reassigned: usize,
    pub cover_omitted: usize,
    pub cover_retargeted: usize,
    pub bridges: usize,
    pub absorbed: usize,
    pub bypassed: usize,
    pub delayed: usize,
    pub promoted: usize,
    pub relocated: usize,
    pub export_drops: usize,
    pub folded: usize,
    pub extra_positions: usize,
    pub peak_slots: usize,
    pub jumps: usize,
    pub max_shift: usize,
    pub pivots: usize,
    pub redirected: usize,
    pub grouped: usize,
    pub groups: usize,
    pub reward: usize,
    pub splits: usize,
    pub peak_ranks: usize,
    pub minimum: usize,
    pub tradeoffs: Vec<(usize, usize)>,
    pub discarded_prices: usize,
    pub score: usize,
}
impl Counts {
    pub fn json(&self) -> Value {
        let mut d = json!({"order_states":self.orders,"transitions":self.transitions,"peak_orders":self.peak,
            "cache_hits":self.cache_hits,"cache_misses":self.cache_misses,"state_visits":self.visits,"decisions":self.decisions,"erased":self.erased,"rebindings":self.rebindings,"exchanges":self.exchanges,"bridges":self.bridges,"absorbed":self.absorbed,
            "bypassed":self.bypassed,"delayed":self.delayed,"promoted":self.promoted,"relocated":self.relocated,"pivots":self.pivots,"redirected":self.redirected,"grouped":self.grouped,"groups":self.groups,
            "export_drops":self.export_drops,"folded":self.folded,"reward":self.reward,"rank_splits":self.splits,"peak_ranks":self.peak_ranks,"minimum":self.minimum,"tradeoffs":self.tradeoffs,"discarded_prices":self.discarded_prices,
            "reassigned":self.reassigned,"cover_added":self.cover_added,"cover_retargeted":self.cover_retargeted,"cover_groups":self.cover_groups,"cover_reads":self.cover_reads,"cover_omitted":self.cover_omitted,"shared_reads":self.shared_reads,"handoffs":self.handoffs,"extra_positions":self.extra_positions,"peak_slots":self.peak_slots,"jumps":self.jumps,"max_shift":self.max_shift,"score":self.score});
        d["cover_crossings"] = json!(self.cover_crossings);
        d["cover_both"] = json!(self.cover_both);
        d["cover_double"] = json!(self.cover_double);
        d
    }
}
pub struct Outcome {
    pub assignment: Assignment,
    /// Pairs of [new index, old index]. Both use the collapsed order.
    pub changes: Vec<[usize; 2]>,
    pub counts: Counts,
}

type Frontier = BTreeMap<(u64, usize, u128, u64, exterior::Active, i32), Node>;
#[derive(Clone)]
struct Node {
    row: Row,
    free: [i8; T],
}

fn done(bits: u64, at: usize, lag: usize, op: usize) -> bool {
    let t = op + lag;
    t < at || (t - at < 64 && bits & (1 << (t - at)) != 0)
}

#[derive(Default)]
struct History {
    rank: rank::Rank,
    nodes: Vec<(u32, u32)>,
    dedup: HashMap<usize, usize>,
    swaps: Vec<(usize, usize)>,
    kept: usize,
    discarded: usize,
}
impl History {
    /// Omit every decision that is no longer an ancestor of any
    /// current optimum. The new indices preserve chronological order.
    fn compact(&mut self, rows: &mut Frontier) {
        let mut map = vec![0u32; self.nodes.len() + 1];
        for node in rows.values() {
            for &link in &node.row.path {
                if link == UNSET {
                    continue;
                }
                let mut k = link;
                while k != 0 && map[k] == 0 {
                    map[k] = u32::MAX;
                    k = self.nodes[k - 1].0 as usize;
                }
            }
        }
        let mut at = 0;
        for i in 0..self.nodes.len() {
            if map[i + 1] == 0 {
                continue;
            }
            let (prev, code) = self.nodes[i];
            self.nodes[at] = (map[prev as usize], code);
            self.rank.relocate(i + 1, at + 1);
            at += 1;
            map[i + 1] = at as u32;
        }
        self.kept = at;
        self.discarded += self.nodes.len() - at;
        self.nodes.truncate(at);
        self.rank.truncate(at);
        self.swaps.retain_mut(|(i, _)| {
            *i = map[*i] as usize;
            *i != 0
        });
        for node in rows.values_mut() {
            for link in &mut node.row.path {
                if *link != UNSET {
                    *link = map[*link] as usize;
                }
            }
        }
    }
    /// Retain the winning history once per distinct sequence, even
    /// if many carrier states were reached by that same sequence.
    fn finish(&mut self, rows: &mut Frontier, step: usize, lag: usize) -> Result<(), String> {
        self.dedup.clear();
        for row in rows.values_mut() {
            for link in &mut row.row.path {
                let key = *link;
                if key == UNSET {
                    continue;
                }
                let (prev, offset) = (key >> 30, key & 16383);
                let extra = (key >> 14) & 65535;
                if offset == lag && extra == 0 {
                    *link = prev;
                } else if let Some(&known) = self.dedup.get(&key) {
                    *link = known;
                } else {
                    let tick =
                        u32::try_from((step << 14) | offset).map_err(|_| "order tick overflow")?;
                    let old = u32::try_from(prev).map_err(|_| "order history overflow")?;
                    self.nodes.push((old, tick));
                    self.rank.push(key);
                    *link = self.nodes.len();
                    if extra != 0 {
                        self.swaps.push((*link, extra));
                    }
                    self.dedup.insert(key, *link);
                }
            }
        }
        let base = if cfg!(test) { 4096 } else { 1 << 21 };
        if self.nodes.len() >= base.max(2 * self.kept) {
            self.compact(rows);
        }
        Ok(())
    }
    fn changes(
        &self,
        mut link: usize,
        clock: &jumps::Clock,
        picks: &mut [usize],
        swaps: &mut [usize],
    ) -> Result<Vec<[usize; 2]>, String> {
        let mut edits = vec![];
        while link != 0 {
            let &(prev, code) = self.nodes.get(link - 1).ok_or("lost order history")?;
            let at = (code >> 14) as usize;
            picks[at] = ((code >> 6) & 255) as usize;
            if let Ok(i) = self.swaps.binary_search_by_key(&link, |v| v.0) {
                swaps[at] = self.swaps[i].1;
            }
            let id = clock.id(at, code as usize & 63);
            if id != at {
                edits.push([at, id]);
            }
            link = prev as usize;
        }
        edits.reverse();
        Ok(edits)
    }
}

fn merge(
    other: &mut Node,
    trial: &Node,
    ties: &[u64; 64],
    rank: &rank::Rank,
) -> Result<(), String> {
    let (a, b) = (&mut other.row, &trial.row);
    if a.live != b.live || a.raw != b.raw || other.free != trial.free {
        return Err("inconsistent live set at order merge".into());
    }
    for i in 0..a.prices.len() {
        let v = b.prices[i];
        if v == INF {
            continue;
        }
        if v < a.prices[i] || v == a.prices[i] && rank.prefer(b.path[i], a.path[i], ties) {
            a.prices[i] = v;
            a.path[i] = b.path[i];
        }
    }
    Ok(())
}

/// The permission masks exclude exchanges across different bands,
/// even if two bands are adjacent. Other transaction rules and all
/// carrier choices remain global.
fn permitted(n: usize, c: Options, bands: &[[usize; 2]]) -> Result<Vec<u64>, String> {
    let mut allowed = vec![1u64 << c.lag; n];
    let mut end = 0;
    for &[a, b] in bands {
        if a < end || a > b {
            return Err("order bands must be sorted and disjoint".into());
        }
        end = b;
        let start = a.max(c.lo);
        let stop = b.min(c.hi).min(n);
        if start >= stop {
            continue;
        }
        for (i, bits) in allowed[start..stop].iter_mut().enumerate() {
            let l = c.lag.saturating_sub(i);
            let r = c.lag + c.lead.min(stop - start - 1 - i);
            *bits = ((1u64 << (r + 1)) - 1) & (u64::MAX << l);
        }
    }
    Ok(allowed)
}

fn solve<C: Engine>(
    t: &Trace<'_>,
    c: &mut C,
    reserve: [i8; T],
    cfg: Options,
    policy: (&[[usize; 2]], jumps::Links<'_>),
    reduction: Flexibility,
    work: &mut Counts,
) -> Result<(Program, Vec<[usize; 2]>), String> {
    let n = t.p.ops.len();
    let detour = reduction.order_slack != 0;
    if detour && reduction.tie_mask == 0 {
        return Err("a nonzero order allowance needs a secondary objective".into());
    }
    let Options {
        lead,
        lag,
        lo,
        hi,
        seed,
    } = cfg;
    if lo > hi || lead > 62 || lag > 62 || lead + lag > 62 {
        return Err("displacement requires lo <= hi and lead + lag <= 62".into());
    }
    let mut mobile = [false; T];
    for &z in c.members() {
        mobile[z] = true;
    }
    let terms = reduction.terms
        || reduction.local_terms
        || reduction.term_swaps != 0
        || reduction.group_gap != 0
        || reduction.sum_groups.max_gap != 0;
    let mut inventory = Inventory::new(t, &mobile, terms);
    if reduction.local_terms {
        if reduction.term_swaps != 0
            || reduction.hold_gap != 0
            || reduction.group_gap != 0
            || reduction.sum_groups.max_gap != 0
        {
            return Err("scoped arithmetic supports raw and exterior edits only".into());
        }
        inventory.restrict(t, lo, hi, policy.0);
    }
    let mut groups = groups::Groups::new(t, &inventory, cfg, reduction)?;
    let clock = jumps::Clock::new(t, cfg, policy.0, policy.1, &groups)?;
    groups.select(t, &inventory, &clock, cfg, reduction.sum_groups)?;
    work.groups = groups.count;
    work.extra_positions = clock.links.len();
    work.peak_slots = clock.peak;
    let exchange = Exchanges::new(t, &inventory, &mobile, reduction, &groups)?;
    let sharing = sharing::Policy::new(t, mobile, &clock, cfg, reduction.share_gap)?;
    let cover = cover::Policy::new(t, &mobile, &clock, cfg, reduction)?;
    work.cover_groups = cover.count();
    work.cover_crossings = cover.crossings();
    let outside = exterior::Policy::new(t, &mobile, reduction, &clock, &cover, cfg, policy.0)?;
    let holding = holding::Policy::new(mobile, c.members()[0], reduction, groups.outputs)?;
    let bridge = bridges::Policy {
        mobile,
        enabled: reduction.bridges,
        bypass: reduction.bypass,
    };
    let guards = guard::Guard::build(t, &inventory, &mobile, reduction, clock.sparse());
    let mut free = t.free[0];
    for i in 0..T {
        free[i] -= reserve[i];
        if mobile[i] {
            free[i] = 0;
        }
        if free[i] < 0 {
            return Err("invalid initial exterior capacity".into());
        }
    }
    c.pressure(&free);
    let variable = c.pressure_code() != 0;
    let mut row = Row::initial(c, t);
    for (link, &price) in row.path.iter_mut().zip(&row.prices) {
        if price != INF {
            *link = 0;
        }
    }
    let initial = clock.initial();
    let mut frontier = BTreeMap::new();
    frontier.insert(
        (initial, 0, 0, 0, exterior::Active::default(), 0),
        Node { row, free },
    );
    let mut history = History {
        rank: rank::Rank::new(reduction.tie_mask, lag)?,
        ..Default::default()
    };
    let mut ties = [0u64; 64];
    let span = if clock.sparse() { 63 } else { lead + lag };
    for at in 0..n {
        history.rank.prepare(&clock, at);
        for (i, tie) in ties[..=span].iter_mut().enumerate() {
            *tie = if seed == 0 {
                if clock.sparse() {
                    u64::MAX - clock.id(at, i).abs_diff(at) as u64
                } else {
                    64 - i.abs_diff(lag) as u64
                }
            } else {
                super::super::super::super::super::search::mix(seed ^ ((at as u64) << 5) ^ i as u64)
            };
        }
        let mut next = BTreeMap::new();
        work.orders += frontier.len();
        work.peak = work.peak.max(frontier.len());
        for ((bits, pending, debt, raw, assigned, _rank), state) in &frontier {
            let split = if detour {
                vec![]
            } else {
                history.rank.split(&state.row)
            };
            let rows = if split.is_empty() {
                std::slice::from_ref(&state.row)
            } else {
                &split
            };
            work.splits += usize::from(rows.len() > 1);
            work.peak_ranks = work.peak_ranks.max(rows.len());
            let mut candidates = clock.candidates(at, *bits);
            while candidates != 0 {
                let choice = candidates.trailing_zeros() as usize;
                candidates &= candidates - 1;
                let id = clock.id(at, choice);
                if let Some(gate) = guards.get(id) {
                    if gate.blocks(choice, *bits, state, c.capacity()) {
                        continue;
                    }
                }
                let offset = (id + lag).saturating_sub(at);
                for (op, next_pending, variant) in exchange
                    .offers(t, id, *pending, |v| clock.done(at, *bits, v))
                    .take(if *pending >= sharing::ACTIVE {
                        0
                    } else {
                        usize::MAX
                    })
                    .chain(sharing.offers(t, id, at, *pending, |v| clock.done(at, *bits, v)))
                {
                    for (op, variant, next_debt) in
                        groups.offers(id, (op, variant), *debt, offset, |u| {
                            clock.done(at, *bits, u)
                        })
                    {
                        for part in
                            cover.offers(id, (op, variant), *raw, |u| clock.done(at, *bits, u))
                        {
                            let (op, variant) = (part.op, part.variant);
                            if sources(op).any(|x| {
                                x >= N && !inventory.contains(x) && !clock.done(at, *bits, x - N)
                            }) {
                                continue;
                            }
                            let marked = *bits | (1 << choice);
                            for path in
                                bridge.choices(t, op, id, (*pending, next_pending, variant), |u| {
                                    clock.done(at, marked, u)
                                })
                            {
                                for (location, z, variant) in holding
                                    .choices(
                                        t,
                                        &inventory,
                                        op,
                                        id,
                                        (*pending, path.pending, path.variant),
                                        |u| clock.done(at, *bits, u),
                                    )
                                    .flat_map(|m| outside.choices(id, m))
                                {
                                    let next_pending = location.pending;
                                    let (op, hold) = path.redirect(op, t);
                                    let (op, kept) = location.redirect(op);
                                    let omit = location.omits() || path.omits() || part.skip();
                                    let last = |v: usize| {
                                        if v == part.read {
                                            part.retire
                                        } else if v == part.peer {
                                            part.peer_retire
                                        } else if let Some(last) = sharing::last(next_pending, v) {
                                            last
                                        } else if v == hold || v == kept {
                                            false
                                        } else if path.source == v && !path.reloads() {
                                            path.closes()
                                        } else {
                                            exchange.terminal(t, v, (*pending, next_pending), |u| {
                                                clock.done(at, marked, u)
                                            })
                                        }
                                    };
                                    let mut layout = *assigned;
                                    let mut free = state.free;
                                    path.release(&mut free, t);
                                    let temporary_price = if part.opens() {
                                        let tier = layout.price(part.read, t.p.tiers[part.read]);
                                        if part.releases() {
                                            free[tier] += 1;
                                            layout.release(part.read);
                                        }
                                        tier
                                    } else {
                                        0
                                    };
                                    let before = free;
                                    let double = cover::double(part.variant);
                                    let second_price = if double {
                                        let tier = layout.price(part.peer, t.p.tiers[part.peer]);
                                        if part.flip().releases() {
                                            free[tier] += 1;
                                            layout.release(part.peer);
                                        }
                                        tier
                                    } else {
                                        0
                                    };
                                    let before_second = free;
                                    let mut deaths = 0;
                                    let present = state.row.live.len()
                                        + usize::from(path.opens() || part.opens())
                                        + usize::from(double);
                                    if present > c.capacity() {
                                        continue;
                                    }
                                    let born = present + usize::from(mobile[z] && !omit);
                                    let mut event = Instruction {
                                        fixed: 0,
                                        data: [UNSET; 2],
                                        raw: t.tags[N + id] >> 31 != 0,
                                        result: if mobile[z] { N + id } else { UNSET },
                                    };
                                    for (port, v) in sources(op).enumerate() {
                                        let tier =
                                            location.price(port, assigned.price(v, t.p.tiers[v]));
                                        if mobile[tier] || path.source == v || part.mobile(v) {
                                            event.data[port] = v;
                                            deaths += usize::from(last(v));
                                        } else {
                                            if last(v) {
                                                free[tier] += 1;
                                                layout.release(v);
                                            }
                                            event.fixed += tier as i32;
                                        }
                                    }
                                    if !mobile[z] {
                                        if free[z] == 0
                                            || exterior::destination(variant).is_some()
                                                && !layout.assign(
                                                    N + id,
                                                    z,
                                                    reduction.exterior.width,
                                                )
                                        {
                                            continue;
                                        }
                                        free[z] -= 1;
                                    }
                                    if deaths > born || born - deaths > c.capacity() {
                                        continue;
                                    }
                                    for (data, code) in
                                        inventory.alternatives(&state.row, event.data)
                                    {
                                        event.data = data;
                                        for parent in rows {
                                            let mut row = parent.clone();
                                            if variable && (path.opens() || part.opens()) {
                                                c.pressure(&before);
                                            }
                                            path.begin(c, t, &mut row, &mut work.visits)?;
                                            part.begin(
                                                c,
                                                t,
                                                temporary_price,
                                                &mut row,
                                                &mut work.visits,
                                            )?;
                                            if double {
                                                if variable {
                                                    c.pressure(&before_second);
                                                }
                                                part.flip().begin(
                                                    c,
                                                    t,
                                                    second_price,
                                                    &mut row,
                                                    &mut work.visits,
                                                )?;
                                            }
                                            if variable {
                                                c.pressure(&free);
                                            }
                                            if path.absorbs() {
                                                path.handoff(&mut row, id)?;
                                            } else if !omit {
                                                row.step(c, &event, last, &mut work.visits)?;
                                            }
                                            if row.prices.iter().all(|&x| x == INF) {
                                                continue;
                                            }
                                            if terms {
                                                inventory.relabel(&mut row, op, N + id);
                                            }
                                            row.normalize(c, t)?;
                                            for (link, &price) in
                                                row.path.iter_mut().zip(&row.prices)
                                            {
                                                if price != INF {
                                                    *link = (*link << 30)
                                                        | (variant << 14)
                                                        | (code << 6)
                                                        | choice;
                                                }
                                            }
                                            work.transitions += 1;
                                            let rank = if detour {
                                                let key = row
                                                    .path
                                                    .iter()
                                                    .zip(&row.prices)
                                                    .find(|(_, v)| **v != INF)
                                                    .unwrap()
                                                    .0;
                                                history.rank.next(*key)
                                            } else {
                                                0
                                            };
                                            let trial = Node { row, free };
                                            match next.entry((
                                                clock.next(at, marked),
                                                next_pending,
                                                next_debt,
                                                part.state,
                                                layout,
                                                rank,
                                            )) {
                                                std::collections::btree_map::Entry::Vacant(
                                                    slot,
                                                ) => {
                                                    slot.insert(trial);
                                                }
                                                std::collections::btree_map::Entry::Occupied(
                                                    mut slot,
                                                ) => merge(
                                                    slot.get_mut(),
                                                    &trial,
                                                    &ties,
                                                    &history.rank,
                                                )?,
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        if next.is_empty() {
            return Err(format!("no order after step {at}"));
        }
        if detour {
            detour::pareto(&mut next, reduction.order_slack, work)?;
        }
        history.finish(&mut next, at, clock.identity(at))?;
        frontier = next;
    }
    let mut roots = Roots::new(t, c.members());
    inventory.targets(t, &mut roots);
    let mut choices = vec![];
    for (&(bits, pending, debt, raw, layout, _rank), tail) in &frontier {
        if (bits, pending, debt, raw) != (initial, 0, 0, 0) {
            continue;
        }
        let Some(delta) = layout.terminal(t) else {
            continue;
        };
        let split = history.rank.split(&tail.row);
        let tails = if split.is_empty() {
            std::slice::from_ref(&tail.row)
        } else {
            &split
        };
        for row in tails {
            let (price, link) = row.settle(c, t, &roots)?;
            let price = price
                .checked_add_signed(delta)
                .ok_or("invalid terminal assignment")?;
            choices.push((price, std::cmp::Reverse(history.rank.at(link)), link));
        }
    }
    choices.sort_unstable();
    let mut record = i32::MIN;
    work.minimum = choices.first().ok_or("missing complete order")?.0;
    let mut winner = None;
    for (price, std::cmp::Reverse(value), link) in choices {
        if price > work.minimum.saturating_add(reduction.order_slack) {
            break;
        }
        if value > record {
            record = value;
            work.tradeoffs.push((price, value.unsigned_abs() as usize));
            winner = Some((price, link));
        }
    }
    let (price, link) = winner.ok_or("incomplete order rank")?;
    work.score = price;
    work.decisions = history.nodes.len() + history.discarded;
    let mut picks = vec![0; n];
    let mut swaps = vec![0; n];
    let edits = history.changes(link, &clock, &mut picks, &mut swaps)?;
    work.jumps = edits
        .iter()
        .filter(|&&[at, id]| clock.jumped(at, id))
        .count();
    work.max_shift = edits
        .iter()
        .map(|&[at, id]| at.abs_diff(id))
        .max()
        .unwrap_or(0);
    work.reward = history.rank.check(link, &clock, &edits, &picks, &swaps)?;
    work.exchanges = swaps
        .iter()
        .filter(|&&id| (1..groups::OPEN).contains(&id))
        .count();
    work.bridges = swaps
        .iter()
        .filter(|&&id| (bridges::OPEN..bridges::END).contains(&id))
        .count();
    work.absorbed = swaps.iter().filter(|&&id| id == bridges::ABSORB).count();
    work.delayed = swaps
        .iter()
        .filter(|&&id| (bridges::RELOAD..cover::JOIN).contains(&id))
        .count();
    work.promoted = swaps.iter().filter(|&&id| id == holding::OPEN).count();
    work.folded = swaps.iter().filter(|&&id| id == holding::FOLD).count();
    work.export_drops = swaps
        .iter()
        .filter(|&&id| id == holding::DROP_EXPORT)
        .count();
    work.relocated = swaps
        .iter()
        .filter(|&&id| ((holding::OPEN + 1)..holding::CLOSE).contains(&id))
        .count();
    work.bypassed = swaps.iter().filter(|&&id| id == bridges::OMIT).count() - work.delayed;
    let (mut ops, n, redirected, handoffs) = exchange.rebuild(t, &edits, &swaps)?;
    work.handoffs = handoffs;
    work.reassigned = swaps
        .iter()
        .filter(|&&id| exterior::destination(id).is_some())
        .count();
    work.cover_both = swaps.iter().filter(|&&id| cover::both(id)).count();
    work.cover_double = swaps.iter().filter(|&&id| cover::double(id)).count();
    work.cover_added = swaps.iter().filter(|&&id| cover::opens(id)).count() + work.cover_double;
    work.shared_reads = sharing.restore(t, &mut ops, &edits, &swaps)?;
    (work.cover_reads, work.cover_omitted, work.cover_retargeted) =
        cover.restore(&mut ops, &edits, &swaps)?;
    work.grouped = groups.restore(&mut ops, &edits, &swaps)?;
    work.pivots = n;
    work.redirected = redirected;
    work.exchanges -= n;
    let (q, count) = inventory.produce(t, &edits, &picks, &ops, &swaps, c.members()[0])?;
    work.rebindings = count;
    Ok((q, edits))
}

pub(in super::super) fn run<C: Engine>(
    t: &Trace<'_>,
    engine: &mut C,
    reserve: [i8; T],
    options: (Options, &[[usize; 2]], jumps::Links<'_>),
    reduction: Flexibility,
    bill: usize,
    rebuild: impl FnOnce(&mut C, &Trace<'_>, usize) -> Result<Assignment, String>,
) -> Result<Outcome, String> {
    run_observed(
        t,
        engine,
        (reserve, None),
        options,
        reduction,
        bill,
        rebuild,
    )
}

/// Keep the usual outcome and errors. The optional report records work
/// even if an initially overfull problem runs out of feasible orders.
pub(in super::super) fn run_observed<C: Engine>(
    t: &Trace<'_>,
    engine: &mut C,
    (reserve, report): ([i8; T], Option<&mut Value>),
    options: (Options, &[[usize; 2]], jumps::Links<'_>),
    reduction: Flexibility,
    bill: usize,
    rebuild: impl FnOnce(&mut C, &Trace<'_>, usize) -> Result<Assignment, String>,
) -> Result<Outcome, String> {
    let p = collapse(t, engine.members());
    let collapsed = Trace::build(&p, false)?;
    let mut counts = Counts {
        erased: t.p.ops.len() - p.ops.len(),
        ..Default::default()
    };
    let mut memo = memo::Memo::new(engine);
    let result = solve(
        &collapsed,
        &mut memo,
        reserve,
        options.0,
        (options.1, options.2),
        reduction,
        &mut counts,
    );
    counts.cache_hits = memo.hits;
    counts.cache_misses = memo.misses;
    drop(memo);
    if let Some(report) = report {
        *report = json!({"order_states":counts.orders,"peak_orders":counts.peak,"transitions":counts.transitions,
            "visits":counts.visits,"erased":counts.erased,"stop":result.as_ref().err()});
    }
    let (q, changes) = result?;
    let view = Trace::build(&q, false)?;
    let mut assignment = rebuild(engine, &view, bill.saturating_add(reduction.order_slack))?;
    assignment.removed = counts.erased;
    if assignment.program.score() != counts.score {
        return Err(format!(
            "order recovery differs {} vs {}",
            counts.score,
            assignment.program.score()
        ));
    }
    Ok(Outcome {
        assignment,
        changes,
        counts,
    })
}

/// Choose all admissible operation orders and all copy paths on
/// the selected pair of tiers. The returned program is fully priced.
pub fn reorder(t: &Trace<'_>, tiers: [usize; 2], options: Options) -> Result<Outcome, String> {
    reorder_with(t, tiers, options, Flexibility::default())
}
/// Also select interchangeable arithmetic operands drawn from these tiers.
pub fn reorder_terms(t: &Trace<'_>, tiers: [usize; 2], c: Options) -> Result<Outcome, String> {
    reorder_with(
        t,
        tiers,
        c,
        Flexibility {
            terms: true,
            ..Default::default()
        },
    )
}
/// Also allow nonoverlapping exchanges of same-output arithmetic
/// inputs between two consumers at most gap old operations apart.
pub fn reorder_exchanges(
    t: &Trace<'_>,
    tiers: [usize; 2],
    c: Options,
    gap: usize,
) -> Result<Outcome, String> {
    reorder_with(
        t,
        tiers,
        c,
        Flexibility {
            terms: true,
            term_swaps: gap,
            ..Default::default()
        },
    )
}
pub fn reorder_with(
    t: &Trace<'_>,
    tiers: [usize; 2],
    options: Options,
    reduction: Flexibility,
) -> Result<Outcome, String> {
    reorder_bands(t, tiers, options, reduction, &[[options.lo, options.hi]])
}
/// Permit displacements only within each of these disjoint bands.
/// Empty bands leave operation order fixed.
pub fn reorder_bands(
    t: &Trace<'_>,
    tiers: [usize; 2],
    options: Options,
    reduction: Flexibility,
    bands: &[[usize; 2]],
) -> Result<Outcome, String> {
    reorder_linked(t, tiers, options, reduction, bands, jumps::Links::default())
}
/// Also admit explicit or generated sparse placements.
pub fn reorder_linked(
    t: &Trace<'_>,
    tiers: [usize; 2],
    options: Options,
    reduction: Flexibility,
    bands: &[[usize; 2]],
    links: jumps::Links<'_>,
) -> Result<Outcome, String> {
    run(
        t,
        &mut Catalog::new(tiers)?,
        [0; T],
        (options, bands, links),
        reduction,
        t.p.score(),
        |c, u, bill| restore(c, u, true, bill),
    )
}

/// Recover a provisionally overfull graph. Its nominal cost is not an
/// upper bound on the best feasible price. Only a genuinely exhausted
/// order frontier counts as infeasible. Other failures are still errors.
pub(in crate::parity) fn restore_capacity(
    t: &Trace<'_>,
    tiers: [usize; 2],
    options: Options,
    reduction: Flexibility,
    bands: &[[usize; 2]],
) -> Result<Option<Outcome>, String> {
    reserve_slots(t, tiers, options, reduction, bands, ([0; T], None))
}
/// As above, with an explicit occupancy ceiling on a fixed exterior
/// tier. The returned program always uses real physical addresses.
pub(in crate::parity) fn reserve_slots(
    t: &Trace<'_>,
    tiers: [usize; 2],
    options: Options,
    reduction: Flexibility,
    bands: &[[usize; 2]],
    reserve: ([i8; T], Option<&mut Value>),
) -> Result<Option<Outcome>, String> {
    let result = run_observed(
        t,
        &mut Catalog::new(tiers)?,
        reserve,
        (options, bands, jumps::Links::default()),
        reduction,
        usize::MAX,
        |c, u, bill| restore(c, u, true, bill),
    );
    capacity_result(result)
}
pub(in crate::parity) fn capacity_result(
    result: Result<Outcome, String>,
) -> Result<Option<Outcome>, String> {
    match result {
        Err(e) if e.starts_with("no order after step ") || e == "missing complete order" => {
            Ok(None)
        }
        other => other.map(Some),
    }
}

#[cfg(test)]
mod tests {
    use super::super::super::super::tests::program;
    use super::*;
    #[test]
    fn bounded_ideals_match_each_individually_recovered_permutation() {
        let p = program();
        let t = Trace::new(&p).unwrap();
        for (pair, start, lead, lag) in [
            ([1, 2], 210, 2, 1),
            ([1, 3], 346, 1, 2),
            ([1, 4], 501, 2, 2),
        ] {
            let raw = collapse(&t, &pair);
            let u = Trace::build(&raw, false).unwrap();
            let at = (start..start + 100)
                .find(|&at| {
                    u.p.ops[at..at + 3]
                        .iter()
                        .all(|op| sources(*op).all(|x| x < N + at))
                })
                .unwrap();
            let mut min = usize::MAX;
            let mut moves = vec![];
            let mut all = vec![];
            let mut tested = 0;
            for order in [
                [0, 1, 2],
                [0, 2, 1],
                [1, 0, 2],
                [2, 0, 1],
                [1, 2, 0],
                [2, 1, 0],
            ] {
                if order
                    .iter()
                    .enumerate()
                    .any(|(i, &x)| x > i + lead || i > x + lag)
                {
                    continue;
                }
                let changes = order
                    .iter()
                    .enumerate()
                    .map(|(i, &x)| [at + i, at + x])
                    .collect::<Vec<_>>();
                let q = Inventory::new(&u, &[false; T], false)
                    .produce(
                        &u,
                        &changes,
                        &vec![0; u.p.ops.len()],
                        &u.p.ops,
                        &vec![0; u.p.ops.len()],
                        1,
                    )
                    .unwrap()
                    .0;
                let view = Trace::build(&q, false).unwrap();
                if view.free.iter().any(|row| {
                    row.iter()
                        .enumerate()
                        .any(|(z, &n)| !pair.contains(&z) && n < 0)
                }) {
                    continue;
                }
                let Ok(alloc) = restore(&mut Catalog::new(pair).unwrap(), &view, true, usize::MAX)
                else {
                    continue;
                };
                let price = alloc.program.verify().unwrap();
                all.push((price, changes.iter().filter(|x| x[0] != x[1]).count()));
                if price < min {
                    min = price;
                    moves.clear();
                }
                if price == min {
                    moves.push(changes.iter().filter(|x| x[0] != x[1]).count());
                }
                tested += 1;
            }
            assert!(tested > 0);
            let c = Options {
                lead,
                lag,
                lo: at,
                hi: at + 3,
                seed: 77,
            };
            let best = reorder(&t, pair, c).unwrap();
            assert_eq!(best.assignment.program.verify().unwrap(), min);
            for (tie_mask, &expected) in [
                (1, moves.iter().max().unwrap()),
                (257, moves.iter().min().unwrap()),
            ] {
                let ranked = reorder_with(
                    &t,
                    pair,
                    c,
                    Flexibility {
                        tie_mask,
                        ..Default::default()
                    },
                )
                .unwrap();
                assert_eq!(ranked.assignment.program.verify().unwrap(), min);
                assert_eq!(ranked.changes.len(), expected);
                assert_eq!(ranked.counts.reward, expected);
                let extra: Vec<_> = (at..at + 3)
                    .flat_map(|i| {
                        (at..at + 3)
                            .filter_map(move |j| (j <= i + lead && i <= j + lag).then_some([i, j]))
                    })
                    .collect();
                let linked = reorder_linked(
                    &t,
                    pair,
                    Options {
                        lead: 0,
                        lag: 0,
                        ..c
                    },
                    Flexibility {
                        tie_mask: if tie_mask == 1 { 512 } else { 768 },
                        ..Default::default()
                    },
                    &[],
                    jumps::Links {
                        extra: &extra,
                        ..Default::default()
                    },
                )
                .unwrap();
                assert_eq!(linked.counts.score, min);
                assert_eq!(linked.counts.jumps, expected);
                assert_eq!(linked.counts.reward, expected);
                assert_eq!(linked.assignment.program.verify().unwrap(), min);
            }
            // Enumeration also supplies the complete tradeoff
            // between primary price and changed positions.
            for tie_mask in [1, 257] {
                let ranked = reorder_with(
                    &t,
                    pair,
                    c,
                    Flexibility {
                        tie_mask,
                        order_slack: 3,
                        ..Default::default()
                    },
                )
                .unwrap();
                let mut record = None;
                let mut expected = vec![];
                for price in min..=min + 3 {
                    let mut values = all
                        .iter()
                        .filter_map(|&(bill, n)| (bill == price).then_some(n))
                        .collect::<Vec<_>>();
                    values.sort_unstable();
                    let Some(&v) = (if tie_mask == 1 {
                        values.last()
                    } else {
                        values.first()
                    }) else {
                        continue;
                    };
                    if record.is_none_or(|old| if tie_mask == 1 { v > old } else { v < old }) {
                        record = Some(v);
                        expected.push((price, v));
                    }
                }
                assert_eq!(ranked.counts.minimum, min);
                assert_eq!(ranked.counts.tradeoffs, expected);
                assert_eq!(
                    (
                        ranked.assignment.program.verify().unwrap(),
                        ranked.changes.len()
                    ),
                    *expected.last().unwrap()
                );
            }
            for [to, from] in best.changes {
                assert!(from <= to + lead && to <= from + lag);
                assert!((at..at + 3).contains(&to) && (at..at + 3).contains(&from));
            }
        }
        assert!(reorder(
            &t,
            [1, 2],
            Options {
                lead: 63,
                ..Default::default()
            }
        )
        .is_err());
    }

    #[test]
    fn raw_alias_exports_and_reloads_share_carriers() {
        let p = program();
        let t = Trace::new(&p).unwrap();
        let c = Options {
            lead: 2,
            lag: 2,
            seed: 1750991,
            ..Default::default()
        };
        let f = Flexibility {
            terms: true,
            group_gap: 8,
            redirect_gap: 12,
            tie_mask: 64,
            raw_hold_gap: 64,
            ..Default::default()
        };
        let a = reorder_with(&t, [2, 3], c, f).unwrap();
        let b = reorder_with(
            &t,
            [2, 3],
            c,
            Flexibility {
                fold_reloads: true,
                ..f
            },
        )
        .unwrap();
        assert_eq!(a.counts.score, b.counts.score);
        assert_eq!(a.counts.folded, 0);
        assert_eq!(b.counts.export_drops, 6);
        assert_eq!(b.counts.folded, 39);
        assert_eq!(b.counts.reward, 45);
        let ir = b.assignment.program.emit().unwrap();
        assert!(sutro16::sha256(&ir).starts_with("5b613a018d25ed23"));
        assert_eq!(Program::parse(&ir).unwrap().verify().unwrap(), 62036);
    }

    #[test]
    fn secondary_pivots_do_not_change_primary_optimum() {
        let p = program();
        let t = Trace::new(&p).unwrap();
        let c = Options {
            lead: 4,
            lag: 4,
            seed: 1750991,
            ..Default::default()
        };
        let f = Flexibility {
            terms: true,
            redirect_gap: 12,
            group_gap: 8,
            ..Default::default()
        };
        let unranked = reorder_with(&t, [1, 2], c, f).unwrap();
        let ranked = reorder_with(&t, [1, 2], c, Flexibility { tie_mask: 4, ..f }).unwrap();
        assert_eq!(unranked.counts.score, ranked.counts.score);
        assert_eq!(ranked.counts.score, 61999);
        assert_eq!(unranked.counts.redirected, 1);
        assert_eq!(ranked.counts.redirected, 6);
        assert_eq!(ranked.counts.reward, 6);
        assert!(ranked.counts.splits > 0);
        let ir = ranked.assignment.program.emit().unwrap();
        assert!(sutro16::sha256(&ir).starts_with("41a0dd617a13039b"));
        assert_eq!(Program::parse(&ir).unwrap().verify().unwrap(), 61999);
    }

    #[test]
    fn exact_orders_survive_history_compaction_and_change_the_tree() {
        let p = program();
        let t = Trace::new(&p).unwrap();
        let c = Options {
            lead: 4,
            lag: 4,
            ..Default::default()
        };
        let baseline = reorder(&t, [1, 2], c).unwrap();
        let terms = reorder_terms(&t, [1, 2], c).unwrap();
        let swaps = reorder_exchanges(&t, [1, 2], c, 12).unwrap();
        assert_eq!(swaps.counts.exchanges, 1);
        assert!(terms.counts.rebindings > 0);
        for (out, score, prefix) in [
            (baseline, 62015, "b2f7de6f1e5eb5d8"),
            (terms, 61999, "a47abeab8e7a1b29"),
            (swaps, 61999, "95a0dbca64cd9625"),
        ] {
            assert!(out.counts.cache_hits > 0 && out.counts.decisions > 4096);
            assert_eq!(out.counts.score, score);
            assert_eq!(out.assignment.program.verify().unwrap(), score);
            let emitted = out.assignment.program.emit().unwrap();
            assert!(sutro16::sha256(&emitted).starts_with(prefix));
            assert_eq!(Program::parse(&emitted).unwrap().verify().unwrap(), score);
        }
    }
    #[test]
    fn equal_label_swaps_preserve_products_and_retirement() {
        let p = program();
        let t = Trace::new(&p).unwrap();
        let c = Options {
            lead: 2,
            lag: 3,
            seed: 77,
            ..Default::default()
        };
        let raw = Flexibility {
            terms: true,
            raw_swaps: 16,
            alias_reads: true,
            ..Default::default()
        };
        let baseline = reorder_terms(&t, [1, 2], c).unwrap();
        let a = reorder_with(&t, [1, 2], c, raw).unwrap();
        let all = reorder_with(
            &t,
            [1, 2],
            c,
            Flexibility {
                term_swaps: 8,
                ..raw
            },
        )
        .unwrap();
        assert!(all.counts.score <= a.counts.score && a.counts.score <= baseline.counts.score);
        assert!(a.counts.transitions > baseline.counts.transitions);
        assert!(all.counts.transitions > a.counts.transitions);
        for outcome in [a, all] {
            let q = outcome.assignment.program;
            assert_eq!(q.verify().unwrap(), outcome.counts.score);
            assert_eq!(
                Program::parse(&q.emit().unwrap())
                    .unwrap()
                    .verify()
                    .unwrap(),
                outcome.counts.score
            );
        }
    }
    #[test]
    fn raw_lifetime_controls() {
        let p = program();
        let t = Trace::new(&p).unwrap();
        let c = Options {
            lead: 4,
            lag: 4,
            ..Default::default()
        };
        let f = Flexibility {
            terms: true,
            bridges: true,
            ..Default::default()
        };
        for (bypass, score, prefix) in [
            (false, 61996, "f6117d3a40c32c56"),
            (true, 61995, "4cc7e781a999e8b7"),
        ] {
            let trial = reorder_with(&t, [1, 2], c, Flexibility { bypass, ..f }).unwrap();
            assert!(trial.counts.bridges > 0);
            assert_eq!(trial.counts.bypassed > 0, bypass);
            assert_eq!(trial.counts.delayed > 0, bypass);
            let q = trial.assignment.program;
            assert_eq!(q.verify().unwrap(), score);
            let emitted = q.emit().unwrap();
            assert!(sutro16::sha256(&emitted).starts_with(prefix));
            assert_eq!(Program::parse(&emitted).unwrap().verify().unwrap(), score);
        }
    }
    #[test]
    fn arithmetic_temporary_ownership_controls() {
        let p = program();
        let t = Trace::new(&p).unwrap();
        let c = Options {
            lead: 2,
            lag: 2,
            seed: 531,
            ..Default::default()
        };
        for terms in [false, true] {
            let f = Flexibility {
                terms,
                hold_gap: 12,
                max_tier: 5,
                ..Default::default()
            };
            let trial = reorder_with(&t, [1, 2], c, f).unwrap();
            let q = trial.assignment.program;
            assert_eq!(q.verify().unwrap(), trial.counts.score);
            assert_eq!(
                Program::parse(&q.emit().unwrap())
                    .unwrap()
                    .verify()
                    .unwrap(),
                trial.counts.score
            );
        }
    }

    fn check_replay(trial: Outcome, score: usize, prefix: &str) {
        assert_eq!(trial.counts.score, score);
        let ir = trial.assignment.program.emit().unwrap();
        assert!(sutro16::sha256(&ir).starts_with(prefix));
        assert_eq!(Program::parse(&ir).unwrap().verify().unwrap(), score);
    }

    #[test]
    fn raw_and_sum_ownership_controls() {
        let p = program();
        let t = Trace::new(&p).unwrap();
        let c = Options {
            lead: 3,
            lag: 3,
            seed: 1750991,
            ..Default::default()
        };
        let f = Flexibility {
            terms: true,
            ..Default::default()
        };
        let h = reorder_with(
            &t,
            [1, 4],
            c,
            Flexibility {
                group_gap: 8,
                redirect_gap: 12,
                tie_mask: 4,
                handoff_gap: 16,
                ..f
            },
        )
        .unwrap();
        assert_eq!(h.counts.handoffs, 12);
        check_replay(h, 62036, "c8d7ac7e9a793076");
        let s = reorder_with(
            &t,
            [1, 4],
            c,
            Flexibility {
                share_gap: 4,
                tie_mask: 8192,
                ..f
            },
        )
        .unwrap();
        assert_eq!(s.counts.shared_reads, 19);
        check_replay(s, 62036, "2863b6d4fb09eeda");
        let a = reorder_with(
            &t,
            [1, 2],
            Options {
                lead: 4,
                lag: 4,
                ..c
            },
            Flexibility {
                sum_groups: SumGroups {
                    max_gap: 64,
                    min_gap: 8,
                    width: 3,
                    size: 3,
                },
                group_limit: 2,
                tie_mask: 3080,
                ..f
            },
        )
        .unwrap();
        assert_eq!((a.counts.groups, a.counts.grouped), (127, 115));
        check_replay(a, 61997, "963896ac1642f578");
    }

    #[test]
    fn grouped_raw_covers_can_remove_retarget_and_insert() {
        let p = program();
        let t = Trace::new(&p).unwrap();
        let cfg = Options {
            lead: 4,
            lag: 4,
            seed: 1750991,
            ..Default::default()
        };
        for (mask, score, changes, prefix) in [
            (7, 61998, (13, 0, 0), "dc5d74bfe0cf981c"),
            (31, 61998, (12, 156, 0), "ce673c6d83d3a428"),
            (223, 61995, (103, 174, 219), "5f1914415a3c4508"),
        ] {
            let f = Flexibility {
                terms: true,
                group_gap: 8,
                tie_mask: 16384,
                cover: Cover {
                    gap: 24,
                    width: 2,
                    mask,
                },
                ..Default::default()
            };
            let q = reorder_with(&t, [1, 2], cfg, f).unwrap();
            let c = &q.counts;
            assert_eq!(
                (c.cover_omitted, c.cover_retargeted, c.cover_added),
                changes
            );
            assert_eq!(
                c.reward,
                c.cover_omitted + c.cover_retargeted + c.cover_reads
            );
            check_replay(q, score, prefix);
        }
    }

    #[test]
    fn neighboring_product_rounds_meet_at_new_raw_aliases() {
        let p = program();
        let t = Trace::new(&p).unwrap();
        let cfg = Options {
            lead: 2,
            lag: 2,
            seed: 1750991,
            ..Default::default()
        };
        let f = Flexibility {
            terms: true,
            tie_mask: 18432,
            cover: Cover {
                gap: 36,
                width: 2,
                mask: 3392,
            },
            ..Default::default()
        };
        let policy = jumps::Policy {
            min_gap: 5,
            max_gap: 36,
            width: 3,
            pad: 1,
            limit: 0,
            mask: 393216,
        };
        let q = reorder_linked(
            &t,
            [1, 2],
            cfg,
            f,
            &[[0, usize::MAX]],
            jumps::Links { policy, extra: &[] },
        )
        .unwrap();
        let c = &q.counts;
        assert_eq!((c.cover_added, c.cover_reads, c.jumps), (39, 78, 32));
        check_replay(q, 62034, "39f9b85f40bde8be");
    }
    #[test]
    fn exact_temporary_alias_budget_curve() {
        let p = program();
        let t = Trace::new(&p).unwrap();
        let c = Options {
            lead: 4,
            lag: 4,
            seed: 1750991,
            ..Default::default()
        };
        let f = Flexibility {
            terms: true,
            cover: Cover {
                gap: 36,
                width: 2,
                mask: 3392,
            },
            tie_mask: 32768,
            order_slack: 2,
            ..Default::default()
        };
        let policy = jumps::Policy {
            min_gap: 5,
            max_gap: 36,
            width: 3,
            pad: 1,
            limit: 0,
            mask: 393216,
        };
        let q = reorder_linked(
            &t,
            [1, 2],
            c,
            f,
            &[[0, usize::MAX]],
            jumps::Links { policy, extra: &[] },
        )
        .unwrap();
        assert_eq!(q.counts.minimum, 61999);
        assert_eq!(q.counts.tradeoffs, [(61999, 54), (62000, 55), (62001, 56)]);
        assert_eq!(q.counts.cover_added, 56);
        check_replay(q, 62001, "725e3d85811577e6");
    }

    #[test]
    fn eight_remote_sum_switches_enable_one_short_reschedule() {
        let p = program();
        let t = Trace::new(&p).unwrap();
        let starts = [736, 740, 869, 877, 1140, 1148, 1273, 1277];
        let run = |omit: usize, width: usize, terms: bool, d: usize| {
            let mut bands = starts
                .iter()
                .enumerate()
                .filter(|(i, _)| *i != omit)
                .map(|(_, &i)| [i, i + 1])
                .collect::<Vec<_>>();
            bands.push([1564, 1571]);
            let options = Options {
                lead: d,
                lag: d,
                ..Default::default()
            };
            let f = Flexibility {
                local_terms: terms,
                tie_mask: 262400,
                exterior: Exterior {
                    tiers: [5, 6],
                    width,
                    mask: 68,
                    sample: 1,
                },
                ..Default::default()
            };
            reorder_bands(&t, [1, 2], options, f, &bands).unwrap()
        };
        let q = run(8, 2, true, 4);
        assert_eq!(q.counts.reassigned, 8);
        assert_eq!(q.counts.reward, 8);
        assert_eq!(q.changes.len(), 7);
        check_replay(q, 62035, "e5160a6629b0c360");
        for i in 0..8 {
            assert_eq!(run(i, 2, true, 6).counts.score, 62036);
        }
        assert_eq!(run(8, 1, true, 6).counts.score, 62036);
        assert_eq!(run(8, 2, false, 6).counts.score, 62036);
        assert_eq!(run(8, 2, true, 3).counts.score, 62036);
    }

    #[test]
    fn two_terminal_outputs_can_switch_tiers() {
        let p = program();
        let t = Trace::new(&p).unwrap();
        let c = Options {
            lead: 3,
            lag: 3,
            ..Default::default()
        };
        let f = Flexibility {
            terms: true,
            tie_mask: 262144,
            exterior: Exterior {
                tiers: [5, 6],
                width: 2,
                mask: 1540,
                sample: 1,
            },
            ..Default::default()
        };
        let q = reorder_with(&t, [1, 2], c, f).unwrap();
        assert_eq!(q.counts.reassigned, 2);
        check_replay(q, 62031, "173fbb7b117ae548");
    }

    #[test]
    fn old_transfers_identify_the_remote_producers() {
        let p = program();
        let t = Trace::new(&p).unwrap();
        let cfg = Options {
            lead: 4,
            lag: 4,
            ..Default::default()
        };
        let f = Flexibility {
            local_terms: true,
            tie_mask: 262400,
            exterior: Exterior {
                tiers: [5, 6],
                width: 2,
                mask: 68,
                sample: 1,
            },
            ..Default::default()
        };
        for (trail, n, price, changes, digest) in [
            (0, 28, 62022, 0, "a5451ae30eb6ce95"),
            (8, 559, 62021, 8, "74b80f49f8813e84"),
        ] {
            let settings = CopyBands {
                radius: 4,
                mask: 1,
                trail,
                limit: 0,
            };
            let bands = f.exterior.copy_bands(&t, [1, 2], cfg, settings).unwrap();
            assert_eq!(bands.len(), n);
            let q = reorder_bands(&t, [1, 2], cfg, f, &bands).unwrap();
            assert_eq!(q.counts.reassigned, changes);
            check_replay(q, price, digest);
        }
    }
}
