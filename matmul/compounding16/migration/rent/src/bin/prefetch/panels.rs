//! Optimize several independent topological orders at once. Each SSA
//! value chooses one tier across all intervening gaps. Its birth follows
//! its producer, its last use follows the last of its actual readers.
use super::super::escape;
use super::{calendar, Archive, Config, Index, Instant, Rates, Value, LANE};
use crate::{json, scramble, sha256, Code, Program, N, Z};
use highs::{Col, HighsSolutionStatus, RowProblem, Sense};
use std::collections::{BTreeMap, BTreeSet};

type Row = Vec<(Col, f64)>;
type Dates = Vec<(usize, Col)>;
type Band = [usize; 2];
const TOL: f64 = 1e-5;

fn timeline(
    t: &Index<'_>,
    c: &Config,
    rates: &Rates,
    anchor: [usize; 2],
) -> Result<Vec<Band>, String> {
    let n = t.p.ops.len();
    let part = |index: usize| {
        let start = index.saturating_sub(c.span / 2).min(n - c.span);
        [start, start + c.span]
    };
    let mid = (anchor[0] + anchor[1]).div_ceil(2);
    let mut selected = vec![part(mid)];
    let fits = |[s, d]: Band, groups: &[Band]| groups.iter().all(|&[a, b]| a >= d || b <= s);
    for &i in &c.anchors {
        if i >= n || !fits(part(i), &selected) {
            return Err("invalid or overlapping anchor window".into());
        }
        selected.push(part(i));
    }
    while selected.len() < c.panels {
        let mut candidates = BTreeMap::<usize, i32>::new();
        let touched = |i: usize| selected.iter().any(|&[a, b]| i >= a && i < b);
        for (v, &(s, e, r)) in t.lives.iter().enumerate() {
            if r == 0 || s == 0 || e > n || s >= e {
                continue;
            }
            let i = if touched(s - 1) {
                e - 1
            } else if touched(e - 1) {
                s - 1
            } else {
                continue;
            };
            let band = part(i);
            if !fits(band, &selected)
                || c.apart > 0
                    && selected
                        .iter()
                        .any(|&[a, b]| a < band[1] + c.apart && b + c.apart > band[0])
            {
                continue;
            }
            let z = t.p.tiers[v];
            let flex = (rates.total(band[0], band[1], z) * 10.).round() as i32;
            *candidates.entry(i).or_default() += 20 + flex.min(80) + i32::from(z <= c.ceiling) * 10;
        }
        let mut list = vec![];
        for &idx in candidates.keys() {
            let candidate = part(idx);
            let sum = candidates
                .range(candidate[0]..candidate[1])
                .map(|(_, x)| *x)
                .sum::<i32>();
            let salt = scramble(c.seed ^ idx as u64);
            list.push((sum, salt, candidate))
        }
        list.sort_unstable_by_key(|x| (std::cmp::Reverse(x.0), x.1));
        if !list.is_empty() {
            let rank = if c.mode & 68719476736 == 0 {
                0
            } else {
                (scramble(c.seed ^ mid as u64 ^ selected.len() as u64) as usize) % list.len().min(7)
            };
            selected.push(list[rank].2);
            continue;
        }
        // No crossing birth or retirement. Try an adjacent block.
        let mut more = None;
        for &[a, b] in &selected {
            for start in [a.saturating_sub(c.span + c.apart), b + c.apart] {
                let item = [start, start + c.span];
                if start + c.span <= n && fits(item, &selected) {
                    more = Some(item);
                    break;
                }
            }
            if more.is_some() {
                break;
            }
        }
        if let Some(item) = more {
            selected.push(item)
        } else {
            break;
        }
    }
    Ok(selected)
}
fn prefix(row: &mut Row, dates: &Dates, limit: usize, weight: f64) {
    row.extend(
        dates
            .iter()
            .take_while(|(t, _)| *t <= limit)
            .map(|&(_, x)| (x, weight)),
    )
}
fn before(db: &mut RowProblem, left: &Dates, right: &Dates, strict: bool) {
    for &(d, _) in right {
        let mut row = vec![];
        prefix(&mut row, right, d, 1.);
        prefix(&mut row, left, d - usize::from(strict), -1.);
        db.add_row(..=0, row);
    }
}
#[derive(Default)]
struct Permutation {
    mobile: BTreeMap<usize, Dates>,
    latest: BTreeMap<usize, Dates>,
    moved: Vec<Col>,
    routes: Vec<Handoff>,
    exchanges: Vec<Exchange>,
    pending: BTreeSet<(usize, usize)>,
    deferred: BTreeSet<(usize, usize)>,
    demand: BTreeMap<usize, (Col, bool)>,
}
impl Permutation {
    fn model(
        t: &Index<'_>,
        c: &Config,
        anchor: [usize; 2],
        bands: &[Band],
        db: &mut RowProblem,
    ) -> Option<Self> {
        let mut out = Self::default();
        for (g, &[lo, hi]) in bands.iter().enumerate() {
            let mut predecessors = vec![vec![]; hi - lo];
            let mut prev = None;
            for i in lo..hi {
                let op = t.p.ops[i];
                let pred = &mut predecessors[i - lo];
                for v in [op.a, op.b] {
                    if v >= N + lo && !pred.contains(&(v - N)) {
                        if c.redirect > 0 && t.tags[v] >> 31 != 0 && t.lives[v].2 > 1 {
                            out.deferred.insert((v, i));
                        } else if c.rebalance > 0 && op.code == Code::Add && t.lives[v].2 == 1 {
                            out.pending.insert((v, i));
                        } else {
                            pred.push(v - N)
                        }
                    }
                }
                if c.fixed && op.code != Code::Copy {
                    if let Some(j) = prev.filter(|j| !pred.contains(j)) {
                        pred.push(j)
                    }
                    prev = Some(i)
                }
            }
            let mut first = vec![lo; hi - lo];
            let mut last = vec![hi - 1; hi - lo];
            if c.drift > 0 {
                for i in lo..hi {
                    first[i - lo] = lo.max(i.saturating_sub(c.drift));
                    last[i - lo] = (hi - 1).min(i + c.drift)
                }
            }
            for j in 0..hi - lo {
                for &p in &predecessors[j] {
                    first[j] = first[j].max(first[p - lo] + 1)
                }
            }
            for j in (0..hi - lo).rev() {
                for &p in &predecessors[j] {
                    last[p - lo] = last[p - lo].min(last[j] - 1)
                }
            }
            let mut at = vec![vec![]; hi - lo];
            let mut changed = vec![];
            let mut pos = 0;
            for i in lo..hi {
                let mut row = vec![];
                let mut dates = vec![];
                for slot in first[i - lo]..=last[i - lo] {
                    let fee = if c.mode & 137438953472 != 0 {
                        -(slot.abs_diff(i) as f64)
                    } else {
                        slot.abs_diff(i) as f64
                    };
                    let x = db.add_column_with_integrality(fee, 0..=1, true);
                    row.push((x, 1.));
                    if slot != i {
                        changed.push((x, 1.))
                    }
                    at[slot - lo].push((x, 1.));
                    dates.push((slot + 1, x));
                    pos += 1;
                }
                if row.is_empty() {
                    return None;
                }
                db.add_row(1..=1, row);
                out.mobile.insert(i, dates);
            }
            if pos < hi - lo {
                return None;
            }
            for row in at {
                db.add_row(1..=1, row)
            }
            for i in lo..hi {
                for &j in &predecessors[i - lo] {
                    before(db, &out.mobile[&j], &out.mobile[&i], true)
                }
            }
            if g == 0 && c.reverse {
                let a = out.mobile.get(&anchor[1])?;
                let b = out.mobile.get(&anchor[0])?;
                before(db, a, b, true)
            }
            if c.shifted > 0 {
                let moving = db.add_column_with_integrality(0., 0..=1, true);
                changed.push((moving, -1.));
                db.add_row(0.., changed);
                out.moved.push(moving)
            }
        }
        if c.shifted > 0 {
            db.add_row(c.shifted as i32.., out.moved.iter().map(|&x| (x, 1.)))
        }
        // A multi-reader value can retire at any of its last window's
        // readers. Select exactly the latest actual date.
        let mut users = BTreeMap::<usize, Vec<usize>>::new();
        for &[lo, hi] in bands {
            for i in lo..hi {
                let op = t.p.ops[i];
                for (j, &v) in [op.a, op.b].iter().enumerate() {
                    if j == 1 && op.code == Code::Copy {
                        break;
                    }
                    let (_, e, r) = t.lives[v];
                    if r > 1 && e <= hi {
                        users.entry(v).or_default().push(i)
                    }
                }
            }
        }
        for (v, uses) in users {
            if uses.len() < 2 {
                continue;
            }
            let mut choices = BTreeMap::<usize, Row>::new();
            for &i in &uses {
                for &(s, x) in &out.mobile[&i] {
                    choices.entry(s).or_default().push((x, 1.))
                }
            }
            let mut dates = vec![];
            for (s, mut row) in choices {
                let y = db.add_column(0., 0..=1);
                row.push((y, -1.));
                db.add_row(0.., row);
                dates.push((s, y))
            }
            db.add_row(1..=1, dates.iter().map(|&(_, x)| (x, 1.)));
            for &i in &uses {
                before(db, &out.mobile[&i], &dates, false)
            }
            out.latest.insert(v, dates);
        }
        Some(out)
    }
}
#[derive(Clone, Copy)]
struct Handoff {
    op: usize,
    field: usize,
    from: usize,
    to: usize,
    select: Col,
}

// Choose a sparse set of optional changes of supplier. Each touches two
// distinct raw carriers. The original source has at least one other
// reader. The alternative must be born before all dates of the reader.
impl Permutation {
    fn reroute(
        &mut self,
        t: &Index<'_>,
        c: &Config,
        rates: &Rates,
        db: &mut RowProblem,
    ) -> Option<()> {
        if c.redirect == 0 {
            return Some(());
        }
        let mut users = vec![vec![]; t.lives.len()];
        for (i, op) in t.p.ops.iter().enumerate() {
            users[op.a].push(i);
            if op.code != Code::Copy {
                users[op.b].push(i)
            }
        }
        let fee = |id: usize, e: usize, n: usize| {
            let s = t.lives[id].0;
            (1..Z)
                .map(|z| (n * z) as f64 + rates.total(s, e, z))
                .fold(f64::INFINITY, f64::min)
        };
        let mut queue = vec![];
        for (&i, dates) in &self.mobile {
            let op = t.p.ops[i];
            for (field, &v) in [op.a, op.b].iter().enumerate() {
                if field == 1 && op.code == Code::Copy {
                    break;
                }
                let (_, end, r) = t.lives[v];
                if t.tags[v] >> 31 == 0 || r < 2 {
                    continue;
                }
                let e = users[v].iter().copied().rev().find(|&j| j != i)? + 1;
                let id = t.tags[v] as usize % N;
                for &u in &t.aliases[id] {
                    let (s, f, m) = t.lives[u];
                    if u == v || m == 0 || s > i {
                        continue;
                    }
                    let max_s = s
                        .checked_sub(1)
                        .and_then(|j| self.mobile.get(&j))
                        .map_or(s, |x| x.last().unwrap().0);
                    if max_s >= dates[0].0 {
                        continue;
                    }
                    if c.reach > 0 && f + c.reach < i + 1 {
                        continue;
                    }
                    let g = f.max(i + 1);
                    let cost = fee(v, e, r - 1) + fee(u, g, m + 1) - fee(v, end, r) - fee(u, f, m);
                    let salt = scramble(c.seed ^ (i as u64).rotate_left(20) ^ u as u64);
                    let rank = if c.mode & 8796093022208 == 0 {
                        (cost * 1000.).round() as i32
                    } else {
                        0
                    };
                    queue.push((rank, salt, i, field, v, u));
                }
            }
        }
        queue.sort_unstable();
        let mut touched = BTreeSet::new();
        for (_, _, i, field, v, u) in queue {
            if touched.contains(&v) || touched.contains(&u) {
                continue;
            }
            touched.insert(v);
            touched.insert(u);
            let take = db.add_column_with_integrality(0., 0..=1, true);
            let keep = db.add_column(0., 0..=1);
            db.add_row(1..=1, [(take, 1.), (keep, 1.)]);
            self.routes.push(Handoff {
                op: i,
                field,
                from: v,
                to: u,
                select: take,
            });
            for (id, conditional, donor) in [(v, keep, true), (u, take, false)] {
                self.demand.insert(id, (conditional, donor));
                let mut mandatory = vec![];
                let mut last_fixed = 0usize;
                for &j in &users[id] {
                    if j == i {
                        continue;
                    }
                    if let Some(x) = self.mobile.get(&j) {
                        mandatory.push(x.clone())
                    } else {
                        last_fixed = last_fixed.max(j + 1)
                    }
                }
                if last_fixed > 0 {
                    mandatory.push(vec![(last_fixed, db.add_column(0., 1..=1))]);
                }
                // Gated copies of the variably timed read. They sum to
                // its inclusion indicator and inherit the selected date.
                let mut due = vec![];
                let mut active = vec![(conditional, -1.)];
                for &(s, x) in &self.mobile[&i] {
                    let y = db.add_column(0., 0..=1);
                    db.add_row(..=0, [(y, 1.), (x, -1.)]);
                    due.push((s, y));
                    active.push((y, 1.))
                }
                db.add_row(0..=0, active);
                let mut candidates = BTreeMap::<usize, Row>::new();
                for &(s, x) in mandatory.iter().flatten().chain(&due) {
                    candidates.entry(s).or_default().push((x, 1.))
                }
                let mut end = vec![];
                for (s, mut row) in candidates {
                    if s < last_fixed {
                        continue;
                    }
                    let y = db.add_column(0., 0..=1);
                    row.push((y, -1.));
                    db.add_row(0.., row);
                    end.push((s, y));
                }
                db.add_row(1..=1, end.iter().map(|&(_, y)| (y, 1.)));
                for d in mandatory {
                    before(db, &d, &end, false)
                }
                for &(s, _) in &end {
                    let mut row = vec![];
                    prefix(&mut row, &end, s, 1.);
                    row.extend(due.iter().filter(|x| x.0 > s).map(|x| (x.1, 1.)));
                    db.add_row(..=1, row);
                }
                self.latest.insert(id, end);
            }
            if self.routes.len() >= c.redirect {
                break;
            }
        }
        // A redirected product may precede the discarded supplier.
        // Keep every unswitched precedence in the same model.
        for &(v, i) in &self.deferred {
            let source = &self.mobile[&(v - N)];
            let reader = &self.mobile[&i];
            let switched = self.routes.iter().find(|h| h.op == i && h.from == v);
            for &(at, _) in reader {
                let mut row = vec![];
                prefix(&mut row, reader, at, 1.);
                prefix(&mut row, source, at - 1, -1.);
                if let Some(h) = switched {
                    row.push((h.select, -1.))
                }
                db.add_row(..=0, row);
            }
        }
        if c.mode & 4398046511104 != 0 {
            if self.routes.is_empty() {
                return None;
            }
            db.add_row(1.., self.routes.iter().map(|e| (e.select, 1.)))
        }
        Some(())
    }
}

#[derive(Clone, Copy)]
struct Term {
    v: usize,
    at: usize,
    side: usize,
}
#[derive(Clone, Copy)]
struct Exchange {
    left: Term,
    right: Term,
    select: Col,
}

fn gated(db: &mut RowProblem, dates: Option<&Dates>, at: usize, x: Col) -> Dates {
    let Some(dates) = dates else {
        return vec![(at, x)];
    };
    let mut row = vec![(x, -1.)];
    let mut out = vec![];
    for &(d, y) in dates {
        let z = db.add_column(0., 0..=1);
        db.add_row(..=0, [(z, 1.), (y, -1.)]);
        row.push((z, 1.));
        out.push((d, z));
    }
    db.add_row(0..=0, row);
    out
}

impl Permutation {
    // Exchange the use dates of two single-reader terms of the same
    // output. Chronology must hold on the two edges that are selected.
    fn reassociate(
        &mut self,
        t: &Index<'_>,
        c: &Config,
        rates: &Rates,
        db: &mut RowProblem,
    ) -> Option<()> {
        if c.rebalance == 0 {
            return Some(());
        }
        let mut groups = vec![vec![]; 256];
        for (i, op) in t.p.ops.iter().enumerate() {
            if op.code != Code::Add {
                continue;
            }
            for (side, &v) in [op.a, op.b].iter().enumerate() {
                if t.lives[v].2 == 1 {
                    groups[(t.tags[v] >> 16) as usize].push(Term { v, at: i, side })
                }
            }
        }
        let first = |i: usize| self.mobile.get(&i).map_or(i + 1, |x| x[0].0);
        let last = |i: usize| self.mobile.get(&i).map_or(i + 1, |x| x.last().unwrap().0);
        let best = |v: usize, op: usize| {
            let start = last(v - N);
            let end = first(op);
            (1..Z)
                .map(|z| z as f64 + rates.total(start.min(end), end, z))
                .fold(f64::INFINITY, f64::min)
        };
        let mut candidates = vec![];
        for group in groups {
            for (k, &a) in group.iter().enumerate() {
                for &b in &group[k + 1..] {
                    if a.at == b.at
                        || a.v == N + b.at
                        || b.v == N + a.at
                        || first(a.v - N) >= last(b.at)
                        || first(b.v - N) >= last(a.at)
                    {
                        continue;
                    }
                    let mobile = |i: usize| usize::from(self.mobile.contains_key(&i));
                    let m = mobile(a.at) + mobile(b.at) + mobile(a.v - N) + mobile(b.v - N);
                    if m == 0 {
                        continue;
                    }
                    let salt = scramble(c.seed ^ (a.v as u64).rotate_left(20) ^ b.v as u64);
                    let cost =
                        best(a.v, b.at) + best(b.v, a.at) - best(a.v, a.at) - best(b.v, b.at);
                    let key = if c.mode & 8796093022208 == 0 {
                        (cost * 1000.).round() as i32
                    } else {
                        0
                    };
                    candidates.push(((key, 4 - m, salt), a, b))
                }
            }
        }
        candidates.sort_unstable_by_key(|x| x.0);
        let mut bound = BTreeMap::new();
        for (_, a, b) in candidates {
            if bound.contains_key(&a.v) || bound.contains_key(&b.v) {
                continue;
            }
            let swap = db.add_column_with_integrality(0., 0..=1, true);
            let keep = db.add_column(0., 0..=1);
            db.add_row(1..=1, [(keep, 1.), (swap, 1.)]);
            self.exchanges.push(Exchange {
                left: a,
                right: b,
                select: swap,
            });
            for (src, dst) in [(a, b), (b, a)] {
                bound.insert(src.v, swap);
                let mut end = gated(db, self.mobile.get(&src.at), src.at + 1, keep);
                end.extend(gated(db, self.mobile.get(&dst.at), dst.at + 1, swap));
                end.sort_unstable_by_key(|x| x.0);
                if let Some(birth) = self.mobile.get(&(src.v - N)) {
                    before(db, birth, &end, true);
                }
                self.latest.insert(src.v, end);
            }
            if self.exchanges.len() >= c.rebalance {
                break;
            }
        }
        for &(v, i) in &self.pending {
            if !bound.contains_key(&v) {
                before(db, &self.mobile[&(v - N)], &self.mobile[&i], true)
            }
        }
        if c.mode & 17592186044416 != 0 {
            if self.exchanges.is_empty() {
                return None;
            }
            db.add_row(1.., self.exchanges.iter().map(|x| (x.select, 1.)));
        }
        Some(())
    }
}

struct Task<'a> {
    id: usize,
    s: usize,
    e: usize,
    r: usize,
    possible: Vec<(usize, f64)>,
    birth: Option<&'a Dates>,
    death: Option<&'a Dates>,
}
struct Engine {
    db: RowProblem,
    plan: Permutation,
    picks: Vec<(usize, usize, Col)>,
    arcs: usize,
    rows: usize,
}
#[derive(Default)]
struct Stats {
    cols: usize,
    routes: usize,
    exchanges: usize,
    arcs: usize,
    rows: usize,
    lower: f64,
    status: String,
}
impl Stats {
    fn json(&self) -> Value {
        json!({"tiers":self.cols,"exchanges":self.exchanges,"routes":self.routes,"couplings":self.arcs,"rows":self.rows,"lower":self.lower,"status":self.status})
    }
}
type Events = Vec<BTreeMap<usize, Row>>;
fn couple(
    db: &mut RowProblem,
    lines: &mut Events,
    at: usize,
    dates: Option<&Dates>,
    options: &[(usize, Col)],
    amount: f64,
) -> usize {
    // One-hot operation dates and tier choices imply integral entries
    // of this transportation table. Only its margins need binaries.
    if let Some(choices) = dates {
        let mut totals: Vec<Row> = options.iter().map(|&(_, x)| vec![(x, -1.)]).collect();
        for &(s, job) in choices {
            let mut row = vec![(job, -1.)];
            for (j, &(z, _)) in options.iter().enumerate() {
                let x = db.add_column(0., 0..=1);
                lines[z].entry(s).or_default().push((x, amount));
                row.push((x, 1.));
                totals[j].push((x, 1.))
            }
            db.add_row(0..=0, row);
        }
        for row in totals {
            db.add_row(0..=0, row)
        }
        options.len() * choices.len()
    } else {
        for &(z, x) in options {
            lines[z].entry(at).or_default().push((x, amount));
        }
        0
    }
}
impl Engine {
    fn new(
        t: &Index<'_>,
        c: &Config,
        anchor: [usize; 2],
        bands: &[Band],
        rates: &Rates,
        target: usize,
        d: &mut Stats,
    ) -> Option<Self> {
        let mut db = RowProblem::new();
        let mut plan = Permutation::model(t, c, anchor, bands, &mut db)?;
        plan.reroute(t, c, rates, &mut db)?;
        d.routes = plan.routes.len();
        plan.reassociate(t, c, rates, &mut db)?;
        d.exchanges = plan.exchanges.len();
        let n = t.p.ops.len() + 1;
        let mut list = vec![];
        let mut free = vec![[0i16; Z]; n + 1];
        let mut credit = target as f64 - t.p.score() as f64 - plan.routes.len() as f64;
        for (i, &(s, e, r)) in t.lives.iter().enumerate() {
            if r == 0 {
                continue;
            }
            let old = t.p.tiers[i];
            let birth = s
                .checked_sub(1)
                .and_then(|j| plan.mobile.get(&j))
                .filter(|x| x.len() > 1);
            let death = plan
                .latest
                .get(&i)
                .or_else(|| plan.mobile.get(&(e - 1)))
                .filter(|x| x.len() > 1);
            let changeable = old <= c.ceiling
                && (c.horizon == 0
                    || bands
                        .iter()
                        .any(|&[a, b]| e > a.saturating_sub(c.horizon) && s < b + c.horizon));
            let original = rates.total(s, e, old) + (r * old) as f64;
            let r = r - usize::from(plan.demand.get(&i).is_some_and(|x| x.1));
            let max_s = birth.map_or(s, |x| x.last().unwrap().0);
            let min_e = death.map_or(e, |x| x.first().unwrap().0);
            let mut possible = vec![];
            for z in 1..Z {
                if z != old
                    && (!changeable
                        || z > c.ceiling
                        || c.project > 0 && old.abs_diff(z) > c.project)
                {
                    continue;
                }
                let f = (z * r) as f64 + rates.total(max_s.min(min_e), min_e, z) - original;
                possible.push((z, f))
            }
            let min = possible.iter().map(|x| x.1).fold(f64::INFINITY, f64::min);
            for x in &mut possible {
                x.1 -= min
            }
            credit -= min;
            list.push(Task {
                id: i,
                s,
                e,
                r,
                possible,
                birth,
                death,
            });
        }
        d.lower = target as f64 - credit;
        if credit < -TOL {
            d.status = "local".into();
            return None;
        }
        let mut cash = 0;
        let mut costs = vec![];
        let mut picks = vec![];
        let mut lines = vec![BTreeMap::new(); Z];
        let mut arcs = 0;
        for mut task in list {
            task.possible.retain(|p| p.1 <= credit + TOL);
            if task.possible.len() == 1
                && task.birth.is_none()
                && task.death.is_none()
                && !plan.demand.contains_key(&task.id)
            {
                let z = task.possible[0].0;
                if z != t.p.tiers[task.id] {
                    return None;
                }
                cash += task.r * z;
                free[task.s][z] -= 1;
                free[task.e][z] += 1;
                continue;
            }
            let mut options = vec![];
            let mut row = vec![];
            for &(z, _) in &task.possible {
                let fee = if c.mode & 274877906944 == 0 {
                    f64::from(z != t.p.tiers[task.id])
                } else {
                    (task.r * z) as f64
                };
                let x = db.add_column_with_integrality(fee, 0..=1, true);
                options.push((z, x));
                picks.push((task.id, z, x));
                costs.push((x, (z * task.r) as f64));
                row.push((x, 1.))
            }
            db.add_row(1..=1, row);
            if let Some(&(selected, _)) = plan.demand.get(&task.id) {
                let mut row = vec![(selected, -1.)];
                for &(z, x) in &options {
                    let use_z = db.add_column(0., 0..=1);
                    db.add_row(..=0, [(use_z, 1.), (x, -1.)]);
                    row.push((use_z, 1.));
                    costs.push((use_z, z as f64));
                }
                db.add_row(0..=0, row);
            }
            arcs += couple(&mut db, &mut lines, task.s, task.birth, &options, 1.);
            arcs += couple(&mut db, &mut lines, task.e, task.death, &options, -1.);
        }
        if cash > target {
            return None;
        }
        db.add_row(..=(target - cash) as i32, costs);
        let mut rows = 0;
        for (z, line) in lines.iter_mut().enumerate().skip(1) {
            if line.is_empty() {
                continue;
            }
            let mut last = 0;
            let mut previous = None;
            let mut it = line.iter_mut().peekable();
            let mut amount = (2 * z - 1) as i32;
            let mut index = 0;
            while let Some((&j, row)) = it.next() {
                if j >= n {
                    break;
                }
                while index < j {
                    amount += i32::from(free[index][z]);
                    index += 1
                }
                let end = it.peek().map_or(n, |(&k, _)| k);
                let mut cap = i32::MAX;
                while index < end {
                    amount += i32::from(free[index][z]);
                    cap = cap.min(amount);
                    index += 1;
                }
                if cap < 0 {
                    return None;
                }
                let slack = db.add_column(0., 0..=cap);
                row.push((slack, 1.));
                if let Some(prev) = previous {
                    row.push((prev, -1.))
                }
                let rhs = cap - last;
                db.add_row(rhs..=rhs, std::mem::take(row));
                previous = Some(slack);
                last = cap;
                rows += 1;
            }
        }
        Some(Self {
            db,
            plan,
            picks,
            arcs,
            rows,
        })
    }
    fn solve(
        self,
        p: &Program,
        c: &Config,
        target: usize,
        d: &mut Stats,
    ) -> Result<Option<(Program, Value)>, String> {
        d.cols = self.picks.len();
        d.arcs = self.arcs;
        d.rows = self.rows;
        if c.nodes == 0 {
            d.status = "untried".into();
            return Ok(None);
        }
        let mut m = self
            .db
            .try_optimise(Sense::Minimise)
            .map_err(|e| format!("disjoint order model {e:?}"))?;
        m.make_quiet();
        m.set_option("threads", 1);
        if c.millis > 0 {
            m.set_option("time_limit", c.millis as f64 / 1000.)
        }
        if c.mode & 549755813888 != 0 {
            m.set_option("mip_heuristic_effort", 0.);
            m.set_option("mip_detect_symmetry", false);
        }
        // HiGHS presolve can stall on the two windows rooted at ranks 5237/5239.
        m.set_option("presolve", "off");
        m.set_option("mip_max_nodes", c.nodes as i32);
        m.set_option("mip_max_improving_sols", 1);
        m.set_option("random_seed", (c.seed % 2_000_000_000) as i32);
        let r = m
            .try_solve()
            .map_err(|e| format!("disjoint order solve {e:?}"))?;
        d.status = format!("{:?}", r.status());
        if r.primal_solution_status() != HighsSolutionStatus::Feasible {
            return Ok(None);
        }
        let solution = r.get_solution();
        let pick = |x: Col| solution.columns()[x.index()] > 0.5;
        let mut tiers = p.tiers.clone();
        let mut changes = vec![];
        for (i, z, x) in self.picks {
            if pick(x) && tiers[i] != z {
                changes.push([i, tiers[i], z]);
                tiers[i] = z;
            }
        }
        let mut positions = (0..p.ops.len()).collect::<Vec<_>>();
        let mut placed = vec![];
        for (&i, dates) in &self.plan.mobile {
            let (j, _) = dates
                .iter()
                .find(|x| pick(x.1))
                .ok_or("missing disjoint order")?;
            positions[i] = j - 1;
            if positions[i] != i {
                placed.push([i, positions[i]])
            }
        }
        let lift = |v: usize| if v < N { v } else { N + positions[v - N] };
        let mut q = p.clone();
        let mut seen = vec![false; p.ops.len()];
        for (i, o) in p.ops.iter().enumerate() {
            let j = positions[i];
            if seen[j] {
                return Err("duplicate disjoint position".into());
            }
            seen[j] = true;
            q.ops[j] = crate::Op {
                code: o.code,
                a: lift(o.a),
                b: if o.code == Code::Copy {
                    lift(o.a)
                } else {
                    lift(o.b)
                },
            };
        }
        let mut routes = vec![];
        for h in &self.plan.routes {
            if pick(h.select) {
                let op = &mut q.ops[positions[h.op]];
                if h.field == 0 {
                    op.a = lift(h.to);
                    if op.code == Code::Copy {
                        op.b = op.a
                    }
                } else {
                    op.b = lift(h.to)
                }
                routes.push([h.op, h.from, h.to]);
            }
        }
        let mut sends = vec![];
        for e in &self.plan.exchanges {
            if !pick(e.select) {
                continue;
            }
            for (from, to) in [(e.left, e.right), (e.right, e.left)] {
                let op = &mut q.ops[positions[to.at]];
                if to.side == 0 {
                    op.a = lift(from.v)
                } else {
                    op.b = lift(from.v)
                }
            }
            sends.push([e.left.v, e.right.v]);
        }
        for (v, z) in tiers.into_iter().enumerate() {
            q.tiers[lift(v)] = z
        }
        for v in &mut q.outputs {
            *v = lift(*v)
        }
        if q.verify()? > target {
            return Err("disjoint allocation above target".into());
        }
        q.addresses()?;
        Ok(Some((
            q,
            json!({"tiers":changes,"order":placed,"routes":routes,"swaps":sends}),
        )))
    }
}
fn probes(p: &Program, bands: &[Band], changes: &Value, c: &Config) -> Vec<(usize, usize, u64)> {
    let mut anchors = bands.iter().map(|&[a, b]| (a + b) / 2).collect::<Vec<_>>();
    let lives = p.lives();
    for field in ["order", "routes", "tiers"] {
        for edit in changes[field].as_array().into_iter().flatten() {
            let i = edit[0].as_u64().unwrap() as usize;
            if field == "tiers" {
                let (s, e, _) = lives[i];
                if s > 0 {
                    anchors.push(s - 1)
                }
                if e < p.ops.len() {
                    anchors.push(e - 1)
                }
            } else {
                anchors.push(i)
            }
        }
    }
    let products = p
        .ops
        .iter()
        .enumerate()
        .filter_map(|(i, o)| (o.code == Code::Mul).then_some(i))
        .collect::<Vec<_>>();
    let mut centers = vec![];
    for hit in anchors {
        let rank = products.partition_point(|&i| i < hit);
        if centers.iter().all(|&x: &usize| rank.abs_diff(x) > 2) {
            centers.push(rank)
        }
    }
    let mut seen = BTreeSet::new();
    let mut windows = vec![];
    for j in 0..c.repair * 4 {
        let rank = centers[j % centers.len()];
        let salt = scramble(c.seed ^ (rank as u64).rotate_left(20) ^ j as u64);
        let width = [6, 8, 10, 12, 14, 16][(salt as usize >> 5) % 6];
        let shift = (salt as usize >> 12) % 5;
        let a = (rank + shift)
            .saturating_sub(width / 2 + 2)
            .min(products.len() - width);
        let b = a + width;
        if seen.insert((a, b)) {
            windows.push((a, b, salt));
        }
        if windows.len() >= c.repair {
            break;
        }
    }
    windows
}

pub(super) fn run(
    t: &Index<'_>,
    parent: &str,
    c: &Config,
    db: &mut Archive,
    start: Instant,
    rates: Rates,
) -> Result<Value, String> {
    let tasks = calendar::pairs(c, parent)?;
    let positions =
        t.p.ops
            .iter()
            .enumerate()
            .filter_map(|(i, o)| (o.code != Code::Copy).then_some(i))
            .collect::<Vec<_>>();
    if positions.len() != 7936 {
        return Err("disjoint order requires classical arithmetic counts".into());
    }
    let mut cases = Vec::new();
    let mut counts = BTreeMap::<String, usize>::new();
    let mut seen = BTreeSet::new();
    let mut states = 0;
    let mut accepted = 0;
    let mut best = None;
    let mut before = None;
    let mut repair = escape::Counts::default();
    let mut repaid = 0;
    let initial = t.p.score();
    let target = initial + c.debt - usize::from(!c.keep);
    let mut grade = (usize::MAX, 0usize);
    let mut winner = Value::Null;
    for &pair in &tasks {
        let anchor = pair.map(|i| positions[i - 1]);
        let bands = timeline(t, c, &rates, anchor)?;
        if !seen.insert((bands.clone(), c.reverse.then_some(anchor))) {
            continue;
        }
        if c.mode & 1099511627776 != 0 {
            eprintln!("calendar {pair:?} {bands:?}")
        }
        let mut d = Stats {
            status: "domain".into(),
            ..Default::default()
        };
        let result = if let Some(engine) = Engine::new(t, c, anchor, &bands, &rates, target, &mut d)
        {
            engine.solve(t.p, c, target, &mut d)?
        } else {
            None
        };
        states += d.cols + d.arcs;
        *counts.entry(d.status.clone()).or_default() += 1;
        let mut row = json!({"hint":pair,"anchors":anchor,"windows":bands,"model":d.json()});
        let mut stop = false;
        if let Some((q, changes)) = result {
            accepted += 1;
            let order_size = changes["order"].as_array().unwrap().len();
            let mut precursor = None;
            let mut q = q;
            if c.repair > 0 || c.settle > 0 {
                let windows = probes(&q, &bands, &changes, c);
                row["proposal"] = json!(q.score());
                if c.shadow {
                    q = t.p.clone()
                } else {
                    precursor = Some(q.clone())
                }
                if let Some((next, steps)) = escape::batch(&q, c, windows, &mut repair)? {
                    q = next;
                    row["patches"] = steps;
                }
                let savings = escape::price(&mut q, c, &mut repair)?;
                row["savings"] = json!(savings);
                row["after"] = json!(q.score());
                repaid += usize::from(q.score() <= initial);
            }
            let rank = (q.score(), usize::MAX - order_size);
            row["edits"] = changes;
            if rank < grade && (c.repair == 0 && c.settle == 0 || q.score() <= initial) {
                before = precursor;
                grade = rank;
                best = Some(q);
                winner = row.clone();
                stop = rank.0 < initial && c.mode & 8388608 == 0;
            }
        }
        if c.detail || cases.len() < 8 {
            cases.push(row);
        }
        if stop {
            break;
        }
    }
    let child = best.as_ref().unwrap_or(t.p);
    let score = child.verify()?;
    child.addresses()?;
    let text = child.emit()?;
    let key = sha256(&text);
    if !c.expected.is_empty() && key != c.expected {
        return Err(format!("unexpected disjoint result {key}"));
    }
    if db.official(&text)?["score"] != score || Program::parse(&text)?.verify()? != score {
        return Err("disjoint order endpoint failed verification".into());
    }
    let mut row = json!({"windows":seen.len(),"complete":accepted,"states":states,"stats":{"limited":0,"clipped":0,"skipped":0},
        "sha":key,"score":score,"copies":child.ops.len()-7936,"parent":parent,"initial":initial,"solved":best.is_some(),"winner":winner,
        "repair":repair.report(),"repaid":repaid,"panels":{"certificate":rates.digest,"pairs":tasks.len(),"target":target,"outcomes":counts,"detail":cases}});
    if c.submit && (score < initial || c.keep && score == initial && key != parent) {
        let note=format!("Choose linked physical orders in {} disjoint regions, with one consistent tier per long-lived value.",c.panels);
        let mut ancestor = parent.to_owned();
        if let Some(raw) = before.filter(|x| x != child) {
            let (digest, receipt) = escape::capture(db, parent, &raw, &note, start, true)?;
            ancestor = digest;
            row["precursor"] = receipt;
        }
        let rec = db.submit(&text, &ancestor, LANE, &note, start.elapsed().as_secs_f64())?;
        if rec.sha != key || rec.score != score {
            return Err("disjoint order submission mismatch".into());
        }
        row["receipt"] = json!([rec.seq, rec.status]);
    }
    if !c.output.is_empty() && best.is_some() {
        std::fs::write(&c.output, text).map_err(|e| e.to_string())?
    }
    row["seconds"] = json!(start.elapsed().as_secs_f64());
    Ok(row)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn seed() -> (Program, Rates) {
        let text = include_str!("../../../../../seeds/best_62036.ir");
        let p = Program::parse(text).unwrap();
        let base = Index::new(&p).unwrap();
        let data = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../seeds/best_62036.certificate.json"
        );
        let prices = Rates::load(&base, &sha256(text), data).unwrap();
        (p, prices)
    }
    // Exhaust both local swaps and every selected ordinary handoff.
    // Rebuild SSA directly and test allocation on the actual graph.
    fn trial(
        p: &Program,
        bands: &[Band],
        orders: usize,
        handoffs: &[Handoff],
        swaps: &[Exchange],
        switches: usize,
    ) -> Option<usize> {
        let mut q = p.clone();
        let mut map = (0..p.tiers.len()).collect::<Vec<_>>();
        for (k, h) in handoffs.iter().enumerate() {
            if switches >> k & 1 == 0 {
                continue;
            }
            if h.field == 0 {
                q.ops[h.op].a = h.to
            } else {
                q.ops[h.op].b = h.to
            }
        }
        for (k, x) in swaps.iter().enumerate() {
            if switches >> (k + handoffs.len()) & 1 == 0 {
                continue;
            }
            for (a, b) in [(x.left, x.right), (x.right, x.left)] {
                if a.side == 0 {
                    q.ops[a.at].a = b.v
                } else {
                    q.ops[a.at].b = b.v
                }
            }
        }
        for (j, &[a, b]) in bands.iter().enumerate() {
            assert_eq!(b, a + 2);
            if orders >> j & 1 == 0 {
                continue;
            }
            q.ops.swap(a, a + 1);
            q.tiers.swap(N + a, N + a + 1);
            map.swap(N + a, N + a + 1);
        }
        for o in &mut q.ops {
            o.a = map[o.a];
            o.b = if o.code == Code::Copy { o.a } else { map[o.b] };
        }
        for v in &mut q.outputs {
            *v = map[*v]
        }
        let cost = q.verify().ok()?;
        q.addresses().ok()?;
        Some(cost)
    }
    #[test]
    fn disjoint_windows_match_exhaustive_swaps_and_raw_handoffs() {
        let (p, rates) = seed();
        let t = Index::new(&p).unwrap();
        let mut positives = 0;
        let mut negatives = 0;
        let mut candidates = 0;
        let mut swaps_seen = 0;
        for (a, b) in [
            (0, 6),
            (1, 7),
            (9, 13),
            (11, 19),
            (23, 33),
            (12, 33),
            (7, 32),
            (20, 28),
            (2, 36),
            (17, 26),
            (1730, 1784),
            (3280, 3286),
            (5530, 5870),
            (7381, 7560),
            (9504, 9592),
        ] {
            let bands = [[a, a + 2], [b, b + 2]];
            for shifted in 0..=2 {
                let c = Config {
                    panels: 2,
                    span: 2,
                    shifted,
                    ceiling: 1,
                    horizon: 1,
                    nodes: 80,
                    redirect: 2,
                    rebalance: 2,
                    ..Default::default()
                };
                let mut d = Stats::default();
                let target = p.score() + 3;
                let model =
                    Engine::new(&t, &c, [a, a + 1], &bands, &rates, target, &mut d).unwrap();
                let routes = &model.plan.routes;
                candidates += routes.len();
                let swaps = &model.plan.exchanges;
                swaps_seen += swaps.len();
                let mut ok = false;
                for flags in 0..4usize {
                    if flags.count_ones() < shifted as u32 {
                        continue;
                    }
                    for edits in 0..1 << (routes.len() + swaps.len()) {
                        if trial(&p, &bands, flags, routes, swaps, edits)
                            .is_some_and(|cost| cost <= target)
                        {
                            ok = true
                        }
                    }
                }
                let actual = model.solve(&p, &c, target, &mut d).unwrap();
                assert_eq!(
                    actual.is_some(),
                    ok,
                    "bands {bands:?} shifted {shifted} {:?}",
                    d.json()
                );
                positives += usize::from(ok);
                negatives += usize::from(!ok);
            }
        }
        assert!(candidates > 0 && swaps_seen > 0 && positives > 0 && negatives > 0);
    }
}
