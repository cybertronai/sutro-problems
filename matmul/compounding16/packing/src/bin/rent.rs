#![recursion_limit = "256"]
//! Sparse pricing for a fixed operation graph. A variable x[v,k] moves
//! a fraction of value v from incumbent tier z to tier k. Maximize the
//! savings (z-k)*reads. At most one unit can leave v. At each full cut
//! incoming fractions cannot exceed outgoing fractions. Relaxing the
//! other cuts is safe for a lower bound. --all-cuts restores every
//! capacity constraint needed by the complete fractional model.
//! Add violated cuts and reprice absent columns until both tests pass.
//! The floating optimum is diagnostic. Only the rational prices checked
//! on the full IR by the independent verifier are certificate evidence.
//! --dots also reassigns every single-use partial to a legal later
//! addition of its output. Check those prices with dot-bound.
#[path = "rent/batch.rs"]
mod batch;
#[path = "rent/blocks.rs"]
mod blocks;
#[path = "rent/carriers.rs"]
mod carriers;
#[path = "rent/compact.rs"]
mod compact;
#[path = "rent/cross.rs"]
mod cross;
#[path = "rent/differences.rs"]
mod differences;
#[path = "rent/exchange.rs"]
mod exchange;
#[path = "rent/forks.rs"]
mod forks;
#[path = "rent/incumbent.rs"]
mod incumbent;
#[path = "rent/integer.rs"]
mod integer;
#[path = "rent/live.rs"]
mod live;
#[path = "rent/relays.rs"]
mod relays;
#[path = "rent/screen.rs"]
mod screen;
#[path = "rent/timed.rs"]
mod timed;
#[path = "rent/trees.rs"]
mod trees;
#[path = "rent/twists.rs"]
mod twists;
use carriers::{Kind, Scope, Variant};
use highs::{Col, ColProblem, HighsModelStatus, Model, Row, Sense};
use serde_json::json;
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::time::Instant;
use sutro16::{work, Archive, Code, Program};
use sutro_pack::expanded::{self, Timeline};
const EPS: f64 = 1e-7;
const UNIT: i64 = 1_000_000_000;

/// All replacement families in an LP round see the same rounded
/// cumulative prices. Construct each representation at most once
/// and drop it before the solver changes the dual variables.
struct RoundPrices<'a> {
    prefix: &'a [Vec<f64>],
    ticks: std::cell::OnceCell<Vec<Vec<i64>>>,
    transfers: std::cell::OnceCell<sutro_pack::relay::Rents>,
}
impl<'a> RoundPrices<'a> {
    fn new(prefix: &'a [Vec<f64>]) -> Self {
        Self {
            prefix,
            ticks: Default::default(),
            transfers: Default::default(),
        }
    }
    fn ticks(&self) -> &[Vec<i64>] {
        self.ticks.get_or_init(|| {
            self.prefix
                .iter()
                .map(|row| {
                    assert!(row.last().unwrap().abs() < 1e6);
                    row.iter()
                        .map(|x| (x * UNIT as f64).round() as i64)
                        .collect()
                })
                .collect()
        })
    }
    fn transfers(&self) -> &sutro_pack::relay::Rents {
        self.transfers
            .get_or_init(|| sutro_pack::relay::Rents::new(self.ticks(), UNIT))
    }
}

type Life = (usize, usize, usize);
struct Prices {
    differences: Option<differences::Differences>,
    start: Vec<f64>,
    elastic: Vec<Col>,
    separated: Option<Col>,
    separated_slack: f64,
    allowance: f64,
    bias: Vec<Vec<f64>>,
    active: Vec<BTreeMap<usize, Row>>,
    nodes: Vec<(usize, usize)>,
    covered: Vec<Vec<bool>>,
    space: Vec<Vec<i32>>,
    all: bool,
    horizon: usize,
    k: usize,
}
impl Prices {
    fn new(p: &Program, live: &[Life]) -> Result<Self, String> {
        let k = p.tiers.iter().max().ok_or("missing tiers")? + 1;
        if k >= 64 {
            return Err("too many tiers".into());
        }
        let horizon = p.ops.len() + 1;
        let mut occ = vec![vec![0i32; horizon + 1]; k + 1];
        for (v, &(a, b, w)) in live.iter().enumerate() {
            if w == 0 && a == b {
                continue;
            }
            if w == 0 || b <= a {
                return Err("unused variable".into());
            }
            let x = &mut occ[p.tiers[v]];
            x[a] += 1;
            x[b] -= 1;
        }
        let mut space = vec![vec![0; horizon]; k + 1];
        for z in 1..=k {
            let mut used = 0;
            for t in 0..horizon {
                used += occ[z][t];
                let cap = (2 * z - 1) as i32;
                if !(0..=cap).contains(&used) {
                    return Err("invalid original assignment".into());
                }
                space[z][t] = cap - used;
            }
        }
        Ok(Self {
            differences: None,
            start: vec![],
            elastic: vec![],
            separated: None,
            separated_slack: 0.,
            allowance: 0.,
            bias: vec![],
            active: vec![BTreeMap::new(); k + 1],
            nodes: vec![],
            covered: vec![vec![false; horizon]; k + 1],
            space,
            all: false,
            horizon,
            k,
        })
    }
    fn add(&mut self, z: usize, t: usize, row: Row) {
        assert!((self.all || self.space[z][t] == 0) && !self.covered[z][t]);
        self.active[z].insert(t, row);
        self.nodes.push((z, t));
        self.covered[z][t] = true;
    }
    fn init(&mut self, model: &mut ColProblem, p: &Program, live: &[Life], radius: usize) {
        // For each tier stab the lifetimes just above it with a greedy
        // minimum set of full cuts. Leave unstabbed intervals for pricing.
        let mut intervals = vec![vec![]; self.k + 1];
        for (v, &(a, b, _)) in live.iter().enumerate() {
            let z = p.tiers[v];
            for group in &mut intervals[z.saturating_sub(radius).max(1)..z] {
                group.push((b, a))
            }
        }
        for (z, v) in intervals.iter_mut().enumerate().skip(1) {
            v.sort_unstable();
            let mut prev = None;
            for &(b, a) in &*v {
                if prev.is_some_and(|t| t >= a) {
                    continue;
                }
                if let Some(t) = (a..b).rev().find(|&t| self.space[z][t] == 0) {
                    self.add(z, t, model.add_row(..=0));
                    prev = Some(t);
                }
            }
        }
    }
    // Center the objective at already verified rents. Only use tight
    // capacity cuts with no initial slack. If A x + s = 0 replaces
    // A x <= 0, subtracting lambda*(A x + s) preserves every feasible
    // objective while making the zero dual correspond to lambda.
    fn center(
        &mut self,
        model: &mut ColProblem,
        key: &str,
        file_hint: Option<&PathBuf>,
        lift: &[usize],
        sites: &[expanded::Site],
        positions: &[(usize, usize)],
        relay: bool,
        slot_lift: &[usize],
    ) -> Result<serde_json::Value, String> {
        let file = work()
            .join("certs")
            .join(format!("{}.regroup.json", &key[..16]));
        let regular = work()
            .join("certs")
            .join(format!("{}.certificate.json", &key[..16]));
        let more = if key.starts_with("f975e0d3") {
            sutro16::home().join("seeds/best_62036.certificate.json")
        } else {
            sutro16::home()
                .join("packing/proofs")
                .join(format!("{}.certificate.json", &key[..16]))
        };
        let candidate = file_hint
            .cloned()
            .into_iter()
            .chain([file, regular, more])
            .find(|f| f.exists())
            .ok_or("no warm prices for this digest")?;
        let data: serde_json::Value =
            serde_json::from_slice(&std::fs::read(candidate).map_err(|e| e.to_string())?)
                .map_err(|e| e.to_string())?;
        if data["ir_sha256"] != key {
            return Err("warm price digest mismatch".into());
        }
        let mut y = vec![];
        let timed = !positions.is_empty() && data["addition_timing"]["slots"] == json!(positions);
        let moving = &data["relay_paths"]["motion"];
        let old_sites: Vec<expanded::Site> = data["relay_paths"]
            .get("sites")
            .map(|v| serde_json::from_value(v.clone()))
            .transpose()
            .map_err(|e| e.to_string())?
            .unwrap_or_default();
        if !old_sites.is_empty() && !relay {
            return Err("relay site prices require sum transfers".into());
        }
        if !moving.is_null() && (old_sites != sites || moving["slots"] != json!(positions)) {
            return Err("warm arithmetic shifts require identical execution and copy slots".into());
        }
        let source_lift;
        let slot_lift = if !old_sites.is_empty() && moving.is_null() {
            source_lift = expanded::lift_sites(slot_lift, sites, &old_sites)?;
            &source_lift[..]
        } else {
            slot_lift
        };
        let path = relay
            && data["relay_paths"]["expanded_prices"].is_array()
            && (moving.is_null() || moving["slots"] == json!(positions));
        let expanded = path
            || timed
            || (!relay && !sites.is_empty() && data["input_trees"]["sites"] == json!(sites));
        let price_table = if path {
            &data["relay_paths"]["expanded_prices"]
        } else if timed {
            &data["addition_timing"]["expanded_prices"]
        } else if expanded {
            &data["input_trees"]["expanded_prices"]
        } else {
            &data["capacity_prices"]
        };
        let rows: Vec<[usize; 4]> =
            serde_json::from_value(price_table.clone()).map_err(|e| e.to_string())?;
        let mut combined = BTreeMap::<(usize, usize), f64>::new();
        for [z, t, n, d] in rows {
            if z == 0
                || (if expanded {
                    t >= self.horizon
                } else {
                    t >= lift.len() - 1
                })
                || d == 0
            {
                return Err("invalid warm prices".into());
            }
            let t = if path && moving.is_null() {
                if t > 2 * (slot_lift.len() - 2) {
                    return Err("price extends past relay timeline".into());
                }
                sutro_pack::relay::lift_cut(slot_lift, t)
            } else if expanded {
                t
            } else {
                lift[t]
            };
            if n > 0 && z <= self.k && (self.space[z][t] == 0 || self.all) {
                *combined.entry((z, t)).or_default() += n as f64 / d as f64;
            }
        }
        for ((z, t), price) in combined {
            let cap = self.space[z][t];
            // At a cut with slack cap, Ax+s=cap. Subtracting the
            // rent times this equality introduces a known constant.
            self.allowance += cap as f64 * price;
            let mut rhs = cap;
            if self.differences.is_some() {
                if let Some(&(level, other)) = self.nodes.last() {
                    if level == z {
                        rhs -= self.space[z][other];
                    }
                }
            }
            let row = model.add_row(rhs..=rhs);
            self.add(z, t, row);
            if self.differences.is_none() {
                model.add_column(-price, 0.., [(row, 1.)]);
            }
            y.push(price);
        }
        self.bias = self.prefix(&y);
        self.start = y;
        Ok(data)
    }
    fn diff(&self, z: usize, a: usize, b: usize) -> f64 {
        if self.bias.is_empty() {
            0.
        } else {
            self.bias[z][b] - self.bias[z][a]
        }
    }
    fn prefix(&self, duals: &[f64]) -> Vec<Vec<f64>> {
        assert_eq!(duals.len(), self.nodes.len());
        let mut prefix = vec![vec![0.; self.horizon + 1]; self.k + 1];
        for (&(z, t), &d) in self.nodes.iter().zip(duals) {
            assert!(d >= -1e-6);
            prefix[z][t + 1] = d.max(0.);
        }
        for row in &mut prefix {
            for i in 1..row.len() {
                row[i] += row[i - 1]
            }
        }
        prefix
    }
    fn col_base(&self) -> usize {
        self.start.len() + self.elastic.len()
    }
    // A free variable with coefficient 1 and bounds [-sigma,sigma]
    // adds sigma*|lambda-lambda0| to the dual objective for a warm
    // capacity row. Shrink these bounds to exactly zero before
    // accepting any objective, certificate or primal solution.
    fn stabilize(&mut self, model: &mut Model, sigma: f64) {
        if self.separated.is_some() {
            self.separated_slack = sigma;
        }
        if self.elastic.is_empty() && sigma > 0. {
            for i in 0..self.start.len() {
                let col = model.add_col(0., -sigma..=sigma, self.slack_terms(i));
                self.elastic.push(col);
            }
        } else {
            for &col in &self.elastic {
                model.change_column_bounds(col, -sigma..=sigma);
            }
        }
    }
    fn violations(&self, columns: &Columns, x: &[f64]) -> Vec<(usize, usize)> {
        let mut diff = vec![vec![0.; self.horizon + 1]; self.k + 1];
        for (z, intervals) in columns.by_tier.iter().enumerate() {
            for &(col, a, b, d) in intervals {
                let amount = x[col.index() - self.col_base()];
                if amount < EPS {
                    continue;
                }
                diff[z][a] += amount * d;
                diff[z][b] -= amount * d;
            }
        }
        let mut cuts = vec![];
        for (z, delta) in diff.iter().enumerate().skip(1) {
            let mut run = 0.;
            let mut best = EPS;
            let mut peak = None;
            for (t, &dx) in delta.iter().enumerate().take(self.horizon) {
                run += dx;
                let over = run - self.space[z][t] as f64 - self.separated_slack;
                if (self.all || self.space[z][t] == 0) && !self.covered[z][t] && over > EPS {
                    if over > best {
                        peak = Some(t);
                        best = over
                    }
                } else if let Some(s) = peak.take() {
                    cuts.push((z, s));
                    best = EPS;
                }
            }
            if let Some(s) = peak {
                cuts.push((z, s))
            }
        }
        cuts
    }
}
/// Every original value has one column family with its original end.
/// A partial also has a family for each alternative successor within a
/// legal holding interval. The first n families retain the original index.
struct Columns {
    owner: Vec<Row>,
    shift: Vec<Option<(usize, Row)>>,
    offset: usize,
    routes: Vec<(usize, usize)>,
    birth: Vec<usize>,
    incidence: Vec<Vec<(usize, usize, Row)>>,
    ports: Vec<Option<[(usize, Row); 2]>>,
    tie: Vec<Option<(usize, Row, f64)>>,
    standard: usize,
    raw: carriers::Network,
    trees: trees::Inventory,
    blocks: blocks::Blocks,
    relays: relays::Relays,
    forks: forks::Forks,
    screen: screen::Screen,
    plans: Vec<Variant>,
    used: Vec<u64>,
    by_tier: Vec<Vec<(Col, usize, usize, f64)>>,
    ids: Vec<Col>,
    items: Vec<(usize, usize)>,
}
impl Columns {
    fn new(
        model: &mut ColProblem,
        p: &Program,
        live: &[Life],
        k: usize,
        dots: bool,
        scope: Scope,
    ) -> Result<Self, String> {
        let owner = (0..live.len())
            .map(|_| model.add_row(..=1))
            .collect::<Vec<_>>();
        let mut routes = live
            .iter()
            .enumerate()
            .map(|(v, &(_, b, _))| (v, b))
            .collect::<Vec<_>>();
        let mut offset = live.len();
        let mut shift = vec![None; p.ops.len() + 2];
        if dots {
            let mut buckets = vec![vec![]; 256];
            for (v, tag) in p.tags()?.into_iter().enumerate().skip(512) {
                if tag & (1 << 31) != 0 {
                    continue;
                }
                if p.ops[v - 512].code == Code::Copy || live[v].2 != 1 {
                    return Err("requires single-consumer partials".into());
                }
                buckets[(tag >> 16) as usize].push(v);
            }
            for group in buckets {
                let mut pending = 0;
                let mut ends = vec![];
                for &v in &group {
                    if p.ops[v - 512].code == Code::Mul {
                        pending += 1
                    } else {
                        if pending < 2 {
                            return Err("unexpected reduction order".into());
                        }
                        pending -= 1;
                        let at = live[v].0;
                        shift[at] = Some((offset, model.add_row(0..=0)));
                        offset += 1;
                        ends.push((at, pending == 1))
                    }
                }
                if pending != 1 {
                    return Err("unexpected terminal count".into());
                }
                for v in group {
                    let (a, b, _) = live[v];
                    for &(end, flush) in &ends {
                        if end <= a {
                            continue;
                        }
                        if end != b {
                            if shift[b].is_none() {
                                return Err("unexpected movable final".into());
                            }
                            routes.push((v, end));
                        }
                        // After an addition that leaves only one token, the
                        // new result is the only possible survivor.
                        if flush {
                            break;
                        }
                    }
                }
            }
        }
        let raw = carriers::Network::new(model, &mut offset, p, scope)?;
        let mut used = vec![0u64; routes.len()];
        for (v, &z) in p.tiers.iter().enumerate() {
            used[v] = 1 << z
        }
        Ok(Self {
            owner,
            shift,
            offset,
            standard: routes.len(),
            birth: vec![],
            incidence: vec![],
            ports: vec![],
            tie: vec![],
            raw,
            trees: Default::default(),
            blocks: Default::default(),
            relays: Default::default(),
            forks: Default::default(),
            screen: Default::default(),
            plans: vec![],
            routes,
            used,
            by_tier: vec![vec![]; k + 1],
            ids: vec![],
            items: vec![],
        })
    }
    fn add(
        &mut self,
        lp: &mut Model,
        prices: &Prices,
        p: &Program,
        live: &[Life],
        route: usize,
        k: usize,
    ) {
        if route == relays::RELAY {
            return self.relay_column(lp, prices, p, live, k);
        }
        if route == blocks::BLOCK {
            return self.block_column(lp, prices, p, live, k);
        }
        if route == trees::TREE {
            return self.tree_column(lp, prices, p, live, k);
        }
        let (v, end) = self.routes[route];
        let (a, b, w) = live[v];
        let z = p.tiers[v];
        assert_eq!(self.used[route] & (1 << k), 0);
        self.used[route] |= 1 << k;
        let mut terms = vec![(self.owner[v], 1.)];
        let mut charge = k * w;
        let start = self.birth.get(route).copied().unwrap_or(a);
        let mut adjust = prices.diff(z, a, b) - prices.diff(k, start, end);
        if let Some(Some(ports)) = self.ports.get(start) {
            for &(_, row) in ports {
                terms.push((row, -1.))
            }
        } else if start != a {
            terms.push((self.shift[a].unwrap().1, 2.));
            terms.push((self.shift[start].unwrap().1, -2.));
        }
        if route >= self.standard {
            let plan = self.plans[route - self.standard];
            adjust += self.raw.link(plan, &mut terms);
            charge = k * plan.reads.count_ones() as usize;
        } else if end != b {
            terms.push((self.shift[end].unwrap().1, 1.));
            terms.push((self.shift[b].unwrap().1, -1.));
        }
        if let Some(&Some((_, row, d))) = self.tie.get(start) {
            terms.push((row, d))
        }
        if !self.incidence.is_empty() {
            for &(_, _, row) in &self.incidence[start] {
                terms.push((row, -1.))
            }
            for &(id, _, row) in &self.incidence[end] {
                if id == v {
                    terms.push((row, 1.))
                }
            }
        }
        let segments = timed::changes(z, a, b, k, start, end);
        // Emit at most one coefficient per active capacity row. An
        // earlier or later birth in the same tier overlaps its old life.
        let first = terms.len();
        for &(level, lo, hi, d) in &segments {
            prices.add_interval(&mut terms, level, lo, hi, d);
        }
        prices.merge(&mut terms, first);
        let col = lp.add_col((z * w) as f64 - charge as f64 + adjust, 0.., terms);
        for &(level, lo, hi, d) in &segments {
            if lo < hi {
                self.by_tier[level].push((col, lo, hi, d))
            }
        }
        assert_eq!(col.index(), self.items.len() + prices.col_base());
        self.ids.push(col);
        self.items.push((route, k));
    }
    fn cut(&self, lp: &mut Model, prices: &mut Prices, z: usize, t: usize) {
        if prices.differences.is_some() {
            prices.delta_cut(lp, z, t, &self.by_tier[z]);
            return;
        }
        let terms = self.by_tier[z]
            .iter()
            .filter_map(|&(col, a, b, d)| (a <= t && t < b).then_some((col, d)));
        let noise = prices.separated.map(|col| (col, -1.));
        let row = lp.add_row(..=prices.space[z][t], terms.chain(noise));
        prices.add(z, t, row);
    }
    /// A tight floating point warm start can repeatedly return a column
    /// already in the model. Compare all coefficients and binding rows.
    /// The price certificate is always recomputed with integer arithmetic.
    fn represented(&self, (kind, index): (usize, usize)) -> bool {
        if kind != relays::RELAY && kind != trees::TREE {
            return false;
        }
        self.items.iter().rev().any(|&(mode, j)| {
            if mode != kind {
                return false;
            }
            if kind == relays::RELAY {
                let (a, b) = (&self.relays.plans[index], &self.relays.plans[j]);
                a.v == b.v && a.end == b.end && a.legs == b.legs && a.reads == b.reads
            } else {
                let (a, b) = (&self.trees.variants[index], &self.trees.variants[j]);
                a.root == b.root
                    && a.values == b.values
                    && a.bindings == b.bindings
                    && self.trees.binding[index]
                        .iter()
                        .map(|x| x.0)
                        .eq(self.trees.binding[j].iter().map(|x| x.0))
            }
        })
    }
    fn missing(
        &mut self,
        p: &Program,
        live: &[Life],
        duals: &[f64],
        round: &RoundPrices<'_>,
    ) -> Vec<(usize, usize)> {
        let prefix = round.prefix;
        let mut todo = vec![];
        for (route, &(v, end)) in self.routes[..self.standard].iter().enumerate() {
            let (a, b, w) = live[v];
            let z = p.tiers[v];
            if w == 0 || self.trees.pooled.get(v) == Some(&true) {
                continue;
            }
            let mut low = (w * z) as f64 + prefix[z][b] - prefix[z][a] - duals[v] - EPS;
            if end != b {
                low += duals[self.shift[b].unwrap().0] - duals[self.shift[end].unwrap().0]
            }
            let start = self.birth.get(route).copied().unwrap_or(a);
            if let Some(Some(ports)) = self.ports.get(start) {
                for &(idx, _) in ports {
                    low += duals[idx]
                }
            } else if start != a {
                low += 2. * (duals[self.shift[start].unwrap().0] - duals[self.shift[a].unwrap().0]);
            }
            if let Some(&Some((index, _, d))) = self.tie.get(start) {
                low -= duals[index] * d
            }
            if !self.incidence.is_empty() {
                for &(_, idx, _) in &self.incidence[start] {
                    low += duals[idx]
                }
                for &(id, idx, _) in &self.incidence[end] {
                    if id == v {
                        low -= duals[idx]
                    }
                }
            }
            let base = low + EPS;
            let mut best = 0;
            for k in 1..prefix.len() {
                if self.used[route] & (1 << k) != 0 {
                    continue;
                }
                let fee = (w * k) as f64 + prefix[k][end] - prefix[k][start];
                if fee < low {
                    low = fee;
                    best = k
                }
            }
            if best > 0 {
                self.screen.include(v, base - low);
                todo.push((route, best))
            }
        }
        for plan in self.raw.price(p, live, duals, prefix) {
            let route = self.routes.len();
            self.routes.push((plan.id, plan.end));
            self.plans.push(plan);
            self.used.push(0);
            todo.push((route, plan.tier));
        }
        todo.extend(self.trees.price(p, live, duals, round));
        self.block_prices(p, live, duals, round, &mut todo);
        self.relay_prices(p, live, duals, round, &mut todo);
        todo
    }
    fn recover(
        &self,
        p: &Program,
        live: &[Life],
        x: &[f64],
    ) -> Result<(Program, usize, usize, usize), String> {
        if !self.blocks.bind.is_empty() {
            self.check_crossings(x)?;
        }
        let mut tree_choices = vec![];
        let mut paths = vec![];
        let mut branching = vec![];
        let mut selected = vec![];
        let mut child = p.clone();
        let mixed = self.set_kinds(&mut child, x)?;
        for (v, &(_, _, w)) in live.iter().enumerate() {
            if w == 0 {
                child.tiers[v] = 0
            }
        }
        let mut ends = live.iter().map(|q| q.1).collect::<Vec<_>>();
        let mut births = live.iter().map(|q| q.0).collect::<Vec<_>>();
        let mut used = vec![false; live.len()];
        let (mut count, mut rerouted) = (0, 0);
        for (&(route, k), &amount) in self.items.iter().zip(x) {
            if amount < 0.5 {
                continue;
            }
            if route == relays::RELAY {
                let plan = &self.relays.plans[k];
                let v = plan.v;
                if std::mem::replace(&mut used[v], true) {
                    return Err("duplicate path".into());
                }
                child.tiers[v] = plan.legs[0].0;
                count += plan.legs.len() - 1 + usize::from(child.tiers[v] != p.tiers[v]);
                rerouted += usize::from(ends[v] != plan.end);
                ends[v] = plan.end;
                paths.push(plan);
                continue;
            }
            if route == blocks::BLOCK {
                for raw in &self.blocks.inputs[k] {
                    let g = &self.trees.group[raw.root];
                    for &v in &g.members {
                        if std::mem::replace(&mut used[v], true) {
                            return Err("duplicate bundled input".into());
                        }
                    }
                    count += raw
                        .values
                        .iter()
                        .filter(|&&(v, z, _, _, _)| z != p.tiers[v])
                        .count();
                    tree_choices.push((raw, g));
                }
                for &(arc, z) in &self.blocks.plans[k].intervals {
                    let v = arc.owner + 511;
                    if std::mem::replace(&mut used[v], true) {
                        return Err("duplicate output plan".into());
                    }
                    if let Some(chain) = self.blocks.chains.get(&(k, arc.owner)) {
                        count += chain.legs.len() - 1;
                        paths.push(chain);
                    }
                    count += usize::from(p.tiers[v] != z);
                    rerouted += usize::from(arc.owner != arc.from || ends[v] != arc.until);
                    births[v] = arc.from;
                    ends[v] = arc.until;
                    child.tiers[v] = z;
                }
                continue;
            }
            if route == trees::TREE {
                let alt = &self.trees.variants[k];
                let g = &self.trees.group[alt.root];
                for &v in &g.members {
                    if std::mem::replace(&mut used[v], true) {
                        return Err("duplicate tree move".into());
                    }
                }
                count += alt
                    .values
                    .iter()
                    .filter(|&&(v, z, _, _, _)| z != p.tiers[v])
                    .count();
                if let Some(chain) = self.relays.replacements.get(&k) {
                    paths.push(chain);
                }
                if let Some(tree) = self.forks.plans.get(&k) {
                    // Rewire the selected arc's actual product ports. The
                    // original group below still identifies old SSA values.
                    let requests = self
                        .forks
                        .moved
                        .get(&k)
                        .map_or(g, |&j| &self.trees.moved[g.root][j].1);
                    branching.push((requests, tree));
                }
                tree_choices.push((alt, g));
                continue;
            }
            let (v, end) = self.routes[route];
            if used[v] {
                return Err("duplicate move".into());
            }
            used[v] = true;
            count += usize::from(p.tiers[v] != k);
            if route >= self.standard {
                selected.push(self.plans[route - self.standard])
            } else {
                births[v] = self.birth.get(route).copied().unwrap_or(births[v]);
                rerouted += usize::from(end != ends[v] || births[v] != live[v].0);
            }
            child.tiers[v] = k;
            ends[v] = end;
        }
        if rerouted > 0 && !self.birth.is_empty() {
            self.assemble_sums(p, &mut child, live, &births, &ends)?;
        } else if rerouted > 0 || mixed {
            let mut sources = vec![vec![]; self.shift.len()];
            let is_add = |t: usize| {
                if mixed {
                    t != 0 && t <= child.ops.len() && child.ops[t - 1].code == Code::Add
                } else {
                    self.shift[t].is_some()
                }
            };
            for (v, end) in ends.into_iter().enumerate() {
                // In a mixed exchange a former product consumer can
                // now be a sum. Never use a raw copy as a partial.
                if (!mixed || (v >= 512 && p.ops[v - 512].code != Code::Copy)) && is_add(end) {
                    sources[end].push(v)
                }
            }
            let active = (0..sources.len()).map(is_add).collect::<Vec<_>>();
            for (t, row) in sources.into_iter().enumerate() {
                if !active[t] {
                    continue;
                }
                if row.len() != 2 {
                    return Err("wrong addition arity".into());
                }
                let op = &mut child.ops[t - 1];
                let (mut a, mut b) = (row[0], row[1]);
                if a == op.b || b == op.a {
                    std::mem::swap(&mut a, &mut b)
                }
                op.a = a;
                op.b = b;
            }
        }
        let mut links = 0;
        for (alt, g) in tree_choices {
            links += alt.recover(g, &mut child);
        }
        if !paths.is_empty() || !branching.is_empty() {
            for chain in &paths {
                child.tiers[chain.v] = chain.legs[0].0;
            }
            if !selected.is_empty() {
                return Err("overlapping input modes".into());
            }
            child = if branching.is_empty() {
                relays::assemble(&child, &paths)?
            } else {
                forks::assemble(
                    child,
                    &paths,
                    &branching,
                    self.forks.conflict_file.as_deref(),
                    self.forks.many && self.forks.ids.len() == 512,
                )?
            };
        } else {
            links += self.raw.recover(&mut child, &selected)?;
        }
        Ok((child, count, rerouted, links))
    }
}
use sutro_pack::fraction::fraction;
struct Mode {
    twists: Option<PathBuf>,
    compact: bool,
    motion: timed::Motion,
    coupled: bool,
    rounds: usize,
    stabilize: f64,
    differences: bool,
    defer: bool,
    screen: bool,
    seed_swaps: bool,
    nearby: Option<usize>,
    blocks: bool,
    bundle: bool,
    moves_per_input: usize,
    branch: Vec<i64>,
    table: bool,
    masks: Vec<usize>,
    charge: i64,
    pair_case: i32,
    max_loss: i32,
    relays: String,
    relay_owners: Vec<usize>,
    input_paths: bool,
    forks: Vec<usize>,
    many: bool,
    motion_file: Option<PathBuf>,
    site_file: Option<PathBuf>,
    sites: expanded::Options,
    trees: bool,
    pool: bool,
    save_every: usize,
    tight: bool,
    simplex: i32,
    jobs: usize,
    mip: f64,
    dive: usize,
    warm: bool,
    hint: Option<PathBuf>,
    inputs: Scope,
    all: bool,
    submit: bool,
    dots: bool,
}
impl Mode {
    fn relay_prices(
        &self,
        rows: &[(usize, usize, i64, i64)],
        stripped: Option<usize>,
        moving: serde_json::Value,
        sites: &[expanded::Site],
    ) -> serde_json::Value {
        let mut paths =
            json!({"scope":self.relays,"owners":self.relay_owners,"expanded_prices":rows});
        if !sites.is_empty() {
            paths["sites"] = json!(sites);
        }
        if !moving.is_null() {
            paths["motion"] = moving;
            if self.moves_per_input > 1 {
                paths["motion"]["moves_per_input"] = json!(self.moves_per_input);
            }
        }
        if !self.forks.is_empty() {
            paths["fork_inputs"] = json!(self.forks);
            if self.many {
                paths["unlimited"] = json!(true);
            }
        }
        if self.input_paths {
            paths["input_paths"] = json!(true);
        }
        if let Some(n) = stripped {
            paths["stripped_ops"] = json!(n);
        }
        paths
    }
}
/// Save a *candidate* dual even for solves that later time out. Every
/// nonnegative table gives a valid bound after exact repricing. Use one
/// common denominator to keep independent integer checks inexpensive.
struct Checkpoint<'a> {
    mode: &'a Mode,
    key: &'a str,
    dir: &'a std::path::Path,
    stripped: Option<usize>,
    project: &'a [usize],
    sites: &'a [expanded::Site],
}
impl Checkpoint<'_> {
    fn save(&self, round: usize, prices: &Prices, rent: &[f64]) -> Result<(), String> {
        if self.mode.save_every == 0 || round % self.mode.save_every != 0 {
            return Ok(());
        }
        const UNIT: i64 = 7_207_200;
        let mut fees = Vec::new();
        for (&(z, t), &d) in prices.nodes.iter().zip(rent) {
            if !d.is_finite() || d.abs() > 1e4 {
                return Err("invalid current price".into());
            }
            let raw = (d * UNIT as f64).round() as i64;
            if raw > 0 {
                let (mut a, mut b) = (raw, UNIT);
                while b != 0 {
                    (a, b) = (b, a % b)
                }
                fees.push((z, t, raw / a, UNIT / a))
            }
        }
        fees.sort_unstable();
        let data = json!({"ir_sha256":self.key,"modeled_tiers":prices.k,"capacity_prices":expanded::project_prices(&fees,self.project)?,
           "allows_sums":self.mode.dots,"input_trees":{"first":self.mode.inputs.first,"count":self.mode.inputs.count},
           "relay_paths":self.mode.relay_prices(&fees,self.stripped,json!(null),self.sites)});
        std::fs::create_dir_all(self.dir).map_err(|e| e.to_string())?;
        let temp = self
            .dir
            .join(format!(".{}-{}.tmp", &self.key[..16], std::process::id()));
        let target = self
            .dir
            .join(format!("{}-{round:04}.partial", &self.key[..16]));
        std::fs::write(&temp, format!("{data}\n"))
            .and_then(|_| std::fs::rename(temp, target))
            .map_err(|e| e.to_string())
    }
}
fn solve(
    p: &Program,
    key: &str,
    out: PathBuf,
    radius: usize,
    initial: usize,
    seconds: f64,
    mode: &Mode,
) -> Result<(), String> {
    let clock = Instant::now();
    let score = p.verify()?;
    let mut contraction = if mode.relays.is_empty() {
        None
    } else {
        relays::contract(p, mode)?
    };
    let p = contraction.as_ref().map(|c| &c.program).unwrap_or(p);
    let base_score = p.score();
    let stripped_ops = p.ops.len();
    let offset = base_score as f64 - score as f64;
    let sites = if let Some(path) = &mode.site_file {
        let d: serde_json::Value =
            serde_json::from_slice(&std::fs::read(path).map_err(|e| e.to_string())?)
                .map_err(|e| e.to_string())?;
        if d["sha"] != key {
            return Err("site selection refers to a different program".into());
        }
        let list: Vec<expanded::Site> =
            serde_json::from_value(d["sites"].clone()).map_err(|e| e.to_string())?;
        let source = sutro_pack::forest::groups(p)?;
        if list.iter().any(|&(t, r)| {
            r >= 512
                || (r + 512 - mode.inputs.first) % 512 >= mode.inputs.count
                || t >= source[r].events.last().unwrap().time
        }) {
            return Err("site without a possible use".into());
        }
        list
    } else {
        mode.sites.choose(p, mode.inputs.first, mode.inputs.count)?
    };
    let mut positions = mode.motion.positions(p)?;
    if let Some(path) = &mode.motion_file {
        let d: serde_json::Value =
            serde_json::from_slice(&std::fs::read(path).map_err(|e| e.to_string())?)
                .map_err(|e| e.to_string())?;
        if d["sha"] != key || d["carry"] != mode.motion.carry {
            return Err("timing filter for a different program".into());
        }
        let filter: std::collections::BTreeSet<(usize, usize)> =
            serde_json::from_value(d["slots"].clone()).map_err(|e| e.to_string())?;
        if filter.is_empty() {
            return Err("empty timing filter".into());
        }
        positions.retain(|pair| filter.contains(pair));
        if positions.len() != filter.len()
            || (mode.motion.carry
                && (positions.len() % 2 > 0
                    || positions
                        .chunks_exact(2)
                        .any(|p| p[0].0 != p[1].0 || p[0].1 + 1 != p[1].1)))
        {
            return Err("unsupported time in filter".into());
        }
    }
    let stride = 1 + usize::from(!mode.relays.is_empty());
    let (expanded_sites, private) = expanded::interleave(p.ops.len(), &sites, &positions, stride)?;
    let Timeline {
        program,
        lives: live,
        lift,
        project,
    } = Timeline::new(p, &expanded_sites)?;
    let p = &program;
    let n = live.len();
    let mut prices = Prices::new(p, &live)?;
    prices.all = mode.all;
    if mode.differences {
        prices.differences = Some(Default::default());
    }
    let mut model = ColProblem::new();
    let mut columns = Columns::new(&mut model, p, &live, prices.k, mode.dots, mode.inputs)?;
    let (extra, mut skip) = if sites.is_empty() || positions.is_empty() {
        timed::expand_spaced(&positions, &lift, p.ops.len(), stride)
    } else {
        let mut extra = vec![vec![]; p.ops.len() + 2];
        let mut skip = vec![false; p.ops.len()];
        for (&(after, owner), &t) in positions.iter().zip(&private) {
            if t <= lift[after] || t >= lift[after + 1] || live[t + 511].2 != 0 || skip[t - 1] {
                return Err("invalid joint execution slot".into());
            }
            extra[lift[owner]].push(t);
            skip[t - 1] = true;
        }
        (extra, skip)
    };
    columns.blocks.relays = stride > 1;
    if let Some(c) = contraction.as_mut() {
        c.retime(&lift);
    }
    if !mode.relays.is_empty() {
        for j in (0..skip.len()).step_by(2) {
            skip[j] = true;
        }
        columns.enable_relays(p, &live, &mode.relays, &mode.relay_owners)?;
        columns.relays.full = mode.input_paths;
        columns.forks.ids = mode.forks.clone();
        columns.forks.many = mode.many;
        if !mode.forks.is_empty() && prices.k > 30 {
            return Err("too many priced tiers for fork options".into());
        }
    }
    if !positions.is_empty() {
        columns.enable_motion(
            &mut model,
            &live,
            &extra,
            mode.coupled,
            mode.blocks,
            mode.motion.carry,
            p,
        )?;
    }
    let mut branch_times = vec![];
    if !mode.branch.is_empty() {
        if !(mode.blocks
            && mode.motion.products
            && mode.relays == "sums"
            && (1..=1000).contains(&mode.charge))
        {
            return Err(
                "a timing branch requires product blocks with sum transfers and a positive charge"
                    .into(),
            );
        }
        for &owner in &mode.branch {
            let time = usize::try_from(owner.unsigned_abs()).map_err(|_| "invalid owner")?;
            let active = positions
                .iter()
                .enumerate()
                .filter(|(_, pair)| pair.1 == time)
                .map(|(i, _)| private[i])
                .collect::<Vec<_>>();
            if active.len() != 1
                || columns.ports[active[0]].is_none()
                || columns
                    .blocks
                    .incentives
                    .insert(active[0], owner.signum() * mode.charge)
                    .is_some()
            {
                return Err(
                    "a branch owner must have exactly one distinct alternate product time".into(),
                );
            }
            branch_times.push(active[0]);
        }
    }
    let mut reward = columns
        .blocks
        .incentives
        .values()
        .map(|&v| v.max(0))
        .sum::<i64>() as f64;
    if mode.trees {
        if mode.compact {
            compact::skip_sum_transfers(p, &mut skip)?;
        }
        columns.trees = trees::Inventory::new(p, mode.inputs, mode.jobs, mode.pool, &skip)?;
        columns.trees.compact = mode.compact;
        if let Some(file) = &mode.twists {
            columns.twists(&mut model, p, &live, key, file)?;
            // A specified exchange has weight y in [0,1]. Subtracting
            // c(1-y) from estimated savings still upper-bounds every
            // solution with y=1. Likewise, subtract c*y to study y=0.
            // Neither adjustment changes the cost of a physical program.
            if mode.pair_case != 0 {
                let idx = mode.pair_case.unsigned_abs() as usize - 1;
                if idx >= columns.blocks.exchanges.len() {
                    return Err("pair-case must index a listed exchange, counting from one".into());
                }
                columns.blocks.crossing_graph = columns.blocks.first_graph[idx];
                columns.blocks.crossing_reward = mode.charge * mode.pair_case.signum() as i64;
                reward = columns.blocks.crossing_reward.max(0) as f64;
            }
            if mode.max_loss >= 0 {
                if columns.blocks.exchanges.len() != 1 || !(1..=1000).contains(&mode.charge) {
                    return Err(
                        "A targeted exchange needs exactly one crossing and a charge of 1..1000"
                            .into(),
                    );
                }
                columns.blocks.crossing_reward = mode.charge;
                reward = mode.charge as f64;
            }
        }
        columns.blocks.bundle = mode.bundle;
        columns.trees.bundle = mode.bundle;
        if mode.motion.products {
            columns
                .trees
                .schedule(&extra, &columns.ports, mode.moves_per_input)?;
        }
        if let Some(radius) = mode.nearby {
            columns.nearby(p, radius)?;
        }
    }
    if mode.warm {
        let table = prices.center(
            &mut model,
            key,
            mode.hint.as_ref(),
            contraction.as_ref().map(|c| &c.lift[..]).unwrap_or(&lift),
            &sites,
            &positions,
            !mode.relays.is_empty(),
            &lift,
        )?;
        if mode.blocks
            && stride == 2
            && !positions.is_empty()
            && table["relay_paths"]["motion"]["slots"] == json!(positions)
        {
            columns.center_links(&table["relay_paths"]["motion"])?;
        }
        if mode.blocks
            && !positions.is_empty()
            && table["addition_timing"]["slots"] == json!(positions)
        {
            columns.center_links(&table["addition_timing"])?;
        }
        if mode.hint.is_some() {
            columns.raw.center(&table)?;
        }
    } else {
        prices.init(&mut model, p, &live, initial);
    }
    let mut lp = model.optimise(Sense::Maximise);
    lp.make_quiet();
    lp.set_option("threads", 1);
    lp.set_option("solver", "simplex");
    lp.set_option("simplex_strategy", mode.simplex);
    lp.set_option("presolve", "off");
    lp.set_option("time_limit", seconds);
    prices.bind_slacks(&mut lp);
    let mut sigma = mode.stabilize;
    prices.stabilize(&mut lp, sigma);
    // Warm prices cover only a fraction of the capacity rows.
    // In screening mode allow the same extra space on newly added cuts.
    // All coefficients have the same sign, so one column suffices.
    if mode.screen && sigma > 0. && !mode.differences {
        let w = lp.add_col(0., -sigma..=sigma, std::iter::empty::<(Row, f64)>());
        prices.separated = Some(w);
        prices.separated_slack = sigma;
        prices.elastic.push(w);
    }
    let mut stabilized_at = 0;
    for v in 0..n {
        if live[v].2 == 0 || columns.trees.pooled.get(v) == Some(&true) {
            continue;
        }
        let z = p.tiers[v];
        for k in z.saturating_sub(radius).max(1)..=(z + radius).min(prices.k) {
            let (a, b, w) = live[v];
            if mode.tight
                && (k * w) as f64 + prices.diff(k, a, b)
                    > (z * w) as f64 + prices.diff(z, a, b) + EPS
            {
                continue;
            }
            if k != z {
                columns.add(&mut lp, &prices, p, &live, v, k)
            }
        }
    }
    let mut seeded_columns = 0;
    if mode.seed_swaps {
        let start = columns.items.len();
        columns.warm_exchanges(
            &mut lp,
            &prices,
            p,
            &live,
            contraction
                .as_ref()
                .map_or(&[][..], |c| c.original.as_slice()),
        )?;
        seeded_columns = columns.items.len() - start;
        eprintln!("Added {seeded_columns} initial exchange columns");
    }
    if let Some(c) = contraction.as_mut() {
        for chain in c.original.drain(..) {
            let j = columns.relays.plans.len();
            columns.relays.plans.push(chain);
            columns.add(&mut lp, &prices, p, &live, relays::RELAY, j);
        }
    }
    let checkpoint = Checkpoint {
        mode,
        key,
        dir: &out,
        stripped: contraction.as_ref().map(|_| stripped_ops),
        project: &project,
        sites: &sites,
    };
    let mut history = vec![];
    let progress = live::Report::new(mode, key, score, expanded_sites.len());
    let mut solved_masks = 0usize;
    let mut phase_start = Instant::now();
    let mut last_rents = Vec::new();
    let mut tightened_duals = false;
    let mut fork_passes = 0usize;
    for round in 0..mode.rounds {
        if let Some(report) = &progress {
            report.update("pricing", round + 1, &columns, &prices)
        }
        eprintln!(
            "{} round {round} · {} moves, {} cuts",
            clock.elapsed().as_secs_f32(),
            columns.items.len(),
            prices.nodes.len()
        );
        let solved = lp
            .try_solve()
            .map_err(|e| format!("solver failed: {e:?}"))?;
        if solved.status() != HighsModelStatus::Optimal {
            return Err(format!("LP {:?}", solved.status()));
        }
        let improvement = solved.objective_value() + prices.allowance;
        let net = improvement - offset - reward;
        let solution = solved.get_solution();
        let mut y = solution.dual_rows().to_vec();
        for (port, bias) in y.iter_mut().zip(&columns.blocks.bias) {
            *port += bias;
        }
        let y = y.as_slice();
        let mut rent = y[columns.offset..].to_vec();
        prices.recover_rents(&mut rent);
        for (x, center) in rent.iter_mut().zip(&prices.start) {
            *x += center
        }
        checkpoint.save(round + 1, &prices, &rent)?;
        let prefix = prices.prefix(&rent);
        let x = &solution.columns()[prices.col_base()..];
        let cuts = prices.violations(&columns, x);
        if mode.screen {
            columns.screen.reset(live.len());
        }
        let table = RoundPrices::new(&prefix);
        let mut extra = columns.missing(p, &live, y, &table);
        // Optional column order. First solve for the cheaper families.
        // Price every flexible copy schedule before accepting a solution,
        // including a round where the other families were all duplicates.
        let filter = tightened_duals && cuts.is_empty();
        if mode.defer && filter {
            extra.retain(|&item| !columns.represented(item));
        }
        let ordinary = extra.len();
        if mode.screen {
            columns.screen_inputs(p, &live, y, &prefix, &extra);
        }
        let check_forks = !mode.defer
            || (cuts.is_empty() && extra.is_empty())
            || (mode.screen && net + columns.screen.missing_cost() < 0.95);
        if !columns.forks.ids.is_empty() && check_forks {
            fork_passes += 1;
            columns.fork_prices(p, &live, y, &table, &mut extra);
        }
        if mode.screen && check_forks {
            columns.screen_inputs(p, &live, y, &prefix, &extra[ordinary..]);
        }
        if filter && !extra.is_empty() {
            let count = extra.len();
            extra.retain(|&item| !columns.represented(item));
            if count != extra.len() {
                eprintln!("Ignored {} duplicate LP columns", count - extra.len());
            }
        }
        eprintln!(
            "{:.4} savings estimate {net:.8}, {} extra cuts, {} extra moves",
            clock.elapsed().as_secs_f64(),
            cuts.len(),
            extra.len()
        );
        history.push(json!({"round":round,"sigma":sigma,"moves":columns.items.len(),"cuts":prices.nodes.len(),"improvement":net,
            "add_cuts":cuts.len(),"add_moves":extra.len(),"elapsed":clock.elapsed().as_secs_f64()}));
        if mode.screen {
            let estimate = net + columns.screen.missing_cost();
            let entry = history.last_mut().unwrap();
            entry["screen"] = json!(estimate);
            entry["full_pricing"] = json!(check_forks);
            if check_forks && estimate < 0.95 {
                println!(
                    "{}",
                    json!({
                        "score":score,"sha":key,"nearby":mode.nearby,"rounds":history,
                        "seeded_columns":seeded_columns, "screened":true, "pair_case":mode.pair_case, "charge":mode.charge, "conditions":mode.branch, "screen_estimate":estimate, "estimated_saving":null,
                        "fork_passes":fork_passes,"fork_inputs":columns.forks.ids,
                        "fork_seconds":columns.forks.seconds,"defer":mode.defer,
                        "fork_columns":columns.forks.plans.len(),"output_moves":columns.blocks.plans.len(),
                        "assignment":null,"seconds":clock.elapsed().as_secs_f64()
                    })
                );
                return Ok(());
            }
        }
        let tighten = sigma > 0.
            && ((cuts.is_empty() && extra.is_empty())
                || round + 1 - stabilized_at >= if mode.screen { 120 } else { 36 });
        if sigma == 0. && cuts.is_empty() && extra.is_empty() {
            if solution.columns()[prices.start.len()..prices.col_base()]
                .iter()
                .any(|v| v.abs() > EPS)
            {
                return Err("nonzero stabilization slack at acceptance".into());
            }
            if mode.compact {
                return compact::finish(
                    &rent,
                    &columns,
                    p,
                    &live,
                    &prices,
                    x,
                    &solution.dual_columns()[prices.col_base()..],
                    improvement,
                    mode,
                    key,
                    &out,
                    clock,
                    round + 1,
                );
            }
            let mut rows = vec![];
            for (&(z, t), &d) in prices.nodes.iter().zip(&rent) {
                if d <= 1e-8 {
                    continue;
                }
                let (a, b) = fraction(d);
                if a > 0 {
                    rows.push((z, t, a, b))
                }
            }
            rows.sort_unstable();
            if mode.many {
                sutro_pack::fraction::common_unit(&mut rows)?;
            }
            let name = &key[..16];
            let mut blob = json!({"ir_sha256":key,"modeled_tiers":prices.k,"capacity_prices":rows});
            if mode.trees {
                blob["input_trees"] = json!({"first":mode.inputs.first,"count":mode.inputs.count});
                if !sites.is_empty() && mode.relays.is_empty() {
                    blob["input_trees"]["sites"] = json!(sites);
                    blob["input_trees"]["expanded_prices"] = json!(rows);
                    rows = expanded::project_prices(&rows, &project)?;
                    blob["capacity_prices"] = json!(rows);
                }
                blob["allows_sums"] = json!(mode.dots);
            }
            let mut moving = json!(null);
            if !positions.is_empty() {
                let mut balance = vec![];
                for (time, entry) in columns.shift.iter().enumerate() {
                    if let Some((index, _)) = entry {
                        let amount = y[*index];
                        if amount.abs() > 1e-8 {
                            let (n, d) = fraction(amount.abs());
                            balance.push((time, if amount < 0. { -n } else { n }, d));
                        }
                    }
                }
                let mut incidence = vec![];
                for (time, terms) in columns.incidence.iter().enumerate() {
                    for &(v, idx, _) in terms {
                        if y[idx] > 1e-8 {
                            let (n, d) = fraction(y[idx]);
                            incidence.push((project[live[v].0], time, n, d));
                        }
                    }
                }
                let mut traffic = vec![];
                for (time, entry) in columns.ports.iter().enumerate() {
                    if let Some(ports) = entry {
                        for (port, &(idx, _)) in ports.iter().enumerate() {
                            let bill = if mode.bundle {
                                columns.blocks.links[&idx]
                            } else {
                                y[idx]
                            };
                            if bill.abs() > 1e-8 {
                                let (n, d) = fraction(bill.abs());
                                traffic.push((
                                    time / stride,
                                    port,
                                    if bill < 0. { -n } else { n },
                                    d,
                                ));
                            }
                        }
                    }
                }
                let mut pairs = vec![];
                for (time, entry) in columns.tie.iter().enumerate() {
                    if let Some((idx, _, d)) = entry {
                        if *d > 0. && y[*idx].abs() > 1e-8 {
                            let (n, d) = fraction(y[*idx].abs());
                            pairs.push((time, if y[*idx] < 0. { -n } else { n }, d));
                        }
                    }
                }
                if stride == 2 {
                    moving = json!({"slots":positions,"products":mode.motion.products,"traffic":traffic,"carry":mode.motion.carry});
                } else {
                    blob["addition_timing"] = json!({"slots":positions,"expanded_prices":rows,"balance":balance,"incidence":incidence,"products":mode.motion.products,"traffic":traffic,"carry":mode.motion.carry,"pairs":pairs});
                    if mode.blocks {
                        blob["addition_timing"]["whole_dots"] = json!(true);
                        blob["addition_timing"]["balance"] = json!([]);
                    }
                    rows = expanded::project_prices(&rows, &project)?;
                    blob["capacity_prices"] = json!(rows);
                }
            }
            if !mode.relays.is_empty() {
                blob["relay_paths"] = mode.relay_prices(
                    &rows,
                    contraction.as_ref().map(|_| stripped_ops),
                    moving,
                    &sites,
                );
                rows = expanded::project_prices(&rows, &project)?;
                blob["capacity_prices"] = json!(rows);
            }
            if mode.inputs.kind != Kind::Fixed {
                blob["input_routing"] = columns.raw.proof(y);
                blob["allows_sums"] = json!(mode.dots)
            }
            let directory;
            let out = if mode.table {
                directory = out.join(format!("mask-{:04}", mode.masks[solved_masks]));
                &directory
            } else {
                &out
            };
            std::fs::create_dir_all(out).map_err(|e| e.to_string())?;
            let proof = if columns.blocks.crossing_reward != 0 || mode.nearby.is_some() {
                // A forced exchange only supplies a candidate and warm prices.
                out.join(format!("{name}.proposal.json"))
            } else if !mode.relays.is_empty() {
                out.join(format!("{name}.relay.json"))
            } else if positions.is_empty() {
                out.join(format!("{name}.certificate.json"))
            } else {
                out.join(format!("{name}.timed.json"))
            };
            let temp = out.join(format!("{name}.{}.tmp", std::process::id()));
            std::fs::write(&temp, format!("{blob}\n")).map_err(|e| e.to_string())?;
            std::fs::rename(temp, &proof).map_err(|e| e.to_string())?;
            if mode.table {
                let mask = mode.masks[solved_masks];
                println!(
                    "{}",
                    json!({"sha":key,"score":score,"mask":mask,"conditions":batch::signs(&mode.branch,mask),"weight":mode.charge,
                    "estimated_saving":net,"seconds":phase_start.elapsed().as_secs_f64(),"total_seconds":clock.elapsed().as_secs_f64(),
                    "rounds":history.len(),"columns":columns.items.len(),"cuts":prices.nodes.len(),"file":proof})
                );
                solved_masks += 1;
                if solved_masks == mode.masks.len() {
                    return Ok(());
                }
                if clock.elapsed().as_secs_f64() > seconds {
                    return Err("table time limit".into());
                }
                phase_start = Instant::now();
                lp = solved.into();
                reward = columns.rewards(&mut lp, mode, &branch_times, mode.masks[solved_masks])?;
                history.clear();
                continue;
            }
            let text = rows
                .iter()
                .map(|&(z, t, a, b)| format!("{z} {t} {:.14}\n", a as f64 / b as f64))
                .collect::<String>();
            std::fs::write(out.join(format!("{name}.rents")), text).map_err(|e| e.to_string())?;
            let fractions = x.iter().filter(|&&x| (x - x.round()).abs() > 1e-6).count();
            let motion_choice = |weights: &[f64]| {
                let mut selected = BTreeMap::<usize, f64>::new();
                if !positions.is_empty() {
                    for (&(route, index), &amount) in columns.items.iter().zip(weights) {
                        if amount < EPS || route == trees::TREE || route == relays::RELAY {
                            continue;
                        }
                        if route == blocks::BLOCK {
                            for (arc, _) in &columns.blocks.plans[index].intervals {
                                if arc.from != arc.owner {
                                    *selected.entry(arc.from).or_default() += amount;
                                }
                            }
                            continue;
                        }
                        let start = columns.birth[route];
                        if start != live[columns.routes[route].0].0 {
                            *selected.entry(start).or_default() += amount;
                        }
                    }
                }
                positions
                    .iter()
                    .enumerate()
                    .filter_map(|(j, &(after, owner))| {
                        selected.get(&private[j]).map(|&x| (after, owner, x))
                    })
                    .collect::<Vec<_>>()
            };
            let relaxed_timing = motion_choice(x);
            let mut assignment = json!(null);
            let mut repair = if mode.all
                && mode.inputs.kind == Kind::Fixed
                && fractions > 0
                && net + (mode.max_loss as f64) > -0.00001
                && (mode.mip > 0. || mode.dive > 0)
            {
                if let Some(report) = &progress {
                    report.update("integer", round + 1, &columns, &prices)
                }
                Some(columns.integral(
                    p,
                    &live,
                    &prices,
                    x,
                    &solution.dual_columns()[prices.col_base()..],
                    improvement,
                    mode.mip,
                )?)
            } else {
                None
            };
            if let Some(answer) = &mut repair {
                if mode.dive > 0 {
                    columns.dive(
                        solved.into(),
                        &mut prices,
                        x,
                        improvement,
                        mode.dive,
                        answer,
                    )?;
                }
            }
            let (proposal, available, trials) = if let Some(r) = &repair {
                (r.x.as_slice(), r.savings as f64, r.trials.as_slice())
            } else {
                (x, if fractions == 0 { improvement } else { 0. }, &[][..])
            };
            let elapsed = clock.elapsed().as_secs_f64();
            let credit = columns
                .items
                .iter()
                .zip(proposal)
                .filter(|(k, _)| k.0 == blocks::BLOCK)
                .map(|(&(_, j), &amount)| amount * columns.blocks.incentive(j) as f64)
                .sum::<f64>();
            if mode.all
                && (fractions == 0 || repair.is_some())
                && (available - credit - offset > 0.5
                    || (mode.max_loss >= 0
                        && (credit - reward).abs() < 1e-5
                        && available - credit - offset + mode.max_loss as f64 > -0.5))
            {
                columns.forks.conflict_file = Some(out.join(format!("{name}.relaxed.json")));
                let (child, count, rerouted, links) = columns.recover(p, &live, proposal)?;
                let actual = child.verify()?;
                if (base_score as f64 - actual as f64 + credit - available).abs() > 1e-5 {
                    return Err("assignment and objective disagree".into());
                }
                let ir = child.emit()?;
                if !mode.relays.is_empty() {
                    std::fs::write(out.join(format!("{name}.winner.ir")), &ir)
                        .map_err(|e| e.to_string())?;
                }
                let mut db = Archive::open()?;
                assignment = json!({"sha":sutro16::sha256(&ir),"score":actual,"changes":count,"rerouted":rerouted,"links":links,"timing":motion_choice(proposal)});
                if mode.submit {
                    let source = if repair.is_some() {
                        "Repaired a fractional solution using an integer model."
                    } else {
                        "The proposed solution was integral."
                    };
                    let spec = if !mode.relays.is_empty() {
                        format!(
                            " Pass values through several storage tiers for {}.{}{}",
                            mode.relays,
                            if sites.is_empty() {
                                String::new()
                            } else {
                                format!(" Offer {} additional input copy times.", sites.len())
                            },
                            if stride == 2 && !positions.is_empty() {
                                " Optimize the execution times of whole reductions along with transfers."
                            } else if mode.nearby.is_some() {
                                " Allow arbitrary transfers for the selected nearby inputs."
                            } else if mode.many {
                                " Allow any number of simultaneous copies of selected inputs."
                            } else if !mode.forks.is_empty() {
                                " Allow up to two concurrent carriers on selected inputs."
                            } else if mode.input_paths {
                                " Each input can replace all its copies with one moving path."
                            } else {
                                ""
                            }
                        )
                    } else if mode.blocks {
                        format!(
                            " Solve full reductions with {} private execution slots.",
                            positions.len()
                        )
                    } else if mode.motion.products {
                        format!(
                            " Offer {} alternate product times with both input trees synchronized.",
                            positions.len()
                        )
                    } else if !positions.is_empty() {
                        format!(
                            " Offer {} alternative times for the addition slots.",
                            positions.len()
                        )
                    } else if mode.site_file.is_some() {
                        format!(
                            " Test {} additional copy slots selected by repricing input trees.",
                            sites.len()
                        )
                    } else if !sites.is_empty() {
                        format!(" Test {} extra copy sites with {} timing, budget {}, distance {}, seed {}.",sites.len(),mode.sites.mode,mode.sites.budget,mode.sites.distance,mode.sites.seed)
                    } else {
                        String::new()
                    };
                    let spec = if !columns.blocks.output.is_empty() {
                        format!("{spec} Exchange whole arithmetic slots and match both input schedules.")
                    } else {
                        spec
                    };
                    let spec = if mode.pair_case != 0 {
                        format!("{spec} Explore signed pair {} with the search bonus removed from scoring.",mode.pair_case)
                    } else if columns.blocks.crossing_reward != 0 {
                        format!("{spec} Target one exchange of products across outputs with an allowed loss of {}.",mode.max_loss)
                    } else if !mode.branch.is_empty() {
                        format!("{spec} Test the signed product choices {:?} with an allowed loss of {}.",mode.branch,mode.max_loss.max(0))
                    } else {
                        spec
                    };
                    let rec=db.submit(&ir,key,if mode.twists.is_some(){"rust_twist"}else if !mode.relays.is_empty(){"rust_relay_paths"}else if mode.blocks {"rust_blocks"}else if mode.motion.products {"rust_product_timing"}else if !positions.is_empty(){"rust_sum_timing"}else if !sites.is_empty(){"rust_tree_slots"}else if mode.trees{"rust_trees"}else if mode.inputs.kind!=Kind::Fixed{"rust_carriers"}else if mode.dots{"rust_dot_alloc"}else{"rust_allocate"},&format!("Reassign {count} values and reroute {rerouted} partials and {links} input reads using fractional storage prices and full cut separation. {source}{spec}"),elapsed)?;
                    assignment["seq"] = json!(rec.seq);
                    assignment["status"] = json!(rec.status);
                } else if db.official(&ir)?["score"] != actual {
                    return Err("score mismatch".into());
                }
            }
            println!(
                "{}",
                json!({
                                   "sha":key,
                                   "score":score,
                                   "estimated_saving":net,
                                   "exchange_weights":columns.exchange_weights(x)?,
                                   "seeded_columns":seeded_columns,
                                   "pair_case":mode.pair_case,
                                   "conditions":mode.branch,
                                   "weight":mode.charge,
                                   "max_loss":mode.max_loss,"crossing_reward":columns.blocks.crossing_reward,
                                   "incentives":columns.blocks.incentives,
                                   "proposal_credit":credit,
                                   "contracted_cost":base_score,
                                   "nprices":rows.len(),
                                   "rounds":history,
                                   "relaxed_timing":relaxed_timing,
                                   "product_times":mode.motion.products,
                                   "carry":mode.motion.carry,
                                   "coupled":mode.coupled,
                                   "sum_options":positions.len(),
                                   "pool":mode.pool,
                                   "tight":mode.tight,
                                   "simplex":mode.simplex,"differences":mode.differences,
                                   "sites":sites.len(),
                                   "site_mode":mode.sites.mode,
                                   "trees":mode.trees,
                                   "relay_scope":mode.relays,
                                   "relay_pricing":columns.relays.elapsed,
                                   "fork_columns":columns.forks.plans.len(),
                                   "fork_seconds":columns.forks.seconds,
                                   "fork_passes":fork_passes, "defer":mode.defer,
                                   "fork_inputs":columns.forks.ids,"nearby":mode.nearby,
                                   "unlimited":mode.many,
                                   "input_paths":mode.input_paths,
                                   "path_columns":columns.relays.replacements.len(),
                                   "relay_columns":columns.relays.plans.len(),
                                   "blocks":mode.blocks,
                                   "bundle":mode.bundle,
                "moves_per_input":mode.moves_per_input,
                "request_patterns":columns.trees.moved.iter().map(|x|x.len()).sum::<usize>(),
                                   "cache_hits":columns.blocks.cache_hits,
                                   "cache_misses":columns.blocks.cache_misses,
                                   "bundle_inputs":columns.blocks.inputs.iter().map(|x|x.len()).sum::<usize>(),
                                   "output_moves":columns.blocks.plans.len(),
                                   "output_chains":columns.blocks.chains.len(),
                                   "output_pricing":columns.blocks.elapsed,
                                   "tree_moves":columns.trees.variants.len(),
                                   "tree_pricing":columns.trees.pricing_seconds,
                                   "expanded":columns.trees.expanded,
                                   "seconds":elapsed,
                                   "initial":initial,
                                   "radius":radius,
                                   "all":mode.all,
                                   "center":prices.start.len(),
                                   "stabilize":mode.stabilize,
                                   "carriers":format!("{:?}",mode.inputs.kind),
                                   "read_plans":columns.plans.len(),
                                   "reduction_edges":mode.dots,
                                   "fractional":fractions,
                                   "repair":trials,
                                   "assignment":assignment
                               })
            );
            return Ok(());
        }
        lp = solved.into();
        // Many tiers can accumulate more roundoff than a single column's
        // feasibility tolerance. On a repeated price vector force the LP
        // to resolve smaller dual violations before repricing.
        if sigma == 0. && cuts.is_empty() && !extra.is_empty() && !tightened_duals {
            if last_rents == rent {
                lp.set_option("dual_feasibility_tolerance", 1e-9);
                tightened_duals = true;
                eprintln!("Repeated capacities, tightening dual tolerance");
            }
            last_rents.clone_from(&rent);
        }
        if tighten {
            sigma = if sigma <= 0.00005 { 0. } else { sigma * 0.1 };
            stabilized_at = round + 1;
            eprintln!("capacity stabilization {sigma}");
            prices.stabilize(&mut lp, sigma);
        }
        for (z, t) in cuts {
            columns.cut(&mut lp, &mut prices, z, t)
        }
        for (v, k) in extra {
            columns.add(&mut lp, &prices, p, &live, v, k)
        }
        if clock.elapsed().as_secs_f64() > seconds {
            return Err("overall time limit".into());
        }
    }
    Err(format!("price generation exceeded {} rounds", mode.rounds))
}
fn main() -> Result<(), String> {
    let mut db = Archive::open()?;
    let (mut radius, mut initial, mut seconds) = (1usize, 2usize, 120.);
    let mut out = work().join("sparse-prices");
    let mut ids = vec![];
    let mut mode = Mode {
        twists: None,
        compact: false,
        coupled: false,
        rounds: 240,
        stabilize: 0.,
        differences: false,
        defer: false,
        screen: false,
        seed_swaps: false,
        nearby: None,
        blocks: false,
        bundle: false,
        moves_per_input: 1,
        branch: vec![],
        table: false,
        masks: vec![],
        charge: 12,
        pair_case: 0,
        max_loss: -1,
        relays: String::new(),
        relay_owners: vec![],
        input_paths: false,
        forks: vec![],
        many: false,
        motion_file: None,
        motion: timed::Motion {
            deltas: vec![-1, 1],
            ..Default::default()
        },
        mip: 8.,
        dive: 0,
        warm: false,
        site_file: None,
        sites: Default::default(),
        trees: false,
        pool: false,
        save_every: 0,
        tight: false,
        simplex: 1,
        jobs: 1,
        hint: None,
        inputs: Scope::default(),
        all: false,
        submit: false,
        dots: false,
    };
    let mut args = std::env::args().skip(1);
    while let Some(k) = args.next() {
        macro_rules! read {
            () => {
                args.next()
                    .ok_or("missing option value")?
                    .parse()
                    .map_err(|_| format!("invalid {k}"))?
            };
        }
        match k.as_str() {
            "--rounds" => mode.rounds = read!(),
            "--stabilize" => mode.stabilize = read!(),
            "--differences" => mode.differences = true,
            "--defer" => mode.defer = true,
            "--screen" => mode.screen = true,
            "--seed-swaps" => mode.seed_swaps = true,
            "--nearby" => mode.nearby = Some(read!()),
            "--couple" => mode.coupled = true,
            "--twists" => mode.twists = Some(read!()),
            "--motion-file" => mode.motion_file = Some(read!()),
            "--relays" => {
                mode.relays = read!();
                mode.dots = true;
            }
            "--relay-owners" => {
                let v: String = read!();
                mode.relay_owners = v
                    .split(',')
                    .map(|s| s.parse().map_err(|_| "invalid relay owner".to_string()))
                    .collect::<Result<_, _>>()?;
            }
            "--blocks" => mode.blocks = true,
            "--bundle" => mode.bundle = true,
            "--moves-per-input" => mode.moves_per_input = read!(),
            "--masks" => {
                let list: String = read!();
                mode.masks = list
                    .split(',')
                    .map(|s| s.parse::<usize>().map_err(|e| e.to_string()))
                    .collect::<Result<_, _>>()?;
            }
            "--branch" | "--branch-table" => {
                if !mode.branch.is_empty() {
                    return Err("set only one timing condition list".into());
                }
                mode.table = k == "--branch-table";
                let text: String = read!();
                mode.branch = text
                    .split(',')
                    .map(|s| s.parse::<i64>().map_err(|e| e.to_string()))
                    .collect::<Result<_, _>>()?;
            }
            "--charge" => mode.charge = read!(),
            "--pair-case" => mode.pair_case = read!(),
            "--accept-loss" => mode.max_loss = read!(),
            "--carry" => mode.motion.carry = true,
            "--product-motion" => {
                mode.motion.products = true;
                mode.trees = true;
                mode.dots = true;
                mode.motion.count = read!();
            }
            "--sum-motion" => {
                mode.motion.count = read!();
                mode.dots = true;
            }
            "--deltas" | "--sum-deltas" => {
                let text: String = read!();
                mode.motion.deltas = text
                    .split(',')
                    .map(|v| v.parse::<i32>().map_err(|e| e.to_string()))
                    .collect::<Result<_, _>>()?;
            }
            "--start" | "--sum-start" => mode.motion.first = read!(),
            "--motion-seed" | "--sum-seed" => mode.motion.seed = read!(),
            "--radius" => radius = read!(),
            "--initial" => initial = read!(),
            "--seconds" => seconds = read!(),
            "--out" => out = read!(),
            "--all-cuts" => mode.all = true,
            "--warm" => mode.warm = true,
            "--center" => {
                mode.hint = Some(read!());
                mode.warm = true
            }
            "--site-file" => {
                mode.site_file = Some(read!());
                mode.trees = true;
                mode.sites.mode = "probe".into()
            }
            "--sites" => {
                mode.sites.mode = read!();
                mode.trees = true
            }
            "--site-budget" => mode.sites.budget = read!(),
            "--distance" => mode.sites.distance = read!(),
            "--seed" => mode.sites.seed = read!(),
            "--trees" => mode.trees = true,
            "--compact" => {
                mode.trees = true;
                mode.all = true;
                mode.compact = true;
            }
            "--many-inputs" | "--fork-inputs" => {
                if !mode.forks.is_empty() {
                    return Err("Specify just one input trajectory option".into());
                }
                mode.many = k == "--many-inputs";
                let v: String = read!();
                mode.forks = if v == "all" {
                    (0..512).collect()
                } else {
                    v.split(',')
                        .map(|s| s.parse().map_err(|_| "invalid fork inputs".to_string()))
                        .collect::<Result<_, _>>()?
                };
                mode.forks.sort_unstable();
                mode.forks.dedup();
                mode.trees = true;
            }
            "--input-paths" => {
                mode.input_paths = true;
                mode.trees = true;
            }
            "--pool" => {
                mode.pool = true;
                mode.trees = true;
            }
            "--tight" => mode.tight = true,
            "--save-every" => mode.save_every = read!(),
            "--simplex" => mode.simplex = read!(),
            "--jobs" => mode.jobs = read!(),
            "--mip" => mode.mip = read!(),
            "--dive" => mode.dive = read!(),
            "--dots" => mode.dots = true,
            "--first" => mode.inputs.first = read!(),
            "--count" => mode.inputs.count = read!(),
            "--carriers" => {
                mode.inputs.kind = match args.next().ok_or("missing carrier mode")?.as_str() {
                    "products" => Kind::Products,
                    "relink" => Kind::Relink,
                    "erase" => Kind::Erase,
                    _ => return Err("use --carriers products|relink|erase".into()),
                }
            }
            "--submit" => {
                mode.all = true;
                mode.submit = true
            }
            _ if k.starts_with('-') => return Err(format!("invalid option {k}")),
            _ => ids.push(k),
        }
    }
    batch::prepare(&mut mode)?;
    if mode.pair_case != 0
        && (mode.nearby.is_none() || mode.max_loss >= 0 || !(1..=1000).contains(&mode.charge))
    {
        return Err(
            "pair-case requires --nearby without --accept-loss and a charge in 1..1000".into(),
        );
    }
    if (mode.seed_swaps || mode.pair_case != 0) && (mode.nearby.is_none() || mode.twists.is_none())
    {
        return Err("seed-swaps and pair-case require --nearby with --twists".into());
    }
    if mode.screen && (mode.nearby.is_none() || mode.max_loss >= 0) {
        return Err("screen requires --nearby without a targeted exchange".into());
    }
    let local_motion = mode.blocks
        && mode.motion_file.is_some()
        && mode.relays == "sums"
        && mode.inputs.kind == Kind::Fixed
        && mode.trees
        && !mode.bundle
        && !mode.input_paths
        && mode.relay_owners.is_empty()
        && !mode.table
        && !mode.compact
        && mode.site_file.is_none()
        && mode.sites.mode.is_empty();
    if mode.nearby.is_some_and(|r| {
        r > 65535
            || (mode.twists.is_none() && !local_motion)
            || !mode.pool
            || !mode.many
            || mode.forks.len() != 512
    }) {
        return Err(
            "nearby needs --pool --many-inputs all with --twists or a filtered --blocks motion file and radius 0..65535".into(),
        );
    }
    if mode.twists.is_some() {
        twists::validate(&mode)?;
    }
    if mode.compact {
        compact::validate(&mut mode)?;
    }
    if !(0.0..=1.0).contains(&mode.stabilize)
        || ((mode.stabilize > 0. || mode.differences) && !mode.warm)
        || !(1..=100_000).contains(&mode.rounds)
        || !(0..=4).contains(&mode.simplex)
        || (mode.tight && !mode.warm)
        || radius > 10
        || (radius == 0 && !mode.warm)
        || !(1..=32).contains(&initial)
        || !(0.1..=86400.).contains(&seconds)
    {
        return Err("unexpected model limits".into());
    }
    if mode.inputs.first >= 512 || mode.inputs.count == 0 || mode.inputs.count > 512 {
        return Err("invalid carrier range".into());
    }
    if !mode.forks.is_empty()
        && (mode.relays.is_empty()
            || mode.inputs.count != 512
            || mode.forks.iter().any(|&v| v >= 512))
    {
        return Err(
            "--fork-inputs and --many-inputs need --relays and valid input numbers 0..511 with every tree".into(),
        );
    }
    if mode.save_every > 0
        && (mode.relays.is_empty()
            || mode.motion.count > 0
            || !mode.trees
            || !mode.branch.is_empty())
    {
        return Err("intermediate prices need --relays and --trees without timing options".into());
    }
    if mode.input_paths && mode.relays.is_empty() {
        return Err("--input-paths requires --relays sums|raw|both".into());
    }
    if !mode.relays.is_empty() {
        if mode.motion.count > 0
            && (!mode.blocks
                || !mode.trees
                || mode.relays != "sums"
                || !mode.relay_owners.is_empty()
                || (!mode.forks.is_empty()
                    && (!mode.many
                        || mode.bundle
                        || (!mode.branch.is_empty() && mode.nearby.is_none())))
                || mode.input_paths
                || mode.inputs.count != 512)
        {
            return Err(
                "combined timing requires --blocks --trees --relays sums on all inputs and outputs"
                    .into(),
            );
        }
        if !mode.sites.mode.is_empty()
            && (mode.relays != "sums" || !mode.trees || !mode.relay_owners.is_empty())
        {
            return Err(
                "additional sites with relays require --relays sums with every output".into(),
            );
        }
        if
        // A whole-tree variable already includes every choice of
        // tiers for its copies. Only separately moving individual
        // copies requires keeping their individual owner rows.
        (mode.pool && mode.relays != "sums")
            || mode.inputs.kind != Kind::Fixed
            || !matches!(mode.relays.as_str(), "sums" | "raw" | "both")
            || mode.relay_owners.iter().any(|&v| v >= 768)
        {
            return Err("use --relays sums|raw|both, pooling only with sums".into());
        }
        if out == work().join("sparse-prices") {
            out = work().join("relay-prices");
        }
    }
    if mode.max_loss < -1
        || mode.max_loss > 100
        || (mode.max_loss >= 0 && mode.branch.is_empty() && mode.twists.is_none())
    {
        return Err(
            "accepting ties or losses requires a branch or one crossing and a loss budget in 0..100".into(),
        );
    }
    if mode.moves_per_input != 1
        && (!(2..=16).contains(&mode.moves_per_input)
            || mode.bundle
            || !mode.motion.products
            || !mode.blocks
            || !mode.trees
            || mode.relays != "sums")
    {
        return Err("multiple moved reads require --trees --blocks --relays sums --product-motion, at most 16, without --bundle".into());
    }
    if mode.bundle && (!mode.motion.products || !mode.blocks || mode.pool || !mode.trees) {
        return Err("--bundle requires --blocks --trees --product-motion without pooling".into());
    }
    if mode.blocks && (mode.motion.count == 0 || mode.coupled) {
        return Err("--blocks needs explicit product or sum timing and supersedes --couple".into());
    }
    if mode.motion.carry && !mode.motion.products {
        return Err("--carry requires --product-motion".into());
    }
    if mode.motion.products && (mode.motion.count == 0 || mode.inputs.count != 512) {
        return Err(
            "product timing requires all input trees and a positive number of candidates".into(),
        );
    }
    if mode.motion.count > 0 {
        if mode.inputs.kind != Kind::Fixed
            || (!mode.sites.mode.is_empty() && mode.relays.is_empty())
            || mode.motion.deltas.is_empty()
            || mode.motion.deltas.len() > 16
        {
            return Err(
                "use addition timing alone or with whole input trees and 1-16 shifts".into(),
            );
        }
        if out == work().join("sparse-prices") {
            out = work().join("sum-prices")
        }
    }
    if mode.trees {
        if mode.inputs.kind != Kind::Fixed || !(1..=32).contains(&mode.jobs) {
            return Err("choose either --trees or --carriers, with 1 to 32 jobs".into());
        }
        if out == work().join("sparse-prices") {
            out = if mode.sites.mode.is_empty() {
                work().join("tree-prices")
            } else {
                work().join("extra-prices")
            }
        }
    }
    if mode.inputs.kind != Kind::Fixed && out == work().join("sparse-prices") {
        out = work().join(format!(
            "carriers-{:?}-{}-{}",
            mode.inputs.kind, mode.inputs.first, mode.inputs.count
        ))
    }
    if mode.dots && out == work().join("sparse-prices") {
        out = work().join("dot-prices")
    }
    if ids.is_empty() {
        ids.push(db.best()?)
    }
    for id in ids {
        // A self-contained, physical control can be checked without
        // inserting it into the research archive or using it as a parent.
        let (key, p) = if let Some(path) = id.strip_prefix('@') {
            if mode.submit || mode.nearby.is_none() {
                return Err("A local control requires --nearby without --submit".into());
            }
            let ir = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
            let p = Program::parse(&ir)?;
            p.addresses()?;
            (sutro16::sha256(&ir), p)
        } else {
            let key = db.identify(&id)?;
            let p = Program::parse(&db.fetch(&key)?)?;
            (key, p)
        };
        solve(&p, &key, out.clone(), radius, initial, seconds, &mode)?;
    }
    Ok(())
}
