//! Try an input/reduction substitution even when the candidate's tiers
//! are temporarily overloaded. Check the exact exterior. For the island
//! containing all overloads, search joint topological order and transient
//! colors with a per-proposal budget. Only reconstructed programs leave.
use super::{reorder, Coloring, Flexible, K, LIMIT};
use crate::{
    offers,
    rents::Prices,
    trace::{birth, sources, Change, Life, Patch, Trace, N, STEP, U},
    Config,
};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use sutro16::Program;

#[derive(Default)]
struct Counts {
    tried: usize,
    kept: usize,
    plans: usize,
    exterior: usize,
    tested: usize,
    interrupted: usize,
    visits: usize,
    direct: usize,
    skipped: usize,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd)]
struct Event {
    z: usize,
    at: usize,
    d: i32,
}

struct Repair<'a> {
    cfg: &'a Config,
    f: &'a Trace,
    prices: &'a Prices,
    stats: Counts,
    chosen: Option<(Program, Value)>,
    coloring: Coloring,
    events: Vec<Event>,
    change: Vec<Change>,
    seed: u64,
}

fn options(q: Life, f: &Trace, p: &Prices, cfg: &Config) -> Vec<usize> {
    let old = if q.v < f.lives.len() {
        f.p.tiers[q.v]
    } else {
        0
    };
    let best = p.best(q);
    let mut list = (1..=f.k)
        .filter(|&z| p.fee(q, z) <= best + cfg.slack + 1e-7 || z == old)
        .collect::<Vec<_>>();
    list.sort_unstable_by(|&z, &w| {
        p.fee(q, z)
            .total_cmp(&p.fee(q, w))
            .then(z.abs_diff(old).cmp(&w.abs_diff(old)))
            .then(z.cmp(&w))
    });
    list.truncate(cfg.choices);
    list
}
fn add_delta(events: &mut Vec<Event>, q: Life, z: usize, d: i32) {
    events.push(Event { z, at: q.a, d });
    events.push(Event { z, at: q.b, d: -d });
}

impl Repair<'_> {
    fn done(&self) -> bool {
        self.stats.tested >= self.cfg.samples || self.chosen.is_some()
    }
    fn offer(&mut self, patch: Patch) -> Result<(), String> {
        if self.done() {
            return Ok(());
        }
        self.stats.tried += 1;
        let old = patch
            .retire
            .iter()
            .map(|&v| self.prices.fee(self.f.lives[v], self.f.p.tiers[v]))
            .sum::<f64>();
        let new = patch
            .create
            .iter()
            .map(|&q| self.prices.best(q))
            .sum::<f64>();
        if new - old > self.cfg.limit + 1e-7 {
            return Ok(());
        }
        self.stats.kept += 1;
        let mut delta = 0;
        for &v in &patch.retire {
            delta -= (self.f.lives[v].w * self.f.p.tiers[v]) as i32
        }
        let mut opts = vec![];
        let mut tail = vec![0];
        let mut combos = 1usize;
        for &q in patch.create.iter().rev() {
            let menu = options(q, self.f, self.prices, self.cfg);
            if combos.saturating_mul(menu.len()) > 10_000 {
                self.stats.skipped += 1;
                return Ok(());
            }
            combos *= menu.len();
            tail.push(tail.last().unwrap() + (q.w * menu.iter().min().unwrap()) as i32);
            opts.push(menu);
        }
        tail.reverse();
        opts.reverse();
        self.assign(&patch, &opts, &tail, &mut vec![], delta)
    }
    fn assign(
        &mut self,
        patch: &Patch,
        opts: &[Vec<usize>],
        tail: &[i32],
        tiers: &mut Vec<usize>,
        delta: i32,
    ) -> Result<(), String> {
        let j = tiers.len();
        if self.done() || delta + tail[j] > self.cfg.loss {
            return Ok(());
        }
        if j == opts.len() {
            self.stats.plans += 1;
            return self.try_plan(patch, tiers, delta);
        }
        for &z in &opts[j] {
            tiers.push(z);
            self.assign(
                patch,
                opts,
                tail,
                tiers,
                delta + (z * patch.create[j].w) as i32,
            )?;
            tiers.pop();
            if self.done() {
                break;
            }
        }
        Ok(())
    }

    fn try_plan(&mut self, patch: &Patch, tiers: &[usize], delta: i32) -> Result<(), String> {
        let f = self.f;
        self.events.clear();
        for &v in &patch.retire {
            add_delta(&mut self.events, f.lives[v], f.p.tiers[v], -1)
        }
        for (&q, &z) in patch.create.iter().zip(tiers) {
            add_delta(&mut self.events, q, z, 1)
        }
        self.events.sort_unstable();
        let mut prev = 0;
        let mut load = 0;
        let mut first = f.exit;
        let mut last = 0;
        for &Event { z, at, d } in &self.events {
            if load > 0 && at > prev {
                let free = &f.free[z][prev..at];
                if let Some(i) = free.iter().position(|&x| x < load) {
                    first = first.min(prev + i);
                    let end = free.iter().rposition(|&x| x < load).unwrap();
                    last = last.max(prev + end);
                    if first == 0 || last - first >= self.cfg.repair * STEP {
                        self.stats.exterior += 1;
                        return Ok(());
                    }
                }
            }
            load += d;
            prev = at;
        }
        let target = if self.cfg.neutral { 0 } else { -1 };
        if first == f.exit {
            if delta <= target {
                self.stats.direct += 1;
                self.finish(patch, tiers, delta, None)?;
            }
            return Ok(());
        }
        // Every overloaded gap must be internal to the selected window,
        // including subevents occurring just before an incumbent operation.
        let mut left = (first - 1) / STEP;
        let mut right = last / STEP + 1;
        let extra = patch
            .changes
            .iter()
            .filter(|c| {
                c.at > left * STEP
                    && c.at <= right * STEP
                    && (c.v >= f.lives.len()
                        || birth(c.v) <= left * STEP
                        || birth(c.v) > right * STEP)
            })
            .count();
        let missing = patch
            .changes
            .iter()
            .filter(|c| {
                c.v < f.lives.len()
                    && birth(c.v) > left * STEP
                    && birth(c.v) <= right * STEP
                    && (c.at <= left * STEP || c.at > right * STEP)
            })
            .count();
        let core = right - left + extra - missing;
        if core > self.cfg.repair || right > f.p.ops.len() {
            self.stats.exterior += 1;
            return Ok(());
        }
        let pad = self.cfg.repair - core;
        self.seed = self.seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        let earlier = ((self.seed >> 32) as usize % (pad + 1)).min(left);
        left -= earlier;
        right = (right + pad - earlier).min(f.p.ops.len());
        let tick = left * STEP;
        let stop = right * STEP;
        self.change.clear();
        for v in N + left..N + right {
            if !patch.changes.iter().any(|c| c.v == v) {
                self.change.push(f.original(v))
            }
        }
        self.change.extend(
            patch
                .changes
                .iter()
                .copied()
                .filter(|c| c.at > tick && c.at <= stop),
        );
        self.change.sort_unstable_by_key(|c| c.at);
        let m = self.change.len();
        if m == 0 || m > self.cfg.repair || m > LIMIT {
            return Ok(());
        }
        let mut avail = [0; K];
        for (z, x) in avail.iter_mut().enumerate().take(f.k + 1).skip(1) {
            *x = f.free[z][tick]
        }
        for e in &self.events {
            if e.at <= tick {
                avail[e.z] -= e.d
            }
        }
        let life = |v: usize| {
            if let Some(i) = patch.create.iter().position(|q| q.v == v) {
                (patch.create[i], tiers[i])
            } else {
                (f.lives[v], f.p.tiers[v])
            }
        };
        let local = &self.change;
        let c = &mut self.coloring;
        c.full = (1 << m) - 1;
        c.memo.clear();
        c.visits = 0;
        c.budget = self.cfg.nodes;
        c.target = target - delta;
        let max = self.cfg.flex.max(2);
        for (i, event) in local.iter().enumerate() {
            let (q, z) = life(event.v);
            let mut item = Flexible {
                old: z,
                reads: q.w as i32,
                ..Default::default()
            };
            c.tiers[i] = z;
            item.options[0] = z;
            if z <= max && q.b <= stop {
                let mut j = 1;
                for w in 1..=max {
                    if w != z {
                        item.options[j] = w;
                        j += 1
                    }
                }
            }
            for (p, u) in sources(event.op).enumerate() {
                let (r, x) = life(u);
                let ix = local[..i].iter().position(|a| a.v == u).unwrap_or(U);
                if ix != U {
                    item.dep |= 1 << ix
                }
                if r.b <= stop {
                    let mut mask = 0;
                    for (k, a) in local.iter().enumerate() {
                        if sources(a.op).any(|v| v == u) {
                            mask |= 1 << k
                        }
                    }
                    item.release[p] = (ix, x, mask)
                }
            }
            c.events[i] = item;
        }
        self.stats.tested += 1;
        let cost = c.visit(&mut avail, 0, 0, 0);
        self.stats.visits += c.visits;
        self.stats.interrupted += usize::from(c.visits >= c.budget);
        if let Some(x) = cost {
            self.finish(patch, tiers, delta + x, Some((left, m)))?;
        }
        Ok(())
    }
    fn finish(
        &mut self,
        patch: &Patch,
        tiers: &[usize],
        delta: i32,
        region: Option<(usize, usize)>,
    ) -> Result<(), String> {
        let map = patch
            .create
            .iter()
            .copied()
            .zip(tiers.iter().copied())
            .collect::<BTreeMap<_, _>>();
        let mut p = self.f.uncolored(&[patch], &map)?;
        let mut how = json!(null);
        if let Some((left, m)) = region {
            let earlier = patch
                .changes
                .iter()
                .filter(|c| c.v < self.f.lives.len() && birth(c.v) <= left * STEP)
                .count();
            let now = patch
                .changes
                .iter()
                .filter(|c| c.at != 0 && c.at <= left * STEP)
                .count();
            let start = left - earlier + now;
            let order = self.coloring.order[..m].to_vec();
            let mut colors = p.tiers.clone();
            colors[N + start..N + start + m].copy_from_slice(&self.coloring.tiers[..m]);
            how = json!({"start":start,"order":order,"tiers":&self.coloring.tiers[..m]});
            p = reorder(&p, &colors, &[(start, order)])?;
        }
        if p.verify()? as i32 != self.f.p.score() as i32 + delta {
            return Err("repaired cost mismatch".into());
        }
        p.addresses()?;
        self.chosen = Some((
            p,
            json!({"count":1,"kind":patch.kind,"tiers":tiers,"delta":delta,
            "changes":patch.changes.iter().map(|c|[c.v,c.at,c.op.a,c.op.b]).collect::<Vec<_>>(),"repair":how}),
        ));
        Ok(())
    }
}

pub fn search(f: &Trace, prices: &Prices, cfg: &Config) -> Result<(Program, Value), String> {
    let mut r = Repair {
        cfg,
        f,
        prices,
        stats: Counts::default(),
        chosen: None,
        coloring: Coloring::default(),
        events: vec![],
        change: vec![],
        seed: cfg.seed,
    };
    let mut error = None;
    offers::generate(f, prices, cfg, |patch| {
        if error.is_none() {
            if let Err(e) = r.offer(patch) {
                error = Some(e)
            }
        }
    });
    if let Some(e) = error {
        return Err(e);
    }
    let (p, selected) = r
        .chosen
        .unwrap_or_else(|| (f.p.clone(), json!({"count":0,"delta":0})));
    let c = r.stats;
    Ok((
        p,
        json!({"generated":c.tried,"kept":c.kept,"plans":c.plans,"exterior":c.exterior,"tested":c.tested,"states":c.visits,
      "limited":c.interrupted,"skipped":c.skipped,"direct":c.direct,"selected":selected}),
    ))
}
