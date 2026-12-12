//! Price a whole raw input over its read and transfer sites. A layer
//! records the distinct tiers that must supply the suffix. An edge
//! may elide a copy, terminate one carrier, or fork an existing one.
//! Allocation chooses an entire route through the retained layers.
use super::clock::{Clock, Life};
use crate::{Code, Config, Program, N, Z};
use std::cmp::Reverse;
use std::collections::BTreeMap;
const INF: f64 = 1e15;
const TOL: f64 = 1e-5;
fn bits(mut x: u32) -> impl Iterator<Item = usize> {
    std::iter::from_fn(move || {
        if x == 0 {
            return None;
        }
        let z = x.trailing_zeros() as usize;
        x &= x - 1;
        Some(z)
    })
}
#[derive(Debug, Clone, Copy)]
pub(super) struct Edge {
    pub from: usize,
    pub next: usize,
    pub read: usize,
    pub write: usize,
    pub extra: f64,
    pub need: f64,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Kind {
    Copy,
    Left,
    Right,
}
#[derive(Debug)]
pub(super) struct Layer {
    pub at: usize,
    pub s: usize,
    pub kind: Kind,
    pub states: Vec<u32>,
    pub edges: Vec<Edge>,
}
#[derive(Debug)]
pub(super) struct Path {
    pub name: usize,
    pub layers: Vec<Layer>,
}
#[derive(Debug, Default)]
pub(super) struct Forest {
    pub mask: Vec<bool>,
    pub names: Vec<usize>,
    pub paths: Vec<Path>,
    pub credit: f64,
    pub changed: usize,
    pub erased: usize,
    pub removed: Vec<usize>,
}
fn dp(
    name: usize,
    events: &[(usize, Kind)],
    clock: &Clock<'_>,
    allowed: u32,
    width: u32,
) -> (Path, f64) {
    let mut dist = vec![(0u32, 0.)];
    let mut layers = vec![];
    for (i, &(at, kind)) in events.iter().enumerate().rev() {
        let s = if i == 0 { 0 } else { events[i - 1].0 + 1 };
        let prices = std::array::from_fn::<_, Z, _>(|z| clock.at(at + 1)[z] - clock.at(s)[z]);
        let mut states = BTreeMap::<u32, usize>::new();
        let mut next = vec![];
        let mut edges = vec![];
        let mut rent = vec![];
        for (j, &(after, old)) in dist.iter().enumerate() {
            let mut add = |before: u32, read: usize, write: usize| {
                if before.count_ones() > width || i == 0 && !before.is_power_of_two() {
                    return;
                }
                let k = *states.entry(before).or_insert_with(|| {
                    next.push((before, INF));
                    rent.push(bits(before).map(|z| prices[z]).sum::<f64>());
                    next.len() - 1
                });
                let fee = old + read as f64 + rent[k];
                next[k].1 = next[k].1.min(fee);
                edges.push(Edge {
                    from: j,
                    next: k,
                    read,
                    write,
                    extra: fee,
                    need: INF,
                });
            };
            let mut supply = |rest: u32, write: usize| {
                // If a cheaper carrier already survives across this
                // event, creating a more expensive obligation is dominated.
                let first = rest.trailing_zeros();
                let choices = if first >= 31 {
                    allowed
                } else {
                    allowed & ((1u32 << (first + 1)) - 1)
                };
                for z in bits(choices & !(1 << write)) {
                    add(rest | (1 << z), z, write)
                }
            };
            if kind == Kind::Copy {
                for z in bits(after) {
                    supply(after ^ (1 << z), z)
                }
                add(after, 0, 0);
            } else {
                supply(after, 0)
            }
        }
        for e in &mut edges {
            e.extra = (e.extra - next[e.next].1).max(0.)
        }
        layers.push(Layer {
            at,
            s,
            kind,
            states: next.iter().map(|x| x.0).collect(),
            edges,
        });
        dist = next;
    }
    let lower = dist.iter().map(|e| e.1).fold(INF, f64::min);
    let mut end = vec![0.; dist.len()];
    for (j, m) in layers.iter_mut().enumerate().rev() {
        let mut before = vec![INF; m.edges.iter().map(|e| e.from + 1).max().unwrap_or(0)];
        for e in &mut m.edges {
            if j + 1 == events.len() {
                e.extra += (dist[e.next].1 - lower).max(0.)
            }
            e.need = e.extra + end.get(e.next).copied().unwrap_or(INF);
            before[e.from] = before[e.from].min(e.need);
        }
        end = before;
    }
    debug_assert!(end[0] < TOL);
    (Path { name, layers }, lower)
}
type Events = Vec<Vec<(usize, Kind)>>;
fn identify(
    q: &Program,
    lives: &[Life],
    c: &Config,
    p: &Clock<'_>,
) -> Result<(Vec<usize>, Events), String> {
    let tags = q.tags()?;
    let mut score = [0usize; N];
    let name = |v: usize| (tags[v] >> 31 != 0).then_some(tags[v] as usize % N);
    let mut events = vec![vec![]; N];
    for (i, op) in q.ops.iter().enumerate() {
        let visible = i >= p.a && i < p.d && p.frozen.is_none_or(|[a, b]| i < a || i >= b);
        let mut read = |v: usize, kind: Kind| {
            if let Some(id) = name(v) {
                events[id].push((i, kind));
                if visible {
                    score[id] += 1
                        + 3 * usize::from(lives[v].1 == i + 1)
                        + 7 * usize::from(kind == Kind::Copy)
                        + q.tiers[v].min(6);
                }
            }
        };
        if op.code == Code::Copy {
            read(op.a, Kind::Copy)
        } else if op.code == Code::Mul {
            read(op.a, Kind::Left);
            read(op.b, Kind::Right)
        }
    }
    let mut names = c.roster.clone();
    if names.is_empty() {
        let mut ids = (0..N).filter(|&v| score[v] > 0).collect::<Vec<_>>();
        ids.sort_unstable_by_key(|&id| (Reverse(score[id]), id));
        ids.truncate(c.carriers);
        names = ids;
    }

    Ok((names, events))
}

// Reserve optional copies before a sample of instructions. A placeholder
// has no assigned readers. The unit-flow solution either assigns it a
// complete source and destination, or removes it from the physical IR.
pub(super) struct Expanded<'a> {
    pub q: Program,
    pub origins: Vec<usize>,
    pub lives: Vec<Life>,
    pub c: Config,
    pub clock: Clock<'a>,
}
impl<'a> Expanded<'a> {
    pub fn new(
        q: &Program,
        lives: &[Life],
        c: &Config,
        p: &Clock<'a>,
    ) -> Result<Option<Self>, String> {
        if c.gaps == 0 {
            return Ok(None);
        }
        let (names, events) = identify(q, lives, c, p)?;
        if names.is_empty() {
            return Ok(None);
        }
        let mut options = vec![];
        let a = p.a.saturating_sub(c.extend);
        let b = p.d.saturating_add(c.extend).min(q.ops.len());
        let visible = |i: usize| {
            p.frozen.is_none_or(|[u, v]| {
                i < u.saturating_add(c.extend) || i >= v.saturating_sub(c.extend)
            })
        };
        for &id in &names {
            // A launch already exists, so omit offers after the last product.
            let last = events[id]
                .iter()
                .rfind(|&&(_, k)| k != Kind::Copy)
                .map_or(0, |x| x.0 + 1);
            for j in (a..b.min(last)).step_by(c.gaps) {
                if visible(j) && !events[id].contains(&(j, Kind::Copy)) {
                    options.push((j, id));
                }
            }
        }
        if options.is_empty() {
            return Ok(None);
        }
        if options.len() > 1536 {
            return Err("over 1536 optional copies, increase --gaps or reduce --extend".into());
        }
        options.sort_unstable_by_key(|&(j, id)| (j, if c.seed & 1 == 0 { id } else { N - id }));
        let clock = p.insert(
            q.ops.len() + 1,
            &options.iter().map(|x| x.0).collect::<Vec<_>>(),
        );
        let mut x = Program {
            ops: Vec::with_capacity(q.ops.len() + options.len()),
            tiers: q.tiers[..N].to_vec(),
            outputs: vec![],
        };
        let mut map = (0..N).collect::<Vec<_>>();
        let mut origins = map.clone();
        let mut k = 0;
        for (i, &old) in q.ops.iter().enumerate() {
            while k < options.len() && options[k].0 == i {
                let name = options[k].1;
                x.ops.push(crate::Op {
                    code: Code::Copy,
                    a: name,
                    b: name,
                });
                x.tiers.push(1);
                origins.push(usize::MAX);
                k += 1;
            }
            map.push(N + x.ops.len());
            origins.push(N + i);
            let mut op = old;
            op.a = map[op.a];
            op.b = if op.code == Code::Copy {
                op.a
            } else {
                map[op.b]
            };
            x.ops.push(op);
            x.tiers.push(q.tiers[N + i]);
        }
        assert_eq!(k, options.len());
        for v in &q.outputs {
            x.outputs.push(map[*v])
        }
        let mut cfg = c.clone();
        cfg.roster = names;
        cfg.carriers = 0;
        cfg.gaps = 0;
        cfg.extend = 0;
        let lives = x.lives();
        Ok(Some(Self {
            q: x,
            c: cfg,
            lives,
            origins,
            clock,
        }))
    }
}

impl Forest {
    pub fn build(q: &Program, lives: &[Life], c: &Config, p: &Clock<'_>) -> Result<Self, String> {
        let mut out = Self::default();
        if c.carriers == 0 && c.roster.is_empty() {
            return Ok(out);
        }
        let (names, events) = identify(q, lives, c, p)?;
        out.names = names;
        let tags = q.tags()?;
        let name = |v: usize| (tags[v] >> 31 != 0).then_some(tags[v] as usize % N);
        let mut selected = [false; N];
        for &v in &out.names {
            selected[v] = true
        }
        out.mask = vec![false; lives.len()];
        let mut tiers = [(1u32 << (c.tiers + 1)) - 2; N];
        for (v, &(s, e, r)) in lives.iter().enumerate() {
            if let Some(id) = name(v) {
                if !selected[id] {
                    continue;
                }
                out.mask[v] = true;
                tiers[id] |= 1 << q.tiers[v];
                if r != 0 {
                    out.credit += (1..Z)
                        .map(|z| (z * r) as f64 + p.at(e)[z] - p.at(s)[z])
                        .fold(INF, f64::min);
                }
            }
        }
        for &id in &out.names {
            if c.fanout > 2 && tiers[id].count_ones() > 14 && events[id].len() > 100 {
                return Err("carrier route too large, reduce --fanout, --tiers or --extend".into());
            }
            let (path, lower) = dp(id, &events[id], p, tiers[id], c.fanout as u32);
            out.credit -= lower;
            out.paths.push(path);
        }
        Ok(out)
    }
    pub fn restrict(&mut self, slack: f64) -> bool {
        for family in &mut self.paths {
            for m in &mut family.layers {
                m.edges.retain(|e| e.need <= slack + TOL);
                if m.edges.is_empty() {
                    return false;
                }
            }
        }
        true
    }
    // Tighten an automaton against the residual capacity of every
    // cut. A blocked tier is unavailable. At a dual-saturated cut that
    // every remaining candidate must cover, enforce the converse.
    pub fn trim(&mut self, full: &[[u16; Z]], must: &[[u16; Z]], gap: f64) -> Option<bool> {
        let mut changed = false;
        for family in &mut self.paths {
            let mut start = vec![0.];
            let mut forward = Vec::new();
            for m in &mut family.layers {
                let union = m.edges.iter().fold(0u32, |mask, e| mask | m.states[e.next]);
                let mut no = 0u32;
                let mut yes = 0u32;
                for z in bits(union) {
                    if full[m.s][z] != full[m.at + 1][z] {
                        no |= 1 << z
                    }
                    if must[m.s][z] != must[m.at + 1][z] {
                        yes |= 1 << z
                    }
                }
                let mut next = vec![INF; m.states.len()];
                let old = m.edges.len();
                m.edges.retain(|e| {
                    let mask = m.states[e.next];
                    if mask & no != 0 || mask & yes != yes {
                        return false;
                    }
                    let price = start[e.from] + e.extra;
                    if price > gap + TOL {
                        return false;
                    }
                    next[e.next] = next[e.next].min(price);
                    true
                });
                changed |= old != m.edges.len();
                if m.edges.is_empty() {
                    return None;
                }
                forward.push(start);
                start = next;
            }
            let mut dest = vec![0.; start.len()];
            for (m, src) in family.layers.iter_mut().zip(forward).rev() {
                let old = m.edges.len();
                let mut prev = vec![INF; src.len()];
                m.edges.retain(|e| {
                    let cost = dest[e.next] + e.extra;
                    if src[e.from] + cost > gap + TOL {
                        return false;
                    }
                    prev[e.from] = prev[e.from].min(cost);
                    true
                });
                if m.edges.is_empty() {
                    return None;
                }
                changed |= m.edges.len() != old;
                dest = prev;
            }
        }
        Some(changed)
    }
    pub fn covers(&self, open: &mut [[i16; Z]]) {
        for family in &self.paths {
            for m in &family.layers {
                let union = m.edges.iter().fold(0u32, |mask, e| mask | m.states[e.next]);
                for z in bits(union) {
                    open[m.s][z] += 1;
                    open[m.at + 1][z] -= 1;
                }
            }
        }
    }
    pub fn realize(
        &mut self,
        mut path: Vec<(usize, usize, Edge)>,
        q: &mut Program,
    ) -> Result<(), String> {
        if self.paths.is_empty() {
            return Ok(());
        }
        path.sort_unstable_by_key(|&(k, j, _)| (k, Reverse(j)));
        let mut erased = vec![false; q.ops.len()];
        let mut at = 0;
        for (k, family) in self.paths.iter().enumerate() {
            let mut slot = [usize::MAX; Z];
            let mut prev = None;
            for (j, m) in family.layers.iter().enumerate().rev() {
                let &(route, layer, edge) = path.get(at).ok_or("short inverse route")?;
                if route != k || layer != j || prev.is_some_and(|node| node != edge.next) {
                    return Err("broken inverse route".into());
                }
                if prev.is_none() {
                    let root = m.states[edge.next];
                    if !root.is_power_of_two() {
                        return Err("invalid raw launch".into());
                    }
                    let z = root.trailing_zeros() as usize;
                    q.tiers[family.name] = z;
                    slot[z] = family.name;
                }
                prev = Some(edge.from);
                at += 1;
                if edge.read == 0 {
                    if m.kind != Kind::Copy {
                        return Err("skipping a product".into());
                    }
                    erased[m.at] = true;
                    self.erased += 1;
                    self.removed.push(N + m.at);
                    continue;
                }
                let v = slot[edge.read];
                if v >= N + m.at {
                    return Err("unavailable route carrier".into());
                }
                let op = &mut q.ops[m.at];
                match m.kind {
                    Kind::Copy => {
                        self.changed += usize::from(op.a != v);
                        op.a = v;
                        op.b = v;
                        q.tiers[N + m.at] = edge.write;
                        slot[edge.write] = N + m.at;
                    }
                    Kind::Left => {
                        self.changed += usize::from(op.a != v);
                        op.a = v;
                    }
                    Kind::Right => {
                        self.changed += usize::from(op.b != v);
                        op.b = v;
                    }
                }
            }
        }
        if at != path.len() {
            return Err("extra route decisions".into());
        }
        if self.erased != 0 {
            let mut map = vec![usize::MAX; q.tiers.len()];
            for (i, x) in map.iter_mut().take(N).enumerate() {
                *x = i
            }
            let mut kept = 0;
            for (i, &skip) in erased.iter().enumerate() {
                if skip {
                    continue;
                }
                let mut op = q.ops[i];
                op.a = map[op.a];
                op.b = if op.code == Code::Copy {
                    op.a
                } else {
                    map[op.b]
                };
                if op.a == usize::MAX || op.b == usize::MAX {
                    return Err("removed live raw carrier".into());
                }
                q.ops[kept] = op;
                q.tiers[N + kept] = q.tiers[N + i];
                map[N + i] = N + kept;
                kept += 1;
            }
            q.ops.truncate(kept);
            q.tiers.truncate(N + kept);
            for v in &mut q.outputs {
                *v = map[*v]
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{rates::Rates, scramble};
    fn forward(events: &[(usize, Kind)], clock: &Clock<'_>, allowed: u32, width: u32) -> f64 {
        let mut layer = BTreeMap::<u32, f64>::new();
        for z in bits(allowed) {
            layer.insert(1 << z, 0.);
        }
        let mut start = 0;
        for &(i, kind) in events {
            let mut next = BTreeMap::<u32, f64>::new();
            for (&mask, &fee) in &layer {
                let base = fee
                    + bits(mask)
                        .map(|z| clock.at(i + 1)[z] - clock.at(start)[z])
                        .sum::<f64>();
                let mut put = |augmented: u32, val: f64| {
                    let mut subset = augmented;
                    while subset != 0 {
                        if subset.count_ones() <= width {
                            let best = next.entry(subset).or_insert(INF);
                            *best = (*best).min(val);
                        }
                        subset = (subset - 1) & augmented;
                    }
                };
                if kind == Kind::Copy {
                    put(mask, base);
                    for z in bits(mask) {
                        for w in bits(allowed & !mask) {
                            put(mask | (1 << w), base + z as f64)
                        }
                    }
                } else {
                    for z in bits(mask) {
                        put(mask, base + z as f64)
                    }
                }
            }
            start = i + 1;
            layer = next;
        }
        layer.values().copied().fold(INF, f64::min)
    }
    #[test]
    fn reversed_routes_match_independent_forward_carriers() {
        let n = 14;
        for seed in 0..36 {
            let mut rates = Rates {
                fees: vec![[0.; Z]; n + 1],
                digest: String::new(),
            };
            for i in 1..=n {
                for z in 1..=5 {
                    let delta = (scramble(seed * 1000 + (i * 32 + z) as u64) % 7) as f64 / 4.;
                    rates.fees[i][z] = rates.fees[i - 1][z] + delta;
                }
            }
            let events = vec![
                (0, Kind::Copy),
                (2, Kind::Left),
                (4, Kind::Copy),
                (5, Kind::Right),
                (8, Kind::Left),
                (9, Kind::Copy),
                (10, Kind::Copy),
                (13, Kind::Right),
            ];
            let c = Clock::new(&rates, 0, n, n, 0);
            for b in 1..=3 {
                let (p, opt) = dp(2, &events, &c, 62, b);
                assert_eq!(p.layers.len(), events.len());
                assert_eq!(opt, forward(&events, &c, 62, b));
            }
        }
    }
}
