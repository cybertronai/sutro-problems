//! An update contains every product and addition between two single-partial
//! cuts of one output. Assign updates to physical slots by a layered dynamic
//! program. Routing at each cut connects the newly assigned slot to the
//! previous owner of the required partial sum.
use crate::permutations::{Table, MAX};
use crate::retier::{self, Link, FORBIDDEN, INF, OLD};
use crate::trace::{compact, Axis, Port, Trace, TIERS, X};
use serde_json::{json, Value};
use sutro16::Program;
use sutro_copy_search::Mt;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Dynamic,
    Equal,
    Static,
    Identity,
}
#[derive(Clone, Copy, Debug)]
pub struct Settings {
    pub mode: Mode,
    pub extend: usize,
    pub retier: usize,
    pub noise: i32,
    pub spend: i32,
    pub thin: usize,
    pub seed: u32,
}
impl Default for Settings {
    fn default() -> Self {
        Self {
            mode: Mode::Dynamic,
            extend: 0,
            retier: 0,
            noise: 0,
            spend: 0,
            thin: 0,
            seed: 1,
        }
    }
}
#[derive(Default, Debug)]
pub struct Stats {
    pub lines: usize,
    pub stages: usize,
    pub updates: usize,
    pub permutations: usize,
    pub links: usize,
    pub filtered: usize,
    pub comparisons: usize,
    pub feasible: usize,
    pub visits: usize,
    pub overlaps: usize,
    pub over_budget: usize,
    pub switches: usize,
    pub products: usize,
    pub contexts: usize,
    pub moved: usize,
    pub gain: i32,
    pub removed: usize,
    pub recolored: usize,
}
impl Stats {
    pub fn report(&self) -> Value {
        json!({"lines":self.lines,"stages":self.stages,"updates":self.updates,"permutations":self.permutations,
            "links":self.links,"filtered":self.filtered,"comparisons":self.comparisons,
            "feasible":self.feasible,"visits":self.visits,
            "overlaps":self.overlaps,"over_budget":self.over_budget,"switches":self.switches,
            "changed_products":self.products,"contexts":self.contexts,"moved_packets":self.moved,"gain":self.gain,"removed":self.removed,"recolored":self.recolored})
    }
}
#[derive(Default, Debug)]
struct Route {
    assignments: Vec<(Port, usize)>,
    cost: i32,
    moved: usize,
}
#[derive(Default)]
struct Layer {
    mask: u32,
    inputs: Vec<Port>,
    allowed: Vec<Link>,
    cells: Vec<Option<Route>>,
    parent: Vec<usize>,
}
fn mask(t: &Trace<'_>, v: usize) -> u32 {
    if v == X {
        0
    } else {
        t.tags[v] & 65535
    }
}
/// After each old consumer, the set of old and proposed retired values
/// determines capacity until the next consumer. Enumerate these subset tests
/// once per layer. Early reads of values not yet born are forbidden.
fn compatible(t: &Trace<'_>, inputs: &[Port], tab: &Table, c: Settings, mask: u32) -> Vec<Link> {
    let mode = c.mode;
    if c.retier > 0 && mode == Mode::Dynamic {
        let shuffle = (c.retier > 1).then_some(c.seed ^ mask.rotate_left(20));
        if let Some(v) = retier::solve(t, inputs, tab, shuffle) {
            return v;
        }
    }
    let n = inputs.len();
    let mut allowed = vec![FORBIDDEN; tab.list.len()];
    allowed[0] = OLD;
    if matches!(mode, Mode::Static | Mode::Identity) {
        return allowed;
    }
    let mut order = (0..n).collect::<Vec<_>>();
    order.sort_unstable_by_key(|&i| inputs[i].v);
    let at = |s: usize| t.life[inputs[s].v].0;
    let z = |s: usize| t.p.tiers[inputs[s].src];
    let mut ok = [[false; 1 << MAX]; MAX];
    let mut old = [0i8; TIERS];
    for u in 0..n - 1 {
        let s = order[u];
        old[z(s)] += 1;
        let mut need = old;
        if mode == Mode::Dynamic {
            let mut min = [127i8; TIERS];
            for item in &t.free[at(s)..at(order[u + 1])] {
                for i in 0..n {
                    min[z(i)] = min[z(i)].min(item[z(i)])
                }
            }
            for i in 1..TIERS {
                need[i] -= min[i]
            }
        }
        for (bits, item) in ok[u].iter_mut().enumerate().take(1usize << n).skip(1) {
            if bits.count_ones() as usize != u + 1 {
                continue;
            }
            let mut chosen = need;
            for i in 0..n {
                if bits & (1 << i) != 0 {
                    chosen[z(i)] -= 1
                }
            }
            *item = chosen.iter().all(|&d| d <= 0);
        }
    }
    'next: for (idx, h) in tab.list.iter().enumerate().skip(1) {
        let mut bits = 0;
        for (u, &s) in order.iter().enumerate() {
            let i = h[s];
            bits |= 1usize << i;
            if t.life[inputs[i].src].0 >= at(s) || (u + 1 < n && !ok[u][bits]) {
                continue 'next;
            }
        }
        allowed[idx] = OLD
    }
    allowed
}
fn transfer(
    t: &Trace<'_>,
    axis: Axis,
    line: usize,
    old: usize,
    new: usize,
    mut products: u32,
    cfg: Settings,
) -> Option<Route> {
    let mut route = Route::default();
    while products != 0 {
        let k = products.trailing_zeros() as usize;
        products &= products - 1;
        let raw = axis.input(new, k);
        let from = t.port(axis.output(new, line), k, raw);
        let to = t.port(axis.output(old, line), k, axis.input(old, k));
        let (cost, v) = t.supply(raw, from, to.v, cfg.extend)?;
        route.cost += cost;
        route.moved += usize::from(old != new);
        if v != to.src {
            route.assignments.push((to, v))
        }
    }
    Some(route)
}
#[derive(Clone, Copy)]
struct Score {
    cost: i32,
    tie: i32,
}
impl Score {
    fn key(self) -> i64 {
        self.cost as i64 * 1_000_000 + self.tie as i64
    }
}
pub struct Outcome {
    pub child: Program,
    pub cost: i32,
    pub detail: Value,
}
pub fn line_plan(
    t: &Trace<'_>,
    axis: Axis,
    line: usize,
    owners: &[usize],
    cfg: Settings,
    stats: &mut Stats,
) -> Result<Option<Outcome>, String> {
    let n = owners.len();
    if !(2..=MAX).contains(&n) {
        return Err("unexpected group size".into());
    }
    stats.lines += 1;
    let mut rng = Mt::native(cfg.seed);
    let tab = Table::from(n);
    let groups = owners
        .iter()
        .map(|&i| axis.output(i, line))
        .collect::<Vec<_>>();
    if groups.iter().any(|&g| t.relayed[g]) {
        return Ok(None);
    }
    let mut frontiers = vec![(0u32, vec![X; n])];
    for j in 1..=16 {
        let keys = groups.iter().map(|&g| t.cut[g][j]).collect::<Vec<_>>();
        let m = mask(t, keys[0]);
        if m != 0
            && keys.iter().all(|&v| mask(t, v) == m)
            && (j == 16 || cfg.thin == 0 || rng.below(100) >= cfg.thin)
        {
            frontiers.push((m, keys))
        }
    }
    let mut layers = Vec::<Layer>::new();
    let mut states = Vec::<(usize, Score)>::new();
    for depth in 1..frontiers.len() {
        let (old, entry) = &frontiers[depth - 1];
        let terms = frontiers[depth].0 ^ old;
        let inputs = if *old == 0 {
            vec![]
        } else {
            entry.iter().map(|&v| t.consumer(v)).collect()
        };
        let allowed = if inputs.is_empty() {
            vec![]
        } else {
            compatible(t, &inputs, tab, cfg, terms)
        };
        let mut layer = Layer {
            inputs,
            allowed,
            parent: vec![X; tab.list.len()],
            mask: terms,
            cells: vec![],
        };
        stats.stages += 1;
        stats.updates += n;
        stats.links += layer.allowed.iter().filter(|b| b.cost < INF).count();
        let lower = layer.allowed.iter().map(|b| b.cost).min().unwrap_or(0);
        for &slot in owners {
            for &label in owners {
                let route = if cfg.mode == Mode::Identity && slot != label {
                    None
                } else {
                    transfer(t, axis, line, slot, label, terms, cfg)
                };
                layer.cells.push(route)
            }
        }
        let mut next = Vec::new();
        states.sort_unstable_by_key(|&(id, s)| (s.key(), id));
        'choices: for (id, q) in tab.list.iter().enumerate() {
            stats.permutations += 1;
            let mut cost = 0;
            let mut moves = 0;
            for (j, &owner) in q[..n].iter().enumerate() {
                let Some(route) = &layer.cells[n * j + owner] else {
                    continue 'choices;
                };
                cost += route.cost;
                moves += route.moved;
            }
            stats.feasible += 1;
            let mut base = Score { cost: 0, tie: 0 };
            if !states.is_empty() {
                let mut best = INF as i64 * 1_000_000;
                for &(prev, score) in &states {
                    if score.key() + lower as i64 * 1_000_000 >= best {
                        break;
                    }
                    stats.comparisons += 1;
                    let fee = layer.allowed[tab.route(prev, id)].cost;
                    if fee == INF {
                        continue;
                    }
                    let next = Score {
                        cost: score.cost + fee,
                        tie: score.tie,
                    };
                    if next.key() < best {
                        best = next.key();
                        layer.parent[id] = prev;
                        base = next;
                        if fee == lower {
                            break;
                        }
                    }
                }
                if layer.parent[id] == X {
                    stats.filtered += 1;
                    continue;
                }
            }
            if cfg.noise > 0 {
                cost += rng.below(cfg.noise as usize + 1) as i32
            }
            let tie = base.tie + rng.below(256) as i32 - if moves > 0 { 155 } else { 0 };
            next.push((
                id,
                Score {
                    cost: base.cost + cost,
                    tie,
                },
            ));
            stats.visits += 1;
        }
        if next.is_empty() {
            return Err("no path through the original assignments".into());
        }
        states = next;
        layers.push(layer)
    }
    let final_id = states
        .iter()
        .min_by_key(|(id, s)| (s.key(), *id))
        .unwrap()
        .0;
    let mut plan = vec![final_id; layers.len()];
    for j in (1..layers.len()).rev() {
        plan[j - 1] = layers[j].parent[plan[j]]
    }
    let mut child = t.p.clone();
    let mut cost = 0;
    let mut move_count = 0;
    let mut switches = 0;
    let mut products = 0;
    let mut max_span = 0;
    let mut recolored = 0;
    for (j, &idx) in plan.iter().enumerate() {
        let labels = tab.list[idx];
        let layer = &layers[j];
        if j > 0 {
            let route = tab.route(plan[j - 1], idx);
            let h = tab.list[route];
            let adjustment = layer.allowed[route];
            cost += adjustment.cost;
            for (p, &tier) in layer.inputs.iter().zip(&adjustment.source) {
                if tier > 0 && child.tiers[p.src] != tier as usize {
                    child.tiers[p.src] = tier as usize;
                    recolored += 1;
                }
            }
            for (s, &previous) in h[..n].iter().enumerate() {
                if s != previous {
                    let port = layer.inputs[s];
                    let other = layer.inputs[previous];
                    port.set(&mut child, other.src);
                    switches += 1;
                    max_span = max_span.max(port.v.abs_diff(other.v))
                }
            }
        }
        for s in 0..n {
            let route = layer.cells[n * s + labels[s]].as_ref().unwrap();
            for &(port, v) in &route.assignments {
                port.set(&mut child, v)
            }
            if s != labels[s] {
                move_count += 1;
                let k = layer.mask.trailing_zeros() as usize;
                max_span =
                    max_span.max(t.terms[groups[s]][k].abs_diff(t.terms[groups[labels[s]]][k]));
            }
            products += route.moved;
            cost += route.cost;
        }
    }
    if cost > cfg.spend {
        stats.over_budget += 1;
        return Ok(None);
    }
    for s in 0..n {
        let g = groups[tab.list[final_id][s]];
        child.outputs[g] = t.p.outputs[groups[s]];
    }
    child = compact(child)?;
    if child == *t.p {
        return Ok(None);
    }
    let exact = child.verify()? as i32;
    if exact != t.p.score() as i32 + cost {
        return Err(format!(
            "packet model expected {cost:+}, observed {:+}",
            exact - t.p.score() as i32
        ));
    }
    if child.addresses().is_err() {
        stats.overlaps += 1;
        return Ok(None);
    }
    let removed = t.p.ops.len() - child.ops.len();
    let desc = json!({"axis":axis.name(),"line":line,"owners":owners,"masks":layers.iter().map(|l|l.mask).collect::<Vec<_>>(),
        "maps":plan,"switches":switches,"moves":move_count,"products":products,"span":max_span,"deleted":removed,"retiered":recolored,"cost":cost});
    stats.contexts += 1;
    stats.switches += switches;
    stats.products += products;
    stats.moved += move_count;
    stats.gain -= cost;
    stats.removed += removed;
    stats.recolored += recolored;
    Ok(Some(Outcome {
        child,
        cost,
        detail: desc,
    }))
}
