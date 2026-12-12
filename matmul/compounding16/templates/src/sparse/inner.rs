//! For one contraction pair let a 16-by-16 binary matrix decide which
//! product positions exchange k indices. Each row or column has its own
//! two-input tree automaton. Join all 32 automata with shared decisions.
mod deal;
pub(super) mod frontier;
mod join;
mod line;
mod patch;
use super::*;
const SCALE: i32 = 128;
const INF: i32 = 1 << 27;

#[derive(Clone, Debug)]
pub struct Params {
    pub pair: Vec<usize>,
    pub cell: usize,
    pub window: usize,
    pub peer: usize,
    pub width: usize,
    pub level: usize,
    pub pairs: usize,
    pub root: bool,
    pub min: usize,
    pub graph: usize,
    pub slots: usize,
    pub cheap: usize,
    pub spare: usize,
    pub nodes: usize,
    pub rounds: usize,
    pub early: bool,
    pub fixed: bool,
    pub loans: usize,
    pub linked: bool,
    pub distance: usize,
    pub shape: usize,
    pub sign: usize,
    pub tier: usize,
}
impl Default for Params {
    fn default() -> Self {
        Self {
            pair: vec![],
            cell: 256,
            window: 4,
            peer: 0,
            width: 3,
            level: 2,
            pairs: 1,
            root: true,
            min: 1,
            graph: 47000,
            slots: 0,
            cheap: 5,
            spare: 0,
            nodes: 256,
            rounds: 16,
            early: false,
            fixed: false,
            loans: 0,
            linked: false,
            distance: 2,
            shape: 3,
            sign: 3,
            tier: 6,
        }
    }
}
#[derive(Default)]
struct Stats {
    graphs: usize,
    nodes: usize,
    arcs: usize,
    overflow: usize,
    evals: usize,
    forced: usize,
    visited: usize,
    limited: usize,
    bound: i32,
    root: i32,
    updates: usize,
    complete: usize,
}

fn required(t: &Trace<'_>, ix: &Index, pair: [usize; 2], args: &Args, c: &Options) -> [u16; 16] {
    if c.inner.fixed {
        return [u16::MAX; 16];
    }
    let mut fixed = [0; 16];
    for &i in &t.slots {
        let at = ix.rank[i];
        let tag = t.tags[N + i];
        let k = tag.trailing_zeros() as usize;
        if pair.contains(&k)
            && (at < args.from || at >= args.to || targets::intersects(at, at + 1, c))
        {
            fixed[(tag >> 20) as usize] |= 1 << ((tag >> 16) & 15);
        }
    }
    fixed
}
pub(super) fn search(
    t: &Trace<'_>,
    ix: &Index,
    args: &Args,
    c: &Options,
) -> Result<ResultSet, String> {
    let p = &c.inner;
    if !(1..=3).contains(&p.pairs)
        || p.min > 128
        || p.graph == 0
        || p.graph > 2_000_000
        || p.cheap >= K
        || p.slots > 8
        || p.spare >= K
        || p.nodes > 1_000_000
        || p.rounds > 1024
        || p.shape > 3
        || p.sign > 3
        || p.tier > 16
        || p.loans > 1_000_000
        || p.loans > 0 && p.spare > 0
        || !p.pair.is_empty() && (p.pair.len() != 2 || p.pair[0] >= p.pair[1] || p.pair[1] >= 16)
    {
        return Err("invalid --kind inner-pair arguments".into());
    }
    let mut list = vec![];
    if p.pair.is_empty() {
        for i in 0..15 {
            for j in i + 1..16 {
                if p.pairs & (1 << usize::from(i / 2 != j / 2)) != 0 {
                    list.push([i, j]);
                }
            }
        }
    } else {
        list.push([p.pair[0], p.pair[1]])
    }
    let mut rng = Rng(args.cfg.seed);
    if c.shuffle {
        rng.shuffle(&mut list)
    }
    list.truncate(args.count);
    let mut work = line::Work::default();
    let mut row = vec![];
    let mut total = Stats::default();
    let mut winner = None;
    let mut price = None;
    let mut strict = 0;
    let mut conflict = 0;
    let mut complete = 0;
    let mut tested = 0;
    let mut priced = 0;
    let mut qualified = 0;
    let mut failures = 0;
    let mut routes =
        crate::outside::Router::new(if args.reroute == 0 { 750 } else { args.reroute }, true);
    let space = (p.spare > 0).then(|| switches::color::Coloring::new(t));
    for pair in list {
        let mut stats = Stats {
            root: -INF,
            ..Stats::default()
        };
        let mut graphs = vec![];
        let mut room = |a, b| space.as_ref().unwrap().room(a, b);
        for i in 0..32 {
            let Some(g) = line::Graph::build(t, ix, pair, i, p, &mut room, None) else {
                stats.overflow += 1;
                break;
            };
            stats.nodes += g.nodes;
            stats.arcs += g.arcs;
            graphs.push(g);
        }
        stats.graphs = graphs.len();
        let fixed = required(t, ix, pair, args, c);
        let mut receipt = Value::Null;
        if graphs.len() == 32 {
            complete += 1;
            let offers = if p.loans == 0 {
                vec![None]
            } else {
                deal::Exchange::all(t, ix, pair, c, args, &mut rng)
                    .into_iter()
                    .map(Some)
                    .collect()
            };
            let mut floors = [0; 32];
            if p.loans > 0 {
                for (i, g) in graphs.iter().enumerate() {
                    floors[i] = g
                        .evaluate(line::Fix::default(), &[0; 16], &mut work, true)
                        .best
                        / SCALE;
                }
            }
            let floor = floors.iter().sum::<i32>();
            'try_offer: for offer in offers {
                let mut payment = crate::outside::Price::default();
                let mut staged = vec![];
                if let Some(exchange) = offer {
                    tested += 1;
                    if exchange.1.is_none() {
                        let Some(cost) = exchange.0.price(t, &mut routes, pair) else {
                            continue;
                        };
                        payment = cost;
                    }
                    priced += 1;
                    let mut bound = floor;
                    for item in std::iter::once(exchange.0).chain(exchange.1) {
                        let i = item.line;
                        let Some(graph) =
                            line::Graph::build(t, ix, pair, i, p, &mut room, Some(item))
                        else {
                            failures += 1;
                            continue 'try_offer;
                        };
                        stats.nodes += graph.nodes;
                        stats.arcs += graph.arcs;
                        let best = graph
                            .evaluate(line::Fix::default(), &[0; 16], &mut work, true)
                            .best;
                        if best == INF {
                            continue 'try_offer;
                        }
                        bound += best / SCALE - floors[i];
                        staged.push((i, graph));
                    }
                    if bound > args.cfg.extra + payment.gain {
                        continue;
                    }
                    qualified += 1;
                }
                for (i, g) in &mut staged {
                    std::mem::swap(g, &mut graphs[*i]);
                }
                let choice = join::Search::run(
                    &graphs,
                    p,
                    &mut stats,
                    &mut work,
                    &mut rng,
                    &fixed,
                    args.cfg.extra + payment.gain,
                );
                if let Some(sol) = choice {
                    let masks = sol.choices[..16].iter().map(|s| s.mask).collect::<Vec<_>>();
                    let line_cost = sol.choices.iter().map(|s| s.price).collect::<Vec<_>>();
                    let mut patch = patch::Patch::new(t.p);
                    patch.pay(&payment);
                    for (g, ch) in graphs.iter().zip(&sol.choices) {
                        patch.place(g, ch)?
                    }
                    let q = patch.finish()?;
                    let bill = q.verify()? as i32;
                    let delta = sol.price - payment.gain;
                    if bill != t.p.score() as i32 + delta {
                        return Err("inner pair mismatch".into());
                    }
                    receipt = json!({"masks":masks,"price":delta,"by_line":line_cost,"cells":sol.cells,
                    "exchange":offer.map(|item|item.details(&payment))});
                    match q.addresses() {
                        Err(_) if p.spare > 0 => {
                            conflict += 1;
                            receipt["conflict"] = json!(true);
                        }
                        Err(e) => return Err(e),
                        Ok(_) => {
                            let priority = (-delta, sol.cells.min(256 - sol.cells), rng.next());
                            strict += usize::from(delta < 0);
                            if price.is_none_or(|old| priority > old) {
                                price = Some(priority);
                                winner = Some((q, pair, sol.cells));
                            }
                            break;
                        }
                    }
                }
                for (i, g) in staged {
                    graphs[i] = g;
                }
            }
        }
        row.push(json!({"pair":pair,"lines":stats.graphs,"nodes":stats.nodes,"edges":stats.arcs,
            "evaluations":stats.evals,"bound":stats.bound,"root":stats.root,"budget":stats.limited,"updates":stats.updates,"forced":stats.forced,
            "search":stats.visited,"choice":receipt}));
        total.evals += stats.evals;
        total.nodes += stats.nodes;
        total.arcs += stats.arcs;
        total.visited += stats.visited;
        total.complete += stats.complete;
        total.limited += stats.limited;
        total.overflow += stats.overflow;
        if c.first && winner.is_some() {
            break;
        }
    }
    let changed = winner.is_some();
    let mut data = json!({"loans":[tested,priced,qualified,failures],"router":routes.data(),"pairs":row.len(),"built":complete,"nodes":total.nodes,"edges":total.arcs,
        "evaluations":total.evals,"overflow":total.overflow,"strict":strict,"conflicts":conflict,"unit":SCALE,
        "accepted":usize::from(changed),"search":{"calls":complete,"expanded":total.visited,"completed":total.complete,"limited":total.limited}});
    let q = if let Some((q, pair, cells)) = winner {
        data["pair"] = json!(pair);
        data["cells"] = json!(cells);
        q
    } else {
        t.p.clone()
    };
    Ok(ResultSet {
        q,
        data,
        details: Value::Array(row),
        changed,
    })
}
