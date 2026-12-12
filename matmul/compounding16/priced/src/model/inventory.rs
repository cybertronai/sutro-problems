//! Route the single-read arithmetic values for several outputs at once.
//! A product starts one path. An active addition receives exactly two
//! values and sends one. Exit receives one. Time strictly increases on all
//! arcs. Thus every integer flow specifies actual reduction trees.
use super::{
    choices, json, BTreeMap, Col, Config, Life, Menu, Prices, Program, RowProblem, Trace, Value,
    STEP,
};
use crate::trace::{birth, N};
use sutro16::{Code, Op};

#[derive(Default)]
struct Event {
    at: usize,
    product: bool,
    old: bool,
    count: usize,
    incoming: Vec<usize>,
    outgoing: Vec<usize>,
}
#[derive(Clone, Copy)]
struct Arc {
    owner: usize,
    a: usize,
    b: usize,
    z: usize,
    old: bool,
}
type Constraint = (Vec<(usize, i32)>, i32, bool);
#[derive(Default)]
pub(super) struct Inventory {
    pub owners: Vec<usize>,
    offset: usize,
    arcs: Vec<Arc>,
    constraints: Vec<Constraint>,
}
impl Inventory {
    pub(super) fn select(f: &Trace, cfg: &Config) -> Self {
        let mut owners = Vec::new();
        if cfg.inventory > 0 {
            for v in N..f.lives.len() {
                let t = birth(v) / STEP;
                let g = f.owner[v];
                if t >= cfg.first && t < cfg.stop && g >= N && !owners.contains(&g) {
                    owners.push(g);
                    if owners.len() == cfg.inventory {
                        break;
                    }
                }
            }
        }
        Self {
            owners,
            ..Default::default()
        }
    }

    /// Convert a constraint on active paths to one on changes. For an
    /// incumbent arc, x=1 means removing the path. Else x=1 adds the path.
    fn row(&mut self, mut terms: Vec<(usize, i32)>, mut rhs: i32, eq: bool) {
        for (i, c) in &mut terms {
            if self.arcs[*i].old {
                rhs -= *c;
                *c = -*c
            }
            *i += self.offset;
        }
        assert!((!eq && rhs >= 0) || rhs == 0);
        if !terms.is_empty() {
            self.constraints.push((terms, rhs, eq))
        }
    }

    pub(super) fn fill(
        &mut self,
        f: &Trace,
        p: &Prices,
        cfg: &Config,
        vars: &mut Vec<Menu>,
        info: &mut Value,
    ) {
        if cfg.inventory == 0 {
            return;
        }
        self.offset = vars.len();
        for g in self.owners.clone() {
            let mut list = Vec::new();
            let mut count = 0;
            let mut anchor = BTreeMap::new();
            for &v in &f.groups[g] {
                let product = f.original(v).op.code == Code::Mul;
                let at = birth(v);
                if product {
                    count += 1;
                }
                list.push(Event {
                    at,
                    product,
                    old: true,
                    count,
                    ..Default::default()
                });
                anchor.insert(at, (f.lives[v].b, f.p.tiers[v]));
                if product && count >= 2 && cfg.size > 0 {
                    for d in 1..cfg.size.min(STEP) {
                        list.push(Event {
                            at: at + d,
                            count,
                            ..Default::default()
                        })
                    }
                    if cfg.both && count > 2 {
                        list.push(Event {
                            at: at - 1,
                            count: count - 1,
                            ..Default::default()
                        })
                    }
                }
            }
            list.sort_unstable_by_key(|e| e.at);
            let end = list.len();
            list.push(Event {
                at: f.exit,
                count: 16,
                ..Default::default()
            });
            for i in 0..end {
                let a = list[i].at;
                for j in i + 1..=end {
                    if list[j].product {
                        continue;
                    }
                    let b = list[j].at;
                    let inc = anchor
                        .get(&a)
                        .filter(|(t, _)| *t == b)
                        .map_or(0, |&(_, z)| z);
                    if inc == 0
                        && (list[j].count > list[i].count + cfg.width
                            || (j == end && list[i].count < 16))
                    {
                        continue;
                    }
                    let q = Life { a, b, v: g, w: 1 };
                    let mut opts = choices(p, q, 0, f.k, cfg);
                    if inc != 0 && !opts.contains(&inc) {
                        opts.push(inc)
                    }
                    for z in opts {
                        let old = z == inc;
                        let k = self.arcs.len();
                        self.arcs.push(Arc {
                            owner: g,
                            a,
                            b,
                            z,
                            old,
                        });
                        let mut var = Menu::new();
                        var.change(q, z, if old { -1 } else { 1 });
                        vars.push(var);
                        list[i].outgoing.push(k);
                        list[j].incoming.push(k);
                    }
                }
            }
            let mut prefix = vec![];
            for (i, e) in list.iter().enumerate() {
                let outgoing = e.outgoing.iter().map(|&j| (j, 1)).collect::<Vec<_>>();
                let incoming = e.incoming.iter().map(|&j| (j, 1)).collect::<Vec<_>>();
                if i == end {
                    self.row(incoming, 1, true)
                } else if e.product {
                    self.row(outgoing, 1, true)
                } else {
                    self.row(outgoing.clone(), 1, false);
                    // An addition cannot consume two values from tier one.
                    let mut first = e
                        .incoming
                        .iter()
                        .filter(|&&j| self.arcs[j].z == 1)
                        .map(|&j| (j, 1))
                        .collect::<Vec<_>>();
                    if first.len() > 1 {
                        first.extend(outgoing.iter().map(|&(i, _)| (i, -1)));
                        self.row(first, 0, false)
                    }
                    let mut flow = incoming;
                    flow.extend(outgoing.iter().map(|&(j, _)| (j, -2)));
                    self.row(flow, 0, true);
                    // Every nonempty prefix retains at least one partial.
                    prefix.extend_from_slice(&outgoing);
                    self.row(prefix.clone(), e.count as i32 - 1, false);
                    // A unit from a given source can occupy at most one
                    // input of this addition, even in a convex combination.
                    let mut s = 0;
                    while s < e.incoming.len() {
                        let a = self.arcs[e.incoming[s]].a;
                        let mut sub = vec![];
                        while s < e.incoming.len() && self.arcs[e.incoming[s]].a == a {
                            sub.push((e.incoming[s], 1));
                            s += 1;
                        }
                        sub.extend(outgoing.iter().map(|&(j, _)| (j, -1)));
                        self.row(sub, 0, false)
                    }
                }
            }
            // Optional carry boundaries. The incumbent must already have
            // exactly one live value at such a cut.
            if cfg.distance > 0 {
                for (i, e) in list.iter().enumerate().take(end) {
                    if (list[i + 1].at - e.at) / STEP < cfg.distance {
                        continue;
                    }
                    let mut crossed = vec![];
                    let mut old = 0;
                    for q in &list[..=i] {
                        for &j in &q.outgoing {
                            if self.arcs[j].b > e.at {
                                crossed.push((j, 1));
                                old += self.arcs[j].old as usize;
                            }
                        }
                    }
                    if old == 1 {
                        self.row(crossed, 1, true)
                    }
                }
            }
            debug_assert_eq!(list.iter().filter(|e| e.old).count(), 31);
        }
        info["inventory"] = json!({"outputs":self.owners.iter().map(|g|g-N).collect::<Vec<_>>(),
            "arcs":self.arcs.len(),"constraints":self.constraints.len()});
    }
    pub(super) fn project(&self, map: &[Option<usize>]) -> Self {
        let mut reduced = Self::default();
        for (terms, rhs, eq) in &self.constraints {
            let keep = terms
                .iter()
                .filter_map(|&(j, d)| map[j].map(|i| (i, d)))
                .collect::<Vec<_>>();
            if !keep.is_empty() {
                reduced.constraints.push((keep, *rhs, *eq))
            }
        }
        reduced
    }
    pub(super) fn add_rows(&self, pb: &mut RowProblem, cols: &[Col]) -> usize {
        let mut n = 0;
        for (v, r, eq) in &self.constraints {
            n += v.len();
            let row = v.iter().map(|&(i, d)| (cols[i], d as f64));
            if *eq {
                pb.add_row(*r..=*r, row)
            } else {
                pb.add_row(..=*r, row)
            }
        }
        n
    }

    pub(super) fn apply(
        &self,
        f: &Trace,
        indices: &[usize],
        tiers: &BTreeMap<Life, usize>,
        info: &mut Value,
    ) -> Result<Program, String> {
        let mut active = self.arcs.iter().map(|a| a.old).collect::<Vec<_>>();
        let mut edits = vec![];
        for &i in indices {
            if i >= self.offset {
                let j = i - self.offset;
                active[j] = !active[j];
                let a = self.arcs[j];
                edits.push((a.owner - N, a.a, a.b, a.z, active[j]));
            }
        }
        let mut slots = vec![None; f.exit + 1];
        for (&yes, &arc) in active.iter().zip(&self.arcs) {
            if yes && slots[arc.a].replace(arc).is_some() {
                return Err("duplicate birth".into());
            }
        }
        info["edits"] = json!(edits);
        info["selected"]["actions"] = json!({"route":edits.len()/2});
        info["selected"]["count"] = json!(edits.len() / 2);
        let mut ids = (0..f.lives.len()).collect::<Vec<_>>();
        let mut z = f.p.tiers.clone();
        for (&q, &tier) in tiers {
            z[q.v] = tier
        }
        let mut out = Program {
            ops: vec![],
            tiers: z[..N].to_vec(),
            outputs: vec![usize::MAX; 256],
        };
        let mut waiting = vec![vec![]; f.exit];
        for t in 1..f.exit {
            let dest = out.tiers.len();
            let v = N - 1 + t / STEP;
            if t % STEP == 0 {
                let prior = f.original(v).op;
                if !self.owners.contains(&f.owner[v]) {
                    ids[v] = dest;
                    out.tiers.push(z[v]);
                    out.ops.push(Op {
                        a: ids[prior.a],
                        b: ids[prior.b],
                        ..prior
                    });
                    continue;
                }
            }
            let Some(arc) = slots[t] else { continue };
            let op = if t % STEP == 0 && f.original(v).op.code == Code::Mul {
                let prev = f.original(v).op;
                Op {
                    a: ids[prev.a],
                    b: ids[prev.b],
                    ..prev
                }
            } else {
                let [a, b]: [usize; 2] = waiting[t]
                    .as_slice()
                    .try_into()
                    .map_err(|_| "missing add operands")?;
                Op {
                    a,
                    b,
                    code: Code::Add,
                }
            };
            out.ops.push(op);
            out.tiers.push(arc.z);
            if arc.b == f.exit {
                out.outputs[arc.owner - N] = dest
            } else {
                waiting[arc.b].push(dest)
            }
        }
        for (q, &v) in f.p.outputs.iter().enumerate() {
            if !self.owners.contains(&(q + N)) {
                out.outputs[q] = ids[v]
            }
        }
        out.verify()?;
        out.addresses()?;
        Ok(out)
    }
}
