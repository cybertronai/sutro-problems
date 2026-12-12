//! Same transfer relaxation as rent --relays, expressed as complete
//! owner choices relative to the submitted assignment. A counterexample
//! is one raw tree, one carrier, or a connected change to a dot product.
use super::{Args, EPS, UNIT};
use std::collections::BTreeMap;
use sutro16::{Code, Program};
use sutro_pack::{
    clock::{Dot, Event},
    forest::{self, Group, Stats},
    pairpath, relay,
};

#[derive(Debug, Clone, Copy)]
pub struct Leg {
    pub z: usize,
    pub a: usize,
    pub b: usize,
    pub w: usize,
}
impl Leg {
    fn fee(&self, rent: &[Vec<i64>]) -> i64 {
        (self.z * self.w) as i64 * UNIT + rent[self.z][self.b] - rent[self.z][self.a]
    }
}
#[derive(Clone, Debug, Default)]
pub struct Path(pub Vec<Leg>);
impl Path {
    fn push(&mut self, entry: relay::Path, birth: usize, reads: &[usize]) {
        let mut a = birth;
        let mut pending = reads;
        for leg in entry.legs {
            let b = leg.through.div_ceil(2);
            let stop = pending.partition_point(|&v| v < b);
            let w = stop + 1;
            pending = &pending[stop..];
            self.0.push(Leg {
                z: leg.tier,
                a,
                b,
                w,
            });
            a = b;
        }
        assert_eq!(a, *reads.last().unwrap());
        assert_eq!(pending.len(), 1);
    }
    fn fee(&self, rent: &[Vec<i64>]) -> i64 {
        self.0.iter().map(|x| x.fee(rent)).sum()
    }
    fn pair(plan: pairpath::Plan) -> Self {
        let mut out = vec![Leg {
            a: 0,
            b: 0,
            z: plan.actions[0].source,
            w: 0,
        }];
        let mut active = [usize::MAX; 32];
        active[out[0].z] = 0;
        for op in plan.actions {
            let i = active[op.source];
            out[i].b = op.time;
            out[i].w += 1;
            if op.last {
                active[op.source] = usize::MAX
            }
            if op.dest > 0 {
                assert_eq!(active[op.dest], usize::MAX);
                active[op.dest] = out.len();
                out.push(Leg {
                    a: op.time,
                    b: op.time,
                    z: op.dest,
                    w: 0,
                });
            }
        }
        assert!(active.iter().all(|&x| x == usize::MAX));
        Self(out)
    }
}

/// Changes are constant signed occupancy events sorted by tier and time.
#[derive(Clone, Hash, PartialEq, Eq, Debug)]
pub struct Row {
    pub group: usize,
    pub saving: i32,
    pub cells: Vec<(usize, usize, usize, i32)>,
}
impl Row {
    pub fn from(group: usize, baseline: &Path, variant: &Path) -> Self {
        let mut delta = BTreeMap::<(usize, usize), i32>::new();
        let mut saving = 0;
        for (chg, x) in [(-1, baseline), (1, variant)] {
            for &Leg { z, a, b, w } in &x.0 {
                *delta.entry((z, a)).or_default() += chg;
                *delta.entry((z, b)).or_default() -= chg;
                saving -= chg * (w * z) as i32;
            }
        }
        let mut prev = 0;
        let mut level = 0;
        let mut cells = vec![];
        for ((z, t), n) in delta {
            if n == 0 {
                continue;
            }
            if level != 0 {
                assert!(prev < t);
                cells.push((z, prev, t, level))
            }
            prev = t;
            level += n;
        }
        assert_eq!(level, 0);
        Self {
            group,
            saving,
            cells,
        }
    }
    pub fn slack(&self, rent: &[Vec<i64>]) -> i64 {
        let income = self
            .cells
            .iter()
            .map(|&(z, a, b, d)| d as i64 * (rent[z][b] - rent[z][a]))
            .sum::<i64>();
        income - self.saving as i64 * UNIT
    }
}
pub struct Instance {
    pub horizon: usize,
    pub k: usize,
    pub full: Vec<Vec<bool>>,
    pub score: usize,
    base: Vec<Path>,
    dots: Vec<Dot>,
    raw: Vec<Group>,
    consumers: Vec<Vec<usize>>,
    originals: BTreeMap<usize, Path>,
}
impl Instance {
    pub fn new(p: &Program, k: usize) -> Result<Self, String> {
        let score = p.verify()?;
        p.addresses()?;
        if !(1..=30).contains(&k) || p.tiers.iter().any(|&v| v > k + 1) {
            return Err("unsupported tiers".into());
        }
        let life = p.lives();
        let tags = p.tags()?;
        let owner = |v: usize| {
            if tags[v] >> 31 == 1 {
                tags[v] as usize & 511
            } else {
                512 + (tags[v] >> 16) as usize
            }
        };
        let mut time = vec![0];
        let mut skip = vec![];
        let mut now = 0;
        let mut events = vec![vec![]; 256];
        let mut consumers = vec![vec![]; life.len()];
        for (i, op) in p.ops.iter().enumerate() {
            let v = 512 + i;
            let transfer = op.code == Code::Copy && owner(v) >= 512;
            if !transfer {
                now += 2
            }
            skip.push(transfer);
            let t = now + usize::from(transfer);
            time.push(t);
            consumers[op.a].push(t);
            if op.code != Code::Copy {
                consumers[op.b].push(t);
                events[owner(v) - 512].push(Event {
                    time: t,
                    choices: vec![t],
                    product: op.code == Code::Mul,
                    paired: false,
                })
            }
        }
        let horizon = now + 1;
        time.push(horizon);
        let mut ids = vec![0; life.len()];
        let mut originals = BTreeMap::<usize, Path>::new();
        let mut base = vec![Path::default(); 768];
        let mut loads = vec![vec![0i32; horizon + 1]; k + 2];
        for (v, &(a, b, w)) in life.iter().enumerate() {
            if a >= b || w == 0 {
                return Err("dead value".into());
            }
            let z = p.tiers[v];
            let j = owner(v);
            let (a, b) = (time[a], time[b]);
            loads[z][a] += 1;
            loads[z][b] -= 1;
            let leg = Leg { z, a, b, w };
            base[j].0.push(leg);
            if j >= 512 {
                if w != 1 {
                    return Err("arithmetic must be single-use".into());
                }
                let o = &p.ops[v - 512];
                ids[v] = if o.code == Code::Copy { ids[o.a] } else { a };
                originals.entry(ids[v]).or_default().0.push(leg);
            }
        }
        let mut full = vec![vec![false; horizon]; k + 2];
        for z in 1..=k + 1 {
            let mut n = 0;
            let capacity = (2 * z - 1) as i32;
            for (t, &x) in loads[z].iter().take(horizon).enumerate() {
                n += x;
                if !(0..=capacity).contains(&n) {
                    return Err("infeasible baseline occupancy".into());
                }
                full[z][t] = n == capacity && z <= k;
            }
        }
        let mut raw = forest::groups_skipping(p, &skip)?;
        for g in &mut raw {
            for e in &mut g.events {
                e.time = time[e.time]
            }
        }
        let dots = events
            .into_iter()
            .map(|ev| Dot::spaced(ev, horizon, 2))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self {
            horizon,
            k,
            full,
            score,
            base,
            dots,
            raw,
            consumers,
            originals,
        })
    }
}
struct Context<'a> {
    cfg: &'a Args,
    money: &'a [Vec<i64>],
    linear: relay::Rents,
    pair: pairpath::Rents,
    many: Option<sutro_pack::unlimited::Rents>,
    free: Vec<i64>,
}
#[derive(Default)]
pub struct Test {
    pub rows: Vec<Row>,
    pub loss: i64,
    pub group: usize,
}
impl Test {
    fn consider(&mut self, old: &Path, new: &Path, threshold: i64, pricing: &Context) {
        let diff = old.fee(pricing.money) - new.fee(pricing.money);
        self.loss = self.loss.max(diff);
        if diff > threshold {
            let row = Row::from(self.group, old, new);
            assert_eq!(row.slack(pricing.money), -diff);
            self.rows.push(row)
        }
    }
}
impl Instance {
    fn inputs(&self, j: usize, limit: i64, ctx: &Context) -> Test {
        let mut out = Test {
            group: j,
            ..Default::default()
        };
        let base = &self.base[j];
        let group = &self.raw[j];
        let anchor = base.fee(ctx.money);
        let mut stats = Stats::default();
        if let Some(tree) = group.price(ctx.money, UNIT, anchor, &mut stats) {
            let test = Path(
                group
                    .decode(&tree)
                    .values
                    .into_iter()
                    .map(|(_, z, a, b, w)| Leg { z, a, b, w })
                    .collect(),
            );
            assert_eq!(test.fee(ctx.money), tree.fee);
            out.consider(base, &test, limit, ctx);
        }
        if ctx.cfg.raw {
            let mut change = Path::default();
            for (&v, leg) in group.members.iter().zip(&base.0) {
                let reads = &self.consumers[v];
                assert_eq!(reads.len(), leg.w);
                let path = ctx.linear.private(leg.a, reads);
                if path.fee < leg.fee(ctx.money) {
                    let mut alt = Path::default();
                    let expected = path.fee;
                    alt.push(path, leg.a, reads);
                    assert_eq!(alt.fee(ctx.money), expected);
                    if expected + limit < leg.fee(ctx.money) {
                        out.consider(&Path(vec![*leg]), &alt, limit, ctx);
                    }
                    change.0.extend_from_slice(&alt.0);
                } else {
                    change.0.push(*leg)
                }
            }
            out.consider(base, &change, limit, ctx);
        }
        if ctx.cfg.forks[j] || ctx.cfg.paths {
            let reads = group
                .events
                .iter()
                .filter(|e| !e.copy)
                .map(|e| e.time)
                .collect::<Vec<_>>();
            if let Some(any) = &ctx.many {
                let report = any.price(&reads, anchor, 1_000_000);
                assert!(!report.clipped, "Incomplete arbitrary transfer solve");
                let fee = report.cost;
                out.loss = out.loss.max(anchor - fee);
                if fee + limit < anchor {
                    let alt = Path::pair(pairpath::Plan {
                        fee,
                        actions: report.actions,
                    });
                    assert_eq!(fee, alt.fee(ctx.money));
                    out.consider(base, &alt, limit, ctx);
                }
            } else if ctx.cfg.forks[j] {
                let fee = ctx.pair.fee(&reads);
                out.loss = out.loss.max(anchor - fee);
                if fee + limit < anchor {
                    let plan = ctx.pair.price(&reads);
                    let alt = Path::pair(plan);
                    assert_eq!(fee, alt.fee(ctx.money));
                    out.consider(base, &alt, limit, ctx);
                }
            } else {
                let path = ctx.linear.private(0, &reads);
                let mut alt = Path::default();
                alt.push(path, 0, &reads);
                out.consider(base, &alt, limit, ctx);
            }
        }
        out
    }
    fn output(&self, j: usize, limit: i64, ctx: &Context) -> Test {
        let dot = &self.dots[j - 512];
        let base = &self.base[j];
        let mut out = Test {
            group: j,
            ..Default::default()
        };
        let paths = dot
            .intervals
            .iter()
            .map(|arc| ctx.linear.private(arc.from, &[arc.until]))
            .collect::<Vec<_>>();
        let fees = paths
            .iter()
            .map(|p| (p.fee, p.legs[0].tier))
            .collect::<Vec<_>>();
        let plan = dot.choose(&fees, &ctx.free);
        let gain = base.fee(ctx.money) - plan.price;
        out.loss = gain;
        assert!(gain >= 0);
        if gain <= limit {
            return out;
        }
        let mut change = Path::default();
        for &(iv, _) in &plan.intervals {
            let ori = &self.originals[&iv.owner];
            let path = &paths[dot.intervals.iter().position(|u| *u == iv).unwrap()];
            let mut alt = Path::default();
            alt.push(path.clone(), iv.from, &[iv.until]);
            if ori.0.last().unwrap().b == iv.until {
                out.consider(ori, &alt, limit, ctx)
            }
            change.0.extend_from_slice(&alt.0);
        }
        assert_eq!(plan.price, change.fee(ctx.money));
        out.consider(base, &change, limit, ctx);
        out
    }
    pub fn assess(&self, cfg: &Args, price: &[Vec<i64>], limits: &[f64]) -> Vec<Test> {
        let ctx = Context {
            cfg,
            money: price,
            linear: relay::Rents::new(price, UNIT),
            pair: pairpath::Rents::new(price, UNIT),
            many: cfg
                .many
                .then(|| sutro_pack::unlimited::Rents::new(price, UNIT)),
            free: vec![0; self.horizon + 1],
        };
        let solve = |id| {
            let mut chunk = vec![];
            for j in (id..768).step_by(cfg.jobs) {
                let stop = ((limits[j].max(0.) + EPS) * UNIT as f64) as i64;
                let mut report = if j < 512 {
                    self.inputs(j, stop, &ctx)
                } else {
                    self.output(j, stop, &ctx)
                };
                if cfg.legs {
                    // Price a single change in isolation, then keep the
                    // complete best tree as a separate inequality.
                    for &leg in &self.base[j].0 {
                        let best = (1..=self.k + 1)
                            .map(|z| Leg { z, ..leg })
                            .min_by_key(|v| v.fee(price))
                            .unwrap();
                        if best.fee(price) + stop < leg.fee(price) {
                            report.consider(&Path(vec![leg]), &Path(vec![best]), stop, &ctx);
                        }
                    }
                }
                chunk.push(report);
            }
            chunk
        };
        let mut samples = std::thread::scope(|s| {
            let workers = (0..cfg.jobs)
                .map(|id| s.spawn(move || solve(id)))
                .collect::<Vec<_>>();
            workers
                .into_iter()
                .flat_map(|w| w.join().unwrap())
                .collect::<Vec<_>>()
        });
        samples.sort_by_key(|r| r.group);
        samples
    }
}
