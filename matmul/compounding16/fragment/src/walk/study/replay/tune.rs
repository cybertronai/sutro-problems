//! Matched counterfactuals for cut prices and local reassignment.
//! Keep every accepted frame's three random streams, including its
//! original starts and tier pair. Probe the winning product interval
//! without feeding these extra answers back into the trajectory.
use super::*;
use crate::parity::marginal;

fn draw(t: &Trace<'_>, c: Options, f: &Frame) -> Result<margin::Batch, String> {
    let mut r = f.proposal;
    let (width, _, cfg) = setup(c, &mut r);
    margin::Batch::draw(t, c, cfg, width, &mut r)
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Change {
    Single,
    Padding,
    Price,
    Borrow,
    Physical,
    Extra,
    Raw,
    Frozen,
    Nominal,
    Anchor(usize),
    Except(usize),
}
impl Change {
    fn name(self) -> &'static str {
        match self {
            Self::Single => "shortlist",
            Self::Padding => "padding",
            Self::Price => "cut weights",
            Self::Borrow => "borrowing",
            Self::Physical => "weights and borrowing",
            Self::Extra => "extra cost",
            Self::Raw => "raw reassignment",
            Self::Frozen => "raw and sum reassignment",
            Self::Nominal => "shortlist, weights and borrowing",
            Self::Anchor(_) => "one shortlist",
            Self::Except(_) => "all shortlists except one",
        }
    }
    fn apply(self, o: &mut marginal::Options) {
        match self {
            Self::Single => o.completions = 1,
            Self::Padding => o.radius = 0,
            Self::Price => o.scale = 0,
            Self::Borrow => o.slack = 0,
            Self::Physical | Self::Nominal => {
                o.scale = 0;
                o.slack = 0;
                if self == Self::Nominal {
                    o.completions = 1
                }
            }
            Self::Extra => o.cfg.extra = 0,
            Self::Raw => {
                if o.mask & 8 != 0 {
                    o.mask = (o.mask & 3) | 4
                }
            }
            Self::Frozen => o.mask &= 3,
            Self::Anchor(_) | Self::Except(_) => {}
        }
    }
    pub(super) fn run(
        self,
        t: &Trace<'_>,
        c: Options,
        f: &Frame,
    ) -> Result<Option<Program>, String> {
        let mut batch = draw(t, c, f)?;
        self.apply(&mut batch.settings);
        let o = batch.settings;
        let proposal = batch
            .prices
            .batch_with(t, o, &batch.starts, batch.gap, true, |at| {
                let mut item = o;
                if self == Self::Anchor(at) || matches!(self,Self::Except(i) if i!=at) {
                    item.completions = 1
                }
                batch.prices.propose(t, at, item)
            })?;
        Ok(proposal.0.map(|h| h.program))
    }
}

#[derive(Clone, Copy)]
struct Target {
    a: usize,
    b: usize,
    cfg: Config,
    aliases: Option<usize>,
}
impl Target {
    fn new(f: &Frame, c: Options) -> Result<Option<Self>, String> {
        let Some(&(lo, hi, _)) = f.gains.first() else {
            return Ok(None);
        };
        let t = configured(&f.priced, c)?;
        let a = t.mul.partition_point(|p| p.at < lo);
        let b = t.mul.partition_point(|p| p.at < hi);
        Ok((a < b).then_some(Self {
            a,
            b,
            aliases: None,
            cfg: Config {
                extra: -1,
                ..f.plan.cfg
            },
        }))
    }
}
pub(super) struct Trial<'a> {
    target: Option<Target>,
    changed: Option<usize>,
    first: Value,
    checks: &'a mut Checks,
}
impl Trial<'_> {
    pub(super) fn change(&mut self, f: &Frame, next: &Program) {
        if *next != f.edited {
            self.changed.get_or_insert(f.round);
        }
    }
    pub(super) fn observe(
        &mut self,
        step: usize,
        phase: &str,
        p: &Program,
        c: Options,
    ) -> Result<(), String> {
        let Some(Target { a, b, cfg, aliases }) = self.target else {
            return Ok(());
        };
        let mut t = configured(p, c)?;
        if let Some(k) = aliases {
            t = t.with_alias_slots(k);
        }
        let Some(f) = t.extract_with(a, b, cfg.mode) else {
            return Ok(());
        };
        let (Some(e), stats) = solve(&f, cfg)? else {
            return Ok(());
        };
        let q = apply(p, vec![&e])?;
        self.first = json!({"step":step,"phase":phase,"region":[e.lo,e.hi],"products":[a,b],
            "limited":stats.limited,"gain":e.gain,"score":q.score(),
            "before":retain(self.checks,p.clone())?,"child":retain(self.checks,q)?});
        self.target = None;
        Ok(())
    }
}

fn describe(f: &Frame, c: Options, target: Option<Target>) -> Result<Value, String> {
    let t = configured(&f.before, c)?;
    let mut batch = draw(&t, c, f)?;
    let o = batch.settings;
    let mut changes = vec![];
    let traced=batch.prices.batch_with(&t,o,&batch.starts,batch.gap,true,|at|{
        let (mut choices,s)=batch.prices.alternatives(&t,at,o)?;
        if choices.is_empty(){return Ok((None,s))}
        let chosen=batch.prices.choice(&t,&choices,o.radius);
        if chosen!=0{
            let local=|i:usize|batch.prices.local_gain(&t,&choices[i],o.radius);
            changes.push(json!({"at":at,"choice":chosen,"count":choices.len(),
                "nominal":[choices[0].gain,choices[chosen].gain],"local":[local(0),local(chosen)]}));
        }
        Ok((Some(choices.swap_remove(chosen)),s))
    })?;
    let (Some(hit), stats) = traced else {
        return Err("missing priced replay".into());
    };
    if hit.program != f.edited {
        return Err(format!("priced proposal diverged at {}", f.round));
    }
    let mut starts = vec![];
    let mut overlaps = vec![];
    for group in hit.details.as_array().ok_or("missing priced groups")? {
        for at in group["starts"].as_array().ok_or("missing group starts")? {
            let at = at.as_u64().ok_or("invalid start")? as usize;
            starts.push(at);
            if target.is_some_and(|v| at < v.b && at + o.width > v.a) {
                overlaps.push(at)
            }
        }
    }
    for row in &mut changes {
        let at = row["at"].as_u64().unwrap() as usize;
        row["retained"] = json!(starts.contains(&at));
    }
    Change::Single.apply(&mut batch.settings);
    let alternative = batch
        .run(&t)?
        .0
        .map_or_else(|| f.before.clone(), |h| h.program);
    Ok(
        json!({"step":f.round,"pair":batch.prices.tier,"width":o.width,"seed":o.cfg.seed,"mask":o.mask,
        "beam":o.cfg.width,"radius":o.radius,"completions":o.completions,"slack":o.slack,"gap":batch.gap,
        "scale":o.scale,"extra":o.cfg.extra,"starts":starts,"overlaps":overlaps,"choices":changes,
        "anchors":stats.anchors,"installed":stats.installed,"retained":stats.retained,
        "single_changed":alternative!=f.edited,
        "edited":sha256(&f.edited.emit()?),"single":sha256(&alternative.emit()?)}),
    )
}

impl Study {
    /// Compare matched mutations and follow-ups at a specific product
    /// window. The probe has its own search parameters. It reports the
    /// first improvement without affecting the state of the main walk.
    pub fn probe_window(
        &mut self,
        c: Options,
        depth: usize,
        [a, b]: [usize; 2],
        cfg: Config,
        aliases: usize,
    ) -> Result<(), String> {
        if !(1..=4).contains(&depth)
            || self.frames.is_empty()
            || a >= b
            || b > 4096
            || b - a > 32
            || aliases > 15
        {
            return Err("invalid matched window probe".into());
        }
        let target = Some(Target {
            a,
            b,
            cfg: Config { extra: -1, ..cfg },
            aliases: Some(aliases),
        });
        let arms = if depth == 1 {
            vec![("none", Omit::None)]
        } else {
            omissions(&self.frames, c, depth)
        };
        let mut rows = vec![];
        for (name, omit) in arms {
            let mut trial = Trial {
                target,
                changed: None,
                first: Value::Null,
                checks: &mut self.controls,
            };
            let (q, mut row) = run(&self.frames, c, omit, Some(&mut trial))?;
            if omit == Omit::None && q != self.program {
                return Err("probe baseline diverged".into());
            }
            row["omitted"] = json!(name);
            if let Omit::Mutation(i) | Omit::FollowUp(i) = omit {
                row["step"] = json!(i);
            }
            row["changed"] = json!(trial.changed);
            row["first"] = trial.first;
            row["score"] = json!(q.verify()?);
            row["child"] = json!(retain(&mut self.controls, q)?);
            rows.push(row);
        }
        self.report["probe_study"] =
            json!({"products":[a,b],"seed":cfg.seed,"beam":cfg.width,"slots":aliases,"arms":rows});
        Ok(())
    }

    /// Probe all price mutations together, then optionally disable
    /// individual proposals or completion lists (level 2), or individual
    /// cut weights, borrowing, padding and reranked starts (level 3).
    /// The level controls
    /// reporting only. No walk's regular samples are replaced by probes.
    pub fn price_study(&mut self, c: Options, level: usize) -> Result<(), String> {
        if !(1..=3).contains(&level) {
            return Err("expected price-study level 1 to 3".into());
        }
        let Some(last) = self.frames.last() else {
            return Err("missing walk frames".into());
        };
        let target = Target::new(last, c)?;
        let mut arms = vec![
            ("none", Omit::None),
            ("all price mutations", Omit::Marginal),
        ];
        use Change::*;
        for change in [
            Single, Padding, Price, Borrow, Physical, Extra, Raw, Frozen, Nominal,
        ] {
            arms.push((change.name(), Omit::Tune(change, 0)));
        }
        let mut proposals = vec![];
        for f in self.frames.iter().filter(|f| f.kind == 17) {
            let description = describe(f, c, target)?;
            if level >= 2 {
                arms.push(("one price mutation", Omit::Mutation(f.round)));
                arms.push((Single.name(), Omit::Tune(Single, f.round)));
            }
            if level >= 3 {
                for change in [Price, Borrow, Padding] {
                    arms.push((change.name(), Omit::Tune(change, f.round)));
                }
                for row in description["choices"].as_array().unwrap() {
                    let at = row["at"].as_u64().unwrap() as usize;
                    for change in [Anchor(at), Except(at)] {
                        arms.push((change.name(), Omit::Tune(change, f.round)));
                    }
                }
            }
            proposals.push(description);
        }
        let mut rows = vec![];
        for (name, omit) in arms {
            let mut trial = Trial {
                target,
                changed: None,
                first: Value::Null,
                checks: &mut self.controls,
            };
            let (q, mut row) = run(&self.frames, c, omit, Some(&mut trial))?;
            if omit == Omit::None && q != self.program {
                return Err("price baseline diverged".into());
            }
            row["omitted"] = json!(name);
            if let Omit::Mutation(i) | Omit::Tune(_, i) = omit {
                if i != 0 {
                    row["step"] = json!(i)
                }
            }
            if let Omit::Tune(Anchor(at) | Except(at), _) = omit {
                row["at"] = json!(at);
            }
            row["first"] = trial.first;
            row["changed"] = json!(trial.changed);
            row["score"] = json!(q.verify()?);
            row["child"] = json!(retain(&mut self.controls, q)?);
            rows.push(row)
        }
        self.report["price_study"] = json!({"proposals":proposals,"arms":rows});
        Ok(())
    }
}
