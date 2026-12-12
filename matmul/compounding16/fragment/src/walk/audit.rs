//! Matched checks for an observed walk. No control updates the main path
//! or consumes its random draws. Control improvements are measured on
//! each state independently and never fed into later proposals.
use super::{apply, exchange, json, perturb, probe, Draw, Options, Plan, Program, Trace, Value};
use sutro16::sha256;

#[derive(Clone, Copy)]
pub(super) struct Step<'a> {
    pub proposal_draw: Draw,
    pub exchange_draw: Draw,
    pub probe_draw: Draw,
    pub kind: usize,
    pub number: usize,
    pub c: Options,
    pub plan: &'a Plan,
    pub count: usize,
}
#[derive(Default)]
struct Results {
    rounds: usize,
    asked: usize,
    tried: usize,
    hits: usize,
    best: usize,
}
impl Results {
    fn observe(
        &mut self,
        step: &Step<'_>,
        trace: &Trace<'_>,
        plan: &Plan,
        exchange: bool,
    ) -> Result<(), String> {
        let (patches, tried) = probe(trace, step.c, &mut step.probe_draw.clone(), plan)?;
        let score = if patches.is_empty() {
            trace.p.score()
        } else {
            let mut q = apply(trace.p, patches.iter().collect())?;
            if exchange && step.c.mask & super::FINAL_FLOW != 0 {
                sutro16::flow::improve(&mut q, 1, 31, 2)?;
            }
            q.verify()?
        };
        if self.rounds == 0 || score < self.best {
            self.best = score
        }
        self.rounds += 1;
        self.asked += plan.starts.len();
        self.tried += tried;
        self.hits += usize::from(!patches.is_empty() && score < trace.p.score());
        Ok(())
    }
    fn report(&self) -> Value {
        json!({"rounds":self.rounds,"asked":self.asked,"tried":self.tried,"improving_rounds":self.hits,
               "lowest":if self.rounds==0{None}else{Some(self.best)}})
    }
}
struct Arm {
    name: &'static str,
    mask: usize,
    flow: bool,
    p: Program,
    stats: Results,
    mutations: usize,
    exchanges: usize,
}
fn trace(p: &Program, c: Options) -> Result<Trace<'_>, String> {
    Ok(Trace::new(p)?
        .with_delay(c.delay)
        .with_forks(c.forks)
        .with_late_exports(c.late)
        .with_alias_slots(super::slots(c)))
}
impl Arm {
    fn observe(&mut self, s: &Step<'_>) -> Result<(), String> {
        if self.mask & (1 << s.kind) != 0 {
            let t = trace(&self.p, s.c)?;
            // Replay the same operator and operator-local seed. The new
            // graph can change which proposals are feasible.
            if let Some(q) = perturb(
                &t,
                s.c,
                &mut s.proposal_draw.clone(),
                s.kind,
                &mut Vec::new(),
            )? {
                self.mutations += usize::from(q != self.p);
                self.p = q;
            }
        }
        if self.flow {
            self.exchanges += exchange(&mut self.p, s.c, &mut s.exchange_draw.clone())?;
        }
        self.stats
            .observe(s, &trace(&self.p, s.c)?, s.plan, self.flow)
    }
}
pub(super) struct Audit {
    arms: Vec<Arm>,
    before: Results,
    uniform: Vec<Results>,
    last: Value,
}
impl Audit {
    pub fn new(p: &Program, n: usize) -> Self {
        let arms = [
            ("unchanged", 0, false),
            ("exchange_only", 0, true),
            ("fragments_only", 65535, false),
            ("single_with_exchange", 8, true),
            ("multi_with_exchange", 65527, true),
        ]
        .into_iter()
        .map(|(name, mask, flow)| Arm {
            name,
            mask,
            flow,
            p: p.clone(),
            stats: Results::default(),
            mutations: 0,
            exchanges: 0,
        })
        .collect();
        Self {
            arms,
            before: Results::default(),
            uniform: (0..n).map(|_| Results::default()).collect(),
            last: Value::Null,
        }
    }
    pub fn observe(&mut self, s: Step<'_>, t: &Trace<'_>, before: &Program) -> Result<(), String> {
        self.before
            .observe(&s, &trace(before, s.c)?, s.plan, false)?;
        for arm in &mut self.arms {
            arm.observe(&s)?
        }
        for (i, stat) in self.uniform.iter_mut().enumerate() {
            // Sample without replacement from feasible extraction starts.
            // Match the number of main-arm probes at this step.
            let mut rng =
                Draw(s.c.cfg.seed ^ (s.number as u64).rotate_left(31) ^ (i as u64).rotate_left(15));
            let mut plan = s.plan.clone();
            plan.starts.clear();
            let mut starts = (0..=t.mul.len() - plan.width).collect::<Vec<_>>();
            while plan.starts.len() < s.count && !starts.is_empty() {
                let j = starts.swap_remove(rng.number(starts.len()));
                if t.extract_with(j, j + plan.width, plan.cfg.mode).is_some() {
                    plan.starts.push(j)
                }
            }
            plan.starts.sort_unstable();
            stat.observe(&s, t, &plan, true)?;
        }
        self.last = json!({"step":s.number,"operator":s.kind,"width":s.plan.width,
            "before_exchange":sha256(&before.emit()?),"before_repair":sha256(&t.p.emit()?),
            "requested":s.plan.starts.len(),"tried":s.count});
        Ok(())
    }
    pub fn report(self) -> Value {
        let mut out = json!({"without_last_exchange":self.before.report(),
            "uniform":self.uniform.iter().map(Results::report).collect::<Vec<_>>(),
            "last":self.last});
        for a in self.arms {
            out[a.name] = a.stats.report();
            out[a.name]["mutations"] = json!(a.mutations);
            out[a.name]["exchanges"] = json!(a.exchanges);
        }
        out
    }
}
