//! Reassign product, input and partial-sum labels together on a fixed
//! sequence of instruction and tier slots. The SAT model tracks counts
//! by label. The witness builder realizes them as particular SSA values.
mod formula;
mod partition;
pub mod prices;
mod witness;

use formula::{Cnf, Lit, Solution, Stock, F, T};
use partition::Bins;
pub use partition::{draw, Partition};
use serde_json::{json, Value};
use sutro16::{Code, Program};

const N: usize = 512;
const NONE: usize = usize::MAX;
const TIERS: usize = 32;

#[derive(Clone, Copy, Debug, Default)]
pub struct Limits {
    /// Total increase allowed across reads whose cost rises. Savings must
    /// cover these charges, even in neutral mode.
    pub debt: usize,
    /// Accept equality and preserve copy slots during SAT search.
    pub neutral: bool,
    /// Control that fixes the raw input assignments and the product labels.
    pub fixed: bool,
}

pub struct Trial {
    pub child: Option<Program>,
    pub report: Value,
}

/// Solve one partition. Every satisfying assignment is checked against
/// the clauses, reconstructed and verified before the child is returned.
pub fn solve(p: &Program, mask: Partition, opt: Limits, seconds: u32) -> Result<Trial, String> {
    if opt.debt > 16 || !(1..=86400).contains(&seconds) {
        return Err("Choose --debt 0..16 and --seconds 1..86400".into());
    }
    let model = Model::new(p, mask, opt)?;
    let mut report =
        json!({"variables":model.f.n,"clauses":model.f.clauses.len(),"discounts":model.targets});
    let mut child = None;
    report["state"] = match model.f.solve(seconds)? {
        Solution::Unsat => json!("unsat"),
        Solution::Timeout => json!("timeout"),
        Solution::Sat(solution) => {
            let (q, details) = model.emit(&solution)?;
            if q.score() + usize::from(!opt.neutral) > p.score() {
                return Err("Witness cost disagrees with the SAT objective".into());
            }
            report["child"] = details;
            child = Some(q);
            json!("sat")
        }
    };
    Ok(Trial { child, report })
}

struct Model<'a> {
    p: &'a Program,
    bins: Bins,
    names: Vec<usize>,
    vars: Vec<Vec<Lit>>,
    retire: Vec<Vec<Lit>>,
    f: Cnf,
    targets: usize,
}
impl<'a> Model<'a> {
    fn new(p: &'a Program, mask: Partition, opt: Limits) -> Result<Self, String> {
        let Limits {
            debt,
            neutral,
            fixed,
        } = opt;
        let drop = !neutral;
        if p.tiers.iter().any(|&z| !(1..TIERS).contains(&z)) {
            return Err("Label search supports tiers 1 through 31".into());
        }
        let tags = p.tags()?;
        let lives = p.lives();
        if lives.iter().any(|&(_, _, w)| w == 0) {
            return Err("Remove unused values before label search".into());
        }
        if p.ops.iter().filter(|op| op.code == Code::Mul).count() != 4096 {
            return Err("Expected all 4,096 product slots".into());
        }
        let bins = Bins::new(mask);
        let mut names = vec![];
        let mut vars = vec![vec![]; p.tiers.len()];
        let mut retire = vars.clone();
        // A class must use each name once on the input list, the
        // multiplication slots, or the final output list, as appropriate.
        let mut groups = vec![vec![]; bins.members.len()];
        let mut slots = vec![Stock::default(); bins.members.len() * TIERS];
        let mut f = Cnf::new();
        let mut ledger = Ledger {
            debt,
            ..Default::default()
        };
        for (i, &tag) in tags.iter().enumerate() {
            let op = (i >= N).then(|| p.ops[i - N]);
            let mul = op.is_some_and(|o| o.code == Code::Mul);
            let id = Bins::index(tag, mul);
            names.push(id);
            if !bins.selected(id) {
                continue;
            }
            let input = id < N;
            let blank = drop && input && i >= N;
            let v = f.color(bins.list(id).len(), blank);
            if mul || i < N {
                groups[bins.class[id]].push(i)
            }
            if fixed && (mul || i < N) || i < N && bins.fixed[i] {
                f.clause([v[bins.color[id]]])
            }
            if let Some(op) = op {
                for x in [op.a, op.b]
                    .into_iter()
                    .take(if op.code == Code::Copy { 1 } else { 2 })
                {
                    let name = Bins::point(names[x], 2);
                    if !bins.selected(name) {
                        continue;
                    }
                    let z = p.tiers[x];
                    let g = bins.class[name];
                    if name < N {
                        let now = i - N + 1;
                        let all = &mut slots[g * TIERS..g * TIERS + TIERS];
                        let v = bins.project(id, &v, name / 256, &mut f);
                        let m = v.len() - 1;
                        ledger.charge(&mut f, all, &v, z);
                        if lives[x].1 == now {
                            // A retirement preserves the tier and class, but can free
                            // a different alias than the read at this instruction.
                            let who = f.color(m, drop);
                            all[z].pop(&who, &mut f);
                            retire[x] = who;
                        }
                    } else {
                        // Partial sums each have exactly one consumer. The consuming
                        // instruction picks a matching label in the original tier.
                        slots[TIERS * g + z].pop(&v, &mut f);
                    }
                }
            }
            let out = Bins::point(id, 2);
            if bins.selected(out) {
                let dest = bins.project(id, &v, 2, &mut f);
                slots[TIERS * bins.class[out] + p.tiers[i]].push(&dest, &mut f)
            }
            vars[i] = v;
        }
        for (d, &v) in p.outputs.iter().enumerate() {
            let out = N + d;
            if !bins.selected(out) {
                continue;
            }
            let g = bins.class[out];
            let slot = f.color(bins.list(out).len(), false);
            groups[g].push(vars.len());
            slots[TIERS * g + p.tiers[v]].pop(&slot, &mut f);
            vars.push(slot);
        }
        assert!(slots.iter().all(|b| b.0.is_empty()));
        for (i, g) in groups.iter().enumerate() {
            if !g.is_empty() && g.len() != bins.members[i].len() {
                return Err("Inconsistent class size".into());
            }
            f.distinct(&vars, g)
        }
        mask.anchor(&mut f, &bins, &vars);
        let targets = ledger.gains.len();
        ledger.constrain(&mut f, neutral);
        Ok(Self {
            p,
            bins,
            names,
            vars,
            retire,
            f,
            targets,
        })
    }
}

#[derive(Default)]
struct Ledger {
    debt: usize,
    gains: Vec<Lit>,
    losses: Vec<Lit>,
}
impl Ledger {
    /// An asserted threshold means the chosen input can be served at
    /// a tier <= t. A vacancy in a removed copy slot costs zero.
    /// Each true threshold below the old cost z is a one-unit saving.
    /// Each false one at or above z costs one. The final threshold is
    /// mandatory. No more than debt+1 savings on one read are needed.
    fn charge(&mut self, f: &mut Cnf, all: &[Stock], v: &[Lit], z: usize) {
        let Self {
            debt,
            gains,
            losses,
        } = self;
        let debt = *debt;
        let m = v.len() - 1;
        let start = z.saturating_sub(debt + 1);
        let end = (z + debt).min(31);
        let mut thresholds = vec![F; m];
        let mut last = F;
        for (t, tier) in all.iter().enumerate().take(end + 1) {
            if t != 0 {
                for (j, lit) in thresholds.iter_mut().enumerate() {
                    *lit = f.or(*lit, tier.first(j));
                }
            }
            if t < start {
                continue;
            }
            let up = if t == end {
                T
            } else if thresholds.iter().all(|&y| y == F) {
                v[m]
            } else {
                f.var()
            };
            if up != v[m] || up == T {
                for j in 0..m {
                    f.clause([-up, -v[j], thresholds[j]])
                }
            }
            if last != F && last != up {
                f.clause([-last, up])
            }
            if t < z {
                if up != F {
                    gains.push(up)
                }
            } else if up != T {
                losses.push(-up)
            }
            last = up;
        }
    }
    fn constrain(self, f: &mut Cnf, neutral: bool) {
        let Self {
            debt,
            mut gains,
            losses,
        } = self;
        // Require at least one saving. For each d paid units require
        // d+1 savings, up to d=debt. There is no counter entry for
        // debt+2, so any d>debt makes the formula infeasible.
        if neutral {
            gains.push(T)
        }
        let profits = f.counts(&gains, debt + 1);
        let costs = f.counts(&losses, debt + 1);
        f.clause([profits.first().copied().unwrap_or(F)]);
        for (j, &lit) in costs.iter().enumerate() {
            f.clause([-lit, profits.get(j + 1).copied().unwrap_or(F)])
        }
    }
}

#[cfg(test)]
mod tests;
