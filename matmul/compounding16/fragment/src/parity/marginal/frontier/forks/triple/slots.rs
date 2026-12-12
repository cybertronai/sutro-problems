//! Use one or more physical slots from a third tier and a single
//! slot from a fourth tier in addition to tiers 1 and 2. A colored
//! exterior value keeps its class at every boundary. Uncolored
//! values and exterior colors not selected keep their original price.
use super::{restore, Assignment, Solver, Trace};
use sutro16::Program;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Slots {
    /// The two extra tiers, both greater than 2, in increasing order.
    pub tiers: [usize; 2],
    /// Within-tier, zero-based indices.
    pub start: [usize; 2],
    /// Number of consecutive slots selected on the first extra tier.
    pub width: usize,
}
impl Default for Slots {
    fn default() -> Self {
        Self {
            tiers: [3, 4],
            start: [0, 0],
            width: 1,
        }
    }
}
struct Projection {
    virtuals: [usize; 2],
    slots: Slots,
    p: Program,
}
impl Projection {
    fn new(t: &Trace<'_>, slots: Slots) -> Result<Self, String> {
        let [a, b] = slots.tiers;
        let [i, j] = slots.start;
        if a < 3
            || b <= a
            || b >= crate::T
            || !(1..=3).contains(&slots.width)
            || i > 2 * a - 1 - slots.width
            || j >= 2 * b - 1
        {
            return Err("invalid exterior slots".into());
        }
        let mut p = t.p.clone();
        let mut available = (3..crate::T)
            .rev()
            .filter(|v| !p.tiers.contains(v) && !slots.tiers.contains(v));
        let high = available.next().ok_or("no spare tier label")?;
        let low = available.next().ok_or("no spare tier label")?;
        let addresses = p.addresses()?;
        let from = (a - 1).pow(2) + 1 + i;
        let to = (b - 1).pow(2) + 1 + j;
        for (z, address) in p.tiers.iter_mut().zip(addresses) {
            if (from..from + slots.width).contains(&address) {
                *z = low;
            }
            if address == to {
                *z = high;
            }
        }
        Ok(Self {
            virtuals: [low, high],
            slots,
            p,
        })
    }
    fn engine(&self) -> Solver {
        let [a, b] = self.slots.tiers;
        let [x, y] = self.virtuals;
        Solver::setup([1, 2, x, y], [1, 2, a, b], [1, 3, self.slots.width, 1])
    }
}

/// Keep every value at its nominal tier except those on tiers 1, 2
/// or the specified physical addresses. Rebuild all copies internal
/// to the selected pool and verify the resulting true tier assignment.
pub fn assign(t: &Trace<'_>, slots: Slots, forks: bool) -> Result<Assignment, String> {
    let project = Projection::new(t, slots)?;
    let view = Trace::new(&project.p)?;
    restore(&mut project.engine(), &view, forks, t.p.score())
}
use super::super::super::{
    bindings, pools, replay, sources, Counts, Hit, Options, Patch, Prices, N, START,
};
use super::compose;
use serde_json::json;
use sutro16::flow;

impl Projection {
    /// Record the physical slots already occupied on each incoming cut.
    fn cuts(&self, t: &Trace<'_>) -> Vec<Vec<usize>> {
        let mut cuts = vec![vec![]; t.p.ops.len() + 1];
        for (v, &(s, e, _)) in t.live.iter().enumerate() {
            if self.slots.tiers.contains(&t.p.tiers[v]) {
                for cut in &mut cuts[s..e] {
                    cut.push(v);
                }
            }
        }
        cuts
    }
    fn paint(&self, t: &Trace<'_>, enter: &[usize], patch: &mut Patch) -> Result<bool, String> {
        let (remap, exits) = bindings(t, patch)?;
        let n = patch.ops.len() + 1;
        let mut last = vec![0; patch.ops.len()];
        let mut old = enter
            .iter()
            .map(|&v| if t.live[v].1 > patch.hi { n } else { 0 })
            .collect::<Vec<_>>();
        let source = |x: usize| {
            if (N + patch.lo..N + patch.hi).contains(&x) {
                remap[x - (N + patch.lo)]
            } else {
                x
            }
        };
        for (i, (op, _)) in patch.ops.iter().enumerate() {
            for v in sources(*op).map(source) {
                if v >= START {
                    if v - START >= i {
                        return Err("undefined slot operand".into());
                    }
                    last[v - START] = i + 1;
                } else if let Some(j) = enter.iter().position(|&x| x == v) {
                    old[j] = old[j].max(i + 1);
                }
            }
        }
        for (&price, &color) in self.slots.tiers.iter().zip(&self.virtuals) {
            let mut active = vec![0usize; n];
            let mut reserved = vec![0usize; n];
            let mut free = vec![0; n];
            let mut cover = |a: usize, b: usize, fixed: bool| {
                for j in a..b {
                    active[j] += 1;
                    reserved[j] += usize::from(fixed);
                }
            };
            for (&v, &end) in enter.iter().zip(&old) {
                if t.p.tiers[v] == price {
                    cover(0, end, self.p.tiers[v] == color);
                }
            }
            for (i, (_, z)) in patch.ops.iter_mut().enumerate() {
                if *z != price {
                    continue;
                }
                let at = i + 1;
                if exits[i] != usize::MAX {
                    *z = self.p.tiers[exits[i]];
                    cover(at, n, *z == color);
                } else {
                    if last[i] <= at {
                        return Err("empty exterior lifetime".into());
                    }
                    cover(at, last[i], false);
                    free[at] = last[i];
                }
            }
            if !colorable(&active, &reserved, &free, 2 * price - 1, |i| {
                patch.ops[i - 1].1 = color
            }) {
                return Ok(false);
            }
        }
        let current = t.p.ops[patch.lo..patch.hi]
            .iter()
            .flat_map(|&op| sources(op))
            .map(|x| self.p.tiers[x] as i32)
            .sum::<i32>();
        let trial = patch
            .ops
            .iter()
            .flat_map(|&(op, _)| sources(op))
            .map(source)
            .map(|x| {
                if x < START {
                    self.p.tiers[x]
                } else {
                    patch.ops[x - START].1
                }
            })
            .sum::<usize>();
        patch.gain = current - trial as i32;
        Ok(true)
    }
}

/// One free physical address, with some intervals already reserved.
/// Cover every cut where the ordinary tier has no spare capacity.
/// A secondary objective maximizes the number of optional intervals
/// exposed to the allocation solver.
fn colorable(
    active: &[usize],
    reserved: &[usize],
    free: &[usize],
    capacity: usize,
    mut select: impl FnMut(usize),
) -> bool {
    let n = active.len();
    let mut need = vec![0usize; n + 1];
    let mut absent = vec![0usize; n + 1];
    for i in 0..n {
        if active[i] > capacity || reserved[i] > 1 {
            return false;
        }
        need[i + 1] = need[i] + usize::from(active[i] == capacity && reserved[i] == 0);
        absent[i + 1] = absent[i] + reserved[i];
    }
    let mut score = vec![(0usize, 0usize); n + 1];
    let mut via = vec![0usize; n + 1];
    for (i, &e) in free.iter().enumerate() {
        if score[i + 1] < score[i] {
            score[i + 1] = score[i];
            via[i + 1] = 0;
        }
        if e != 0 && absent[i] == absent[e] {
            let s = (score[i].0 + need[e] - need[i], score[i].1 + 1);
            if s > score[e] {
                score[e] = s;
                via[e] = i;
            }
        }
    }
    if score[n].0 != need[n] {
        return false;
    }
    let mut at = n;
    while at != 0 {
        if via[at] != 0 {
            at = via[at];
            select(at);
        } else {
            at -= 1;
        }
    }
    true
}

impl Prices {
    /// Use tier 1/2 proposals while allowing one physical address on
    /// each of two exterior tiers to participate in the joint copy solve.
    /// Each compatible window retains one feasible assignment of private
    /// exterior lifetimes to these two classes.
    pub fn frontier_slots(
        &self,
        t: &Trace<'_>,
        c: Options,
        starts: &[usize],
        ties: bool,
        bases: usize,
        slots: Slots,
    ) -> Result<(Option<Hit>, Counts), String> {
        if self.tier != [1, 2] || slots.width != 1 {
            return Err(
                "frontier_slots needs tier 1/2 proposals and one slot on each extra tier".into(),
            );
        }
        let projection = Projection::new(t, slots)?;
        let view = Trace::new(&projection.p)?;
        let slots_by_cut = projection.cuts(t);
        let mut starts = starts.to_vec();
        starts.sort_unstable();
        starts.dedup();
        let (patches, positions, stats) = pools::candidates(self, t, c, &starts, bases)?;
        let mut work = Counts {
            anchors: starts.len(),
            alternatives: patches.len(),
            work: stats,
            ..Default::default()
        };
        let mut colored = vec![];
        let mut index = vec![];
        for (i, patch) in patches.iter().enumerate() {
            let mut q = patch.clone();
            if projection.paint(t, &slots_by_cut[q.lo], &mut q)? {
                colored.push(q);
                index.push(i);
            }
        }
        let mut engine = projection.engine();
        let candidates = colored.iter().collect::<Vec<_>>();
        let (plan, rejected) = compose::select_using(&mut engine, &view, &candidates, c.cfg.seed)?;
        work.visits = plan.visits;
        work.cost = plan.cost;
        work.retained = plan.edits.len();
        work.rank_changes = plan
            .edits
            .iter()
            .filter(|&&id| positions[index[id]][1] > 0)
            .count();
        let mut q = replay::assemble_verified_graph(
            &projection.p,
            plan.edits.iter().map(|&id| &colored[id]).collect(),
        )?;
        let switched = flow::pooled::assign(&mut q, 1, 2, c.cfg.seed, c.mask & 3)?;
        let mut physical = q.clone();
        for z in &mut physical.tiers {
            if let Some(j) = projection.virtuals.iter().position(|v| v == z) {
                *z = slots.tiers[j];
            }
        }
        let bill = physical.verify()?;
        physical.addresses()?;
        let restored = restore(&mut engine, &Trace::new(&q)?, true, bill)?;
        let summary = restored.json();
        let mut q = restored.program;
        if plan.cost != q.score() {
            return Err(format!(
                "slot assignment differs {} vs {}",
                plan.cost,
                q.score()
            ));
        }
        if c.mask & 12 != 0 {
            self.assign(&mut q, c)?;
            if q.verify()? > plan.cost {
                return Err("slot reader reassignment increased cost".into());
            }
        }
        if q == *t.p || q.score() + usize::from(!ties) > t.p.score() {
            return Ok((None, work));
        }
        let selected = plan
            .edits
            .iter()
            .map(|&k| {
                let i = index[k];
                let [at, rank, kind] = positions[i];
                let p = &patches[i];
                (at, rank, p.lo, p.hi, p.gain, kind)
            })
            .collect::<Vec<_>>();
        let details = json!({"windows":selected,"pair":self.tier,"extra":slots.tiers,"start":slots.start,
            "fixed_cost":bill,"switched":switched,"score":q.score(),"forks":summary,
            "incompatible":rejected,"uncolored":patches.len()-colored.len()});
        Ok((
            Some(Hit {
                program: q,
                details,
                isolated: vec![],
            }),
            work,
        ))
    }
}

use super::order;
/// Search bounded displacements while reserving the requested slots
/// for the carrier solver at every cut.
pub fn reorder(t: &Trace<'_>, slots: Slots, c: order::Options) -> Result<order::Outcome, String> {
    reorder_with(t, slots, c, order::Flexibility::default())
}
/// Also choose interchangeable arithmetic inputs from all selected slots.
pub fn reorder_terms(
    t: &Trace<'_>,
    slots: Slots,
    c: order::Options,
) -> Result<order::Outcome, String> {
    reorder_with(
        t,
        slots,
        c,
        order::Flexibility {
            terms: true,
            ..Default::default()
        },
    )
}
/// Also exchange same-output arithmetic operands on nonoverlapping
/// pairs of consumers up to gap old instructions apart.
pub fn reorder_exchanges(
    t: &Trace<'_>,
    slots: Slots,
    c: order::Options,
    gap: usize,
) -> Result<order::Outcome, String> {
    reorder_with(
        t,
        slots,
        c,
        order::Flexibility {
            terms: true,
            term_swaps: gap,
            ..Default::default()
        },
    )
}
pub fn reorder_with(
    t: &Trace<'_>,
    slots: Slots,
    c: order::Options,
    terms: order::Flexibility,
) -> Result<order::Outcome, String> {
    reorder_bands(t, slots, c, terms, &[[c.lo, c.hi]])
}
pub fn reorder_bands(
    t: &Trace<'_>,
    slots: Slots,
    c: order::Options,
    terms: order::Flexibility,
    bands: &[[usize; 2]],
) -> Result<order::Outcome, String> {
    reorder_linked(t, slots, c, terms, bands, order::jumps::Links::default())
}
/// Also admit explicit or generated sparse placements.
pub fn reorder_linked(
    t: &Trace<'_>,
    slots: Slots,
    c: order::Options,
    terms: order::Flexibility,
    bands: &[[usize; 2]],
    links: order::jumps::Links<'_>,
) -> Result<order::Outcome, String> {
    let project = Projection::new(t, slots)?;
    let mut reserve = [0i8; crate::T];
    reserve[slots.tiers[0]] = slots.width as i8;
    reserve[slots.tiers[1]] = 1;
    order::run(
        &Trace::new(&project.p)?,
        &mut project.engine(),
        reserve,
        (c, bands, links),
        terms,
        t.p.score(),
        |m, v, bill| restore(m, v, true, bill),
    )
}
