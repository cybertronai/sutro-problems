//! Coordinate an input and an output by separating their conflicts.
//! Solve both independently in the space left by exterior values.
//! Wherever they jointly need too many slots, either that input must
//! move or the output must leave it a slot. Try both restrictions
//! subject to a per-proposal branch budget.
use super::{
    backward::{Ban, Search, Work},
    calendar::{Index, Input},
    dot::{Case, Stats},
    reduction::Plan,
    N, TIERS,
};
use sutro16::Program;

struct Route {
    cost: u32,
    used: Vec<[u32; 2]>,
}
impl Route {
    fn new(q: Search, n: usize) -> Self {
        let mut used = vec![[0, 0]; n];
        let mut m = q.carrier;
        let mut ptr = q.from;
        for (i, u) in used.iter_mut().enumerate() {
            if m == 0 {
                break;
            }
            u[0] = m;
            if ptr != 0 && q.links[ptr as usize].time == i + 1 {
                let a = q.links[ptr as usize];
                u[1] = a.mid;
                m = a.after;
                ptr = a.tail;
            } else {
                u[1] = m
            }
        }
        assert_eq!((m, ptr), (0, 0));
        Self { cost: q.cost, used }
    }
}

struct Join<'a, 'b, 'c> {
    case: &'a Case<'b, 'c>,
    work: &'a mut Work,
    stats: &'a mut Stats,
    r: usize,
    input: Input,
    free: Vec<u32>,
    upper: u32,
    nodes: usize,
    max: usize,
    clipped: bool,
    raw_bans: Vec<Ban>,
    dot_bans: Vec<Ban>,
}

impl Join<'_, '_, '_> {
    // Compare the stock immediately before and after the inserted
    // transfers and reductions. Prefer contested cheap tiers near a
    // read of this input, especially the rescheduled product.
    fn clash(&self, sol: &Route, path: &Plan) -> Option<Ban> {
        let d = &self.case.calendar;
        let mut events = path.actions.iter().peekable();
        let mut count = [0u8; TIERS];
        let mut best = 0;
        let mut pick = None;
        let mut rd = 0;
        for i in d.first..*self.input.reads.last().unwrap() {
            while self.input.reads[rd] <= i {
                rd += 1
            }
            if events.peek().is_some_and(|x| x.time == i && x.x == 0) {
                count[events.next().unwrap().z] += 1
            }
            for side in 0..2 {
                if side == 1 {
                    while events.peek().is_some_and(|x| x.time == i) {
                        let x = events.next().unwrap();
                        count[x.x] -= 1;
                        count[x.y] -= 1;
                        count[x.z] += 1;
                    }
                }
                let mut mask = sol.used[i][side];
                while mask != 0 {
                    let z = mask.trailing_zeros() as usize;
                    mask &= mask - 1;
                    if count[z] == d.room[i][z] && count[z] > 0 {
                        let a = 400usize.saturating_sub((self.input.reads[rd] - i) * 12);
                        let b = 400usize.saturating_sub(i.abs_diff(self.case.shift.gap + 1) * 15);
                        let price = a + b + 64 - 2 * z + 32 * side;
                        if price > best {
                            best = price;
                            pick = Some(Ban {
                                i,
                                side,
                                bit: 1 << z,
                            })
                        }
                    }
                }
            }
        }
        pick
    }

    fn raw(&mut self, limit: u32) -> Option<Route> {
        self.work.plan(&self.input, &self.free, &self.raw_bans);
        self.stats.raw += 1;
        // A tight initial threshold keeps the first search small.
        // Widen it when needed, up to the exact residual budget.
        let bound = limit.min(self.input.cost + 14);
        let mut q = self.work.run::<true>(16, bound);
        if q.cost == bound && bound < limit {
            self.stats.raw += 1;
            q = self.work.run::<true>(16, limit)
        }
        (q.cost < limit).then(|| Route::new(q, self.free.len()))
    }

    fn dot(&mut self, limit: u32) -> Option<Plan> {
        let cfg = self.case.limits;
        let q = self
            .case
            .calendar
            .run::<true>(cfg.width, cfg.tiers, limit, &self.dot_bans);
        self.stats.note(&q);
        (q.cost < limit).then_some(q)
    }

    // Agreeing on the two sides of each gap can still conceal a
    // transient conflict. Emit the additions first, then solve the
    // input against every new gap to allow legal interleavings.
    fn physical(&mut self, path: &Plan) -> Result<Option<Program>, String> {
        let q = self.case.apply(path)?;
        let index = Index::new(&q, &[self.r])?;
        self.work.prepare(&index, self.r);
        let limit = self.upper - path.cost;
        self.stats.raw += 1;
        let y = self.work.run::<true>(16, limit);
        if y.cost == limit {
            self.stats.split += 1;
            return Ok(None);
        }
        let child = y.apply(self.r, &index, self.work, true)?;
        if child.score() + self.upper as usize
            != self.case.src.index.p.score() + (path.cost + y.cost) as usize
        {
            return Err("Joint charge disagrees with reconstruction".into());
        }
        Ok(Some(child))
    }

    fn expand(&mut self) -> bool {
        if self.nodes >= self.max {
            self.clipped = true;
            return false;
        }
        self.nodes += 1;
        true
    }
    fn visit(&mut self, sol: &Route, path: &Plan) -> Result<Option<Program>, String> {
        let Some(block) = self.clash(sol, path) else {
            return self.physical(path);
        };
        self.stats.conflicts += 1;
        if !self.expand() {
            return Ok(None);
        }
        self.dot_bans.push(block);
        if let Some(next) = self.dot(self.upper - sol.cost) {
            if let Some(p) = self.visit(sol, &next)? {
                return Ok(Some(p));
            }
        }
        self.dot_bans.pop();
        if !self.expand() {
            return Ok(None);
        }
        self.raw_bans.push(block);
        if let Some(next) = self.raw(self.upper - path.cost) {
            if let Some(p) = self.visit(&next, path)? {
                return Ok(Some(p));
            }
        }
        self.raw_bans.pop();
        Ok(None)
    }
}
pub(super) fn search(
    case: &Case,
    r: usize,
    work: &mut Work,
    stats: &mut Stats,
) -> Result<Option<Program>, String> {
    let shift = case.shift;
    let t = case.src.lives[shift.target].0;
    let p = case.src.index.p;
    let op = p.ops[shift.target - N];
    let raw = &case.src.index.inputs[r];
    let source = if case.src.name(op.a) == r { op.a } else { op.b };
    let upper = case.budget + raw.cost + p.tiers[r] as u32 - p.tiers[source] as u32;
    let mut reads = raw
        .reads
        .iter()
        .map(|&i| {
            if i == t {
                shift.gap + 1
            } else {
                i + usize::from(i > shift.gap)
            }
        })
        .collect::<Vec<_>>();
    reads.sort_unstable();
    let input = Input {
        reads,
        cost: raw.cost,
        intervals: vec![],
    };
    let free = case
        .calendar
        .room
        .iter()
        .map(|row| {
            let mut mask = 0;
            for (z, &n) in row.iter().enumerate().skip(1) {
                if n > 0 {
                    mask |= 1 << z
                }
            }
            mask
        })
        .collect();
    let mut model = Join {
        case,
        work,
        stats,
        r,
        input,
        free,
        upper,
        nodes: 0,
        max: case.limits.branches.unwrap(),
        clipped: false,
        raw_bans: vec![],
        dot_bans: vec![],
    };
    // Each of the 16 products and 15 reductions costs at least one.
    let Some(sol) = model.raw(upper.saturating_sub(31)) else {
        return Ok(None);
    };
    let Some(path) = model.dot(upper - sol.cost) else {
        return Ok(None);
    };
    model.stats.promising += 1;
    let result = model.visit(&sol, &path)?;
    model.stats.branches += model.nodes;
    model.stats.clipped += usize::from(model.clipped);
    Ok(result)
}
