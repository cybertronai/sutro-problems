//! Move two whole product-and-add chains through a single new raw alias.
//! A third chain may occupy the vacancy of the earlier product. Keep all
//! other operations in their existing relative order.
use super::{balance, colour::Pool, N, W, Z};
use sutro16::{Code, Op, Program};

pub struct Index<'a> {
    pub p: &'a Program,
    pub tags: Vec<u32>,
    pub lives: Vec<(usize, usize, usize)>,
    pub free: Vec<[i8; Z]>,
    pub rank: Vec<usize>,
}
impl<'a> Index<'a> {
    pub fn new(p: &'a Program) -> Result<Self, String> {
        let tags = p.tags()?;
        let lives = p.lives();
        let mut free = vec![[0i8; Z]; p.ops.len() + 2];
        for (z, x) in free[0].iter_mut().enumerate().skip(1) {
            *x = (2 * z - 1) as i8;
        }
        for (i, &(a, b, w)) in lives.iter().enumerate() {
            let z = p.tiers[i];
            if z >= Z || w == 0 {
                return Err("unexpected parent allocation".into());
            }
            free[a][z] -= 1;
            free[b][z] += 1;
        }
        let mut rank = vec![0; p.ops.len() + 1];
        for i in 1..=p.ops.len() {
            rank[i] = rank[i - 1] + usize::from(p.ops[i - 1].code == Code::Mul);
            let before = free[i - 1];
            for (dst, d) in free[i].iter_mut().zip(before) {
                *dst += d;
            }
        }
        if free.iter().flatten().any(|&v| v < 0) {
            return Err("overfull parent allocation".into());
        }
        Ok(Self {
            p,
            tags,
            lives,
            free,
            rank,
        })
    }
    pub fn chain(&self, start: usize, before: usize) -> Chain {
        let mut out = Chain {
            ids: [start; 4],
            len: 1,
        };
        while out.len < out.ids.len() {
            let (_, end, w) = self.lives[N + out.ids[out.len - 1]];
            if w != 1
                || end > before
                || end > self.p.ops.len()
                || self.p.ops[end - 1].code != Code::Add
            {
                break;
            }
            out.ids[out.len] = end - 1;
            out.len += 1;
        }
        out
    }
}
#[derive(Clone, Copy, Debug)]
pub struct Chain {
    pub ids: [usize; 4],
    pub len: usize,
}
impl Chain {
    pub fn slice(&self) -> &[usize] {
        &self.ids[..self.len]
    }
    pub fn head(self) -> usize {
        self.ids[0]
    }
    pub fn last(self) -> usize {
        self.ids[self.len - 1]
    }
    pub fn prefix(self, n: usize) -> Self {
        Self { len: n, ..self }
    }
}
#[derive(Clone, Copy, Debug)]
pub struct Plan {
    pub left: Chain,
    pub right: Chain,
    pub extra: Option<Chain>,
    /// A second crossing row uses `extra` as its first chain.
    pub double: Option<(usize, Chain, bool)>,
    pub source: usize,
    /// A retirement switch only moves chains and preserves the raw tree.
    pub plain: bool,
    /// Associate (older + product) + later as older + (product + later).
    pub rotate: bool,
    pub closed: bool,
    /// Number of early uses redirected from a later raw copy.
    pub split: usize,
    pub gap: usize,
    pub invert: bool,
    pub offset: i32,
}
impl Plan {
    pub fn copies(self) -> usize {
        usize::from(!self.plain) + usize::from(self.double.is_some())
    }
    pub fn key(self) -> Vec<i64> {
        let mut key = vec![
            self.left.head() as i64,
            self.right.head() as i64,
            self.source as i64,
            self.gap as i64,
            self.left.len as i64,
            self.right.len as i64,
            self.extra.map_or(-1, |x| x.head() as i64),
            self.extra.map_or(0, |x| x.len as i64),
            self.offset as i64,
        ];
        if let Some((source, right, forward)) = self.double {
            key.extend([
                source as i64,
                right.head() as i64,
                right.len as i64,
                forward as i64,
            ]);
        }
        key
    }
}
#[derive(Clone, Debug)]
pub struct Patch {
    pub plan: Plan,
    pub lo: usize,
    pub hi: usize,
    pub order: Vec<usize>,
    pub ops: Vec<Op>,
    pub tiers: Vec<usize>,
    pub saving: i32,
    pub remote: i32,
    pub balanced: Vec<(usize, usize)>,
    pub flips: Vec<(usize, usize)>,
}

fn step(p: &Program, plan: Plan, i: usize, hi: usize) -> Op {
    if plan.rotate {
        let first = plan.left.head();
        let second = plan.right.head();
        if i == first {
            let u = p.ops[first];
            let v = p.ops[second];
            let operand = if u.a == plan.source { u.b } else { u.a };
            let latest = if v.a == N + first { v.b } else { v.a };
            return Op {
                code: Code::Add,
                a: latest,
                b: operand,
            };
        }
        if i == second {
            return Op {
                code: Code::Add,
                a: N + first,
                b: plan.source,
            };
        }
    }
    if plan.plain {
        return p.ops[i];
    }
    if i >= hi {
        let source = if i == hi {
            plan.source
        } else {
            plan.double.unwrap().0
        };
        return Op {
            code: Code::Copy,
            a: source,
            b: source,
        };
    }
    let mut op = p.ops[i];
    let redirect = if i == plan.left.head() || i == plan.right.head() {
        Some((plan.source, N + hi))
    } else {
        plan.double
            .filter(|(_, row, _)| i == row.head() || i == plan.extra.unwrap().head())
            .map(|(src, _, _)| (src, N + hi + 1))
    };
    if let Some((src, copy)) = redirect {
        if op.a == src {
            op.a = copy;
        } else {
            debug_assert_eq!(op.b, src);
            op.b = copy;
        }
    }
    op
}
impl Patch {
    pub(super) fn draft(&self, p: &Program) -> Program {
        let mut ids = (0..p.tiers.len())
            .map(|x| {
                if x >= N + self.hi {
                    x - self.hi + self.lo + self.order.len()
                } else {
                    x
                }
            })
            .collect::<Vec<_>>();
        let mut q = Program {
            ops: p.ops[..self.lo].to_vec(),
            tiers: p.tiers[..N + self.lo].to_vec(),
            outputs: vec![],
        };
        // The reverse k-pair sweep can introduce one temporary before each
        // of the 32 paired products. Other bridge methods use at most two.
        let mut copies = [usize::MAX; 32];
        for ((&i, &z), &mut_op) in self.order.iter().zip(&self.tiers).zip(&self.ops) {
            let mut op = mut_op;
            let map = |v: usize| {
                if v >= N + self.hi {
                    copies[v - N - self.hi]
                } else {
                    ids[v]
                }
            };
            op.a = map(op.a);
            op.b = map(op.b);
            if i >= self.hi {
                copies[i - self.hi] = q.tiers.len();
            } else {
                ids[N + i] = q.tiers.len();
            }
            q.ops.push(op);
            q.tiers.push(z);
        }
        for op in &p.ops[self.hi..] {
            q.ops.push(Op {
                code: op.code,
                a: ids[op.a],
                b: ids[op.b],
            });
        }
        q.tiers.extend_from_slice(&p.tiers[N + self.hi..]);
        q.outputs = p.outputs.iter().map(|&v| ids[v]).collect();
        for &(v, z) in &self.flips {
            if v < N + self.lo || v >= N + self.hi {
                q.tiers[ids[v]] = z;
            }
        }
        for &(v, z) in &self.balanced {
            q.tiers[v] = z;
        }
        q
    }
    pub fn apply(&self, p: &Program) -> Result<Program, String> {
        let q = self.draft(p);
        if q.verify()? as i32 + self.saving != p.score() as i32 {
            return Err("bridge charge mismatch".into());
        }
        q.addresses()?;
        Ok(q)
    }
}
pub struct Engine {
    pub endpoint: super::endpoint::Search,
    pub costed: bool,
    loan: balance::Options,
    pub prices: Vec<super::pricing::Prices>,
    local: Vec<super::pricing::Local>,
    pub slacks: [usize; 4],
    pub feedback: [usize; 3],
    pub chase: [usize; 4],
    pub counts: balance::Counts,
    pub bank: super::bank::Bank,
    slots: Pool,
    tiers: Vec<usize>,
    flips: Vec<(usize, usize)>,
    gain: i32,
    last: Vec<(usize, usize)>,
    epoch: usize,
    pub ordered: usize,
    pub nodes: usize,
}
impl Engine {
    pub fn new(p: &Program, loan: balance::Options) -> Self {
        Self {
            loan,
            costed: false,
            endpoint: Default::default(),
            prices: loan.fields(p),
            local: if loan.pool && loan.tighten > 0 {
                loan.pairs()
                    .map(|(z, w)| super::pricing::Local::new(p, z, w, loan.tighten - 1))
                    .collect()
            } else {
                vec![]
            },
            slacks: [0; 4],
            feedback: [0; 3],
            chase: [0; 4],
            counts: balance::Counts::default(),
            bank: super::bank::Bank::default(),
            slots: Pool::default(),
            tiers: p.tiers.clone(),
            flips: vec![],
            gain: 0,
            last: vec![(0, 0); p.tiers.len() + 2],
            epoch: 0,
            ordered: 0,
            nodes: 0,
        }
    }
    /// If this layout is an exact local tie, its cut excludes all competing
    /// layouts below a one-read improvement. Preserve the tie while testing
    /// alternatives using a second bounded sequence of separating prices.
    fn chase_layout(
        &mut self,
        t: &Index<'_>,
        q: &mut Patch,
        weights: Option<&[usize]>,
        nodes: usize,
        original: i32,
        mut fields: Vec<super::pricing::Layer>,
    ) -> i32 {
        if fields.len() != self.prices.len() {
            return 0;
        }
        self.chase[0] += 1;
        let mut menu = super::colour::Menu::new(
            &self.slots,
            q,
            &self.prices,
            original - 1,
            1,
            self.loan.debt,
        );
        let mut alternative = q.clone();
        let mut bound = 0;
        for n in 0..self.loan.chase {
            menu.impose(&alternative, &fields, bound - 1);
            let nominal = self.slots.nominal();
            let start = self.slots.nodes;
            let found = menu.next(&mut self.slots, nodes);
            self.nodes += self.slots.nodes - start;
            if !found {
                break;
            }
            self.chase[1] += 1;
            alternative.saving += nominal - self.slots.nominal();
            alternative
                .tiers
                .copy_from_slice(&self.slots.tiers[..q.order.len()]);
            bound = self.priced_bound(t, &alternative, weights);
            fields.clear();
            for (prices, local) in self.prices.iter().zip(&self.local) {
                let capture = (n + 1 < self.loan.chase).then_some(&mut fields);
                if let Some(price) = local.penalty(prices, t, &alternative, capture) {
                    bound -= price;
                }
            }
            assert!(
                menu.slack(&alternative.tiers) >= bound - 1,
                "invalid strict interior cut"
            );
            if bound > 0 {
                self.chase[2] += 1;
                *q = alternative;
                return bound;
            }
            if fields.len() != self.prices.len() {
                break;
            }
        }
        self.slots.tiers[..q.order.len()].copy_from_slice(&q.tiers);
        0
    }
    fn defer(&mut self, t: &Index<'_>, q: Patch) -> Option<Patch> {
        if self.loan.chase > 0 && q.remote > 0 {
            self.chase[3] += 1;
            let mut candidate = q.clone();
            if self.restore_exact(t, &mut candidate, 1).is_some() {
                return Some(candidate);
            }
        }
        self.bank.insert(t.p, q);
        None
    }
    fn tighten(
        &mut self,
        t: &Index<'_>,
        q: &mut Patch,
        weights: Option<&[usize]>,
        target: i32,
        nodes: usize,
    ) -> i32 {
        let mut bound = self.priced_bound(t, q, weights);
        if self.local.is_empty() || bound < target {
            return bound;
        }
        let chase = self.loan.chase > 0 && target == 0 && self.bank.deferred();
        self.slacks[0] += 1;
        let mut menu: Option<super::colour::Menu> = None;
        let mut fields = Vec::<super::pricing::Layer>::new();
        for n in 0..=self.loan.feedback {
            fields.clear();
            let original = bound;
            for (prices, local) in self.prices.iter().zip(&self.local) {
                let capture = (chase || self.loan.feedback > n).then_some(&mut fields);
                if let Some(price) = local.penalty(prices, t, q, capture) {
                    self.slacks[1] += 1;
                    self.slacks[2] += price as usize;
                    bound -= price;
                    if bound < target && self.loan.feedback == 0 {
                        break;
                    }
                }
            }
            if let Some(prior) = &menu {
                assert!(
                    prior.slack(&q.tiers) >= bound - target,
                    "invalid interior cut"
                );
            }
            if bound >= target {
                if n > 0 {
                    self.feedback[2] += 1;
                }
                if chase && bound == 0 {
                    return self.chase_layout(t, q, weights, nodes, original, fields);
                }
                break;
            }
            if self.loan.feedback == n || fields.len() != self.prices.len() {
                break;
            }
            let current = menu.get_or_insert_with(|| {
                super::colour::Menu::new(
                    &self.slots,
                    q,
                    &self.prices,
                    original - target,
                    target,
                    self.loan.debt,
                )
            });
            current.impose(q, &fields, bound - target);
            self.feedback[0] += 1;
            let nominal = self.slots.nominal();
            let before = self.slots.nodes;
            let found = current.next(&mut self.slots, nodes);
            self.nodes += self.slots.nodes - before;
            if !found {
                break;
            }
            self.feedback[1] += 1;
            q.saving += nominal - self.slots.nominal();
            q.tiers.copy_from_slice(&self.slots.tiers[..q.order.len()]);
            bound = self.priced_bound(t, q, weights);
        }
        if bound < target {
            self.slacks[3] += 1;
        }
        bound
    }
    fn priced_bound(&self, t: &Index<'_>, q: &Patch, weights: Option<&[usize]>) -> i32 {
        let mut bound = q.saving;
        for r in &self.prices {
            let b = if let Some(v) = weights {
                r.replacement(t, q, &self.last, v)
            } else {
                r.bound(t, q, &self.last)
            };
            bound += b - q.saving;
        }
        bound
    }
    /// Every internal variable is a candidate for one of the merged
    /// cheap tiers. Prices on disjoint tier pairs add exactly. Exterior
    /// reservations enter the dual without creating a local interval.
    fn costed_layout(
        &mut self,
        q: &Patch,
        budget: i32,
        adjusted: i32,
        nodes: usize,
    ) -> Option<i32> {
        let len = q.order.len();
        if self.prices.len() == 1 && self.loan.feedback == 0 {
            self.slots
                .price(self.loan.tier, &self.prices[0], q.lo, q.hi, len);
            self.slots.cap = (self.loan.debt > 0).then_some(budget);
            self.slots.solve(len, nodes, adjusted)?;
        } else {
            let fees = self
                .loan
                .pairs()
                .zip(&self.prices)
                .map(|((z, _), r)| (z, r))
                .collect::<Vec<_>>();
            let rules = super::colour::Bounds {
                region: (q.lo, q.hi, len),
                nominal: if self.loan.debt > 0 { budget } else { i32::MAX },
                priced: adjusted,
                nodes,
                limit: 1,
            };
            let layout = self.slots.variations(rules, &fees).pop()?;
            self.slots.tiers[..len].copy_from_slice(&layout);
        }
        Some(budget - self.slots.nominal())
    }
    pub fn activate(&mut self, p: &Program, offer: Option<&super::remote::Route>) {
        for &(v, _) in &self.flips {
            self.tiers[v] = p.tiers[v];
        }
        self.flips.clear();
        self.gain = 0;
        if let Some(offer) = offer {
            self.gain = offer.gain;
            for &(v, z) in &offer.flips {
                self.tiers[v] = z;
                self.flips.push((v, z));
            }
        }
    }
    /// A complete local replacement may delete B aliases and introduce
    /// a shared A copy in their place. Count all operand reads explicitly
    /// because the replacement has a different number of instructions.
    pub fn splice(
        &mut self,
        t: &Index<'_>,
        plan: Plan,
        target: i32,
        nodes: usize,
        region: (usize, usize, &[usize]),
        graph: &[Op],
    ) -> Option<Patch> {
        let (lo, hi, order) = region;
        let len = order.len();
        let limit = hi + plan.copies();
        if limit - lo > W || len > W || len == 0 {
            return None;
        }
        let mut seen = 0u64;
        for &i in order {
            if i < lo || i >= limit || seen >> (i - lo) & 1 != 0 {
                return None;
            }
            let edge = graph[i];
            for v in [edge.a, edge.b] {
                if v >= N + lo && (v >= N + limit || seen >> (v - N - lo) & 1 == 0) {
                    return None;
                }
            }
            seen |= 1u64 << (i - lo);
        }
        self.ordered += 1;
        self.epoch += 1;
        self.slots.begin(&t.free[lo]);
        let floor = if self.bank.enabled() && target == 1 {
            0
        } else {
            target
        };
        let aim = if self.loan.pool {
            -(self.loan.debt as i32)
        } else {
            floor
        };
        let mut budget = -aim;
        let mut weight = [0usize; W];
        for op in &t.p.ops[lo..hi] {
            budget += t.p.tiers[op.a] as i32;
            if op.code != Code::Copy {
                budget += t.p.tiers[op.b] as i32;
            }
        }
        for (pos, &i) in order.iter().enumerate().rev() {
            let v = N + i;
            if i >= hi || t.lives[v].1 <= hi {
                if self.last[v].0 != self.epoch || weight[i - lo] == 0 {
                    return None;
                }
                self.slots.request(pos, self.last[v].1, weight[i - lo]);
            } else {
                self.slots.reserve(t.p.tiers[v], pos);
            }
            let op = graph[i];
            for id in [op.a, op.b]
                .into_iter()
                .take(if op.code == Code::Copy { 1 } else { 2 })
            {
                if self.last[id].0 != self.epoch {
                    self.last[id] = (self.epoch, pos);
                    if id < N + lo && t.lives[id].1 <= hi {
                        self.slots.release(t.p.tiers[id], pos);
                    }
                }
                if id < N + lo || id < N + hi && t.lives[id].1 > hi {
                    budget -= t.p.tiers[id] as i32;
                } else {
                    weight[id - N - lo] += 1;
                }
            }
        }
        if self.endpoint.cfg.tries.is_some() && (plan.split >= 64 || plan.plain && plan.split > 0) {
            let patch = Patch {
                plan,
                lo,
                hi,
                order: order.to_vec(),
                ops: order.iter().map(|&i| graph[i]).collect(),
                tiers: self.slots.tiers[..len].to_vec(),
                saving: 0,
                remote: 0,
                flips: vec![],
                balanced: vec![],
            };
            let before = self.endpoint.nodes;
            let result = self.endpoint.evaluate(
                t,
                patch,
                super::endpoint::Trial {
                    pool: &self.slots,
                    weights: &weight,
                    last: &self.last,
                    budget: budget + aim,
                    nodes,
                },
            );
            self.nodes += self.endpoint.nodes - before;
            return result.filter(|q| q.saving >= target);
        }
        if self.loan.pool {
            for (z, w) in self.loan.pairs() {
                self.slots.combine(z, w)
            }
        }
        let slack = if self.costed {
            let test = Patch {
                plan,
                lo,
                hi,
                order: order.to_vec(),
                ops: order.iter().map(|&i| graph[i]).collect(),
                tiers: self.slots.tiers[..len].to_vec(),
                saving: 0,
                remote: 0,
                flips: vec![],
                balanced: vec![],
            };
            let adjusted = budget + aim - floor + self.priced_bound(t, &test, Some(&weight));
            self.costed_layout(&test, budget, adjusted, nodes)
        } else {
            self.slots.solve(len, nodes, budget)
        };
        self.nodes += self.slots.nodes;
        let mut q = Patch {
            plan,
            lo,
            hi,
            order: order.to_vec(),
            ops: order.iter().map(|&i| graph[i]).collect(),
            tiers: self.slots.tiers[..len].to_vec(),
            saving: aim + slack?,
            remote: 0,
            flips: vec![],
            balanced: vec![],
        };
        if self.loan.debt > 0 || self.costed {
            let bound = self.tighten(t, &mut q, Some(&weight), floor, nodes);
            if bound < floor {
                self.counts.screened += 1;
                return None;
            }
            q.remote = bound;
        }
        if self.bank.deferred() {
            return self.defer(t, q);
        }
        if self.loan.pool {
            self.restore_exact(t, &mut q, floor)?;
        }
        if q.saving < target {
            self.bank.insert(t.p, q);
            return None;
        }
        Some(q)
    }
    fn restore_exact(&mut self, t: &Index<'_>, q: &mut Patch, floor: i32) -> Option<()> {
        if self.counts.candidates >= self.loan.limit {
            return None;
        }
        self.counts.candidates += 1;
        self.counts.probes += 1;
        let mut p = q.draft(t.p);
        let before = p.tiers.clone();
        for ((z, w), r) in self.loan.pairs().zip(&self.prices) {
            if self.loan.reflow > 0 {
                r.recover(&mut p, &[q], 0, 0, false).ok()?;
            } else {
                super::assign::assign(&mut p, z, w, 0, 0).ok()?;
            }
        }
        q.saving = t.p.score() as i32 - p.score() as i32;
        if q.saving < floor {
            return None;
        }
        self.counts.repaired += 1;
        q.balanced = p
            .tiers
            .iter()
            .enumerate()
            .filter_map(|(i, &z)| (before[i] != z).then_some((i, z)))
            .collect();
        Some(())
    }
    pub fn try_plan(
        &mut self,
        t: &Index<'_>,
        plan: Plan,
        target: i32,
        nodes: usize,
    ) -> Option<Patch> {
        let Plan {
            left,
            right,
            extra,
            double,
            plain,
            rotate: _,
            closed: _,
            split: _,
            source: _,
            gap,
            invert,
            offset,
        } = plan;
        let secondary =
            if double.is_some() { gap } else { left.head() }.checked_add_signed(offset as isize)?;
        let second = double.map(|(_, row, _)| row);
        let copies = plan.copies();
        let lo = extra
            .map_or(left.head(), |s| s.head())
            .min(left.head())
            .min(right.head())
            .min(second.map_or(gap, |x| x.head()))
            .min(gap)
            .min(secondary);
        let hi = (left.last() + 1)
            .max(right.last() + 1)
            .max(second.map_or(gap, |x| x.last() + 1))
            .max(extra.map_or(gap, |x| x.last() + 1))
            .max(gap)
            .max(secondary);
        if hi > t.p.ops.len() || hi - lo + copies > W {
            return None;
        }
        let mut skip = 0u64;
        for x in [Some(left), Some(right), extra, second]
            .into_iter()
            .flatten()
        {
            for &i in x.slice() {
                if !(lo..hi).contains(&i) || skip >> (i - lo) & 1 != 0 {
                    return None;
                }
                skip |= 1u64 << (i - lo);
            }
        }
        let mut order = [0usize; W];
        let mut len = 0;
        let mut emit = |ids: &[usize]| {
            order[len..len + ids.len()].copy_from_slice(ids);
            len += ids.len();
        };
        for i in lo..=hi {
            if i == secondary {
                if let Some(extra) = extra {
                    if let Some((_, row, forward)) = double {
                        emit(&[hi + 1]);
                        let (a, b) = if forward { (extra, row) } else { (row, extra) };
                        emit(a.slice());
                        emit(b.slice());
                    } else {
                        emit(extra.slice());
                    }
                }
            }
            if i == gap {
                if !plain {
                    emit(&[hi]);
                } // synthetic copy
                let (a, b) = if invert { (left, right) } else { (right, left) };
                emit(a.slice());
                emit(b.slice());
            }
            if i < hi && skip >> (i - lo) & 1 == 0 {
                emit(&[i]);
            }
        }
        debug_assert_eq!(len, hi - lo + copies);
        self.schedule(t, plan, target, nodes, lo, &order[..len])
    }
    pub fn schedule(
        &mut self,
        t: &Index<'_>,
        plan: Plan,
        target: i32,
        nodes: usize,
        lo: usize,
        order: &[usize],
    ) -> Option<Patch> {
        self.schedule_graph(t, plan, target, nodes, (lo, order), &[])
    }
    /// Rewrites may swap inputs and regroup sums while preserving the
    /// read counts of all existing variables except plan.source.
    pub fn schedule_graph(
        &mut self,
        t: &Index<'_>,
        plan: Plan,
        target: i32,
        nodes: usize,
        region: (usize, &[usize]),
        graph: &[Op],
    ) -> Option<Patch> {
        let Plan {
            source,
            plain,
            double,
            ..
        } = plan;
        let (lo, order) = region;
        let len = order.len();
        let delta = plan.split.max(1);
        if len > W || len <= plan.copies() {
            return None;
        }
        let hi = lo + len - plan.copies();
        if hi > t.p.ops.len() {
            return None;
        }
        let instruction = |i: usize| {
            if graph.is_empty() {
                step(t.p, plan, i, hi)
            } else {
                graph[i]
            }
        };
        let mut seen = 0u64;
        for &i in &order[..len] {
            if i < lo || i >= lo + len || seen >> (i - lo) & 1 != 0 {
                return None;
            }
            let op = instruction(i);
            for v in [op.a, op.b] {
                if v >= N + lo && (v >= N + lo + len || seen >> (v - N - lo) & 1 == 0) {
                    return None;
                }
            }
            seen |= 1u64 << (i - lo);
        }
        self.ordered += 1;
        self.epoch += 1;
        // All local plans contain the complete contracted window. Match
        // its exterior by adjusting only the changed residents at the
        // initial cut. Later births and last reads are applied below.
        let mut free = t.free[lo];
        for &(v, z) in &self.flips {
            let (a, b, _) = t.lives[v];
            if a <= lo && lo < b {
                free[t.p.tiers[v]] += 1;
                free[z] -= 1;
            }
        }
        if self.loan.tier > 0 && !self.loan.pool {
            free[self.loan.tier] += 1;
        }
        self.slots.begin(&free);
        let floor = target;
        let target = if target == 1 && self.bank.enabled() {
            0
        } else {
            target
        };
        let aim = target - self.loan.debt as i32;
        let mut budget = self.gain - aim;
        for v in [(!plain).then_some(source), double.map(|d| d.0)]
            .into_iter()
            .flatten()
        {
            if v < lo + N || t.lives[v].1 > hi {
                budget += (self.tiers[v] * delta) as i32;
            }
        }
        for (pos, &i) in order[..len].iter().enumerate().rev() {
            let id = N + i;
            if i >= hi || t.lives[id].1 <= hi {
                let (epoch, end) = self.last[id];
                debug_assert_eq!(epoch, self.epoch);
                let w = if i >= hi {
                    1 + delta
                } else {
                    let weight = t.lives[id].2;
                    budget += (weight * self.tiers[id]) as i32;
                    weight
                        - delta
                            * usize::from(
                                !plain && source == id || double.is_some_and(|d| d.0 == id),
                            )
                };
                self.slots.request(pos, end, w);
            } else {
                self.slots.reserve(self.tiers[id], pos);
            }
            let op = instruction(i);
            for v in [op.a, op.b] {
                if self.last[v].0 != self.epoch {
                    self.last[v] = (self.epoch, pos);
                    if v < lo + N && t.lives[v].1 <= hi {
                        self.slots.release(self.tiers[v], pos);
                    }
                }
            }
        }
        if self.loan.pool {
            for (z, w) in self.loan.pairs() {
                self.slots.combine(z, w)
            }
        }
        let slack = if self.costed {
            let test = Patch {
                plan,
                lo,
                hi,
                order: order.to_vec(),
                ops: order.iter().copied().map(instruction).collect(),
                tiers: self.slots.tiers[..len].to_vec(),
                saving: 0,
                remote: 0,
                flips: vec![],
                balanced: vec![],
            };
            let adjusted = budget + aim - target + self.priced_bound(t, &test, None);
            self.costed_layout(&test, budget, adjusted, nodes)
        } else {
            self.slots.solve(len, nodes, budget)
        };
        self.nodes += self.slots.nodes;
        let saving = aim + slack?;
        let mut patch = Patch {
            plan,
            lo,
            hi,
            order: order[..len].to_vec(),
            ops: order.iter().copied().map(instruction).collect(),
            tiers: self.slots.tiers[..len].to_vec(),
            saving,
            remote: self.gain,
            flips: self.flips.clone(),
            balanced: vec![],
        };
        if !self.prices.is_empty() {
            let bound = self.tighten(t, &mut patch, None, target, nodes);
            if bound < target {
                self.counts.screened += 1;
                return None;
            }
            if self.bank.deferred() {
                patch.remote = bound;
                return self.defer(t, patch);
            }
        }
        if self.loan.exact
            || self.loan.debt > 0
            || self.costed
            || self.loan.reflow > 0 && self.loan.pool
        {
            self.restore_exact(t, &mut patch, target)?;
        } else if self.loan.pool || self.loan.tier > 0 && self.slots.reached(self.loan.tier, len) {
            let repair = balance::restore(
                &patch.draft(t.p),
                self.loan,
                &mut self.counts,
                saving - target,
            )?;
            patch.saving -= repair.price;
            patch.balanced = repair.moves;
        }
        if patch.saving < floor {
            self.bank.insert(t.p, patch);
            return None;
        }
        Some(patch)
    }
}
