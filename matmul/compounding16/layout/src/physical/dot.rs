//! Retime one product and rebuild its entire output. One input can
//! optionally receive a fresh transfer tree, including every other
//! demand for that input. Products of other outputs retain their slots.
use super::{
    backward::Work,
    calendar::Index,
    joint,
    reduction::{Calendar, Plan},
    ResultSet, N, TIERS,
};
use serde_json::{json, Value};
use sutro16::{sha256, Code, Op, Program};

#[derive(Clone, Copy, Debug)]
pub struct Limits {
    pub first: usize,
    pub last: usize,
    pub width: usize,
    pub tiers: usize,
    pub radius: usize,
    pub switch: Option<usize>,
    pub branches: Option<usize>,
    pub product: Option<usize>,
    pub input: Option<usize>,
    pub gap: Option<usize>,
}
impl Default for Limits {
    fn default() -> Self {
        Self {
            first: 0,
            last: 255,
            width: 4,
            tiers: 8,
            radius: 0,
            switch: None,
            branches: None,
            product: None,
            input: None,
            gap: None,
        }
    }
}

pub(super) struct Source<'a> {
    pub index: Index<'a>,
    pub lives: Vec<(usize, usize, usize)>,
    aliases: Vec<Vec<usize>>,
    pub uses: Vec<Vec<usize>>,
    pub groups: Vec<Vec<usize>>,
}
impl<'a> Source<'a> {
    pub fn new(p: &'a Program) -> Result<Self, String> {
        let index = Index::new(p, &[])?;
        let lives = p.lives();
        let mut aliases = vec![vec![]; N];
        let mut uses = vec![vec![]; index.tags.len()];
        let mut groups = vec![vec![]; 256];
        for (i, &tag) in index.tags.iter().enumerate() {
            if tag >> 31 != 0 {
                aliases[tag as usize & 511].push(i)
            } else if lives[i].2 == 1 {
                groups[(tag >> 16) as usize].push(i)
            } else {
                return Err("Expected single-use partial sums".into());
            }
        }
        for (i, op) in p.ops.iter().enumerate() {
            uses[op.a].push(i + 1);
            if op.code != Code::Copy {
                uses[op.b].push(i + 1)
            }
        }
        Ok(Self {
            index,
            lives,
            aliases,
            uses,
            groups,
        })
    }
    pub fn name(&self, v: usize) -> usize {
        self.index.tags[v] as usize & 511
    }
    // Last remaining access after removing the old product demand at t.
    fn prior(&self, r: usize, t: usize) -> usize {
        let (a, b, _) = self.lives[r];
        if b != t {
            return b;
        }
        let u = &self.uses[r];
        if u.len() > 1 {
            u[u.len() - 2]
        } else {
            a
        }
    }
    pub fn choices(&self, r: usize, s: usize, switch: Option<usize>) -> Vec<usize> {
        let p = self.index.p;
        self.aliases[self.name(r)]
            .iter()
            .copied()
            .filter(|&v| {
                self.lives[v].0 <= s
                    && (r == v
                        || self.lives[r].2 > 1
                            && switch.is_some_and(|d| p.tiers[v] <= p.tiers[r] + d))
            })
            .collect()
    }
}

pub(super) struct Dot {
    pub owner: usize,
    pub old: u32,
    room: Vec<[u8; TIERS]>,
    products: Vec<usize>,
}
impl Dot {
    fn new(src: &Source, owner: usize) -> Self {
        let p = src.index.p;
        let mut room = src.index.room[..=p.ops.len()].to_vec();
        let mut old = 0;
        let mut products = vec![0; room.len()];
        for &v in &src.groups[owner] {
            let (a, b, _) = src.lives[v];
            let z = p.tiers[v];
            old += z as u32;
            for row in &mut room[a..b] {
                row[z] += 1;
            }
            if p.ops[v - N].code == Code::Mul {
                products[a] = v
            }
        }
        Self {
            room,
            products,
            old,
            owner,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Shift {
    pub target: usize,
    pub gap: usize,
    pub a: usize,
    pub b: usize,
    pub raw: Option<usize>,
}
pub(super) struct Case<'a, 'b> {
    pub src: &'a Source<'b>,
    pub dot: &'a Dot,
    pub shift: Shift,
    pub limits: Limits,
    pub calendar: Calendar,
    pub budget: u32,
}
impl<'a, 'b> Case<'a, 'b> {
    fn new(src: &'a Source<'b>, dot: &'a Dot, shift: Shift, limits: Limits) -> Option<Self> {
        let Shift {
            target: v,
            gap: s,
            a,
            b,
            raw,
        } = shift;
        let t = src.lives[v].0;
        let p = src.index.p;
        let op = p.ops[v - N];
        let mut room = dot.room.clone();
        if let Some(r) = raw {
            for &(x, y, bit) in &src.index.inputs[r].intervals {
                let z = bit.trailing_zeros() as usize;
                for row in &mut room[x..y] {
                    row[z] += 1
                }
            }
        }
        for r in [op.a, op.b] {
            if Some(src.name(r)) == raw {
                continue;
            }
            let end = src.prior(r, t);
            let z = p.tiers[r];
            if end < t {
                for row in &mut room[end..t] {
                    row[z] += 1
                }
            }
        }
        // The new product is inserted after cut s. Its two suppliers
        // must survive up to that cut, then both may retire immediately.
        let post = room[s];
        for r in [a, b] {
            if Some(src.name(r)) == raw {
                continue;
            }
            let end = src.prior(r, t);
            let z = p.tiers[r];
            if end <= s {
                for row in &mut room[end..=s] {
                    if row[z] == 0 {
                        return None;
                    }
                    row[z] -= 1
                }
            }
        }
        room.insert(s + 1, post);
        let mut products = dot.products.clone();
        products[t] = 0;
        products.insert(s + 1, v);
        let calendar = Calendar::new(room, products);
        // The provisional product reads the root of a removed input
        // directly. Its real charge is adjusted by the joint solver.
        let budget =
            dot.old + (p.tiers[op.a] + p.tiers[op.b]) as u32 - (p.tiers[a] + p.tiers[b]) as u32;
        Some(Self {
            src,
            dot,
            shift,
            limits,
            calendar,
            budget,
        })
    }

    /// Recover actual operands by taking two available terms from the
    /// selected tiers. Other outputs keep their operation sequence.
    pub fn apply(&self, plan: &Plan) -> Result<Program, String> {
        let p = self.src.index.p;
        let mut q = Program {
            tiers: p.tiers[..N].to_vec(),
            ops: vec![],
            outputs: vec![],
        };
        let mut map = (0..p.tiers.len()).collect::<Vec<_>>();
        let mut stock = vec![vec![]; TIERS];
        let mut actions = plan.actions.iter().peekable();
        let mut pay = 0;
        let owner = self.dot.owner;
        for t in 1..self.calendar.room.len() {
            if t != self.shift.gap + 1 {
                let orig = t - usize::from(t > self.shift.gap);
                let v = orig + N - 1;
                let op = p.ops[orig - 1];
                if self.src.index.tags[v] >> 16 != owner as u32 {
                    let a = map[op.a];
                    let b = if op.code == Code::Copy { a } else { map[op.b] };
                    map[v] = q.tiers.len();
                    q.tiers.push(p.tiers[v]);
                    q.ops.push(Op {
                        a,
                        b,
                        code: op.code,
                    });
                }
            }
            while actions.peek().is_some_and(|x| x.time == t) {
                let l = actions.next().unwrap();
                let z = l.z;
                pay += z as u32;
                let op = if l.x == 0 {
                    let v = self.calendar.product[t];
                    let old = p.ops[v - N];
                    let (a, b) = if v == self.shift.target {
                        (self.shift.a, self.shift.b)
                    } else {
                        (old.a, old.b)
                    };
                    Op {
                        a: map[a],
                        b: map[b],
                        code: Code::Mul,
                    }
                } else {
                    let a = stock[l.x].pop().ok_or("Missing left term")?;
                    let b = stock[l.y].pop().ok_or("Missing right term")?;
                    Op {
                        a,
                        b,
                        code: Code::Add,
                    }
                };
                stock[z].push(q.tiers.len());
                q.tiers.push(z);
                q.ops.push(op);
            }
        }
        let end = stock.into_iter().flatten().collect::<Vec<_>>();
        if end.len() != 1 || pay != plan.cost {
            return Err("Incomplete output schedule".into());
        }
        q.outputs = p
            .outputs
            .iter()
            .enumerate()
            .map(|(i, &v)| if i == owner { end[0] } else { map[v] })
            .collect();
        if q.verify()? + self.budget as usize != p.score() + plan.cost as usize {
            return Err("Output schedule price changed".into());
        }
        if self.shift.raw.is_none() {
            q.addresses()?;
        }
        Ok(q)
    }

    fn direct(&self, stats: &mut Stats) -> Result<Option<Program>, String> {
        let Limits { width, tiers, .. } = self.limits;
        let q = self
            .calendar
            .run::<false>(width, tiers, self.budget + 1, &[]);
        stats.note(&q);
        if q.cost >= self.budget {
            stats.ties += usize::from(q.cost == self.budget);
            return Ok(None);
        }
        let path = self.calendar.run::<true>(width, tiers, self.budget, &[]);
        if path.cost != q.cost {
            return Err("Output price changed during tracing".into());
        }
        self.apply(&path).map(Some)
    }
}

#[derive(Default)]
pub(super) struct Stats {
    pub proposals: usize,
    pub inspected: usize,
    pub states: usize,
    pub peak: usize,
    pub ties: usize,
    pub promising: usize,
    pub branches: usize,
    pub clipped: usize,
    pub conflicts: usize,
    pub split: usize,
    pub raw: usize,
    pub dot: usize,
    pub winners: Vec<Value>,
}
impl Stats {
    pub fn note(&mut self, plan: &Plan) {
        self.dot += 1;
        self.states += plan.states;
        self.peak = self.peak.max(plan.peak)
    }
}

/// Inspect the chosen outputs without mutating the parent. The returned
/// child is the best single strict gain. Width applies to pending output
/// terms only. Input trees always allow sixteen simultaneous carriers.
pub fn run(p: &Program, limits: Limits) -> Result<ResultSet, String> {
    let Limits {
        first,
        last,
        width,
        tiers,
        radius,
        switch,
        branches,
        product,
        input,
        gap,
    } = limits;
    if first > last
        || last >= 256
        || !(2..=7).contains(&width)
        || !(1..=16).contains(&tiers)
        || radius > p.ops.len()
        || switch.is_some_and(|d| d >= TIERS)
        || branches.is_some_and(|n| n > 256)
        || input.is_some_and(|r| r >= N || branches.is_none())
        || gap.is_some_and(|s| s > p.ops.len())
        || product.is_some_and(|v| v < N || v >= p.tiers.len() || p.ops[v - N].code != Code::Mul)
    {
        return Err("Invalid output, width, tier or product range".into());
    }
    let src = Source::new(p)?;
    let mut best = None;
    let mut price = p.verify()?;
    let mut work = Work::default();
    let mut stats = Stats::default();
    for owner in first..=last {
        let dot = Dot::new(&src, owner);
        for &v in &src.groups[owner] {
            let op = p.ops[v - N];
            if op.code != Code::Mul || product.is_some_and(|id| id != v) {
                continue;
            }
            let t = src.lives[v].0;
            for s in t.saturating_sub(radius + 1)..=(t + radius).min(p.ops.len()) {
                if gap.is_some_and(|g| g != s) || s == t || radius > 0 && s == t - 1 {
                    continue;
                }
                if radius > 0
                    && s > 0
                    && src.index.tags[s + N - 1] >> 16 == owner as u32
                    && p.ops[s - 1].code != Code::Mul
                {
                    continue;
                }
                let mut check = |shift: Shift| -> Result<(), String> {
                    stats.proposals += 1;
                    let Some(case) = Case::new(&src, &dot, shift, limits) else {
                        return Ok(());
                    };
                    stats.inspected += 1;
                    let child = if let Some(r) = shift.raw {
                        joint::search(&case, r, &mut work, &mut stats)?
                    } else {
                        case.direct(&mut stats)?
                    };
                    if let Some(q) = child {
                        let score = q.score();
                        if score >= p.score() {
                            return Err("Expected a strict gain".into());
                        }
                        let sha = sha256(&q.emit()?);
                        stats.winners.push(json!([
                            owner, v, s, shift.a, shift.b, shift.raw, score, sha
                        ]));
                        if score < price {
                            best = Some(q);
                            price = score
                        }
                    }
                    Ok(())
                };
                if branches.is_some() {
                    for (g, h) in [(op.a, op.b), (op.b, op.a)] {
                        let r = src.name(g);
                        if input.is_some_and(|x| x != r) {
                            continue;
                        }
                        for other in src.choices(h, s, switch) {
                            let (a, b) = if g == op.a { (r, other) } else { (other, r) };
                            check(Shift {
                                target: v,
                                gap: s,
                                a,
                                b,
                                raw: Some(r),
                            })?;
                        }
                    }
                } else {
                    for a in src.choices(op.a, s, switch) {
                        for b in src.choices(op.b, s, switch) {
                            check(Shift {
                                target: v,
                                gap: s,
                                a,
                                b,
                                raw: None,
                            })?;
                        }
                    }
                }
            }
            // With neither input changes nor motion, every product in
            // this dot would generate the same reduction problem.
            if radius == 0 && branches.is_none() && switch.is_none() && gap.is_none() {
                break;
            }
        }
    }
    if stats.proposals == 0 {
        return Err("No matching proposals".into());
    }
    let mut report = json!({
    "range":[first,last],"width":width,"tiers":tiers,"radius":radius,"switch":switch,
    "branches":branches,"product":product,"input":input,"gap":gap,
    "proposals":stats.proposals,"inspected":stats.inspected,"states":stats.states,
    "peak":stats.peak,"winners":stats.winners,
    });
    if branches.is_some() {
        report["joint"] = json!({"raw_queries":stats.raw,"output_queries":stats.dot,
 "promising":stats.promising,"tried":stats.branches,"clipped":stats.clipped,
 "conflicts":stats.conflicts,"split":stats.split});
    } else {
        report["ties"] = json!(stats.ties)
    }
    Ok(ResultSet { best, report })
}
