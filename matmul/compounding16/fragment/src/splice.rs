//! Cross two complete donors at arithmetic cuts. Accept different
//! partitions of an output's accumulated inner indices, and choose a
//! crossing price per lifetime subject to both donors' capacities.
mod assign;
mod endpoints;
mod repair;
use crate::{Trace, N, NIL};
pub(crate) use assign::RangeMin;
pub use repair::Repair;
use serde_json::{json, Value};
use sutro16::{Code, Program};

const LABELS: usize = N + 256;
const WORDS: usize = LABELS / 64;
#[derive(Clone, Copy)]
pub struct Options {
    /// Maximum number of crossing pairs whose prices differ.
    pub changes: usize,
    /// Per-cut budget for the binary pricing search.
    pub nodes: usize,
    /// Permit a same-score crossover.
    pub ties: bool,
    /// Include the other orientation.
    pub both: bool,
    /// Zero keeps the same number of aliases, one also merges
    /// unequal counts, two scans only the unequal cases.
    pub aliases: u8,
}
impl Default for Options {
    fn default() -> Self {
        Self {
            changes: 12,
            nodes: 2400,
            ties: false,
            both: true,
            aliases: 0,
        }
    }
}
#[derive(Default, Debug)]
pub struct Counts {
    pub cuts: usize,
    pub compatible: usize,
    pub matched: usize,
    pub affordable: usize,
    pub nodes: usize,
    pub limited: usize,
    pub updates: usize,
    pub candidates: usize,
    pub attempts: usize,
    pub solves: usize,
    pub expanded: usize,
}
impl Counts {
    pub fn json(&self) -> Value {
        json!({"cuts":self.cuts,"compatible":self.compatible,"matched":self.matched,
               "affordable":self.affordable,"nodes":self.nodes,"limited":self.limited,
               "updates":self.updates,"candidates":self.candidates,"attempts":self.attempts,
               "solves":self.solves,"expanded":self.expanded})
    }
    pub fn add(&mut self, r: &Self) {
        self.cuts += r.cuts;
        self.compatible += r.compatible;
        self.matched += r.matched;
        self.affordable += r.affordable;
        self.nodes += r.nodes;
        self.limited += r.limited;
        self.updates += r.updates;
        self.candidates += r.candidates;
        self.attempts += r.attempts;
        self.solves += r.solves;
        self.expanded += r.expanded;
    }
}

fn label(tag: u32) -> usize {
    if tag >> 31 != 0 {
        (tag & 511) as usize
    } else {
        N + (tag >> 16) as usize
    }
}

#[derive(Default, Clone, Copy)]
struct Prefix {
    arithmetic: usize,
    product: u64,
    cost: i32,
}
fn mix(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}
pub struct Frame {
    p: Program,
    tags: Vec<u32>,
    live: Vec<(usize, usize, usize)>,
    room: RangeMin,
    cuts: Vec<Prefix>,
    score: i32,
}
impl Frame {
    pub fn new(p: Program) -> Result<Self, String> {
        let t = Trace::new(&p)?;
        let mut row = Prefix::default();
        let mut cuts = Vec::with_capacity(p.ops.len() + 1);
        cuts.push(row);
        for (i, op) in p.ops.iter().enumerate() {
            if op.code != Code::Copy {
                row.arithmetic += 1;
                row.cost += p.tiers[op.b] as i32;
                if op.code == Code::Mul {
                    row.product ^= mix(t.tags[i + N] as u64);
                }
            }
            row.cost += p.tiers[op.a] as i32;
            cuts.push(row);
        }
        let score = p.verify()? as i32;
        let tags = t.tags;
        let live = t.live;
        let room = RangeMin::new(t.free);
        Ok(Self {
            p,
            tags,
            live,
            room,
            cuts,
            score,
        })
    }
    pub fn score(&self) -> i32 {
        self.score
    }
    pub fn program(&self) -> &Program {
        &self.p
    }
}

/// Live lists stay ordered by price and definition at each product or
/// addition event. Only labels touched by an instruction are revisited.
struct Frontier {
    live: Vec<Vec<(usize, usize)>>,
    remaining: Vec<usize>,
}
impl Frontier {
    fn new(f: &Frame) -> Self {
        let mut v = Self {
            live: vec![vec![]; LABELS],
            remaining: f.live.iter().map(|p| p.2).collect(),
        };
        for u in 0..N {
            v.change(f, u, true);
        }
        v
    }
    fn change(&mut self, f: &Frame, v: usize, add: bool) {
        let key = (f.p.tiers[v], v);
        let list = &mut self.live[label(f.tags[v])];
        if add {
            let at = list.partition_point(|&w| w < key);
            list.insert(at, key)
        } else {
            let j = list.iter().position(|&w| w == key).unwrap();
            list.remove(j);
        }
    }
}

#[derive(Clone, Copy)]
struct Vertex<'a> {
    frame: &'a Frame,
    front: &'a Frontier,
    cut: usize,
}
impl Vertex<'_> {
    fn prefix(self) -> Prefix {
        self.frame.cuts[self.cut]
    }
}
#[derive(Clone, Copy)]
struct Port {
    left: usize,
    right: usize,
    a: usize,
    b: usize,
    change: i32,
    joined: usize,
}

#[derive(Default)]
struct Difference {
    sizes: [u64; WORDS],
    tiers: [u64; WORDS],
}
impl Difference {
    fn sync(&mut self, label: usize, l: &Frontier, r: &Frontier) {
        let a = &l.live[label];
        let b = &r.live[label];
        let i = label / 64;
        let bit = 1 << (label % 64);
        self.sizes[i] &= !bit;
        self.tiers[i] &= !bit;
        if a.len() != b.len() {
            self.sizes[i] |= bit;
        } else if a.iter().zip(b).any(|(x, y)| x.0 != y.0) {
            self.tiers[i] |= bit;
        }
    }
    fn advance(
        &mut self,
        f: &Frame,
        side: &mut Frontier,
        other: &Frontier,
        at: usize,
        forward: bool,
    ) {
        let op = f.p.ops[at];
        for u in [op.a, op.b] {
            if forward {
                side.remaining[u] -= 1;
                if side.remaining[u] == 0 {
                    side.change(f, u, false);
                }
            } else {
                if side.remaining[u] == 0 {
                    side.change(f, u, true);
                }
                side.remaining[u] += 1;
            }
            self.sync(label(f.tags[u]), side, other);
            if op.code == Code::Copy {
                break;
            }
        }
        side.change(f, at + N, forward);
        self.sync(label(f.tags[at + N]), side, other);
    }
    fn ports(&self, a: Vertex<'_>, b: Vertex<'_>, cap: usize) -> Option<(Vec<Port>, i32)> {
        let mut items = vec![];
        for (j, &word) in self.tiers.iter().enumerate() {
            let mut bits = word;
            while bits != 0 {
                let k = 64 * j + bits.trailing_zeros() as usize;
                bits &= bits - 1;
                for (&(x, u), &(y, v)) in a.front.live[k].iter().zip(&b.front.live[k]) {
                    if x == y {
                        continue;
                    }
                    if items.len() == cap {
                        return None;
                    }
                    items.push(Port {
                        left: u,
                        right: v,
                        a: x,
                        b: y,
                        change: 0,
                        joined: 0,
                    });
                }
            }
        }
        // A surplus prefix alias may die at its previous read. Keep
        // one carrier for all suffix demands. If a prefix alias has
        // never been read it must be that carrier to avoid dead code.
        // The latest-dying suffix alias determines its whole lifetime.
        // Leave the other slots reserved for a conservative capacity test.
        let mut shift = 0;
        for (j, &word) in self.sizes[..N / 64].iter().enumerate() {
            let mut bits = word;
            while bits != 0 {
                let k = 64 * j + bits.trailing_zeros() as usize;
                bits &= bits - 1;
                if items.len() == cap {
                    return None;
                }
                let left = &a.front.live[k];
                let right = &b.front.live[k];
                let mut unused = left
                    .iter()
                    .filter(|&&(_, u)| a.front.remaining[u] == a.frame.live[u].2);
                let &(x, u) = unused.next().or_else(|| left.first())?;
                if unused.next().is_some() {
                    return None;
                }
                let &(y, v) = right.iter().max_by_key(|&&(_, v)| b.frame.live[v].1)?;
                let mut joined = 0;
                for &(z, w) in right {
                    let uses = b.front.remaining[w];
                    shift += uses as i32 * (y as i32 - z as i32);
                    joined += uses;
                }
                items.push(Port {
                    left: u,
                    right: v,
                    a: x,
                    b: y,
                    change: 0,
                    joined,
                });
            }
        }
        Some((items, shift))
    }
}

struct Plan {
    fee: i32,
    cuts: (usize, usize),
    reverse: bool,
    assignment: u64,
    ports: Vec<Port>,
}
fn splice(a: &Frame, b: &Frame, plan: Plan, physical: bool) -> Result<(Program, Value), String> {
    let (a, b) = if plan.reverse { (b, a) } else { (a, b) };
    let (l, r) = plan.cuts;
    let frontier = |f: &Frame, cut: usize| {
        let mut active = vec![];
        let mut masks = [0u32; 256];
        for (v, &(start, end, _)) in f.live.iter().enumerate() {
            if start <= cut && cut < end {
                let tag = f.tags[v];
                let key = label(tag);
                if key >= N {
                    masks[key - N] |= tag & 65535;
                }
                active.push((key, f.p.tiers[v], v))
            }
        }
        active.sort_unstable();
        (active, masks)
    };
    let (mut lhs, x) = frontier(a, l);
    let (mut rhs, y) = frontier(b, r);
    let mut carrier = [NIL; LABELS];
    let mut aliases = vec![];
    for p in &plan.ports {
        if p.joined != 0 {
            let k = label(a.tags[p.left]);
            carrier[k] = p.left;
            aliases.push((k, p.left, p.right, p.joined));
        }
    }
    let mut names = vec![NIL; b.p.tiers.len()];
    if !aliases.is_empty() {
        lhs.retain(|v| carrier[v.0] == NIL);
        rhs.retain(|&(k, _, v)| {
            names[v] = carrier[k];
            carrier[k] == NIL
        });
    }
    if x != y || lhs.len() != rhs.len() {
        return Err("incompatible cut inventory".into());
    }
    let mut q = Program {
        ops: a.p.ops[..l].to_vec(),
        tiers: a.p.tiers[..l + N].to_vec(),
        outputs: vec![],
    };
    let mut regrouped = 0;
    for ((k, _, u), (j, _, v)) in lhs.into_iter().zip(rhs) {
        if k != j {
            return Err("unmatched crossing symbol".into());
        }
        names[v] = u;
        regrouped += usize::from(a.tags[u] != b.tags[v]);
    }
    let mut edits = vec![];
    for (i, p) in plan.ports.iter().enumerate() {
        if names[p.right] != p.left {
            return Err("wrong crossing pair".into());
        }
        let z = if plan.assignment & (1 << i) != 0 {
            p.b
        } else {
            p.a
        };
        q.tiers[p.left] = z;
        edits.push((p.left, p.right, p.a, p.b, z));
    }
    for (id, &old) in b.p.ops.iter().enumerate().skip(r) {
        let mut op = old;
        op.a = names[op.a];
        op.b = if op.code == Code::Copy {
            op.a
        } else {
            names[op.b]
        };
        names[id + N] = q.tiers.len();
        q.ops.push(op);
        q.tiers.push(b.p.tiers[id + N]);
    }
    q.outputs = b.p.outputs.iter().map(|&v| names[v]).collect();
    let actual = q.verify()? as i32;
    if actual != plan.fee {
        return Err(format!("splice cost mismatch {actual} vs {}", plan.fee));
    }
    if physical && Program::parse(&q.emit()?)?.verify()? as i32 != actual {
        return Err("failed physical splice".into());
    }
    Ok((
        q,
        json!({"score":actual,"cuts":[l,r],"reverse":plan.reverse,"prices":edits,
                "regrouped":regrouped,"arithmetic":a.cuts[l].arithmetic,"aliases":aliases}),
    ))
}

struct Scanner {
    opt: Options,
    stats: Counts,
    plan: Option<Plan>,
    limit: i32,
    repair: Option<Repair>,
    bins: Vec<Option<(u64, Plan)>>,
}
impl Scanner {
    fn offer(&mut self, d: &Difference, a: Vertex<'_>, b: Vertex<'_>, reverse: bool) {
        let Some((mut ports, shift)) = d.ports(a, b, self.opt.changes.min(63)) else {
            return;
        };
        self.stats.matched += 1;
        let cost = a.prefix().cost + b.frame.score - b.prefix().cost + shift;
        let Some((fee, assignment)) = assign::choose(
            a,
            b,
            &mut ports,
            cost,
            self.limit,
            self.opt,
            &mut self.stats,
        ) else {
            if self.repair.is_some() {
                self.relaxed(a, b, reverse, cost, ports);
            }
            return;
        };
        self.stats.updates += 1;
        self.limit = fee;
        self.plan = Some(Plan {
            fee,
            cuts: (a.cut, b.cut),
            reverse,
            ports,
            assignment,
        });
    }
}

/// Scan all aligned arithmetic ranks, including alternatives between
/// adjacent copy instructions. Each orientation has a separate cost.
pub fn search(
    left: &Frame,
    right: &Frame,
    opt: Options,
) -> Result<(Option<(Program, Value)>, Counts), String> {
    search_with_repairs(left, right, opt, None)
}

pub fn search_with_repairs(
    left: &Frame,
    right: &Frame,
    opt: Options,
    repair: Option<Repair>,
) -> Result<(Option<(Program, Value)>, Counts), String> {
    if repair.is_some_and(|c| c.width == 0 || c.width > 32 || c.slack < 0 || c.slack > 1000) {
        return Err("invalid crossing repair settings".into());
    }
    if opt.nodes == 0 || opt.changes > 63 || opt.aliases > 2 {
        return Err("invalid crossing settings".into());
    }
    let mut scan = Scanner {
        opt,
        repair,
        bins: (0..=left.cuts.last().unwrap().arithmetic / 16)
            .map(|_| None)
            .collect(),
        stats: Counts::default(),
        plan: None,
        limit: left.score.min(right.score) + i32::from(opt.ties),
    };
    let mut a = Frontier::new(left);
    let mut b = Frontier::new(right);
    let mut d = Difference::default();
    for k in 0..N {
        d.sync(k, &a, &b);
    }
    let mut j = 0;
    for i in 0..left.p.ops.len() {
        let h = left.cuts[i].arithmetic;
        while j < right.p.ops.len() && right.cuts[j].arithmetic < h {
            d.advance(right, &mut b, &a, j, true);
            j += 1;
        }
        let first = j;
        loop {
            scan.stats.cuts += 1;
            if i > 0
                && j > 0
                && j < right.p.ops.len()
                && d.sizes[N / 64..].iter().all(|&v| v == 0)
                && match opt.aliases {
                    0 => d.sizes[..N / 64].iter().all(|&v| v == 0),
                    2 => d.sizes[..N / 64].iter().any(|&v| v != 0),
                    _ => true,
                }
                && left.cuts[i].product == right.cuts[j].product
            {
                scan.stats.compatible += 1;
                let x = Vertex {
                    frame: left,
                    front: &a,
                    cut: i,
                };
                let y = Vertex {
                    frame: right,
                    front: &b,
                    cut: j,
                };
                scan.offer(&d, x, y, false);
                if opt.both {
                    scan.offer(&d, y, x, true);
                }
            }
            if j == right.p.ops.len() || right.p.ops[j].code != Code::Copy {
                break;
            }
            d.advance(right, &mut b, &a, j, true);
            j += 1;
        }
        if left.p.ops[i].code == Code::Copy {
            while j > first {
                j -= 1;
                d.advance(right, &mut b, &a, j, false);
            }
        }
        d.advance(left, &mut a, &b, i, true);
    }
    let result = if let Some(plan) = scan.plan.take() {
        Some(splice(left, right, plan, true)?)
    } else {
        scan.repair(left, right)?
    };
    Ok((result, scan.stats))
}
