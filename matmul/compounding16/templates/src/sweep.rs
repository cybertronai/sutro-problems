//! Query the same windows across donor and matched control runs.
use crate::carrier::Cache;
use crate::emit::{apply, Edit};
use crate::model::{Catalogue, Mode, Order, Pattern};
use crate::solve::{Engine, Plan, Settings};
use crate::trace::Trace;
use serde_json::{json, Value};
use sutro16::Program;

#[derive(Clone, Debug)]
pub struct Args {
    pub arm: String,
    pub route: String,
    pub width: usize,
    pub count: usize,
    pub tries: usize,
    pub from: usize,
    pub to: usize,
    pub distance: usize,
    pub cfg: Settings,
    pub contracts: usize,
    pub allowance: i32,
    pub reroute: usize,
}
#[derive(Clone)]
pub struct Rng(pub u64);
impl Rng {
    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }
    pub fn draw(&mut self, n: usize) -> usize {
        self.next() as usize % n
    }
    pub fn pick<T: Copy>(&mut self, options: &[T]) -> T {
        options[self.draw(options.len())]
    }
    pub fn shuffle<T>(&mut self, t: &mut [T]) {
        for i in (1..t.len()).rev() {
            let j = self.next() as usize % (i + 1);
            t.swap(i, j)
        }
    }
}
pub fn randomize(pattern: &Pattern, rng: &mut Rng) -> Pattern {
    let mut p = pattern.clone();
    rng.shuffle(&mut p.code);
    let mut seen = 0;
    for token in &mut p.code {
        let bit = 1 << token.id;
        token.first = seen & bit == 0;
        seen |= bit;
    }
    let mut seen = 0;
    for token in p.code.iter_mut().rev() {
        let bit = 1 << token.id;
        token.last = seen & bit == 0;
        seen |= bit;
    }
    p
}
pub fn delta(plan: &Plan) -> usize {
    plan.steps
        .iter()
        .enumerate()
        .filter(|(i, x)| *i != x.id as usize)
        .count()
}
/// Weighted disjoint interval selection. One saved point dominates all
/// neutral edits. For ties, prefer changing more product positions.
pub fn select(mut options: Vec<(Edit, usize)>) -> Vec<Edit> {
    options.sort_by_key(|(e, _)| e.guard);
    let mut best = vec![(0i32, 0); options.len() + 1];
    let mut take = vec![None; options.len() + 1];
    for (i, (e, n)) in options.iter().enumerate() {
        let k = options[..i].partition_point(|(q, _)| q.guard <= e.left);
        let include = (best[k].0 + e.gain, best[k].1 + n + 1);
        best[i + 1] = best[i];
        if include > best[i] {
            take[i + 1] = Some(k);
            best[i + 1] = include;
        }
    }
    let mut edits = vec![];
    let mut j = options.len();
    while let Some((e, _)) = options.pop() {
        if j == options.len() + 1 {
            if let Some(k) = take[j] {
                j = k;
                edits.push(e)
            } else {
                j -= 1
            }
        }
    }
    edits.reverse();
    edits
}

pub struct ResultSet {
    pub q: Program,
    pub edits: Vec<Edit>,
    pub data: Value,
}
pub fn sweep(p: &Program, args: &Args) -> Result<ResultSet, String> {
    sweep_cached(p, args, &mut Cache::default())
}
pub fn sweep_cached(p: &Program, args: &Args, cache: &mut Cache) -> Result<ResultSet, String> {
    if args.contracts > 0 {
        return crate::handoff::run(p, args, cache);
    }
    let tr = Trace::new(p)?;
    let mut catalogue = Catalogue::default();
    let mut tiles = vec![];
    let mut eligible = 0;
    for pos in 0..=tr.slots.len() - args.width {
        if let Some(t) = tr.extract(pos, args.width, cache) {
            let pat = Pattern::from(&t);
            catalogue.insert(pat.clone());
            eligible += 1;
            if pos >= args.from && pos < args.to && t.ceiling(args.cfg.extra) >= 0 {
                tiles.push((t, pat))
            }
        }
    }
    let mut rng = Rng(args.cfg.seed);
    rng.shuffle(&mut tiles);
    let mut engine = Engine::default();
    let mut found = vec![];
    let mut count = 0;
    let mut loose = 0;
    let mut details = vec![];
    for (t, pat) in &tiles {
        if count >= args.count {
            break;
        }
        let mut pool = catalogue.candidates(pat, args.distance);
        if pool.is_empty() {
            continue;
        }
        count += 1;
        loose += t.ceiling(0);
        let mut rand = Rng(args.cfg.seed ^ ((t.start + 1) as u64).wrapping_mul(0x84222325cbf29ce4));
        let mut jrand = Rng(rand.next());
        rand.shuffle(&mut pool);
        let mut best: Option<Plan> = None;
        for i in 0..args.tries {
            let (donor, src) = pool[i % pool.len()];
            let route = match args.route.as_str() {
                "direct" => Mode::Direct,
                "reverse" => Mode::Reverse,
                "flex" => Mode::Flexible,
                "cycle" => [Mode::Direct, Mode::Reverse, Mode::Flexible][i % 3],
                _ => return Err("unknown --route".into()),
            };
            let order = match args.arm.as_str() {
                "donor" => Order::new(t, donor, src, route),
                "self" => Order::new(t, pat, t.start, route),
                "random" => Order::new(t, &randomize(pat, &mut rand), t.start, route),
                "fixed" => Order::new(t, pat, t.start, Mode::Fixed),
                "free" => Order::new(t, pat, t.start, Mode::Any),
                _ => return Err("unknown --arm".into()),
            };
            if let Some(plan) = engine.search(
                t,
                &order,
                Settings {
                    seed: jrand.next(),
                    ..args.cfg
                },
            ) {
                if best
                    .as_ref()
                    .is_none_or(|b| (plan.gain, delta(&plan)) > (b.gain, delta(b)))
                {
                    best = Some(plan)
                }
            }
        }
        if let Some(plan) = best {
            let changed = delta(&plan);
            if changed == 0 && plan.gain <= 0 {
                continue;
            }
            let edit = Edit::new(t, &plan)?;
            if plan.gain > 0 {
                details.push([t.start, plan.donor, plan.gain as usize])
            }
            found.push((edit, changed))
        }
    }
    let accepted = found.len();
    let edits = select(found);
    let q = apply(p, &edits)?;
    let data = json!({"windows":eligible,"bound":tiles.len(),"catalogue":catalogue.size(),"targets":count,"slack":loose,"proposals":accepted,"selected":edits.len(),"strict":details,"search":engine.stats.json()});
    Ok(ResultSet { q, edits, data })
}
