//! Price each additional copy time against a frozen set of capacity
//! prices. The tree pricing is independent for each input. A site with
//! a positive adjusted saving need not improve any realizable program.
//! The selected sites go through the full joint solver in rent.
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;
use std::time::Instant;
use sutro16::{work, Archive, Program};
use sutro_pack::forest::{self, Event, Group, Stats};

const UNIT: i64 = 1000000;
struct Guide {
    fee: Vec<Vec<i64>>,
    limits: [i64; 512],
    scores: [i64; 512],
    groups: Vec<Group>,
}
impl Guide {
    fn new(p: &Program, key: &str, file: &PathBuf) -> Result<Self, String> {
        let data: Value = serde_json::from_slice(&std::fs::read(file).map_err(|e| e.to_string())?)
            .map_err(|e| e.to_string())?;
        if data["ir_sha256"] != key {
            return Err("pricing a different program".to_string());
        }
        // The same physical partial can be moved through multiple tiers.
        // Price raw copies on the contracted program, matching rent's gap IDs.
        let stripped;
        let p = if data["relay_paths"].is_object() {
            stripped = sutro_pack::clock::exact::strip(p)?.0;
            if (stripped.ops.len() != p.ops.len() || !data["relay_paths"]["stripped_ops"].is_null())
                && data["relay_paths"]["stripped_ops"] != stripped.ops.len()
            {
                return Err("wrong number of original operations after contraction".into());
            }
            &stripped
        } else {
            p
        };
        let k = data["modeled_tiers"].as_u64().ok_or("no tiers")? as usize;
        if !(1..=62).contains(&k) {
            return Err("unexpected number of tiers".into());
        }
        let prices: Vec<[usize; 4]> =
            serde_json::from_value(data["capacity_prices"].clone()).map_err(|e| e.to_string())?;
        let mut fee = vec![vec![0i64; p.ops.len() + 2]; k + 2];
        for [z, t, n, d] in prices {
            if z == 0 || z > k || t > p.ops.len() || d == 0 || n > 1000000000 {
                return Err("bad price".into());
            }
            fee[z][t + 1] += (n as i64 * UNIT + d as i64 / 2) / d as i64;
        }
        for f in &mut fee {
            for t in 1..f.len() {
                f[t] += f[t - 1]
            }
        }
        let mut limits = [0; 512];
        let mut scores = [0; 512];
        let groups = forest::groups(p)?;
        let live = p.lives();
        for g in &groups {
            for &v in &g.members {
                let (a, b, w) = live[v];
                let z = p.tiers[v];
                limits[g.root] += (z * w) as i64 * UNIT + fee[z][b] - fee[z][a];
                scores[g.root] += (z * w) as i64;
            }
        }
        Ok(Self {
            groups,
            limits,
            scores,
            fee,
        })
    }
}
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
struct Choice {
    gain: i64,
    physical: i64,
    t: usize,
    root: usize,
    source: usize,
    dest: usize,
    end: usize,
}
#[derive(Default)]
struct Profile {
    trials: usize,
    duplicates: usize,
    stats: Stats,
    choices: Vec<Choice>,
    pool: Vec<(usize, usize)>,
}
impl Guide {
    fn run(&self, first: usize, step: usize, mode: &str, span: usize, left: bool) -> Profile {
        let mut profile = Profile::default();
        for r in (first..512).step_by(step) {
            let base = &self.groups[r];
            let mut candidates = BTreeSet::<usize>::new();
            let last = base.events.last().unwrap().time;
            let mut protected = BTreeSet::new();
            for e in &base.events {
                let i = e.time;
                if e.copy {
                    protected.insert(i - 1);
                    protected.insert(i);
                }
                if (e.copy && mode == "products") || (!e.copy && mode == "copies") {
                    continue;
                }
                if !e.copy {
                    candidates.insert(i - 1);
                    candidates.insert(i);
                }
                let mut d = 1;
                while d <= span {
                    candidates.insert((i - 1).saturating_sub(d));
                    candidates.insert(i + d);
                    d += if d < 4 { 1 } else { d / 2 };
                }
            }
            if mode == "full" {
                candidates.extend(0..last);
            }
            let mut previous = 0;
            let mut prior = None;
            let mut g = base.clone();
            for t in candidates {
                if t >= last || protected.contains(&t) {
                    continue;
                }
                let at = base.events.partition_point(|e| e.time <= t);
                let label = if left { t } else { t + 1 };
                // The price of a dormant site is determined by the two
                // neighboring demand indices and the rent vector there.
                if prior == Some(at) && self.fee.iter().all(|v| v[label] == v[previous]) {
                    profile.duplicates += 1;
                    continue;
                }
                prior = Some(at);
                previous = label;
                g.events.insert(
                    at,
                    Event {
                        time: label,
                        copy: true,
                        input: r,
                        port: 0,
                    },
                );
                profile.pool.push((r, t));
                profile.trials += 1;
                let old = self.limits[r];
                if let Some(plan) = g.price(&self.fee, UNIT, old - 128, &mut profile.stats) {
                    let a = plan.actions[at];
                    if a.new_tier != 0 {
                        let spent = plan.actions.iter().map(|a| a.source as i64).sum::<i64>();
                        let end = plan
                            .actions
                            .iter()
                            .enumerate()
                            .skip(at + 1)
                            .find(|(_, b)| b.source == a.new_tier && b.last)
                            .map(|(j, _)| g.events[j].time)
                            .expect("missing last use");
                        profile.choices.push(Choice {
                            t,
                            root: r,
                            gain: old - plan.fee,
                            physical: self.scores[r] - spent,
                            source: a.source,
                            dest: a.new_tier,
                            end,
                        })
                    }
                }
                g.events.remove(at);
            }
        }
        profile
    }
}
fn select(a: &[Choice], budget: usize, spacing: usize, policy: &str) -> Vec<(usize, usize)> {
    let mut ranked = a.to_vec();
    ranked.sort_unstable_by_key(|v| {
        let key = match policy {
            "gain" => v.gain,
            "energy" => v.physical * UNIT + v.gain,
            "balanced" => v.gain * 4 + v.physical * UNIT,
            "short" => v.gain * (UNIT / (1 + v.end.saturating_sub(v.t) as i64)),
            _ => unreachable!(),
        };
        (-key, -v.gain, -v.physical, v.root, v.t)
    });
    let mut by_root = vec![Vec::<Choice>::new(); 512];
    for v in ranked {
        let group = &mut by_root[v.root];
        if group.len() >= budget
            || group.iter().any(|q| {
                q.t.abs_diff(v.t) < spacing
                    || (q.source, q.dest, q.end) == (v.source, v.dest, v.end)
            })
        {
            continue;
        }
        group.push(v)
    }
    let mut chosen = by_root
        .into_iter()
        .flatten()
        .map(|q| (q.t, q.root))
        .collect::<Vec<_>>();
    chosen.sort_unstable();
    chosen
}
/// Count all possible subsets of a given size at a minimum spacing.
/// Draw by the number of completions at each branch, avoiding the bias
/// of greedy random packing. Trials share the per-input slot counts of
/// the price-guided solution, including inputs with no slot.
fn control(
    pool: &mut [(usize, usize)],
    observed: &[(usize, usize)],
    spacing: usize,
    seed: u32,
) -> Vec<(usize, usize)> {
    use sutro_copy_search::Mt;
    let mut rng = Mt::native(seed);
    pool.sort_unstable();
    let mut selected = vec![];
    for r in 0..512 {
        let n = observed.iter().filter(|&&(_, q)| q == r).count();
        if n == 0 {
            continue;
        }
        let a = pool.partition_point(|&(q, _)| q < r);
        let b = pool.partition_point(|&(q, _)| q <= r);
        let slots = &pool[a..b];
        let m = slots.len();
        let mut counts = vec![vec![0usize; n + 1]; m + 1];
        for line in &mut counts {
            line[0] = 1;
        }
        let next = slots
            .iter()
            .enumerate()
            .map(|(i, &(_, t))| slots.partition_point(|&(_, s)| s < t + spacing).max(i + 1))
            .collect::<Vec<_>>();
        for i in (0..m).rev() {
            for j in 1..=n {
                counts[i][j] = counts[i + 1][j]
                    .checked_add(counts[next[i]][j - 1])
                    .expect("too many subsets")
            }
        }
        let mut i = 0;
        let mut j = n;
        while j > 0 {
            assert!(counts[i][j] > 0 && counts[i][j] < 1usize << 32);
            if rng.below(counts[i][j]) < counts[next[i]][j - 1] {
                selected.push((slots[i].1, r));
                j -= 1;
                i = next[i]
            } else {
                i += 1
            }
        }
    }
    selected.sort_unstable();
    selected
}

fn main() -> Result<(), String> {
    let mut db = Archive::open()?;
    let mut key = db.best()?;
    let (mut jobs, mut span, mut budget, mut spacing) = (2usize, 48usize, 3usize, 3usize);
    let mut policy = "gain".to_string();
    let mut mode = "both".to_string();
    let mut left = false;
    let mut compare = None::<u32>;
    let (mut file, mut out) = (None, None);
    let mut args = std::env::args().skip(1);
    while let Some(k) = args.next() {
        macro_rules! read {
            () => {
                args.next()
                    .ok_or("missing value")?
                    .parse()
                    .map_err(|_| format!("invalid {k}"))?
            };
        }
        match k.as_str() {
            "--jobs" => jobs = read!(),
            "--span" => span = read!(),
            "--budget" => budget = read!(),
            "--spacing" => spacing = read!(),
            "--mode" => mode = read!(),
            "--policy" => policy = read!(),
            "--left" => left = true,
            "--control" => compare = Some(read!()),
            "--out" => out = Some(PathBuf::from(args.next().ok_or("output file required")?)),
            "--center" => file = Some(PathBuf::from(args.next().ok_or("center file required")?)),
            _ if k.starts_with('-') => return Err(format!("unknown {k}")),
            _ => key = db.identify(&k)?,
        }
    }
    if !(1..=32).contains(&jobs)
        || span > 20000
        || budget == 0
        || budget > 1000
        || !matches!(mode.as_str(), "copies" | "products" | "both" | "full")
        || !matches!(policy.as_str(), "gain" | "short" | "energy" | "balanced")
    {
        return Err("invalid experiment settings".into());
    }
    let p = Program::parse(&db.fetch(&key)?)?;
    let path = file.unwrap_or_else(|| work().join(format!("certs/{}.trees.json", &key[..16])));
    let guide = Guide::new(&p, &key, &path)?;
    let timer = Instant::now();
    let mut all = vec![];
    let mut pool = vec![];
    let (mut trials, mut expanded, mut duplicates) = (0, 0, 0);
    for mut part in std::thread::scope(|s| {
        let run = |j| guide.run(j, jobs, &mode, span, left);
        let workers = (0..jobs)
            .map(|i| s.spawn(move || run(i)))
            .collect::<Vec<_>>();
        workers
            .into_iter()
            .map(|w| w.join().unwrap())
            .collect::<Vec<_>>()
    }) {
        trials += part.trials;
        expanded += part.stats.expanded;
        duplicates += part.duplicates;
        pool.append(&mut part.pool);
        all.append(&mut part.choices)
    }
    all.sort_unstable_by_key(|item| (item.root, item.t));
    let guided = select(&all, budget, spacing, &policy);
    let sites = if let Some(seed) = compare {
        if budget > 4 || span > 512 || mode == "full" {
            return Err("control supports budget up to four and span up to 512".into());
        }
        control(&mut pool, &guided, spacing, seed)
    } else {
        guided.clone()
    };
    let mut counts = BTreeMap::new();
    for &(_, r) in &sites {
        *counts.entry(r).or_insert(0) += 1;
    }
    let proposals = all
        .iter()
        .map(|q| (q.t, q.root, q.gain, q.physical, q.source, q.dest, q.end))
        .collect::<Vec<_>>();
    let mut blob = json!({"sha":key,"span":span,"mode":mode,"policy":policy,"budget":budget,"spacing":spacing,"left":left,"trials":trials,"duplicates":duplicates,"expanded":expanded,"beneficial_price":all.len(),"selected":sites.len(),"inputs":counts.len(),"seconds":timer.elapsed().as_secs_f64(),"jobs":jobs,"unit":UNIT});
    if let Some(seed) = compare {
        blob["control"] = json!(seed);
        blob["same_sites"] = json!(sites
            .iter()
            .filter(|s| guided.binary_search(s).is_ok())
            .count());
    }
    println!("{blob}");
    if let Some(path) = out {
        blob["sites"] = json!(sites);
        blob["proposals"] = json!(proposals);
        std::fs::write(path, format!("{blob}\n")).map_err(|e| e.to_string())?;
    }
    Ok(())
}
