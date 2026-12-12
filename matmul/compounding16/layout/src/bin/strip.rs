//! One Rust worker for the interval scheduler.
use serde_json::json;
use std::collections::BTreeMap;
use std::time::Instant;
use sutro16::{sha256, Archive, Code, Program};
use sutro_layout::strip::{forest, outside, pack, routing, search, terms, trees, Limits, Window};

const HELP: &str = r#"strip --parent SHA|seed --window A,B
  --window A,B   Inclusive original value numbers, up to 63 tasks after edits
  --stride N     Slide this interval by N until the last complete interval
  --menu         Test the original graph and each edit separately
  --pack         Assemble a best disjoint set with fixed exterior tiers
  --short        Prefer fewer copies at equal score in --pack
  --tree N       Rebuild all suppliers of one symbol and drop 1..N copies
                 N=0 instead preserves the number of copies
  --companion K  Also change a second tree without deleting its copies
                 K bounds those extra plans per symbol (0 for all)
  --tree-cap K   Plans per symbol per interval, default 256 (0 for all)
  --drop IDS     Remove specified interior copies before scheduling
  --birth U,V    Capture raw value U for its reads from V onwards
  --suffix N     Try each eligible suffix of up to N local reads
  --bypass       Also test deleting each local raw capture
  --take U,...   Insert a copy of U for these specific product reads
  --switch U,V,... Exchange these product reads between two aliases
  --subset N     Try new captures for subsets of 2 through N products
  --exchange N   Try exchanging up to N reads of active aliases
  --paired       Apply two reader edits on distinct symbols
  --same-line    With --paired, use one row of A or one column of B
  --shared-sum   With --paired, require distinct products added together
  --no-screen    With --pack, disable the preliminary binary-read bound
  --replace      Combine a reader edit and removal of another input copy
  --rotate I,K   Rotate the Kth child (0 or 1) of addition I into its parent
  --trade U,V    Swap the two contributions U and V to one output
  --regroup      Try all exchanges of disjoint contributions
  --pool         Choose additions from all live terms of each output
  --carry N      Add up to N sums spanning the interval to --pool (1..16)
                 With --stride, scan intervals containing these sums
  --require-carry  Consume every selected spanning term inside the interval
  --forest N     Rebuild one output from up to N terms (2 through 8)
  --forest-cap K Plans per output per interval, default 256 (0 for all)
  --exports      Only forests changing which terms cross the right edge
  --two-outputs  Rebuild two distinct outputs in one interval
  --same-axis    With --two-outputs, require one row or column
  --reshape      Try every single rotation in each selected interval
  --outer Z      Enumerate changes to the exterior in tiers 1 through Z
  --gap G        Maximum tier difference for an exterior path (default 2)
  --margin C     Allow an exterior cost of up to C (default 0)
  --visits N     Exterior nodes per starting edge (default 512, zero for all)
  --couple       Require two disjoint exterior tier changes
  --routes N     At most N exterior options per window (default all)
  --lag N        Maximum distance past the oldest unissued task (default 8)
  --levels N     Temporary tiers 1 through N (default 7, maximum 15)
  --keep N       Per-task-set beam (default 48, zero disables)
  --beam N       Global beam (default 12000, zero disables)
  --budget N     Allowed change in cost (default 0, negative requires gain)
  --seed N       Break equal-cost ties reproducibly
  --start N      Skip the first N trials
  --count N      Run up to N trials
  --expect SHA   Require a single result with this digest prefix
  --submit       Submit strict improvements to the shared archive
  --ties N       With submission, permit up to N new equal-cost candidates
"#;
struct Args(BTreeMap<String, String>);
impl Args {
    fn parse(words: Vec<String>) -> Result<Self, String> {
        let mut flags = BTreeMap::new();
        let mut it = words.into_iter();
        while let Some(k) = it.next() {
            let v = match k.as_str() {
                "--submit" | "--bypass" | "--reshape" | "--couple" | "--pack" | "--menu"
                | "--paired" | "--replace" | "--short" | "--regroup" | "--same-line"
                | "--shared-sum" | "--no-screen" | "--exports" | "--two-outputs"
                | "--same-axis" | "--pool" | "--require-carry" => String::new(),
                "--parent" | "--window" | "--drop" | "--birth" | "--suffix" | "--lag"
                | "--levels" | "--keep" | "--beam" | "--budget" | "--seed" | "--expect"
                | "--start" | "--count" | "--ties" | "--stride" | "--rotate" | "--outer"
                | "--gap" | "--margin" | "--visits" | "--routes" | "--take" | "--switch"
                | "--subset" | "--exchange" | "--tree" | "--tree-cap" | "--companion"
                | "--trade" | "--forest" | "--forest-cap" | "--carry" => it
                    .next()
                    .filter(|v| !v.starts_with("--"))
                    .ok_or_else(|| format!("missing value for {k}"))?,
                _ => return Err(format!("unknown option {k}")),
            };
            if flags.insert(k.clone(), v).is_some() {
                return Err(format!("duplicate option {k}"));
            }
        }
        Ok(Self(flags))
    }
    fn has(&self, k: &str) -> bool {
        self.0.contains_key(k)
    }
    fn text<'a>(&'a self, k: &str, d: &'a str) -> &'a str {
        self.0.get(k).map_or(d, String::as_str)
    }
    fn value<T: std::str::FromStr>(&self, k: &str, d: T) -> Result<T, String> {
        self.0
            .get(k)
            .map_or(Ok(d), |v| v.parse().map_err(|_| format!("invalid {k}")))
    }
    fn list(&self, k: &str) -> Result<Vec<usize>, String> {
        if !self.has(k) {
            return Ok(Vec::new());
        }
        self.text(k, "")
            .split(',')
            .map(|x| x.parse().map_err(|_| format!("invalid {k}")))
            .collect()
    }
    fn pair(&self, k: &str) -> Result<[usize; 2], String> {
        self.list(k)?
            .try_into()
            .map_err(|_| format!("select two values for {k}"))
    }
    fn variants<'a>(
        &'a self,
        p: &'a Program,
    ) -> Result<Box<dyn Iterator<Item = Window> + 'a>, String> {
        let [first, last] = self.pair("--window")?;
        if first < 512 || first > last || last >= p.tiers.len() {
            return Err("invalid --window".into());
        }
        let mut remove = self.list("--drop")?;
        remove.sort_unstable();
        let birth = self
            .has("--birth")
            .then(|| self.pair("--birth"))
            .transpose()?;
        let n = self.value("--suffix", 0usize)?;
        let rotate = self
            .has("--rotate")
            .then(|| self.pair("--rotate"))
            .transpose()?;
        let trade = self
            .has("--trade")
            .then(|| self.pair("--trade"))
            .transpose()?;
        let regroup = self.has("--regroup");
        let leaves = self.value("--forest", 0usize)?;
        let forests = self.has("--forest");
        let pool = self.has("--pool");
        let carry = self.value("--carry", 0usize)?;
        let require_carry = self.has("--require-carry");
        if require_carry && carry == 0 {
            return Err("select --carry before --require-carry".into());
        }
        if self.has("--carry") && (!pool || !(1..=16).contains(&carry) || last - first >= 63) {
            return Err(
                "select --pool, an interval up to 63 values, and 1..16 spanning terms".into(),
            );
        }
        if pool
            && (forests || regroup || trade.is_some() || self.has("--reshape") || rotate.is_some())
        {
            return Err("select --pool or explicit reduction edits".into());
        }
        let forest_cap = self.value("--forest-cap", 256usize)?;
        let exports = self.has("--exports");
        let two_outputs = self.has("--two-outputs");
        let axis = self.has("--same-axis");
        if two_outputs && !forests || axis && !two_outputs {
            return Err(
                "select --forest before --two-outputs and --two-outputs before --same-axis".into(),
            );
        }
        if !forests && (exports || self.has("--forest-cap")) {
            return Err("select --forest before --exports or --forest-cap".into());
        }
        if forests
            && (!(2..=8).contains(&leaves)
                || self.has("--outer")
                || self.has("--companion")
                || trade.is_some()
                || rotate.is_some()
                || !remove.is_empty()
                || ((regroup || self.has("--reshape")) && !self.has("--menu")))
        {
            return Err(
                "select 2..8 terms, fixed exterior tiers and no other reduction edit with --forest"
                    .into(),
            );
        }
        if (regroup || trade.is_some())
            && (rotate.is_some() || self.has("--reshape"))
            && !self.has("--menu")
        {
            return Err("use --menu to test rotations and term exchanges together".into());
        }
        if trade.is_some() && (regroup || self.has("--stride") || self.has("--menu")) {
            return Err("select one --trade or a scan".into());
        }
        if rotate.is_some() && (self.has("--reshape") || self.has("--stride")) {
            return Err("select either a rotation or a scan".into());
        }
        if birth.is_some() && (n > 0 || self.has("--bypass")) {
            return Err("choose a single --birth or a scan".into());
        }
        let readers = match (self.has("--take"), self.has("--switch")) {
            (true, true) => return Err("select one reader edit".into()),
            (false, false) => None,
            (simple, _) => {
                let mut ids = self
                    .list(if simple { "--take" } else { "--switch" })?
                    .into_iter();
                let source = ids.next().ok_or("select a source")?;
                let other = if simple {
                    None
                } else {
                    Some(ids.next().ok_or("select a second source")?)
                };
                Some(routing::Readers {
                    source,
                    other,
                    products: ids.collect(),
                })
            }
        };
        let subsets = self.value("--subset", 0)?;
        let exchange = self.value("--exchange", 0)?;
        if self.has("--subset") && !(2..=16).contains(&subsets)
            || self.has("--exchange") && !(1..=16).contains(&exchange)
        {
            return Err("select 2..16 for subsets or 1..16 for exchanges".into());
        }
        let sets = subsets > 0 || exchange > 0;
        let paired = self.has("--paired");
        let replace = self.has("--replace");
        let line = self.has("--same-line");
        let sum = self.has("--shared-sum");
        if (line || sum) && !paired {
            return Err("select --paired with --same-line or --shared-sum".into());
        }
        if self.has("--no-screen") && !self.has("--pack") {
            return Err("select --pack with --no-screen".into());
        }
        if (paired || replace) && !sets {
            return Err("select --subset or --exchange for combined edits".into());
        }
        if readers.is_some() && (sets || self.has("--stride")) {
            return Err("choose a fixed reader set or a scan".into());
        }
        let menu = self.has("--menu");
        if menu && (birth.is_some() || readers.is_some() || rotate.is_some()) {
            return Err("select scans with --menu".into());
        }
        if (sets && !menu || readers.is_some())
            && (birth.is_some() || n > 0 || self.has("--bypass"))
        {
            return Err("choose reader sets or suffix and deletion scans".into());
        }
        let tree = self.value("--tree", 0usize)?;
        let cap = self.value("--tree-cap", 256usize)?;
        let trees = self.has("--tree");
        if !trees && self.has("--tree-cap") {
            return Err("select --tree before --tree-cap".into());
        }
        if trees && (birth.is_some() || readers.is_some() || sets || self.has("--bypass") || n > 0)
        {
            return Err("choose --tree or other input edits".into());
        }
        if self.has("--short") && !self.has("--pack") {
            return Err("select --pack with --short".into());
        }
        let base = Window {
            first,
            last,
            remove,
            birth,
            rotate,
            outside: Vec::new(),
            readers,
            second: None,
            tree: None,
            trade,
            forest: None,
            pool,
            carry,
            require_carry,
        };
        let stride = self.value("--stride", 0usize)?;
        if self.has("--stride") && (stride == 0 || !base.remove.is_empty() || birth.is_some()) {
            return Err("select a positive stride with no explicit --birth or --drop".into());
        }
        let lives = p.lives();
        let tags = p.tags()?;
        if base
            .remove
            .iter()
            .any(|&v| v < first || v > last || p.ops[v - 512].code != Code::Copy)
        {
            return Err("select interior copies for --drop".into());
        }
        if trees && base.remove.iter().any(|&v| tags[v] >> 31 != 0) {
            return Err("use --drop only for arithmetic copies together with --tree".into());
        }
        let remaining = p.tiers.len() - last;
        let windows = (0..remaining)
            .step_by(if stride == 0 { remaining } else { stride })
            .map(|offset| [first + offset, last + offset])
            .filter(|&[a, b]| {
                carry == 0
                    || (!require_carry && stride == 0)
                    || sutro_layout::strip::spans(p, &tags, &lives, a, b)
            })
            .collect::<Vec<_>>();
        if self.has("--companion") {
            if !trees
                || menu
                || rotate.is_some()
                || [
                    "--reshape",
                    "--outer",
                    "--gap",
                    "--margin",
                    "--visits",
                    "--routes",
                    "--couple",
                ]
                .iter()
                .any(|k| self.has(k))
            {
                return Err(
                    "select --tree and no rotation or exterior options with --companion".into(),
                );
            }
            let other = self.value("--companion", 0usize)?;
            return Ok(Box::new(windows.into_iter().flat_map(
                move |[first, last]| {
                    let w = Window {
                        first,
                        last,
                        ..base.clone()
                    };
                    let changes = if regroup {
                        terms::catalog(p, &tags, &lives, &w)
                            .into_iter()
                            .map(Some)
                            .collect::<Vec<_>>()
                    } else {
                        vec![w.trade]
                    };
                    let changes = std::rc::Rc::new(changes);
                    trees::paired(p, &tags, &lives, &w, tree, cap, other).flat_map(move |key| {
                        let changes = changes.clone();
                        (0..changes.len()).map(move |i| Window {
                            trade: changes[i],
                            ..key.clone()
                        })
                    })
                },
            )));
        }
        // Generate the Cartesian products for one interval at a time.
        let local = move |[first, last]: [usize; 2]| {
            let base = Window {
                first,
                last,
                ..base.clone()
            };
            let mut keys = vec![base.clone()];
            let removable = || {
                (first..=last).filter(|&id| {
                    p.ops[id - 512].code == Code::Copy
                        && tags[id] >> 31 != 0
                        && lives[id].1 + 511 <= last
                        && !base.remove.contains(&id)
                })
            };
            if trees {
                if !menu {
                    keys.clear();
                }
                keys.extend(trees::catalog(p, &tags, &lives, &base, tree, cap));
            }
            if sets {
                if !menu {
                    keys.clear();
                }
                let mut options =
                    routing::catalog(p, &tags, &lives, [first, last], subsets, exchange);
                options.retain(|a| !base.remove.iter().any(|&v| tags[v] == tags[a.source]));
                for (i, plan) in options.iter().enumerate() {
                    let w = Window {
                        readers: Some(plan.clone()),
                        ..base.clone()
                    };
                    let symbol = tags[plan.source];
                    if paired {
                        keys.extend(
                            options[..i]
                                .iter()
                                .filter(|a| {
                                    let other = tags[a.source];
                                    symbol != other
                                        && (!line || routing::same_line(symbol, other))
                                        && (!sum || routing::shared_sum(p, &lives, plan, a))
                                })
                                .map(|a| Window {
                                    second: Some(a.clone()),
                                    ..w.clone()
                                }),
                        );
                    }
                    if replace {
                        for id in removable().filter(|&v| tags[v] != symbol) {
                            let mut change = w.clone();
                            change.remove.push(id);
                            change.remove.sort_unstable();
                            keys.push(change);
                        }
                    }
                    if !paired && !replace {
                        keys.push(w);
                    }
                }
            }
            if n > 0 {
                let mut visits = vec![0usize; p.tiers.len()];
                for id in (first..=last).rev() {
                    let op = p.ops[id - 512];
                    if base.remove.contains(&id) || tags[op.a] >> 31 == 0 {
                        continue;
                    }
                    for u in [op.a, op.b]
                        .into_iter()
                        .take(1 + usize::from(op.code == Code::Mul))
                    {
                        if visits[u] >= n || lives[u].1 + 511 > last || base.remove.contains(&u) {
                            continue;
                        }
                        visits[u] += 1;
                        keys.push(Window {
                            birth: Some([u, id]),
                            ..base.clone()
                        });
                    }
                }
            }
            if self.has("--bypass") {
                for id in removable() {
                    let mut w = base.clone();
                    w.remove.push(id);
                    w.remove.sort_unstable();
                    keys.push(w);
                }
            }
            if regroup {
                let cases = if menu {
                    vec![base.clone()]
                } else {
                    std::mem::take(&mut keys)
                };
                for pair in terms::catalog(p, &tags, &lives, &base) {
                    keys.extend(cases.iter().map(|w| Window {
                        trade: Some(pair),
                        ..w.clone()
                    }));
                }
            }
            let (cases, reductions) = if forests {
                let cases = if menu {
                    vec![base.clone()]
                } else {
                    std::mem::take(&mut keys)
                };
                (
                    cases,
                    forest::catalog(p, &tags, &lives, &base, leaves, forest_cap, exports),
                )
            } else {
                (Vec::new(), Vec::new())
            };
            let reductions: Box<dyn Iterator<Item = forest::Forest>> = if two_outputs {
                Box::new(forest::pairs(reductions, &tags, axis))
            } else {
                Box::new(reductions.into_iter())
            };
            if self.has("--reshape") {
                let cases = if menu {
                    vec![base.clone()]
                } else {
                    std::mem::take(&mut keys)
                };
                for (id, &(_, end, readers)) in lives.iter().enumerate().take(last + 1).skip(first)
                {
                    if p.ops[id - 512].code != Code::Add
                        || readers != 1
                        || end + 511 > last
                        || p.ops[end - 1].code != Code::Add
                    {
                        continue;
                    }
                    for side in 0..=1 {
                        keys.extend(cases.iter().map(|w| Window {
                            rotate: Some([id, side]),
                            ..w.clone()
                        }));
                    }
                }
            }
            (keys, cases, reductions)
        };
        let routes = if self.has("--outer") {
            outside::collect(
                p,
                &windows,
                outside::Options {
                    highest: self.value("--outer", 0)?,
                    gap: self.value("--gap", 2)?,
                    margin: self.value("--margin", 0)?,
                    visits: self.value("--visits", 512)?,
                    couple: self.has("--couple"),
                    limit: self.value("--routes", 0)?,
                },
            )?
        } else {
            if ["--gap", "--margin", "--visits", "--routes", "--couple"]
                .iter()
                .any(|k| self.has(k))
            {
                return Err("set --outer to select exterior changes".into());
            }
            vec![vec![vec![]]; windows.len()]
        };
        Ok(Box::new(windows.into_iter().zip(routes).flat_map(
            move |(range, row)| {
                let (plans, cases, reductions) = local(range);
                let cases = std::rc::Rc::new(cases);
                row.into_iter()
                    .flat_map(move |outside| {
                        plans.clone().into_iter().map(move |w| Window {
                            outside: outside.clone(),
                            ..w
                        })
                    })
                    .chain(reductions.flat_map(move |f| {
                        let cases = cases.clone();
                        (0..cases.len()).map(move |i| Window {
                            forest: Some(f.clone()),
                            ..cases[i].clone()
                        })
                    }))
            },
        )))
    }
}
fn run() -> Result<(), String> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args.iter().any(|v| v == "--help") {
        print!("{HELP}");
        return Ok(());
    }
    let a = Args::parse(args.clone())?;
    let mut db = Archive::open()?;
    let parent = db.identify(match a.text("--parent", "seed") {
        "seed" => "f975e0d3ef376c5a",
        x => x,
    })?;
    let p = Program::parse(&db.fetch(&parent)?)?;
    let before = p.score();
    let mut best = before;
    let d = Limits::default();
    let cfg = Limits {
        lag: a.value("--lag", d.lag)?,
        levels: a.value("--levels", d.levels)?,
        keep: a.value("--keep", d.keep)?,
        beam: a.value("--beam", d.beam)?,
        budget: a.value("--budget", d.budget)?,
        seed: a.value("--seed", d.seed)?,
    };
    let mut ties = a.value("--ties", 0usize)?;
    if ties > 0 && !a.has("--submit") {
        return Err("use --submit with --ties".into());
    }
    let start = a.value("--start", 0usize)?;
    let count = a.value("--count", usize::MAX)?;
    let began = Instant::now();
    let mut keys = a.variants(&p)?.skip(start).take(count).peekable();
    let first = keys.next().ok_or("no trials selected")?;
    let expected = a.text("--expect", "");
    let packed = a.has("--pack");
    if a.has("--expect") && (!packed && keys.peek().is_some() || expected.len() < 8) {
        return Err("select one trial and a digest of at least eight characters".into());
    }
    let mut patterns = 0;
    let mut feasible = 0;
    let mut receipts = 0;
    let mut keys = std::iter::once(first).chain(keys);
    while let Some(w) = keys.next() {
        patterns += 1;
        let now = Instant::now();
        let (candidate, mut report) = if packed {
            pack::search_with_goal(
                &p,
                std::iter::once(w.clone()).chain(&mut keys),
                cfg,
                pack::Goal {
                    shorter: a.has("--short"),
                    skip_screen: a.has("--no-screen"),
                },
            )?
        } else {
            search(&p, &w, cfg)?
        };
        if let Some(q) = candidate {
            let ir = q.emit()?;
            let sha = sha256(&ir);
            if !sha.starts_with(expected) {
                return Err(format!("digest mismatch {sha}"));
            }
            let score = q.score();
            report["sha"] = json!(sha);
            feasible += 1;
            best = best.min(score);
            if a.has("--submit") && (score < before || score == before && q != p && ties > 0) {
                let note = if packed {
                    format!(
                    "Combine {} disjoint intervals from {} plans. {} changed product positions. Lag {}. Seed {}.",
                    report["selected"],report["tried"],report["moved"],cfg.lag,cfg.seed
                )
                } else {
                    format!(
                    "Reorder values {} through {}. Removed {:?}. Capture {:?}. Readers {:?} {:?}. Rotate {:?}. Outside {:?}. Lag {}. Seed {}.",
                    w.first, w.last, w.remove, w.birth, w.readers, w.second, w.rotate, w.outside, cfg.lag, cfg.seed
                )
                };
                let note = if a.has("--tree") {
                    format!(
                        "{note} Complete input supplier changes. {} to {} operations.",
                        p.ops.len(),
                        q.ops.len()
                    )
                } else {
                    note
                };
                let note = if let Some(pair) = w.trade {
                    if packed {
                        format!("{note} Exchanged output contributions.")
                    } else {
                        format!("{note} Exchanged contributions {pair:?}.")
                    }
                } else {
                    note
                };
                let note = if a.has("--forest") {
                    format!(
                        "{note} Rebuilt output forests with at most {} terms.",
                        a.text("--forest", "")
                    )
                } else {
                    note
                };
                let note = if a.has("--carry") {
                    let count = a.text("--carry", "");
                    let mode = if a.has("--require-carry") {
                        "Consume"
                    } else {
                        "Allow"
                    };
                    format!("{note} Pooled output terms. {mode} up to {count} spanning terms.")
                } else if a.has("--pool") {
                    format!("{note} Pooled output terms.")
                } else {
                    note
                };
                let r = db.submit(
                    &ir,
                    &parent,
                    "rust_layout",
                    &note,
                    now.elapsed().as_secs_f64(),
                )?;
                report["receipt"] = json!([r.status, r.seq]);
                receipts += 1;
                if score == before {
                    ties -= 1;
                }
            }
        } else if !expected.is_empty() {
            return Err("expected a schedule".into());
        }
        report["elapsed"] = json!(now.elapsed().as_secs_f64());
        println!("{report}");
    }
    println!(
        "{}",
        json!({"args":args,"parent":parent,"before":before,"best":best,"patterns":patterns,
        "feasible":feasible,"receipts":receipts,"elapsed":began.elapsed().as_secs_f64()})
    );
    Ok(())
}
fn main() {
    if let Err(e) = run() {
        eprintln!("{e}");
        std::process::exit(1);
    }
}
