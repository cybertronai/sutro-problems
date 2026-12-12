use crate::phase::Axis;
use std::collections::BTreeMap;
use std::str::FromStr;

pub const HELP: &str = r#"sutro-layout [MODE] [--parent best|SHA] [--seed 403655] [--count N]
              [--start N] [--submit] [--keep N] [--chain] [--expect SHA]

  --duplex       Replan a pair of rows or columns over whole dot products (default)
  --cross        Include permutations of intersections of row and column pairs
  --bridges      Rebuild all 32 input trees for a selected output mask
  --sums         Try phase changes and regroup additions in pairs of reductions
  --burst N      Compose N paired moves and repair nearby regions (feature repair)
  --tiles        Assign k independently across six tiles (feature reprice)

Pair selection uses --axis row|column|both, --pair I,J and --other I,J for cross.
All indices are zero-based. --wide also considers rows from different bands.
Bridge search accepts --level 0..6 or --mask M (decimal), plus --tries N,
--nodes N --loss N --all --pref N --mode 0..2 --flow N.
Duplex moves accept --slots 0..2 --extra Z. --control freezes output labels.
Reduction search accepts --out I --slots N --choices N --beam N --control.
Bursts accept --rounds N --rotate N --flow N --windows N and either
--width N --budget N or --fragment N --beam N --neutral --forks --delay N.
Tile search accepts --labels K,L,... or --width N, --horizon N --neutral
--support N --routes N --choices N --slack F --cutoff F --seconds F --lp
--min-tier N --age N --extra N and --strict. --ties prints unsuccessful cases.
Use --brief TEXT --status active|complete|paused|queued for the lane log.

The program prints JSON lines. --submit archives strict improvements.
--keep N also submits up to N equal-cost alternatives. --chain advances
after improvements only. --expect checks a reproduced SHA-256 prefix."#;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Mode {
    Duplex,
    Cross,
    Bridges,
    Sums,
    Burst,
    Tiles,
    Brief,
}
pub struct Args {
    pub argv: Vec<String>,
    pub mode: Mode,
    values: BTreeMap<String, String>,
    pub seed: u32,
    pub start: usize,
    pub count: usize,
    pub keep: usize,
    pub chain: bool,
    pub pair: Option<[usize; 2]>,
    pub other: Option<[usize; 2]>,
    pub labels: Option<Vec<usize>>,
}
fn labels(s: &str) -> Result<Vec<usize>, String> {
    let mut list = Vec::new();
    for token in s.split(',') {
        let x = token
            .parse::<usize>()
            .map_err(|_| format!("invalid index {token}"))?;
        if x >= 16 || list.contains(&x) {
            return Err("indices must be distinct and in 0..16".into());
        }
        list.push(x);
    }
    if list.len() < 2 {
        return Err("select at least two indices".into());
    }
    Ok(list)
}
impl Args {
    pub fn parse(argv: Vec<String>) -> Result<Self, String> {
        let mut mode = None;
        let mut values = BTreeMap::new();
        let mut items = argv.iter();
        while let Some(k) = items.next() {
            let name = k
                .strip_prefix("--")
                .ok_or_else(|| format!("unexpected argument {k}"))?;
            let solver = match name {
                "duplex" => Some(Mode::Duplex),
                "cross" => Some(Mode::Cross),
                "bridges" => Some(Mode::Bridges),
                "sums" => Some(Mode::Sums),
                "burst" => Some(Mode::Burst),
                "tiles" => Some(Mode::Tiles),
                "brief" => Some(Mode::Brief),
                _ => None,
            };
            if let Some(method) = solver {
                if mode.replace(method).is_some() {
                    return Err("select only one search mode".into());
                }
            }
            let v = match name {
                "duplex" | "cross" | "bridges" | "sums" | "tiles" | "submit" | "chain"
                | "control" | "ties" | "wide" | "forks" | "all" | "lp" | "strict" | "neutral" => {
                    String::new()
                }
                "parent" | "axis" | "pair" | "other" | "labels" | "status" | "expect" | "brief"
                | "seconds" | "slack" | "cutoff" | "pref" | "seed" | "start" | "count" | "keep"
                | "burst" | "rounds" | "slots" | "extra" | "windows" | "budget" | "beam"
                | "fragment" | "width" | "flow" | "rotate" | "level" | "mask" | "nodes"
                | "mode" | "tries" | "loss" | "choices" | "out" | "horizon" | "routes"
                | "support" | "min-tier" | "age" | "delay" => {
                    let s = items
                        .next()
                        .filter(|s| !s.starts_with("--"))
                        .ok_or_else(|| format!("missing value for {k}"))?;
                    if !matches!(
                        name,
                        "parent"
                            | "axis"
                            | "pair"
                            | "other"
                            | "labels"
                            | "status"
                            | "expect"
                            | "brief"
                            | "seconds"
                            | "slack"
                            | "cutoff"
                            | "pref"
                    ) {
                        s.parse::<u32>()
                            .map_err(|_| format!("expected integer for {k}"))?;
                    }
                    s.clone()
                }
                _ => return Err(format!("unknown option {k}")),
            };
            if values.insert(name.to_owned(), v).is_some() {
                return Err(format!("repeated option {k}"));
            }
        }
        let mode = mode.unwrap_or(Mode::Duplex);
        let pair = |key: &str| {
            values
                .get(key)
                .map(|v| {
                    let p = labels(v)?;
                    if p.len() != 2 || p[0] >= p[1] {
                        return Err(format!("--{key} needs two increasing indices"));
                    }
                    Ok([p[0], p[1]])
                })
                .transpose()
        };
        let mut a = Self {
            argv,
            mode,
            seed: 0,
            start: 0,
            count: 0,
            keep: 0,
            chain: false,
            pair: pair("pair")?,
            other: pair("other")?,
            labels: values.get("labels").map(|v| labels(v)).transpose()?,
            values,
        };
        a.seed = a.number("seed", 403655) as u32;
        a.start = a.number("start", 0);
        a.count = a.number("count", if mode == Mode::Burst { 1 } else { usize::MAX });
        a.keep = a.number("keep", 0);
        a.chain = a.has("chain");
        if !matches!(a.text("axis", "both"), "row" | "column" | "both") {
            return Err("unknown axis".into());
        }
        if a.number("extra", 0) > 30
            || a.number("loss", 0) > 10000
            || a.number("slots", 0) > 2
            || a.number("out", 0) > 15
            || a.number("delay", 0) > 7
            || a.number("level", 1) > 6
            || a.number("mask", 0) > 65535
            || a.number("mode", 2) > 2
            || a.number("flow", 0) > 30
            || a.number("rounds", 1) == 0
            || a.number("choices", 3) == 0
            || a.number("beam", 48) == 0
            || a.number("routes", 2) == 0
            || a.number("tries", 1) == 0
            || a.number("nodes", 12) == 0
            || a.number("burst", 0) > 91
        {
            return Err("invalid search setting, see --help".into());
        }
        if mode == Mode::Cross && (a.has("control") || a.has("wide")) {
            return Err("cross mode uses within-band pairs and an active intersection".into());
        }
        if mode != Mode::Tiles && a.labels.is_some() {
            return Err("--labels requires --tiles".into());
        }
        if a.other.is_some() && mode != Mode::Cross {
            return Err("--other requires --cross".into());
        }
        if mode == Mode::Tiles && !(2..=16).contains(&a.number("width", 4)) {
            return Err("tile width outside 2..16".into());
        }
        if matches!(mode, Mode::Burst | Mode::Tiles)
            && (a.pair.is_some() || a.has("axis") || a.has("wide"))
        {
            return Err("select individual pairs in duplex, bridges, sums or cross mode".into());
        }
        if a.has("flow") && !matches!(mode, Mode::Bridges | Mode::Burst) {
            return Err("--flow requires --bridges or --burst".into());
        }
        if a.has("mask") && (mode != Mode::Bridges || a.has("control") && a.number("mask", 0) != 0)
        {
            return Err("--mask requires --bridges and a control uses mask zero".into());
        }
        if mode == Mode::Burst {
            if a.has("fragment") {
                if !(3..=24).contains(&a.number("fragment", 0)) {
                    return Err("fragment width must be in 3..=24".into());
                }
            } else if a.has("neutral") || a.has("delay") || a.has("forks") {
                return Err("neutral, delayed and fork repairs require --fragment".into());
            } else if !(5..=64).contains(&a.number("width", 19)) {
                return Err("window width must be in 5..=64".into());
            }
        }
        if let Some(v) = a.values.get("expect") {
            if v.len() < 8 || v.len() > 64 || !v.chars().all(|c| c.is_ascii_hexdigit()) {
                return Err("expected SHA prefix of length 8..64".into());
            }
        }
        Ok(a)
    }
    pub fn has(&self, k: &str) -> bool {
        self.values.contains_key(k)
    }
    pub fn text<'a>(&'a self, k: &str, d: &'a str) -> &'a str {
        self.values.get(k).map_or(d, String::as_str)
    }
    pub fn number(&self, k: &str, d: usize) -> usize {
        self.values
            .get(k)
            .map_or(d, |v| v.parse().expect("validated integer"))
    }
    pub fn value<T: FromStr>(&self, k: &str, d: T) -> Result<T, String> {
        self.values
            .get(k)
            .map_or(Ok(d), |v| v.parse().map_err(|_| format!("invalid --{k}")))
    }
    pub fn allows(&self, axis: Axis) -> bool {
        let side = self.text("axis", "both");
        side == "both" || side == axis.name()
    }
}
