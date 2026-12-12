//! Native DP process protocol, including the two solvers used by hybrid.
use crate::assemble::{Candidate, Patch, Row, INPUTS};
use crate::ties::Ties;
use serde_json::{json, Value};
use std::fmt::Write as _;
use std::io::Write as _;
use std::path::Path;
use std::process::{Command, Stdio};
use sutro16::{Code, Op, Program};

#[derive(Debug, Clone)]
pub struct Job {
    pub engine: String,
    pub budget: i32,
    pub band: i32,
    pub scratch: i32,
    pub top: i32,
    pub mode: i32,
    pub eager: i32,
    pub seed: u32,
    pub extra: i32,
    pub width: usize,
    pub radius: i32,
    pub minimum: i32,
    pub span: i32,
    pub family: i32,
    pub sample: usize,
    pub maxloss: i32,
    pub jitter: i32,
    pub arity: i32,
    pub pressure: i32,
    pub reach: i32,
    pub route: i32,
    pub drift: i32,
    pub mutable: i32,
    pub native_budget: i32,
    pub native_band: i32,
    pub native_weight: i32,
    pub native_stage: i32,
    pub native_fixed: i32,
    pub native_forest: i32,
    pub native_speed: i32,
    pub neutral: usize,
    pub stride: usize,
    pub offset: usize,
}
impl Default for Job {
    fn default() -> Self {
        Self {
            engine: "bridges".into(),
            budget: 47000,
            band: 22,
            scratch: 3,
            top: 7,
            mode: 1903,
            eager: 1,
            seed: 721,
            extra: 3,
            width: 39,
            radius: 4,
            minimum: 1,
            span: 50,
            family: 7,
            sample: 0,
            maxloss: 3,
            jitter: 0,
            arity: 2,
            pressure: 0,
            reach: 26,
            route: 0,
            drift: 0,
            mutable: 3,
            native_budget: 35000,
            native_band: 17,
            native_weight: 55,
            native_stage: 1,
            native_fixed: 0,
            native_forest: 0,
            native_speed: 6,
            neutral: 0,
            stride: 5,
            offset: 0,
        }
    }
}

pub struct Request {
    pub data: String,
    pub starts: usize,
    pub rng: Ties,
}

impl Job {
    pub fn engine(&self) -> &str {
        &self.engine
    }
    pub fn validate(&self) -> Result<(), String> {
        if !matches!(
            self.engine(),
            "deadlines" | "pressure" | "bridges" | "hybrid"
        ) {
            return Err(format!("unknown kernel {}", self.engine));
        }
        if !(2..=63).contains(&self.width)
            || self.seed > i32::MAX as u32
            || self.stride == 0
            || self.budget <= 0
            || self.band < 0
            || self.scratch <= 0
            || self.scratch > 4
            || self.top <= 0
            || self.top >= 32
            || (self.mode & 96 != 0 && self.top > 7)
            || (self.mode & 12288 != 0 && self.mode & 1792 != 0)
        {
            return Err("invalid schedule parameters".into());
        }
        if (self.pressure != 0 && !matches!(self.engine(), "pressure" | "hybrid"))
            || (self.pressure == 0 && (self.engine() == "pressure" || self.route > 0))
            || (self.pressure != 0 && (self.drift != 0 || self.arity > 2))
            || (self.route > 0 && self.arity != 2)
            || !(0..=3).contains(&self.pressure)
            || (self.engine() != "deadlines" && self.pressure == 0 && self.arity + self.drift < 2)
        {
            return Err("incompatible region settings".into());
        }
        Ok(())
    }
    pub fn request(&self, p: &Program) -> Result<Request, String> {
        self.validate()?;
        let mut rng = Ties::new(self.seed);
        let mut data = pack(p);
        if self.engine() == "hybrid" {
            data.extend_from_within(..);
        }
        writeln!(
            &mut data,
            "{} {} {} {} {} {} {} {}",
            self.budget,
            self.band,
            self.scratch,
            self.top,
            self.mode,
            self.eager,
            self.seed,
            self.extra
        )
        .unwrap();
        let mut starts = 0;
        if self.engine() == "deadlines" {
            let mut list: Vec<_> = ((INPUTS + self.offset)..=p.tiers.len() - self.width)
                .step_by(self.stride)
                .collect();
            rng.shuffle(&mut list);
            if self.sample != 0 {
                list.truncate(self.sample);
            }
            starts = list.len();
            writeln!(&mut data, "{starts}").unwrap();
            for st in list {
                writeln!(&mut data, "{st} {}", st + self.width).unwrap();
            }
        } else {
            if self.engine() == "hybrid" {
                writeln!(
                    &mut data,
                    "{} {} {} {} {} {} {} {} {}",
                    self.mutable,
                    self.native_budget,
                    self.native_band,
                    self.native_weight,
                    self.native_stage,
                    self.native_fixed,
                    self.native_forest,
                    self.native_speed,
                    self.pressure
                )
                .unwrap();
            }
            writeln!(
                &mut data,
                "{} {} {} {} {} {} {} {} {}",
                self.width,
                self.radius,
                self.minimum,
                self.span,
                self.family,
                self.sample,
                self.maxloss,
                self.jitter,
                self.arity
            )
            .unwrap();
            if self.pressure != 0 {
                if self.engine() == "pressure" {
                    writeln!(&mut data, "{}", self.pressure).unwrap();
                }
                writeln!(&mut data, "{} {}", self.reach, self.route).unwrap();
            } else {
                writeln!(&mut data, "{}", self.drift).unwrap();
            }
        }
        Ok(Request { data, starts, rng })
    }
    pub fn parse(&self, p: &Program, result: &str) -> Result<Vec<Candidate>, String> {
        let mut lines = result.lines();
        let mut options = Vec::new();
        let lives = p.lives();
        while let Some(header) = lines.next() {
            let seq = options.len();
            if self.engine() == "deadlines" {
                let mut changes = Vec::new();
                let (patch, gain) = read_patch(header, &mut lines, seq, &mut changes)?;
                options.push(Candidate::from_parts(
                    gain,
                    changes,
                    None,
                    vec![patch],
                    &lives,
                )?);
                continue;
            }
            let mut items = header.split_ascii_whitespace();
            if number(&mut items)? != seq {
                return Err("out-of-order option".into());
            }
            let variable = self.pressure != 0 || self.engine() == "hybrid";
            let count = if variable { number(&mut items)? } else { 2 };
            if count > 3 {
                return Err("too many repair regions".into());
            }
            let route = if self.route != 0 {
                Some((number(&mut items)?, number(&mut items)?))
            } else {
                None
            };
            let mut changes = Vec::new();
            for _ in 0..self.arity {
                changes.push((number(&mut items)?, number(&mut items)?));
            }
            let gain = signed(&mut items)?;
            if items.next().is_some() {
                return Err(format!("malformed header {header}"));
            }
            let mut patches = Vec::with_capacity(count);
            for j in 0..count {
                let idx = seq * (if variable { 3 } else { 2 }) + j;
                let entry = lines.next().ok_or("missing patch")?;
                patches.push(read_patch(entry, &mut lines, idx, &mut changes)?.0);
            }
            options.push(Candidate::from_parts(
                gain, changes, route, patches, &lives,
            )?);
        }
        Ok(options)
    }
    pub fn stats(&self, req: &Request, raw: &str, options: usize) -> Result<Value, String> {
        let m: Vec<u64> = raw
            .split_ascii_whitespace()
            .map(|x| x.parse::<u64>())
            .collect::<Result<_, _>>()
            .map_err(|_| format!("malformed kernel report {raw}"))?;
        let (starts, x) = if self.engine() == "deadlines" {
            (req.starts as u64, &m[..])
        } else {
            (*m.first().ok_or("missing counters")?, &m[1..])
        };
        if x.len() < 4 || x[3] != options as u64 {
            return Err(format!("inconsistent kernel report {raw}"));
        }
        Ok(
            json!({"proposals":starts,"tried":x[0],"expanded":x[1],"truncated":x[2],"found":x[3],
                  "forest_trials":x.get(4),"forest_used":x.get(5)}),
        )
    }
}

pub fn pack(p: &Program) -> String {
    let mut s = String::with_capacity(175000);
    writeln!(&mut s, "{}", p.tiers.len()).unwrap();
    for z in &p.tiers[..INPUTS] {
        writeln!(&mut s, "-1 -1 -1 {z}").unwrap();
    }
    for (op, &z) in p.ops.iter().zip(&p.tiers[INPUTS..]) {
        let (code, b) = match op.code {
            Code::Copy => (0, -1),
            Code::Mul => (1, op.b as i32),
            Code::Add => (2, op.b as i32),
        };
        writeln!(&mut s, "{code} {} {b} {z}", op.a).unwrap();
    }
    for (i, &v) in p.outputs.iter().enumerate() {
        if i > 0 {
            s.push(' ');
        }
        write!(&mut s, "{v}").unwrap();
    }
    s.push('\n');
    s
}

fn signed(tokens: &mut std::str::SplitAsciiWhitespace<'_>) -> Result<i32, String> {
    tokens
        .next()
        .ok_or("missing number")?
        .parse()
        .map_err(|_| "invalid integer".into())
}
fn number(tokens: &mut std::str::SplitAsciiWhitespace<'_>) -> Result<usize, String> {
    tokens
        .next()
        .ok_or("missing number")?
        .parse()
        .map_err(|_| "invalid unsigned value".into())
}
fn read_patch(
    header: &str,
    lines: &mut std::str::Lines<'_>,
    idx: usize,
    changes: &mut Vec<(usize, usize)>,
) -> Result<(Patch, i32), String> {
    let mut fields = header.split_ascii_whitespace();
    if number(&mut fields)? != idx {
        return Err(format!("out-of-order patch {header}"));
    }
    let start = number(&mut fields)?;
    let end = number(&mut fields)?;
    let before = number(&mut fields)?;
    let field = signed(&mut fields)?;
    let mut nchanges = number(&mut fields)?;
    let mut charge = number(&mut fields)?;
    let mut nops = number(&mut fields)?;
    // The tree kernel returns two search counters and a support flag. Its
    // external assignments are fixed, so the local price needs no offset.
    let gain = if let Some(extra) = fields.next() {
        if charge != 1 {
            return Err("unsupported tree region".into());
        }
        charge = nops;
        nops = extra.parse().map_err(|_| "bad native row count")?;
        nchanges = 0;
        before as i32 - charge as i32
    } else {
        field
    };
    if nops > 2000 || nchanges > 256 || fields.next().is_some() {
        return Err("invalid row count".into());
    }
    for _ in 0..nchanges {
        let mut items = lines
            .next()
            .ok_or("missing tier change")?
            .split_ascii_whitespace();
        changes.push((number(&mut items)?, number(&mut items)?));
    }
    let mut rows = Vec::with_capacity(nops);
    for _ in 0..nops {
        let mut items = lines
            .next()
            .ok_or("missing operation")?
            .split_ascii_whitespace();
        let id = number(&mut items)?;
        let typ = number(&mut items)?;
        let a = number(&mut items)?;
        let arg = signed(&mut items)?;
        let tier = number(&mut items)?;
        let (code, b) = match (typ, arg) {
            (0, -1) => (Code::Copy, a),
            (1, 0..) => (Code::Mul, arg as usize),
            (2, 0..) => (Code::Add, arg as usize),
            _ => return Err(format!("bad operation type {typ}, argument {arg}")),
        };
        if !(1..32).contains(&tier) || items.next().is_some() {
            return Err("bad destination tier".into());
        }
        rows.push(Row {
            id,
            op: Op { code, a, b },
            tier,
        });
    }
    Ok((
        Patch {
            start,
            end,
            charge,
            rows,
        },
        gain,
    ))
}

pub fn invoke(path: &Path, input: &str) -> Result<(String, String), String> {
    let mut child = Command::new(path)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("{}: {e}", path.display()))?;
    let write = child.stdin.take().unwrap().write_all(input.as_bytes());
    let result = child.wait_with_output().map_err(|e| e.to_string())?;
    let log = String::from_utf8_lossy(&result.stderr).to_string();
    if !result.status.success() {
        return Err(format!("native kernel exited {}: {log}", result.status));
    }
    write.map_err(|e| e.to_string())?;
    let out = String::from_utf8(result.stdout).map_err(|e| e.to_string())?;
    Ok((out, log))
}
