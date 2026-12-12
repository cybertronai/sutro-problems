use std::{cmp::Reverse, collections::BinaryHeap, fmt::Write};

pub const INPUTS: usize = 512;
pub const OUTPUTS: usize = 256;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Code {
    Copy,
    Mul,
    Add,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Op {
    pub code: Code,
    pub a: usize,
    pub b: usize,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Program {
    pub ops: Vec<Op>,
    pub tiers: Vec<usize>,
    pub outputs: Vec<usize>,
}

fn address(text: &str) -> Result<usize, String> {
    match text.trim().parse::<usize>() {
        Ok(v) if v > 0 => Ok(v),
        _ => Err(format!("invalid physical address {text}")),
    }
}
fn tier(x: usize) -> usize {
    (x - 1).isqrt() + 1
}

impl Program {
    pub fn parse(text: &str) -> Result<Self, String> {
        let mut lines = text
            .split([';', '\n'])
            .map(str::trim)
            .filter(|s| !s.is_empty());
        let head = lines.next().ok_or("missing inputs")?;
        let tail = lines.next_back().ok_or("missing outputs")?;
        let mut table = vec![usize::MAX; 1024];
        let mut high = std::collections::HashMap::new();
        let mut tiers = Vec::with_capacity(11520);
        let mut ops = Vec::with_capacity(11008);
        let record = |table: &mut Vec<usize>,
                      high: &mut std::collections::HashMap<usize, usize>,
                      x: usize,
                      v: usize| {
            if x < table.len() {
                std::mem::replace(&mut table[x], v)
            } else {
                high.insert(x, v).unwrap_or(usize::MAX)
            }
        };
        let read =
            |table: &Vec<usize>, high: &std::collections::HashMap<usize, usize>, x: usize| {
                let v = if x < table.len() {
                    table[x]
                } else {
                    *high.get(&x).unwrap_or(&usize::MAX)
                };
                if v == usize::MAX {
                    Err(format!("address {x} read before it was written"))
                } else {
                    Ok(v)
                }
            };
        for s in head.split(',') {
            let x = address(s)?;
            if record(&mut table, &mut high, x, tiers.len()) != usize::MAX {
                return Err("duplicate input address".into());
            }
            tiers.push(tier(x));
        }
        if tiers.len() != INPUTS {
            return Err("expected 512 inputs".into());
        }
        for line in lines {
            let (opcode, items) = line
                .split_once(char::is_whitespace)
                .ok_or("missing operands")?;
            let code = match opcode {
                "copy" => Code::Copy,
                "mul" => Code::Mul,
                "add" => Code::Add,
                _ => return Err(format!("unsupported classical operation {opcode}")),
            };
            let mut list = items.split(',');
            let dst = address(list.next().ok_or("missing destination")?)?;
            let x = address(list.next().ok_or("missing source")?)?;
            let y = list.next().map(address).transpose()?;
            if list.next().is_some() || (y.is_some() && code == Code::Copy) {
                return Err("unexpected operand".into());
            }
            let (a, b) = match y {
                Some(y) => (x, y),
                None if code == Code::Copy => (x, x),
                None => (dst, x),
            };
            let a = read(&table, &high, a)?;
            let b = if code == Code::Copy {
                a
            } else {
                read(&table, &high, b)?
            };
            ops.push(Op { code, a, b });
            record(&mut table, &mut high, dst, tiers.len());
            tiers.push(tier(dst));
        }
        let outputs = tail
            .split(',')
            .map(|s| read(&table, &high, address(s)?))
            .collect::<Result<Vec<_>, String>>()?;
        if outputs.len() != OUTPUTS {
            return Err("expected 256 output addresses".into());
        }
        Ok(Self {
            ops,
            tiers,
            outputs,
        })
    }

    fn validate(&self) -> Result<(), String> {
        if self.outputs.len() != OUTPUTS
            || self.tiers.len() != INPUTS + self.ops.len()
            || self.tiers.contains(&0)
        {
            return Err("invalid IR shape or tier".into());
        }
        for (i, op) in self.ops.iter().enumerate() {
            if op.a >= INPUTS + i || (op.code != Code::Copy && op.b >= INPUTS + i) {
                return Err(format!("forward dependency at {i}"));
            }
        }
        if self.outputs.iter().any(|&v| v >= self.tiers.len()) {
            return Err("invalid output identity".into());
        }
        Ok(())
    }

    pub fn lives(&self) -> Vec<(usize, usize, usize)> {
        let mut lifetimes = (0..self.tiers.len())
            .map(|i| {
                let t = i.saturating_sub(INPUTS - 1);
                (t, t, 0)
            })
            .collect::<Vec<_>>();
        let mut seen = |v: usize, t: usize| {
            lifetimes[v].1 = t;
            lifetimes[v].2 += 1;
        };
        for (i, op) in self.ops.iter().enumerate() {
            seen(op.a, i + 1);
            if op.code != Code::Copy {
                seen(op.b, i + 1)
            }
        }
        for &v in &self.outputs {
            seen(v, self.ops.len() + 1)
        }
        lifetimes
    }

    pub fn score(&self) -> usize {
        let fees = &self.tiers;
        let mut total = self.outputs.iter().map(|&v| fees[v]).sum::<usize>();
        for op in &self.ops {
            total += fees[op.a];
            if op.code != Code::Copy {
                total += fees[op.b]
            }
        }
        total
    }

    /// The low 16 bits encode an exact subset of inner indices for one
    /// output. All coefficients are one. Multiplying two inputs must match
    /// their contracted index, and adding overlapping subsets is invalid.
    pub fn tags(&self) -> Result<Vec<u32>, String> {
        self.validate()?;
        const RAW: u32 = 1 << 31;
        let mut tags = Vec::with_capacity(self.tiers.len());
        tags.extend((0..INPUTS as u32).map(|i| RAW | i));
        for (i, op) in self.ops.iter().enumerate() {
            let a = tags[op.a];
            let tag = match op.code {
                Code::Copy => a,
                Code::Mul => {
                    let b = tags[op.b];
                    let (l, r) = (a.min(b), a.max(b));
                    if !(RAW..RAW + 256).contains(&l)
                        || !(RAW + 256..RAW + 512).contains(&r)
                        || l % 16 != (r - RAW - 256) / 16
                    {
                        return Err(format!("invalid matrix product at {i}"));
                    }
                    (((l - RAW) / 16 * 16 + r % 16) << 16) | (1 << (l % 16))
                }
                Code::Add => {
                    let b = tags[op.b];
                    if a & RAW != 0 || a >> 16 != b >> 16 || a & b & 0xffff != 0 {
                        return Err(format!("invalid partial sum at {i}"));
                    }
                    a | b
                }
            };
            tags.push(tag);
        }
        for (i, &v) in self.outputs.iter().enumerate() {
            if tags[v] != ((i as u32) << 16) | 0xffff {
                return Err(format!("invalid result at output {i}"));
            }
        }
        Ok(tags)
    }

    pub fn verify(&self) -> Result<usize, String> {
        self.tags()?;
        Ok(self.score())
    }

    /// Sort starts by definition and reclaim the lowest available address
    /// on the last read, including an operand consumed by the new write.
    pub fn addresses(&self) -> Result<Vec<usize>, String> {
        self.validate()?;
        let lives = self.lives();
        let n = lives.len();
        let mut assignment = vec![0; n];
        let mut ends = vec![n; self.ops.len() + 2];
        let mut links = vec![n; n];
        let highest = self.tiers.iter().copied().max().unwrap_or(1);
        if highest > 1_000_000 {
            return Err("unsupported address tier for coloring".into());
        }
        let mut free = vec![BinaryHeap::<Reverse<usize>>::new(); highest + 1];
        let mut next = (0..=highest)
            .map(|z| z.saturating_sub(1).pow(2) + 1)
            .collect::<Vec<_>>();
        let mut peak = 0;
        let mut inputs = std::array::from_fn::<_, INPUTS, _>(|i| i);
        inputs.sort_unstable_by_key(|&v| (lives[v].1, v));
        for v in inputs.into_iter().chain(INPUTS..n) {
            let (start, end, reads) = lives[v];
            if start > 0 {
                let mut i = ends[start];
                while i != n {
                    free[self.tiers[i]].push(Reverse(assignment[i]));
                    i = links[i];
                }
            }
            if reads == 0 {
                continue;
            }
            let z = self.tiers[v];
            let addr = if let Some(Reverse(a)) = free[z].pop() {
                a
            } else if next[z] <= z * z {
                let a = next[z];
                next[z] += 1;
                a
            } else {
                return Err(format!("tier {z} exceeds capacity at {start}"));
            };
            peak = peak.max(addr);
            assignment[v] = addr;
            links[v] = ends[end];
            ends[end] = v;
        }
        for a in &mut assignment {
            if *a == 0 {
                peak += 1;
                *a = peak
            }
        }
        Ok(assignment)
    }

    pub fn emit(&self) -> Result<String, String> {
        let a = self.addresses()?;
        let mut out = String::with_capacity(128000);
        fn line(out: &mut String, items: impl Iterator<Item = usize>) {
            for (j, v) in items.enumerate() {
                if j != 0 {
                    out.push(',')
                }
                write!(out, "{v}").unwrap();
            }
            out.push('\n');
        }
        line(&mut out, a[..INPUTS].iter().copied());
        for (i, op) in self.ops.iter().enumerate() {
            let dst = a[INPUTS + i];
            let src = a[op.a];
            match op.code {
                Code::Copy => writeln!(out, "copy {dst},{src}"),
                Code::Mul => writeln!(out, "mul {dst},{src},{}", a[op.b]),
                Code::Add => writeln!(out, "add {dst},{src},{}", a[op.b]),
            }
            .unwrap();
        }
        line(&mut out, self.outputs.iter().map(|&i| a[i]));
        Ok(out)
    }
}
