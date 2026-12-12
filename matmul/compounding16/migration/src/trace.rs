//! Locate all points where a dot reduction has exactly one live partial.
//! The k-bit mask of a partial specifies its meaning, independent of order.
use sutro16::{Code, Program};
pub const N: usize = 512;
pub const RAW: u32 = 1 << 31;
pub const X: usize = usize::MAX;
pub const TIERS: usize = 32;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Axis {
    Row,
    Column,
}
impl Axis {
    pub fn output(self, i: usize, l: usize) -> usize {
        match self {
            Self::Row => i * 16 + l,
            Self::Column => l * 16 + i,
        }
    }
    pub fn input(self, i: usize, k: usize) -> usize {
        match self {
            Self::Row => i * 16 + k,
            Self::Column => 256 + k * 16 + i,
        }
    }
    pub fn name(self) -> &'static str {
        if self == Self::Row {
            "row"
        } else {
            "col"
        }
    }
}
#[derive(Clone, Copy, Debug)]
pub struct Port {
    pub v: usize,
    pub b: bool,
    pub src: usize,
}
impl Port {
    pub fn new(p: &Program, v: usize, src: usize) -> Self {
        let op = p.ops[v - N];
        debug_assert!(op.a == src || op.b == src);
        Self {
            v,
            b: op.b == src,
            src,
        }
    }
    pub fn set(self, p: &mut Program, new: usize) {
        let op = &mut p.ops[self.v - N];
        let field = if self.b { &mut op.b } else { &mut op.a };
        debug_assert_eq!(*field, self.src);
        *field = new
    }
}
pub type Life = (usize, usize, usize);
pub struct Trace<'a> {
    pub p: &'a Program,
    pub life: Vec<Life>,
    pub tags: Vec<u32>,
    pub free: Vec<[i8; TIERS]>,
    pub aliases: Vec<Vec<usize>>,
    pub terms: Vec<[usize; 16]>,
    /// Whether a reduction contains unary relay instructions.
    pub relayed: [bool; 256],
    /// For each output and number of collected products, the single partial, when one exists.
    pub cut: Vec<[usize; 17]>,
}
impl<'a> Trace<'a> {
    pub fn new(p: &'a Program) -> Result<Self, String> {
        let tags = p.tags()?;
        let life = p.lives();
        let mut cut = vec![[X; 17]; 256];
        let mut terms = vec![[X; 16]; 256];
        let mut relayed = [false; 256];
        let mut count = [0i32; 256];
        let mut aliases = vec![vec![]; N];
        let mut free = vec![[0i8; TIERS]; p.ops.len() + 2];
        for (z, item) in free[0].iter_mut().enumerate().skip(1) {
            *item = (2 * z - 1) as i8
        }
        for (v, &(a, b, w)) in life.iter().enumerate() {
            let z = p.tiers[v];
            if w == 0 || z >= TIERS || a >= b {
                return Err("unsupported lifetime".into());
            }
            free[a][z] -= 1;
            free[b][z] += 1;
            if tags[v] & RAW != 0 {
                aliases[(tags[v] & 511) as usize].push(v);
                continue;
            }
            if w != 1 {
                return Err("requires single-use partials".into());
            }
            let g = (tags[v] >> 16) as usize;
            let mask = tags[v] & 65535;
            match p.ops[v - N].code {
                Code::Mul => {
                    count[g] += 1;
                    terms[g][mask.trailing_zeros() as usize] = v;
                }
                Code::Add => count[g] -= 1,
                // A relay retires one version and produces the next. The
                // number of live partial results is unchanged.
                Code::Copy => relayed[g] = true,
            }
            if count[g] == 1 {
                cut[g][mask.count_ones() as usize] = v
            }
        }
        for g in 0..256 {
            if count[g] != 1 || cut[g][16] != p.outputs[g] || terms[g].contains(&X) {
                return Err("unsupported product grouping".into());
            }
        }
        for t in 1..free.len() {
            let before = free[t - 1];
            for (z, slot) in free[t].iter_mut().enumerate().skip(1) {
                *slot += before[z];
                if *slot < 0 {
                    return Err("input over capacity".into());
                }
            }
        }
        Ok(Self {
            p,
            tags,
            life,
            aliases,
            relayed,
            terms,
            cut,
            free,
        })
    }
    /// Map a product-rank band back to SSA ids after local insertions.
    pub fn region(&self, band: Option<(usize, usize)>) -> std::ops::Range<usize> {
        let Some((lo, hi)) = band else {
            return N..self.p.tiers.len();
        };
        let mut start = N;
        let mut rank = 0;
        for (i, op) in self.p.ops.iter().enumerate() {
            if op.code != Code::Mul {
                continue;
            }
            if rank == lo {
                start = N + i;
            }
            if rank == hi {
                return start..N + i;
            }
            rank += 1;
        }
        start..self.p.tiers.len()
    }
    pub fn port(&self, g: usize, k: usize, raw: usize) -> Port {
        let v = self.terms[g][k];
        let op = self.p.ops[v - N];
        let label = RAW | raw as u32;
        let src = if self.tags[op.a] == label { op.a } else { op.b };
        debug_assert_eq!(self.tags[src], label);
        Port::new(self.p, v, src)
    }
    pub fn consumer(&self, v: usize) -> Port {
        Port::new(self.p, self.life[v].1 + N - 1, v)
    }
    /// Cost of deleting one old product use and keeping a new supplier.
    /// If this was a copy's only use its source read also disappears.
    fn dropped(&self, mut src: usize, new: usize) -> i32 {
        let mut cost = self.p.tiers[src] as i32;
        while src >= N && src != new && self.life[src].2 == 1 {
            let op = self.p.ops[src - N];
            debug_assert!(op.code == Code::Copy);
            src = op.a;
            cost += self.p.tiers[src] as i32;
        }
        cost
    }
    pub fn supply(
        &self,
        raw: usize,
        old: Port,
        target: usize,
        extend: usize,
    ) -> Option<(i32, usize)> {
        let tick = self.life[target].0;
        self.aliases[raw]
            .iter()
            .copied()
            .filter(|&v| {
                let (a, b, _) = self.life[v];
                a < tick
                    && (b >= tick
                        || (tick - b <= extend
                            && self.free[b..tick].iter().all(|f| f[self.p.tiers[v]] > 0)))
            })
            .map(|v| (self.p.tiers[v] as i32 - self.dropped(old.src, v), v))
            .min_by_key(|&(cost, v)| (cost, v != old.src, v))
    }
}
/// Remove captures with no downstream demand and compact immutable definitions.
pub fn compact(mut p: Program) -> Result<Program, String> {
    let mut ids = vec![X; p.tiers.len()];
    let mut live = vec![false; p.tiers.len()];
    for &v in &p.outputs {
        live[v] = true
    }
    for (i, op) in p.ops.iter().enumerate().rev() {
        if live[i + N] {
            live[op.a] = true;
            live[op.b] = true
        } else if op.code != Code::Copy {
            return Err("dropped arithmetic".into());
        }
    }
    for (i, item) in ids[..N].iter_mut().enumerate() {
        *item = i
    }
    let mut n = 0;
    for i in 0..p.ops.len() {
        if !live[i + N] {
            continue;
        }
        let mut op = p.ops[i];
        op.a = ids[op.a];
        op.b = ids[op.b];
        if op.a == X || op.b == X {
            return Err("non-topological update".into());
        }
        ids[i + N] = n + N;
        p.ops[n] = op;
        p.tiers[n + N] = p.tiers[i + N];
        n += 1
    }
    p.ops.truncate(n);
    p.tiers.truncate(n + N);
    for o in &mut p.outputs {
        *o = ids[*o]
    }
    Ok(p)
}

/// The independent polynomial interpreter keeps monomials in operand
/// order. The shared tag check accepts either order, so enforce A then B
/// here as well when raw alias choices have changed.
pub fn ordered(p: &Program) -> Result<usize, String> {
    let tags = p.tags()?;
    for (i, op) in p.ops.iter().enumerate() {
        if op.code == Code::Mul && (tags[op.a] >= RAW + 256 || tags[op.b] < RAW + 256) {
            return Err(format!("ordered A,B product required at {i}"));
        }
    }
    Ok(p.score())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn reversed_operands_are_rejected() {
        let mut p = Program::parse(include_str!("../../seeds/best_62036.ir")).unwrap();
        assert_eq!(ordered(&p).unwrap(), 62036);
        let op = p.ops.iter_mut().find(|op| op.code == Code::Mul).unwrap();
        std::mem::swap(&mut op.a, &mut op.b);
        assert!(ordered(&p).is_err());
    }
}
