//! Split every billed read across the mathematical products using it.
//! One shared input copy feeds at most 16 products. Each sum has at most
//! 16 terms, so the common denominator LCM(1..=16) keeps every split exact.
use crate::{Code, Program};
pub const UNIT: u64 = 720720;
pub const COPY_A: usize = 0;
pub const COPY_B: usize = 1;
pub const MUL_A: usize = 2;
pub const MUL_B: usize = 3;
pub const SUM: usize = 4;
pub const EXIT: usize = 5;
pub const COPY_SUM: usize = 6;
const INPUTS: usize = 512;
const RAW: u32 = 1 << 31;
pub type Bill = [u64; 7];
pub struct Attribution {
    /// Index (16 * i + j) * 16 + k.
    pub terms: Vec<Bill>,
    /// One-based multiply instruction, independent of physical addresses.
    pub ticks: Vec<usize>,
    pub costs: Bill,
}
fn distribute(terms: &mut [Bill], tag: u32, bill: u64, which: usize) {
    let output = (tag >> 16) as usize;
    let mut bits = tag & 65535;
    let split = bill / (bits.count_ones() as u64);
    while bits != 0 {
        let k = bits.trailing_zeros() as usize;
        terms[output * 16 + k][which] += split;
        bits &= bits - 1;
    }
}
pub fn analyze(p: &Program) -> Result<Attribution, String> {
    let tags = p.tags()?;
    let mut counts = vec![0u64; tags.len()];
    for (i, op) in p.ops.iter().enumerate().rev() {
        match op.code {
            Code::Copy if tags[op.a] & RAW != 0 => {
                counts[op.a] += counts[i + INPUTS];
            }
            Code::Mul => {
                counts[op.a] += 1;
                counts[op.b] += 1;
            }
            _ => {}
        }
    }
    if counts[..INPUTS].iter().any(|&v| v != 16) {
        return Err("expected 16 products per input".into());
    }
    let mut terms = vec![[0; 7]; 4096];
    let mut ticks = vec![0; 4096];
    let mut price = vec![0; tags.len()];
    let scaled = |v: usize| p.tiers[v] as u64 * UNIT;
    for (i, op) in p.ops.iter().enumerate() {
        let v = i + INPUTS;
        match op.code {
            Code::Copy if tags[v] & RAW != 0 => {
                let n = counts[v];
                if n == 0 || n > 16 {
                    return Err("unused or overused copy".into());
                }
                price[v] = price[op.a] + scaled(op.a) / n;
            }
            Code::Copy => distribute(&mut terms, tags[op.a], scaled(op.a), COPY_SUM),
            Code::Add => {
                for x in [op.a, op.b] {
                    distribute(&mut terms, tags[x], scaled(x), SUM)
                }
            }
            Code::Mul => {
                let key = ((tags[v] >> 16) * 16 + tags[v].trailing_zeros()) as usize;
                if std::mem::replace(&mut ticks[key], i + 1) != 0 {
                    return Err("duplicate product".into());
                }
                for x in [op.a, op.b] {
                    let side = usize::from(tags[x] & 256 != 0);
                    terms[key][COPY_A + side] = price[x];
                    terms[key][MUL_A + side] = scaled(x);
                }
            }
        }
    }
    for &v in &p.outputs {
        distribute(&mut terms, tags[v], scaled(v), EXIT)
    }
    let mut costs = [0; 7];
    for terms in &terms {
        for (v, n) in costs.iter_mut().zip(terms) {
            *v += n
        }
    }
    if ticks.contains(&0) || costs.iter().sum::<u64>() != p.score() as u64 * UNIT {
        return Err("unexplained read costs".into());
    }
    Ok(Attribution {
        terms,
        ticks,
        costs,
    })
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn exact_seed_portions() {
        for n in 1..=16 {
            assert_eq!(UNIT % n, 0)
        }
        let p = Program::parse(include_str!("../../seeds/best_62036.ir")).unwrap();
        let data = analyze(&p).unwrap();
        let [ca, cb, ma, mb, add, out, other] = data.costs;
        assert_eq!(
            [ca + cb + other, ma + mb, add, out],
            [20224, 18650, 18990, 4172].map(|n| n * UNIT)
        );
        for z in data.terms.chunks(16) {
            assert!(z.iter().all(|x| x[EXIT] == z[0][EXIT]));
            assert!(z
                .iter()
                .all(|x| x[MUL_A] % UNIT == 0 && x[MUL_B] % UNIT == 0));
        }
    }
}
