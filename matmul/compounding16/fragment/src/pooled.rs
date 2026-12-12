//! Run a fragment search with selected pairs of tiers merged. Recover
//! real tiers exactly by min-cost paths along each pair's time axis.
//! Pricing the provisional slots at either endpoint gives different
//! proposal distributions. The provisional bill is never the score.
use crate::{replay, Patch, Trace, T};
use sutro16::{flow::pooled::assign, Program};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Pair {
    pub low: usize,
    pub high: usize,
    pub expensive: bool,
}
impl Pair {
    fn mapping(self) -> (usize, usize) {
        if self.expensive {
            (self.low, self.high)
        } else {
            (self.high, self.low)
        }
    }
}

pub struct Merged {
    program: Program,
    pairs: Vec<Pair>,
}
impl Merged {
    pub fn new(p: &Program, pairs: &[Pair]) -> Result<Self, String> {
        let mut used = [false; T];
        let mut grades: [usize; T] = std::array::from_fn(|i| i);
        if pairs.is_empty() {
            return Err("no pairs to merge".into());
        }
        for &pair in pairs {
            let Pair { low, high, .. } = pair;
            if low == 0 || low >= high || high >= T || used[low] || used[high] {
                return Err("expected disjoint ordered tier pairs".into());
            }
            used[low] = true;
            used[high] = true;
            let (src, dst) = pair.mapping();
            grades[src] = dst;
        }
        let mut program = p.clone();
        for z in &mut program.tiers {
            *z = *grades.get(*z).ok_or("unsupported tier")?;
        }
        Ok(Self {
            program,
            pairs: pairs.to_vec(),
        })
    }
    pub fn trace(&self) -> Result<Trace<'_>, String> {
        let mut t = Trace::build(&self.program, false)?;
        for &pair in &self.pairs {
            let (src, dst) = pair.mapping();
            for f in &mut t.free {
                f[dst] += f[src];
                f[src] = 0;
            }
        }
        if t.free.iter().any(|f| f[1..].iter().any(|&v| v < 0)) {
            return Err("merged program exceeds combined capacity".into());
        }
        Ok(t)
    }
    pub fn recover(&self, edits: Vec<&Patch>, seed: u64, tie: usize) -> Result<Program, String> {
        let mut q = replay::assemble_verified_graph(&self.program, edits)?;
        for pair in &self.pairs {
            assign(&mut q, pair.low, pair.high, seed, tie)?;
        }
        let actual = q.verify()?;
        let physical = q.emit()?;
        if Program::parse(&physical)?.verify()? != actual {
            return Err("pooled reconstruction mismatch".into());
        }
        Ok(q)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{reserve, solve, timing, Config};
    fn start() -> Program {
        Program::parse(include_str!("../../seeds/best_62036.ir")).unwrap()
    }
    #[test]
    fn merge_and_recover() {
        let p = start();
        for &(low, high) in &[(1, 2), (2, 3), (3, 5), (4, 5), (6, 9), (8, 11), (17, 26)] {
            for expensive in [false, true] {
                let m = Merged::new(
                    &p,
                    &[Pair {
                        low,
                        high,
                        expensive,
                    }],
                )
                .unwrap();
                let t = m.trace().unwrap();
                let src = if expensive { low } else { high };
                assert!(t.free.iter().all(|f| f[src] == 0));
                assert_eq!(m.recover(vec![], 991, 1).unwrap().score(), 62036);
            }
        }
        let a = Pair {
            low: 3,
            high: 4,
            expensive: true,
        };
        assert!(Merged::new(&p, &[a, a]).is_err());
    }
    #[test]
    fn beam_roundtrip() {
        let mut p = start();
        let pairs = [
            Pair {
                low: 3,
                high: 4,
                expensive: true,
            },
            Pair {
                low: 6,
                high: 7,
                expensive: false,
            },
        ];
        let mut n = 0;
        for i in [51, 392, 917, 2430, 3148, 3976] {
            let m = Merged::new(&p, &pairs).unwrap();
            let t = m
                .trace()
                .unwrap()
                .with_delay(1)
                .with_forks(true)
                .with_late_exports(true);
            let mode = timing::BOUNDARY_COPIES | reserve::JOINT_BOUND;
            if let Some(f) = t.extract_with(i, i + 7, mode) {
                let cfg = Config {
                    mode,
                    width: 130,
                    span: 0,
                    extra: 0,
                    ..Config::default()
                };
                if let Some(edit) = solve(&f, cfg).unwrap().0 {
                    p = m.recover(vec![&edit], 99, 1).unwrap();
                    n += 1
                }
            }
        }
        assert!(n > 1);
        assert!(p.addresses().is_ok());
    }
}
