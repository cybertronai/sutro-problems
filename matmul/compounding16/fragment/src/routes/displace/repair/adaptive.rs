//! Adaptive interval packing with exact local charges on demand.
//! Each arc covers consecutive overloaded ranges. At first its weight is
//! a relaxation. Solve one arc of the best path, replace its bound by the
//! observed saving and repeat. Nonoverlap includes all intervening cuts.
use super::*;
use crate::NIL;

struct Arm {
    first: usize,
    last: usize,
    f: Fragment,
    upper: i32,
    result: Option<Patch>,
    limited: usize,
}
#[derive(Clone, Copy)]
struct Candidate {
    lo: usize,
    hi: usize,
    count: usize,
    key: u64,
}

fn choices(
    s: &impl Schedule,
    n: usize,
    areas: &[Span],
    i: usize,
    j: usize,
    c: Options,
    key: u64,
) -> Vec<Candidate> {
    let a = areas[i].0;
    let b = areas[j].1;
    let first = if i == 0 { 0 } else { areas[i - 1].1 };
    let last = if j + 1 == areas.len() {
        s.end()
    } else {
        areas[j + 1].0 - 1
    };
    let left = s.rank(a - 1);
    let right = s.rank(b);
    if right - left > c.width {
        return vec![];
    }
    let start = if right > c.width {
        first.max(s.position(right - c.width - 1) + 1)
    } else {
        first
    };
    let stop = if left + c.width < n {
        last.min(s.position(left + c.width))
    } else {
        last
    };
    let mut arms = vec![];
    if start >= a || stop < b {
        return arms;
    }
    let right_counts = (b..=stop).map(|h| s.rank(h)).collect::<Vec<_>>();
    for lo in start..a {
        let r = s.rank(lo);
        for (z, &q) in right_counts.iter().enumerate() {
            let count = q - r;
            if count > c.width {
                break;
            }
            if count == 0 {
                continue;
            }
            let hi = b + z;
            let code = ((lo as u64) << 32) | hi as u64;
            let key = (code ^ key).wrapping_mul(0x9e3779b97f4a7c15);
            arms.push(Candidate { lo, hi, count, key })
        }
    }
    let balance = |v: &Candidate| (a - v.lo - 1).abs_diff(v.hi - b);
    arms.sort_unstable_by_key(|v| (c.width - v.count, balance(v), v.lo + stop - v.hi, v.key));
    if arms.len() > 2 && c.steps >= 2 {
        let shortest = (1..arms.len())
            .min_by_key(|&k| {
                let v = arms[k];
                (v.count, v.hi - v.lo, balance(&v), v.key)
            })
            .unwrap();
        arms.swap(1, shortest);
        if c.steps >= 3 {
            arms[2..].sort_unstable_by_key(|v| v.key);
        }
    }
    arms
}
const LOST: i32 = i32::MIN / 4;
fn best(arms: &[Arm], count: usize) -> Option<(i32, Vec<usize>)> {
    let mut ends = vec![vec![]; count + 1];
    let mut value = vec![LOST; arms.len()];
    let mut prev = vec![NIL; arms.len()];
    // Arms were emitted in order of their first covered range.
    for (i, p) in arms.iter().enumerate() {
        if p.upper == LOST {
            continue;
        }
        let mut prefix = if p.first == 0 { 0 } else { LOST };
        for &j in &ends[p.first] {
            let q: &Arm = &arms[j];
            if q.f.hi <= p.f.lo && value[j] > prefix {
                prefix = value[j];
                prev[i] = j;
            }
        }
        if prefix == LOST {
            continue;
        }
        value[i] = prefix + p.upper;
        ends[p.last + 1].push(i);
    }
    let mut at = *ends[count].iter().max_by_key(|&&i| value[i])?;
    let sum = value[at];
    let mut selected = vec![];
    while at != NIL {
        selected.push(at);
        at = prev[at]
    }
    selected.reverse();
    Some((sum, selected))
}

impl Proposal {
    pub(super) fn adaptive(
        &self,
        t: &Trace<'_>,
        s: &mut impl Schedule,
        c: Options,
        n: &mut Counts,
    ) -> Result<Option<Hit>, String> {
        let mut areas: Vec<Span> = vec![];
        for &(a, b, _) in &self.bad {
            if let Some(last) = areas.last_mut().filter(|v| v.1 >= a) {
                last.1 = last.1.max(b)
            } else {
                areas.push((a, b))
            }
        }
        if areas.len() > 24
            || areas
                .iter()
                .any(|&(a, b)| s.rank(b) - s.rank(a - 1) > c.width)
        {
            return Ok(None);
        }
        n.tested += 1;
        let mut arms = vec![];
        for i in 0..areas.len() {
            let before = arms.len();
            for j in i..areas.len() {
                if s.rank(areas[j].1) - s.rank(areas[i].0 - 1) > c.width {
                    break;
                }
                let mut found = 0;
                for u in choices(s, t.mul.len(), &areas, i, j, c, self.key) {
                    let Some(f) = s.slice(u.lo, u.hi, c) else {
                        continue;
                    };
                    let upper = f.bill - reserve::occupied(&f, c.cfg);
                    arms.push(Arm {
                        first: i,
                        last: j,
                        f,
                        upper,
                        result: None,
                        limited: 0,
                    });
                    found += 1;
                    if found == c.steps {
                        break;
                    }
                }
            }
            if i == 0 && before == arms.len() {
                return Ok(None);
            }
        }
        while let Some((sum, set)) = best(&arms, areas.len()) {
            let budget = sum + self.gain + c.cfg.extra;
            if budget < 0 {
                break;
            }
            let next = set
                .iter()
                .copied()
                .filter(|&i| arms[i].result.is_none())
                .min_by_key(|&i| (arms[i].upper, arms[i].f.size()));
            if let Some(i) = next {
                let p = &mut arms[i];
                let cfg = Config {
                    extra: budget - p.upper,
                    ..c.cfg
                };
                let (patch, stats) = solve(&p.f, cfg)?;
                n.work.add(stats);
                n.solves += 1;
                p.limited = stats.limited;
                p.upper = patch.as_ref().map_or(LOST, |v| v.gain);
                p.result = patch;
            } else {
                let limited = set.iter().map(|&i| arms[i].limited).sum();
                n.hits[set.len().min(3) - 1] += 1;
                let patches = set
                    .into_iter()
                    .map(|i| arms[i].result.take().unwrap())
                    .collect();
                return Ok(Some(self.compose(t, patches, limited)));
            }
        }
        Ok(None)
    }
}
