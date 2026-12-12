//! Introduce dormant copy sites between the original operations. A site
//! (t,r) may copy input r after original instruction t. Ties are ordered
//! by their position in the site list. The underlying mathematical
//! program and its baseline lifetimes are unchanged.
use crate::forest::groups;
use std::collections::BTreeSet;
use sutro16::{Code, Op, Program};
pub type Site = (usize, usize);

#[derive(Default)]
pub struct Options {
    pub mode: String,
    pub budget: usize,
    pub distance: usize,
    pub seed: usize,
}
impl Options {
    pub fn choose(&self, p: &Program, first: usize, count: usize) -> Result<Vec<Site>, String> {
        if self.mode.is_empty() {
            return Ok(vec![]);
        }
        let mut sites = vec![];
        for g in groups(p)? {
            if (g.root + 512 - first) % 512 >= count {
                continue;
            }
            let mut candidates = BTreeSet::new();
            let last = g.events.last().unwrap().time;
            let mut prev = 0;
            let step = self.distance.max(1);
            for e in &g.events {
                let t = e.time;
                match self.mode.as_str() {
                    "before" | "after" | "around" | "mid" => {
                        if !e.copy {
                            if self.mode == "before" || self.mode == "around" {
                                candidates.insert(t - 1);
                            }
                            if self.mode == "after" || self.mode == "around" {
                                candidates.insert(t);
                            }
                            if self.mode == "mid" {
                                candidates.insert((t + prev) / 2);
                            }
                            prev = t
                        }
                    }
                    "slide" | "left" | "right" => {
                        if e.copy {
                            let pos = t - 1;
                            if self.mode != "right" {
                                candidates.insert(pos.saturating_sub(step));
                            }
                            if self.mode != "left" {
                                candidates.insert(t + step);
                            }
                        }
                    }
                    _ => {
                        return Err(
                            "sites must be before, after, around, mid, slide, left or right".into(),
                        )
                    }
                }
            }
            // An adjacent duplicate of a copy already available to this
            // input need not be offered as a retiming experiment.
            let mut choices = candidates
                .into_iter()
                .filter(|&t| {
                    t < last
                        && !g
                            .events
                            .iter()
                            .any(|e| e.copy && (e.time == t || e.time == t + 1))
                })
                .collect::<Vec<_>>();
            if choices.is_empty() {
                continue;
            }
            let rotation = self
                .seed
                .wrapping_mul(0x9E3779B97F4A7C15)
                .wrapping_add(g.root.wrapping_mul(0xD1342543DE82EF95));
            let roll = rotation.rotate_right(19) % choices.len();
            choices.rotate_left(roll);
            let take = if self.budget == 0 {
                choices.len()
            } else {
                self.budget.min(choices.len())
            };
            for j in 0..take {
                sites.push((choices[j * choices.len() / take], g.root))
            }
        }
        sites.sort_unstable_by_key(|&(t, r)| (t, if self.seed & 1 == 0 { r } else { 511 - r }));
        Ok(sites)
    }
}
pub struct Timeline {
    pub program: Program,
    pub lives: Vec<(usize, usize, usize)>,
    pub lift: Vec<usize>,
    pub project: Vec<usize>,
}
impl Timeline {
    pub fn new(p: &Program, sites: &[Site]) -> Result<Self, String> {
        let mut lift = vec![0];
        let mut project = vec![0];
        let mut map = (0..512).collect::<Vec<_>>();
        let mut out = Program {
            tiers: p.tiers[..512].to_vec(),
            ops: vec![],
            outputs: vec![],
        };
        let mut j = 0;
        for (i, op) in p.ops.iter().enumerate() {
            while j < sites.len() && sites[j].0 == i {
                let r = sites[j].1;
                if r >= 512 {
                    return Err("invalid logical input".into());
                }
                out.ops.push(Op {
                    code: Code::Copy,
                    a: r,
                    b: r,
                });
                // A dummy tier allows tag reconstruction. The baseline
                // reserves no capacity and pays no read at this site.
                out.tiers.push(1);
                project.push(i);
                j += 1;
            }
            map.push(out.tiers.len());
            out.ops.push(Op {
                code: op.code,
                a: map[op.a],
                b: map[op.b],
            });
            out.tiers.push(p.tiers[512 + i]);
            lift.push(out.ops.len());
            project.push(i + 1);
        }
        if j != sites.len() {
            return Err("dormant sites are out of order or past the last op".into());
        }
        out.outputs = p.outputs.iter().map(|&v| map[v]).collect();
        lift.push(out.ops.len() + 1);
        project.push(p.ops.len() + 1);
        let mut lives = (0..out.tiers.len())
            .map(|v| {
                let t = v.saturating_sub(511);
                (t, t, 0)
            })
            .collect::<Vec<_>>();
        for (v, (a, b, w)) in p.lives().into_iter().enumerate() {
            if w == 0 || b <= a {
                return Err("dead value in original trace".into());
            }
            lives[map[v]] = (lift[a], lift[b], w)
        }
        Ok(Self {
            program: out,
            lives,
            lift,
            project,
        })
    }
}

/// Prices on several subcuts of one original gap have the same effect
/// on every original lifetime. Collapse them exactly for readers that
/// need only the ordinary lifetime bound or the addition matching.
pub fn project_prices(
    rows: &[(usize, usize, i64, i64)],
    project: &[usize],
) -> Result<Vec<(usize, usize, i64, i64)>, String> {
    let mut result = Vec::<(usize, usize, i64, i64)>::new();
    for &(z, t, a, b) in rows {
        let cut = project[t];
        if let Some((tier, gap, n, d)) = result.last_mut() {
            if (*tier, *gap) == (z, cut) {
                let num = *n as i128 * b as i128 + *d as i128 * a as i128;
                let den = *d as i128 * b as i128;
                let (mut k, mut r) = (num, den);
                while r != 0 {
                    (k, r) = (r, k % r)
                }
                *n = (num / k)
                    .try_into()
                    .map_err(|_| "price numerator too large")?;
                *d = (den / k)
                    .try_into()
                    .map_err(|_| "price denominator too large")?;
                continue;
            }
        }
        result.push((z, cut, a, b));
    }
    Ok(result)
}

/// Reserve one odd transfer epoch before each original or optional
/// instruction. Preserve the order of the listed sites within each gap.
/// Raw aliases, including dormant sites, can only be born at even times.
pub fn transfer_sites(n: usize, sites: &[Site]) -> Result<Vec<Site>, String> {
    let mut dst = Vec::with_capacity(n + 2 * sites.len());
    let mut next = 0;
    for gap in 0..n {
        while let Some(&(t, r)) = sites.get(next) {
            if t != gap {
                break;
            }
            if r >= 512 {
                return Err("invalid input number".into());
            }
            dst.extend([(t, 0), (t, r)]);
            next += 1;
        }
        dst.push((gap, 0));
    }
    if next != sites.len() {
        return Err("unordered or out-of-range placement".into());
    }
    Ok(dst)
}

/// Optional raw input copies come first within a gap, then the private
/// arithmetic slots in their given order. `times[j]` is the event time
/// of the jth private arithmetic slot (not an original operation ID).
/// In particular a carried pair remains adjacent on the unscaled clock.
pub fn interleave(
    n: usize,
    sites: &[Site],
    positions: &[(usize, usize)],
    stride: usize,
) -> Result<(Vec<Site>, Vec<usize>), String> {
    if !(1..=2).contains(&stride) {
        return Err("invalid transfer stride".into());
    }
    let mut list = Vec::with_capacity(sites.len() + positions.len());
    let mut times = Vec::with_capacity(positions.len());
    let (mut i, mut j) = (0, 0);
    for gap in 0..n {
        while let Some(&(t, r)) = sites.get(i) {
            if t != gap {
                break;
            }
            list.push((t, r));
            i += 1;
        }
        while let Some(&(t, owner)) = positions.get(j) {
            if t != gap {
                break;
            }
            if owner == 0 || owner > n {
                return Err("invalid shifted operation".into());
            }
            list.push((t, 0));
            times.push(stride * (gap + list.len()));
            j += 1;
        }
    }
    if i != sites.len() || j != positions.len() {
        return Err("out of order or unknown event gap".into());
    }
    Ok((
        if stride == 2 {
            transfer_sites(n, &list)?
        } else {
            list
        },
        times,
    ))
}

/// Embed an older transfer clock on a superset of ordered raw sites.
/// The source schedule has no arithmetic shifts. Retain the identity of
/// every original event and match optional sites as an ordered subsequence.
pub fn lift_sites(lift: &[usize], sites: &[Site], old: &[Site]) -> Result<Vec<usize>, String> {
    let mut result = vec![0];
    let (mut i, mut j) = (0, 0);
    for gap in 0..lift.len() - 2 {
        let start = i;
        while sites.get(i).is_some_and(|s| s.0 == gap) {
            if old.get(j) == sites.get(i) {
                result.push(lift[gap] + 2 * (i - start + 1));
                j += 1;
            }
            i += 1;
        }
        result.push(lift[gap + 1]);
    }
    result.push(*lift.last().unwrap());
    if j != old.len() || i != sites.len() || result.windows(2).any(|p| p[0] >= p[1]) {
        return Err("warm input sites are not a subsequence of offered sites".into());
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn interleaved_events() {
        let sites = [(0, 7), (1, 5), (1, 6), (1, 30), (3, 511)];
        let moves = [(0, 2), (1, 2), (1, 3), (3, 1)];
        let (extra, times) = interleave(4, &sites, &moves, 2).unwrap();
        assert_eq!(times, [4, 14, 16, 24]);
        let p = Program {
            tiers: vec![2; 516],
            ops: (0..4)
                .map(|i| Op {
                    code: Code::Copy,
                    a: i,
                    b: i,
                })
                .collect(),
            outputs: (4..516).collect(),
        };
        let t = Timeline::new(&p, &extra).unwrap();
        assert_eq!(t.lift, [0, 6, 18, 20, 26, 27]);
        assert_eq!(
            lift_sites(&t.lift, &sites, &[(0, 7), (1, 6), (1, 30)]).unwrap(),
            [0, 2, 6, 10, 12, 18, 20, 26, 27]
        );
        assert_eq!(lift_sites(&t.lift, &sites, &[]).unwrap(), t.lift);
        assert!(lift_sites(&t.lift, &sites, &[(0, 7), (1, 31)]).is_err());
        assert!(interleave(4, &sites, &[(1, 2), (0, 3)], 2).is_err());
        for (i, &time) in times.iter().enumerate() {
            assert_eq!(t.project[time], moves[i].0);
            assert_eq!(time % 2, 0);
        }
    }
    #[test]
    fn raw_and_partial_copies_do_not_share_epochs() {
        let sites = [(0, 9), (0, 1), (2, 0), (3, 511)];
        let extra = transfer_sites(4, &sites).unwrap();
        assert_eq!(
            extra,
            [
                (0, 0),
                (0, 9),
                (0, 0),
                (0, 1),
                (0, 0),
                (1, 0),
                (2, 0),
                (2, 0),
                (2, 0),
                (3, 0),
                (3, 511),
                (3, 0)
            ]
        );
        let p = Program {
            tiers: vec![2; 516],
            ops: (0..4)
                .map(|i| Op {
                    code: Code::Copy,
                    a: i,
                    b: i,
                })
                .collect(),
            outputs: (4..516).collect(),
        };
        let t = Timeline::new(&p, &extra).unwrap();
        assert_eq!(t.lift, [0, 6, 8, 12, 16, 17]);
        assert_eq!(
            t.project,
            [0, 0, 0, 0, 0, 0, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 5]
        );
        for (i, &(_, r)) in sites.iter().enumerate() {
            let time = 2 * (sites[i].0 + 1 + i);
            assert_eq!(t.program.ops[time - 1].a, r);
            assert_eq!(t.lives[time + 511], (time, time, 0));
        }
        assert_eq!(super::super::relay::lift_cut(&t.lift, 1), 5);
        assert!(transfer_sites(4, &[(2, 0), (1, 0)]).is_err());
        assert!(transfer_sites(4, &[(4, 0)]).is_err());
        assert!(transfer_sites(4, &[(2, 512)]).is_err());
    }
}
