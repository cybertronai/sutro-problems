//! Bound the number of occupants at each cut before generating CNF.
//!
//! Each input contributes at most one value per tier in each interval
//! between its events. A partial contributes exactly one value from its
//! birth until its chosen read. A full tier can admit no more occupants.
//! At a positively priced cut with only capacity-many possible occupants,
//! every one of them must be selected. Alternate these deductions with
//! reachability in each input DAG and perfect matchings for sums.

use super::data::Data;
use sutro16::Code;
use sutro_pack::{
    forest::{optimal::Graph, Group},
    matching,
};

pub type Dot = Vec<(usize, usize, Vec<(usize, usize)>)>; // birth ID, time, eligible ends and tiers
pub type Tracks = Vec<(Group, Graph)>;

#[derive(Default)]
pub struct Audit {
    pub removed: usize,
    pub rounds: usize,
    pub failure: Option<String>,
}
struct Map {
    compulsory: Vec<Vec<i32>>,
    possible: Vec<Vec<i32>>,
}
impl Map {
    fn new(d: &Data) -> Self {
        let zero = vec![vec![0; d.time.program.ops.len() + 2]; d.price.len()];
        Self {
            compulsory: zero.clone(),
            possible: zero,
        }
    }
    fn occupy(&mut self, z: usize, a: usize, must: usize, may: usize) {
        self.compulsory[z][a] += 1;
        self.compulsory[z][must] -= 1;
        self.possible[z][a] += 1;
        self.possible[z][may] -= 1;
    }
    // Change the difference arrays into prefix counts of cuts that
    // forbid any additional terms or require all potential terms.
    fn finish(&mut self, d: &Data) -> Result<(), String> {
        for z in 1..self.compulsory.len() {
            let (mut low, mut high, mut off, mut on) = (0, 0, 0, 0);
            let cap = (2 * z - 1) as i32;
            for t in 0..=d.time.program.ops.len() {
                low += self.compulsory[z][t];
                high += self.possible[z][t];
                let exact = d.price[z][t + 1] - d.price[z][t] > d.slack;
                if low > cap || exact && high < cap {
                    return Err(format!(
                        "tier {z} cut {t} requires {cap} with possible occupancy {low}..{high}"
                    ));
                }
                self.compulsory[z][t] = off;
                self.possible[z][t] = on;
                off += i32::from(low == cap);
                on += i32::from(exact && high == cap);
            }
            *self.compulsory[z].last_mut().unwrap() = off;
            *self.possible[z].last_mut().unwrap() = on;
        }
        Ok(())
    }
    fn any_off(&self, z: usize, a: usize, b: usize) -> bool {
        self.compulsory[z][b] != self.compulsory[z][a]
    }
    fn any_on(&self, z: usize, a: usize, b: usize) -> bool {
        self.possible[z][b] != self.possible[z][a]
    }
}

fn bits(mut mask: u64) -> impl Iterator<Item = usize> {
    std::iter::from_fn(move || {
        if mask == 0 {
            return None;
        }
        let z = mask.trailing_zeros() as usize;
        mask &= mask - 1;
        Some(z)
    })
}
fn terms(a: usize, options: &[(usize, usize)]) -> Vec<(usize, usize, usize)> {
    let mut through = [0; 64];
    let mut low = usize::MAX;
    let mut mask = 0u64;
    for &(b, z) in options {
        mask |= 1u64 << z;
        through[z] = through[z].max(b);
        low = low.min(b);
    }
    let one = mask.count_ones() == 1;
    bits(mask)
        .map(|z| (z, if one { low } else { a }, through[z]))
        .collect()
}
fn table(data: &Data, tracks: &Tracks, dots: &[Dot]) -> Result<Map, String> {
    let mut map = Map::new(data);
    for (g, t) in tracks {
        let mut a = 0;
        for (row, event) in t.levels.iter().zip(&g.events) {
            let b = event.time;
            let common = row.iter().fold(!0, |m, v| m & v.mask);
            let any = row.iter().fold(0, |m, v| m | v.mask);
            for z in bits(any) {
                map.occupy(z, a, if common & (1 << z) != 0 { b } else { a }, b);
            }
            a = b;
        }
    }
    for dot in dots {
        for (_, a, options) in dot {
            for (z, must, may) in terms(*a, options) {
                map.occupy(z, *a, must, may);
            }
        }
    }
    map.finish(data)?;
    Ok(map)
}

fn shrink(g: &Group, t: &mut Graph, map: &Map) -> Result<usize, String> {
    let mut a = 0;
    let mut keep = vec![];
    let mut changed = false;
    for (row, event) in t.levels.iter().zip(&g.events) {
        let b = event.time;
        let common = row.iter().fold(!0, |m, v| m & v.mask);
        let any = row.iter().fold(0, |m, v| m | v.mask);
        let (mut off, mut on) = (0, 0);
        for z in bits(any & !common) {
            if map.any_off(z, a, b) {
                off |= 1u64 << z;
            }
            if map.any_on(z, a, b) {
                on |= 1u64 << z;
            }
        }
        let ok = row
            .iter()
            .map(|v| v.mask & off == 0 && v.mask & on == on)
            .collect::<Vec<_>>();
        changed |= ok.contains(&false);
        keep.push(ok);
        a = b;
    }
    if !changed {
        return Ok(0);
    }
    let n = keep.len();
    keep.push(vec![true]);
    for i in 0..n {
        let (left, right) = keep.split_at_mut(i + 1);
        let mut seen = vec![false; right[0].len()];
        for (item, &active) in t.levels[i].iter().zip(&left[i]) {
            if active {
                for &j in &item.next {
                    seen[j] = true;
                }
            }
        }
        for (j, &possible) in seen.iter().enumerate() {
            right[0][j] &= possible;
        }
    }
    if !keep[n][0] {
        return Err(format!("no affordable path for input {}", g.root));
    }
    let mut successor = vec![0];
    let mut removed = 0;
    for i in (0..n).rev() {
        let mut row = vec![];
        let mut index = vec![];
        for (mut state, &ok) in t.levels[i].drain(..).zip(&keep[i]) {
            (state.next, state.extra) = state
                .next
                .into_iter()
                .zip(state.extra)
                .filter_map(|(j, d)| (successor[j] != usize::MAX).then_some((successor[j], d)))
                .unzip();
            if ok && !state.next.is_empty() {
                index.push(row.len());
                row.push(state);
            } else {
                index.push(usize::MAX);
                removed += 1;
            }
        }
        successor = index;
        t.levels[i] = row;
    }
    Ok(removed)
}

/// An edge belongs to some perfect matching iff it belongs to a cycle
/// in the graph contracted along one perfect matching. The two ports of
/// each addition are identical, so we can store their shared end time.
pub fn supported(dot: &mut Dot, data: &Data) -> Result<usize, String> {
    let mut times = vec![];
    for &(_, t, _) in dot.iter() {
        if data.time.program.ops[t - 1].code == Code::Add {
            times.extend([t, t]);
        }
    }
    times.push(data.time.program.ops.len() + 1);
    let n = dot.len();
    let mut mat = vec![vec![matching::INF; n]; n];
    for (i, (_, _, options)) in dot.iter().enumerate() {
        for &(b, _) in options {
            let j = times.partition_point(|&u| u < b);
            if j == n || times[j] != b {
                return Err("unknown ending slot".into());
            }
            mat[i][j] = 0;
            if j + 1 < n && times[j + 1] == b {
                mat[i][j + 1] = 0;
            }
        }
    }
    let match0 = matching::optimal(&mat)?;
    let mut reach = vec![0u32; n];
    for (i, row) in mat.iter().enumerate() {
        for (j, &v) in row.iter().enumerate() {
            if v == 0 {
                reach[i] |= 1 << match0.row[j];
            }
        }
    }
    for j in 0..n {
        let mask = reach[j];
        for row in &mut reach {
            if *row & (1 << j) != 0 {
                *row |= mask;
            }
        }
    }
    let mut removed = 0;
    for (i, (_, _, options)) in dot.iter_mut().enumerate() {
        let old = options.len();
        options.retain(|&(b, _)| {
            let j = times.partition_point(|&u| u < b);
            reach[match0.row[j]] & (1 << i) != 0
        });
        removed += old - options.len();
    }
    Ok(removed)
}
fn iteration(data: &Data, tracks: &mut Tracks, dots: &mut [Dot]) -> Result<usize, String> {
    let map = table(data, tracks, dots)?;
    let mut removed = 0;
    for (g, t) in tracks {
        removed += shrink(g, t, &map)?;
    }
    for dot in dots {
        let mut dirty = false;
        for (v, a, options) in dot.iter_mut() {
            let domains = terms(*a, options);
            let old = options.len();
            options.retain(|&(b, z)| {
                domains.iter().all(|&(tier, must, may)| {
                    let used = if tier == z { b } else { *a };
                    !map.any_off(tier, must, used) && !map.any_on(tier, used, may)
                })
            });
            if options.is_empty() {
                return Err(format!("no possible read of value {v}"));
            }
            dirty |= old > options.len();
            removed += old - options.len();
        }
        if dirty {
            removed += supported(dot, data)?;
        }
    }
    Ok(removed)
}
pub fn prune(data: &Data, tracks: &mut Tracks, dots: &mut [Dot], steps: usize) -> Audit {
    let mut audit = Audit::default();
    for _ in 0..steps {
        audit.rounds += 1;
        match iteration(data, tracks, dots) {
            Ok(0) => break,
            Ok(n) => audit.removed += n,
            Err(e) => {
                audit.failure = Some(e);
                break;
            }
        }
    }
    audit
}
