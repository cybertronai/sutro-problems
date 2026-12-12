//! Bound a proposed exchange using multiple embeddings of exactly
//! the same arithmetic order. All calendar positions are virtual.
//! The labels at unchanged positions keep their dates. Every strict
//! placement of the other labels in the open intervals is admissible:
//! the physical copies between adjacent arithmetic events can always
//! be put together in the first private gap between their images.
//! Capacities are charged only outside that group of transfers.
use super::*;

pub(super) fn stretch(book: &Book) -> Result<Book, String> {
    let n = book.zero.len() - 1;
    if n > i16::MAX as usize || n % 2 != 1 || *book.times.last().unwrap() >= n {
        return Err(format!("unsupported event range {n}"));
    }
    let horizon = 2 * n - 1;
    let mut prefix = vec![vec![0; horizon + 1]; book.price.prefix.len()];
    let lift = (0..=n / 2).map(|x| 4 * x).collect::<Vec<_>>();
    for (r, old) in prefix.iter_mut().zip(&book.price.prefix) {
        for t in 0..n {
            r[1 + relay::lift_cut(&lift, t)] = old[t + 1] - old[t];
        }
        for i in 1..=horizon {
            r[i] += r[i - 1];
        }
        if r[horizon] != old[n] {
            return Err("price changed".into());
        }
    }
    let unit = book.price.unit;
    Ok(Book {
        times: (0..=n).map(|i| 2 * i).collect(),
        zero: vec![0; horizon + 1],
        line: relay::Rents::new(&prefix, unit),
        any: unlimited::Rents::new(&prefix, unit),
        price: Prices {
            k: book.price.k,
            unit,
            prefix,
            deduction: book.price.deduction,
        },
    })
}

/// The old event at j moves to x, the one at i moves to y.
/// Signed positions retain the product or addition tag.
fn moved(pattern: &[i16], [i, j]: [usize; 2], [x, y]: [usize; 2]) -> Vec<i16> {
    let mut p = pattern.to_vec();
    for t in &mut p {
        let at = t.unsigned_abs() as usize;
        if at == i || at == j {
            *t = t.signum() * if at == i { y as i16 } else { x as i16 };
        }
    }
    p.sort_unstable_by_key(|v| v.unsigned_abs());
    p
}

fn placements(dates: &[usize], [i, j]: [usize; 2]) -> Vec<[usize; 2]> {
    let mut list = vec![];
    let (a, b) = if i + 1 == j {
        (dates[j + 1] - 1, dates[i - 1] + 1)
    } else {
        (dates[i + 1], dates[j - 1])
    };
    for x in dates[i - 1] + 1..a {
        for y in (b + 1).max(x + 1)..dates[j + 1] {
            list.push([x, y]);
        }
    }
    list
}
fn insert(reg: &mut Registry, p: Vec<i16>) -> usize {
    let id = reg.ids.len();
    *reg.ids.entry(p).or_insert(id)
}
type Proposal = (i64, [usize; 2], [i64; 2], [u16; 2], [usize; 2]);
type Choice = ([usize; 2], Vec<(usize, usize)>);
struct Trial {
    expected: i64,
    ranks: [usize; 2],
    positions: [usize; 2],
    choices: Vec<Choice>,
}

pub(super) fn scan(
    book: &Book,
    key: &str,
    order: &[u16],
    scan: &Value,
    jobs: usize,
    score: usize,
) -> Result<Value, String> {
    if scan["sha"] != key || scan["unit"] != book.price.unit {
        return Err("wrong scan or price unit".into());
    }
    let start = Instant::now();
    let unit = book.price.unit;
    let other = stretch(book)?;
    let mut dates = book.times.clone();
    dates.push(book.zero.len() - 1);
    let mut patterns = schedules(order)?;
    let mut reg = Registry::new();
    for p in &mut patterns {
        for n in p.iter_mut() {
            *n = n.signum() * dates[n.unsigned_abs() as usize] as i16;
        }
        let id = insert(&mut reg, p.clone());
        reg.base.push(id);
    }
    let mut total = 0usize;
    let mut trials = vec![];
    let mut seen = BTreeSet::new();
    let proposals: Vec<Proposal> =
        serde_json::from_value(scan["negative"].clone()).map_err(|e| e.to_string())?;
    for (d, slots, change, labels, ranks) in proposals {
        let [i, j] = ranks;
        if i == 0
            || j <= i
            || j > order.len()
            || slots != ranks.map(|t| dates[t] / 2)
            || labels != ranks.map(|t| order[t - 1])
            || !seen.insert(ranks)
            || d >= 0
            || change[0].checked_add(change[1]) != Some(d)
            || labels[0] == labels[1]
        {
            return Err("invalid order change".into());
        }
        let positions = ranks.map(|t| dates[t]);
        let mut affected = scan::affected(labels[0]);
        affected.extend(scan::affected(labels[1]));
        affected.sort_unstable();
        affected.dedup();
        let mut choices = vec![];
        for selected in placements(&dates, ranks) {
            let mut ids = vec![];
            for &r in &affected {
                let pattern = moved(&patterns[r], positions, selected);
                if r >= 512 && !scan::valid(&pattern) {
                    return Err("impossible addition date".into());
                }
                let id = insert(&mut reg, pattern);
                if id != reg.base[r] {
                    ids.push((r, id));
                }
            }
            choices.push((selected, ids));
        }
        total += choices.len();
        trials.push(Trial {
            expected: d,
            ranks,
            positions,
            choices,
        });
    }
    let raw = reg.ids.keys().filter(|v| v.len() == 16).count();
    let dots = reg.ids.len() - raw;
    eprintln!(
        "{} swaps, {total} placements, {raw} input and {dots} partial patterns",
        trials.len()
    );
    let values = reg.price_for(&other, jobs, key)?;
    let lo = reg.base.iter().map(|&j| values[j]).sum::<i64>() - book.price.deduction;
    if scan["base"] != lo || -(-lo).div_euclid(unit) != score as i64 {
        return Err(format!("base price mismatch {lo}"));
    }
    let threshold = (score as i64 - 1) * unit;
    let mut initial = 0usize;
    let mut count = 0usize;
    let mut winners = vec![];
    let mut residue = vec![];
    for t in &trials {
        let mut old = None;
        let mut best = None;
        for (pair, ids) in &t.choices {
            let value = lo
                + ids
                    .iter()
                    .map(|&(r, j)| values[j] - values[reg.base[r]])
                    .sum::<i64>();
            if *pair == t.positions {
                old = Some(value)
            }
            if best.is_none_or(|(v, _)| v < value) {
                best = Some((value, *pair))
            }
        }
        if old != Some(lo + t.expected) {
            return Err("old and rescaled costs disagree".into());
        }
        let (price, chosen) = best.unwrap();
        if old.unwrap() <= threshold {
            initial += 1;
        }
        if price <= threshold {
            residue.push((price - lo, t.ranks));
        }
        if price > old.unwrap() {
            count += 1;
        }
        winners.push((t.ranks, old.unwrap(), price, chosen));
    }
    residue.sort_unstable();
    Ok(
        json!({"sha":key,"unit":unit,"base":lo,"distance":scan["width"],
        "input":raw,"dots":dots,"tested":trials.len(),"placements":total,
        "improved":count,"eligible":initial,"remaining":residue.len(),
        "residue":residue,"details":winners,"seconds":start.elapsed().as_secs_f64()}),
    )
}
/// Optimize dates of unchanged neighbors too. Each window has one price
/// table and one arithmetic order. Enumerate local dates in increasing
/// order. A value's price depends only on the date subsequence it uses.
struct Window {
    left: usize,
    right: usize,
    ranks: [usize; 2],
    target: i64,
    variants: Vec<Vec<u16>>,
    packed: Vec<u32>,
    roots: Vec<usize>,
}
fn dates_in(lo: usize, hi: usize, count: usize) -> Result<Vec<Vec<u16>>, String> {
    let mut result = vec![];
    if count == 0 || hi <= lo + count || hi > i16::MAX as usize {
        return Err("invalid date range".into());
    }
    let mut x = (lo + 1..=lo + count).map(|k| k as u16).collect::<Vec<_>>();
    loop {
        result.push(x.clone());
        if result.len() > 1_000_000 {
            return Err("use a smaller range".into());
        }
        let Some(k) = (0..count).rev().find(|&k| (x[k] as usize) < hi - count + k) else {
            break;
        };
        x[k] += 1;
        for i in k + 1..count {
            x[i] = x[i - 1] + 1;
        }
    }
    Ok(result)
}
pub(super) fn extend(
    book: &Book,
    key: &str,
    order: &[u16],
    scan: &Value,
    jobs: usize,
    score: usize,
    radius: usize,
) -> Result<Value, String> {
    if scan["sha"] != key || scan["unit"] != book.price.unit || radius > 2 {
        return Err("expected matching price scan with radius 0, 1 or 2".into());
    }
    let start = Instant::now();
    let unit = book.price.unit;
    let other = stretch(book)?;
    let mut dates = book.times.clone();
    dates.push(book.zero.len() - 1);
    let patterns = schedules(order)?;
    let mut reg = Registry::new();
    let mut original = vec![];
    for path in &patterns {
        let p = path
            .iter()
            .map(|t| t.signum() * dates[t.unsigned_abs() as usize] as i16)
            .collect::<Vec<_>>();
        let id = insert(&mut reg, p.clone());
        reg.base.push(id);
        original.push(p);
    }
    let mut total = 0usize;
    let mut trials = vec![];
    let mut seen = BTreeSet::new();
    let proposals: Vec<(i64, [usize; 2])> =
        serde_json::from_value(scan["residue"].clone()).map_err(|e| e.to_string())?;
    for (d, ranks) in proposals {
        let [i, j] = ranks;
        if i == 0
            || j <= i
            || j > order.len()
            || !seen.insert(ranks)
            || d >= 0
            || order[i - 1] == order[j - 1]
        {
            return Err("invalid order change".into());
        }
        if j > i + 1 {
            continue;
        }
        let left = i.saturating_sub(radius).max(1);
        let right = (j + radius).min(order.len());
        let positions = dates_in(dates[left - 1], dates[right + 1], right - left + 1)?;
        total += positions.len();
        if total > 15_000_000 {
            return Err("reduce the batch".into());
        }
        let roots = order[left - 1..right]
            .iter()
            .flat_map(|&t| scan::affected(t))
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect::<Vec<_>>();
        let mut packed = Vec::with_capacity(positions.len() * roots.len());
        for &root in &roots {
            let mut path = original[root].clone();
            let mut vars = vec![];
            for (ix, t) in patterns[root].iter().enumerate() {
                let at = t.unsigned_abs() as usize;
                if (left..=right).contains(&at) {
                    let mapped = if at == i {
                        j
                    } else if at == j {
                        i
                    } else {
                        at
                    };
                    vars.push((mapped - left, t.signum(), ix));
                }
            }
            if vars.is_empty() {
                return Err("no changed events".into());
            }
            vars.sort_unstable_by_key(|v| v.0);
            let mut indices = vars.iter().map(|v| v.2).collect::<Vec<_>>();
            indices.sort_unstable();
            let mut found = std::collections::HashMap::<[u16; 6], u32>::new();
            for choice in &positions {
                let mut row = [0; 6];
                for (idx, v) in vars.iter().enumerate() {
                    row[idx] = choice[v.0];
                }
                if let Some(&known) = found.get(&row) {
                    packed.push(known);
                    continue;
                }
                for (z, &ix) in indices.iter().enumerate() {
                    path[ix] = vars[z].1 * row[z] as i16;
                }
                if root >= 512 && !scan::valid(&path) {
                    return Err("invalid addition".into());
                }
                let id =
                    u32::try_from(insert(&mut reg, path.clone())).map_err(|_| "too many paths")?;
                found.insert(row, id);
                packed.push(id);
            }
        }
        trials.push(Window {
            left,
            right,
            ranks,
            target: d,
            variants: positions,
            packed,
            roots,
        });
    }
    let raw = reg.ids.keys().filter(|v| v.len() == 16).count();
    let dots = reg.ids.len() - raw;
    eprintln!(
        "{} swaps, {total} placements, {raw} input and {dots} partial patterns",
        trials.len()
    );
    let values = reg.price_for(&other, jobs, key)?;
    let lo = reg.base.iter().map(|&j| values[j]).sum::<i64>() - book.price.deduction;
    if scan["base"] != lo || -(-lo).div_euclid(unit) != score as i64 {
        return Err(format!("base price mismatch {lo}"));
    }
    let threshold = (score as i64 - 1) * unit;
    let mut winners = vec![];
    let mut residue = vec![];
    let mut count = 0usize;
    for t in &trials {
        let n = t.variants.len();
        let mut changes = vec![0i64; n];
        for (root, ids) in t.roots.iter().zip(t.packed.chunks_exact(n)) {
            let old = values[reg.base[*root]];
            for (diff, &j) in changes.iter_mut().zip(ids) {
                *diff += values[j as usize] - old;
            }
        }
        let (best, &gain) = changes.iter().enumerate().max_by_key(|&(_, v)| v).unwrap();
        if gain < t.target {
            return Err("a larger window lost the original placement".into());
        }
        if gain > t.target {
            count += 1;
        }
        if lo + gain <= threshold {
            residue.push((gain, t.ranks));
        }
        winners.push((t.ranks, t.left, t.right, t.target, gain, &t.variants[best]));
    }
    residue.sort_unstable();
    Ok(json!({"sha":key,"unit":unit,"base":lo,"radius":radius,
        "input":raw,"dots":dots,"tested":trials.len(),"placements":total,
        "improved":count,"remaining":residue.len(),"residue":residue,
        "details":winners,"seconds":start.elapsed().as_secs_f64()}))
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn ordered_dates_are_exact() {
        for k in 1..=5 {
            let choices = dates_in(4, 12, k).unwrap();
            assert!(choices.windows(2).all(|p| p[0] < p[1]));
            assert!(choices.iter().all(|p| p.len() == k
                && p[0] > 4
                && p[k - 1] < 12
                && p.windows(2).all(|q| q[0] < q[1])));
            assert_eq!(choices.len(), [1, 7, 21, 35, 35, 21][k]);
        }
    }
    #[test]
    fn enumerate_admissible_dates() {
        let dates = [0, 2, 4, 8, 10, 12];
        for i in 1..4 {
            for j in i + 1..5 {
                let mut expected = vec![];
                for x in 1..12 {
                    for y in 1..12 {
                        let mut v = dates;
                        v[i] = x;
                        v[j] = y;
                        if v.windows(2).all(|p| p[0] < p[1]) {
                            expected.push([x, y]);
                        }
                    }
                }
                let got = placements(&dates, [i, j]);
                assert_eq!(got, expected);
                assert!(got.contains(&[dates[i], dates[j]]));
            }
        }
        assert_eq!(moved(&[2, -4, 8, 10], [4, 8], [3, 7]), vec![2, 3, -7, 10]);
    }
}
