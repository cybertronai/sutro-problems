//! Permutations that really need the whole window. A change at only
//! two positions is covered by the pair audit, even when those two
//! positions are far apart. A repeated addition label is indistinguishable
//! from another addition to the same output. Keep just one realization.
use super::*;

fn permutations(n: usize) -> Vec<Vec<usize>> {
    fn append(head: &mut Vec<usize>, n: usize, out: &mut Vec<Vec<usize>>) {
        if head.len() == n {
            out.push(head.clone());
        } else {
            for i in 0..n {
                if !head.contains(&i) {
                    head.push(i);
                    append(head, n, out);
                    head.pop();
                }
            }
        }
    }
    let mut list = vec![];
    append(&mut vec![], n, &mut list);
    list
}

/// Source ranks are listed in their new order, unlike directed cycles.
/// No change is made outside [min, max].
pub(super) fn range(order: &[u16], sources: &[usize]) -> Result<(usize, usize), String> {
    let &lo = sources.iter().min().ok_or("missing source ranks")?;
    let &hi = sources.iter().max().unwrap();
    if !(2..=16).contains(&sources.len())
        || lo == 0
        || hi > order.len()
        || hi - lo + 1 != sources.len()
        || sources.iter().collect::<BTreeSet<_>>().len() != sources.len()
        || sources
            .iter()
            .enumerate()
            .all(|(i, &t)| order[t - 1] == order[lo + i - 1])
    {
        return Err("invalid window permutation".into());
    }
    Ok((lo, hi))
}

pub(super) fn relocated(pattern: &[i16], first: usize, destinations: &[usize]) -> Vec<i16> {
    let mut v = pattern.to_vec();
    for t in &mut v {
        let rank = t.unsigned_abs() as usize;
        if let Some(&next) = destinations.get(rank.wrapping_sub(first)) {
            *t = t.signum() * (first + next) as i16;
        }
    }
    v.sort_unstable_by_key(|t| t.unsigned_abs());
    v
}

pub(super) fn scan_window(
    book: &Book,
    key: &str,
    order: &[u16],
    score: usize,
    width: usize,
    jobs: usize,
) -> Result<Value, String> {
    if !(3..=5).contains(&width) {
        return Err("select window length 3, 4 or 5".into());
    }
    let choices = permutations(width);
    let mut reg = Registry::new();
    let before = schedules(order)?;
    reg.remember(key.into(), score, order.to_vec(), 0)?;
    let mut candidates = vec![];
    let (mut duplicate, mut shorter, mut swaps, mut illegal) = (0usize, 0usize, 0usize, 0usize);
    for (start, tags) in order.windows(width).enumerate() {
        let first = start + 1;
        let mut roots = tags
            .iter()
            .copied()
            .flat_map(scan::affected)
            .collect::<Vec<_>>();
        roots.sort_unstable();
        roots.dedup();
        let mut seen = BTreeSet::new();
        for src in &choices {
            let after = src.iter().map(|&i| tags[i]).collect::<Vec<_>>();
            if !seen.insert(after.clone()) {
                duplicate += 1;
                continue;
            }
            if tags[0] == after[0] || tags[width - 1] == after[width - 1] {
                shorter += 1;
                continue;
            }
            if tags[1..width - 1] == after[1..width - 1] {
                swaps += 1;
                continue;
            }
            let mut dest = vec![0; width];
            for (at, &original) in src.iter().enumerate() {
                dest[original] = at;
            }
            let changed = roots
                .iter()
                .map(|&r| (r, relocated(&before[r], first, &dest)))
                .filter(|(r, p)| p != &before[*r])
                .collect::<Vec<_>>();
            if changed.iter().any(|(r, p)| *r >= 512 && !scan::valid(p)) {
                illegal += 1;
                continue;
            }
            let mut edits = vec![];
            for (r, pattern) in changed {
                let next = reg.ids.len();
                let id = *reg.ids.entry(pattern).or_insert(next);
                edits.push((r, id));
            }
            let sources = src.iter().map(|i| first + *i).collect::<Vec<_>>();
            candidates.push((sources, edits));
        }
    }
    let total = choices.len() * (order.len() + 1 - width);
    if duplicate + shorter + swaps + illegal + candidates.len() != total {
        return Err("incomplete partition".into());
    }
    eprintln!(
        "{} legal changes over {} adjacent slots, {} unique schedules",
        candidates.len(),
        width,
        reg.ids.len()
    );
    let fees = reg.price(book, jobs)?;
    let base = reg.base.iter().map(|&j| fees[j]).sum::<i64>() - book.price.deduction;
    let unit = book.price.unit;
    let target = (score as i64 - 1) * unit;
    let mut tied = 0;
    let mut eligible = 0;
    let mut negative = vec![];
    for (sources, edits) in &candidates {
        let lb = base
            + edits
                .iter()
                .map(|&(r, j)| fees[j] - fees[reg.base[r]])
                .sum::<i64>();
        tied += usize::from(lb == base);
        eligible += usize::from(lb <= target);
        if lb < base {
            negative.push((sources, lb));
        }
    }
    Ok(
        json!({"sha":key,"width":width,"unit":unit,"score":score,"base":base,
        "total":total,"duplicate":duplicate,"shorter":shorter,"swaps":swaps,"illegal":illegal,
        "legal":candidates.len(),"tied":tied,"cheaper":negative.len(),"eligible":eligible,
        "negative":negative}),
    )
}

type Change = (usize, Vec<u16>);

/// Strip unchanged edges, then use the remaining sequence of labels to
/// join all the shorter moves to the larger window. This also handles two
/// permutations of equal additions that produce exactly the same order.
fn change(start: usize, old: &[u16], new: &[u16]) -> Option<Change> {
    let mut at = old.iter().zip(new).map(|(x, y)| x != y);
    let first = at.position(|different| different)?;
    let end = first + 1 + at.rposition(|different| different).map_or(0, |i| i + 1);
    Some((start + first, new[first..end].to_vec()))
}

fn available(tags: &[u16], live: &mut [i32; 256]) -> bool {
    for &tag in tags {
        let n = &mut live[tag as usize / 17];
        if tag % 17 == 16 {
            if *n < 2 {
                return false;
            }
            *n -= 1;
        } else {
            *n += 1;
        }
    }
    true
}

/// Materialize a compact inspection table after the detailed audits.
/// The full reports record every move that lowered the initial bound.
/// Other legal changes inherit the parent lower bound, which might be
/// weaker than the exact price for that particular order.
pub(super) fn catalogue(
    folder: &str,
    key: &str,
    hash: &str,
    order: &[u16],
    score: usize,
    width: usize,
) -> Result<Value, String> {
    if !(3..=5).contains(&width) {
        return Err("select 3, 4 or 5 slots".into());
    }
    let mut files = vec![
        "adjacent/cross",
        "adjacent/within",
        "adjacent/cross4",
        "adjacent/within4",
        "rotations/local3",
    ];
    if width > 3 {
        files.push("rotations/local4");
    }
    if width > 4 {
        files.push("rotations/local5");
    }
    let mut inputs = BTreeMap::new();
    let mut index = BTreeMap::new();
    let mut row_refs = vec![];
    let mut unit = 0;
    let mut base = 0;
    for &id in &files {
        let path = std::path::Path::new(folder).join(format!("{id}.report.json"));
        let doc = std::fs::read_to_string(path).map_err(|e| format!("{id}: {e}"))?;
        let data: Value = serde_json::from_str(&doc).map_err(|e| e.to_string())?;
        inputs.insert(id, sha256(&doc));
        if unit == 0 {
            unit = data["unit"].as_i64().ok_or("unit")?;
            base = data["base"].as_i64().ok_or("base")?;
        }
        let target = (score as i64 - 1) * unit;
        if data["sha"] != key
            || data["score"] != score
            || data["prices"] != hash
            || data["unit"] != unit
            || data["base"] != base
            || unit <= 0
            || base <= target
            || base > target + unit
            || data["open"] != json!([])
            || data["closed"] != data["legal"]
        {
            return Err(format!("inconsistent or incomplete study {id}"));
        }
        let rows = data["bounds"].as_array().ok_or("missing bounds")?;
        if data["cheaper"] != rows.len() {
            return Err("incomplete report".into());
        }
        for row in rows {
            let ranks: Vec<usize> = if let Some(r) = row[0].as_u64() {
                vec![r as usize, (r + 1) as usize]
            } else {
                serde_json::from_value(row[0].clone()).map_err(|e| e.to_string())?
            };
            let lo = *ranks.iter().min().ok_or("empty ranks")?;
            let hi = *ranks.iter().max().unwrap();
            if lo == 0
                || hi > order.len()
                || ranks.iter().collect::<BTreeSet<_>>().len() != ranks.len()
            {
                return Err("invalid report ranks".into());
            }
            if hi - lo >= width {
                continue;
            }
            let old = &order[lo - 1..hi];
            let after = if matches!(id, "rotations/local4" | "rotations/local5") {
                range(order, &ranks)?;
                ranks.iter().map(|&r| order[r - 1]).collect::<Vec<_>>()
            } else {
                let mut next = old.to_vec();
                for (i, &r) in ranks.iter().enumerate() {
                    let to = ranks[(i + 1) % ranks.len()];
                    next[to - lo] = old[r - lo];
                }
                next
            };
            let new = change(lo, old, &after).ok_or("unchanged receipt")?;
            let prices: Vec<i64> =
                serde_json::from_value(row[1].clone()).map_err(|e| e.to_string())?;
            let before = *prices.first().ok_or("first price")?;
            let final_bound = *prices.last().unwrap();
            if before >= base || final_bound <= target || final_bound < before {
                return Err("invalid lower bound".into());
            }
            if index.insert(new, 2 + row_refs.len() as i32).is_some() {
                return Err(format!("repeated order in {id}"));
            }
            row_refs.push((before, final_bound));
        }
    }
    let perms = permutations(width);
    let mut matrix = vec![];
    let mut live = [0i32; 256];
    let mut legal = BTreeSet::new();
    let mut valid = 0usize;
    let mut unchanged = 0usize;
    let mut impossible = 0usize;
    let mut used = BTreeSet::new();
    for (i, tags) in order.windows(width).enumerate() {
        let mut row = vec![];
        for src in &perms {
            let after = src.iter().map(|&j| tags[j]).collect::<Vec<_>>();
            if !available(&after, &mut live.clone()) {
                impossible += 1;
                row.push(-1);
            } else if let Some(id) = change(i + 1, tags, &after) {
                valid += 1;
                if let Some(&j) = index.get(&id) {
                    row.push(j);
                    used.insert(j);
                } else {
                    row.push(1);
                }
                legal.insert(id);
            } else {
                row.push(0);
                unchanged += 1;
            }
        }
        matrix.push(row);
        if !available(&tags[..1], &mut live) {
            return Err("invalid base".into());
        }
    }
    if used.len() != row_refs.len() || unchanged + impossible + valid != matrix.len() * perms.len()
    {
        return Err("price or window missing from inspection table".into());
    }
    Ok(
        json!({"sha":key,"score":score,"unit":unit,"base":base,"width":width,
        "prices":hash,"studies":inputs,"order":order,"perms":perms,"matrix":matrix,"prices_by_move":row_refs,
        "unique":legal.len(),"valid":valid,"impossible":impossible,"unchanged":unchanged}),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn positions_are_absolute_and_include_disjoint_swaps() {
        let order = [1, 2, 3, 4, 4, 6, 7];
        assert_eq!(range(&order, &[3, 2, 5, 4]), Ok((2, 5)));
        for bad in [
            &[][..],
            &[0, 1],
            &[2, 2, 4],
            &[2, 4],
            &[6, 8, 7],
            &[5, 4],
            &[1, 2],
        ] {
            assert!(range(&order, bad).is_err());
        }
        let path = [1, 3, -4, 5, -7];
        assert_eq!(relocated(&path, 2, &[1, 0, 3, 2]), [1, 2, 4, -5, -7]);
    }
    #[test]
    fn all_permutations_preserve_signs_and_match_a_direct_rebuild() {
        let base = [1, -1, 0, 1, -1, 1, 0];
        let to_path = |row: &[i16]| {
            row.iter()
                .enumerate()
                .filter(|(_, t)| **t != 0)
                .map(|(i, t)| *t * (i as i16 + 1))
                .collect::<Vec<_>>()
        };
        let mut count = 2;
        for width in 3..=5 {
            let list = permutations(width);
            count *= width;
            assert_eq!(list.len(), count);
            assert_eq!(list.iter().collect::<BTreeSet<_>>().len(), count);
            for src in list {
                let mut next = base;
                let mut dest = vec![0; width];
                for (i, &j) in src.iter().enumerate() {
                    next[i + 1] = base[j + 1];
                    dest[j] = i;
                }
                assert_eq!(relocated(&to_path(&base), 2, &dest), to_path(&next));
            }
        }
    }

    #[test]
    fn identical_additions_do_not_need_a_separate_receipt() {
        assert_eq!(
            change(25, &[16, 6, 16, 16], &[16, 16, 6, 16]),
            Some((26, vec![16, 6]))
        );
        assert_eq!(
            change(10, &[5, 3, 7], &[7, 3, 5]),
            Some((10, vec![7, 3, 5]))
        );
        assert_eq!(change(1, &[16, 16], &[16, 16]), None);
    }
    #[test]
    fn early_sum_depends_only_on_its_output() {
        let mut live = [0; 256];
        assert!(available(&[0, 1, 16, 17], &mut live));
        assert_eq!(live[..2], [1, 1]);
        assert!(!available(&[33], &mut live));
        assert!(available(&[18, 33], &mut live));
    }
}
