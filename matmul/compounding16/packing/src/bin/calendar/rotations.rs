//! Both orientations of a cycle of three distinct labels. A label is an
//! output and a contraction index (or "add"). Two moved instructions may
//! use the same raw input or contribute to the same output. Move all of
//! its requests before pricing that group, so common reads cancel.
use super::*;

fn rotate(pattern: &[i16], ranks: &[usize; 3]) -> Vec<i16> {
    let mut result = pattern.to_vec();
    for t in &mut result {
        if let Some(i) = ranks.iter().position(|&n| n == t.unsigned_abs() as usize) {
            *t = t.signum() * ranks[(i + 1) % 3] as i16;
        }
    }
    result.sort_unstable_by_key(|t| t.unsigned_abs());
    result
}

pub(super) fn scan(
    book: &Book,
    key: &str,
    base: Order,
    width: usize,
    jobs: usize,
) -> Result<Value, String> {
    if !(2..=16).contains(&width) {
        return Err("rotation span must be 2..16".into());
    }
    let start = Instant::now();
    let mut batch = Registry::new();
    let before = schedules(&base)?;
    batch.remember(key.into(), 0, base.clone(), 0)?;
    let mut candidates = vec![];
    let mut rejected = 0;
    for z in 2..base.len() {
        for x in z.saturating_sub(width)..z - 1 {
            for y in x + 1..z {
                let (a, b, c) = (base[x], base[y], base[z]);
                // A repeated label would be a swap or a no-op.
                if a == b || b == c || a == c {
                    continue;
                }
                let mut roots = scan::affected(a);
                roots.extend(scan::affected(b));
                roots.extend(scan::affected(c));
                roots.sort_unstable();
                roots.dedup();
                for ranks in [[x + 1, y + 1, z + 1], [x + 1, z + 1, y + 1]] {
                    let list = roots
                        .iter()
                        .map(|&r| (r, rotate(&before[r], &ranks)))
                        .filter(|(r, v)| v != &before[*r])
                        .collect::<Vec<_>>();
                    if list.iter().any(|(r, v)| *r >= 512 && !scan::valid(v)) {
                        rejected += 1;
                        continue;
                    }
                    let mut changes = vec![];
                    for (r, pattern) in list {
                        let n = batch.ids.len();
                        let j = *batch.ids.entry(pattern).or_insert(n);
                        changes.push((r, j));
                    }
                    candidates.push((ranks, changes));
                }
            }
        }
    }
    let inputs = batch.ids.keys().filter(|v| v.len() == 16).count();
    let outputs = batch.ids.len() - inputs;
    eprintln!(
        "{} rotations, {inputs} input requests, {outputs} reductions",
        candidates.len()
    );
    let fees = batch.price(book, jobs)?;
    let unit = book.price.unit;
    let lo = batch.base.iter().map(|&j| fees[j]).sum::<i64>() - book.price.deduction;
    let mut negative = vec![];
    let mut counts = [[[0usize; 3]; 4]; 2];
    let mut tied = 0;
    for (ranks, changes) in &candidates {
        let mut delta = [0, 0];
        for &(r, k) in changes {
            delta[usize::from(r >= 512)] += fees[k] - fees[batch.base[r]];
        }
        let cost = delta[0] + delta[1];
        let labels = ranks.map(|t| base[t - 1]);
        let adds = labels.iter().filter(|&&c| c % 17 == 16).count();
        let backward = usize::from(ranks[1] > ranks[2]);
        counts[backward][adds][(cost.signum() + 1) as usize] += 1;
        tied += usize::from(cost == 0);
        if cost < 0 {
            negative.push((
                cost,
                ranks.map(|t| book.times[t] / 2),
                delta,
                labels,
                *ranks,
            ));
        }
    }
    negative.sort();
    let cycles = negative.iter().map(|entry| entry.1).collect::<Vec<_>>();
    Ok(
        json!({"sha":key,"unit":unit,"base":lo,"raw":inputs,"dots":outputs,
        "width":width,"rejected":rejected,"tested":candidates.len(),"tied":tied,"counts":counts,
        "negative":negative,"cycles":cycles,"seconds":start.elapsed().as_secs_f64()}),
    )
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn one_rotation_may_touch_one_input_twice() {
        assert_eq!(rotate(&[1, 2, 6, 9], &[2, 4, 6]), [1, 2, 4, 9]);
        assert_eq!(rotate(&[1, 2, 6, 9], &[2, 6, 4]), [1, 4, 6, 9]);
        assert_eq!(rotate(&[1, 2, -3, 6, -7], &[2, 3, 6]), [1, 2, 3, -6, -7]);
        let mut q = vec![1, 2, -3, 6, -7];
        for _ in 0..3 {
            q = rotate(&q, &[2, 3, 6]);
        }
        assert_eq!(q, [1, 2, -3, 6, -7]);
    }
}
