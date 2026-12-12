//! Rank swaps of two arithmetic slots. Either position may be an
//! addition. Maintain separately the consumption order of each output
//! and the 16 dates at which each input must be available.
use super::*;

pub(super) fn valid(path: &[i16]) -> bool {
    let mut live = 0;
    for &pos in path {
        if pos < 0 && live < 2 {
            return false;
        }
        live += if pos < 0 { -1 } else { 1 };
    }
    live == 1
}
pub(super) fn affected(tag: u16) -> Vec<usize> {
    let c = tag as usize / 17;
    let k = tag as usize % 17;
    let mut ids = vec![512 + c];
    if k < 16 {
        ids.push(16 * (c / 16) + k);
        ids.push(256 + k * 16 + c % 16);
    }
    ids
}
fn shifted(pattern: &[i16], left: usize, right: usize) -> Vec<i16> {
    let mut v = pattern.to_vec();
    for at in v.iter_mut() {
        let r = at.unsigned_abs() as usize;
        if r == left || r == right {
            *at = at.signum() * (if r == left { right } else { left }) as i16;
        }
    }
    v.sort_unstable_by_key(|r| r.unsigned_abs());
    v
}
pub(super) fn screen(
    book: &Book,
    key: &str,
    base: Order,
    width: usize,
    jobs: usize,
    same_output: bool,
) -> Result<Value, String> {
    range(book, key, base, 1, width, jobs, same_output)
}
pub(super) fn range(
    book: &Book,
    key: &str,
    base: Order,
    minimum: usize,
    width: usize,
    jobs: usize,
    same_output: bool,
) -> Result<Value, String> {
    let clock = Instant::now();
    if !(1..=64).contains(&width) || !(1..=width).contains(&minimum) {
        return Err("select width 1..64".into());
    }
    let mut batch = Registry::new();
    let original = schedules(&base)?;
    batch.remember(key.into(), 0, base.clone(), 0)?;
    let mut trials = vec![];
    let mut rejected = 0;
    for j in 0..base.len() {
        for i in j.saturating_sub(width)..j.saturating_sub(minimum - 1) {
            let (left, right) = (base[i], base[j]);
            if left == right || (left / 17 == right / 17) != same_output {
                continue;
            }
            let mut ids = affected(left);
            ids.extend(affected(right));
            ids.sort();
            ids.dedup();
            let paths = ids
                .into_iter()
                .map(|r| (r, shifted(&original[r], i + 1, j + 1)))
                .filter(|(r, v)| v != &original[*r])
                .collect::<Vec<_>>();
            if paths.iter().any(|(r, v)| *r >= 512 && !valid(v)) {
                rejected += 1;
                continue;
            }
            let mut changes = vec![];
            for (r, pattern) in paths {
                let n = batch.ids.len();
                let id = *batch.ids.entry(pattern).or_insert(n);
                changes.push((r, id));
            }
            trials.push((i + 1, j + 1, changes));
        }
    }
    let inputs = batch.ids.keys().filter(|v| v.len() == 16).count();
    let outputs = batch.ids.len() - inputs;
    eprintln!(
        "{} swaps; pricing {inputs} input requests and {outputs} reductions",
        trials.len()
    );
    let fees = batch.price(book, jobs)?;
    let unit = book.price.unit;
    let lo = batch.base.iter().map(|&j| fees[j]).sum::<i64>() - book.price.deduction;
    let mut negative = vec![];
    let mut tied = 0;
    let mut counts = [0usize; 3];
    let mut groups = vec![[[0usize; 3]; 3]; width];
    for (i, j, changes) in &trials {
        let mut delta = [0, 0];
        for &(r, k) in changes {
            delta[usize::from(r >= 512)] += fees[k] - fees[batch.base[r]];
        }
        let cost = delta[0] + delta[1];
        let (a, b) = (base[*i - 1], base[*j - 1]);
        let kind = usize::from(a % 17 == 16) + usize::from(b % 17 == 16);
        groups[*j - *i - 1][kind][(cost.signum() + 1) as usize] += 1;
        if cost == 0 {
            tied += 1;
        }
        if cost >= 0 {
            continue;
        }
        counts[kind] += 1;
        negative.push((
            cost,
            [book.times[*i] / 2, book.times[*j] / 2],
            delta,
            [a, b],
            [*i, *j],
        ));
    }
    negative.sort();
    let exchanges = negative.iter().map(|entry| entry.1).collect::<Vec<_>>();
    Ok(
        json!({"sha":key,"unit":unit,"base":lo,"raw":inputs,"dots":outputs,"groups":groups,
        "width":width,"rejected":rejected,"tested":trials.len(),"tied":tied,"counts":counts,
        "negative":negative,"exchanges":exchanges,"seconds":clock.elapsed().as_secs_f64()}),
    )
}
fn profile(key: &str, p: &Program) -> Result<Value, String> {
    let score = p.verify()?;
    p.addresses()?;
    let mut fees = [0usize; 4];
    for op in &p.ops {
        let i = match op.code {
            Code::Copy => 0,
            Code::Mul => 1,
            Code::Add => 2,
        };
        fees[i] += p.tiers[op.a] + if i == 0 { 0 } else { p.tiers[op.b] };
    }
    fees[3] = p.outputs.iter().map(|&v| p.tiers[v]).sum();
    if fees.iter().sum::<usize>() != score {
        return Err("cost breakdown".into());
    }
    Ok(json!({"sha":key,"score":score,"reads":fees,"copies":p.ops.len()-7936}))
}
pub(super) fn study(
    book: &Book,
    source: &Program,
    db: &mut Archive,
    key: &str,
    target: &str,
    jobs: usize,
    hash: &str,
) -> Result<Value, String> {
    let child = db.identify(target)?;
    let q = Program::parse(&db.fetch(&child)?)?;
    let mut expected = order(source)?;
    let after = order(&q)?;
    let diff = expected
        .iter()
        .zip(&after)
        .enumerate()
        .filter(|(_, pair)| pair.0 != pair.1)
        .map(|p| p.0)
        .collect::<Vec<_>>();
    if diff.len() != 2 {
        return Err("expected exactly two changed arithmetic positions".into());
    }
    let pair = [diff[0] + 1, diff[1] + 1];
    let (a, b) = (expected[diff[0]], expected[diff[1]]);
    expected.swap(diff[0], diff[1]);
    if after != expected || a / 17 == b / 17 || (a % 17 == 16) == (b % 17 == 16) {
        return Err("not a product/addition swap".into());
    }
    let report = screen(book, key, order(source)?, 4, jobs, false)?;
    let mut winner = None;
    let mut at_least_one = 0;
    for (i, v) in report["negative"].as_array().unwrap().iter().enumerate() {
        if v[4] == json!(pair) {
            winner = Some(
                json!({"rank":i+1,"arithmetic":pair,"slots":v[1],"ticks":v[0],
                "input":v[2][0],"sum":v[2][1],"labels":[[a/17,a%17],[b/17,b%17]]}),
            );
        }
        let lo = report["base"].as_i64().unwrap() + v[0].as_i64().unwrap();
        at_least_one += usize::from(lo <= (source.score() as i64 - 1) * book.price.unit);
    }
    Ok(
        json!({"parent":profile(key,source)?,"after":profile(&child,&q)?,
        "unit":book.price.unit,"prices":hash,"base":report["base"],"width":4,"groups":report["groups"],
        "best_possible":at_least_one,"tested":report["tested"],"rejected":report["rejected"],
        "target":winner.ok_or("selected exchange not found in screen")?}),
    )
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn window_preserves_reduction() {
        let v = [1, 4, -7, 8, -12];
        assert!(valid(&v));
        assert_eq!(shifted(&v, 4, 8), v);
        assert!(valid(&shifted(&v, 7, 9)));
        assert!(!valid(&shifted(&v, 7, 2)));
        assert!(!valid(&shifted(&v, 12, 8)));
    }
}
