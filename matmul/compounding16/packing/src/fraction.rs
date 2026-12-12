pub fn fraction(mut x: f64) -> (i64, i64) {
    // Continued fraction, with a decimal fallback. Every nonnegative
    // rational is valid, including these rounded approximations.
    let orig = x;
    let (mut h0, mut h, mut k0, mut k) = (0i64, 1i64, 1i64, 0i64);
    for _ in 0..32 {
        if x > 1e8 {
            break;
        }
        let a = x.floor() as i64;
        let t = k0 + a * k;
        if t > 1000000 {
            break;
        }
        (h0, h, k0, k) = (h, h0 + a * h, k, t);
        if (orig - h as f64 / k as f64).abs() < 1e-8 {
            return (h, k);
        }
        if x == a as f64 {
            break;
        }
        x = 1. / (x - a as f64);
    }
    ((orig * 1000000.).round() as i64, 1000000)
}

/// Keep already compatible rational tables unchanged. When the continued
/// fractions use mutually incompatible denominators, round the cumulative
/// rent per tier. Every interval then changes by at most one tick before
/// the integer check. No claim is made from the floating-point objective.
pub fn common_unit(rows: &mut Vec<crate::clock::exact::Row>) -> Result<(), String> {
    use crate::clock::exact::scale;
    if scale(rows, &[]).is_ok() {
        return Ok(());
    }
    const UNIT: i64 = 7_207_200;
    rows.sort_unstable();
    let mut tier = 0;
    let mut paid = 0i64;
    let mut amount = 0.;
    let mut clean = Vec::with_capacity(rows.len());
    for &(z, t, n, d) in &*rows {
        if n < 0 || d <= 0 || z == 0 {
            return Err("Invalid rent to rescale".into());
        }
        if z != tier {
            tier = z;
            amount = 0.;
            paid = 0;
        }
        amount += n as f64 / d as f64;
        let cumulative = (amount * UNIT as f64).round() as i64;
        if cumulative > paid {
            let cost = cumulative - paid;
            let (mut a, mut b) = (cost, UNIT);
            while b > 0 {
                (a, b) = (b, a % b);
            }
            clean.push((z, t, cost / a, UNIT / a));
            paid = cumulative;
        }
    }
    scale(&clean, &[])?;
    *rows = clean;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn cumulative_rounding_controls_all_lifetime_costs() {
        let mut rows = vec![
            (1, 0, 89, 87),
            (1, 3, 471115, 719153),
            (1, 7, 3799, 789799),
            (2, 0, 23, 29),
            (2, 9, 1757, 1049),
        ];
        let before = rows.clone();
        assert!(crate::clock::exact::scale(&rows, &[]).is_err());
        common_unit(&mut rows).unwrap();
        let sum = |data: &[crate::clock::exact::Row], z, a, b| {
            data.iter()
                .filter(|x| x.0 == z && (a..b).contains(&x.1))
                .map(|&(_, _, n, d)| n as f64 / d as f64)
                .sum::<f64>()
        };
        for z in 1..=2 {
            for a in 0..10 {
                for b in a + 1..=10 {
                    assert!(
                        (sum(&rows, z, a, b) - sum(&before, z, a, b)).abs() < 1.001 / 7_207_200.
                    );
                }
            }
        }
        let scaled = rows.clone();
        common_unit(&mut rows).unwrap();
        assert_eq!(rows, scaled);
    }
}
