//! Integer check separate from row generation and optimization. Price
//! each use from scratch. For every directed choice the two suppliers'
//! quotations sum to a potential difference at the output, hence cancel
//! when the choices form a permutation. No floating point arithmetic,
//! solver, pair offset formula or pair-interaction table is used here.
use super::{read, Tables};
use serde_json::{json, Value};
use std::path::Path;

pub(super) fn check(tab: &Tables, file: &Path) -> Result<Value, String> {
    let v = read(file)?;
    if v["sha"] != tab.key
        || v["unit"] != tab.unit
        || v["prices"] != tab.price_key
        || v["axis"] != 3
        || v["trees"] != 512
        || !tab.exact
        || tab.double.iter().any(|d| d.len() != 27000)
    {
        return Err("Supply a complete two-axis proof and recomputed exact tables".into());
    }
    let scale = v["scale"]
        .as_i64()
        .filter(|x| (1..=1_000_000_000).contains(x))
        .ok_or("bad multiplier")? as i128;
    let numbers = |name: &str, n: usize| -> Result<Vec<i128>, String> {
        let row: Vec<i64> = serde_json::from_value(v[name].clone()).map_err(|e| e.to_string())?;
        if row.len() != n {
            return Err(format!("wrong length of {name}"));
        }
        Ok(row.into_iter().map(i128::from).collect())
    };
    let potential = numbers("potential", 4096)?;
    let alpha = numbers("alpha", 65536)?;
    let mut singles = [0u64; 2];
    let mut pairs = [0u64; 2];
    let mut exact_one = [0u64; 2];
    let mut exact_two = [0u64; 2];
    for r in 0..512 {
        let side = usize::from(r >= 256);
        let k = if side == 0 { r % 16 } else { (r - 256) / 16 };
        let mut quote = [[0i128; 16]; 16];
        for x in 0..16 {
            let (i, j) = if side == 0 { (r / 16, x) } else { (x, r % 16) };
            let base = (i * 16 + j) * 16;
            for d in 0..16 {
                let edge = (base + k) * 16 + d;
                let asset = tab.single[i * 16 + k][j][d] as i128 * scale - alpha[edge];
                let price = if side == 0 {
                    asset
                } else {
                    potential[base + d] - potential[base + k] - asset
                };
                let paid = tab.single[r][x][d] as i128 * scale;
                if d == k {
                    if paid != 0 || price != 0 {
                        return Err("nonzero identity".into());
                    }
                } else {
                    if price > paid {
                        return Err(format!("single-read charge overrun {r} {x} {d}"));
                    }
                    singles[side] += 1;
                    exact_one[side] += u64::from(price == paid);
                }
                quote[x][d] = price;
            }
        }
        let mut values = tab.double[r].iter();
        for x in 0..15 {
            for y in x + 1..16 {
                for a in (0..16).filter(|&z| z != k) {
                    for b in (0..16).filter(|&z| z != k) {
                        let paid = *values.next().ok_or("incomplete pair table")? as i128 * scale;
                        let price = quote[x][a] + quote[y][b];
                        if price > paid {
                            return Err(format!("double-read charge overrun {r} {x} {a} {y} {b}"));
                        }
                        pairs[side] += 1;
                        exact_two[side] += u64::from(price == paid);
                    }
                }
            }
        }
        if values.next().is_some() {
            return Err("long pair table".into());
        }
    }
    Ok(
        json!({"sha":tab.key,"prices":tab.price_key,"unit":tab.unit,"scale":v["scale"],
              "singles":singles,"pairs":pairs,"single_equal":exact_one,"pair_equal":exact_two}),
    )
}
