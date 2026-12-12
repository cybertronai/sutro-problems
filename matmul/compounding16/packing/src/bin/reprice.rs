//! Transfer a table of storage rents between verified programs. Match
//! arithmetic ranks, then map prices within each gap between ranks. This
//! is a starting point for the solver. It makes no claim about the child.
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;
use sutro16::{Archive, Code, Program};
use sutro_pack::clock::exact::{scale, strip, Row};
use sutro_pack::expanded::{project_prices, Site};

fn cuts(p: &Program, sites: &[Site], products: bool) -> Result<Vec<usize>, String> {
    let mut at = vec![0];
    let mut j = 0;
    for (i, op) in p.ops.iter().enumerate() {
        while j < sites.len() && sites[j].0 == i {
            j += 1;
        }
        if op.code == Code::Mul || (!products && op.code == Code::Add) {
            at.push((i + j + 1) * 2);
        }
    }
    if j != sites.len() {
        return Err("Extra slot after termination".into());
    }
    at.push((p.ops.len() + j) * 2 + 1);
    Ok(at)
}
fn project(old: &[usize], new: &[usize], t: usize) -> usize {
    let i = old.partition_point(|&v| v <= t) - 1;
    let a = old[i];
    let b = new[i];
    let x = old[i + 1] - a - 1;
    let y = new[i + 1] - b - 1;
    b + if x > 0 { ((t - a) * y + x / 2) / x } else { 0 }
}
fn main() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let src = args
        .next()
        .ok_or("Use SOURCE_JSON TARGET_SHA DEST_JSON [--products]")?;
    let mut db = Archive::open()?;
    let key = db.identify(&args.next().ok_or("Expected target key")?)?;
    let dest = PathBuf::from(args.next().ok_or("Expected output file")?);
    let products = match args.next().as_deref() {
        None => false,
        Some("--products") => true,
        _ => return Err("Unknown alignment option".into()),
    };
    if dest.exists() || args.next().is_some() {
        return Err("Use a fresh destination and valid options".into());
    }
    let d: Value = serde_json::from_slice(&fs::read(src).map_err(|e| e.to_string())?)
        .map_err(|e| e.to_string())?;
    let origin = d["ir_sha256"].as_str().ok_or("Missing source digest")?;
    let source = Program::parse(&db.fetch(origin)?)?;
    let target = Program::parse(&db.fetch(&key)?)?;
    let before = source.verify()?;
    let after = target.verify()?;
    let p = strip(&source)?.0;
    let q = strip(&target)?.0;
    let spec = &d["relay_paths"];
    if !spec["motion"].is_null() || spec.get("stripped_ops").is_some_and(|v| v != p.ops.len()) {
        return Err("Expected original arithmetic ranks".into());
    }
    let sites: Vec<Site> = spec
        .get("sites")
        .map(|v| serde_json::from_value(v.clone()))
        .transpose()
        .map_err(|e| e.to_string())?
        .unwrap_or_default();
    let old = cuts(&p, &sites, products)?;
    let new = cuts(&q, &[], products)?;
    if old.len() != new.len() {
        return Err("Different arithmetic counts".into());
    }
    let rows: Vec<Row> =
        serde_json::from_value(spec["expanded_prices"].clone()).map_err(|e| e.to_string())?;
    let k = 1 + target.tiers.iter().max().ok_or("Missing tiers")?;
    let mut combined = BTreeMap::<(usize, usize), i64>::new();
    const UNIT: i64 = 7_207_200;
    for &(z, t, c, b) in &rows {
        if t >= *old.last().unwrap() || z == 0 || b <= 0 || c < 0 || c > 1_000_000_000 {
            return Err("Bad source rent".into());
        }
        if z > k {
            continue;
        }
        let v = project(&old, &new, t);
        let add = (c as i128 * UNIT as i128 + b as i128 / 2) / b as i128;
        if add > 1_000_000_000 {
            return Err("Price out of range".into());
        }
        if add > 0 {
            *combined.entry((z, v)).or_default() += add as i64;
        }
    }
    let fresh = combined
        .into_iter()
        .map(|((z, t), n)| {
            let (mut a, mut b) = (n, UNIT);
            while b > 0 {
                (a, b) = (b, a % b);
            }
            (z, t, n / a, UNIT / a)
        })
        .collect::<Vec<_>>();
    scale(&fresh, &[])?;
    let projection = (0..=q.ops.len() * 2).map(|t| t / 2).collect::<Vec<_>>();
    let reduced = project_prices(&fresh, &projection)?;
    let warm = json!({"ir_sha256":key,"allows_sums":true,"modeled_tiers":k,"capacity_prices":reduced,
        "input_trees":{"first":0,"count":512},"relay_paths":{"scope":"sums","owners":[],"expanded_prices":fresh,"stripped_ops":q.ops.len()}});
    fs::write(&dest, format!("{warm}\n")).map_err(|e| e.to_string())?;
    println!(
        "{}",
        json!({"origin":origin,"target":key,"before":before,"after":after,"anchors":old.len()-2,
        "source_rents":rows.len(),"target_rents":fresh.len(),"file":dest})
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn endpoints_and_monotonicity() {
        let a = [0, 2, 8, 14, 15];
        let b = [0, 6, 8, 16, 19];
        let ages = (0..15).map(|v| project(&a, &b, v)).collect::<Vec<_>>();
        assert_eq!(&ages[..3], &[0, 5, 6]);
        assert_eq!(ages[7], 7);
        assert_eq!(ages[13], 15);
        assert!(ages.windows(2).all(|p| p[0] <= p[1]));
        assert!((0..15).all(|t| project(&a, &a, t) == t));
    }
}
