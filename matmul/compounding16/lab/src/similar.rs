//! Rank fresh changes by their distance from historical examples. The
//! reference table contains aggregate features, never executable edits.
//! Recomputing the inputs is a separate, deterministic replay.
use serde_json::Value;
use std::sync::LazyLock;
use sutro_fragment::{cache::profile, Fragment};

const SIZE: usize = 96;
static EXAMPLES: LazyLock<Vec<[u8; SIZE]>> = LazyLock::new(|| {
    let rows: Vec<Value> =
        serde_json::from_str(include_str!("../examples.json")).expect("frozen repair data");
    assert_eq!(rows.len(), 5);
    rows.into_iter()
        .map(|mut row| {
            let v: Vec<u8> =
                serde_json::from_value(row["profile"].take()).expect("histogram counts");
            v.try_into().expect("profile width")
        })
        .collect()
});

fn distance(x: &[u8; SIZE], y: &[u8; SIZE], end: usize) -> i32 {
    x[..end]
        .iter()
        .zip(&y[..end])
        .map(|(a, b)| a.abs_diff(*b) as i32)
        .sum()
}

fn closest(v: &[u8; SIZE], end: usize) -> (i32, usize) {
    EXAMPLES
        .iter()
        .enumerate()
        .map(|(i, x)| (distance(x, v, end), i))
        .min()
        .unwrap()
}

pub fn priority(f: &Fragment, arm: &str, rank: i32, reuse: i32) -> i32 {
    let v = profile(f);
    let (near, _) = closest(&v, if arm == "similar_cross" { 48 } else { SIZE });
    let reachable = if v[89] == 0 { -4000 } else { 0 };
    let score = match arm {
        "similar_only" => -16 * near + rank % 13,
        "similar_rare" => rank + 2 * near.min(140),
        "similar_sparse" => {
            rank + reuse / 2 - 2 * near - 8 * (v[89] as i32 - 4).abs() - 18 * (v[84] as i32)
        }
        "similar_cross" => rank + reuse / 2 - 6 * near,
        _ => rank + reuse / 3 - 3 * near,
    };
    score + reachable
}

pub fn describe(f: &Fragment) -> Value {
    let v = profile(f);
    let (d, i) = closest(&v, SIZE);
    serde_json::json!({"reference":i,"distance":d,"slack":v[89]})
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn known_windows_recover_themselves() {
        for (i, p) in EXAMPLES.iter().enumerate() {
            assert_eq!(closest(p, SIZE), (0, i));
            assert_ne!(p[89], 0);
        }
    }
}
