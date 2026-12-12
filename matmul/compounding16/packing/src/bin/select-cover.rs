//! Choose a small subset of the conditional integer bounds emitted by
//! "cover". This is an offline set cover on at most 128 cases. It does
//! not establish correctness: both proof checkers rerun the chosen rows.
use serde_json::{json, Value};
use std::collections::HashMap;
use std::io::{self, BufRead};

fn smallest(target: u128, rows: &[u128]) -> Vec<usize> {
    fn solve(todo: u128, rows: &[u128], memo: &mut HashMap<u128, Vec<usize>>) -> Vec<usize> {
        if todo == 0 {
            return vec![];
        }
        if let Some(answer) = memo.get(&todo) {
            return answer.clone();
        }
        // Every solution has to cover this case. Branch only over rows
        // that cover it, starting with the least frequent case.
        let mut remain = todo;
        let mut rare = 0;
        let mut count = usize::MAX;
        while remain != 0 {
            let bit = 1u128 << remain.trailing_zeros();
            remain ^= bit;
            let n = rows.iter().filter(|&&m| m & bit != 0).count();
            if n < count {
                rare = bit;
                count = n;
                if count == 1 {
                    break;
                }
            }
        }
        let mut best = None::<Vec<usize>>;
        for (i, &m) in rows.iter().enumerate() {
            if m & rare == 0 {
                continue;
            }
            // A superset dominates a strict subset and the first row
            // breaks ties between identical restrictions.
            let keep = m & todo;
            if rows.iter().enumerate().any(|(j, &other)| {
                let b = other & todo;
                b & keep == keep && (b != keep || j < i)
            }) {
                continue;
            }
            let mut answer = solve(todo & !m, rows, memo);
            answer.push(i);
            answer.sort_unstable();
            if best
                .as_ref()
                .is_none_or(|b| (answer.len(), &answer) < (b.len(), b))
            {
                best = Some(answer);
            }
        }
        let answer = best.expect("target must be a subset of the union");
        memo.insert(todo, answer.clone());
        answer
    }
    solve(target, rows, &mut HashMap::new())
}

fn choose(data: &[Value]) -> Result<Value, String> {
    let base = data.first().ok_or("Pass cover output on standard input")?;
    let score = base["score"].as_i64().ok_or("Missing integer target")?;
    let mut domain = None;
    let mut sets = vec![];
    let mut union = 0;
    for r in data {
        if ["score", "sha", "sites", "moves_per_input", "keep"]
            .iter()
            .any(|k| r[*k] != base[*k])
        {
            return Err("Mismatched coverage inputs".into());
        }
        let unit = r["unit"]
            .as_i64()
            .filter(|&v| v > 0)
            .ok_or("Invalid price scale")?;
        let costs = r["cost"].as_array().ok_or("Missing case list")?;
        if costs.len() > 128 || !costs.len().is_power_of_two() {
            return Err("Use 1 to 128 power-of-two cases".into());
        }
        let mut bits = 0u128;
        let mut active = 0u128;
        for (i, cost) in costs.iter().enumerate() {
            if cost.is_null() {
                continue;
            }
            active |= 1u128 << i;
            let cost = cost.as_i64().ok_or("Invalid conditional cost")?;
            if i128::from(cost) > (i128::from(score) - 1) * i128::from(unit) {
                bits |= 1u128 << i
            }
        }
        if active & 1 == 0
            || domain
                .replace((costs.len(), active))
                .is_some_and(|d| d != (costs.len(), active))
        {
            return Err("Inconsistent feasible cases".into());
        }
        union |= bits;
        sets.push(bits);
    }
    let chosen = smallest(union, &sets);
    let list = |mut mask: u128| {
        let mut out = vec![];
        while mask != 0 {
            out.push(mask.trailing_zeros());
            mask &= mask - 1;
        }
        out
    };
    let (n, active) = domain.unwrap();
    let all = u128::MAX >> (128 - n);
    Ok(
        json!({"score":score,"tables":sets.len(),"chosen":chosen.iter().map(|&i|data[i]["name"].clone()).collect::<Vec<_>>(),
        "positions":chosen,"closed":union.count_ones(),"impossible":list(all&!active),"open":list(active&!union)}),
    )
}
fn main() -> Result<(), String> {
    let data = io::stdin()
        .lock()
        .lines()
        .map(|line| {
            serde_json::from_str::<Value>(&line.map_err(|e| e.to_string())?)
                .map_err(|e| e.to_string())
        })
        .collect::<Result<Vec<_>, String>>()?;
    println!("{}", choose(&data)?);
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn exact_minimum() {
        assert_eq!(smallest(63, &[15, 19, 44, 16, 32]), vec![1, 2]);
        assert_eq!(smallest(15, &[3, 3, 7, 8]), vec![2, 3]);
        assert!(smallest(0, &[0, 0]).is_empty());
    }
    #[test]
    fn handle_nulls_and_rounding() {
        let a = json!({"name":"base","score":15,"unit":10,"cost":[150,140,130,null]});
        let mut b = json!({"name":"next","score":15,"unit":3,"cost":[41,43,42,null]});
        let r = choose(&[a.clone(), b.clone()]).unwrap();
        assert_eq!(r["open"], json!([2]));
        assert_eq!(r["impossible"], json!([3]));
        assert_eq!(r["positions"], json!([0, 1]));
        b["cost"][3] = json!(45);
        assert!(choose(&[a, b]).is_err());
    }
}
