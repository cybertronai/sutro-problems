//! Transfer a previous witness into a new search. The source prices
//! need not certify the new order. Return the combined price changes on
//! the original calendar and verify them before writing the receipt.
use super::*;

fn combine(earlier: &Value, later: &Value) -> Result<Vec<(usize, usize, i64)>, String> {
    let mut charges = BTreeMap::<(usize, usize), i64>::new();
    for doc in [earlier, later] {
        let rows: Vec<(usize, usize, i64)> =
            serde_json::from_value(doc.clone()).map_err(|e| e.to_string())?;
        for (z, t, d) in rows {
            let val = charges.entry((z, t)).or_default();
            *val = val.checked_add(d).ok_or("price overflow")?;
        }
    }
    Ok(charges
        .into_iter()
        .filter(|(_, d)| *d != 0)
        .map(|((z, t), d)| (z, t, d))
        .collect())
}

pub(crate) fn refine(
    base: &Book,
    order: &[u16],
    score: usize,
    doc: Value,
    hash: String,
    jobs: usize,
    iterations: usize,
) -> Result<Value, String> {
    let seed = &doc["seed"];
    if seed["prices"] != hash || seed["unit"] != base.price.unit || iterations == 0 {
        return Err("need compatible starting prices".into());
    }
    let start = &seed["case"];
    let extension = embed(base, start)?;
    let table = extension.as_ref().unwrap_or(base);
    let (parent, _, _, previous) = apply_move(order, start)?;
    let original = active_prices(table, order, &parent, &schedules(&previous)?, start)?;
    let warm = original.update(table, &parse_delta(&seed["delta"], &original)?)?;
    let spec = doc["case"].clone();
    if spec.get("embedding").is_some() {
        return Err("use the embedding of the seed".into());
    }
    let (_, i, j, _) = apply_move(order, &spec)?;
    let mut next = run(&warm, order, score, spec, hash.clone(), jobs, iterations)?;
    let delta = combine(&seed["delta"], &next["delta"])?;
    let low = warm.times[i] - 1;
    let high = warm.times[j];
    let dates = delta
        .iter()
        .map(|&(_, t, _)| t)
        .filter(|&t| t < low || t > high)
        .collect::<BTreeSet<_>>();
    let tiers = delta.iter().map(|&(z, _, _)| z).max().unwrap_or(1);
    let mut case = json!({"radius":0,"tiers":tiers,"extra":dates});
    for k in ["ranks", "sources"] {
        if let Some(value) = next["case"].get(k) {
            case[k] = value.clone();
        }
    }
    if extension.is_some() {
        case["embedding"] = start["embedding"].clone();
    }
    next["case"] = case;
    next["delta"] = json!(delta);
    next["shared"] = json!(parent);
    run(base, order, score, next.clone(), hash, jobs, 0)?;
    Ok(next)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn merge_signed_prices_and_remove_cancellations() {
        let a = json!([[1, 2, -7], [2, 4, 8]]);
        let b = json!([[2, 4, -8], [1, 2, 5], [1, 3, 7]]);
        assert_eq!(combine(&a, &b).unwrap(), [(1, 2, -2), (1, 3, 7)]);
        assert!(combine(&a, &json!([[2, 4, i64::MAX]])).is_err());
    }
}
