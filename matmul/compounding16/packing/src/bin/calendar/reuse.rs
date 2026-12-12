//! An exact price computed for one permutation can certify many orders.
//! At that price the capacity charge and every request outside the union
//! of touched inputs and outputs are identical. Replace just the affected
//! minima. All transferred bounds go through the ordinary window audit.
use super::*;

#[derive(Default)]
pub(super) struct Pool {
    ready: BTreeMap<Vec<usize>, Value>,
    initial: BTreeMap<Vec<i16>, i64>,
}

fn total(
    book: &Book,
    cache: &mut BTreeMap<Vec<i16>, i64>,
    patterns: &[Vec<i16>],
) -> Result<i64, String> {
    let mut subtotal = 0;
    for p in patterns {
        let v = if let Some(&v) = cache.get(p) {
            v
        } else {
            let v = book.lookup(p)?;
            cache.insert(p.clone(), v);
            v
        };
        subtotal += v;
    }
    Ok(subtotal)
}

fn requests(
    original: &[Vec<i16>],
    ids: &[usize],
    first: usize,
    src: &[usize],
) -> Result<Vec<Vec<i16>>, String> {
    let mut dest = vec![0; src.len()];
    for (i, &j) in src.iter().enumerate() {
        dest[j - first] = i;
    }
    ids.iter()
        .map(|&id| {
            let p = windows::relocated(&original[id], first, &dest);
            if id >= 512 && !scan::valid(&p) {
                return Err("invalid sum in sibling order".into());
            }
            Ok(p)
        })
        .collect()
}

impl Pool {
    pub(super) fn take(&mut self, src: &[usize]) -> Option<Value> {
        self.ready.remove(src)
    }

    pub(super) fn share(
        &mut self,
        book: &Book,
        order: &[u16],
        cache: &Shared<'_>,
        score: usize,
        result: &Value,
        later: &[(&Vec<usize>, usize, usize)],
    ) -> Result<(), String> {
        let spec = &result["case"];
        let src: Vec<usize> =
            serde_json::from_value(spec["sources"].clone()).map_err(|e| e.to_string())?;
        let (first, last) = windows::range(order, &src)?;
        let waiting = later
            .iter()
            .filter(|(s, i, j)| *i == first && *j == last && !self.ready.contains_key(*s))
            .map(|&(s, _, _)| s)
            .collect::<Vec<_>>();
        if waiting.is_empty() {
            return Ok(());
        }
        let r = active_prices(book, order, &src, cache.patterns, spec)?;
        let changed = r.update(book, &parse_delta(&result["delta"], &r)?)?;
        let ids = order[first - 1..last]
            .iter()
            .copied()
            .flat_map(scan::affected)
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect::<Vec<_>>();
        let mut fees = BTreeMap::new();
        let start = requests(cache.patterns, &ids, first, &src)?;
        let common =
            result["best"].as_i64().ok_or("missing bound")? - total(&changed, &mut fees, &start)?;
        let original = result["base"].as_i64().ok_or("missing initial bound")?
            - total(book, &mut self.initial, &start)?;
        let unit = book.price.unit;
        for next in waiting {
            let tick = Instant::now();
            let p = requests(cache.patterns, &ids, first, next)?;
            let best = common + total(&changed, &mut fees, &p)?;
            if best <= (score as i64 - 1) * unit {
                continue;
            }
            let base = original + total(book, &mut self.initial, &p)?;
            // Keep the zero-change witness when it is already stronger.
            let (bound, delta) = if base >= best {
                (base, json!([]))
            } else {
                (best, result["delta"].clone())
            };
            let mut other = spec.clone();
            other["sources"] = json!(next);
            self.ready.insert(
                next.clone(),
                json!({
                    "prices":result["prices"],"case":other,"base":base,"best":bound,"unit":unit,
                    "ceiling":-(-bound).div_euclid(unit),"solved":true,"rounds":[],"delta":delta,
                    "seconds":tick.elapsed().as_secs_f64(),"shared":src
                }),
            );
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn move_every_request_on_a_shared_input() {
        let mut initial = vec![vec![]; 513];
        initial[0] = vec![1, 3, 7, 9];
        initial[512] = vec![3, 4, -5, 8, -9];
        let q = requests(&initial, &[0, 512], 3, &[4, 3, 5, 7, 6]).unwrap();
        assert_eq!(q[0], [1, 4, 6, 9]);
        assert_eq!(q[1], [3, 4, -5, 8, -9]);
        assert!(requests(&initial, &[0, 512], 3, &[5, 3, 4]).is_err());
    }
}
