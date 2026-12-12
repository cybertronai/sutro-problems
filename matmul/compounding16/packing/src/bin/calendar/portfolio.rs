//! Compare equal-scoring programs by the movement of every product,
//! independently of the number and placement of copies and additions.
use super::*;

struct Layout {
    rank: Vec<usize>,
    product: Vec<usize>,
}

fn index(order: &[u16]) -> Result<Layout, String> {
    let mut rank = vec![0; 4096];
    let mut product = vec![0; 4096];
    let mut count = 0;
    for (i, &tag) in order.iter().enumerate() {
        let c = tag as usize / 17;
        let k = tag as usize % 17;
        if k == 16 {
            continue;
        }
        let key = c * 16 + k;
        if key >= 4096 || rank[key] != 0 {
            return Err("duplicate product".into());
        }
        count += 1;
        rank[key] = i + 1;
        product[key] = count;
    }
    if count != 4096 {
        return Err("missing product".into());
    }
    Ok(Layout { rank, product })
}

fn movement(x: &[usize], y: &[usize]) -> [usize; 4] {
    let mut a = [0; 4];
    for (&i, &j) in x.iter().zip(y) {
        let d = i.abs_diff(j);
        a[0] += usize::from(d != 0);
        a[1] += d;
        a[2] = a[2].max(d);
        a[3] += usize::from(d > 8);
    }
    a
}

pub(super) fn profile(
    db: &mut Archive,
    parent: &[u16],
    key: &str,
    n: usize,
) -> Result<Value, String> {
    let reference = index(parent)?;
    let mut seen = BTreeMap::<String, usize>::new();
    let mut rows: Vec<Value> = vec![];
    let leaders = db.leaders(n)?;
    for (sha, cost) in &leaders {
        let body = db.fetch(sha)?;
        let p = Program::parse(&body)?;
        let alt = order(&p)?;
        let sig = sha256(
            &alt.iter()
                .map(|t| char::from_u32(*t as u32).unwrap())
                .collect::<String>(),
        );
        if let Some(&j) = seen.get(&sig) {
            let mut k = rows[j]["count"].as_u64().unwrap();
            k += 1;
            rows[j]["count"] = json!(k);
            if *cost == rows[j]["score"]
                && p.ops.len() - 7936 < rows[j]["copies"].as_u64().unwrap() as usize
            {
                rows[j]["sha"] = json!(sha);
                rows[j]["copies"] = json!(p.ops.len() - 7936);
            }
            continue;
        }
        let layout = index(&alt)?;
        let rank = movement(&reference.rank, &layout.rank);
        let product = movement(&reference.product, &layout.product);
        let different = parent.iter().zip(&alt).filter(|(x, y)| x != y).count();
        let same_out = parent
            .iter()
            .zip(&alt)
            .filter(|(x, y)| x != y && **x / 17 == **y / 17)
            .count();
        let switched = parent
            .iter()
            .zip(&alt)
            .filter(|(x, y)| (**x % 17 == 16) != (**y % 17 == 16))
            .count();
        seen.insert(sig, rows.len());
        rows.push(
            json!({"sha":sha,"score":cost,"copies":p.ops.len()-7936,"count":1,
            "rank":rank,"product":product,"positions":different,"same":same_out,"switch":switched}),
        );
    }
    Ok(json!({"sha":key,"checked":leaders.len(),"unique":seen.len(),"orders":rows}))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn product_and_arithmetic_distance_differ() {
        let mut order = (0..256_u16)
            .flat_map(|c| (0..16).map(move |k| c * 17 + k))
            .collect::<Vec<_>>();
        let base = index(&order).unwrap();
        order.insert(0, 16);
        let alt = index(&order).unwrap();
        assert_eq!(movement(&base.rank, &alt.rank), [4096, 4096, 1, 0]);
        assert_eq!(movement(&base.product, &alt.product), [0; 4]);
        order.swap(1, 10);
        let changed = index(&order).unwrap();
        assert_eq!(movement(&base.product, &changed.product), [2, 18, 9, 2]);
        order.push(0);
        assert!(index(&order).is_err());
    }
}
