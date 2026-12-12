//! Apply exterior reallocation to an imported SSA proposal. Matched
//! symbolic operations inherit their old timestamps. Extra copies get
//! zero time initially. Nearby prices can then move between the new cuts.
use super::{clock::Clock, settle, Archive, Config, Index, Instant, Rates, Value, LANE};
use crate::{
    conflict::{deficits, read},
    json, sha256, Code, Program, N,
};

fn align(t: &Index<'_>, u: &Index<'_>, rates: &Rates) -> (Rates, Vec<usize>) {
    let mut keys = (0..N).collect::<Vec<_>>();
    let mut changed = vec![];
    let mut fees = vec![rates.fees[0]];
    let mut j = 0;
    for (i, &o) in u.p.ops.iter().enumerate() {
        let same = |j: usize| {
            j < t.p.ops.len() && t.p.ops[j].code == o.code && t.tags[N + j] == u.tags[N + i]
        };
        if !same(j) && o.code != Code::Copy {
            j = (j..j.saturating_add(32)).find(|&k| same(k)).unwrap_or(j)
        }
        if same(j) {
            let h = t.p.ops[j];
            if keys[o.a] != h.a || o.code != Code::Copy && keys[o.b] != h.b {
                changed.push(i)
            }
            keys.push(N + j);
            j += 1;
        } else {
            changed.push(i);
            keys.push(usize::MAX);
            if o.code != Code::Copy && j < t.p.ops.len() {
                j += 1
            }
        }
        fees.push(rates.fees[j]);
    }
    fees.push(*rates.fees.last().unwrap());
    (
        Rates {
            fees,
            digest: rates.digest.clone(),
        },
        changed,
    )
}
fn regions(events: &[usize], n: usize, pad: usize) -> Vec<[usize; 2]> {
    let mut rows = Vec::<[usize; 2]>::new();
    for &i in events {
        let a = i.saturating_sub(pad);
        let b = (i + 1 + pad).min(n);
        if let Some([l, r]) = rows.last_mut() {
            if a <= *r && b - *l <= 512 {
                *r = b;
                continue;
            }
        }
        rows.push([a, b]);
    }
    rows
}
pub(super) fn run(
    t: &Index<'_>,
    parent: &str,
    c: &Config,
    db: &mut Archive,
    start: Instant,
    source: Rates,
) -> Result<Value, String> {
    let bytes = std::fs::read_to_string(&c.relaxed).map_err(|e| e.to_string())?;
    let q = read(&bytes)?;
    let u = Index::inspect(&q)?;
    let bad = deficits(&u);
    let initial = t.p.score();
    let target = initial + c.debt - usize::from(!c.keep);
    let n = q.ops.len() + 1;
    let (mut rates, changed) = align(t, &u, &source);
    let prior = Clock::new(&rates, 0, n, n, 0).bound(&u.lives);
    let mut places = changed.clone();
    if c.hi > 0 {
        if c.hi > n {
            return Err("bad imported pricing range".into());
        }
        places = (c.lo..c.hi).collect();
    }
    let blocks = regions(&places, n, c.pad);
    let mut repriced = 0;
    for &[a, b] in &blocks {
        if c.pad == 0 && c.hi == 0 {
            break;
        }
        if c.mode & 33554432 != 0 {
            break;
        }
        let mut local = Clock::new(&rates, a, b, n, 0);
        if local.tighten(&u.lives)? {
            repriced += 1;
            let steps = local.local;
            rates.fees[a..=b].copy_from_slice(&steps);
        }
    }
    let lo = bad.first().map_or(0, |x| x[0]);
    let hi = bad.last().map_or(n, |x| x[0] + 1);
    let clock = Clock::new(&rates, lo, hi, n, 0);
    let bound = clock.bound(&u.lives);
    if bound + 1e-4 < prior {
        return Err("reduced strength after repricing".into());
    }
    let mut detail = settle::Detail {
        outcome: "bound".into(),
        ..Default::default()
    };
    let (bound, result) = detail.run(&q, &u.lives, c, &clock, target, c.mode & 67108864 != 0)?;
    let child = result.as_ref().unwrap_or(t.p);
    let text = child.emit()?;
    let key = sha256(&text);
    let score = child.verify()?;
    child.addresses()?;
    if !c.expected.is_empty() && c.expected != key {
        return Err(format!("wrong endpoint {key}"));
    }
    if db.official(&text)?["score"] != score || Program::parse(&text)?.verify()? != score {
        return Err("inverse intake failed verification".into());
    }
    let mut row = json!({"windows":blocks.len(),"complete":usize::from(result.is_some()),"states":detail.choices,"stats":{"limited":0,"clipped":0,"skipped":0},
        "sha":key,"score":score,"copies":child.ops.len()-7936,"parent":parent,"initial":initial,"solved":result.is_some(),
        "import":{"sha":sha256(&bytes),"nominal":q.score(),"changed":changed,"bad":bad.len(),"first":lo,"last":hi},
        "inverse":{"certificate":rates.digest,"prior":prior,"lower":bound,"target":target,"repriced":repriced,"outcome":detail.json()}});
    if result.is_some() {
        row["tiers"] = json!(detail.edits);
    }
    if c.submit && (score < initial || c.keep && score == initial && key != parent) {
        let note=format!("Reallocate exterior lifetimes to remove {} temporary collisions in an imported SSA graph.",bad.len());
        let rec = db.submit(&text, parent, LANE, &note, start.elapsed().as_secs_f64())?;
        if rec.sha != key || rec.score != score {
            return Err("inverse intake submission mismatch".into());
        }
        row["receipt"] = json!([rec.seq, rec.status]);
    }
    if !c.output.is_empty() && result.is_some() {
        std::fs::write(&c.output, text).map_err(|e| e.to_string())?
    }
    row["seconds"] = json!(start.elapsed().as_secs_f64());
    Ok(row)
}
