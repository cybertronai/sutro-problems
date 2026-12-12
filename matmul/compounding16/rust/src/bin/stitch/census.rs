//! Compare every exact lifetime boundary over a frozen archive range.
//!
//! If every equal-cost donor pays the same prefix cost at a given
//! frontier, splicing cannot help there. If this holds everywhere, the
//! prefix costs give a potential on the entire stitched graph. Every
//! path then telescopes to the starting score, even with multiple joins.
//! With different donor costs, --chain solves the compressed graph as well.
//!
//! We group by a 128-bit signature. Equal frontiers always have the
//! same signature. False matches only enlarge the set of proposed seams.
//! A proposed saving still has to pass full identity, tier, polynomial,
//! address and independent score checks.
use super::{join, Archive, HashMap, Instant, Program, Trace};
use rusqlite::{params, Connection, OpenFlags};
use serde_json::json;
use sutro16::{sha256, work};

#[path = "census/chains.rs"]
mod chains;
#[path = "census/symmetry.rs"]
mod symmetry;
const PARTS: usize = 8192;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd)]
struct Cut {
    hash: [u64; 2],
    spent: u16,
    donor: u16,
    at: u16,
    excess: u16,
}
impl Cut {
    fn suffix_credit(self) -> i32 {
        self.spent as i32 - self.excess as i32
    }
}

fn index(
    list: &[(String, usize)],
    db: &mut Archive,
    best: usize,
    submit: bool,
    axis: Option<symmetry::Axis>,
) -> Result<Vec<Vec<Cut>>, String> {
    let capacity = list.len() * 11000 / PARTS;
    let mut buckets = (0..PARTS)
        .map(|_| Vec::with_capacity(capacity))
        .collect::<Vec<_>>();
    let mut vertices = HashMap::with_capacity(11000);
    let mut reports = 0;
    for (i, (key, score)) in list.iter().enumerate() {
        if i % 500 == 0 {
            eprintln!("Indexing {i}/{} programs", list.len());
            if submit {
                db.brief(
                    "rust_stitch",
                    "active",
                    &format!(
                        "Checked {i} of {} donors for compatible prefix and suffix costs.",
                        list.len()
                    ),
                    Some(key),
                )?;
            }
        }
        let p = Program::parse(&db.fetch(key)?)?;
        if p.score() != *score || p.ops.len() > u16::MAX as usize {
            return Err("Wrong donor cost or length".into());
        }
        vertices.clear();
        let trace = Trace::new(key.to_owned(), p, &mut vertices)?;
        let mut keys = vec![[0, 0]; vertices.len()];
        for (&h, &v) in &vertices {
            keys[v] = [h as u64, (h >> 64) as u64];
        }
        let equivalent = axis.map(|a| symmetry::keys(&trace, a)).transpose()?;
        let mut fee = 0usize;
        for (j, &idx) in trace.ids.iter().enumerate() {
            let hash = equivalent
                .as_ref()
                .map_or_else(|| keys[idx], |keys| keys[j]);
            let slot = hash[0] as usize & (PARTS - 1);
            let spent = u16::try_from(fee).map_err(|_| "Prefix cost overflow")?;
            buckets[slot].push(Cut {
                hash,
                spent,
                donor: i as u16,
                at: j as u16,
                excess: (*score - best) as u16,
            });
            reports += 1u64;
            if j < trace.fees.len() {
                fee += trace.fees[j];
            }
        }
        if fee + trace.terminal != *score || trace.ids.len() != trace.fees.len() + 1 {
            return Err("Inconsistent terminal read bill".into());
        }
    }
    eprintln!("Indexed {reports} boundaries");
    Ok(buckets)
}

#[derive(Default)]
struct Summary {
    boundaries: u64,
    signatures: u64,
    repeated: u64,
    shared: u64,
    shared_hits: u64,
    pairs: u128,
    cheaper: u64,
    differences: u64,
    best: Option<(i32, Cut, Cut)>,
}
impl Summary {
    fn add(&mut self, rows: &[Cut]) {
        self.boundaries += rows.len() as u64;
        self.signatures += 1;
        if rows.len() == 1 {
            return;
        }
        self.repeated += 1;
        let low = rows[0];
        let mut high = low;
        let mut others = false;
        for &c in &rows[1..] {
            if c.suffix_credit() > high.suffix_credit() {
                high = c;
            }
            others |= c.donor != low.donor;
        }
        let gain = high.suffix_credit() - low.spent as i32;
        self.differences += u64::from(low.spent < rows.last().unwrap().spent);
        if gain > 0 {
            self.cheaper += 1;
            if self.best.is_none_or(|(record, _, _)| gain > record) {
                self.best = Some((gain, low, high));
            }
        }
        if others {
            self.shared += 1;
            self.shared_hits += rows.len() as u64;
        }
        let n = rows.len() as u128;
        self.pairs += n * (n - 1) / 2;
    }
    #[cfg(test)]
    fn reduce(&mut self, rows: Vec<Cut>) {
        self.process(rows, None).unwrap();
    }
    fn process(
        &mut self,
        mut rows: Vec<Cut>,
        mut hops: Option<&mut chains::Chains>,
    ) -> Result<(), String> {
        rows.sort_unstable();
        for group in rows.chunk_by(|x, y| x.hash == y.hash) {
            self.add(group);
            if let Some(graph) = &mut hops {
                graph.register(group)?;
            }
        }
        Ok(())
    }
}

pub(super) fn candidates(
    score: usize,
    band: usize,
    through: usize,
    limit: usize,
) -> Result<Vec<(String, usize)>, String> {
    let db = Connection::open_with_flags(
        work().join("archive.sqlite3"),
        OpenFlags::SQLITE_OPEN_READ_ONLY,
    )
    .map_err(|e| e.to_string())?;
    db.busy_timeout(std::time::Duration::from_secs(30))
        .map_err(|e| e.to_string())?;
    let mut stmt=db.prepare("SELECT sha,score FROM programs WHERE score BETWEEN ?1 AND ?2 AND seq<=?3 ORDER BY score,seq LIMIT ?4")
        .map_err(|e|e.to_string())?;
    let rows = stmt
        .query_map(params![score, score + band, through, limit], |r| {
            Ok((r.get(0)?, r.get(1)?))
        })
        .map_err(|e| e.to_string())?
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| e.to_string())?;
    if rows.first().is_none_or(|x: &(String, usize)| x.1 != score) {
        return Err("No donor at requested score".into());
    }
    Ok(rows)
}

pub(super) fn main(db: &mut Archive, args: &[String]) -> Result<(), String> {
    let mut submit = false;
    let mut chain = false;
    let mut opts = Vec::new();
    let mut axis = None;
    let mut args = args.iter();
    while let Some(x) = args.next() {
        if x == "--submit" {
            submit = true;
        } else if x == "--symmetry" {
            axis = Some(symmetry::Axis::parse(
                args.next().ok_or("Missing symmetry axis")?,
            )?);
        } else if x == "--chain" {
            chain = true;
        } else {
            opts.push(
                x.parse::<usize>()
                    .map_err(|_| format!("Invalid argument {x}"))?,
            );
        }
    }
    let [score, band, through, limit] = opts.as_slice() else {
        return Err("Use stitch census SCORE BAND THROUGH LIMIT [--chain] [--submit | --symmetry none|i|j|k]".into());
    };
    let (score, band, through, limit) = (*score, *band, *through, *limit);
    if limit == 0 || limit > 65536 || score > 65535 || band > 65535 - score {
        return Err("Unsupported census range".into());
    }
    if submit && axis.is_some() {
        return Err("Symmetry census runs in verification mode only".into());
    }
    let start = Instant::now();
    let list = candidates(score, band, through, limit)?;
    let population = sha256(
        &list
            .iter()
            .map(|(k, _)| k.as_str())
            .collect::<Vec<_>>()
            .join("\n"),
    );
    let buckets = index(&list, db, score, submit, axis)?;
    let indexed = start.elapsed().as_secs_f64();
    let mut stats = Summary::default();
    let mut graph = chain.then(|| chains::Chains::new(list.len()));
    for bucket in buckets {
        stats.process(bucket, graph.as_mut())?;
    }
    let (path, details) = if let Some(graph) = graph {
        eprintln!(
            "Relaxing {} shared cuts over {} donors",
            stats.shared_hits,
            list.len()
        );
        let path = graph.solve(&list, score)?;
        let details = json!({"gain":path.gain,"passes":path.passes,"updates":path.updates,"changed":path.changed});
        if stats
            .best
            .is_some_and(|(gain, _, _)| gain as usize > path.gain)
        {
            return Err("Lost a shorter direct path".into());
        }
        (
            (path.gain > 0).then_some((path.gain, path.sections)),
            details,
        )
    } else {
        (
            stats.best.map(|(gain, a, b)| {
                (
                    gain as usize,
                    vec![
                        (a.donor as usize, 0, a.at as usize),
                        (b.donor as usize, b.at as usize, usize::MAX),
                    ],
                )
            }),
            json!(null),
        )
    };
    let mut saving = 0;
    let mut winner = serde_json::Value::Null;
    if let Some((gain, route)) = path {
        let mut traces = Vec::new();
        let mut vertices = HashMap::new();
        let mut sections = Vec::new();
        let mut parts = Vec::new();
        for (idx, left, stop) in route {
            let k = &list[idx].0;
            let p = Program::parse(&db.fetch(k)?)?;
            let right = if stop == usize::MAX {
                p.ops.len()
            } else {
                stop
            };
            if left > right || right > p.ops.len() {
                return Err("Invalid route section".into());
            }
            if left < right {
                sections.push((k.clone(), left, right));
                parts.push((traces.len(), left, right));
                traces.push(Trace::new(k.to_owned(), p, &mut vertices)?);
            }
        }
        if parts.is_empty() {
            return Err("Empty route".into());
        }
        let q = if let Some(axis) = axis {
            symmetry::join(&traces, &parts, axis)?
        } else {
            join(&traces, &parts)?
        };
        let charge = q.verify()?;
        if charge + gain != score {
            return Err("Wrong frontier saving".into());
        }
        let body = q.emit()?;

        let child = sha256(&body);
        if submit {
            let r = db.submit_join(
                &body,
                &traces[0].sha,
                "Combine sections at shared live-value and storage-tier boundaries.",
                start.elapsed().as_secs_f64(),
                &sections,
            )?;
            if r.sha != child || r.score != charge {
                return Err("Wrong join receipt".into());
            }
        } else if db.official(&body)?["score"] != charge {
            return Err("Independent join check failed".into());
        }
        saving = gain;
        winner = json!({"sha":child,"score":charge,"sections":sections});
    }
    if submit {
        db.brief(
            "rust_stitch",
            "complete",
            &format!(
                "Compared {} complete schedules across {} boundaries. Saved {saving}.",
                list.len(),
                stats.boundaries
            ),
            None,
        )?;
    }
    let mut report = json!({"score":score,"through":through,"band":band,"limit":limit,"programs":list.len(),"digest":population,
        "boundaries":stats.boundaries,"signatures":stats.signatures,"repeated":stats.repeated,"shared":stats.shared,
        "shared_hits":stats.shared_hits,"candidate_pairs":stats.pairs.to_string(),"different_prefix":stats.differences,
        "cheaper":stats.cheaper,"chain":details,"winner":winner,"index_seconds":indexed,"seconds":start.elapsed().as_secs_f64()});
    if let Some(axis) = axis {
        report["symmetry"] = json!(axis.name());
    }
    println!("{report}");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    fn cut(donor: u16, spent: u16, excess: u16) -> Cut {
        Cut {
            hash: [1, 17],
            donor,
            spent,
            excess,
            at: 0,
        }
    }
    #[test]
    fn only_a_strict_prefix_gap_can_improve() {
        let mut x = Summary::default();
        x.reduce(vec![cut(3, 10, 0), cut(1, 10, 0), cut(2, 10, 0)]);
        assert!(x.best.is_none());
        assert_eq!(
            (x.shared, x.shared_hits, x.pairs, x.differences),
            (1, 3, 3, 0)
        );
        x.reduce(vec![cut(3, 11, 1), cut(1, 10, 0)]);
        assert!(x.best.is_none());
        x.reduce(vec![cut(4, 12, 1), cut(1, 10, 0)]);
        assert_eq!(x.best.unwrap(), (1, cut(1, 10, 0), cut(4, 12, 1)));
        assert_eq!(x.cheaper, 1);
    }
}
