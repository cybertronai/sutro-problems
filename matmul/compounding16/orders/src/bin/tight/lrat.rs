//! Compress and independently check the reverse unit propagation steps
//! of an LRAT proof. Trace IDs may interleave input and derived clauses
//! when using the incremental C API. The saved files always number
//! input clauses first, then consecutive proof clauses. The checker
//! only accepts derivations checked against the original CNF.
use flate2::{read::GzDecoder, write::GzEncoder, Compression};
use std::collections::{BTreeSet, HashSet};
use std::fs::File;
use std::io::{BufRead, BufReader, Write};
use std::path::Path;

fn bad(e: impl std::fmt::Display) -> String {
    e.to_string()
}
fn record(line: &str) -> Result<(usize, Vec<i32>, Vec<usize>), String> {
    let mut tokens = line.split_ascii_whitespace();
    let id = tokens
        .next()
        .ok_or("missing id")?
        .parse::<usize>()
        .map_err(bad)?;
    let mut clause = vec![];
    let mut hints = vec![];
    loop {
        let x = tokens
            .next()
            .ok_or("missing literals")?
            .parse::<i32>()
            .map_err(bad)?;
        if x == 0 {
            break;
        }
        clause.push(x);
    }
    loop {
        let x = tokens
            .next()
            .ok_or("missing chain")?
            .parse::<usize>()
            .map_err(bad)?;
        if x == 0 {
            break;
        }
        if x >= id {
            return Err("noncausal hint".into());
        }
        hints.push(x);
    }
    if tokens.next().is_some() || hints.is_empty() {
        return Err("unexpected LRAT step".into());
    }
    Ok((id, clause, hints))
}

pub fn trim(raw: &Path, saved: &Path, initial: usize) -> Result<(), String> {
    let input = std::fs::read_to_string(raw).map_err(bad)?;
    let mut origin = vec![0u32];
    let mut position = vec![0usize];
    let mut empty = 0;
    let mut offset = 0;
    let mut originals = 0usize;
    for line in input.split_inclusive('\n') {
        let start = offset;
        offset += line.len();
        let mut fields = line.split_ascii_whitespace();
        let id = fields
            .next()
            .ok_or("missing clause")?
            .parse::<usize>()
            .map_err(bad)?;
        let first = fields.next().ok_or("missing literal")?;
        if first == "d" {
            continue;
        }
        if id < origin.len() || id - origin.len() > initial {
            return Err("bad trace ID".into());
        }
        while origin.len() < id {
            originals += 1;
            origin.push(originals.try_into().map_err(bad)?);
            position.push(0);
        }
        position.push(start);
        origin.push(0);
        if first == "0" {
            empty = id;
            break;
        }
    }
    if empty == 0 || originals > initial {
        return Err(format!(
            "invalid termination at {empty} with {originals} original clauses for {initial}"
        ));
    }
    let read = |id: usize| {
        let line = input[position[id]..]
            .split_once('\n')
            .map_or(&input[position[id]..], |r| r.0);
        record(line)
    };
    let mut keep = BTreeSet::new();
    let mut pending = vec![empty];
    while let Some(k) = pending.pop() {
        if !keep.insert(k) {
            continue;
        }
        let (id, _, chain) = read(k)?;
        if id != k {
            return Err("inconsistent trace lookup".into());
        }
        pending.extend(chain.into_iter().filter(|&p| origin[p] == 0));
    }
    let file = File::options()
        .create_new(true)
        .write(true)
        .open(saved)
        .map_err(bad)?;
    let mut buf = GzEncoder::new(file, Compression::best());
    for (j, &k) in keep.iter().enumerate() {
        origin[k] = (initial + j + 1).try_into().map_err(bad)?;
        let (_, clause, hints) = read(k)?;
        write!(buf, "{} ", origin[k]).map_err(bad)?;
        for lit in clause {
            write!(buf, "{lit} ").map_err(bad)?;
        }
        write!(buf, "0 ").map_err(bad)?;
        for id in hints {
            if origin[id] == 0 {
                return Err("unavailable derivation".into());
            }
            write!(buf, "{} ", origin[id]).map_err(bad)?;
        }
        writeln!(buf, "0").map_err(bad)?;
    }
    buf.finish().map_err(bad)?;
    eprintln!(
        "Trimmed to {} inferences from {} inputs",
        keep.len(),
        initial
    );
    Ok(())
}

#[derive(Debug)]
pub struct Audit {
    pub clauses: usize,
    pub original: usize,
    pub steps: usize,
    pub used: HashSet<usize>,
}
/// Derive each clause by assuming all its literals false and following
/// explicit earlier unit clauses until a contradiction. No SAT calls
/// or clause deletions are needed here. A missing, non-unit or circular
/// reason is an error. Accept only if the final derived clause is empty.
pub fn check(cnf: &[i32], vars: i32, file: &Path) -> Result<Audit, String> {
    let reader = BufReader::new(GzDecoder::new(File::open(file).map_err(bad)?));
    verify(cnf, vars, reader)
}
fn verify(cnf: &[i32], vars: i32, r: impl BufRead) -> Result<Audit, String> {
    let mut start = vec![0usize];
    for (i, &x) in cnf.iter().enumerate() {
        if x == 0 {
            start.push(i + 1);
        }
    }
    let n = start.len() - 1;
    if start[n] != cnf.len() {
        return Err("incomplete CNF".into());
    }
    let mut used = HashSet::new();
    let mut derived = Vec::<Vec<i32>>::new();
    let mut assignment = vec![0i32; vars as usize + 1];
    let mut touched = vec![];
    let mut done = false;
    let mut steps = 0;
    for line in r.lines() {
        let text = line.map_err(bad)?;
        let (id, clause, hints) = record(&text)?;
        if id != n + derived.len() + 1 || done {
            return Err(format!("unexpected proof id {id}"));
        }
        for &x in &clause {
            let v = x.unsigned_abs() as usize;
            if v == 0 || v >= assignment.len() || assignment[v] == x {
                return Err("invalid or tautological clause".into());
            }
            assignment[v] = -x;
            touched.push(v);
        }
        let mut conflict = false;
        for h in hints {
            steps += 1;
            let source: &[i32] = if h <= n {
                used.insert(h);
                &cnf[start[h - 1]..start[h] - 1]
            } else {
                &derived[h - n - 1]
            };
            let mut forced = 0;
            for &x in source {
                let old = assignment[x.unsigned_abs() as usize];
                if old == x || (old == 0 && forced != 0 && forced != x) {
                    return Err(format!("expected a unit or conflict in {id} at reason {h}"));
                }
                if old == 0 {
                    forced = x;
                }
            }
            if forced == 0 {
                conflict = true;
                break;
            }
            let v = forced.unsigned_abs() as usize;
            assignment[v] = forced;
            touched.push(v);
        }
        if !conflict {
            return Err(format!("unproved clause {id}"));
        }
        for v in touched.drain(..) {
            assignment[v] = 0;
        }
        done = clause.is_empty();
        derived.push(clause);
    }
    if !done {
        return Err("missing final contradiction".into());
    }
    Ok(Audit {
        clauses: derived.len(),
        original: used.len(),
        used,
        steps,
    })
}
#[cfg(test)]
mod tests {
    #[test]
    fn accept_only_a_valid_refutation() {
        let input = [1, 0, 2, 3, 0, -2, 3, 0, 2, -3, 0, -2, -3, 0];
        let good = "6 -3 0 4 5 0\n7 2 0 6 2 0\n8 0 7 6 3 0\n";
        let result = super::verify(&input, 3, good.as_bytes()).unwrap();
        assert_eq!((result.clauses, result.original, result.steps), (3, 4, 7));
        for text in [
            good.replace("6 -3", "6 3"),
            good.replace("6 -3", "6 -4"),
            good.replace("4 5", "5 5"),
            good.replace("4 5", "4 6"),
            good.replace("7 6 3", "7 6"),
            good.replace("8 0", "8 1 0"),
            good.replace("8 0", "9 0"),
            good.replace("8 0", "8 3 -3 0"),
            String::new(),
        ] {
            assert!(super::verify(&input, 3, text.as_bytes()).is_err());
        }
    }
}
