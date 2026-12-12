//! Replay the checked pricing controls through the release executables.
//! The command set is fixed at compile time. No candidates are submitted.
use serde_json::{json, Value};
use std::process::Command;
use sutro16::sha256;

fn label<'a>(v: &'a Value, k: &str) -> Result<&'a str, String> {
    v[k].as_str().ok_or_else(|| format!("missing {k}"))
}
fn run(bin: &str, args: &str, parent: &str, hash: &str) -> Result<Vec<Value>, String> {
    let mut path = std::env::current_exe().map_err(|e| e.to_string())?;
    if !matches!(bin, "force" | "repay" | "relay-shift")
        || args.split_whitespace().any(|k| {
            matches!(
                k,
                "--submit" | "--file" | "--out" | "--save" | "--precursor" | "--parent"
            )
        })
    {
        return Err("unsupported replay command".into());
    }
    path.set_file_name(format!("{bin}{}", std::env::consts::EXE_SUFFIX));
    let out = Command::new(path)
        .args(["--parent", parent, "--check"])
        .args(args.split_whitespace())
        .output()
        .map_err(|e| {
            format!("{bin} failed to start, build all binaries with cargo build --bins. {e}")
        })?;
    if !out.status.success() {
        return Err(format!(
            "{bin} {args} failed. {}",
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    let text = std::str::from_utf8(&out.stdout).map_err(|e| e.to_string())?;
    text.lines()
        .map(|line| {
            let v: Value = serde_json::from_str(line).map_err(|e| e.to_string())?;
            let absent = bin == "relay-shift"
                && v["feasible"] == false
                && v.get("score").is_none()
                && v.get("child").is_none();
            if v["parent"] != hash
                || !absent
                    && (v["verified"] != true
                        || v["child"].as_str().is_none_or(|s| s.len() != 64)
                        || v["score"].as_u64().is_none())
            {
                return Err(format!(
                    "invalid parent, score or verification in {bin} {args}"
                ));
            }
            Ok(v)
        })
        .collect()
}

// The automatic search draws its cycle and beam settings from the
// trial seed and the local draw from the selected site. Keep both fixed
// when asking whether the same start works on a cheaper assignment.
fn matched(rows: &[Value], hash: &str) -> Result<Value, String> {
    let mut failed_base = 0;
    let mut failed_subsets = 0;
    for r in rows {
        let d = &r["details"];
        let fix = &d["repairs"][0];
        let count = |v: &Value| v.as_array().map(Vec::len);
        if count(&d["repairs"]) != Some(1) || count(&d["variables"]) != Some(2) || d["debt"] != 1 {
            return Err("unexpected paid control".into());
        }
        let args = format!(
            "--tiers {},{} --target {} --window {},{} --seed {} --window-seed {} --debt 1 --audit",
            d["tiers"][0],
            d["tiers"][1],
            d["target"],
            fix["products"][0],
            fix["products"][1],
            r["seed"],
            fix["seed"]
        );
        let exact = run("force", &args, "seed", hash)?;
        if exact.len() != 1
            || ["child", "precursor", "details"]
                .iter()
                .any(|k| exact[0][*k] != r[*k])
        {
            return Err(format!("failed exact window replay {args}"));
        }
        let audit = &exact[0]["audit"];
        let feasible = audit["feasible"]
            .as_array()
            .ok_or("missing feasible subsets")?;
        let last = feasible.last().ok_or("missing selected assignment")?;
        let mut masks = feasible
            .iter()
            .map(|q| &q["assignment"])
            .chain(
                audit["infeasible"]
                    .as_array()
                    .ok_or("missing infeasible subsets")?,
            )
            .map(|v| v.as_u64().ok_or("missing subset number"))
            .collect::<Result<Vec<_>, _>>()?;
        masks.sort_unstable();
        if masks != [0, 1, 2, 3]
            || feasible.len() < 2
            || feasible[0]["assignment"] != 0
            || last["assignment"] != 3
            || last["child"] != r["child"]
            || last["parent"] != r["precursor"]
        {
            return Err("incomplete subset control".into());
        }
        let previous = r["before"].as_u64().ok_or("missing parent cost")?;
        if feasible.iter().any(|q| q["before"].as_u64().is_none()) {
            return Err("missing subset cost".into());
        }
        let no_saving = |v: &Value| {
            v.get("after")
                .unwrap_or(&v["before"])
                .as_u64()
                .is_some_and(|cost| cost >= previous)
        };
        failed_base += usize::from(no_saving(&feasible[0]));
        failed_subsets += usize::from(feasible[..feasible.len() - 1].iter().all(no_saving));
    }
    Ok(json!({"parent_misses":failed_base,"all_proper_miss":failed_subsets}))
}
fn replay(source: &Value, case: &Value) -> Result<Value, String> {
    let name = label(case, "case")?;
    let key = label(case, "parent")?;
    let hash = label(&source["parents"], key)?;
    let parent = if key == "seed" { "seed" } else { hash };
    let rows = run(label(case, "bin")?, label(case, "args")?, parent, hash)?;
    if case["trials"] != rows.len() || rows.is_empty() {
        return Err("wrong number of trials".into());
    }
    let mut serial = String::new();
    let mut scores = json!({});
    for r in &rows {
        serial.push_str(r["child"].as_str().unwrap_or("-"));
        serial.push('\n');
        let score = r["score"].to_string();
        scores[&score] = json!(scores[&score].as_u64().unwrap_or(0) + 1);
    }
    let digest = sha256(&serial);
    if case["digest"] != digest || case["scores"] != scores {
        return Err(format!("unexpected children or scores {digest} {scores}"));
    }
    if let Some(checks) = case["checks"].as_object() {
        for (path, expected) in checks {
            if let Some((n, ptr)) = path.split_once(':') {
                let r = rows
                    .get(n.parse::<usize>().map_err(|e| e.to_string())?)
                    .ok_or("missing row")?;
                if r.pointer(ptr) != Some(expected) {
                    return Err(format!("mismatch at {path}, got {:?}", r.pointer(ptr)));
                }
            } else {
                let mut sum = 0;
                for r in &rows {
                    sum += r
                        .pointer(path)
                        .and_then(|v| v.as_u64())
                        .ok_or_else(|| format!("missing {path}"))?;
                }
                if *expected != sum {
                    return Err(format!("wrong total for {path}, got {sum}"));
                }
            }
        }
    }
    if let Some(expected) = case.get("matched") {
        let actual = matched(&rows, hash)?;
        if actual != *expected {
            return Err(format!("unexpected control counts {actual}"));
        }
    }
    let verified = rows.iter().filter(|x| x["verified"] == true).count();
    Ok(
        json!({"case":name,"trials":rows.len(),"scores":scores,"digest":digest,"verified_programs":verified,"matched_fixture":true}),
    )
}
fn main() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let (mut full, mut bundled, mut list, mut selected) = (false, false, false, None);
    while let Some(k) = args.next() {
        match k.as_str() {
            "--full" => full = true,
            "--bundled" => bundled = true,
            "--case" => selected = Some(args.next().ok_or("missing case")?),
            "--list" => list = true,
            "--help" | "-h" => {
                println!("charge-replay [--bundled] [--case NAME | --full] [--list]");
                return Ok(());
            }
            _ => return Err(format!("unknown option {k}")),
        }
    }
    let source: Value =
        serde_json::from_str(include_str!("../../repay.json")).map_err(|e| e.to_string())?;
    let mut count = 0;
    for case in source["cases"].as_array().ok_or("missing replay cases")? {
        let name = label(case, "case")?;
        if bundled && case["parent"] != "seed"
            || selected.as_ref().is_some_and(|s| s != name)
            || case["extended"] == true && selected.is_none() && !full && !list
        {
            continue;
        }
        count += 1;
        if list {
            let grade = if case["extended"] == true {
                "extended"
            } else {
                "quick"
            };
            println!("{name}  {grade}  {}", label(case, "parent")?);
            continue;
        }
        let row = replay(&source, case).map_err(|msg| format!("{name} failed. {msg}"))?;
        println!("{row}");
    }
    if count == 0 {
        return Err("no matching cases".into());
    }
    Ok(())
}
