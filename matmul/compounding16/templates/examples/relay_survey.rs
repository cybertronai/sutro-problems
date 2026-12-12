//! Replay the six fixed ancestry scans and controls against the release
//! CLI. Accept a directory of SCORE.ir files instead of the archive.
use serde_json::{json, Value};
use std::error::Error;
use std::path::PathBuf;
use std::process::Command;

const CASES: &str = include_str!("../relay.jsonl");
type Check<T> = Result<T, Box<dyn Error>>;
struct Temporary(PathBuf);
impl Drop for Temporary {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn flags(name: &str) -> Check<String> {
    let base="--k-window 12 --sum-copies 1 --exact-copies --extra 0 --k-slots 1 --k-spare 4 --k-graph 600000 --include-center";
    let at = format!("{base} --cell 70 --k-set [0,1]");
    Ok(match name {
        "scan" => format!("{base} --k-pairs 3 --count 4096 --gap 80"),
        "fixed" => format!("{at} --k-fixed"),
        "locked" => format!("{at} --k-locked"),
        "timing" => format!("{at} --lock-gaps"),
        "slack" => at.replace("--k-spare 4", "--k-spare 3"),
        "slots" => at.replace("--k-slots 1", "--k-slots 0"),
        "short" => at.replace("--k-window 12", "--k-window 6"),
        _ => return Err("unknown survey variant".into()),
    })
}

fn main() -> Check<()> {
    let reference = std::env::args_os().nth(1).map(PathBuf::from);
    let exe = std::env::current_exe()?;
    let profile = exe
        .parent()
        .and_then(|p| p.parent())
        .ok_or("missing build directory")?;
    let cli = profile.join(format!("sutro-templates{}", std::env::consts::EXE_SUFFIX));
    if !cli.is_file() {
        return Err("build sutro-templates in the same profile first".into());
    }
    let details = Temporary(profile.join(format!("survey-{}.json", std::process::id())));
    let mut scans = 0;
    let mut checked = 0;
    let mut total = 0;
    for line in CASES.lines() {
        let expected: Value = serde_json::from_str(line)?;
        let score = expected[0].as_u64().ok_or("missing score")?;
        let name = expected[1].as_str().ok_or("missing variant")?;
        let parent = expected[2].as_str().ok_or("missing parent")?;
        let mut cmd = Command::new(&cli);
        if let Some(dir) = &reference {
            cmd.arg("--file").arg(dir.join(format!("{score}.ir")));
        } else {
            cmd.args(["--parent", parent]);
        }
        let output = cmd
            .args(["--sparse", "--check", "--kind", "k-packet"])
            .args(flags(name)?.split_whitespace())
            .arg("--details")
            .arg(&details.0)
            .output()?;
        if !output.status.success() {
            return Err(format!(
                "{score} {name} failed, {}",
                String::from_utf8_lossy(&output.stderr)
            )
            .into());
        }
        let receipt: Value = serde_json::from_slice(&output.stderr)?;
        let result: Value = serde_json::from_slice(&output.stdout)?;
        let data = &result["data"];
        let search = &data["search"];
        let plan: Value = serde_json::from_slice(&std::fs::read(&details.0)?)?;
        let count = usize::from(!matches!(name, "short" | "slack"));
        let edits = plan["edits"].as_array().ok_or("missing edits")?;
        if result["score"] != score
            || result["before"] != score
            || result["parent"] != parent
            || receipt["score"] != score
            || receipt["sha256"] != result["sha"]
            || plan["sha"] != result["sha"]
            || data["accepted"] != count
            || search["limited"] != 0
            || search["completed"] != count
            || edits.len() != count
            || edits.iter().any(|e| e["cell"] != 70 || e["delta"] != 0)
        {
            return Err(format!("invalid receipt or changed result at {score} {name}").into());
        }
        let actual = json!([
            score,
            name,
            parent,
            result["sha"],
            search["calls"],
            search["completed"],
            search["expanded"],
            data["peak"],
            plan["edits"][0]["events"]
        ]);
        if actual != expected {
            return Err(format!("expected {expected}, observed {actual}").into());
        }
        if name == "scan" {
            scans += 1;
            total += search["calls"].as_u64().ok_or("missing probes")?;
        }
        println!("{actual}");
        checked += 1;
    }
    if (scans, checked, total) != (6, 42, 5855) {
        return Err("incomplete survey".into());
    }
    eprintln!(
        "Verified {scans} scans of {total} reductions and {} local controls.",
        checked - scans
    );
    Ok(())
}
