//! Offline replay uses fixed parents and checks hashes as well as scores.
//! The child processes execute the same CLI as archived proposals. The
//! immutable check tables include losses and unchanged control arms.
use serde_json::{json, Value};
use std::path::PathBuf;
use std::process::Command;

const SEED: &str = "f975e0d3ef376c5aa64fc362032da0a1f88f22a055e0c58c5fa1e4fe99f3aa26";
const ANCHOR: &str = "ee2110b4f0df2c13703dfdd80c2081962296ad4f1c762ae846fb2a00ff9e3d1a";
const PAIR: &str = "5370a4d2dbf5c2578b118a301dae55edb45ee7f13ae5e87d82939b7a36621e0e";
const RECENT: &str = "d301dc60c3592d4e1e170e8b58ae9ba8d8bdcf5e45e017c23be0d94fa6eb142d";
const FREQUENCY:&str="--walk 6 --fresh 2 --affinity 8 --contracts 575 --reroute 100 --arm free --width 8 --count 250 --tries 2 --beam 176 --span 9 --follow 145 --flow 8 --repair-beam 215 --fragment --forks --size 8";
const RECENT_WALK:&str="--funded 6 --walk 6 --contracts 4161536 --arm free --width 7 --count 360 --tries 5 --beam 115 --span 6 --follow 183 --flow 6 --repair-beam 156 --fragment --full 1 --low 6 --high 12 --delay 1";
const ENDPOINT:&str="--arm free --reroute 100 --width 6 --count 365 --tries 8 --beam 110 --seed 336 --extra 0 --allowance 3";
const PRICE:&str="--vault --contracts 4161536 --arm free --width 6 --count 4096 --limit 350 --tries 8 --beam 110 --seed 411 --samples 21 --low 6 --high 12 --repair-beam 145 --span 6 --multi --delay 1 --from 2455 --to 2456";
const OUTPUT:&str="--single --axis 1 --gap 47 --guide 1200 --beam 106 --repair-beam 152 --span 6 --forks --low 11 --high 11 --samples 0 --from 1372 --to 1373 --left 199 --right 167 --solver-seed 9647479369267229101 --repair-seed 1429855002794492468 --repair-pressure 90 --seed 35104";
const PAIR_WALK:&str="--walk 26 --contracts 1855 --reroute 100 --arm free --width 7 --count 145 --tries 4 --beam 106 --twins --block --axis 1 --gap 47 --guide 1200 --timing 3 --limit 51 --twins-every 3 --span 6 --follow 143 --flow 7 --repair-beam 152 --fragment --forks --low 5 --high 12";
const END_WALK:&str="--walk 4 --contracts 575 --reroute 160 --arm free --width 7 --count 400 --tries 4 --beam 87 --span 6 --follow 166 --flow 9 --repair-beam 145 --fragment --full 1 --low 6 --high 12 --delay 1";
const SEQUENCE:&str="--seed 2942 --walk 4 --contracts 575 --reroute 160 --arm free --width 7 --count 400 --tries 4 --beam 87 --span 6 --follow 166 --flow 0 --repair-beam 145 --fragment --full 0 --low 6 --high 12 --delay 1";
const RECORDS: &str = include_str!("../replay.jsonl");
type Record = (String, String, u64, usize, usize, String, usize);

struct Temp(PathBuf);
impl Drop for Temp {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}
fn pinned(mask: u8) -> String {
    let starts = [3992, 3989, 3993]
        .iter()
        .enumerate()
        .map(|(i, j)| {
            if mask & (1 << i) == 0 {
                "-".into()
            } else {
                j.to_string()
            }
        })
        .collect::<Vec<_>>()
        .join(",");
    let changes = if mask & 8 == 0 {
        "[]"
    } else {
        "[[3997700,2],[1900548,4]]"
    };
    format!("{SEQUENCE} --pin {starts},- --tier-plan [{changes},[],[],[]] --at-final 3989")
}
fn arm(variant: &str, seed: u64, steps: usize) -> String {
    let base = if seed == 2950 || (35101..=35112).contains(&seed) {
        PAIR_WALK.replace("--walk 26", &format!("--walk {steps}"))
    } else if (36201..=36208).contains(&seed) {
        FREQUENCY.to_owned()
    } else if (36101..=36108).contains(&seed) {
        RECENT_WALK.to_owned()
    } else {
        END_WALK.to_owned()
    };
    let command = match variant {
        "noaffinity" => base.replace("--affinity 8", "--affinity 0"),
        "neutral" => base.replace("--funded 6", "--funded 0"),
        "noend" => base.replace("--contracts 575", "--contracts 0"),
        "suffix" => base.replace("--contracts 575", "--contracts 63"),
        "direct" => base
            .replace("--contracts 575", "--contracts 63")
            .replace("--reroute 160", "--reroute 0"),
        "nofull" => base.replace("--full 1", "--full 0"),
        "paironly" => format!("{} --control nodonor", base.replace("--flow 7", "--flow 0")),
        _ => format!("{base} --control {variant}"),
    };
    format!("--seed {seed} {command}")
}
fn why(e: impl std::fmt::Display) -> String {
    e.to_string()
}

pub fn run(which: &str, reference: Option<String>, recent: Option<String>) -> Result<(), String> {
    let dir = Temp(
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("target")
            .join(format!("replay-{}", std::process::id())),
    );
    std::fs::create_dir_all(&dir.0).map_err(why)?;
    let pair = dir.0.join("pair.ir");
    let exe = std::env::current_exe().map_err(why)?;
    let mut passed = 0;
    for line in RECORDS.lines() {
        let (suite, id, seed, steps, score, hash, queries): Record =
            serde_json::from_str(line).map_err(why)?;
        if which != "all" && which != suite {
            continue;
        }
        let mut cmd = Command::new(&exe);
        let mut parent = ANCHOR;
        let args = match suite.as_str() {
            "quick" => match id.as_str() {
                "donor" => {
                    parent = SEED;
                    "--arm donor --width 10 --seed 287 --beam 64 --tries 3 --from 555 --to 556"
                        .into()
                }
                "carrier" => {
                    parent = SEED;
                    "--contracts 63 --arm free --width 6 --tries 7 --from 2294 --to 2295 --beam 95 --seed 420 --extra 0".into()
                }
                "pair" => {
                    cmd.arg("--out").arg(&pair);
                    format!("{OUTPUT} --block --timing 3")
                }
                "three" => pinned(15),
                "compose" => {
                    parent = PAIR;
                    pinned(15)
                }
                _ => return Err("unknown quick case".into()),
            },
            "pair" => format!("{OUTPUT} {id}"),
            "pins" => pinned(id.parse().map_err(why)?),
            "transfer" => {
                parent = SEED;
                format!("--arm {id} --width 10 --seed {seed} --beam 64 --tries 3 --count 4096")
            }
            "interfaces" => {
                parent = SEED;
                match id.as_str() {
                    "normal" => PRICE.to_owned(),
                    "base" => format!("{PRICE} --untouched"),
                    _ => {
                        let (mask, pos) = id.split_once('-').ok_or("bad interface case")?;
                        let end = pos.parse::<usize>().map_err(why)? + 1;
                        format!("{ENDPOINT} --contracts {mask} --from {pos} --to {end}")
                    }
                }
            }
            "witness" | "pairs" | "boundary" | "recent" | "frequency" => {
                if suite == "recent" || suite == "frequency" {
                    parent = RECENT;
                }
                let scan = dir.0.join(format!("scan-{seed}.json"));
                if id == "normal" {
                    cmd.arg("--details").arg(&scan);
                } else if id != "uniform" {
                    cmd.arg("--scan").arg(&scan);
                }
                arm(&id, seed, steps)
            }
            _ => return Err("unknown replay group".into()),
        };
        if parent == PAIR {
            cmd.arg("--file").arg(&pair);
        } else if let Some(path) = recent.as_ref().filter(|_| parent == RECENT) {
            cmd.arg("--file").arg(path);
        } else if let Some(path) = reference.as_ref().filter(|_| parent == ANCHOR) {
            cmd.arg("--file").arg(path);
        } else {
            cmd.args(["--parent", parent]);
        }
        let result = cmd
            .args(args.split_whitespace())
            .arg("--check")
            .output()
            .map_err(why)?;
        let stderr = String::from_utf8_lossy(&result.stderr);
        if !result.status.success() {
            return Err(format!("replay {suite} {id} {seed} failed, {stderr}"));
        }
        let actual: Value = serde_json::from_slice(&result.stdout).map_err(why)?;
        let receipts = stderr
            .lines()
            .map(serde_json::from_str::<Value>)
            .collect::<Result<Vec<_>, _>>()
            .map_err(why)?;
        let receipt = receipts.last().ok_or("missing official check")?;
        let probes = actual["data"]["follow"]
            .as_u64()
            .unwrap_or_else(|| actual["data"]["search"]["queries"].as_u64().unwrap_or(0));
        if actual["parent"] != parent
            || actual["score"] != score
            || actual["sha"] != hash
            || receipt["score"] != score
            || receipt["sha256"] != hash
            || probes != queries as u64
        {
            return Err(format!("mismatch {suite} {id} {seed}, expected {hash} score {score} probes {queries}, observed {receipt} probes {probes}"));
        }
        if let Some(mid) = actual["data"]["intermediate"].as_str() {
            if receipts.len() != 2
                || receipts[0]["sha256"] != mid
                || receipts[0]["score"].as_u64()
                    != actual["before"]
                        .as_u64()
                        .map(|x| x + actual["data"]["cost"].as_u64().unwrap_or(0))
            {
                return Err("intermediate receipt mismatch".into());
            }
        }
        passed += 1;
        println!(
            "{}",
            json!({"suite":suite,"seed":seed,"variant":id,"score":score,"sha":hash,"probes":probes})
        );
    }
    if passed == 0 {
        return Err("expected quick, pair, pins, transfer, pairs, boundary, witness, interfaces, recent, frequency or all".into());
    }
    eprintln!("Verified {passed} replay cases.");
    Ok(())
}
