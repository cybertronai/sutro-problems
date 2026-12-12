//! Matched offline comparison of the baseline wrapper and native driver.
//! Both build the same C++ search, run the same starts and emit the same IR.
mod support;
use serde_json::{Value, json};
use std::{path::Path, process::Command};
use sutro16::{home, work};

const BASELINE: &str = r#"
import hashlib,json,random,sys,time
from concurrent.futures import ThreadPoolExecutor
from matmul.compounding16.windows import search as w
from matmul.compounding16 import archive
from matmul.submissions.search_64431 import core
cfg=json.loads(sys.argv[1])
body=archive.SEED.read_text()
for i in range(cfg['repetitions']+1):
    begin=time.perf_counter()
    parent=core.parse_ir(body)
    packed=w.pack(parent)
    rng=random.Random(cfg['seed'])
    width=cfg['width']
    windows=[(j,j+width) for j in range(512,len(parent.assignment)-width+1)]
    rng.shuffle(windows)
    windows=windows[:cfg['count']]
    with ThreadPoolExecutor(4) as pool:
        results=[pool.submit(w.run_worker,sys.argv[2],packed,windows[k::4],cfg,k) for k in range(4)]
        results=[f.result() for f in results]
    offers=[p for patches,_ in results for p in patches]
    chosen=w.select(offers,rng,cfg['limit'])
    ir,chosen=w.assemble_compatible(parent,chosen)
    sha=hashlib.sha256(ir.encode()).hexdigest()
    child=core.parse_ir(ir)
    cost=core.assignment_score(child)
    core.check_assignment(child)
    elapsed=time.perf_counter()-begin
    if i==0:
        assert core.verify_ir(ir)['score']==cost
    stats={k:sum(r[k] for _,r in results) for k in ('expanded','tested','nodes','winners','truncated','feasible','supported')}
    print(json.dumps(dict(round_seconds=elapsed,sha=sha,score=cost,stats=stats)))
"#;
fn run(mut cmd: Command) -> Vec<Value> {
    let out = cmd
        .env_remove("SUTRO_WINDOW_ORIGINAL_BOUND")
        .output()
        .expect("benchmark child");
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8(out.stdout)
        .unwrap()
        .lines()
        .filter_map(|s| serde_json::from_str::<Value>(s).ok())
        .filter(|r| r.get("round_seconds").is_some())
        .collect()
}
fn siblings(folder: &Path) {
    let exe = std::env::current_exe()
        .unwrap()
        .with_file_name("sutro-windows");
    let key = "ee9bd9c8f33716d9b46fe5cc1a91eb9ea27c34d21296fa873517c5a4f8d101ed";
    let parent = folder.join(format!("bench-parent-{}.ir", std::process::id()));
    let raw = support::load(&[key], std::env::args().any(|a| a == "--live"))
        .pop()
        .unwrap();
    std::fs::write(&parent, raw).unwrap();
    let flags = "spread --kind order --walk --width 17 --siblings 4 --budget 20500 --stride 4 --seed 84520 --rounds 3 --repair 24/37000/124 --policy 0,2,55,1,13,0,0,0,0,0,0,0,0,9,6,9,1,2,2";
    let mut reference = None;
    let mut timing = [Vec::new(), Vec::new()];
    let mut starts = [0u64; 2];
    let mut candidates = [0u64; 2];
    for mode in [0, 1, 1, 0] {
        let mut cmd = Command::new(&exe);
        cmd.args(flags.split_whitespace())
            .arg("--parent")
            .arg(&parent);
        if mode == 0 {
            cmd.arg("--recompute");
        }
        let rows = run(cmd);
        let mut seen = Vec::new();
        let mut recorded = 0;
        for row in rows {
            let round = row["round"].as_u64().unwrap();
            if round > 0 {
                starts[mode] += row["stats"]["tested"].as_u64().unwrap();
                candidates[mode] += u64::from(row.get("sha").is_some());
                if round > recorded {
                    timing[mode].push(row["round_seconds"].as_f64().unwrap());
                    recorded = round;
                }
            }
            seen.push(json!([
                round,
                row["branch"],
                row["step"],
                row["parent"],
                row["sha"],
                row["score"],
                row["pack"]
            ]));
        }
        assert_eq!(recorded, 2);
        assert_eq!(&seen, reference.get_or_insert_with(|| seen.clone()));
    }
    assert_eq!(candidates[0], candidates[1]);
    let sum = |k: usize| timing[k].iter().sum::<f64>();
    let checksum = sutro16::sha256(&serde_json::to_string(&reference.unwrap()).unwrap());
    println!(
        "{}",
        json!({"flags":flags,"parent":key,"matched":checksum,
        "recompute_seconds":timing[0],"shared_seconds":timing[1],
        "recompute_starts":starts[0],"shared_starts":starts[1],"candidates_per_mode":candidates[0],
        "ratio":sum(0)/sum(1)})
    );
    std::fs::remove_file(parent).unwrap();
}
fn main() {
    let folder = work().join("windows/rust");
    std::fs::create_dir_all(&folder).unwrap();
    if std::env::args().any(|a| a == "--siblings") {
        return siblings(&folder);
    }
    let worker = folder.join("bench-worker");
    let source = Path::new(env!("CARGO_MANIFEST_DIR")).join("../search.cpp");
    let status = Command::new("g++")
        .args([
            "-std=c++20",
            "-O3",
            "-march=native",
            "-fPIC",
            "-DSUTRO_WIDE",
        ])
        .arg(source)
        .arg("-o")
        .arg(&worker)
        .status()
        .expect("C++ benchmark worker");
    assert!(status.success());
    let exe = std::env::current_exe()
        .unwrap()
        .with_file_name("sutro-windows");
    for (count, width, budget, policy, repetitions) in [
        (128, 12, 6000, "0,0,0,0", 5),
        (512, 18, 19500, "0,1,55,1,15,0,0,0,0,0,0,0,0,9,6,9,1,2,2", 4),
        (128, 31, 68000, "0,4,55,1,17,0,0,0,0,0,0,0,0,7,6,6,1,2,2", 2),
    ] {
        let config = json!({"seed":1218,"jobs":4,"width":width,"budget":budget,"extra":0,"scratch":3,"jitter":1,
                           "limit":4,"policy":policy,"count":count,"repetitions":repetitions});
        let mut reference = None;
        let mut timing = [vec![], vec![]];
        // Interleave orders and discard each child process's first round.
        for mode in [0, 1, 1, 0] {
            let rows = if mode == 0 {
                let mut cmd = Command::new("python3");
                cmd.current_dir(home().parent().unwrap().parent().unwrap())
                    .args(["-BS", "-c", BASELINE])
                    .arg(config.to_string())
                    .arg(&worker);
                run(cmd)
            } else {
                let mut cmd = Command::new(&exe);
                cmd.args(["benchmark", "--rounds"])
                    .arg((repetitions + 1).to_string());
                for k in [
                    "seed", "jobs", "width", "budget", "extra", "jitter", "limit", "policy",
                    "count",
                ] {
                    cmd.arg(format!("--{k}")).arg(
                        config[k]
                            .as_str()
                            .map(str::to_string)
                            .unwrap_or_else(|| config[k].to_string()),
                    );
                }
                run(cmd)
            };
            assert_eq!(rows.len(), repetitions + 1);
            for (i, row) in rows.iter().enumerate() {
                let check = json!({"sha":row["sha"],"score":row["score"],"stats":row["stats"]});
                assert_eq!(&check, reference.get_or_insert(check.clone()));
                if i != 0 {
                    timing[mode].push(row["round_seconds"].as_f64().unwrap())
                }
            }
        }
        let mean = |t: &[f64]| t.iter().sum::<f64>() / (t.len() as f64);
        let a = mean(&timing[0]);
        let b = mean(&timing[1]);
        println!(
            "{}",
            json!({"config":config,"result":reference,"python_seconds":timing[0],"rust_seconds":timing[1],
                        "python_mean":a,"rust_mean":b,"ratio":a/b})
        );
    }
}
