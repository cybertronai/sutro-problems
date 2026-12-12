//! Recreate three neutral paths and the two post-selected repair controls.
//! The default source is the compressed checkpoint. This never submits IR.
mod support;
use serde_json::Value;
use std::path::{Path, PathBuf};
use std::process::Command;
use sutro16::{Program, sha256, work};

const PATH: [&str; 10] = [
    "ee9bd9c8f33716d9b46fe5cc1a91eb9ea27c34d21296fa873517c5a4f8d101ed",
    "4e2b7c6217b1ac65a2745ddbb9e56cba4ea3d9a67b8a400cdd86502e3777945a",
    "7f53d51a863646eb2d595bdb8e70efd97b7fce5b610b556cc93eb160b9f2fb77",
    "f49fe1ea32e95f58d691aa87e89138daa2ef77e620cf757fc8754f11e187d4a9",
    "208d6291262f37666496df9c82319be63331a1d57a46f040d31435a269ba26e8",
    "9af2e001acb0d6f11ce32dff2c580ad6402a43556d1d087438455fe147b8e4a5",
    "3fb961f72f810890db19bd2d63c5f70fb30e623d134954fb619fb8f5bbcae36f",
    "f9cb7a0912f99a0e3c54c2ca09e9919f425f103f004a8fe666dff1fa0d0bf690",
    "a11843f7ead675480a6b8306f4d162cc4dd9f90bf8a8d0a867246f289d5846c8",
    "028a34075c1f9ba8c403ee9d20e945624f902c31cb07191db7d2b7ac511da6f3",
];
const SCORES: [usize; 10] = [
    61722, 61722, 61721, 61721, 61721, 61721, 61721, 61720, 61720, 61719,
];

fn initial() -> String {
    let live = std::env::args().nth(1).as_deref() == Some("--live");
    support::load(&PATH[..1], live).pop().unwrap()
}

fn file(base: &Path, i: usize) -> PathBuf {
    base.join(format!("{}.ir", PATH[i]))
}

fn check(base: &Path, i: usize) {
    let raw = std::fs::read_to_string(file(base, i)).expect("regenerated IR");
    assert_eq!(sha256(&raw), PATH[i]);
    let program = Program::parse(&raw).unwrap();
    assert_eq!(program.verify().unwrap(), SCORES[i]);
    assert_eq!(Program::parse(&program.emit().unwrap()).unwrap(), program);
}
fn run(base: &Path, i: usize, flags: &str) -> Vec<Value> {
    let out = Command::new(
        std::env::current_exe()
            .unwrap()
            .with_file_name("sutro-windows"),
    )
    .env_remove("SUTRO_WINDOW_ORIGINAL_BOUND")
    .args(flags.split_whitespace())
    .arg("--parent")
    .arg(file(base, i))
    .arg("--output")
    .arg(base)
    .output()
    .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8(out.stdout)
        .unwrap()
        .lines()
        .map(|s| serde_json::from_str::<Value>(s).unwrap())
        .filter(|r| r["summary"] != true)
        .collect()
}
fn replay(base: &Path, from: usize, to: usize, flags: &str) {
    let rows = run(base, from, flags);
    let mut position = from;
    for row in &rows {
        if row.get("sha").is_none() {
            continue;
        }
        position += 1;
        assert_eq!(row["sha"], PATH[position]);
        assert_eq!(row["score"], SCORES[position]);
        check(base, position);
    }
    assert_eq!(position, to);
    println!("Exact scores and hashes {:?}", &SCORES[from..=to]);
}

fn main() {
    let base = work()
        .join("windows/rust/controls")
        .join(std::process::id().to_string());
    std::fs::create_dir_all(&base).unwrap();
    std::fs::write(file(&base, 0), initial()).unwrap();
    check(&base, 0);
    replay(
        &base,
        0,
        2,
        "chain --width 17 --budget 19000 --stride 3 --seed 81193 --limit 192 --distance 19 --repair 24/37000/350,33/84000/222",
    );
    replay(
        &base,
        2,
        7,
        "spread --walk --width 18 --budget 24000 --stride 3 --seed 82431 --rounds 4 --repair 24/37000/350,33/84000/222",
    );
    replay(
        &base,
        7,
        9,
        "spread --walk --width 16 --budget 17000 --stride 3 --seed 82791 --repair 24/37000/350,33/84000/222",
    );
    for (a, b, settings, n, counts, digest) in [
        (
            0,
            1,
            "--width 33 --offset 2138 --stop 2981 --budget 84000 --seed 815008",
            331,
            [(0, 114, 9522646), (6, 110, 9936953)],
            "85cbb78d9d2fc80dcafce9b415749a71ece7681ea59331872ffd09897c1c1e8d",
        ),
        (
            2,
            6,
            "--width 24 --offset 1908 --stop 2731 --budget 37000 --seed 4853691",
            311,
            [(0, 14, 2712621), (17, 21, 2152189)],
            "326cf04f68814c9c3e4df62dd398367df2fbebdcfc907039f19b01f340834003",
        ),
    ] {
        for (i, (wins, capped, expanded)) in [a, b].into_iter().zip(counts) {
            let rows = run(
                &base,
                i,
                &format!(
                    "sweep {settings} --extra -1 --policy 0,1,55,1,20,0,0,0,0,0,0,0,0,7,6,6,1,2,2"
                ),
            );
            let row = &rows[0];
            assert_eq!(row["stats"]["tested"], n);
            assert_eq!(row["stats"]["winners"], wins);
            assert_eq!(row["stats"]["truncated"], capped);
            assert_eq!(row["stats"]["expanded"], expanded);
            if wins > 0 {
                assert_eq!(row["sha"], digest);
                assert_eq!(row["score"], SCORES[i] - 1);
            } else {
                assert!(row.get("sha").is_none());
            }
            println!(
                "Score {}, {} of {} starts improved, {} capped, {} expansions",
                SCORES[i], wins, n, capped, expanded
            );
        }
    }
    std::fs::remove_dir_all(&base).unwrap();
}
