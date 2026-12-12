//! Run the release CLI against named ancestors. Matched arms use the
//! original proposal's recorded requests, including exact u64 seeds.
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::process::Command;

#[derive(Clone, Copy)]
struct Parent(usize, &'static str);
const START: Parent = Parent(
    62036,
    "f975e0d3ef376c5aa64fc362032da0a1f88f22a055e0c58c5fa1e4fe99f3aa26",
);
const EARLY: Parent = Parent(
    61606,
    "1b7f595a54904d5964c252c987ebd0793f73f58144bb01d0c977d589fb74ab3b",
);
const DIRECT: Parent = Parent(
    61601,
    "57f02c9cc8d0d0b7dce09664d297b030829706bf25ddca689e5e18a2027f80e1",
);
const PARTIAL: Parent = Parent(
    61597,
    "7ab9b5271689d1ad1e59a7ebc625de682f20640339856ab22871bb75b948d904",
);
const LATE: Parent = Parent(
    61596,
    "43cb9b9be154e3430bea1998f37ab1b78fb9ce295231f5d8e5896da56fa41882",
);
const MOVED: Parent = Parent(
    61596,
    "f5bbadb35212f98a39de58c40ca9cbba87b9fac93734e7f3bebacbca9dafbd53",
);
const PROOFS: &str = include_str!("../../sparse.jsonl");
pub struct Case {
    suite: &'static str,
    id: String,
    start: Parent,
    options: String,
    matched: Option<String>,
}

fn add(
    cases: &mut Vec<Case>,
    suite: &'static str,
    id: &str,
    start: Parent,
    options: impl Into<String>,
) {
    cases.push(Case {
        suite,
        id: id.into(),
        start,
        options: options.into(),
        matched: None,
    })
}
pub fn cases() -> Vec<Case> {
    let mut list = vec![];
    let cases = &mut list;
    let common = "--seed 287 --count 16 --tries 1 --beam 115 --span 4";
    for (id,args) in [
        ("spill","--kind spill"),
        ("gate","--kind gate --gate-life 4"),
        ("plain","--kind gate --gate-life 4 --gate-control"),
        ("arch","--kind arch --wide --freeze 100 --parks 3 --retain --detach 3 --active 8 --depth 5 --extra 0"),
        ("inner","--kind inner-pair --k-pair [0,1] --extra 0")
    ]{
        add(cases,"quick",id,START,format!("{common} {args}"))
    }
    for (label, region) in [("single", "1368,1376,231"), ("double", "1367,1376,215,231")] {
        for (id, arg) in [
            ("direct", ""),
            ("timing", "--lock-gaps"),
            ("inputs", "--static-raw"),
            ("span", "--span 1"),
        ] {
            add(
                cases,
                "timing",
                &format!("{label}-{id}"),
                EARLY,
                format!("--region {region} --beam 64 --tries 1 {arg}"),
            );
        }
    }
    let acquisition = "--kind slab --active 6 --radius 5 --count 380 --depth 3 --gap 44 --span 5 --beam 115 --tries 1 --choices 3 --detach 6 --donor-price 37 --slab-axis 1 --sum-copies 1 --extra 0 --defer 2 --mobile 2 --inside-sums --tier-cost 1 --seed 8111 --from 67 --to 68";
    let isolated = "--region 62,79,55,70,71 --symbol 64 --seed 16206474937171681602 --detach 6 --mobile 2 --defer 2 --sum-copies 1 --exact-copies --beam 115 --span 5 --tries 1 --extra 0";
    let alias = "--region 66,74,70,71 --sum-copies 1 --exact-copies --beam 115 --tries 1 --extra 0 --detach 2";
    let retain = "--region 1361,1364,182 --beam 512 --tries 1 --extra 0 --static-raw --sum-copies 1 --exact-copies";
    for (id, parent, args) in [
        ("early", DIRECT, isolated),
        ("slab", PARTIAL, acquisition),
        ("region", PARTIAL, isolated),
        ("minimal", LATE, alias),
        ("retain", PARTIAL, retain),
    ] {
        add(cases, "stages", id, parent, args);
        add(
            cases,
            "stages",
            &format!("{id}-none"),
            parent,
            args.replace("--sum-copies 1", "--sum-copies 0"),
        );
        if !args.contains("--static-raw") {
            add(
                cases,
                "stages",
                &format!("{id}-static"),
                parent,
                format!("{args} --static-raw"),
            );
        }
    }
    add(cases,"stages","spill",LATE,"--kind spill --active 6 --radius 5 --count 80 --depth 1 --gap 24 --span 5 --beam 115 --tries 5 --choices 3 --detach 6 --sum-copies 1 --extra 0 --defer 2 --mobile 2 --exact-copies --seed 8811");
    add(
        cases,
        "stages",
        "unguided",
        PARTIAL,
        acquisition.replace("--donor-price 37", "--donor-price 0"),
    );
    let wide="--wide --region 3546,3609,72,73,74,75,76,77,78,79 --freeze 100 --symbol 76 --extra 0 --beam 1150 --choices 4 --span 3 --tries 1 --seed 8991 --detach 3 --retain";
    for (id, extra) in [("wide", "--parks 3"), ("no-park", "")] {
        add(cases, "structure", id, LATE, format!("{wide} {extra}"));
    }
    let suffix="--kind switch --switch-cut [9009,1,1,3] --extra 0 --states 195000 --donors 6 --open --tries 8 --first --seed 8004";
    add(cases, "structure", "suffix", DIRECT, suffix);
    add(
        cases,
        "structure",
        "identity",
        DIRECT,
        format!("{suffix} --identity"),
    );
    let adjacent = "--kind inner-pair --tries 1 --seed 8530 --extra 0";
    add(cases, "structure", "adjacent", LATE, adjacent);
    add(
        cases,
        "structure",
        "fixed",
        LATE,
        format!("{adjacent} --k-fixed --k-min 0"),
    );
    add(
        cases,
        "structure",
        "all",
        LATE,
        "--kind inner-pair --k-pairs 3 --k-graph 150000 --k-slots 1 --include-center --seed 8568",
    );
    add(cases,"structure","gate",LATE,"--kind gate --gate-length 9 --gate-width 2 --gate-upper 16 --count 2300 --seed 9203 --reroute 1150 --tries 2 --active 7 --depth 3 --radius 4 --span 5 --beam 115 --detach 6 --mobile 2 --defer 2 --sum-copies 1 --freeze 50 --inside-sums --extra 0 --shuffle");
    add(cases,"structure","chain",LATE,"--kind chain --gate-length 14 --gate-width 4 --gate-life 6 --gate-lower 1 --gate-upper 16 --chain-weight 9 --chain-attempts 240 --chain-max 8 --count 420 --seed 9324 --tries 3 --active 7 --depth 3 --radius 3 --span 4 --beam 115 --detach 6 --mobile 2 --defer 2 --sum-copies 1 --freeze 50 --inside-sums --extra 0 --shuffle");
    // Distinct seeds for each family. Reusing the main arm's requests
    // controls for how the sites were chosen, without forcing a feasible
    // extraction on a schedule whose region has changed.
    let common="--walk 4 --follow 110 --repair-beam 145 --span 7 --low 6 --high 12 --forks --delay 1 --flow 5 --full 2 --physical --tries 1 --shuffle";
    for (name,first,frozen,options) in [
        ("k",49001,"fixed-k","--kind inner-pair --k-pairs 1 --k-slots 1 --k-early --k-graph 150000 --first"),
        ("gate",49101,"plain","--kind gate --gate-life 4 --count 84 --beam 115 --detach 6 --sum-copies 1 --defer 2 --mobile 2")
    ]{
        for seed in first..first+8 {
            let main=format!("{name}-{seed}-normal");
            for control in ["normal",frozen,"flow","base"] {
                cases.push(Case{
                    suite:"matched",id:format!("{name}-{seed}-{control}"),start:LATE,
                    options:format!("--seed {seed} {common} {options} --control {control}"),
                    matched:(control!="normal").then(||main.clone())
                })
            }
        }
    }
    let family="--kind balance --radius 0 --active 4 --detach 2 --tries 1 --sum-copies 1 --beam 115 --extra 0 --include-center";
    add(cases, "clocks", "family", LATE, family);
    add(
        cases,
        "clocks",
        "family-fixed",
        LATE,
        format!("{family} --lock-gaps"),
    );
    add(
        cases,
        "clocks",
        "family-static",
        LATE,
        format!("{family} --static-raw"),
    );
    let first="--region 67,70,70 --carry-cut [153,150] --beam 1150 --tries 1 --static-raw --aliases 50 --alias-pairs --extra 2 --borrow 2";
    let second =
        "--region 875,877,151 --carry-cut [2199,2201] --beam 115 --tries 1 --extra 0 --static-raw";
    add(cases, "clocks", "late", LATE, second);
    add(
        cases,
        "clocks",
        "late-gain",
        LATE,
        second.replace("--extra 0", "--extra -1"),
    );
    add(cases, "clocks", "early", LATE, first);
    add(
        cases,
        "clocks",
        "early-minus-one",
        LATE,
        first.replace("--extra 2", "--extra 1"),
    );
    add(
        cases,
        "clocks",
        "early-no-alias",
        LATE,
        first.replace("--aliases 50", "--aliases 0"),
    );
    add(cases, "clocks", "both", MOVED, first);
    add(
        cases,
        "clocks",
        "both-minus-one",
        MOVED,
        first.replace("--extra 2", "--extra 1"),
    );
    let base =
        "--kind balance --count 2 --tries 1 --beam 115 --seed 287 --radius 6 --active 7 --span 4";
    add(cases, "extended", "seed", START, base);
    add(
        cases,
        "extended",
        "seed-static",
        START,
        format!("{base} --static-raw"),
    );
    add(
        cases,
        "extended",
        "seed-timing",
        START,
        format!("{base} --lock-gaps"),
    );
    add(
        cases,
        "extended",
        "seed-zero",
        START,
        base.replace("--radius 6", "--radius 0"),
    );
    let wide="--wide --region 3540,3614,72,73,74,75,76,77,78,79 --freeze 100 --symbol 76 --extra 0 --beam 1150 --choices 4 --span 3 --tries 1 --seed 8991 --detach 3 --parks 3 --retain";
    add(cases, "extended", "compressed", LATE, wide);
    add(
        cases,
        "extended",
        "uncompressed",
        LATE,
        wide.replace("--wide", ""),
    );
    let mix="--mix inner-pair@3,switch@160,arch@22,slab@74,spill@65,gate@83 --burst 3 --mix-random --mix-focus --walk 4 --physical --flow 4 --full 4 --k-slots 1 --k-early --k-graph 150000 --gate-life 4 --states 440 --donors 4 --open --shuffle --tries 1 --radius 5 --span 4 --active 6 --depth 2 --beam 115 --sum-copies 1 --defer 2 --mobile 2 --detach 6 --forks --follow 185 --repair-beam 215 --repair-span 8 --delay 1 --low 6 --high 13 --seed 50301";
    add(cases, "extended", "mix", LATE, mix);
    add(
        cases,
        "extended",
        "single",
        LATE,
        mix.replace("--burst 3", "--burst 1"),
    );
    let fixed = "--kind k-bound --k-width 2 --k-slots 1 --k-set [0,1]";
    add(
        cases,
        "bound",
        "unpruned",
        LATE,
        format!("{fixed} --k-prune 0"),
    );
    add(cases, "bound", "pruned", LATE, fixed);
    add(
        cases,
        "bound",
        "limited",
        LATE,
        format!("{fixed} --k-graph 1"),
    );
    for (id, width, extra) in [
        ("pair", 2, "--k-slots 1"),
        ("triple", 3, "--k-slots 1"),
        ("pair-slack", 2, "--k-slots 2 --k-spare 8 --k-cheap 31"),
        ("triple-slack", 3, "--k-slots 1 --k-spare 5"),
        ("quartet", 4, "--k-slots 1"),
    ] {
        add(
            cases,
            "bound",
            id,
            LATE,
            format!("--kind k-bound --k-width {width} {extra}"),
        );
    }
    let base="--kind k-cell --cell 145 --k-set [14,15] --k-slots 1 --k-spare 4 --include-center --k-graph 1500000 --k-fixed";
    for (name, cmd) in [
        ("seed", base.into()),
        ("reverse", base.replace("--k-fixed", "")),
        ("slots", base.replace("--k-slots 1", "--k-slots 0")),
        ("slack", base.replace("--k-spare 4", "--k-spare 3")),
    ] {
        add(cases, "cell", name, START, cmd)
    }
    let base = "--kind k-cell --k-pairs 3 --count 30720 --include-center";
    add(cases, "cell", "all", LATE, format!("{base} --k-slots 1"));
    add(
        cases,
        "cell",
        "adjacent",
        LATE,
        "--kind k-cell --k-pairs 1 --count 2048 --k-slots 1 --extra 0 --include-center",
    );
    let wide = format!("{base} --k-slots 2 --k-cheap 31 --k-spare 5 --k-graph 1950000");
    add(cases, "cell", "rebuild", LATE, format!("{wide} --k-fixed"));
    add(cases, "cell", "exchange", LATE, wide);
    let base="--kind k-packet --cell 145 --k-set [14,15] --k-window 4 --sum-copies 1 --k-slots 1 --k-spare 4 --include-center --k-graph 1500000";
    for (name, cmd) in [
        ("seed", base.into()),
        ("timing", format!("{base} --lock-gaps")),
        ("fixed", format!("{base} --k-fixed")),
        ("locked", format!("{base} --k-locked")),
        ("slots", base.replace("--k-slots 1", "--k-slots 0")),
        ("slack", base.replace("--k-spare 4", "--k-spare 0")),
        ("copies", base.replace("--sum-copies 1", "--sum-copies 0")),
    ] {
        add(cases, "packet", name, START, cmd)
    }
    let root="--kind k-packet --cell 70 --k-set [0,1] --k-window 12 --sum-copies 1 --exact-copies --extra 0 --k-slots 1 --k-spare 4 --k-graph 250000";
    let moved = format!("{root} --carry-cut [153,150]");
    for (name, cmd) in [
        ("early", root.into()),
        ("gap152", format!("{root} --carry-cut [152,150]")),
        ("gap153", moved.replace("--extra 0", "--extra 2 --borrow 2")),
        (
            "gap153-minus-one",
            moved.replace("--extra 0", "--extra 1 --borrow 1"),
        ),
        ("peer", format!("{moved} --k-peer 153")),
        (
            "peer-gain",
            format!("{moved} --k-peer 153").replace("--extra 0", "--extra -1"),
        ),
    ] {
        add(cases, "packet", name, LATE, cmd)
    }
    add(cases,"packet","late",LATE,"--kind k-packet --cell 151 --k-set [4,10] --k-window 12 --sum-copies 1 --extra 0 --k-slots 1 --k-spare 4 --k-graph 260000 --carry-cut [2199,2201]");
    let full="--kind k-packet --k-pairs 3 --count 4096 --gap 80 --k-window 10 --sum-copies 1 --include-center --k-graph 900000 --k-slots 1 --k-spare 4";
    add(cases, "packet", "all", LATE, full);
    add(
        cases,
        "packet",
        "neighbors",
        LATE,
        format!("{full} --k-loans 2 --k-links"),
    );
    let linked="--kind k-packet --k-pairs 3 --k-window 8 --k-loans 2 --k-links --k-spare 2 --k-slots 1 --k-graph 200000 --sum-copies 1 --first";
    for seed in 50201..=50208 {
        let main = format!("{seed}-normal");
        for control in ["normal", "fixed", "direct-sums", "base"] {
            cases.push(Case {
                suite: "linked",
                id: format!("{seed}-{control}"),
                start: LATE,
                options: format!("--seed {seed} {common} {linked} --control {control}"),
                matched: (control != "normal").then(|| main.clone()),
            })
        }
    }
    let base="--kind k-cross --count 65536 --gap 128 --include-center --k-slots 1 --k-spare 2 --k-graph 700000";
    for (name, parent, flags) in [
        ("seed", START, "--extra 0 --first"),
        ("seed-tiers", START, "--k-links --extra 0 --first"),
        (
            "seed-flex",
            START,
            "--k-loans 16 --k-distance 1 --extra 0 --first",
        ),
        ("swap", LATE, ""),
        ("ties", LATE, "--extra 0"),
        ("fixed", LATE, "--k-fixed"),
        ("tiers", LATE, "--k-links"),
        ("flex", LATE, "--k-loans 16 --k-distance 1"),
    ] {
        add(cases, "cross", name, parent, format!("{base} {flags}"))
    }
    list
}
struct Temp(PathBuf);
impl Drop for Temp {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}
fn why(e: impl std::fmt::Display) -> String {
    e.to_string()
}
fn read(path: &Path) -> Result<Value, String> {
    serde_json::from_slice(&std::fs::read(path).map_err(why)?).map_err(why)
}
impl Case {
    pub fn record(
        &self,
        exe: &Path,
        reference: Option<&Path>,
        dir: &Path,
    ) -> Result<Value, String> {
        let mut cmd = Command::new(exe);
        let Parent(before, parent) = self.start;
        let changed = dir.join("late.ir");
        if self.suite == "clocks" && self.id == "late" {
            cmd.arg("--out").arg(&changed);
        }
        if parent == MOVED.1 {
            cmd.arg("--file").arg(&changed);
        } else if before == START.0 {
            cmd.arg("--file")
                .arg(sutro16::home().join("seeds/best_62036.ir"));
        } else if let Some(dir) = reference {
            cmd.arg("--file").arg(dir.join(format!("{before}.ir")));
        } else {
            cmd.args(["--parent", parent]);
        }
        let source = self
            .matched
            .as_ref()
            .map(|name| dir.join(format!("{}-{name}.json", self.suite)));
        if let Some(path) = &source {
            let len = read(path)?["edits"].as_array().ok_or("missing walk")?.len();
            cmd.arg("--scan")
                .arg(path)
                .arg("--walk")
                .arg(len.to_string());
        }
        let details = dir.join(format!("{}-{}.json", self.suite, self.id));
        let result = cmd
            .args(["--sparse", "--check"])
            .arg("--details")
            .arg(&details)
            .args(self.options.split_whitespace())
            .output()
            .map_err(why)?;
        let stderr = String::from_utf8_lossy(&result.stderr);
        if !result.status.success() {
            return Err(stderr.into_owned());
        }
        let receipts = stderr
            .lines()
            .map(serde_json::from_str::<Value>)
            .collect::<Result<Vec<_>, _>>()
            .map_err(why)?;
        let last = receipts.last().ok_or("no official receipt")?;
        let observed: Value = serde_json::from_slice(&result.stdout).map_err(why)?;
        let data = &observed["data"];
        let full = read(&details)?;
        let score = &observed["score"];
        let digest = &observed["sha"];
        if observed["parent"] != parent
            || observed["before"] != before
            || full["parent"] != parent
            || last["score"] != *score
            || full["score"] != *score
            || last["sha256"] != *digest
            || full["sha"] != *digest
        {
            return Err(format!("invalid parent, score or hash, {observed} {last}"));
        }
        match data["intermediate"].as_str() {
            Some(mid) if receipts.len() == 2 && receipts[0]["sha256"] == mid => (),
            None if receipts.len() == 1 => (),
            _ => return Err("intermediate receipt mismatch".into()),
        }
        let edits = if self.suite == "structure" && self.id == "chain" {
            full["edits"]["repairs"]
                .as_array()
                .ok_or("missing repairs")?
        } else {
            full["edits"].as_array().ok_or("missing edits")?
        };
        let mut plan = Value::Null;
        if matches!(self.suite, "matched" | "linked") {
            let probes = edits.iter().map(|row| &row["plan"]).collect::<Vec<_>>();
            if let Some(path) = source {
                let target = read(&path)?;
                for (i, &item) in probes.iter().enumerate() {
                    if target["edits"][i]["plan"] != *item {
                        return Err("unmatched follow-up list".into());
                    }
                }
            }
            plan = json!(sutro16::sha256(&json!(probes).to_string()));
        }
        if self.suite == "structure"
            && self.id == "all"
            && (edits.len() != 120
                || edits.iter().any(|e| e["root"] != 0 || e["lines"] != 32)
                || data["overflow"] != 0)
        {
            return Err("not all 120 line relaxation bounds are zero".into());
        }
        if self.suite == "clocks" && self.id.starts_with("family") {
            let counts = &data["balance"]["counts"];
            let anchors = data["balance"]["rows"]
                .as_array()
                .ok_or("missing balanced inputs")?
                .iter()
                .filter(|r| r["excess"] == 1)
                .map(|r| r["after"].as_u64())
                .collect::<Vec<_>>();
            if data["balance"]["aliases"] != 34
                || counts["-1"] != 2
                || counts["0"] != 13
                || counts["1"] != 2
                || anchors != vec![Some(69), Some(877)]
            {
                return Err(format!(
                    "unexpected balanced-input pairs {counts} {anchors:?}"
                ));
            }
        }
        if self.suite == "bound" && self.id != "limited" {
            let n = match self.id.as_str() {
                "pair" | "pair-slack" => 120,
                "triple" | "triple-slack" => 560,
                "quartet" => 1820,
                _ => 1,
            };
            if edits.len() != n
                || data["complete"] != n
                || data["lines"] != 32 * n
                || data["negative"] != 0
                || data["search"]["limited"] != 0
                || edits
                    .iter()
                    .any(|e| e["bound"] != 0 || e["delta"] != json!(vec![0; 32]))
            {
                return Err("missing or nonzero line bound".into());
            }
        }
        if matches!(self.suite, "cell" | "packet") {
            let count = match (self.suite, self.id.as_str()) {
                ("cell", "all" | "rebuild" | "exchange") => 30720,
                ("cell", "adjacent") => 2048,
                ("packet", "all") => 975,
                ("packet", "neighbors") => 982,
                _ => 1,
            };
            if data["search"]["limited"] != 0
                || data["search"]["calls"] != count
                || self.suite == "cell"
                    && self.id == "adjacent"
                    && data["search"]["completed"] != 600
            {
                return Err("wrong number of complete cell or packet probes".into());
            }
        }
        if self.suite == "cross"
            && (data["search"]["limited"] != 0
                || self.id == "flex" && data["search"]["calls"] != 18218
                || self.id == "ties"
                    && (data["search"]["completed"] != 366 || data["search"]["calls"] != 2818))
        {
            return Err("wrong number of complete crossing probes".into());
        }
        let queries = data["queries"]
            .as_u64()
            .unwrap_or_else(|| data["search"]["calls"].as_u64().unwrap_or_default());
        let hash = sutro16::sha256(&json!([data, full["edits"], receipts]).to_string());
        Ok(json!([
            self.suite,
            self.id,
            observed["seed"],
            before,
            score,
            digest,
            queries,
            data["accepted"],
            data["follow"],
            hash,
            plan
        ]))
    }
}
pub fn run(which: &str, reference: Option<String>) -> Result<(), String> {
    let target = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("target");
    std::fs::create_dir_all(&target).map_err(why)?;
    let dir = target.join(format!("sparse-{}", std::process::id()));
    std::fs::create_dir(&dir).map_err(why)?;
    let temp = Temp(dir);
    let reference = reference.map(PathBuf::from);
    let exe = std::env::current_exe().map_err(why)?;
    let cases = cases();
    let mut passed = 0;
    if PROOFS.lines().count() != cases.len() {
        return Err("wrong sparse manifest length".into());
    }
    for (row, case) in PROOFS.lines().zip(cases) {
        if which != "all" && which != case.suite {
            continue;
        }
        let actual = case
            .record(&exe, reference.as_deref(), &temp.0)
            .map_err(|e| format!("{} {} failed, {e}", case.suite, case.id))?;
        let expected: Value = serde_json::from_str(row).map_err(why)?;
        if actual != expected {
            return Err(format!("expected {expected}, observed {actual}"));
        }
        passed += 1;
        println!("{actual}");
    }
    if passed == 0 {
        return Err(
            "choose quick, timing, stages, structure, matched, clocks, extended, bound, cell, packet, linked, cross or all"
                .into(),
        );
    }
    eprintln!("Verified {passed} sparse replay cases.");
    Ok(())
}
