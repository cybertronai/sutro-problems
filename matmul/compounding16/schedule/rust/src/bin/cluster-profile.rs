//! Inspect peak live terms and the coverage of the three-term search.
use sutro16::{Archive, Program};
use sutro_schedule16::cluster;
fn main() -> Result<(), String> {
    let mut archive = Archive::open()?;
    for key in std::env::args().skip(1) {
        let sha = if key == "best" {
            archive.best()?
        } else {
            archive.identify(&key)?
        };
        let p = Program::parse(&archive.fetch(&sha)?)?;
        let mut report = cluster::profile(p, 30)?;
        report["sha"] = serde_json::Value::String(sha);
        println!("{report}");
    }
    Ok(())
}
