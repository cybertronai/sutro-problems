use std::fs;
use sutro16::{sha256, Archive, Code, Program};

const SEED: &str = include_str!("../../seeds/best_62036.ir");
#[test]
fn seed_contract() {
    let p = Program::parse(SEED).unwrap();
    assert_eq!(p.score(), 62036);
    assert_eq!(p.verify().unwrap(), 62036);
    assert_eq!(p.ops.iter().filter(|v| v.code == Code::Mul).count(), 4096);
    let out = p.emit().unwrap();
    assert_eq!(
        sha256(&out),
        "f76054d13372533508735ba92ba37fab1738ca3b48e0565331d125ca6b0f5862"
    );
    let q = Program::parse(&out).unwrap();
    assert_eq!(q, p);
    assert_eq!(q.emit().unwrap(), out);
    let from_lives: usize = p.lives().iter().zip(&p.tiers).map(|(v, k)| v.2 * k).sum();
    assert_eq!(from_lives, p.score());
}
#[test]
fn wrong_output() {
    let mut p = Program::parse(SEED).unwrap();
    p.outputs[3] = p.outputs[2];
    assert!(p.verify().is_err());
    p.tiers.fill(1);
    assert!(p.emit().is_err());
    let mut p = Program::parse(SEED).unwrap();
    p.ops[10].a = 100_000;
    assert!(p.verify().is_err());
}
#[test]
fn archive_contract() {
    let temp = std::env::temp_dir().join(format!(
        "sutro16-test-{}-{:?}",
        std::process::id(),
        std::thread::current().id()
    ));
    if temp.exists() {
        panic!("choose a fresh temporary directory")
    }
    let mut db = Archive::open_at(&temp).unwrap();
    let seed = db.best().unwrap();
    assert_eq!(seed, sha256(SEED));
    assert_eq!(db.fetch(&seed[..8]).unwrap(), SEED);
    let ir = Program::parse(SEED).unwrap().emit().unwrap();
    let r = db
        .submit(&ir, &seed, "rust_test", "Recolor seed.", 0.)
        .unwrap();
    assert_eq!(r.score, 62036);
    assert_eq!(r.status, "accepted");
    let r = db
        .submit(&ir, &seed, "rust_test", "Replay known program.", 0.)
        .unwrap();
    assert_eq!(r.status, "duplicate");
    assert_eq!(db.leaders(3).unwrap().len(), 2);
    assert!(db
        .submit("bad", &seed, "rust_test", "Bad program.", 0.)
        .is_err());
    assert_eq!(db.leaders(3).unwrap().len(), 2);
    drop(db);
    fs::remove_dir_all(temp).unwrap();
}
