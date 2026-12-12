//! SQLite archive and exact verification. This process performs the native
//! validation, hashing, duplicate checks, compression, selection and writes.
//! The pinned official and independent interpreters run in a persistent pipe.
use crate::{sha256, Program};
use flate2::{read::GzDecoder, write::GzEncoder, Compression};
use rusqlite::{params, Connection, OptionalExtension, TransactionBehavior};
use serde_json::Value;
use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

const SCORER: &str = "cb701af7e34aa330492a76e43483c7953bb55a883c95398524bcc551a15fd4d9";
const SEED: &str = "f975e0d3ef376c5aa64fc362032da0a1f88f22a055e0c58c5fa1e4fe99f3aa26";
pub fn home() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .to_path_buf()
}
pub fn work() -> PathBuf {
    std::env::var_os("SUTRO16_WORK")
        .map(PathBuf::from)
        .unwrap_or_else(|| home().join("work"))
}
fn why(e: impl std::fmt::Display) -> String {
    e.to_string()
}
fn now() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_secs_f64()
}
fn validate(lane: &str, note: &str) -> Result<(), String> {
    if lane.is_empty()
        || lane.len() > 40
        || !lane.as_bytes()[0].is_ascii_lowercase()
        || !lane
            .bytes()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || b"_-".contains(&c))
        || note.trim().is_empty()
        || note.chars().count() > 1024
    {
        return Err("invalid experiment label".into());
    }
    Ok(())
}

#[derive(Clone, Debug)]
pub struct Receipt {
    pub sha: String,
    pub score: usize,
    pub status: String,
    pub seq: usize,
    pub previous: Option<usize>,
    pub verify_s: f64,
}

struct Checker {
    child: Child,
    input: Option<ChildStdin>,
    output: BufReader<ChildStdout>,
}
impl Checker {
    fn new() -> Result<Self, String> {
        let mut child = Command::new("python3")
            .args(["-BSum", "matmul.compounding16.checker"])
            .current_dir(home().parent().unwrap().parent().unwrap())
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .map_err(why)?;
        Ok(Self {
            input: child.stdin.take(),
            output: BufReader::new(child.stdout.take().unwrap()),
            child,
        })
    }
    fn check(&mut self, ir: &str) -> Result<Value, String> {
        let pipe = self.input.as_mut().unwrap();
        let mut row = serde_json::to_vec(ir).map_err(why)?;
        row.push(b'\n');
        pipe.write_all(&row).map_err(why)?;
        let mut line = String::new();
        if self.output.read_line(&mut line).map_err(why)? == 0 {
            return Err("symbolic checker exited".into());
        }
        let result: Value = serde_json::from_str(&line).map_err(why)?;
        if let Some(msg) = result["error"].as_str() {
            return Err(msg.into());
        }
        Ok(result)
    }
}
impl Drop for Checker {
    fn drop(&mut self) {
        drop(self.input.take());
        let _ = self.child.wait();
    }
}

pub struct Archive {
    db: Connection,
    checker: Option<Checker>,
}

/// One bit for each of the 512 input trees and 256 output reductions.
/// The alignment and rotation determine operation order within product gaps.
pub struct Mixture<'a> {
    pub donors: [&'a str; 2],
    pub alignment: usize,
    pub rotation: usize,
    pub choices: &'a [usize],
}

/// Choose one lifetime at each position of a shared supersequence.
/// Letter A refers to donor zero, period skips a position, and a star
/// selects a new lifetime detailed in the list of changes.
pub struct Fusion<'a> {
    pub donors: &'a [String],
    pub alignment: usize,
    pub choices: &'a str,
    pub changes: &'a Value,
}
enum Origin<'a> {
    Seed,
    Design,
    Change,
    Sections(&'a [(String, usize, usize)]),
    Mix(Mixture<'a>),
    Fuse(Fusion<'a>),
}
impl Archive {
    pub fn open() -> Result<Self, String> {
        Self::open_at(&work())
    }
    /// Inspect an existing archive without creating tables, changing its
    /// journal mode or launching the evaluation process.
    pub fn read_only() -> Result<Self, String> {
        let db = Connection::open_with_flags(
            work().join("archive.sqlite3"),
            rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY | rusqlite::OpenFlags::SQLITE_OPEN_NO_MUTEX,
        )
        .map_err(why)?;
        db.busy_timeout(Duration::from_secs(30)).map_err(why)?;
        db.execute_batch("PRAGMA query_only=ON;").map_err(why)?;
        Ok(Self { db, checker: None })
    }

    pub fn open_at(dir: &Path) -> Result<Self, String> {
        std::fs::create_dir_all(dir).map_err(why)?;
        let pin =
            std::fs::read_to_string(home().parent().unwrap().join("matmul.py")).map_err(why)?;
        if sha256(&pin) != SCORER {
            return Err("unexpected Sutro scorer digest".into());
        }
        let db = Connection::open(dir.join("archive.sqlite3")).map_err(why)?;
        db.busy_timeout(Duration::from_secs(30)).map_err(why)?;
        db.execute_batch("PRAGMA journal_mode=WAL; PRAGMA foreign_keys=ON;")
            .map_err(why)?;
        db.execute_batch(include_str!("../../schema.sql"))
            .map_err(why)?;
        let mut archive = Self { db, checker: None };
        let known: usize = archive
            .db
            .query_row("SELECT COUNT(*) FROM programs WHERE sha=?", [SEED], |r| {
                r.get(0)
            })
            .map_err(why)?;
        if known == 0 {
            let seed = include_str!("../../seeds/best_62036.ir");
            if sha256(seed) != SEED {
                return Err("unexpected seed digest".into());
            }
            archive.insert(
                seed,
                None,
                "import",
                "8+8 panels from server-sm120, December 4",
                0.0,
                Origin::Seed,
            )?;
        }
        Ok(archive)
    }

    pub fn identify(&self, prefix: &str) -> Result<String, String> {
        if !(8..=64).contains(&prefix.len()) || !prefix.bytes().all(|v| v.is_ascii_hexdigit()) {
            return Err("expected 8 to 64 hexadecimal characters".into());
        }
        let (n, key): (usize, Option<String>) = self
            .db
            .query_row(
                "SELECT count(*),min(sha) FROM programs WHERE sha GLOB ?",
                [format!("{}*", prefix.to_lowercase())],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .map_err(why)?;
        if n != 1 {
            return Err(format!("unknown or ambiguous parent {prefix}"));
        }
        Ok(key.unwrap())
    }

    pub fn best(&mut self) -> Result<String, String> {
        self.db
            .query_row(
                "SELECT sha FROM programs ORDER BY score,seq LIMIT 1",
                [],
                |r| r.get(0),
            )
            .map_err(why)
    }
    pub fn leaders(&self, limit: usize) -> Result<Vec<(String, usize)>, String> {
        let mut statement = self
            .db
            .prepare("SELECT sha,score FROM programs ORDER BY score,seq DESC LIMIT ?")
            .map_err(why)?;
        let rows = statement
            .query_map([limit], |r| Ok((r.get(0)?, r.get(1)?)))
            .map_err(why)?;
        rows.collect::<Result<_, _>>().map_err(why)
    }
    /// Explore a separate starting point. Do not follow joins, which
    /// could import sections from a different root's descendants.
    pub fn subtree(&self, prefix: &str, limit: usize) -> Result<Vec<(String, usize)>, String> {
        let key = self.identify(prefix)?;
        let mut statement = self
            .db
            .prepare(
                "WITH RECURSIVE tree(sha,score,seq) AS (
              SELECT sha,score,seq FROM programs WHERE sha=?1
              UNION ALL SELECT p.sha,p.score,p.seq FROM tree t JOIN programs p ON p.parent=t.sha
               WHERE NOT EXISTS (SELECT 1 FROM sections WHERE child=p.sha)
                 AND NOT EXISTS (SELECT 1 FROM mixtures WHERE child=p.sha)
                 AND NOT EXISTS (SELECT 1 FROM fusions WHERE child=p.sha))
             SELECT sha,score FROM tree ORDER BY score,seq DESC LIMIT ?2",
            )
            .map_err(why)?;
        let rows = statement
            .query_map(params![key, limit], |r| Ok((r.get(0)?, r.get(1)?)))
            .map_err(why)?;
        rows.collect::<Result<_, _>>().map_err(why)
    }
    pub fn fetch(&mut self, prefix: &str) -> Result<String, String> {
        let sha = self.identify(prefix)?;
        let compressed: Vec<u8> = self
            .db
            .query_row("SELECT ir FROM programs WHERE sha=?", [&sha], |r| r.get(0))
            .map_err(why)?;
        let mut body = String::new();
        GzDecoder::new(&compressed[..])
            .read_to_string(&mut body)
            .map_err(why)?;
        if sha256(&body) != sha {
            return Err("archive digest mismatch".into());
        }
        Ok(body)
    }
    pub fn brief(
        &mut self,
        lane: &str,
        status: &str,
        note: &str,
        parent: Option<&str>,
    ) -> Result<(), String> {
        validate(lane, note)?;
        if !matches!(status, "active" | "paused" | "complete" | "queued") {
            return Err("invalid worker state".into());
        }
        let p = parent.map(|k| self.identify(k)).transpose()?;
        self.db
            .execute(
                "INSERT INTO briefs(ts,lane,status,parent,note) VALUES(?,?,?,?,?)",
                params![now(), lane, status, p, note],
            )
            .map_err(why)?;
        Ok(())
    }

    /// The official scorer runs once for each previously unseen byte string.
    /// A duplicate is checked against its full SHA and stored verified cost.
    pub fn submit(
        &mut self,
        ir: &str,
        parent: &str,
        lane: &str,
        note: &str,
        seconds: f64,
    ) -> Result<Receipt, String> {
        let key = self.identify(parent)?;
        self.insert(ir, Some(&key), lane, note, seconds, Origin::Change)
    }

    /// Register a construction made directly from the problem dimensions.
    pub fn submit_design(
        &mut self,
        ir: &str,
        lane: &str,
        note: &str,
        seconds: f64,
    ) -> Result<Receipt, String> {
        self.insert(ir, None, lane, note, seconds, Origin::Design)
    }

    pub fn submit_fusion(
        &mut self,
        ir: &str,
        lane: &str,
        note: &str,
        seconds: f64,
        recipe: Fusion<'_>,
    ) -> Result<Receipt, String> {
        let n = recipe.donors.len();
        if !(2..=26).contains(&n)
            || recipe.alignment > 15
            || recipe
                .donors
                .iter()
                .enumerate()
                .any(|(i, k)| k.len() != 64 || recipe.donors[..i].contains(k))
            || recipe.choices.len() < 8448
            || !recipe
                .choices
                .bytes()
                .all(|c| c == b'.' || c == b'*' || (b'A'..b'A' + n as u8).contains(&c))
            || recipe
                .changes
                .as_array()
                .is_none_or(|a| a.len() != recipe.choices.bytes().filter(|&c| c == b'*').count())
        {
            return Err("invalid fusion metadata".into());
        }
        let key = self.identify(&recipe.donors[0])?;
        self.insert(ir, Some(&key), lane, note, seconds, Origin::Fuse(recipe))
    }
    pub fn submit_mixture(
        &mut self,
        ir: &str,
        parent: &str,
        lane: &str,
        note: &str,
        seconds: f64,
        recipe: Mixture<'_>,
    ) -> Result<Receipt, String> {
        let key = self.identify(parent)?;
        if recipe.donors[0] == recipe.donors[1]
            || !recipe.donors.contains(&key.as_str())
            || recipe.donors.iter().any(|d| d.len() != 64)
            || recipe.alignment > 3
            || recipe.rotation >= 768
            || recipe.choices.len() != 768
            || recipe.choices.iter().any(|&v| v > 1)
        {
            return Err("invalid mixture metadata".into());
        }
        self.insert(ir, Some(&key), lane, note, seconds, Origin::Mix(recipe))
    }
    pub fn official(&mut self, ir: &str) -> Result<Value, String> {
        if self.checker.is_none() {
            self.checker = Some(Checker::new()?)
        }
        self.checker.as_mut().unwrap().check(ir)
    }

    pub fn submit_join(
        &mut self,
        ir: &str,
        parent: &str,
        note: &str,
        seconds: f64,
        parts: &[(String, usize, usize)],
    ) -> Result<Receipt, String> {
        let key = self.identify(parent)?;
        if parts.is_empty() || parts.iter().any(|(sha, l, r)| *l >= *r || sha.len() != 64) {
            return Err("invalid section metadata".into());
        }
        self.insert(
            ir,
            Some(&key),
            "rust_stitch",
            note,
            seconds,
            Origin::Sections(parts),
        )
    }

    /// Keep a separately replayable record when the joining criterion
    /// matches the polynomials, but final storage can change at the seam.
    pub fn submit_bridge(
        &mut self,
        ir: &str,
        parent: &str,
        note: &str,
        seconds: f64,
        parts: &[(String, usize, usize)],
    ) -> Result<Receipt, String> {
        let key = self.identify(parent)?;
        if parts.is_empty() || parts.iter().any(|(sha, l, r)| *l >= *r || sha.len() != 64) {
            return Err("invalid section metadata".into());
        }
        self.insert(
            ir,
            Some(&key),
            "rust_bridge",
            note,
            seconds,
            Origin::Sections(parts),
        )
    }

    fn insert(
        &mut self,
        ir: &str,
        parent: Option<&str>,
        lane: &str,
        note: &str,
        seconds: f64,
        origin: Origin<'_>,
    ) -> Result<Receipt, String> {
        validate(lane, note)?;
        if seconds < 0. || !seconds.is_finite() {
            return Err("invalid duration".into());
        }
        let start = Instant::now();
        let sha = sha256(ir);
        let kind = match origin {
            Origin::Seed => "seed",
            Origin::Design => "design",
            _ => "trial",
        };
        let known: Option<usize> = self
            .db
            .query_row("SELECT score FROM programs WHERE sha=?", [&sha], |r| {
                r.get(0)
            })
            .optional()
            .map_err(why)?;
        let mut fields = None;
        let verdict = (|| -> Result<usize, String> {
            let score = Program::parse(ir)?.verify()?;
            if let Some(expected) = known {
                if score != expected {
                    return Err("stored cost and native score disagree".into());
                }
                return Ok(score);
            }
            let check = self.official(ir)?;
            let sum = check["read_costs"]
                .as_object()
                .ok_or("missing read fees")?
                .values()
                .filter_map(Value::as_u64)
                .sum::<u64>();
            if check["score"].as_u64() != Some(score as u64)
                || sum != score as u64
                || check["sha256"].as_str() != Some(&sha)
            {
                return Err("native and official symbolic results disagree".into());
            }
            let peak = ir
                .split(|c: char| !c.is_ascii_digit())
                .filter_map(|s| s.parse::<usize>().ok())
                .max()
                .ok_or("empty program")?;
            let mut writer = GzEncoder::new(Vec::new(), Compression::fast());
            writer.write_all(ir.as_bytes()).map_err(why)?;
            fields = Some((
                check["operations"].to_string(),
                check["read_costs"].to_string(),
                peak,
                writer.finish().map_err(why)?,
            ));
            Ok(score)
        })();
        let verify_s = start.elapsed().as_secs_f64();
        let tx = self
            .db
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .map_err(why)?;
        let ts = now();
        let previous: Option<usize> = tx
            .query_row("SELECT min(score) FROM programs", [], |r| r.get(0))
            .map_err(why)?;
        let score = match verdict {
            Err(error) => {
                tx.execute("INSERT INTO attempts(ts,kind,parent,lane,note,status,child,seconds,verify_s,error) VALUES(?,?,?,?,?,'rejected',NULL,?,?,?)",
                    params![ts,kind,parent,lane,note,seconds,verify_s,error.chars().take(280).collect::<String>()]).map_err(why)?;
                tx.commit().map_err(why)?;
                return Err(error);
            }
            Ok(score) => score,
        };
        let mut status = "duplicate";
        if let Some((ops, costs, peak, blob)) = fields {
            let depth: usize = if let Some(p) = parent {
                tx.query_row("SELECT depth+1 FROM programs WHERE sha=?", [p], |r| {
                    r.get(0)
                })
                .map_err(why)?
            } else {
                0
            };
            let added=tx.execute("INSERT INTO programs(sha,ts,kind,parent,lane,note,score,operations,costs,peak,depth,ir)
               VALUES(?,?,?,?,?,?,?,?,?,?,?,?) ON CONFLICT(sha) DO NOTHING",params![sha,ts,kind,parent,lane,note,score,ops,costs,peak,depth,blob]).map_err(why)?;
            if added == 1 {
                status = if previous.is_some_and(|p| score < p) {
                    "record"
                } else {
                    "accepted"
                }
            }
        }
        tx.execute("INSERT INTO attempts(ts,kind,parent,lane,note,status,child,seconds,verify_s,error) VALUES(?,?,?,?,?,?,?,?,?,NULL)",
            params![ts,kind,parent,lane,note,status,sha,seconds,verify_s]).map_err(why)?;
        let seq = tx.last_insert_rowid() as usize;
        if status != "duplicate" {
            if let Origin::Fuse(m) = origin {
                tx.execute(
                    "INSERT INTO fusions(child,alignment,choices,changes) VALUES(?,?,?,?)",
                    params![sha, m.alignment, m.choices, m.changes.to_string()],
                )
                .map_err(why)?;
                for (i, key) in m.donors.iter().enumerate() {
                    tx.execute(
                        "INSERT INTO fusion_sources(child,part,donor) VALUES(?,?,?)",
                        params![sha, i, key],
                    )
                    .map_err(why)?;
                }
            } else if let Origin::Mix(m) = origin {
                let bits = m
                    .choices
                    .iter()
                    .map(|&v| if v == 0 { '0' } else { '1' })
                    .collect::<String>();
                tx.execute(
                    "INSERT INTO mixtures(child,donor0,donor1,alignment,rotation,picked) VALUES(?,?,?,?,?,?)",
                    params![sha,m.donors[0],m.donors[1],m.alignment,m.rotation,bits],
                ).map_err(why)?;
            } else if let Origin::Sections(parts) = origin {
                for (i, (donor, start, stop)) in parts.iter().enumerate() {
                    if *donor == sha {
                        return Err("cyclic donor".into());
                    }
                    tx.execute(
                        "INSERT INTO sections(child,part,donor,first,stop) VALUES(?,?,?,?,?)",
                        params![sha, i, donor, start, stop],
                    )
                    .map_err(why)?;
                }
            }
        }
        tx.commit().map_err(why)?;
        Ok(Receipt {
            sha,
            score,
            status: status.into(),
            seq,
            previous,
            verify_s,
        })
    }
}
