//! Read-only dashboard counters for long certificate checks.
//! Use SUTRO16_LIVE=1 to publish progress. Never publish LP estimates.
use serde_json::{json, Value};
use std::fs;
use std::path::PathBuf;
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

pub struct Report {
    stem: Option<PathBuf>,
    base: Value,
    done: Mutex<usize>,
}
impl Report {
    pub fn new(sha: &str, kind: &str) -> Self {
        let folder = sutro16::work().join("inflight");
        let stem = if std::env::var("SUTRO16_LIVE").as_deref() == Ok("1")
            && fs::create_dir_all(&folder).is_ok()
        {
            Some(folder.join(format!("checks-{}.json", std::process::id())))
        } else {
            None
        };
        let started = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs_f64();
        let base = json!({"sha":sha,"kind":kind,"started":started});
        Self {
            stem,
            base,
            done: Mutex::new(0),
        }
    }
    pub fn demand(sha: &str, mode: &str, radius: usize) -> Self {
        let mut job = Self::new(
            sha,
            if mode == "forward" {
                "compressed"
            } else {
                mode
            },
        );
        job.base["radius"] = json!(radius);
        job
    }
    pub fn series(sha: &str, kind: &str, total: usize) -> Self {
        let mut job = Self::new(sha, kind);
        job.base["total"] = json!(total);
        job
    }
    pub fn finish_input(&self) {
        let Some(file) = &self.stem else { return };
        let Ok(mut count) = self.done.lock() else {
            return;
        };
        *count += 1;
        if let Some(total) = self.base["total"].as_u64() {
            // Persist only about 512 counters per run even for millions
            // of different schedules. Always include the final update.
            let step = total.div_ceil(512).max(1) as usize;
            if *count > 1 && *count != total as usize && *count % step != 0 {
                return;
            }
        }
        let mut row = self.base.clone();
        row["done"] = json!(*count);
        let tmp = file.with_extension("tmp");
        if fs::write(&tmp, row.to_string()).is_ok() {
            let _ = fs::rename(tmp, file);
        }
    }
}
impl Drop for Report {
    fn drop(&mut self) {
        if let Some(file) = &self.stem {
            let _ = fs::remove_file(file);
        }
    }
}
