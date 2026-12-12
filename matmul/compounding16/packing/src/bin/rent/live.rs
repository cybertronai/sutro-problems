//! Small, atomic read-only progress snapshots for long LP jobs.
//! Work counts only. There is deliberately no field for an estimated score.
use super::*;
use std::fs;
use std::time::{SystemTime, UNIX_EPOCH};

pub(super) struct Report {
    path: PathBuf,
    source: serde_json::Value,
}
impl Report {
    pub fn new(mode: &Mode, key: &str, score: usize, sites: usize) -> Option<Self> {
        if !mode.submit {
            return None;
        }
        let kind = if mode.twists.is_some() {
            if mode
                .twists
                .as_ref()
                .and_then(|path| fs::read(path).ok())
                .and_then(|v| serde_json::from_slice::<serde_json::Value>(&v).ok())
                .is_some_and(|doc| doc.get("exchanges").is_some() || doc.get("cycles").is_some())
            {
                "mixed_arithmetic"
            } else {
                "permutations"
            }
        } else if !mode.relays.is_empty() {
            if mode.many && mode.motion.carry {
                "many_pair"
            } else if mode.many && mode.motion.products {
                "many_product"
            } else if mode.many {
                "many_relay"
            } else if !mode.sites.mode.is_empty() {
                if mode.forks.is_empty() {
                    "site_relay"
                } else {
                    "site_fork"
                }
            } else if mode.motion.carry {
                "pair_relay"
            } else if mode.motion.products {
                "product_relay"
            } else if mode.motion.count > 0 {
                "sum_relay"
            } else if !mode.forks.is_empty() {
                "fork_relay"
            } else if mode.input_paths {
                "input_relay"
            } else {
                "relays"
            }
        } else if mode.motion.products {
            "product_motion"
        } else if mode.motion.count > 0 {
            "sum_motion"
        } else if mode.site_file.is_some() {
            "selected"
        } else if sites > 0 {
            mode.sites.mode.as_str()
        } else if mode.trees {
            "tree"
        } else if mode.inputs.kind != Kind::Fixed {
            "route"
        } else if mode.dots {
            "sum"
        } else {
            "tier"
        };
        let folder = work().join("inflight");
        fs::create_dir_all(&folder).ok()?;
        let path = folder.join(format!("allocation-{}.json", std::process::id()));
        let source = json!({"sha":key,"score":score,"kind":kind,"sites":sites,
            "started":SystemTime::now().duration_since(UNIX_EPOCH).ok()?.as_secs_f64()});
        Some(Self { path, source })
    }
    pub fn update(&self, phase: &str, round: usize, columns: &Columns, prices: &Prices) {
        let mut data = self.source.clone();
        data["phase"] = json!(phase);
        data["round"] = json!(round);
        data["moves"] = json!(columns.items.len());
        data["cuts"] = json!(prices.nodes.len());
        data["states"] = json!(columns.trees.expanded);
        let tmp = self.path.with_extension("tmp");
        if fs::write(&tmp, format!("{data}\n")).is_ok() {
            let _ = fs::rename(tmp, &self.path);
        }
    }
}
impl Drop for Report {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}
