//! A line charged before a scheduling stage may admit a cheaper
//! realization after that stage. Construct the incidence table anew,
//! including all reduction reads of the new schedule. Looking at the
//! original pair permits both inverse and compensating switches.
use super::{mix, parity, Layout, Options, Program, Targets, Totals};
use serde_json::{json, Value};

pub struct Lines {
    recent: Vec<usize>,
}
impl Lines {
    pub fn new(id: usize) -> Self {
        Self { recent: vec![id] }
    }
    pub fn mark(&mut self, moved: &Value) {
        if let Some(id) = moved["pair"].as_u64() {
            let id = id as usize;
            self.recent.retain(|&v| v != id);
            self.recent.insert(0, id);
        }
    }
    pub fn close(
        &self,
        p: &mut Program,
        targets: &mut Targets,
        c: Options,
        seed: u64,
        t: &mut Totals,
    ) -> Result<Value, String> {
        let mut ids = self.recent.clone();
        let layout = Layout::new(p)?;
        if ids.len() < c.close {
            for (id, _) in targets.neighbors(&layout, c.parity.width, ids[0], seed, c.parity.mask) {
                if !ids.contains(&id) {
                    ids.push(id);
                    if ids.len() >= c.close {
                        break;
                    }
                }
            }
        }
        ids.truncate(c.close);
        let trace = c.trace(p)?;
        let mut cfg = c.config(mix(seed ^ 0x9aca01));
        cfg.extra = -1;
        let opts = parity::Options {
            cfg,
            mask: c.parity.mask | parity::DIRECT,
            cap: c.parity.cap.max(4),
            ..c.parity
        };
        let (win, n) = parity::subset(&trace, opts, &ids)?;
        t.closures += ids.len();
        t.reversions += n.positive;
        let Some(win) = win else {
            return Ok(Value::Null);
        };
        let before = p.score();
        let score = win.program.verify()?;
        if score >= before || (before - score) as i32 != win.gain {
            return Err("unprofitable direct compensation".into());
        }
        t.offsets += before - score;
        *p = win.program;
        targets.extend(&layout, &Layout::new(p)?, &[]);
        Ok(json!({"before":before,"score":score,"details":win.details}))
    }
}
