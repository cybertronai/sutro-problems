//! Combine separately legal transformations before asking the continuous
//! window solver to improve their joint outcome. A gain stops the batch.
//! Only the final transform can borrow cost against the subsequent repair.
use super::*;

pub struct Batch {
    stages: Vec<(String, Option<usize>)>,
    repeat: usize,
    random: bool,
    focus: bool,
}

impl Batch {
    pub fn parse(
        spec: Option<String>,
        size: usize,
        random: bool,
        focus: bool,
    ) -> Result<Self, String> {
        let mut stages = vec![];
        if let Some(text) = spec {
            for item in text.split(',') {
                let (kind, limit) = if let Some((kind, count)) = item.split_once('@') {
                    let number = count.parse::<usize>().map_err(|e| e.to_string())?;
                    (kind, Some(number))
                } else {
                    (item, None)
                };
                if kind.is_empty() || limit == Some(0) {
                    return Err("select --mix kind[@count],...".into());
                }
                stages.push((kind.to_string(), limit));
            }
        }
        let repeat = if size == 0 { stages.len() } else { size };
        if stages.len() > 32 || repeat > 32 || stages.is_empty() && repeat > 0 {
            return Err("select up to 32 transforms in a batch".into());
        }
        Ok(Self {
            stages,
            repeat,
            random,
            focus,
        })
    }
    pub fn run(
        &self,
        q: &Program,
        a: &Args,
        c: &Options,
        step: usize,
    ) -> Result<(ResultSet, Option<Program>), String> {
        if self.stages.is_empty() {
            return Ok((super::search(q, a, c)?, None));
        }
        let mut rng = Rng(a.cfg.seed ^ 0xad63942ec48fa375);
        let mut order = (0..self.stages.len()).collect::<Vec<_>>();
        let mut calls = 0;
        let mut accepted = 0;
        let mut details = vec![];
        let mut rows = vec![];
        let mut current = q.clone();
        let mut before = None;
        for i in 0..self.repeat {
            let at = if self.random {
                if i.is_multiple_of(order.len()) {
                    rng.shuffle(&mut order)
                }
                order[i % order.len()]
            } else {
                (i + step * self.repeat) % order.len()
            };
            let (name, limit) = &self.stages[at];
            let mut cfg = c.clone();
            let mut arg = a.clone();
            cfg.kind = name.clone();
            arg.cfg.seed = rng.next();
            if let Some(count) = limit {
                arg.count = *count
            }
            if i + 1 < self.repeat {
                cfg.debt = 0;
                arg.cfg.extra = 0;
            }
            match name.as_str() {
                "inner-pair" | "k-cell" | "k-packet" | "k-cross" | "switch" | "chain" => {
                    cfg.first = true
                }
                "arch" => {
                    cfg.wide = true;
                    cfg.parks = cfg.parks.max(3);
                    cfg.active = cfg.active.max(8);
                    cfg.freeze = if cfg.freeze == 0 { 100 } else { cfg.freeze };
                    cfg.hold = true;
                }
                _ => (),
            }
            if self.focus && current != *q {
                cfg.focus = impact::scores(q, &current)
            }
            let proposal = super::search(&current, &arg, &cfg)?;
            let n = proposal.data["search"]["calls"]
                .as_u64()
                .unwrap_or_default();
            let k = proposal.data["accepted"].as_u64().unwrap_or_default();
            calls += n;
            accepted += k;
            rows.push(json!({"kind":name,"seed":arg.cfg.seed,"calls":n,"accepted":k,"score":proposal.q.score()}));
            details.push(proposal.details);
            if proposal.q.score() < current.score() && current != *q {
                before = Some(current);
            }
            current = proposal.q;
            if current.score() != q.score() {
                break;
            }
        }
        let changed = current != *q;
        let data = json!({"search":{"calls":calls},"accepted":accepted,"transforms":rows});
        Ok((
            ResultSet {
                q: current,
                data,
                details: Value::Array(details),
                changed,
            },
            before,
        ))
    }
}
