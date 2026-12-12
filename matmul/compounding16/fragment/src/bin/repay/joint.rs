//! Take the windows already solved at this round and optimize their
//! selection together with a storage assignment. Also allow additional
//! individually expensive completions to compete for inclusion.
use super::sites::Site;
use super::{mix, Batch, Options, Program, Totals};
use serde_json::{json, Value};
use sutro16::flow;
use sutro_fragment::{
    apply,
    parity::{
        self,
        marginal::frontier::{self, forks, relay},
    },
    solve_at, Config, Trace,
};

#[derive(Clone, Copy, Debug, Default)]
pub struct Settings {
    pub method: usize,
    pub every: usize,
    pub extra: usize,
    pub pair: Option<[usize; 2]>,
}
impl Settings {
    pub fn enabled(self, i: usize, steps: usize) -> bool {
        self.method != 0 && (i == steps || self.every > 0 && i.is_multiple_of(self.every))
    }
}
pub struct Choice {
    pub program: Program,
    pub sites: Vec<Site>,
    pub detail: Value,
}
pub fn select(
    p: &Program,
    t: &Trace<'_>,
    batch: &Batch,
    sites: &[Site],
    c: Options,
    seed: u64,
    tally: &mut Totals,
) -> Result<Option<Choice>, String> {
    let s = c.joint;
    let method = match s.method {
        5 => [1, 2, 3, 4, 4][mix(seed) as usize % 5],
        m => m,
    };
    let pairs = [[1, 2], [1, 2], [1, 3], [1, 4], [2, 3], [2, 4], [1, 5]];
    let tiers = s
        .pair
        .unwrap_or_else(|| pairs[mix(seed ^ 0xb373) as usize % if method == 4 { 5 } else { 7 }]);
    let mut extra = Vec::new();
    for &site in sites.iter().take(s.extra) {
        let cfg = Config {
            extra: 1,
            ..c.config(site.seed(seed))
        };
        let Some(f) = site.window(t, cfg.mode) else {
            continue;
        };
        let (patch, work) = solve_at(&f, cfg)?;
        tally.work.add(work);
        tally.probes += 1;
        if let Some(patch) = patch {
            if patch.gain != -1 {
                return Err("unexpected secondary patch price".into());
            }
            extra.push((patch, site));
        }
    }
    let mut patches = batch.edits.iter().map(|x| &x.patch).collect::<Vec<_>>();
    patches.extend(extra.iter().map(|(p, _)| p));
    let (choice, rejected) = match method {
        1 => (frontier::select(t, tiers, &patches, seed)?, 0),
        2 => (frontier::select_readers(t, tiers, &patches, seed, 8)?, 0),
        3 => (frontier::select_relays(t, tiers, &patches, seed, 8)?, 0),
        4 => forks::select(t, tiers, &patches, seed)?,
        _ => return Err("unknown joint assignment method".into()),
    };
    let ordinary = p.score() - batch.gain;
    tally.joints += 1;
    tally.offers += extra.len();
    if choice.cost > ordinary {
        return Ok(None);
    }
    let mut picked = Vec::new();
    let mut active = Vec::new();
    let mut expensive = 0;
    for &k in &choice.edits {
        let patch = patches[k];
        if patch.gain != 0 {
            active.push(if k < batch.edits.len() {
                batch.edits[k].site
            } else {
                extra[k - batch.edits.len()].1
            });
        }
        expensive += usize::from(patch.gain < 0);
        picked.push(patch);
    }
    let mut q = if picked.is_empty() {
        p.clone()
    } else {
        apply(p, picked)?
    };
    let nominal = q.score();
    let [a, b] = tiers;
    match method {
        1 => {
            flow::pooled::assign(&mut q, a, b, seed, 2)?;
        }
        2 => {
            parity::aliases::assign(&mut q, a, b, seed, 2)?;
        }
        3 => {
            q = relay::assign(&Trace::new(&q)?, tiers, 8)?.program;
        }
        4 => {
            q = forks::assign(&Trace::new(&q)?, tiers, true)?.program;
        }
        _ => unreachable!(),
    }
    if q.verify()? != choice.cost {
        return Err(format!(
            "joint repayment predicted {}, got {}",
            choice.cost,
            q.score()
        ));
    }
    tally.expensive += expensive;
    tally.edge += ordinary - choice.cost;
    let detail = json!({"method":method,"pair":tiers,"retained":choice.edits.len(),"rejected":rejected,
        "extras":expensive,"nominal":nominal,"ordinary":ordinary,"price":choice.cost,"moves":choice.edits});
    Ok(Some(Choice {
        program: q,
        sites: active,
        detail,
    }))
}
