//! Spend a residual cycle on a raw value, then move one of its
//! multiplication sites to another carrier. The multiplication can
//! pull a load chain across other products and postpone its consumers.
//! All temporary capacity violations are settled before comparing bills.
use super::{cycles, finish, Counts, Outcome, Settings, Site, Trace};
use crate::parity::charge::lift;
use serde_json::json;

pub fn search(
    t: &Trace<'_>,
    c: Settings,
    cfg: lift::Settings,
    counts: &mut Counts,
    observations: &mut lift::Counts,
) -> Result<Option<Outcome>, String> {
    if c.window.is_some() || c.witness {
        return Err("select either a forced window or a product move".into());
    }
    lift::settings(t, cfg)?;
    let proposals = cycles(t, c, counts)?;
    let mut ranked = Vec::new();
    let mut rank = vec![None; t.p.ops.len()];
    let mut readers = vec![vec![]; crate::N];
    for (r, prod) in t.mul.iter().enumerate() {
        rank[prod.at] = Some(r);
        let op = t.p.ops[prod.at];
        for v in [op.a, op.b] {
            readers[t.tags[v] as usize & (crate::N - 1)].push((r, v));
        }
    }
    for cycle in proposals {
        let moved = |v: usize| cycle.changed.binary_search(&v).is_ok();
        let price = |v: usize| {
            if moved(v) {
                c.tiers[0] + c.tiers[1] - t.p.tiers[v]
            } else {
                t.p.tiers[v]
            }
        };
        let mut priority = 0;
        for &v in &cycle.changed {
            if t.tags[v] >> 31 == 0 || price(v) < t.p.tiers[v] && c.sites & 8 == 0 {
                continue;
            }
            let list = &readers[t.tags[v] as usize & (crate::N - 1)];
            for &j in &t.reads[v] {
                let Some(r) = rank[j] else { continue };
                for &(s, u) in list {
                    let delta = r.abs_diff(s);
                    if u == v
                        || delta > cfg.gap
                        || price(u) > cfg.price
                        || price(u) > price(v)
                        || price(u) == price(v) && cfg.mask & 4 == 0
                        || cfg.mask & if r > s { 1 } else { 2 } == 0
                        || cfg.target.is_some_and(|p| p != [s, r])
                    {
                        continue;
                    }
                    priority = priority.max((1 + price(v) - price(u)) * (cfg.gap + 1 - delta));
                }
            }
        }
        if priority > 0 {
            ranked.push((priority, cycle));
        }
    }
    ranked.sort_unstable_by_key(|(score, cycle)| std::cmp::Reverse((*score, cycle.key)));
    for (index, (_, cycle)) in ranked.into_iter().enumerate() {
        if c.limit != 0 && index >= c.limit {
            break;
        }
        counts.tested += 1;
        counts.paid += usize::from(cycle.cost != 0);
        let mut p = t.p.clone();
        cycle.toggle(t, &mut p, c);
        if p.score() != t.p.score() + cycle.cost {
            return Err("wrong residual charge".into());
        }
        let view = Trace::new(&p)?;
        let candidates = lift::proposals(&view, cfg)?;
        let hits = candidates.into_iter().filter(|m| {
            let op = p.ops[t.mul[m.ranks[1]].at];
            let u = if t.tags[op.a] == t.tags[m.supply[0]] {
                op.a
            } else {
                op.b
            };
            cycle.changed.binary_search(&u).is_ok()
                && (p.tiers[u] > t.p.tiers[u] || c.sites & 8 != 0)
        });
        for m in hits.take(c.probes) {
            counts.probes += 1;
            let Some(recovered) = lift::attempt(&view, cfg, m, observations)? else {
                continue;
            };
            let mut q = recovered.change.program;
            counts.improved += usize::from(q.score() < p.score());
            counts.tied += usize::from(q.score() == t.p.score() && cycle.cost > 0);
            let start = q.score();
            if c.finish != 0 && start >= t.p.score() && start <= t.p.score() + c.allowance {
                let [left, right] = recovered.contacts[0].pair;
                let site = Site {
                    start: left,
                    end: right + 1,
                    priority: 1,
                };
                finish::polish(&mut q, c, &[site], cycle.key, counts)?;
            }
            let score = q.score();
            if score > t.p.score() || score == t.p.score() && (!c.accept_tie || &q == t.p) {
                continue;
            }
            p.addresses()?;
            q.addresses()?;
            if q.verify()? != score {
                return Err("wrong product move cost".into());
            }
            let details = json!({"target":cycle.target,"variables":cycle.changed,"tiers":c.tiers,
                "debt":cycle.cost,"price":p.score(),"move":recovered.change.details,"polished":start-score});
            return Ok(Some(Outcome {
                cycle,
                program: q,
                precursor: p,
                details,
            }));
        }
    }
    Ok(None)
}
