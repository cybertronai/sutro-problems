//! Separate the dual charge of a large group of edits after the exact
//! two-tier assignment. Each charge belongs to a birth, final read or
//! read-count change. Removing expensive edits together often recovers
//! many compatible changes in just one more flow solve.
use super::{assign, bank::compose, json, pricing::Prices, Config, Patch, Program, Value, N};

const NONE: usize = usize::MAX;

fn charges(
    p: &Program,
    q: &Program,
    plans: &[&Patch],
    c: &Config,
    field: Option<Vec<Prices>>,
) -> Result<(Vec<i32>, i32), String> {
    let prices = field.unwrap_or_else(|| c.loan.fields(q));
    let gap = prices.iter().map(|r| r.gap).sum::<i32>();
    let price = |z: usize, s: usize, e: usize, n: usize| {
        (z * n) as i32 + prices.iter().map(|r| r.extra(z, s, e, n)).sum::<i32>()
    };
    let old = p.lives();
    let new = q.lives();
    let mut ids = (0..old.len()).collect::<Vec<_>>();
    let mut cuts = (0..p.ops.len() + 2).collect::<Vec<_>>();
    let mut birth = vec![NONE; cuts.len()];
    let mut source = vec![NONE; old.len()];
    let mut cost = vec![0; plans.len()];
    let (mut prev, mut next) = (0, 0);
    for (k, a) in plans.iter().enumerate() {
        for i in prev..a.lo {
            ids[N + i] = N + next;
            next += 1;
            cuts[i + 1] = next;
        }
        let last = next + a.order.len();
        for i in a.lo..a.hi {
            ids[N + i] = NONE;
            cuts[i + 1] = (next + i - a.lo + 1).min(last);
            birth[i + 1] = k;
            let op = p.ops[i];
            source[op.a] = k;
            source[op.b] = k;
        }
        cuts[a.hi] = last;
        for &i in &a.order {
            if i >= a.hi {
                let (s, e, n) = new[N + next];
                cost[k] += price(q.tiers[N + next], s, e, n);
            } else {
                ids[N + i] = N + next;
            }
            next += 1;
        }
        prev = a.hi;
    }
    for i in prev..p.ops.len() {
        ids[N + i] = N + next;
        next += 1;
        cuts[i + 1] = next;
    }
    cuts[p.ops.len() + 1] = next + 1;
    if next != q.ops.len() {
        return Err("unmatched assignment map".into());
    }
    for (v, &(a, b, n)) in old.iter().enumerate() {
        let w = ids[v];
        let base = price(p.tiers[v], cuts[a], cuts[b], n);
        if w == NONE {
            cost[birth[a]] -= base;
            continue;
        }
        let (s, e, r) = new[w];
        let net = price(q.tiers[w], s, e, r) - base;
        if net == 0 {
            continue;
        }
        // Split a spanning value's contribution at the old final read.
        // If both ends move in the same interval they have one owner.
        if birth[a] != NONE && birth[b] != NONE && birth[a] != birth[b] {
            let change = price(q.tiers[w], s, cuts[b], n) - base;
            cost[birth[a]] += change;
            cost[birth[b]] += net - change;
        } else {
            let endpoint = birth[a].min(birth[b]);
            let owner = if endpoint == NONE || n != r && source[v] != NONE {
                source[v]
            } else {
                endpoint
            };
            if owner == NONE {
                return Err(format!("unattributed assignment change at {v}"));
            }
            cost[owner] += net;
        }
    }
    let loss = q.score() as i32 - p.score() as i32;
    if cost.iter().sum::<i32>() + gap < loss {
        return Err("inconsistent assignment prices".into());
    }
    Ok((cost, gap))
}
pub(super) fn joint(
    p: &Program,
    plans: &[Patch],
    c: &Config,
    seed: u64,
) -> Result<(Program, Value), String> {
    let mut active = plans.iter().collect::<Vec<_>>();
    let stored = (c.loan.reflow > 0).then(|| c.loan.fields(p));
    let mut rounds = 0;
    let mut trace = vec![];
    let mut first = None;
    let mut rescue = vec![];
    let mut swaps = 0;
    let mut provisional = 0;
    let mut schedule = p.clone();
    let mut retained = 0;
    for _ in 0..c.bank.bulk {
        let mut candidate = compose(p, &active)?;
        let raw = candidate.score();
        let mut changes = 0;
        let mut field = (c.loan.reflow == 2).then(Vec::new);
        for (i, (z, w)) in c.loan.pairs().enumerate() {
            if let Some(fields) = &stored {
                let (changed, steps, prices) = fields[i].recover(
                    &mut candidate,
                    &active,
                    seed,
                    c.bank.ties,
                    c.loan.reflow == 2,
                )?;
                changes += changed;
                rounds += steps;
                if let Some(prices) = prices {
                    field.as_mut().unwrap().push(prices);
                }
            } else {
                changes += assign::assign(&mut candidate, z, w, seed, c.bank.ties)?;
            }
        }
        let mut score = candidate.score();
        first.get_or_insert(score);
        if score > p.score() && score <= p.score() + c.bank.rescue {
            let mut alt = candidate.clone();
            let swaps = sutro_fragment::parity::aliases::assign(
                &mut alt,
                c.loan.tier,
                c.loan.partner,
                seed,
                c.bank.ties,
            )?;
            let improved = alt.verify()?;
            rescue.push([trace.len(), score, improved, swaps]);
            if improved <= p.score() {
                candidate = alt;
                score = improved;
            }
        }
        if score <= p.score() {
            schedule = candidate;
            swaps = changes;
            provisional = raw;
            retained = active.len();
            trace.push(json!([retained, score, 0, 0]));
            break;
        }
        let (cost, gap) = charges(p, &candidate, &active, c, field)?;
        let mut positives = cost
            .iter()
            .copied()
            .enumerate()
            .filter(|x| x.1 > 0)
            .collect::<Vec<_>>();
        positives.sort_unstable_by_key(|&(i, d)| (-d, i));
        let take = match c.bank.prune {
            2 => positives.len().div_ceil(2),
            3 => {
                let mut need = (score - p.score()) as i32;
                positives
                    .iter()
                    .take_while(|x| {
                        let more = need > 0;
                        need -= x.1;
                        more
                    })
                    .count()
            }
            _ => positives.len(),
        };
        trace.push(json!([active.len(), score, take, gap]));
        if take == 0 {
            break;
        }
        let mut remove = vec![false; active.len()];
        for (i, _) in positives.into_iter().take(take) {
            remove[i] = true
        }
        let mut k = 0;
        active.retain(|_| {
            k += 1;
            !remove[k - 1]
        });
    }
    schedule.addresses()?;
    let mut report = json!({"retained":retained,"tested":trace.len(),"recolored":swaps,"provisional":provisional,"first":first,"charges":trace});
    if c.bank.rescue > 0 {
        report["rescue"] = json!(rescue)
    }
    if stored.is_some() {
        report["transship"] = json!(rounds);
    }
    Ok((schedule, report))
}

#[cfg(test)]
mod tests {
    use super::super::{balance, bank};
    use super::*;
    #[test]
    fn disjoint_pair_batches_retain_a_checked_child() {
        let p = Program::parse(include_str!("../../../../../seeds/best_62036.ir")).unwrap();
        let mut c = Config {
            lift: 22,
            settle: 16,
            retire: 1,
            min: 4,
            max: 4,
            mate_tier: 2,
            enter: true,
            costed: true,
            bank: bank::Params {
                passes: 1,
                bin: 9,
                take: 84,
                bulk: 12,
                prune: 1,
                ..bank::Params::default()
            },
            loan: balance::Options {
                pool: true,
                tier: 2,
                partner: 3,
                debt: 8,
                tighten: 1,
                levels: [[4, 5], [6, 7], [0, 0], [0, 0]],
                smooth: 12,
                ..Config::default().loan
            },
            ..Config::default()
        };
        let mut first = None;
        for reflow in 0..=2 {
            c.loan.reflow = reflow;
            let (q, rows) = bank::prepare(&p, &c, 17).unwrap();
            assert!(q.verify().unwrap() <= p.score());
            q.addresses().unwrap();
            let price = &rows[0]["joint"]["first"];
            assert!(price.is_u64());
            assert_eq!(first.get_or_insert_with(|| price.clone()), price);
        }
    }
    #[test]
    fn recovers_a_legal_priced_subset() {
        let p = Program::parse(include_str!("../../../../../seeds/best_62036.ir")).unwrap();
        let c = Config {
            lift: 22,
            settle: 16,
            retire: 1,
            min: 4,
            max: 4,
            mate_tier: 2,
            enter: true,
            bank: bank::Params {
                passes: 2,
                bin: 9,
                take: 84,
                bulk: 12,
                prune: 1,
                sweep: 5,
                ..bank::Params::default()
            },
            loan: balance::Options {
                pool: true,
                tier: 4,
                partner: 5,
                debt: 1,
                ..Config::default().loan
            },
            ..Config::default()
        };
        let (a, steps) = bank::prepare(&p, &c, 17).unwrap();
        assert!(a.verify().unwrap() <= p.score());
        assert!(!steps[0]["joint"]["charges"].as_array().unwrap().is_empty());
        a.addresses().unwrap();
    }
}
