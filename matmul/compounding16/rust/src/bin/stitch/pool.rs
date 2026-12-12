//! Exact single switches with the one-slot tier free to change owner.
//!
//! Pool tier 1 with any one higher tier w, holding all other assignments
//! fixed. The cheap slot follows a path through time. Selecting an arc
//! from a birth to a last read discounts every read of that value by
//! w-1. An idle arc is legal only where w alone could hold all values.
//! At a shared boundary the live cheap value must agree. Combining the
//! optimal prefix before its birth and suffix after its last read gives
//! exact costs for each possible cheap value, including an idle slot.
use super::{census::candidates, join, mix, Archive, Code, HashMap, Instant, Program, Trace};
use serde_json::json;
use sutro16::{flow, sha256};

#[path = "pool/paths.rs"]
mod paths;
use paths::{Network, Segment};
const PARTS: usize = 8192;
const INF: i32 = 1 << 28;
const NONE: u16 = u16::MAX;
type Donor = (String, usize);
type Life = (usize, usize, usize);
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct Cut {
    key: [u64; 2],
    donor: u16,
    at: u16,
}
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct Site {
    at: u16,
    id: u32,
}

fn index(
    list: &[Donor],
    db: &mut Archive,
    w: usize,
    submit: bool,
) -> Result<Vec<Vec<Cut>>, String> {
    let mut buckets = (0..PARTS)
        .map(|_| Vec::with_capacity(list.len() * 11000 / PARTS))
        .collect::<Vec<_>>();
    for (d, (key, score)) in list.iter().enumerate() {
        if d % 1000 == 0 {
            eprintln!("Indexing {d}/{} donors", list.len());
            if submit {
                db.brief(
                    "rust_bridge",
                    "active",
                    &format!(
                        "Compared {d} of {} donors with tiers 1 and {w} pooled.",
                        list.len()
                    ),
                    Some(key),
                )?;
            }
        }
        let p = Program::parse(&db.fetch(key)?)?;
        let tags = p.tags()?;
        if p.score() != *score || p.tiers.len() >= NONE as usize {
            return Err("Invalid score or length".into());
        }
        let mut deltas = vec![0u128; p.ops.len() + 2];
        for (v, (a, b, reads)) in p.lives().into_iter().enumerate() {
            if reads == 0 {
                return Err("Dead values at a boundary".into());
            }
            let z = p.tiers[v];
            let entry = ((tags[v] as u64) << 32) | if z == w { 1 } else { z as u64 };
            let h = ((mix(entry) as u128) << 64) | mix(entry ^ 0xa5bc768d) as u128;
            deltas[a] = deltas[a].wrapping_add(h);
            deltas[b] = deltas[b].wrapping_sub(h);
        }
        let mut state = 0u128;
        for (at, h) in deltas.into_iter().enumerate().take(p.ops.len() + 1) {
            state = state.wrapping_add(h);
            let key = [state as u64, (state >> 64) as u64];
            buckets[key[0] as usize & (PARTS - 1)].push(Cut {
                key,
                donor: d as u16,
                at: at as u16,
            });
        }
    }
    Ok(buckets)
}

#[derive(Default)]
struct Counts {
    boundaries: usize,
    shared: usize,
    shared_hits: usize,
    offers: usize,
    allocations: usize,
    common: usize,
    cheaper: usize,
    unequal: usize,
    relaxed: usize,
    best: Option<(i32, Choice, Choice)>,
}

fn compress(
    count: usize,
    buckets: Vec<Vec<Cut>>,
    stats: &mut Counts,
) -> Result<Vec<Vec<Site>>, String> {
    let mut routes = vec![Vec::<Site>::new(); count];
    for mut bucket in buckets {
        stats.boundaries += bucket.len();
        bucket.sort_unstable();
        for group in bucket.chunk_by(|x, y| x.key == y.key) {
            if group.len() == 1 {
                continue;
            }
            let id = u32::try_from(stats.shared).map_err(|_| "Too many repeated states")?;
            stats.shared += 1;
            stats.shared_hits += group.len();
            for c in group {
                routes[c.donor as usize].push(Site { at: c.at, id });
            }
        }
    }
    for visits in &mut routes {
        visits.sort_unstable();
    }
    Ok(routes)
}

struct Calendar {
    left: Vec<i32>,
    right: Vec<i32>,
    taken: Vec<usize>,
    births: Vec<usize>,
}

fn calendar(lives: &[Life], tiers: &[usize], w: usize, time: usize) -> Result<Calendar, String> {
    let mut births = vec![];
    let mut dif = vec![0i32; time + 1];
    let mut before = vec![0usize; time + 1];
    for (v, &(a, b, _)) in lives.iter().enumerate() {
        if tiers[v] == 1 || tiers[v] == w {
            if a >= b || b > time {
                return Err("Invalid live carrier".into());
            }
            births.push(v);
            before[a + 1] += 1;
            dif[a] += 1;
            dif[b] -= 1;
        }
    }
    if births.windows(2).any(|p| lives[p[0]].0 > lives[p[1]].0) {
        return Err("Unsorted births".into());
    }
    let mut taken = Vec::with_capacity(time);
    let mut left = vec![-INF; time + 1];
    left[0] = 0;
    let mut right = vec![-INF; time + 1];
    right[time] = 0;
    let mut count = 0i32;
    for t in 0..time {
        count += dif[t];
        if count < 0 || count as usize > 2 * w {
            return Err("Impossible pooled volume".into());
        }
        taken.push(count as usize);
        before[t + 1] += before[t];
        if left[t] < 0 {
            continue;
        }
        if taken[t] < 2 * w {
            left[t + 1] = left[t + 1].max(left[t]);
        }
        for &v in &births[before[t]..before[t + 1]] {
            let (_, b, reads) = lives[v];
            left[b] = left[b].max(left[t] + reads as i32);
        }
    }
    for t in (0..time).rev() {
        if taken[t] < 2 * w {
            right[t] = right[t + 1];
        }
        for &v in &births[before[t]..before[t + 1]] {
            let (_, b, reads) = lives[v];
            if right[b] >= 0 {
                right[t] = right[t].max(right[b] + reads as i32);
            }
        }
    }
    if left[time] != right[0] || right[0] < 0 {
        return Err("Inconsistent pooled paths".into());
    }
    Ok(Calendar {
        left,
        right,
        taken,
        births,
    })
}

#[derive(Clone, Copy, Default, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Choice {
    site: u32,
    cheap_tag: u32,
    left: i32,
    right: i32,
    donor: u16,
    at: u16,
    cheap: u16,
}
fn choices(
    p: &Program,
    w: usize,
    d: usize,
    sites: &[Site],
    mut give: impl FnMut(Choice),
) -> Result<usize, String> {
    let tags = p.tags()?;
    let lives = p.lives();
    let time = p.ops.len() + 1;
    let cal = calendar(&lives, &p.tiers, w, time)?;
    let delta = (w - 1) as i32;
    let mut all = 0;
    let mut costs = vec![0i32; time + 1];
    let mut history = vec![0usize; lives.len()];
    let price = |v: usize| {
        if p.tiers[v] == 1 {
            w as i32
        } else {
            p.tiers[v] as i32
        }
    };
    for (i, op) in p.ops.iter().enumerate() {
        all += price(op.a);
        if op.code != Code::Copy {
            all += price(op.b);
        }
        costs[i + 1] = all;
    }
    for &v in &p.outputs {
        all += price(v);
    }
    let best = all - delta * cal.left[time];
    if best < 0 || best as usize > p.score() {
        return Err("Worse than known allocation".into());
    }
    let mut born = 0;
    let mut last = 0;
    let mut active = Vec::<usize>::with_capacity(2 * w);
    for &Site { at, id } in sites {
        let t = at as usize;
        for op in &p.ops[last..t] {
            history[op.a] += 1;
            if op.code != Code::Copy {
                history[op.b] += 1;
            }
        }
        last = t;
        active.retain(|&v| lives[v].1 > t);
        while born < cal.births.len() && lives[cal.births[born]].0 <= t {
            let v = cal.births[born];
            if lives[v].1 > t {
                active.push(v);
            }
            born += 1;
        }
        if active.len() != cal.taken[t] {
            return Err("Wrong count of live pooled values".into());
        }
        let mut send = |cheap, cheap_tag, a: i32, b: i32| {
            let left = if a < 0 { INF } else { costs[t] - delta * a };
            let right = if b < 0 {
                INF
            } else {
                all - costs[t] - delta * b
            };
            give(Choice {
                site: id,
                cheap_tag,
                donor: d as u16,
                at,
                cheap,
                left,
                right,
            });
        };
        if active.len() < 2 * w {
            send(NONE, 0, cal.left[t], cal.right[t + 1]);
        }
        for &v in &active {
            let (a, b, reads) = lives[v];
            let used = history[v];
            send(
                v as u16,
                tags[v],
                cal.left[a] + used as i32,
                cal.right[b] + (reads - used) as i32,
            );
        }
    }
    Ok(best as usize)
}

impl Counts {
    fn reduce(
        &mut self,
        mut bucket: Vec<Choice>,
        base: i32,
        mut network: Option<&mut Network>,
    ) -> Result<(), String> {
        self.offers += bucket.len();
        bucket.sort_unstable();
        for group in bucket.chunk_by(|x, y| x.site == y.site && x.cheap_tag == y.cheap_tag) {
            self.allocations += 1;
            let a = group[0];
            if group.len() == 1 {
                continue;
            }
            if let Some(net) = &mut network {
                net.add(group)?;
            }
            let b = *group.iter().min_by_key(|r| r.right).unwrap();
            self.common += 1;
            if a.left != group.last().unwrap().left {
                self.unequal += 1;
            }
            let cost = a.left + b.right;
            if cost < base {
                self.cheaper += 1;
            }
            if self.best.is_none_or(|(q, _, _)| cost < q) {
                self.best = Some((cost, a, b));
            }
        }
        Ok(())
    }
}

fn witness(
    db: &mut Archive,
    list: &[Donor],
    w: usize,
    cost: usize,
    route: &[Segment],
    submit: bool,
    start: Instant,
) -> Result<serde_json::Value, String> {
    let mut traces = Vec::new();
    let mut marks = HashMap::new();
    let mut parts = vec![];
    let mut sections = vec![];
    let mut ordering_unchanged = true;
    for &s in route {
        let key = &list[s.donor as usize].0;
        let mut t = Trace::new(key.to_owned(), Program::parse(&db.fetch(key)?)?, &mut marks)?;
        let left = s.left as usize;
        let right = if s.right == NONE {
            t.p.ops.len()
        } else {
            s.right as usize
        };
        if left > right || right > t.p.ops.len() {
            return Err("Invalid route cut".into());
        }
        let mut adjusted = HashMap::new();
        for (t0, cheap) in [(s.left, s.initial), (s.right, s.final_owner)] {
            if t0 == NONE || t0 == 0 {
                continue;
            }
            let old = t.live(t0 as usize);
            for &(_, z, v) in &old {
                if z == 1 || z == w {
                    let k = if v == cheap as usize { 1 } else { w };
                    if adjusted.insert(v, k).is_some_and(|x| x != k) {
                        return Err("Inconsistent persistent owner".into());
                    }
                    t.p.tiers[v] = k;
                }
            }
            let new = t.live(t0 as usize);
            ordering_unchanged &= old.iter().zip(new.iter()).all(|(x, y)| x.2 == y.2);
        }
        if left < right {
            parts.push((traces.len(), left, right));
            sections.push((key.clone(), left, right));
            traces.push(t);
        }
    }
    if traces.is_empty() {
        return Err("No witness sections".into());
    }
    let mut q = join(&traces, &parts)?;
    flow::pooled::assign(&mut q, 1, w, 0, 0)?;
    let actual = q.verify()?;
    if actual > cost {
        return Err("Could not realize predicted saving".into());
    }
    let ir = q.emit()?;
    let key = sha256(&ir);
    let owners = route
        .iter()
        .map(|s| [s.initial, s.final_owner])
        .collect::<Vec<_>>();
    if submit {
        let note=format!("Reallocate tiers 1 and {w} across shared states. Donor sites {sections:?}, cheap owners {owners:?}.");
        let receipt = if !ordering_unchanged {
            // Existing section replay orders duplicate labels by their
            // original tiers. Preserve the explicit permutation instead.
            db.submit(
                &ir,
                &sections[0].0,
                "rust_pool_switch",
                &note,
                start.elapsed().as_secs_f64(),
            )?
        } else {
            db.submit_bridge(
                &ir,
                &sections[0].0,
                &note,
                start.elapsed().as_secs_f64(),
                &sections,
            )?
        };
        if receipt.score != actual || receipt.sha != key {
            return Err("Wrong receipt".into());
        }
    } else if db.official(&ir)?["score"] != actual {
        return Err("Independent score disagrees".into());
    }
    Ok(
        json!({"score":actual,"sha":key,"sections":sections,"cheap":owners,"order":ordering_unchanged}),
    )
}

pub(super) fn main(db: &mut Archive, args: &[String]) -> Result<(), String> {
    let mut submit = false;
    let mut chain = false;
    let mut items = Vec::new();
    for x in args {
        if x == "--submit" {
            submit = true;
        } else if x == "--chain" {
            chain = true;
        } else {
            items.push(x.parse::<usize>().map_err(|e| e.to_string())?);
        }
    }
    let [score, band, through, limit, w] = items[..] else {
        return Err(
            "Use stitch pool SCORE BAND THROUGH LIMIT OTHER_TIER [--chain] [--submit]".into(),
        );
    };
    if !(1..=65536).contains(&limit)
        || !(2..=32).contains(&w)
        || score > 65535
        || band > 65535 - score
    {
        return Err("Invalid limits".into());
    }
    let start = Instant::now();
    let list = candidates(score, band, through, limit)?;
    let population = sha256(
        &list
            .iter()
            .map(|x| x.0.as_str())
            .collect::<Vec<_>>()
            .join("\n"),
    );
    let mut stats = Counts::default();
    let routes = compress(list.len(), index(&list, db, w, submit)?, &mut stats)?;
    let split = start.elapsed().as_secs_f64();
    let mut buckets = (0..PARTS).map(|_| Vec::<Choice>::new()).collect::<Vec<_>>();
    let mut singles = score;
    let mut winner = json!(null);
    for (d, ((key, charge), route)) in list.iter().zip(routes).enumerate() {
        if d % 1000 == 0 {
            eprintln!("Pricing {d}/{} donors", list.len());
            if submit {
                db.brief(
                    "rust_bridge",
                    "active",
                    &format!(
                        "Priced {d} of {} donors across {} shared cuts on tiers 1 and {w}.",
                        list.len(),
                        stats.shared_hits
                    ),
                    Some(key),
                )?;
            }
        }
        let mut p = Program::parse(&db.fetch(key)?)?;
        let best = choices(&p, w, d, &route, |c| {
            buckets[c.site as usize & (PARTS - 1)].push(c)
        })?;
        if best < *charge {
            stats.relaxed += 1;
        }
        if best < singles {
            flow::pooled::assign(&mut p, 1, w, 0, 0)?;
            let ir = p.emit()?;
            if p.verify()? != best {
                return Err("Single reassignment disagrees".into());
            }
            let digest = sha256(&ir);
            if submit {
                let r = db.submit(
                    &ir,
                    key,
                    "rust_pool_switch",
                    &format!("Reassign tiers 1 and {w} by an interval path."),
                    start.elapsed().as_secs_f64(),
                )?;
                if r.sha != digest || r.score != best {
                    return Err("Bad single receipt".into());
                }
            } else if db.official(&ir)?["score"] != best {
                return Err("Single check failed".into());
            }
            winner = json!({"sha":digest,"score":best,"parent":key});
            singles = best;
        }
    }
    let priced = start.elapsed().as_secs_f64();
    let mut net = chain.then(|| Network::new(list.len(), score));
    for bucket in buckets {
        stats.reduce(bucket, score as i32, net.as_mut())?;
    }
    let mut details = json!(null);
    if let Some(network) = net {
        let (report, best, route) = network.solve(db, &list, w, submit)?;
        if best > singles || stats.best.is_some_and(|r| r.0 < best as i32) {
            return Err("Missing a cheaper single-switch solution".into());
        }
        details = report;
        if best < singles {
            winner = witness(db, &list, w, best, &route, submit, start)?;
        }
    } else if let Some((cost, a, b)) = stats.best {
        if cost < singles as i32 {
            winner = witness(
                db,
                &list,
                w,
                cost as usize,
                &[Segment::first(a), Segment::last(b)],
                submit,
                start,
            )?;
        }
    }
    let best = winner["score"].as_u64().unwrap_or(score as u64);
    if submit {
        db.brief("rust_bridge","complete",&format!("Compared {} shared allocations across {} programs with tiers 1 and {w} pooled. Best {best}.",stats.common,list.len()),None)?;
    }
    println!(
        "{}",
        json!({"score":score,"band":band,"through":through,"limit":limit,"tier":w,
        "digest":population,"programs":list.len(),"boundaries":stats.boundaries,"repeated":stats.shared,
        "shared_hits":stats.shared_hits,"choices":stats.offers,"allocations":stats.allocations,
        "common":stats.common,"different_prefix":stats.unequal,"cheaper":stats.cheaper,"singles":stats.relaxed,
        "single_best":singles,"chain":details,"combined":stats.best.map(|v|v.0),"winner":winner,"index_seconds":split,
        "price_seconds":priced-split,"seconds":start.elapsed().as_secs_f64()})
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn idle_arcs_stop_when_expensive_slots_fill() {
        let lives = [(0, 4, 1), (0, 3, 11), (0, 1, 1), (0, 1, 1), (1, 5, 8)];
        let costs = calendar(&lives, &[1, 2, 2, 2, 2], 2, 5).unwrap();
        assert_eq!(costs.left[5], 11);
        assert!(costs.left[2] >= 0);
        let full = calendar(&[(0, 3, 1); 4], &[1, 2, 2, 2], 2, 3).unwrap();
        assert_eq!(full.left[3], 1);
        assert!(full.left[1] < 0 && full.right[2] < 0);
    }
    #[test]
    fn every_cut_matches_two_tier_flow() {
        let original = Program::parse(include_str!("../../../../seeds/best_62036.ir")).unwrap();
        let sites = (0..=original.ops.len())
            .map(|i| Site {
                at: i as u16,
                id: i as u32,
            })
            .collect::<Vec<_>>();
        let mut p = original;
        for w in [2, 3, 4, 8, 15, 25] {
            let mut minima = vec![INF; sites.len()];
            let before = p.score() as i32;
            let cost = choices(&p, w, 0, &sites, |c| {
                let s = &mut minima[c.at as usize];
                *s = (*s).min(c.left + c.right);
                if c.cheap == NONE || p.tiers[c.cheap as usize] != 1 {
                    return;
                }
                assert!(c.left + c.right <= before);
            })
            .unwrap();
            flow::pooled::assign(&mut p, 1, w, 0, 0).unwrap();
            assert_eq!(cost, p.score());
            assert!(minima.iter().all(|&x| x == cost as i32));
        }
    }
}
