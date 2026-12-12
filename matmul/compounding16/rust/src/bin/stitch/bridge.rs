//! Cross over when the values agree but exact tiers differ. A block
//! of contiguous tiers acts as a single interval resource at the seam.
//! Within each block, both parents have the same number of live values.
//! Every gap of the joined program therefore fits the sum of capacities.
//! A sweep ordered by birth can always assign a feasible individual tier,
//! after which exact two-tier flow improves the resulting coloring.
use super::{join_groups, mix, Archive, HashMap, Instant, Program, Section, Trace};
use serde_json::json;
use sutro16::flow;

#[derive(Clone, Copy, Debug)]
pub(super) struct Group {
    width: usize,
    offset: usize,
    credit: usize,
}
impl Group {
    pub(super) const EXACT: Self = Self {
        width: 1,
        offset: 0,
        credit: 0,
    };
    #[inline]
    pub(super) fn start(self, z: usize) -> usize {
        if z <= self.offset {
            1
        } else {
            z - (z - self.offset - 1) % self.width
        }
    }
    fn end(self, z: usize) -> usize {
        if z <= self.offset {
            self.offset
        } else {
            self.start(z) + self.width - 1
        }
    }
    pub(super) fn charge(self, z: usize, tag: u32, reads: usize) -> i32 {
        let raw = tag >> 31 != 0;
        match self.credit {
            1 => z as i32,
            2 if !raw => z as i32,
            3 if raw => z as i32,
            4 => (z * reads.clamp(1, 2)) as i32,
            _ => 0,
        }
    }
}

/// Preserve each donor's initial tier where it fits. If it is full, the
/// same block has a spare slot because its live count was preserved.
/// Prefer the closest available tier to limit perturbations to later births.
fn color(p: &mut Program, g: Group) -> Result<usize, String> {
    let lives = p.lives();
    let mut ends = vec![vec![]; p.ops.len() + 2];
    let last = g.end(*p.tiers.iter().max().ok_or("no tiers")?);
    let mut avail = (0..=last)
        .map(|k| (2 * k).saturating_sub(1))
        .collect::<Vec<_>>();
    let mut prev = usize::MAX;
    let mut changed = 0;
    for (v, &(a, b, w)) in lives.iter().enumerate() {
        if w == 0 || b <= a {
            return Err(format!("unused value {v} at join"));
        }
        if prev != a {
            for &k in &ends[a] {
                avail[k] += 1usize;
            }
            prev = a;
        }
        let z = p.tiers[v];
        let k = if avail[z] > 0 {
            z
        } else {
            changed += 1;
            (g.start(z)..=g.end(z))
                .filter(|&k| avail[k] > 0)
                .min_by_key(|&k| k.abs_diff(z))
                .ok_or_else(|| format!("uncolorable group {} at gap {a}", g.start(z)))?
        };
        p.tiers[v] = k;
        avail[k] -= 1;
        ends[b].push(k);
    }
    Ok(changed)
}

/// Use at most `limit` handoffs. The input state and the terminal reads
/// stay attached to their own donors. Read charges at each internal cut
/// include a provisional credit for still-live values. This is a ranking
/// estimate only and is never used as an archive score.
fn capped(
    traces: &[Trace],
    n: usize,
    toll: i32,
    limit: usize,
) -> Result<(i32, Vec<Section>, usize), String> {
    const NIL: usize = usize::MAX;
    let mut dp = vec![(i32::MAX, NIL); n];
    let mut chain: Vec<(Section, usize)> = Vec::with_capacity(n);
    let mut passes = 0;
    let (mut value, mut head) = (i32::MAX, NIL);
    for pass in 0..=limit {
        let mut next = dp.clone();
        let mut changed = false;
        for (k, t) in traces.iter().enumerate() {
            let (mut d, mut left, mut prev) = (0, 0, NIL);
            for (j, &fee) in t.fees.iter().enumerate() {
                d += fee as i32;
                let i = j + 1;
                if i == t.fees.len() {
                    break;
                }
                let v = t.ids[i];
                let sample = d + t.potential[i];
                if pass < limit && sample < next[v].0 {
                    next[v] = (sample, chain.len());
                    chain.push(((k, left, i), prev));
                    changed = true;
                }
                if dp[v].0 < sample - toll {
                    left = i;
                    d = dp[v].0 + toll - t.potential[i];
                    prev = dp[v].1;
                }
            }
            d += t.terminal as i32;
            if d < value {
                value = d;
                head = chain.len();
                chain.push(((k, left, t.fees.len()), prev));
            }
        }
        passes += 1;
        if !changed {
            break;
        }
        dp = next;
    }
    let mut sections = vec![];
    while head != NIL {
        let (part, prev) = chain[head];
        sections.push(part);
        head = prev;
    }
    if sections.is_empty() || sections.len() > limit + 1 {
        return Err("invalid section plan".into());
    }
    sections.reverse();
    Ok((value, sections, passes))
}

pub(super) fn main(db: &mut Archive, args: &[String]) -> Result<(), String> {
    let (
        mut n,
        mut rounds,
        mut width,
        mut offset,
        mut credit,
        mut seed,
        mut toll,
        mut band,
        mut span,
    ) = (
        90usize, 1usize, None, None, None, 21556u64, None, 2usize, 1usize,
    );
    let (mut submit, mut parents, mut limit) = (false, vec![], None);
    let mut args = args.iter();
    while let Some(k) = args.next() {
        macro_rules! read {
            () => {
                args.next()
                    .ok_or("missing value")?
                    .parse()
                    .map_err(|_| format!("invalid {k}"))?
            };
        }
        match k.as_str() {
            "--n" => n = read!(),
            "--cuts" => limit = Some(read!()),
            "--rounds" => rounds = read!(),
            "--width" => width = Some(read!()),
            "--credit" => credit = Some(read!()),
            "--toll" => toll = Some(read!()),
            "--offset" => offset = Some(read!()),
            "--seed" => seed = read!(),
            "--band" => band = read!(),
            "--span" => span = read!(),
            "--submit" => submit = true,
            "--parent" => parents.push(db.identify(args.next().ok_or("missing donor")?)?),
            _ => return Err(format!("unknown option {k}")),
        }
    }
    if !(2..=1000).contains(&n)
        || rounds == 0
        || span > 24
        || span == 0
        || band > 65535
        || limit.is_some_and(|x| !(1..=24).contains(&x))
        || parents.len() > n
        || width.is_some_and(|x| !(1..=24).contains(&x))
        || credit.is_some_and(|x| x > 4)
        || toll.is_some_and(|x| !(0..=50).contains(&x))
    {
        return Err("invalid batch bounds".into());
    }
    if submit {
        db.brief("rust_bridge","active",&format!("Compare live values across groups of tiers in {rounds} batches. Reassign storage along the chosen path."),None)?;
    }
    let start = Instant::now();
    let mut best = usize::MAX;
    let mut stitched = 0;
    let mut wins = 0;
    for round in 0..rounds {
        let clock = Instant::now();
        let state = seed.wrapping_add(round as u64);
        let mut bits = mix(state);
        let mut draw = |size: usize| {
            bits = mix(bits);
            bits as usize % size
        };
        let w = width.unwrap_or_else(|| [2, 2, 3, 3, 4, 5, 7, 9, 12, 24][draw(10)]);
        let g = Group {
            width: w,
            offset: offset.unwrap_or_else(|| draw(w)),
            credit: credit.unwrap_or_else(|| [0, 1, 1, 1, 2, 4][draw(6)]),
        };
        if g.offset >= w {
            return Err("offset must be smaller than width".into());
        }
        let penalty = toll.unwrap_or_else(|| [0, 0, 0, 1, 1, 2][draw(6)]);
        let mut keys = parents.clone();
        if keys.len() < n {
            let mut candidates = db.leaders(n * 10)?;
            let floor = candidates[0].1;
            candidates.retain(|(k, z)| *z <= floor + band && !keys.contains(k));
            let keep = if candidates.len() > 1 && draw(2) > 0 {
                1
            } else {
                0
            };
            for j in (keep + 1..candidates.len()).rev() {
                let k = keep + draw(j - keep + 1);
                candidates.swap(j, k);
            }
            keys.extend(candidates.into_iter().map(|p| p.0).take(n - keys.len()));
        }
        let mut vertices = HashMap::with_capacity(keys.len() * 3200);
        let mut traces = Vec::new();
        for key in &keys {
            let mut t = Trace::grouped(
                key.clone(),
                Program::parse(&db.fetch(key)?)?,
                &mut vertices,
                g,
            )?;
            t.potential[t.p.ops.len()] = t.terminal as i32;
            traces.push(t);
        }
        let base = traces
            .iter()
            .map(|t| t.p.score())
            .min()
            .ok_or("no donors")?;
        let cuts = limit.unwrap_or_else(|| 1 + draw(5));
        let (guess, parts, passes) = capped(&traces, vertices.len(), penalty, cuts)?;
        let mut data = json!({"seed":state,"cuts":cuts,"width":w,"offset":g.offset,"credit":g.credit,"toll":penalty,"span":span,"n":keys.len(),
            "before":base,"estimate":guess,"passes":passes,"states":vertices.len(),"parts":parts.len()});
        let mut score = base;
        if parts.len() > 1 {
            stitched += 1;
            let mut p = join_groups(&traces, &parts, g)?;
            let changes = color(&mut p, g)?;
            let initial = p.score();
            p.addresses()?;
            let stats = flow::improve(&mut p, 1, 60, span)?;
            score = p.verify()?;
            let ir = p.emit()?;
            let elapsed = clock.elapsed().as_secs_f64();
            let sections = parts
                .iter()
                .map(|&(i, l, r)| (keys[i].clone(), l, r))
                .collect::<Vec<_>>();
            let mut freq = vec![0; keys.len()];
            for &(i, l, r) in &parts {
                freq[i] += r - l
            }
            let k = freq.iter().enumerate().max_by_key(|(_, m)| *m).unwrap().0;
            let donors = freq.iter().filter(|&&m| m != 0).count();
            let note=format!("Recombine {} sections from {donors} donors across groups of {w} tiers. Redirect {changes} births and cancel {} improving cycles. Seed {state}.",parts.len(),stats.cycles);
            if submit {
                let r = db.submit_bridge(&ir, &keys[k], &note, elapsed, &sections)?;
                data["status"] = json!(r.status);
                data["seq"] = json!(r.seq);
                data["verify"] = json!(r.verify_s);
            } else if db.official(&ir)?["score"] != score {
                return Err("score mismatch".into());
            }
            data["child"] = json!(sutro16::sha256(&ir));
            data["donors"] = json!(donors);
            data["cycles"] = json!(stats.cycles);
            data["before_flow"] = json!(initial);
            data["changed"] = json!(changes);
            if score < base {
                wins += 1;
            }
        }
        best = best.min(score);
        data["score"] = json!(score);
        data["elapsed"] = json!(clock.elapsed().as_secs_f64());
        println!("{data}");
    }
    if submit {
        db.brief("rust_bridge","complete",&format!("{stitched} of {rounds} batches produced multi-section paths. {wins} beat the best donor. Lowest cost {best} in {:.1} seconds.",start.elapsed().as_secs_f64()),None)?;
    }
    Ok(())
}
