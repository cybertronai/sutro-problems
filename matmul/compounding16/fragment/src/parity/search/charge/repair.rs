//! Carry capacity violations from a line exchange into the order DP.
//! Internal copies of a selected pair of tiers are stripped. The
//! overdrawn cuts and selected newly shared operands define disjoint
//! reorderable bands. The DP chooses a feasible order and carrier path
//! for the whole graph. No overfull schedule is emitted.
use super::{mix, Contact};
use crate::parity::{marginal::frontier::forks::order, Plan, ResultProgram};
use crate::{Trace, N, T};
use serde_json::json;
use sutro16::Code;
mod balance;
mod lend;
use crate::parity::marginal::frontier::forks::triple::loans;
pub use balance::Balance;
pub use lend::Lending;

#[derive(Clone, Copy, Debug)]
pub struct Settings {
    /// Minimum unpriced gain among the proposed line exchanges.
    pub gain: i32,
    /// Maximum displacement in either direction.
    pub displacement: usize,
    /// Number of instructions to include on each side of a violation.
    pub radius: usize,
    /// Additional projected links whose endpoints may move.
    pub contacts: usize,
    /// Optional fixed pool of cheap storage tiers.
    pub pair: Option<[usize; 2]>,
    /// Number of ranked tier pairs to try for each graph.
    pub tries: usize,
    /// Bit 1 enables interchangeable terms, bit 2 alias reads,
    /// bit 4 input bridges and bit 8 a movement tie preference.
    pub mode: usize,
    /// Also expose displaced lifetimes on a third tier when width > 0.
    pub lend: Lending,
    /// Compose more line exchanges before restoring capacity.
    pub balance: Balance,
}
impl Default for Settings {
    fn default() -> Self {
        Self {
            gain: 1,
            displacement: 4,
            radius: 12,
            contacts: 2,
            pair: None,
            tries: 1,
            mode: 3,
            lend: Default::default(),
            balance: Default::default(),
        }
    }
}
const PAIRS: [[usize; 2]; 6] = [[1, 2], [1, 3], [2, 3], [1, 4], [1, 5], [2, 4]];
impl Settings {
    pub(super) fn check(self) -> Result<(), String> {
        if self.displacement > 31
            || self.radius > 128
            || self.tries == 0
            || self.tries > 6
            || self.mode > 15
            || !self.lend.check()
            || self.balance.depth > 12
            || self.balance.mask > 15
            || self.balance.lines > 360
            || self.balance.lines == 0 && self.balance.depth > 0
            || self.lend.width > 0 && self.pair.is_some_and(|p| p != [1, 2])
            || self.pair.is_some_and(|p| !PAIRS.contains(&p))
        {
            return Err("unsupported overdraw settings".into());
        }
        Ok(())
    }
    fn pairs(self, t: &Trace<'_>, p: &Plan) -> Vec<[usize; 2]> {
        if let Some(pair) = self.pair {
            return vec![pair];
        }
        let mut scores = [0usize; T];
        for &(l, r, at) in &p.bad {
            scores[at] += r - l
        }
        let mut pairs = PAIRS;
        pairs.sort_by_key(|&[a, b]| {
            let mobile = scores[a] + scores[b];
            let slack = p
                .bad
                .iter()
                .map(|&(l, r, _)| t.free[l..r].iter().filter(|v| v[a] + v[b] >= 0).count())
                .sum::<usize>();
            let noise = mix(p.key ^ (a * 32 + b) as u64);
            std::cmp::Reverse((mobile, slack, noise))
        });
        pairs[..self.tries].to_vec()
    }
}
#[derive(Default, Debug)]
pub struct Counts {
    pub proposed: usize,
    pub solves: usize,
    pub possible: usize,
    pub affordable: usize,
    pub states: usize,
    pub visits: usize,
    pub overdraw: usize,
    pub side_lines: usize,
    pub side_candidates: usize,
    pub side_steps: usize,
    pub released: usize,
    pub relocated: usize,
    pub composed: usize,
}

fn index(tag: u32) -> usize {
    (tag as usize >> 16) * 16 + tag.trailing_zeros() as usize
}
fn bands(
    t: &Trace<'_>,
    p: &Plan,
    c: Settings,
    contacts: &[Contact],
    tiers: &[usize],
) -> Vec<[usize; 2]> {
    let mut at = 0usize;
    let mut clock = vec![0; t.p.ops.len() + 1];
    for (i, op) in t.p.ops.iter().enumerate() {
        if op.code != Code::Copy
            || !tiers.contains(&t.p.tiers[op.a])
            || !tiers.contains(&t.p.tiers[i + N])
        {
            at += 1;
        }
        clock[i + 1] = at;
    }
    let mut points = vec![];
    for &(l, r, _) in &p.bad {
        points.push([
            clock[l].saturating_sub(c.radius),
            (clock[r] + c.radius).min(at),
        ])
    }
    for q in contacts.iter().take(c.contacts) {
        let [a, b] = q.pair;
        points.push([
            clock[t.mul[a].at].saturating_sub(c.radius),
            (clock[t.mul[b].at + 1] + c.radius).min(at),
        ])
    }
    points.sort_unstable();
    let mut groups = Vec::<[usize; 2]>::new();
    for [l, r] in points {
        match groups.last_mut() {
            Some(last) if last[1] >= l => last[1] = last[1].max(r),
            _ => groups.push([l, r]),
        }
    }
    groups
}

pub(super) fn recover(
    t: &Trace<'_>,
    p: &Plan,
    opts: crate::parity::Options,
    c: Settings,
    ceiling: usize,
    contacts: &mut Vec<Contact>,
    n: &mut Counts,
) -> Result<Option<ResultProgram>, String> {
    n.proposed += 1;
    let mut raw = t.p.clone();
    for &s in &p.switches {
        s.change(&mut raw)
    }
    let combined;
    let base = p;
    let (p, log) = if c.balance.depth > 0 {
        let Some(batch) = balance::stage(t, p, &mut raw, opts, c.balance, contacts, n)? else {
            return Ok(None);
        };
        combined = batch;
        (&combined.meta, &combined.log[..])
    } else {
        (p, &[][..])
    };
    let view = Trace::build(&raw, false)?;
    let over = view
        .free
        .iter()
        .flat_map(|u| u.iter())
        .filter(|&&k| k < 0)
        .count();
    n.overdraw += over;
    if over == 0 && log.is_empty() || t.p.score() as i32 - raw.score() as i32 != p.gain {
        return Err("inconsistent capacity proposal".into());
    }
    let mut best = None;
    let pairs = if c.lend.width == 0 {
        c.pairs(&view, p)
            .into_iter()
            .map(|q| (q, 0))
            .collect::<Vec<_>>()
    } else {
        c.lend
            .priorities(&view, p, c.tries)
            .into_iter()
            .map(|z| ([1, 2], z))
            .collect()
    };
    for (pair, donor) in pairs {
        let opts = order::Options {
            lead: c.displacement,
            lag: c.displacement,
            seed: p.key,
            ..Default::default()
        };
        let policy = order::Flexibility {
            local_terms: c.mode & 1 != 0,
            alias_reads: c.mode & 2 != 0,
            bridges: c.mode & 4 != 0,
            tie_mask: if c.mode & 8 != 0 { 257 } else { 0 },
            ..Default::default()
        };
        n.solves += 1;
        let (found, intervals, lifted) = if donor == 0 {
            let intervals = bands(&view, p, c, contacts, &pair);
            (
                order::restore_capacity(&view, pair, opts, policy, &intervals)?,
                intervals,
                0,
            )
        } else {
            let (q, label, lifted) = c.lend.prepare(&view, p, donor)?;
            let staged = Trace::build(&q, false)?;
            let intervals = bands(&staged, p, c, contacts, &[1, 2, label]);
            (
                loans::restore_capacity(
                    &staged,
                    [label, donor, c.lend.width],
                    opts,
                    policy,
                    &intervals,
                )?,
                intervals,
                lifted,
            )
        };
        let Some(out) = found else {
            continue;
        };
        n.possible += 1;
        n.states += out.counts.orders;
        n.visits += out.counts.visits;
        let score = out.assignment.program.verify()?;
        if score > ceiling
            || best
                .as_ref()
                .is_some_and(|v: &ResultProgram| v.program.score() <= score)
        {
            continue;
        }
        let gain = t.p.score() as i32 - score as i32;
        let details = json!({"pair":p.id,"gain":gain,"initial":p.gain,"changed":p.changed,"donor":donor,"lifted":lifted,
            "overdraw":p.bad,"pool":pair,"bands":intervals,"order":out.counts.json(),
            "extensions":log,"root_overdraw":base.bad,
            "switches":base.switches.iter().map(|s|(s.x,s.y,s.cut,s.reverse,s.gain)).collect::<Vec<_>>()});
        best = Some(ResultProgram {
            program: out.assignment.program,
            key: p.key,
            gain,
            details,
        });
        if gain > 0 {
            break;
        }
    }
    if let Some(q) = &best {
        n.affordable += 1;
        let restored = Trace::new(&q.program)?;
        let mut ranks = [0usize; 4096];
        for (i, prod) in restored.mul.iter().enumerate() {
            ranks[index(restored.tags[prod.at + N])] = i;
        }
        for link in contacts {
            link.pair = link
                .pair
                .map(|r| ranks[index(view.tags[view.mul[r].at + N])]);
            link.pair.sort_unstable();
        }
    }
    Ok(best)
}
