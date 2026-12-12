//! Reassign a consecutive set of reads of one matrix entry. A previously
//! retired alias can be reused or made the source of a fresh copy. A
//! resulting overdraw is provisional until the affected arithmetic has
//! been rescheduled and the full physical output verified.
mod plans;
mod shift;
mod view;
use crate::{
    apply,
    routes::{displace, unlock},
    Config, Stats, Trace, N, NIL, T,
};
use serde_json::{json, Value};
use sutro16::{Code, Op, Program};
pub const MERGE: usize = 1;
pub const PREFIX: usize = 2;
pub const SUFFIX: usize = 4;
pub const SEGMENT: usize = 8;
pub const RELAY: usize = 16;
pub const TRANSFER: usize = 32;
pub const EARLY: usize = 64;
/// Keep only repairs requiring at least two arms at the selected width.
pub const SEPARATED: usize = 128;
/// Suppress the unshifted alternative for matched comparisons.
pub const SHIFT_ONLY: usize = 256;
/// Choose the coverage and endpoints of the repairs adaptively.
pub const ADAPTIVE: usize = 512;

#[derive(Clone, Copy, Debug)]
pub struct Options {
    pub width: usize,
    pub mask: usize,
    pub first: usize,
    pub last: usize,
    pub gap: usize,
    pub length: usize,
    pub cap: usize,
    pub slack: i32,
    pub steps: usize,
    pub reassign: usize,
    pub delta: usize,
    pub cfg: Config,
}
impl Default for Options {
    fn default() -> Self {
        Self {
            width: 5,
            mask: 15,
            first: 1,
            last: 4,
            gap: 3,
            length: 32,
            cap: 6,
            slack: 0,
            steps: 1,
            reassign: 0,
            delta: 2,
            cfg: Config::default(),
        }
    }
}
#[derive(Default, Debug)]
pub struct Counts {
    pub aliases: usize,
    pub proposed: usize,
    pub priced: usize,
    pub plausible: usize,
    pub tried: usize,
    pub alternatives: usize,
    pub solves: usize,
    pub hits: [usize; 4],
    pub work: Stats,
}
impl Counts {
    pub fn json(&self) -> Value {
        json!({"aliases":self.aliases,"plans":self.proposed,"priced":self.priced,"plausible":self.plausible,"tried":self.tried,"alternatives":self.alternatives,"solves":self.solves,"hits":self.hits,
            "expanded":self.work.expanded,"generated":self.work.generated,"limited_layers":self.work.limited,"completed":self.work.completed})
    }
}
#[derive(Debug)]
struct Plan {
    old: usize,
    v: usize,
    start: usize,
    stop: usize,
    stage: usize,
    at: usize,
    gain: i32,
    pressure: usize,
    erased: Vec<usize>,
    key: u64,
}
pub struct ResultProgram {
    pub program: Program,
    pub details: Value,
    pub gain: i32,
    key: u64,
}
impl ResultProgram {
    fn priority(&self) -> (i32, u64) {
        (self.gain, self.key)
    }
}
impl Plan {
    fn provisional(&self, t: &Trace<'_>) -> Result<Program, String> {
        let p = t.p;
        let mut map = vec![NIL; p.tiers.len()];
        for (i, u) in map[..N].iter_mut().enumerate() {
            *u = i
        }
        let mut q = Program {
            tiers: Vec::with_capacity(p.tiers.len() + 1),
            ops: Vec::with_capacity(p.ops.len() + 1),
            outputs: vec![],
        };
        q.tiers.extend_from_slice(&p.tiers[..N]);
        let mut readers = t.reads[self.old][self.start..self.stop].iter().peekable();
        let mut new = NIL;
        for (i, &mut_op) in p.ops.iter().enumerate() {
            if i == self.at {
                new = map[self.v];
                if self.stage != 0 {
                    q.ops.push(Op {
                        code: Code::Copy,
                        a: new,
                        b: new,
                    });
                    new = q.tiers.len();
                    q.tiers.push(self.stage);
                }
            }
            if self.erased.contains(&(i + N)) {
                continue;
            }
            let edit = readers.next_if_eq(&&i).is_some();
            let bind = |v| if edit && v == self.old { new } else { map[v] };
            let mut op = mut_op;
            op.a = bind(op.a);
            op.b = bind(op.b);
            if op.a == NIL || op.b == NIL {
                return Err("missing rerouted operand".into());
            }
            map[i + N] = q.tiers.len();
            q.ops.push(op);
            q.tiers.push(p.tiers[i + N])
        }
        q.outputs = p.outputs.iter().map(|&id| map[id]).collect();
        if readers.next().is_some() || q.score() as i32 + self.gain != p.score() as i32 {
            return Err("rerouted price mismatch".into());
        }
        Ok(q)
    }
    fn attempt<'p>(
        &self,
        t: &Trace<'p>,
        scratch: &mut view::Buffer<'p>,
        shifts: &shift::Index,
        c: Options,
        n: &mut Counts,
    ) -> Result<Option<ResultProgram>, String> {
        if self.gain + c.cfg.extra + c.slack < 0 {
            return Ok(None);
        }
        n.tried += 1;
        let mut temp = view::View::new(t, self, scratch);
        if c.mask & SHIFT_ONLY == 0 {
            if let Some(h) = self.solve(t, &mut temp, c, None, n)? {
                return Ok(Some(h));
            }
        }
        for choice in shifts.choices(t, self, temp.events(), c) {
            n.alternatives += 1;
            let mut temp = view::View::new(t, self, scratch);
            temp.shift(choice);
            if let Some(h) = self.solve(t, &mut temp, c, Some(choice), n)? {
                return Ok(Some(h));
            }
        }
        Ok(None)
    }
    fn solve(
        &self,
        t: &Trace<'_>,
        temp: &mut view::View<'_, '_>,
        c: Options,
        choice: Option<shift::Shift>,
        n: &mut Counts,
    ) -> Result<Option<ResultProgram>, String> {
        let Some(bad) = temp.excess(c) else {
            return Ok(None);
        };
        let saved = self.gain + choice.map_or(0, |v| v.saved);
        let extra = c.cfg.extra + saved;
        let change = choice.map(|v| (temp.id(v.id), v.z));
        let build = || -> Result<Program, String> {
            let mut q = self.provisional(t)?;
            if let Some((id, z)) = change {
                q.tiers[id] = z
            }
            debug_assert_eq!(q.score() as i32 + saved, t.p.score() as i32);
            Ok(q)
        };
        let mut repair = Value::Null;
        let (program, arms) = if bad.is_empty() {
            if extra < 0 || c.mask & SEPARATED != 0 {
                return Ok(None);
            }
            let q = build()?;
            if Program::parse(&q.emit()?)?.verify()? != q.score() {
                return Err("rerouted physical score mismatch".into());
            }
            (q, 0)
        } else {
            let settings = unlock::Options {
                width: c.width,
                steps: c.steps,
                mask: if c.mask & ADAPTIVE != 0 {
                    displace::ADAPTIVE
                } else {
                    0
                },
                cfg: Config { extra, ..c.cfg },
                ..Default::default()
            };
            let mut counts = displace::Counts::default();
            let hit = displace::reschedule(t, temp, bad, settings, self.key, &mut counts)?;
            n.work.add(counts.work);
            n.solves += counts.solves;
            let Some(h) = hit else { return Ok(None) };
            if c.mask & SEPARATED != 0 && h.edits.len() < 2 {
                return Ok(None);
            }
            let q = build()?;
            let child = apply(&q, h.edits.iter().collect())?;
            repair = h.details;
            (child, h.edits.len())
        };
        let gain = t.p.score() as i32 - program.score() as i32;
        if gain + c.cfg.extra < 0 {
            return Err("infeasible reroute budget".into());
        }
        if gain == 0 && program == *t.p {
            return Ok(None);
        }
        n.hits[arms.min(3)] += 1;
        let mut details = json!({"source":self.old,"via":self.v,"reads":t.reads[self.old][self.start..self.stop].to_vec(),"erased":self.erased,"copy_tier":self.stage,"before":self.at,
            "old_gain":saved,"gain":gain,"repair":repair});
        if let Some(v) = choice {
            details["shift"] = json!([v.id, t.p.tiers[v.id], v.z, v.saved])
        }
        Ok(Some(ResultProgram {
            program,
            details,
            gain,
            key: self.key,
        }))
    }
}
pub fn sweep(
    t: &Trace<'_>,
    c: Options,
    filter: Option<usize>,
    skip: usize,
    limit: usize,
    jobs: usize,
) -> Result<(Option<ResultProgram>, Counts), String> {
    if c.first == 0
        || c.first > c.last
        || c.last >= T
        || !(1..=32).contains(&c.width)
        || c.cap == 0
        || c.steps == 0
        || !(0..=32).contains(&c.slack)
        || c.mask & 15 == 0
        || c.mask & SHIFT_ONLY != 0 && c.reassign == 0
    {
        return Err("invalid reroute settings".into());
    }
    let mut counts = Counts::default();
    let shifts = shift::Index::new(t, c);
    let plans = plans::collect(t, c, filter, &mut counts)
        .into_iter()
        .skip(skip)
        .take(limit)
        .collect::<Vec<_>>();
    let run = |offset: usize| -> Result<_, String> {
        let mut best: Option<ResultProgram> = None;
        let mut n = Counts::default();
        let mut scratch = view::Buffer::new(t)?;
        for p in plans.iter().skip(offset).step_by(jobs.max(1)) {
            if let Some(h) = p.attempt(t, &mut scratch, &shifts, c, &mut n)? {
                if best.as_ref().is_none_or(|b| b.priority() < h.priority()) {
                    best = Some(h)
                }
            }
        }
        Ok((best, n))
    };
    let mut best: Option<ResultProgram> = None;
    let mut add = |(q, n): (Option<ResultProgram>, Counts)| {
        if q.as_ref().map(ResultProgram::priority) > best.as_ref().map(ResultProgram::priority) {
            best = q
        }
        counts.tried += n.tried;
        counts.alternatives += n.alternatives;
        counts.solves += n.solves;
        counts.work.add(n.work);
        for k in 0..4 {
            counts.hits[k] += n.hits[k]
        }
    };
    if jobs <= 1 {
        add(run(0)?)
    } else {
        std::thread::scope(|s| {
            let workers = (0..jobs)
                .map(|k| s.spawn(move || run(k)))
                .collect::<Vec<_>>();
            for entry in workers {
                add(entry.join().unwrap()?)
            }
            Ok::<_, String>(())
        })?;
    }
    Ok((best, counts))
}
