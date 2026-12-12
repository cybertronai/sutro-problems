//! Dynamic programming over inventories between product fragments.
//! Each cut may change the tier of live values, carry a new input copy,
//! drop an old one or replace one copy by another. Transitions between
//! inventories replan both input traffic and the arithmetic schedule.
use crate::{apply, solve, Config, Fragment, Patch, Stats, Trace, NIL, T};
use serde_json::{json, Value};
use sutro16::Program;

#[derive(Clone, Copy)]
pub struct Options {
    pub width: usize,
    pub offset: usize,
    pub mask: usize,
    pub cap: usize,
    pub max_gap: usize,
    pub states: usize,
    pub slack: i32,
    pub ties: bool,
    pub cfg: Config,
}
#[derive(Default, Debug)]
pub struct Counts {
    pub regions: usize,
    pub cuts: usize,
    pub states: usize,
    pub transitions: usize,
    pub tried: usize,
    pub legal: usize,
    pub updates: usize,
    pub paths: usize,
    pub staged: usize,
    pub dropped: usize,
    pub swaps: usize,
    pub work: Stats,
}
impl Counts {
    pub fn json(&self) -> Value {
        json!({"regions":self.regions,"cuts":self.cuts,"states":self.states,"transitions":self.transitions,
           "tried":self.tried,"legal":self.legal,"updates":self.updates,"paths":self.paths,
           "staged":self.staged,"dropped":self.dropped,"swaps":self.swaps,
           "expanded":self.work.expanded,"generated":self.work.generated,
           "limited_layers":self.work.limited,"completed":self.work.completed})
    }
}
#[derive(Clone, Copy, Debug)]
struct Alias {
    src: usize,
    value: usize,
    tier: usize,
    // Source has no outside demand beyond the next fragment.
    expired: bool,
}
impl Alias {
    fn contains(&self, id: usize) -> bool {
        self.src == id || self.value == id
    }
}
#[derive(Clone, Default, Debug)]
struct Inventory {
    moved: Vec<(usize, usize)>,
    add: Vec<Alias>,
    drop: Vec<Alias>,
}
impl Inventory {
    fn touches(&self, id: usize) -> bool {
        id != NIL
            && (self.add.iter().chain(&self.drop).any(|x| x.contains(id))
                || self.moved.iter().any(|&(v, _)| v == id))
    }
    fn z(&self, t: &Trace<'_>, v: usize) -> u8 {
        self.moved
            .iter()
            .find(|(u, _)| *u == v)
            .map(|p| p.1)
            .unwrap_or(t.p.tiers[v]) as u8
    }
    fn apply_free(&self, t: &Trace<'_>, free: &mut [i8; T]) {
        for &(v, z) in &self.moved {
            free[t.p.tiers[v]] += 1;
            free[z] -= 1
        }
        for a in &self.add {
            if a.expired {
                free[t.p.tiers[a.src]] += 1
            }
            free[a.tier] -= 1
        }
        for a in &self.drop {
            if a.expired {
                free[t.p.tiers[a.src]] -= 1
            }
            free[a.tier] += 1
        }
    }
    fn json(&self) -> Value {
        json!({"prices":self.moved,"add":self.add.iter().map(|a|(a.src,a.tier,a.expired)).collect::<Vec<_>>(),
           "drop":self.drop.iter().map(|a|(a.src,a.value,a.expired)).collect::<Vec<_>>()})
    }
}
fn menus(t: &Trace<'_>, l: &Fragment, r: &Fragment, c: Options, s: &mut Counts) -> Vec<Inventory> {
    debug_assert_eq!(l.hi, r.lo);
    s.cuts += 1;
    let mut list = vec![Inventory::default()];
    let mut active = vec![];
    if c.mask & 3 != 0 {
        for (i, &(a, b, _)) in t.live.iter().enumerate() {
            if a <= l.hi
                && l.hi < b
                && t.p.tiers[i] <= c.cap
                && (c.mask & 64 != 0 || a > l.lo && b <= r.hi)
            {
                active.push(i);
            }
        }
        active.sort_by_key(|&v| t.live[v].1 - t.live[v].0);
        for (i, &v) in active.iter().enumerate() {
            let z = t.p.tiers[v];
            if c.mask & 1 != 0 {
                for w in 1..=c.cap {
                    if z != w && z.abs_diff(w) <= c.max_gap && r.free[w] > 0 {
                        list.push(Inventory {
                            moved: vec![(v, w)],
                            ..Inventory::default()
                        })
                    }
                }
            }
            if c.mask & 2 != 0 {
                for &u in &active[..i] {
                    let w = t.p.tiers[u];
                    if z != w && z.abs_diff(w) <= c.max_gap {
                        list.push(Inventory {
                            moved: vec![(v, w), (u, z)],
                            ..Inventory::default()
                        })
                    }
                }
            }
        }
    }
    if c.mask & (28 | 256) != 0 {
        let mut drops = vec![];
        let mut adds = vec![];
        for x in &l.raw {
            if x.secondary != NIL {
                continue;
            }
            if x.exit != NIL {
                let Some(y) = r.raw.iter().find(|y| y.origin == x.exit) else {
                    continue;
                };
                if y.fixed != 0 || t.live[x.origin].1 > l.hi && t.live[x.origin].1 <= r.hi {
                    continue;
                }
                drops.push(Alias {
                    src: x.origin,
                    value: x.exit,
                    tier: t.p.tiers[x.exit],
                    expired: x.fixed == 0,
                });
            } else if x.fixed >= 2 {
                let Some(y) = r.raw.iter().find(|y| y.origin == x.origin) else {
                    continue;
                };
                for z in 1..(x.fixed as usize).min(3) {
                    adds.push(Alias {
                        src: x.origin,
                        value: t.p.tiers.len() + x.origin,
                        tier: z,
                        expired: y.fixed == 0,
                    });
                }
            }
        }
        let max = if c.mask & 32 != 0 { list.len() } else { 1 };
        for i in 0..max {
            let base = list[i].clone();
            let mut include = |add: &[Alias], drop: &[Alias]| {
                if add
                    .iter()
                    .chain(drop.iter())
                    .any(|a| base.touches(a.src) || base.touches(a.value))
                {
                    return;
                }
                let candidate = Inventory {
                    moved: base.moved.clone(),
                    add: add.to_vec(),
                    drop: drop.to_vec(),
                };
                let mut free = r.free;
                candidate.apply_free(t, &mut free);
                if free.iter().all(|&v| v >= 0) {
                    list.push(candidate)
                }
            };
            if c.mask & 4 != 0 {
                for &a in &adds {
                    include(&[a], &[])
                }
            }
            if c.mask & 8 != 0 {
                for &d in &drops {
                    include(&[], &[d])
                }
            }
            if c.mask & 16 != 0 {
                for &d in &drops {
                    for &a in &adds {
                        include(&[a], &[d])
                    }
                }
            }
            if c.mask & 256 != 0 {
                // Carry two aliases at once, optionally retiring the
                // previous pair. A row is the natural unit of reuse.
                let mut replace = |add: &[Alias]| {
                    include(add, &[]);
                    for (j, &d) in drops.iter().enumerate() {
                        include(add, &[d]);
                        for &e in &drops[..j] {
                            include(add, &[d, e])
                        }
                    }
                };
                for (j, &a) in adds.iter().enumerate() {
                    for &b in &adds[..j] {
                        if b.src == a.src || b.tier == a.tier {
                            continue;
                        }
                        if c.mask & 512 == 0 && t.tags[b.src] >> 4 != t.tags[a.src] >> 4 {
                            continue;
                        }
                        replace(&[a, b]);
                    }
                }
            }
        }
    }
    if list.len() > c.states {
        // Keep the baseline and a reproducible sample of the rest.
        let mut seed = c.cfg.seed ^ (l.hi as u64);
        for i in 1..c.states {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            let j = i + (seed as usize >> 16) % (list.len() - i);
            list.swap(i, j)
        }
        list.truncate(c.states);
    }
    s.states += list.len();
    s.staged += list.iter().filter(|v| !v.add.is_empty()).count();
    s.dropped += list.iter().filter(|v| !v.drop.is_empty()).count();
    s.swaps += list.iter().filter(|v| v.moved.len() == 2).count();
    list
}
fn switch(t: &Trace<'_>, f: &Fragment, left: &Inventory, right: &Inventory) -> Option<Fragment> {
    for &(v, z) in &left.moved {
        if t.live[v].1 > f.hi && right.z(t, v) as usize != z {
            return None;
        }
    }
    for &(v, z) in &right.moved {
        if t.live[v].0 <= f.lo && left.z(t, v) as usize != z {
            return None;
        }
    }
    for a in left.add.iter().chain(left.drop.iter()) {
        if right.touches(a.src) || right.touches(a.value) {
            return None;
        }
    }
    for a in right.add.iter().chain(right.drop.iter()) {
        if left.touches(a.src) || left.touches(a.value) {
            return None;
        }
    }
    let mut tmp = f.clone();
    left.apply_free(t, &mut tmp.free);
    for g in &mut tmp.groups {
        g.inputs.sort_by_key(|&v| left.z(t, v));
        for (j, &id) in g.inputs.iter().enumerate() {
            tmp.initial.parts[g.start + j] = left.z(t, id);
        }
        let z = right.z(t, g.end);
        tmp.base += z as i32 - g.tier as i32;
        g.tier = z;
    }
    for (i, x) in tmp.raw.iter_mut().enumerate() {
        let old = x.origin;
        let mut mobile = tmp.initial.mobile[i];
        if !left.touches(old)
            && !right.touches(old)
            && !right.touches(x.exit)
            && !right.touches(x.secondary)
        {
            continue;
        }
        if mobile != 0 {
            mobile = left.z(t, old)
        } else {
            x.fixed = left.z(t, old)
        }
        if x.exit != NIL {
            x.out = right.z(t, x.exit)
        }
        if x.secondary != NIL {
            x.second = right.z(t, x.secondary)
        }
        if let Some(a) = left.add.iter().find(|a| a.src == old) {
            x.origin = a.value;
            mobile = a.tier as u8;
            x.fixed = 0;
        }
        if let Some(a) = left.drop.iter().find(|a| a.value == old) {
            x.origin = a.src;
            let z = t.p.tiers[a.src] as u8;
            mobile = if a.expired { z } else { 0 };
            x.fixed = if a.expired { 0 } else { z };
        }
        if let Some(a) = right.add.iter().find(|a| a.src == old) {
            if x.exit != NIL {
                return None;
            }
            x.exit = a.value;
            x.out = a.tier as u8;
            if a.expired {
                mobile = t.p.tiers[a.src] as u8;
                x.fixed = 0
            }
        }
        if let Some(a) = right.drop.iter().find(|a| a.src == old) {
            if x.exit != a.value {
                return None;
            }
            x.exit = NIL;
            x.out = 0;
            if a.expired {
                mobile = 0;
                x.fixed = t.p.tiers[a.src] as u8
            }
        }
        if x.second != 0 && x.second < x.out {
            std::mem::swap(&mut x.exit, &mut x.secondary);
            std::mem::swap(&mut x.out, &mut x.second);
        }
        tmp.initial.mobile[i] = mobile;
        tmp.base -= x.minimum;
        tmp.base += x.prepare(mobile);
    }
    Some(tmp)
}

/// Place cuts between product runs. A gap without an admissible
/// extraction forces the unchanged inventory on both adjacent sides.
fn partition(t: &Trace<'_>, c: Options) -> Vec<Fragment> {
    let mut rows: Vec<Fragment> = vec![];
    let mut breaks = vec![];
    if c.mask & 1024 == 0 {
        breaks.extend((c.offset..=t.mul.len()).step_by(c.width))
    } else {
        // Inner indices need not be consecutive after permutation.
        // Cut on a new column or on the third distinct contracted index.
        let mut start = 0;
        let mut ks = 0u32;
        for (i, p) in t.mul.iter().enumerate() {
            let k = t.tags[p.at + crate::N] & 0xffff;
            if i == 0
                || p.col != t.mul[start].col
                || (ks | k).count_ones() > 2
                || i - start >= c.width
            {
                breaks.push((i + c.offset).min(t.mul.len()));
                start = i;
                ks = 0;
            }
            ks |= k;
        }
        breaks.push(t.mul.len())
    }
    for w in breaks.windows(2) {
        if !crate::walk::enabled(c.cfg, w[0]) {
            continue;
        }
        let Some(mut f) = t.extract(w[0], w[1]) else {
            continue;
        };
        if let Some(prev) = rows.last_mut() {
            if f.lo < prev.hi {
                let mut revised = None;
                for stop in (f.lo..=prev.hi).rev() {
                    if let Some(left) = t.slice(prev.lo, stop) {
                        if let Some(right) = t.slice(stop, f.hi) {
                            revised = Some((left, right));
                            break;
                        }
                    }
                }
                let Some((l, r)) = revised else { continue };
                *prev = l;
                f = r;
            }
        }
        rows.push(f);
    }
    rows
}
#[derive(Clone, Copy)]
struct Path {
    gain: i32,
    rank: usize,
    prev: usize,
}
struct Link {
    patch: Patch,
    prev: usize,
    end: Inventory,
}
fn chain(
    t: &Trace<'_>,
    rows: &[Fragment],
    c: Options,
    s: &mut Counts,
) -> Result<Vec<Link>, String> {
    let mut prev = vec![Inventory::default()];
    let mut dist = vec![Some(Path {
        gain: 0,
        rank: 0,
        prev: NIL,
    })];
    let mut links = vec![];
    for (i, f) in rows.iter().enumerate() {
        let entries = if i + 1 < rows.len() {
            menus(t, f, &rows[i + 1], c, s)
        } else {
            vec![Inventory::default()]
        };
        let mut next = vec![None; entries.len()];
        next[0] = dist[0];
        let base = dist[0].unwrap().gain;
        for (k, q) in entries.iter().enumerate() {
            for (j, p) in prev.iter().enumerate() {
                if j == 0 && k == 0 && c.mask & 128 == 0 {
                    continue;
                }
                let Some(old) = dist[j] else { continue };
                s.transitions += 1;
                let Some(alt) = switch(t, f, p, q) else {
                    continue;
                };
                let rank = old.rank + 1 + q.moved.len() + 3 * (q.add.len() + q.drop.len());
                let min = next[k].map_or(base - c.slack, |v| {
                    v.gain + i32::from(!c.ties || v.rank >= rank)
                });
                let extra = old.gain - min;
                if alt.base > alt.bill + extra {
                    continue;
                }
                s.tried += 1;
                let (patch, work) = solve(&alt, Config { extra, ..c.cfg })?;
                s.work.add(work);
                let Some(patch) = patch else { continue };
                s.legal += 1;
                let gain = old.gain + patch.gain;
                if gain < min {
                    return Err("incorrect transition charge".into());
                }
                next[k] = Some(Path {
                    gain,
                    rank,
                    prev: links.len(),
                });
                links.push(Some(Link {
                    patch,
                    prev: old.prev,
                    end: q.clone(),
                }));
                s.updates += 1;
            }
        }
        prev = entries;
        dist = next;
    }
    let last = dist[0].unwrap();
    let mut path = vec![];
    if last.gain > 0 || c.ties {
        let mut v = last.prev;
        while v != NIL {
            let entry = links[v].take().unwrap();
            v = entry.prev;
            path.push(entry)
        }
        path.reverse();
    }
    Ok(path)
}
pub fn search(t: &Trace<'_>, c: Options) -> Result<(Option<(Program, Value)>, Counts), String> {
    measure(t, c, None)
}
pub(crate) fn measure(
    t: &Trace<'_>,
    c: Options,
    direct: Option<&mut Vec<(Value, Program)>>,
) -> Result<(Option<(Program, Value)>, Counts), String> {
    if c.width == 0 || c.states == 0 || c.cap >= T {
        return Err("bad seam settings".into());
    }
    let rows = partition(t, c);
    let mut stats = Counts {
        regions: rows.len(),
        ..Counts::default()
    };
    let mut edits = vec![];
    let mut start = 0;
    for i in 0..rows.len() {
        if i + 1 < rows.len() && rows[i].hi == rows[i + 1].lo {
            continue;
        }
        if i > start || c.mask & 128 != 0 {
            let path = chain(t, &rows[start..=i], c, &mut stats)?;
            if !path.is_empty() {
                stats.paths += 1;
                edits.extend(path)
            }
        }
        start = i + 1;
    }
    if edits.is_empty() {
        return Ok((None, stats));
    }
    // A return to the original inventory is an independent cut.
    // Isolate profitable stretches while preserving every intermediate
    // cost and change of assignment inside each stretch.
    if let Some(parts) = direct {
        for group in edits.split_inclusive(|l| {
            l.end.moved.is_empty() && l.end.add.is_empty() && l.end.drop.is_empty()
        }) {
            let gain: i32 = group.iter().map(|e| e.patch.gain).sum();
            if gain <= 0 {
                continue;
            }
            let edit = json!({"windows":group.iter().map(|v|(v.patch.lo,v.patch.hi)).collect::<Vec<_>>(),
                "gains":group.iter().map(|v|v.patch.gain).collect::<Vec<_>>(),
                "inventory":group.iter().map(|v|v.end.json()).collect::<Vec<_>>(),
                "repriced":group.iter().flat_map(|v|v.end.moved.iter()).map(|&(id,_)|crate::isolate::describe(t,id)).collect::<Vec<_>>(),
                "gain":gain});
            parts.push(crate::isolate::check(
                t,
                group.iter().map(|v| &v.patch).collect(),
                c.cfg,
                c.width,
                c.mask,
                edit,
            )?);
        }
    }
    let p = apply(t.p, edits.iter().map(|w| &w.patch).collect())?;
    let detail = json!({"windows":edits.iter().map(|v|(v.patch.lo,v.patch.hi,v.patch.gain,v.end.json())).collect::<Vec<_>>(),
         "gain":t.p.score()as i32-p.score()as i32});
    Ok((Some((p, detail)), stats))
}
