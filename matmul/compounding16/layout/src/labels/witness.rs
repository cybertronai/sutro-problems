//! Replace the SAT model's integer inventory counts by actual operands.
//! Prefer a surviving original definition when several are interchangeable.
use super::formula::{yes, Lit};
use super::partition::Bins;
use super::{Model, N, NONE, TIERS};
use sutro16::{Code, Program};
/// A dropped copy has no consumers. An additional surviving copy can
/// become dead after all readers have chosen their cheapest active alias.
fn prune(p: &Program) -> Program {
    let mut used = vec![false; p.tiers.len()];
    for &v in &p.outputs {
        used[v] = true
    }
    for (i, op) in p.ops.iter().enumerate().rev() {
        if used[i + N] {
            used[op.a] = true;
            if op.code != Code::Copy {
                used[op.b] = true
            }
        } else {
            assert_eq!(op.code, Code::Copy)
        }
    }
    let mut map = (0..p.tiers.len()).collect::<Vec<_>>();
    let mut q = Program {
        tiers: p.tiers[..N].to_vec(),
        ops: vec![],
        outputs: vec![],
    };
    for (i, op) in p.ops.iter().enumerate() {
        if !used[i + N] {
            continue;
        }
        map[i + N] = q.tiers.len();
        q.tiers.push(p.tiers[i + N]);
        q.ops.push(sutro16::Op {
            code: op.code,
            a: map[op.a],
            b: map[op.b],
        });
    }
    q.outputs = p.outputs.iter().map(|&v| map[v]).collect();
    q
}
impl Model<'_> {
    pub(super) fn emit(&self, truth: &[bool]) -> Result<(Program, serde_json::Value), String> {
        let p = self.p;
        let lives = p.lives();
        let mut q = p.clone();
        let y = |id: usize, v: &[Lit]| -> usize {
            v.iter()
                .position(|&x| yes(truth, x))
                .and_then(|j| self.bins.list(id).get(j).copied())
                .unwrap_or(NONE)
        };
        let bins = &self.bins;
        let names = &self.names;
        // A slot stores a (logical label, original definition) pair.
        // Initial input names can move, so map translates original
        // definition numbers to their new raw coordinates.
        let mut slots = vec![vec![]; bins.members.len() * TIERS];
        let mut map = (0..p.tiers.len()).collect::<Vec<_>>();
        let (
            mut moves,
            mut copies,
            mut initial,
            mut redirects,
            mut rets,
            mut terms,
            mut wins,
            mut loss,
            mut drops,
        ) = (0, 0, 0, 0, 0, 0, 0, 0, 0);
        for (i, &id) in names.iter().enumerate() {
            if self.vars[i].is_empty() {
                continue;
            }
            let c = y(id, &self.vars[i]);
            let z = p.tiers[i];
            let input = id < N;
            if i < N {
                map[i] = c;
                q.tiers[c] = z;
                initial += usize::from(c != i);
            } else {
                let mut op = p.ops[i - N];
                moves += usize::from(op.code == Code::Mul && id != c);
                if input {
                    if c == NONE {
                        drops += 1
                    } else {
                        copies += usize::from(id != c)
                    }
                }
                let mut access = |x: usize| {
                    let name = Bins::point(names[x], 2);
                    if !bins.selected(name) {
                        return x;
                    }
                    let z = p.tiers[x];
                    let g = bins.class[name];
                    if name < N {
                        let all = &mut slots[g * TIERS..g * TIERS + TIERS];
                        // A blank copy is disconnected. Keep a placeholder
                        // reference until prune() reindexes the live graph.
                        let target = if c == NONE {
                            wins += z;
                            x
                        } else {
                            let desired = Bins::point(c, name / 256);
                            let (t, (_, v)) = all
                                .iter()
                                .enumerate()
                                .flat_map(|(t, bag)| bag.iter().map(move |&a| (t, a)))
                                .filter(|(_, (j, _))| *j == desired)
                                .min_by_key(|&(t, (_, v))| (t, v != x, v))
                                .unwrap();
                            wins += z.saturating_sub(t);
                            loss += t.saturating_sub(z);
                            redirects += usize::from(v != x);
                            map[v]
                        };
                        if lives[x].1 == i - N + 1 {
                            let d = y(name, &self.retire[x]);
                            let bag = &mut all[z];
                            if d != NONE {
                                let pos = bag
                                    .iter()
                                    .enumerate()
                                    .filter(|(_, (j, _))| *j == d)
                                    .min_by_key(|(_, (_, v))| (*v != x, *v))
                                    .unwrap()
                                    .0;
                                let (_, id) = bag.swap_remove(pos);
                                rets += usize::from(id != x);
                            }
                        }
                        target
                    } else {
                        let bag = &mut slots[g * TIERS + z];
                        let pos = bag
                            .iter()
                            .enumerate()
                            .filter(|(_, (j, _))| *j == c)
                            .min_by_key(|(_, (_, v))| (*v != x, *v))
                            .unwrap()
                            .0;
                        let (_, id) = bag.swap_remove(pos);
                        terms += usize::from(id != x);
                        id
                    }
                };
                op.a = access(op.a);
                op.b = if op.code == Code::Copy {
                    op.a
                } else {
                    access(op.b)
                };
                q.ops[i - N] = op;
            }
            let out = Bins::point(id, 2);
            if c != NONE && bins.selected(out) {
                slots[bins.class[out] * TIERS + z].push((Bins::point(c, 2), i))
            }
        }
        for (d, &v) in p.outputs.iter().enumerate() {
            if !bins.selected(N + d) {
                continue;
            }
            let g = bins.class[N + d];
            let (c, id) = slots[g * TIERS + p.tiers[v]].pop().unwrap();
            q.outputs[c - N] = id;
        }
        assert!(slots.iter().all(|s| s.is_empty()));
        let q = prune(&q);
        let score = q.verify()?;
        q.addresses()?;
        assert!(score + wins <= p.score() + loss);
        let sha = sutro16::sha256(&q.emit()?);
        let diff = changes(p, &q);
        let report = serde_json::json!({"diff":diff,"score":score,"moved":moves,"copies":copies,"initial":initial,"reads":redirects,"expiry":rets,"terms":terms,"wins":wins,"cost":loss,"dropped":drops,"removed":p.ops.len()-q.ops.len(),"sha":sha});
        Ok((q, report))
    }
}

/// Compare the sets of multiplication ranks sharing each input or
/// output. A pure renaming leaves all three sets of groups unchanged.
fn changes(p: &Program, q: &Program) -> [usize; 3] {
    let old = groups(p);
    let new = groups(q);
    std::array::from_fn(|i| {
        new[i]
            .iter()
            .filter(|r| old[i].binary_search(*r).is_err())
            .count()
    })
}
fn groups(p: &Program) -> [Vec<Vec<usize>>; 3] {
    let mut ans = [vec![vec![]; 256], vec![vec![]; 256], vec![vec![]; 256]];
    let tags = p.tags().unwrap();
    let mut i = 0;
    for (n, op) in p.ops.iter().enumerate() {
        if op.code == Code::Mul {
            let t = tags[N + n];
            let k = t.trailing_zeros() as usize;
            let id = (t >> 16) as usize;
            ans[0][id / 16 * 16 + k].push(i);
            ans[1][k * 16 + id % 16].push(i);
            ans[2][id].push(i);
            i += 1;
        }
    }
    for rows in &mut ans {
        rows.sort_unstable()
    }
    ans
}
