//! Gather balanced old and new reads for each k transposition. An
//! anchor changes a whole raw branch at once. A direct site instead
//! swaps both raw operands of two products computing the same output.
use super::{Code, Demand, Port, Study, N};
use std::collections::BTreeMap;

struct Line {
    line: usize,
    mask: u16,
    moves: Vec<Demand>,
}
fn pair(study: &Study<'_, '_>, edits: &mut Vec<Demand>, a: Port, b: Port, anchor: bool) -> bool {
    for (old, new) in [(a, b), (b, a)] {
        let d = Demand {
            old,
            new,
            limit: if anchor { N + old.at } else { usize::MAX },
        };
        if !study.cat.possible(d) {
            return false;
        }
        edits.push(d);
    }
    true
}
fn gather(
    study: &mut Study<'_, '_>,
    lines: &[Line],
    left: usize,
    seen: u16,
    common: u16,
    key: &mut Vec<usize>,
    edits: &mut Vec<Demand>,
) -> Result<(), String> {
    if left == 0 {
        return study.study(&mut edits.clone(), key);
    }
    if lines.len() < left {
        return Ok(());
    }
    for (i, g) in lines[..=lines.len() - left].iter().enumerate() {
        if seen >> g.line & 1 != 0
            || common & g.mask == 0
            || study.c.align_shape == 1 && seen != 0 && common != g.mask
        {
            continue;
        }
        key.extend([g.line, g.mask as usize]);
        let base = edits.len();
        edits.extend_from_slice(&g.moves);
        gather(
            study,
            &lines[i + 1..],
            left - 1,
            seen | 1 << g.line,
            common & g.mask,
            key,
            edits,
        )?;
        edits.truncate(base);
        key.truncate(key.len() - 2);
    }
    Ok(())
}
fn distance(study: &Study<'_, '_>, a: usize, b: usize) -> bool {
    study.c.align_span == 0 || study.t.rank[a].abs_diff(study.t.rank[b]) <= study.c.align_span
}
pub(super) fn branches(study: &mut Study<'_, '_>) -> Result<(), String> {
    let mut groups = BTreeMap::<(usize, usize, usize), Vec<Line>>::new();
    for ((axis, line, mask), g) in super::super::sites(study.t, study.c) {
        for (i, x) in g.iter().enumerate() {
            for y in &g[i + 1..] {
                let mut moves = vec![];
                if x.ports.iter().zip(&y.ports).all(|(&a, &b)| {
                    distance(study, a.at, b.at) && pair(study, &mut moves, a, b, a.at == x.at)
                }) {
                    groups
                        .entry((axis, x.k.min(y.k), x.k.max(y.k)))
                        .or_default()
                        .push(Line { line, mask, moves });
                }
            }
        }
    }
    for ((axis, k, l), g) in groups {
        if g.len() >= study.c.align_lines {
            study.reset();
            gather(
                study,
                &g,
                study.c.align_lines,
                0,
                u16::MAX,
                &mut vec![axis, k, l],
                &mut vec![],
            )?;
        }
    }
    Ok(())
}
type Products = [[usize; 16]; 256];
pub(super) fn direct(study: &mut Study<'_, '_>) -> Result<(), String> {
    let mut products: Products = [[usize::MAX; 16]; 256];
    let t = study.t;
    let c = study.c;
    for (at, o) in t.p.ops.iter().enumerate() {
        if o.code == Code::Mul && (c.low..c.high).contains(&t.rank[at]) {
            let tag = t.tags[N + at];
            products[(tag >> 16) as usize][tag.trailing_zeros() as usize] = at;
        }
    }
    let operand = |at| -> [Port; 2] {
        let o: sutro16::Op = t.p.ops[at];
        let (a, b) = if t.tags[o.a] < t.tags[o.b] {
            (o.a, o.b)
        } else {
            (o.b, o.a)
        };
        [Port { at, src: a }, Port { at, src: b }]
    };
    for k in 0..16 {
        for l in k + 1..16 {
            let usable = products
                .iter()
                .map(|pos| {
                    let a = pos[k];
                    let b = pos[l];
                    if a == usize::MAX || b == usize::MAX || !distance(study, a, b) {
                        return None;
                    }
                    let mut moves = vec![];
                    operand(a)
                        .into_iter()
                        .zip(operand(b))
                        .all(|(x, y)| pair(study, &mut moves, x, y, false))
                        .then_some(moves)
                })
                .collect::<Vec<_>>();
            study.reset();
            for axis in 1..=2 {
                // A 2 by 2 rectangle is identical on both axes.
                if c.axis & axis == 0
                    || c.axis == 3
                        && axis == 2
                        && (c.align_shape == 3 && c.align_lines == 2
                            || c.align_shape == 2 && c.align_lines == 1)
                {
                    continue;
                }
                let index = |i: usize, j: usize| if axis == 1 { 16 * i + j } else { 16 * j + i };
                for i in 0..16 {
                    let other = if c.align_shape == 3 {
                        i + 1..16
                    } else {
                        i..i + 1
                    };
                    for h in other {
                        let mask = (1 << i) | (1 << h);
                        let mut g = vec![];
                        for j in 0..16 {
                            let Some(first) = &usable[index(i, j)] else {
                                continue;
                            };
                            let mut moves = first.to_vec();
                            if h != i {
                                let Some(extra) = &usable[index(h, j)] else {
                                    continue;
                                };
                                moves.extend_from_slice(extra);
                            }
                            g.push(Line {
                                line: j,
                                mask,
                                moves,
                            });
                        }
                        gather(
                            study,
                            &g,
                            c.align_lines,
                            0,
                            u16::MAX,
                            &mut vec![axis, k, l],
                            &mut vec![],
                        )?;
                    }
                }
            }
        }
    }
    Ok(())
}
