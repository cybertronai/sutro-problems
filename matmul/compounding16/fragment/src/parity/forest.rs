//! Two live partial sums for an output are disjoint. A second output
//! may have exactly the same aggregate inner-index mask split across
//! two different branches. Exchange the two branches atomically. Their
//! later reductions remain disjoint, even with a crossed correspondence.
use super::{switches::Labels, Bits, Options, Switch};
use crate::Trace;

#[derive(Clone, Copy)]
struct Group {
    pair: [usize; 2],
    terms: u16,
    start: usize,
    end: usize,
}
fn groups(t: &Trace<'_>, values: &[usize]) -> Vec<Group> {
    let mut out = vec![];
    for (j, &v) in values.iter().enumerate() {
        let (s, e, _) = t.live[v];
        for &u in values[..j].iter().rev() {
            let (a, b, _) = t.live[u];
            if a >= e || s >= b {
                continue;
            }
            let x = t.tags[u] as u16;
            let y = t.tags[v] as u16;
            debug_assert_eq!(x & y, 0);
            out.push(Group {
                pair: [u, v],
                terms: x | y,
                start: s.max(a),
                end: b.min(e),
            });
        }
    }
    out
}
impl Labels {
    pub(super) fn forests(&self, t: &Trace<'_>, c: Options, id: usize) -> Vec<[Switch; 2]> {
        let mut out = vec![];
        if c.mask & (super::FOREST | super::FOREST_ONLY) == 0 || id >= 512 {
            return out;
        }
        let i = id / 16 % 16;
        let j = id % 16;
        for m in 0..16 {
            let dot = |u| if id < 256 { u * 16 + m } else { m * 16 + u };
            let left = groups(t, &self.sums[dot(i)]);
            let right = groups(t, &self.sums[dot(j)]);
            for a in &left {
                for b in &right {
                    let cut = a.start.max(b.start);
                    if cut >= a.end.min(b.end) || a.terms != b.terms {
                        continue;
                    }
                    for mut pair in [b.pair, [b.pair[1], b.pair[0]]] {
                        // Homologous masks already have ordinary single
                        // switches. Keep only the new correspondences.
                        if t.tags[a.pair[0]] as u16 == t.tags[pair[0]] as u16 {
                            continue;
                        }
                        let mut choices = |x: usize| {
                            let y = pair[0];
                            pair.swap(0, 1);
                            let mut v = vec![];
                            let bits = Bits::output(m, t.tags[x] as u16);
                            let s = Switch {
                                x,
                                y,
                                cut,
                                forest: true,
                                bits,
                                ..Default::default()
                            };
                            s.prices(t, c, &mut v);
                            v
                        };
                        let first = choices(a.pair[0]);
                        let second = choices(a.pair[1]);
                        for &u in &first {
                            for &v in &second {
                                out.push([u, v])
                            }
                        }
                    }
                }
            }
        }
        out
    }
}
