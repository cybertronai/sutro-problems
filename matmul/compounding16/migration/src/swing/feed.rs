//! An earlier multiplication can read a later capture when the
//! neighboring order changes. Redirect a use between two aliases before
//! the scheduling pass, retaining both aliases and all exterior users.
use super::{Motion, Settings, Trace, N};
use sutro16::{Code, Op};
use sutro_copy_search::Mt;

#[derive(Clone, Copy, Debug)]
pub(super) struct Feed {
    pub at: usize,
    pub old: usize,
    pub new: usize,
}
impl Feed {
    pub fn edit(&self, i: usize, op: &mut Op) {
        if i != self.at {
            return;
        }
        if op.a == self.old {
            op.a = self.new
        } else {
            debug_assert_eq!(op.b, self.old);
            op.b = self.new
        }
    }
    pub fn count(&self, v: usize, n: usize) -> usize {
        n + usize::from(v == self.new) - usize::from(v == self.old)
    }
}
pub(super) fn expand(t: &Trace<'_>, m: Motion, s: &Settings, rng: &mut Mt) -> Vec<Motion> {
    let mut out = vec![m];
    if m.stage || s.feed == 0 || s.pin == 0 || m.excise.is_some() || m.route.is_some() {
        return out;
    }
    let Some((lo, hi)) = m.region(t.p, s.margin) else {
        return out;
    };
    let mut choices = vec![];
    for i in lo..hi {
        let op = t.p.ops[i];
        if op.code != Code::Mul {
            continue;
        }
        for old in [op.a, op.b] {
            if t.life[old].2 < 2 {
                continue;
            }
            // If this read is moved away, the old alias must still
            // have demand here or later. Thus its entry load is fixed.
            if t.life[old].1 <= hi
                && !(lo..hi).any(|j| {
                    let q = t.p.ops[j];
                    j != i && (q.a == old || q.b == old)
                })
            {
                continue;
            }
            for &new in &t.aliases[(t.tags[old] & 511) as usize] {
                if new == old || t.life[new].0 > hi || t.life[new].1 <= lo {
                    continue;
                }
                let diff = t.p.tiers[new] as i32 - t.p.tiers[old] as i32;
                if diff > 3 || new < N && diff > 1 {
                    continue;
                }
                let value = diff * 24 + i.abs_diff(m.at) as i32 + rng.below(28) as i32;
                choices.push((value, Feed { at: i, old, new }));
            }
        }
    }
    choices.sort_by_key(|x| x.0);
    out.extend(choices.into_iter().take(s.feed).map(|(_, edit)| Motion {
        feed: Some(edit),
        ..m
    }));
    out
}
