//! Distinct execution requests for a raw input when several of its
//! multiplication events can move. Only mandatory reads move. Delete
//! any optional copy after the final use, which can never be useful.
use crate::forest::Group;
pub type Binding = (usize, usize);
/// The paired list of bindings and shifted group is one total replacement.
/// Every binding refers to a private time and port, in original read order.
pub fn shifted(
    g: &Group,
    extra: &[Vec<usize>],
    limit: usize,
) -> Result<Vec<(Vec<Binding>, Group)>, String> {
    if !(1..=16).contains(&limit) {
        return Err("invalid number of moved raw reads".into());
    }
    let indices: Vec<_> = g
        .events
        .iter()
        .enumerate()
        .filter_map(|(j, e)| (!e.copy && !extra[e.time].is_empty()).then_some(j))
        .collect();
    if indices.is_empty() {
        return Ok(vec![]);
    }
    // Reject oversized domains as a whole. A truncated enumeration could
    // silently certify the wrong optimization problem.
    let mut counts = [0usize; 17];
    counts[0] = 1;
    for &j in &indices {
        for i in (1..=limit).rev() {
            counts[i] = counts[i]
                .saturating_add(counts[i - 1].saturating_mul(extra[g.events[j].time].len()));
        }
    }
    let count = counts[1..].iter().fold(0usize, |x, &y| x.saturating_add(y));
    if count > 8192 {
        return Err(format!(
            "{} request patterns for input {} exceeds 8192",
            count, g.root
        ));
    }
    let mut result = Vec::with_capacity(count);
    fn visit(
        g: &Group,
        extra: &[Vec<usize>],
        left: usize,
        candidates: &[usize],
        path: &mut Vec<(usize, usize)>,
        out: &mut Vec<(Vec<Binding>, Group)>,
    ) {
        for (i, &j) in candidates.iter().enumerate() {
            for &time in &extra[g.events[j].time] {
                path.push((j, time));
                let mut next = g.clone();
                let mut bindings = Vec::with_capacity(path.len());
                for &(event, t) in path.iter() {
                    let e = &mut next.events[event];
                    e.time = t;
                    bindings.push((t, e.port));
                }
                next.events.sort_unstable_by_key(|e| e.time);
                while next.events.last().unwrap().copy {
                    next.events.pop();
                }
                out.push((bindings, next));
                if left > 1 {
                    visit(g, extra, left - 1, &candidates[i + 1..], path, out);
                }
                path.pop();
            }
        }
    }
    visit(g, extra, limit, &indices, &mut vec![], &mut result);
    assert_eq!(result.len(), count);
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::forest::Event;
    #[test]
    fn read_subsets() {
        let g = Group {
            root: 44,
            members: vec![44, 520],
            events: [3, 7, 9, 13]
                .into_iter()
                .map(|time| Event {
                    time,
                    copy: time == 9,
                    port: 1,
                    input: 44,
                })
                .collect(),
        };
        let mut extra = vec![vec![]; 20];
        extra[3] = vec![2, 4];
        extra[7] = vec![10, 11, 12];
        extra[13] = vec![8];
        let single = shifted(&g, &extra, 1).unwrap();
        assert_eq!(single.len(), 6);
        assert!(single[5].1.events.iter().all(|e| !e.copy));
        let pair = shifted(&g, &extra, 2).unwrap();
        assert_eq!(pair.len(), 6 + 2 * 3 + 2 + 3);
        let all = shifted(&g, &extra, 3).unwrap();
        assert_eq!(all.len(), 3 * 4 * 2 - 1);
        for (ports, group) in &all {
            assert_eq!(group.events.iter().filter(|e| !e.copy).count(), 3);
            assert!(group.events.windows(2).all(|p| p[0].time < p[1].time));
            assert!(!group.events.last().unwrap().copy);
            assert!(ports
                .iter()
                .all(|&(t, b)| b == 1 && group.events.iter().any(|e| e.time == t)));
        }
        assert!(shifted(&g, &extra, 0).is_err());
        extra[13] = vec![0; 700];
        assert!(shifted(&g, &extra, 3).is_err());
    }
}
