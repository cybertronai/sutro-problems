//! A directed arc (cell, k, d) puts product k in the slot previously
//! occupied by product d. Joint choices change several read times
//! for one raw input on the original timeline.
//! For every arc its two operand trees must agree. Conservation per
//! (cell,k) enforces disjoint cycles of changed products at that cell.
//! Sum and output columns are unaffected by the contraction index.
use super::*;
use std::collections::BTreeSet;

pub(super) fn validate(m: &Mode) -> Result<(), String> {
    if m.motion.count > 0
        || m.motion_file.is_some()
        || (!m.forks.is_empty() && !m.many)
        || m.relays != "sums"
        || !m.trees
        || !m.relay_owners.is_empty()
        || m.input_paths
        || m.inputs.count != 512
        || m.inputs.kind != Kind::Fixed
        || m.compact
        || m.blocks
        || m.bundle
        || !m.branch.is_empty()
        || m.table
    {
        return Err("Use --twists with --trees --relays sums and no arithmetic motion".into());
    }
    Ok(())
}

pub(super) fn arcs(d: &serde_json::Value) -> Result<BTreeSet<[usize; 3]>, String> {
    let mut list = BTreeSet::new();
    if let Some(value) = d.get("arcs") {
        let extra: Vec<[usize; 3]> =
            serde_json::from_value(value.clone()).map_err(|e| e.to_string())?;
        list.extend(extra);
    }
    if let Some(value) = d.get("pairs") {
        let pairs: Vec<(i64, usize, usize, usize)> =
            serde_json::from_value(value.clone()).map_err(|e| e.to_string())?;
        for (_, c, k, l) in pairs {
            list.insert([c, k, l]);
            list.insert([c, l, k]);
        }
    }
    if let Some(value) = d.get("permutations") {
        // The Hungarian assignment lists original row labels by target column.
        let perms: Vec<(i64, usize, [usize; 16])> =
            serde_json::from_value(value.clone()).map_err(|e| e.to_string())?;
        for (_, c, perm) in perms {
            for (dest, k) in perm.into_iter().enumerate() {
                if k != dest {
                    list.insert([c, k, dest]);
                }
            }
        }
    }
    if list.is_empty()
        || list
            .iter()
            .any(|&[c, k, l]| c >= 256 || k >= 16 || l >= 16 || l == k)
    {
        return Err("Invalid or empty contraction arcs".into());
    }
    Ok(list)
}

fn joint_root(group: &[[usize; 3]]) -> Result<usize, String> {
    if !(2..=16).contains(&group.len()) {
        return Err("Joint choices need between 2 and 16 distinct reads".into());
    }
    let [c, k, _] = group[0];
    let mut cells = BTreeSet::new();
    if group
        .iter()
        .any(|&[q, r, d]| q >= 256 || r >= 16 || k != r || d >= 16 || d == r || !cells.insert(q))
    {
        return Err("Bad joint product labels".into());
    }
    if cells.iter().all(|q| c / 16 == q / 16) {
        Ok(16 * (c / 16) + k)
    } else if cells.iter().all(|q| c % 16 == q % 16) {
        Ok(256 + k * 16 + c % 16)
    } else {
        Err("Joint changes must share an input".into())
    }
}

impl Columns {
    pub(super) fn twists(
        &mut self,
        model: &mut ColProblem,
        p: &Program,
        live: &[Life],
        key: &str,
        file: &std::path::Path,
    ) -> Result<(), String> {
        let d: serde_json::Value =
            serde_json::from_slice(&std::fs::read(file).map_err(|e| e.to_string())?)
                .map_err(|e| e.to_string())?;
        if d["sha"] != key {
            return Err("Contraction choices belong to a different parent".into());
        }
        if let Some(near) = d.get("neighborhood") {
            self.blocks.neighborhood =
                serde_json::from_value(near.clone()).map_err(|e| e.to_string())?;
            if self
                .blocks
                .neighborhood
                .iter()
                .any(|&t| t == 0 || t > p.ops.len() / 2 || p.ops[t * 2 - 1].code == Code::Copy)
            {
                return Err("invalid arithmetic neighborhood".into());
            }
        }
        if let Some(cycles) = d.get("cycles") {
            return self.cycle_slots(model, p, live, cycles);
        }
        if let Some(swaps) = d.get("exchanges") {
            return self.exchange_slots(model, p, live, swaps);
        }
        if let Some(swaps) = d.get("crossings") {
            return self.crossings(model, p, live, swaps);
        }
        let arcs = arcs(&d)?;
        let tags = p.tags()?;
        let mut clock = vec![[None; 16]; 256];
        for (i, op) in p.ops.iter().enumerate() {
            if op.code != Code::Mul {
                continue;
            }
            let tag = tags[512 + i];
            let c = (tag >> 16) as usize;
            let k = (tag & 65535).trailing_zeros() as usize;
            if c >= 256 || k >= 16 || clock[c][k].replace(i + 1).is_some() {
                return Err("Bad product label".into());
            }
        }
        let mut idx = self.offset;
        let mut row = || {
            idx += 1;
            (idx - 1, model.add_row(0..=0))
        };
        let mut flow = BTreeMap::new();
        let mut choices = BTreeMap::new();
        for [c, k, l] in arcs {
            let src = clock[c][k].ok_or("Missing source product")?;
            let dst = clock[c][l].ok_or("Missing destination product")?;
            let agree = row();
            let from = *flow.entry((c, k)).or_insert_with(&mut row);
            let to = *flow.entry((c, l)).or_insert_with(&mut row);
            for (root, destination) in [
                (16 * (c / 16) + k, 16 * (c / 16) + l),
                (256 + 16 * k + c % 16, 256 + 16 * l + c % 16),
            ] {
                let mut next = self.trees.group[root].clone();
                let port = self.trees.group[destination]
                    .events
                    .iter()
                    .find(|e| !e.copy && e.time == dst)
                    .ok_or("Bad destination read")?
                    .port;
                let event = next
                    .events
                    .iter_mut()
                    .find(|e| !e.copy && e.time == src)
                    .ok_or("Bad source read")?;
                event.time = dst;
                event.port = port;
                next.events.sort_unstable_by_key(|e| e.time);
                while next.events.last().unwrap().copy {
                    next.events.pop();
                }
                let binding = if root < 256 {
                    self.trees.negative.insert((root, to.0));
                    vec![agree, from, to]
                } else {
                    self.trees.negative.insert((root, agree.0));
                    vec![agree]
                };
                choices.insert(
                    (root, [c, k, l]),
                    (self.trees.moved[root].len(), src, dst, port),
                );
                self.trees.moved[root].push((binding, next));
            }
        }
        if let Some(value) = d.get("joint") {
            let groups: BTreeSet<Vec<[usize; 3]>> =
                serde_json::from_value(value.clone()).map_err(|e| e.to_string())?;
            for group in groups {
                let root = joint_root(&group)?;
                let mut next = self.trees.group[root].clone();
                let mut binding = vec![];
                for arc in group {
                    let &(idx, src, dst, port) = choices
                        .get(&(root, arc))
                        .ok_or("Joint change missing a single arc")?;
                    let read = next
                        .events
                        .iter_mut()
                        .find(|e| !e.copy && e.time == src)
                        .ok_or("Missing source for a joint change")?;
                    read.time = dst;
                    read.port = port;
                    binding.extend(&self.trees.moved[root][idx].0);
                }
                // Restore all reads on the unmodified copy timeline
                // before discarding obsolete copies at the end.
                next.events.sort_unstable_by_key(|e| e.time);
                while next.events.last().unwrap().copy {
                    next.events.pop();
                }
                self.trees.moved[root].push((binding, next));
            }
        }
        self.offset = idx;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn joint_must_share_one_raw_input() {
        assert_eq!(joint_root(&[[16, 3, 0], [17, 3, 4], [23, 3, 2]]), Ok(19));
        assert_eq!(joint_root(&[[16, 3, 0], [32, 3, 6], [48, 3, 4]]), Ok(304));
        assert!(joint_root(&[[16, 3, 0], [32, 3, 6], [49, 3, 4]]).is_err());
        assert!(joint_root(&[[16, 3, 0], [16, 3, 6]]).is_err());
        assert!(joint_root(&[[16, 3, 0], [32, 4, 6]]).is_err());
        assert!(joint_root(&[]).is_err());
    }
    #[test]
    fn both_operand_choices_and_cycles() {
        let d = json!({"pairs":[[-1,80,2,7]],"permutations":[[-1,80,[0,1,7,3,4,5,6,2,8,9,10,11,12,13,14,15]]]});
        assert_eq!(arcs(&d).unwrap(), BTreeSet::from([[80, 2, 7], [80, 7, 2]]));
        assert!(arcs(&json!({"arcs":[[0,2,2]]})).is_err());
    }
}
