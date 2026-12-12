//! An output tree can carry several live partials at the same time.
//! Enumerate each two-product subtree with at most one incoming partial.
//! Group alternate roots of the same product pair as mutually exclusive.
use super::{Packet, Settings};
use crate::trace::{Trace, N, X};
use std::collections::BTreeMap;
use sutro16::Code;

fn enumerate(rows: &[Vec<Packet>], current: &mut Vec<Packet>, groups: &mut Vec<Vec<Packet>>) {
    if let Some((head, tail)) = rows.split_first() {
        for packet in head {
            current.push(packet.clone());
            enumerate(tail, current, groups);
            current.pop();
        }
    } else {
        groups.push(current.clone());
    }
}

pub(super) fn packets(t: &Trace<'_>) -> Vec<Packet> {
    let mut packets = Vec::new();
    let product = |v: usize| t.p.ops[v - N].code == Code::Mul;
    for (i, &op) in t.p.ops.iter().enumerate() {
        if op.code != Code::Add {
            continue;
        }
        let dest = i + N;
        let g = (t.tags[dest] >> 16) as usize;
        let mut register = |src| packets.extend(Packet::from_tree(t, g, src, dest, 2));
        if product(op.a) && product(op.b) {
            register(X);
            continue;
        }
        for (pair, other) in [(op.a, op.b), (op.b, op.a)] {
            if product(pair) {
                continue;
            }
            let edge = t.p.ops[pair - N];
            if edge.code != Code::Add {
                continue;
            }
            if product(edge.a) && product(edge.b) {
                register(other);
            }
            if product(other) {
                if product(edge.a) {
                    register(edge.b);
                }
                if product(edge.b) {
                    register(edge.a);
                }
            }
        }
    }
    packets
}
pub(super) fn families(t: &Trace<'_>, s: &Settings) -> Vec<Vec<Packet>> {
    let mut families = BTreeMap::<(usize, usize, u32), BTreeMap<usize, Vec<Packet>>>::new();
    for p in packets(t) {
        let g = p.owner;
        let mask = p
            .products
            .iter()
            .fold(0u32, |mask, &v| mask | (t.tags[v] & 65535));
        let line = if s.across {
            (0, g / 16, mask)
        } else {
            ((g / 80).min(2), g % 16, mask)
        };
        families
            .entry(line)
            .or_default()
            .entry(g)
            .or_default()
            .push(p);
    }
    let mut groups = Vec::new();
    for family in families.into_values() {
        let mut rows = family.into_values().collect::<Vec<_>>();
        rows.sort_unstable_by_key(|r| r[0].products[0]);
        for n in s.min..=s.max.min(rows.len()) {
            for team in rows.windows(n) {
                enumerate(team, &mut Vec::with_capacity(n), &mut groups);
            }
        }
    }
    groups
}
