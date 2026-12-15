"""Independent cost check using explicit address sets instead of affine histograms."""
from collections import Counter
import json
import math
from pathlib import Path
import sys
import numpy as np


def physical(size):
    # Multiplicities at each radius. Ties within one radius cost the same.
    radii = Counter()
    for i in range(-64, 64):
        for j in range(-63, 65):
            if not (-32 <= i < 32 and -31 <= j < 33):
                radii[abs(i)+abs(j)] += 1
    shell = np.array(sorted(radii.elements()), dtype=np.int64)
    assert len(shell) == 12288 and shell[0] == 32
    distance = np.empty(size, dtype=np.int64)
    links = np.empty(size, dtype=np.int64)
    used = 0
    ring = 0
    while used < size:
        for y in range(min(125, ring+1)):
            for x in sorted({125-ring+y, 125+ring-y}):
                if x < 0 or x >= 250 or used == size:
                    continue
                cells = shell[int(y==0):][:size-used]
                links[used:used+len(cells)] = ring
                distance[used:used+len(cells)] = cells
                used += len(cells)
        ring += 1
    return 2*distance + 256*links, 1+2*links, np.where(links == 0, 1, 2+links)


def verify(doc, expected):
    base = {}
    size = 0
    for region in doc['regions']:
        base[region['name']] = size
        size += region['words']
    assert size == expected['program_scratch_words']
    assert 4*(size+250) == expected['peak_allocated_scratch_bytes']
    energy, read, write = physical(size)
    ops, phases, totals = Counter(), {}, {}
    ports = [0, 0]
    kinds = ('reads', 'writes', 'input_destinations', 'output_sources')

    def phase(name, nodes):
        visits = np.zeros((4, size), dtype=np.int64)
        before = sum(ops.values())

        def count(kind, ref, scope, n):
            addresses = np.array([base[ref['region']]+ref['offset']])
            for var, delta in ref['coefficients'].items():
                start, length = scope[var]
                axis = np.arange(start, start+length, dtype=np.int64)*delta
                addresses = np.add.outer(addresses, axis).ravel()
            assert n % len(addresses) == 0
            np.add.at(visits[kind], addresses, n//len(addresses))

        def walk(items, scope):
            for it in items:
                if 'loop' in it:
                    walk(it['body'], {**scope, it['loop']: (it['start'], it['count'])})
                    continue
                n = math.prod(length for _, length in scope.values())
                op = it['op']
                ops[op] += n
                if op == 'recv':
                    count(2, it['dst'], scope, n)
                elif op == 'send':
                    count(3, it['src'][0], scope, n)
                else:
                    for arg in it.get('src', []):
                        count(0, arg, scope, n)
                    count(1, it['dst'], scope, n)

        walk(nodes, {})
        costs = {}
        for k, latency in enumerate([read, write, write, read]):
            costs[kinds[k]] = dict(scratch_accesses=int(visits[k].sum()),
                                   energy_fj=int(visits[k]@energy), cycles=int(visits[k]@latency))
        for k, label in enumerate(('input', 'output')):
            n = int(visits[k+2].sum())
            d = np.abs((np.arange(n)+ports[k])%250-125)
            ports[k] += n
            costs[label+'_stage_and_tape'] = dict(
                stage_scratch_accesses=n, tape_instructions=n, energy_fj=int((192+256*d).sum()),
                cycles=int((2+np.where(d==0, 1, 2+d if k else 1+2*d)).sum()))
        for kind, cost in costs.items():
            totals.setdefault(kind, Counter()).update(cost)
        phases[name] = dict(logical=sum(ops.values())-before,
                            hops=sum(item['energy_fj'] for item in costs.values()),
                            cycles=sum(item['cycles'] for item in costs.values()),
                            components=costs)

    body = doc['body']
    assert [it['loop'] for it in body[-4:]] == ['row', 'row', 'step', 'block']
    phase('initialization', body[:-4])
    phase('training', body[-4:-1])
    phase('prediction', body[-1:])
    assert ops == expected['logical_instructions']
    assert sum(ops.values())+sum(ports) == expected['total_executed_instructions']
    assert ports == [expected['input_tape_words'], expected['output_tape_words']]
    assert totals == expected['components']
    assert sum(s['hops'] for s in phases.values()) == expected['energy_fj'] == expected['word_node_hops']
    assert sum(s['cycles'] for s in phases.values()) == expected['cycles']
    return phases


if __name__ == '__main__':
    root = Path(sys.argv[1])
    document = json.loads((root/'program.json').read_bytes())
    grid = json.loads((root/'grid.json').read_bytes())
    sections = verify(document, grid)
    (root/'audit.json').write_text(json.dumps(sections, indent=2)+'\n', encoding='ascii')
    for phase, counts in sections.items():
        print(phase, counts['logical'], counts['hops'], counts['cycles'])

