"""Emit the ordered FP32 program. All data-dependent values come from the tapes."""
from pathlib import Path
import json
import struct
import sys

B, D, C = 40, 49, 10
BASE = (1533903647390828, 12423113281675)


def generate(n=10000, m=10000):
    from affine import ins, loop, ref, make_program
    assert n % B == m % B == 0
    regions = dict(tmp=10, dot=B, mul=B, stage=B, scores=B*C, query=D*B,
                   qnorm=B, frame=81, digit=C, coef=C*n, norm=n, x=D*n, labels=n)
    s, a, z, bit, lab, total, best, pred, weight, sq = [ref('tmp', i) for i in range(10)]
    values = [0., 1., 2., .08, 1.e-5, .85, .06]
    zero, one, two, knee, eps, rate, reg = [ref('value', i) for i in range(len(values))]
    init = [ins('set', ref('value', i), struct.unpack('<I', struct.pack('<f', v))[0])
            for i, v in enumerate(values)]
    init += [loop('l', size, [ins('set', ref(name, l=1), 0)]) for name, size in regions.items()]
    init += [ins('set', ref('digit', i), i) for i in range(C)]

    def read_image(dst, norm):
        raw = ref('frame', 10, h=9, w=1)
        return [loop('px', 81, [ins('recv', ref('frame', px=1))]),
                ins('set', total, 0), loop('h', 7, [loop('w', 7, [
                    ins('add', a, raw, knee), ins('div', a, raw, a),
                    ins('mul', z, two, raw), ins('add', z, z, a),
                    ins('copy', dst, z), ins('mul', a, z, z), ins('add', total, total, a)])]),
                ins('copy', norm, total)]

    ingest = [loop('row', n, read_image(ref('x', row=D, h=7, w=1), ref('norm', row=1))),
              loop('row', n, [ins('recv', ref('labels', row=1))])]
    query = ref('query', f=B, i=1)
    norm = ref('qnorm', i=1)
    train_block = [loop('i', B, [ins('copy', norm, ref('norm', block=B, i=1)),
                                  loop('f', D, [ins('copy', query, ref('x', block=B*D, i=D, f=1))])])]
    test_block = [loop('i', B, read_image(ref('query', h=7*B, w=B, i=1), norm))]
    dp = ref('dot', i=1)
    product = ref('mul', i=1)
    work = ref('stage', i=1)
    score = ref('scores', c=B, i=1)
    # One support vector at a time. Scratch only holds a strip of B kernel values.
    accumulate = [
        loop('v', C*B, [ins('set', ref('scores', v=1), 0)]),
        loop('j', n, [
            loop('i', B, [ins('set', dp, 0)]),
            loop('f', D, [
                ins('copy', s, ref('x', j=D, f=1)),
                loop('i', B, [ins('mul', product, query, s), ins('add', dp, dp, product)])]),
            ins('copy', s, ref('norm', j=1)),
            loop('i', B, [
                ins('add', work, norm, s), ins('add', work, work, eps),
                ins('mul', dp, dp, two), ins('div', dp, dp, work),
                ins('mul', dp, dp, dp), ins('mul', work, dp, dp),
                ins('mul', dp, dp, work), ins('mul', dp, dp, dp)]),
            loop('c', C, [
                ins('copy', weight, ref('coef', j=C, c=1)),
                loop('i', B, [ins('mul', product, dp, weight), ins('add', score, score, product)])])])]
    coef = ref('coef', block=B*C, i=C, c=1)
    key = ref('digit', c=1)
    update = [loop('i', B, [
        ins('copy', lab, ref('labels', block=B, i=1)),
        loop('c', C, [
            ins('cmp', bit, lab, key, predicate='eq'), ins('select', a, bit, one, zero),
            ins('sub', a, a, score), ins('mul', sq, reg, coef), ins('sub', a, a, sq),
            ins('mul', a, rate, a), ins('add', coef, coef, a)])])]
    choose = [loop('i', B, [
        ins('copy', best, ref('scores', i=1)), ins('set', pred, 0),
        loop('c', C-1, [ins('cmp', bit, best, score),
                         ins('select', pred, bit, key, pred),
                         ins('select', best, bit, score, best)], start=1),
        ins('send', pred)])]
    fit = [loop('step', 2, [loop('block', n//B, train_block + accumulate + update)])]
    classify = [loop('block', m//B, test_block + accumulate + choose)]
    return make_program([('value', len(values)), *regions.items()], init + ingest + fit + classify,
                        dict(algorithm='Strip kernel', train=n, test=m, width=B, dimension=D,
                             passes=2, exponent=12, rate=.85, ridge=.06, learner_seed=None))


def main():
    sys.path.insert(0, sys.argv[1])
    from score import score
    dest = Path(sys.argv[2])
    dest.mkdir(exist_ok=True, parents=True)
    doc = generate()
    grid = score(doc)
    (dest/'program.json').write_text(json.dumps(doc, separators=(',', ':')), encoding='ascii')
    (dest/'grid.json').write_text(json.dumps(grid, indent=2)+'\n', encoding='ascii')
    print({key: grid[key] for key in ['program_sha256', 'energy_fj', 'cycles',
                                      'peak_allocated_scratch_bytes', 'time_to_score_seconds']})
    assert grid['word_node_hops'] < BASE[0] and grid['cycles'] < BASE[1]


if __name__ == '__main__':
    main()

