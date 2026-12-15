"""Translate only the locally generated program to C++ for numerical replay."""
import json
from pathlib import Path
import sys
from grid import generate


def operand(ref):
    offset = str(ref['offset'])
    for v, step in ref['coefficients'].items():
        offset += f'+{v}*{step}'
    return f"r_{ref['region']}[{offset}]"


def emit(nodes, indent=1):
    for node in nodes:
        pad = '    '*indent
        if 'loop' in node:
            v, i = node['loop'], node['start']
            yield pad + f"for(int {v}={i};{v}<{i+node['count']};++{v}) " + '{'
            yield from emit(node['body'], indent+1)
            yield pad + '}'
            continue
        op = node['op']
        args = [operand(a) for a in node.get('src', [])]
        if op == 'send':
            yield pad + f"output.write(reinterpret_cast<const char*>(&{args[0]}),4);"
            continue
        dst = operand(node['dst'])
        if op == 'recv':
            yield pad + f"input.read(reinterpret_cast<char*>(&{dst}),4);"
            continue
        if op == 'set':
            value = f"std::bit_cast<float>(uint32_t({node['imm']}u))"
        elif op == 'copy':
            value, = args
        elif op == 'select':
            value = f"{args[0]} != 0.f ? {args[1]} : {args[2]}"
        elif op == 'cmp':
            pred = {'eq': '==', 'lt': '<'}[node.get('predicate', 'lt')]
            value = f"({args[0]} {pred} {args[1]}) ? 1.f : 0.f"
        else:
            value = args[0] + {'mul': '*', 'div': '/', 'add': '+', 'sub': '-'}[op] + args[1]
        yield pad + f'{dst} = {value};'


def main():
    sys.path.insert(0, sys.argv[1])
    directory = Path(sys.argv[2])
    document = generate()
    assert document == json.loads((directory/'program.json').read_bytes())
    program = ['#include <bit>', '#include <cstdint>', '#include <fstream>',
               'static_assert(sizeof(float)==4 && std::endian::native==std::endian::little);']
    for region in document['regions']:
        program.append(f"alignas(64) static float r_{region['name']}[{region['words']}];")
    program.extend(['int main(int argc, char** argv){',
                    '    if(argc!=4) return 1;',
                    '    std::ifstream input(argv[1], std::ios::binary);',
                    '    std::ofstream output(argv[2], std::ios::binary);',
                    '    std::ofstream audit(argv[3], std::ios::binary);'])
    program.extend(emit(document['body']))
    program.extend(['    audit.write(reinterpret_cast<const char*>(r_coef),sizeof(r_coef));',
                    '    return !(input && input.peek()==EOF && output.flush() && audit.flush());', '}'])
    (directory/'replay.cpp').write_text('\n'.join(program)+'\n', encoding='ascii')


if __name__ == '__main__':
    main()

