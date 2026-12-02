"""Regenerates submission.py from readable.py: python minify.py readable.py submission.py

Python comments are dropped and each indent level becomes one space. In the CUDA source strings, // comments,
indentation and the spaces around operators go (a line keeps its spaces when stripping would merge two operators
into another token), frequent tokens become short macros defined in the shared header, and lines are joined except
around preprocessor lines."""
import io
import re
import sys
import tokenize

OPS = r"[{}()\[\];,=+\-*/<>&|?:!^%~]"
MULTI = ("--", "++", "&&", "||", "<<", ">>", "->", "==", "!=", "<=", ">=", "+=", "-=", "*=", "/=", "|=", "&=", "^=")
ALIAS = [("__restrict__", "_R"), ("__syncthreads", "_S"), ('extern "C" __global__ void', "_K"),
         ("__device__ __forceinline__", "_D"), ("unsigned", "_u"), ("threadIdx.x", "_T"), ("const float*", "_CF"),
         ("(size_t)", "(_Z)"), ("__float_as_uint", "_FU"), ("0xffffffffu", "_F")]
DEFS = [f"#define {a.strip('()')} {t.strip('()')}" for t, a in ALIAS] + ['#define _U _Pragma("unroll")']


def squeeze(line):
    line = re.sub(r"\s+", " ", re.sub(r"\s*//.*$", "", line).strip())
    if line.startswith("#"):
        return line
    out = re.sub(rf"\s*({OPS})\s*", r"\1", line)
    if any(out.count(op) != line.count(op) for op in MULTI):
        return line
    return out


def alias(line):
    if line == "#pragma unroll":
        return "_U"
    if line.startswith("#define"):
        return line
    for token, short in ALIAS:
        line = line.replace(token, "\0" + short + "\0")
    # a space survives only where two word characters would otherwise merge
    return re.sub(r"(.?)\0+(.?)", lambda m: m.group(1) + (" " if re.match(r"\w\w", m.group(1) + m.group(2)) else "")
                  + m.group(2), line)


def cuda(text, header):
    lines = [alias(line) for line in map(squeeze, text.split("\n")) if line]
    if header:
        lines = lines[:1] + DEFS + lines[1:]
    joined = lines[0]
    for prev, line in zip(lines, lines[1:]):
        if prev.startswith("#") or line.startswith("#") or 'r"""' in prev:
            joined += "\n" + line
        elif re.match(r"\w", line) and re.search(r"\w$", prev):
            joined += " " + line
        else:
            joined += line
    return joined


out = []
for tok in tokenize.generate_tokens(io.StringIO(open(sys.argv[1]).read()).readline):
    if tok.type == tokenize.COMMENT:
        continue
    if tok.type == tokenize.STRING and ("__global__" in tok.string or "#define" in tok.string):
        tok = tok._replace(string=cuda(tok.string, "#define NPOW" in tok.string))
    out.append(tok)
res = re.sub(r"\n{3,}", "\n\n", re.sub(r"[ \t]+\n", "\n", tokenize.untokenize(out)))
res = re.sub(r"(?m)^((?: {4})+)", lambda m: " " * (len(m.group(1)) // 4), res)
open(sys.argv[2], "w").write(res)
print(len(res.encode()), "bytes")
