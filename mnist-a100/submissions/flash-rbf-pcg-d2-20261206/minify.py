"""Deterministic minifier: python sutro_minify.py readable.py submission.py

Drops Python comments, collapses continuation lines and indentation to one space per level,
and squeezes CUDA strings with compact 2-char preprocessor macros in the shared header.
"""
import io
import re
import sys
import tokenize

OPS = r"[{}()\[\];,=+\-*/<>&|?:!^%~]"
MULTI = ("--", "++", "&&", "||", "<<", ">>", "->", "==", "!=", "<=", ">=", "+=", "-=", "*=", "/=", "|=", "&=", "^=")

EXACT_ALIAS = [
    ("__device__ __forceinline__", "_D"),
    ("const unsigned short*__restrict__", "_h"),
    ("unsigned short*__restrict__", "_H"),
    ("const unsigned*__restrict__", "_O"),
    ("const float*__restrict__", "_C"),
    ("float*__restrict__", "_F"),
    ("const int*__restrict__", "_J"),
    ("int*__restrict__", "_I"),
    ("__shfl_xor_sync(0xffffffffu,", "_x("),
    ("__shfl_sync(0xffffffffu,", "_s("),
    ("__cvta_generic_to_shared", "_G"),
    ("asm volatile(", "_V("),
    ("const float4*", "_4c"),
    ("__restrict__", "_R"),
    ("__syncthreads()", "_S()"),
    ("unsigned short", "_q"),
    ("threadIdx.x", "_T"),
    ("blockIdx.x", "_X"),
    ("__shared__", "_Q"),
    ("__align__(16)", "_E"),
    ("__launch_bounds__", "_B"),
    ("atomicAdd", "_A"),
    ("fmaxf", "_M"),
    ("__float_as_uint", "_P"),
    ("0xffffffffu", "_Y"),
    ("unsigned", "_u"),
]

WORD_ALIAS = [("float4", "_4"), ("float", "_f"), ("int", "_i"), ("void", "_v"), ("const", "_c"), ("return", "_r")]

DEF_MAP = [
    ("_K", '#define _K extern "C" __global__ void'),
    ("_D", "#define _D __device__ __forceinline__"),
    ("_q", "#define _q unsigned short"),
    ("_u", "#define _u unsigned"),
    ("_4", "#define _4 float4"),
    ("_f", "#define _f float"),
    ("_i", "#define _i int"),
    ("_v", "#define _v void"),
    ("_c", "#define _c const"),
    ("_R", "#define _R __restrict__"),
    ("_4c", "#define _4c _c _4*"),
    ("_h", "#define _h _c _q*_R"),
    ("_H", "#define _H _q*_R"),
    ("_O", "#define _O _c _u*_R"),
    ("_C", "#define _C _c _f*_R"),
    ("_F", "#define _F _f*_R"),
    ("_J", "#define _J _c _i*_R"),
    ("_I", "#define _I _i*_R"),
    ("_Y", "#define _Y 0xffffffffu"),
    ("_x", "#define _x(v,o) __shfl_xor_sync(_Y,v,o)"),
    ("_s", "#define _s(v,o) __shfl_sync(_Y,v,o)"),
    ("_G", "#define _G __cvta_generic_to_shared"),
    ("_V", "#define _V asm volatile"),
    ("_S", "#define _S __syncthreads"),
    ("_T", "#define _T threadIdx.x"),
    ("_X", "#define _X blockIdx.x"),
    ("_Q", "#define _Q __shared__"),
    ("_E", "#define _E __align__(16)"),
    ("_B", "#define _B __launch_bounds__"),
    ("_A", "#define _A atomicAdd"),
    ("_M", "#define _M fmaxf"),
    ("_P", "#define _P __float_as_uint"),
    ("_r", "#define _r return"),
    ("_U", '#define _U _Pragma("unroll")'),
    ("_L", "#define _L(i,n) for(_i i=0;i<(n);++i)"),
    ("_W", "#define _W(N) _i l=_T&31,r=_X*8+(_T>>5);if(r>=(N))_r;"),
    ("_Z", "#define _Z _i c=_T&15,i0=(_X*16+(_T>>4))*4;"),
]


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
    line = line.replace('extern "C" __global__ void', "_K")
    parts = re.split(r'("(?:\\.|[^"\\])*")', line)
    for idx in range(0, len(parts), 2):
        seg = parts[idx]
        seg = re.sub(r"int l=threadIdx\.x&31,r=blockIdx\.x\*8\+\(threadIdx\.x>>5\);if\(r>=([^)]+)\)return;", r"\0_W(\1)\0", seg)
        seg = seg.replace("int c=threadIdx.x&15,i0=(blockIdx.x*16+(threadIdx.x>>4))*4;", "\0_Z\0")
        seg = re.sub(r"\bfor\(int (\w+)=0;\1<([^;]+);\+\+\1\)", r"_L(\1,\2)", seg)
        for token, short in EXACT_ALIAS:
            seg = seg.replace(token, "\0" + short + "\0")
        for token, short in WORD_ALIAS:
            seg = re.sub(rf"\b{token}\b", "\0" + short + "\0", seg)
        seg = re.sub(
            r"(.?)\0+(.?)",
            lambda m: m.group(1) + (" " if re.match(r"\w\w", m.group(1) + m.group(2)) else "") + m.group(2),
            seg,
        )
        parts[idx] = seg
    return "".join(parts)


def cuda_body(text):
    return [alias(line) for line in map(squeeze, text.split("\n")) if line]


def join_cuda(lines):
    joined = lines[0]
    for prev, line in zip(lines, lines[1:]):
        if prev.startswith("#") or line.startswith("#") or 'r"""' in prev:
            joined += "\n" + line
        elif re.match(r"\w", line) and re.search(r"\w$", prev):
            joined += " " + line
        else:
            joined += line
    return joined


def main():
    src_text = open(sys.argv[1]).read()
    toks = list(tokenize.generate_tokens(io.StringIO(src_text).readline))
    cuda_map, all_cuda = {}, []
    for i, tok in enumerate(toks):
        if tok.type == tokenize.STRING and ("__global__" in tok.string or "#define" in tok.string):
            ls = cuda_body(tok.string)
            cuda_map[i] = (ls, "#define NPOW" in tok.string)
            all_cuda.append("\n".join(ls))
    blob = "\n".join(all_cuda)
    used = {name for name, _ in DEF_MAP if re.search(rf"\b{name}\b", blob)}
    changed = True
    while changed:
        changed = False
        for name, dfn in DEF_MAP:
            if name in used:
                rhs = dfn.split(None, 2)[2]
                for dep, _ in DEF_MAP:
                    if dep != name and dep not in used and re.search(rf"\b{dep}\b", rhs):
                        used.add(dep)
                        changed = True
    active_defs = [dfn for name, dfn in DEF_MAP if name in used]

    lines, cur, indent = [], [], 0
    for i, tok in enumerate(toks):
        tt, ts = tok.type, tok.string
        if tt in (tokenize.COMMENT, tokenize.NL, tokenize.ENCODING):
            continue
        if tt == tokenize.INDENT:
            indent += 1
            continue
        if tt == tokenize.DEDENT:
            indent -= 1
            continue
        if tt == tokenize.NEWLINE:
            if cur:
                lines.append(" " * indent + "".join(cur))
                cur = []
            continue
        if tt == tokenize.ENDMARKER:
            if cur:
                lines.append(" " * indent + "".join(cur))
            break
        if i in cuda_map:
            ls, is_hdr = cuda_map[i]
            if is_hdr:
                ls = ls[:1] + active_defs + ls[1:]
            ts = join_cuda(ls)
        if cur:
            prev = cur[-1]
            need_sp = (
                (re.search(r"[\w\)]$", prev) and re.match(r"^[\w]", ts) and not prev.endswith(")"))
                or (prev in ("return", "import", "from", "def", "class", "for", "in", "if", "elif", "else", "with", "as", "and", "or", "not", "is", "lambda", "nonlocal", "del", "raise", "assert") and not ts.startswith((":", "(", "[", "{", ",", ".")))
                or (ts in ("in", "and", "or", "is", "not", "as", "for", "if", "else", "import") and not prev.endswith(("(", "[", "{", ",")))
                or (prev.endswith(".") and re.match(r"^\d", ts))
            )
            if need_sp:
                cur.append(" ")
        cur.append(ts)
    res = "\n".join(lines) + "\n"
    open(sys.argv[2], "w").write(res)
    print(len(res.encode()), "bytes")


if __name__ == "__main__":
    main()
