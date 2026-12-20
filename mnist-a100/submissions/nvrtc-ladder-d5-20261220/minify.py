"""Deterministic minifier: python minify.py readable.py submission.py

Transforms readable.py into the <= 20,480-byte submission.py:
- Drops docstrings, # comments, and blank lines.
- Collapses 4-space indentation to 1 space per level and strips spaces around
  Python operators/punctuation (retaining spaces only where tokens require them).
- Joins consecutive simple Python statements within a paragraph with ';' and
  inlines single-paragraph simple bodies onto compound headers when not separated.
- Inside the CUDA raw string CU, strips // comments and whitespace around
  operators, emits compact header macros, and substitutes the corresponding CUDA
  keywords/types and #pragma unroll loops.
"""
import io
import re
import sys
import tokenize

OPS = r"[{}()\[\];,=+\-*/<>&|?:!^%~]"
MULTI = (
    "--", "++", "&&", "||", "<<", ">>", "->", "==", "!=",
    "<=", ">=", "+=", "-=", "*=", "/=", "|=", "&=", "^=",
)
HDR_DEFS = [
    "#define DF __device__ __forceinline__",
    '#define KG extern"C" __global__ void __launch_bounds__',
    "#define R __restrict__",
    "#define H unsigned short",
    "#define U unsigned",
    "#define UL unsigned long long",
    "#define F float",
    "#define LI long long",
    "#define CH const H*R",
    "#define CF const F*R",
    "#define CL const LI*R",
    "#define HR H*R",
    "#define FR F*R",
    "#define Q uint4",
    "#define BX blockIdx.x",
    "#define BY blockIdx.y",
    "#define TX threadIdx.x",
    "#define TY threadIdx.y",
    "#define SY __syncthreads()",
    '#define P _Pragma("unroll")',
    "#define F4(i,n) P for(int i=0;i<n;++i)",
]
EXACT_ALIAS = [
    ("__device__ __forceinline__", "DF"),
    ("const unsigned short*__restrict__", "CH"),
    ("const float*__restrict__", "CF"),
    ("const long long*__restrict__", "CL"),
    ("unsigned short*__restrict__", "HR"),
    ("float*__restrict__", "FR"),
    ("unsigned long long", "UL"),
    ("unsigned short", "H"),
    ("long long", "LI"),
    ("__restrict__", "R"),
    ("blockIdx.x", "BX"),
    ("blockIdx.y", "BY"),
    ("threadIdx.x", "TX"),
    ("threadIdx.y", "TY"),
    ("__syncthreads()", "SY"),
]
WORD_ALIAS = [("unsigned", "U"), ("float", "F"), ("uint4", "Q")]
HDR_MARKER = "#define Q4(a)"
HDR_TI = "#define TI int i=BX,t=TX"
KW_AFTER_BRACKET = {"as", "if", "for", "in"}


def squeeze_cuda(line):
    line = re.sub(r"\s*//.*$", "", line).strip()
    if not line:
        return ""
    if line.startswith("#"):
        return re.sub(r"\s+", " ", line)
    parts = re.split(r'("(?:\\.|[^"\\])*")', line)
    for idx in range(0, len(parts), 2):
        seg = re.sub(r"\s+", " ", parts[idx])
        out = re.sub(rf"\s*({OPS})\s*", r"\1", seg)
        if not any(out.count(op) != seg.count(op) for op in MULTI):
            seg = out
        parts[idx] = seg
    return "".join(parts)


def alias_cuda(line):
    if line == "#pragma unroll":
        return "P"
    if line.startswith("#define"):
        if line.startswith(("#define Q4(", "#define CQ4(", "#define R2(")):
            line = re.sub(r"\buint4\b", "Q", line)
        elif line.startswith("#define G1("):
            line = line.replace("unsigned short", "H")
        elif line.startswith(("#define EF(", "#define FO(")):
            line = re.sub(r"\bfloat\b", "F", line)
        return line
    line = re.sub(r'extern\s*"C"\s*__global__\s+void\s+__launch_bounds__(\([^)]*\))', r"KG\1 ", line)
    parts = re.split(r'("(?:\\.|[^"\\])*")', line)
    for idx in range(0, len(parts), 2):
        seg = parts[idx]
        for token, short in EXACT_ALIAS:
            seg = seg.replace(token, "\0" + short + "\0")
        for token, short in WORD_ALIAS:
            seg = re.sub(rf"\b{token}\b", "\0" + short + "\0", seg)
        seg = re.sub(
            r"(.?)\0+(.?)",
            lambda m: m.group(1) + (" " if re.match(r"\w\w", m.group(1) + m.group(2)) else "") + m.group(2),
            seg,
        )
        seg = seg.replace("int i=BX,t=TX", "TI")
        parts[idx] = seg
    return "".join(parts)


def join_cuda_group(lines):
    joined = lines[0]
    for prev, line in zip(lines, lines[1:]):
        if re.match(r"\w", line) and re.search(r"\w$", prev):
            joined += " " + line
        else:
            joined += line
    joined = re.sub(r"\bP for\(int (\w+)=0;\1<([^;]+);\+\+\1\)", r"F4(\1,\2)", joined)
    return joined


def minify_cuda_literal(raw_lit):
    prefix, body = raw_lit.split('"""', 1)
    inner, suffix = body.rsplit('"""', 1)
    out_lines = []
    group = []

    def flush():
        if group:
            out_lines.append(join_cuda_group(group))
            group.clear()

    for raw_line in inner.split("\n"):
        s = squeeze_cuda(raw_line)
        if not s:
            flush()
            continue
        a = alias_cuda(s)
        if a.startswith("#"):
            flush()
            out_lines.append(a)
        else:
            group.append(a)
    flush()

    idx = next(i for i, ln in enumerate(out_lines) if ln.startswith(HDR_MARKER))
    k1_idx = next(i for i, ln in enumerate(out_lines) if ln.startswith("#define K1"))
    out_lines = out_lines[:idx] + HDR_DEFS + out_lines[idx:k1_idx] + [HDR_TI] + out_lines[k1_idx:]
    # Preserve the single blank separator line between device helpers (ws) and kernels (ef).
    ef_idx = next(i for i, ln in enumerate(out_lines) if ln.startswith("KG(32) ef("))
    out_lines.insert(ef_idx, "")
    return prefix + '"""' + "\n".join(out_lines) + '"""' + suffix


def need_space(a, b):
    at, astr = a.type, a.string
    bt, bstr = b.type, b.string
    if at in (tokenize.NAME, tokenize.NUMBER) and bt in (tokenize.NAME, tokenize.NUMBER):
        return True
    if at == tokenize.OP and astr in (")", "]") and bt == tokenize.NAME and bstr in KW_AFTER_BRACKET:
        return True
    if at == tokenize.NAME and astr in ("in", "return") and (
        bt in (tokenize.STRING, tokenize.NUMBER) or (bt == tokenize.OP and bstr in ("(", "-"))
    ):
        return True
    return False


def format_stmt(toks):
    out = []
    prev = None
    for tok in toks:
        s = tok.string
        if tok.type == tokenize.STRING and HDR_MARKER in s:
            s = minify_cuda_literal(s)
        if prev is not None and need_space(prev, tok):
            out.append(" ")
        out.append(s)
        prev = tok
    return "".join(out)


def minify_python(src_text):
    toks = list(tokenize.generate_tokens(io.StringIO(src_text).readline))
    stmts = []
    cur = []
    indent = 0
    broke = True
    i = 0
    while i < len(toks):
        tok = toks[i]
        tt = tok.type
        if tt in (tokenize.ENCODING, tokenize.ENDMARKER):
            i += 1
            continue
        if tt == tokenize.INDENT:
            indent += 1
            i += 1
            continue
        if tt == tokenize.DEDENT:
            indent -= 1
            broke = True
            i += 1
            continue
        if tt in (tokenize.COMMENT, tokenize.NL):
            if not cur:
                broke = True
            i += 1
            continue
        if tt == tokenize.NEWLINE:
            if cur:
                if len(cur) == 1 and cur[0].type == tokenize.STRING:
                    broke = True
                else:
                    text = format_stmt(cur)
                    is_comp = cur[-1].type == tokenize.OP and cur[-1].string == ":" and cur[0].string in (
                        "def", "class", "if", "elif", "else", "for", "while", "with", "try", "except", "finally",
                    )
                    stmts.append([indent, text, is_comp, broke])
                    broke = False
                cur = []
            i += 1
            continue
        cur.append(tok)
        i += 1

    lines = []
    idx = 0
    while idx < len(stmts):
        ind, txt, is_comp, brk = stmts[idx]
        if is_comp:
            if idx + 1 < len(stmts) and stmts[idx + 1][0] == ind + 1 and not stmts[idx + 1][2] and not stmts[idx + 1][3]:
                j = idx + 1
                body_parts = [stmts[j][1]]
                j += 1
                while j < len(stmts) and stmts[j][0] == ind + 1 and not stmts[j][2] and not stmts[j][3]:
                    body_parts.append(stmts[j][1])
                    j += 1
                if j >= len(stmts) or stmts[j][0] <= ind:
                    lines.append(" " * ind + txt + ";".join(body_parts))
                    idx = j
                    continue
            lines.append(" " * ind + txt)
            idx += 1
        else:
            parts = [txt]
            j = idx + 1
            while j < len(stmts) and stmts[j][0] == ind and not stmts[j][2] and not stmts[j][3]:
                parts.append(stmts[j][1])
                j += 1
            lines.append(" " * ind + ";".join(parts))
            idx = j
    return "\n".join(lines) + "\n"


def main():
    if len(sys.argv) != 3:
        sys.exit("Usage: python minify.py readable.py submission.py")
    with open(sys.argv[1], encoding="utf-8") as f:
        src = f.read()
    out = minify_python(src)
    with open(sys.argv[2], "w", encoding="utf-8", newline="\n") as f:
        f.write(out)
    print(f"{len(out.encode())} bytes")


if __name__ == "__main__":
    main()
