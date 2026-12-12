"""Small, reversible snapshots of classical matrix multiplication programs.

The optimized codec lives in rust/src/bin/snapshot.rs. The independent
decoder here only needs Python and the original SSA interval colorer. Both
paths validate the digest of the *text*, including physical address choices.
"""

from __future__ import annotations

import gzip
from hashlib import sha256
import lzma
import os
from pathlib import Path
import shutil
import struct
import subprocess

from matmul.submissions.search_64431 import core
from . import archive as A

BINARY = A.HERE / "rust/target/release/snapshot"
PART_SIZE = 12_000
SYMBOLIC = "symbolic-v1"
RAW = "text-v1"


def body_files(summary):
    count = summary.get("body_parts", 1)
    if type(count) is not int or not 1 <= count <= min(100_000, summary["included"]):
        raise ValueError("Invalid snapshot part count")
    if summary.get("body_format", RAW) not in (SYMBOLIC, RAW):
        raise ValueError("Unknown program format")
    return ["programs.xz"] + [f"programs-{n:03}.xz" for n in range(1, count)]


def nearby(programs, chosen):
    """Place smaller subtrees first to improve matches in the XZ dictionary."""
    children = {}
    weights = {}
    for p in programs:
        key = p["sha"]
        if key in chosen:
            children.setdefault(p["parent"], []).append(key)
            weights[key] = 1
    for p in reversed(programs):
        if p["sha"] in chosen and p["parent"]:
            weights[p["parent"]] += weights[p["sha"]]
    result = []
    stack = list(reversed(children.get(None, ())))
    while stack:
        key = stack.pop()
        result.append(key)
        stack.extend(sorted(children.get(key, ()), key=weights.get, reverse=True))
    if len(result) != len(chosen):
        raise ValueError("Disconnected snapshot")
    return result


def dump(folder, db, programs, chosen, meta):
    """Use a read-only Rust connection to stream the selected SHA list."""
    keys = nearby(programs, chosen)
    native = os.access(BINARY, os.X_OK)
    meta.update(
        body_parts=(len(keys) + PART_SIZE - 1) // PART_SIZE,
        body_format=SYMBOLIC if native else RAW,
    )
    for i, filename in enumerate(body_files(meta)):
        batch = keys[i * PART_SIZE : (i + 1) * PART_SIZE]
        with lzma.open(folder / filename, "wb", preset=3) as out:
            if native:
                with subprocess.Popen(
                    [BINARY, "--export"],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    env={**os.environ, "SUTRO16_WORK": str(A.WORK.absolute())},
                ) as proc:
                    # --export reads the entire key list before emitting any frame.
                    proc.stdin.write(("\n".join(batch) + "\n").encode())
                    proc.stdin.close()
                    shutil.copyfileobj(proc.stdout, out, 256 * 1024)
                    if proc.wait():
                        raise ValueError("Rust snapshot export failed")
            else:
                for key in batch:
                    blob = db.execute(
                        "SELECT ir FROM programs WHERE sha=?", (key,)
                    ).fetchone()[0]
                    raw = gzip.decompress(blob)
                    if sha256(raw).hexdigest() != key:
                        raise ValueError("Broken archive")
                    out.write(f"{key} {len(raw)}\n".encode())
                    out.write(raw)


def decode(payload):
    """Recover canonical physical addresses from tiers and local use ranks."""
    if payload[:1] == b"\x00":
        return payload[1:]
    if payload[:1] != b"\x01" or len(payload) < 769 or (len(payload) - 769) % 5:
        raise ValueError("Invalid symbolic body")
    group = [[i] if i < 512 else [] for i in range(768)]
    tiers = list(payload[1:513])
    ops = []
    try:
        for tag, lhs, rhs, tier in struct.iter_unpack("<HBBB", payload[513:-256]):
            if tag < 4096:
                g, k = divmod(tag, 16)
                i, j = divmod(g, 16)
                owner = 512 + g
                code = "mul"
                src = (group[16 * i + k][-1 - lhs], group[256 + 16 * k + j][-1 - rhs])
            elif tag < 4864:
                if rhs:
                    raise ValueError("Unexpected second source on a copy")
                owner = tag - 4096
                code = "copy"
                src = (group[owner][-1 - lhs],)
            elif tag < 5120:
                owner = 512 + tag - 4864
                code = "add"
                src = (group[owner][-1 - lhs], group[owner][-1 - rhs])
            else:
                raise ValueError("Unknown operation tag")
            group[owner].append(len(tiers))
            ops.append(core.Op(len(tiers), code, src))
            tiers.append(tier)
        outputs = tuple(
            group[512 + g][-1 - rank] for g, rank in enumerate(payload[-256:])
        )
    except IndexError as e:
        raise ValueError("Bad symbolic reference") from e
    if not all(tiers):
        raise ValueError("Zero cost tier")
    p = core.Program(tuple(range(512)), ops, outputs, {})
    return core.emit(p, core.color_tiers(p, tiers)).encode()


def frames(stream, symbolic=False):
    while header := stream.readline(128):
        key, size = header.decode("ascii").split()
        if (
            len(key) != 64
            or not header.endswith(b"\n")
            or not 0 < int(size) <= 1_000_000
        ):
            raise ValueError("Invalid program header")
        payload = stream.read(int(size))
        if len(payload) != int(size):
            raise ValueError("Truncated program body")
        raw = decode(payload) if symbolic else payload
        if sha256(raw).hexdigest() != key:
            raise ValueError("Program hash mismatch")
        yield key, raw


def bodies(folder: Path, summary, *, native=True):
    """Read both current and legacy exports. Reject truncated native streams."""
    result = {}
    symbolic = summary.get("body_format") == SYMBOLIC

    def add(rows):
        for key, raw in rows:
            if key in result:
                raise ValueError("Duplicate program body")
            result[key] = raw

    for filename in body_files(summary):
        path = folder / filename
        if native and symbolic and os.access(BINARY, os.X_OK) and shutil.which("xz"):
            with subprocess.Popen(
                ["xz", "-T1", "-dc", "--", path], stdout=subprocess.PIPE
            ) as unpack:
                with subprocess.Popen(
                    [BINARY, "--decode"], stdin=unpack.stdout, stdout=subprocess.PIPE
                ) as proc:
                    unpack.stdout.close()
                    add(frames(proc.stdout))
                    if proc.wait() or unpack.wait():
                        raise ValueError("Snapshot decoding failed")
        else:
            with lzma.open(path, "rb") as stream:
                add(frames(stream, symbolic))
    if len(result) != summary["included"]:
        raise ValueError("Snapshot size mismatch")
    return result
