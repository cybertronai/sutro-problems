"""The Rust and independent Python archive decoders must emit the same bytes."""

from hashlib import sha256
from io import BytesIO
import lzma
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

from matmul.submissions.search_64431 import core
from . import archive as A, snapshot as S


def frame(raw, payload=None):
    if payload is None:
        payload = raw
    return f"{sha256(raw).hexdigest()} {len(payload)}\n".encode() + payload


class Snapshot(unittest.TestCase):
    def test_bad_streams(self):
        raw = A.SEED.read_bytes()
        valid = frame(raw)
        for data in [
            valid[:-1],
            valid[:-1] + b"!",
            valid[:64] + b" 1000001\n",
            b"x 2\nhi",
            b"nonsense\n",
        ]:
            with self.assertRaises(ValueError):
                list(S.frames(BytesIO(data)))
        for data in [
            b"",
            b"\x02",
            b"\x01",
            b"\x01" + b"\x07" * 768,
            b"\x01" + b"\x07" * 512 + b"\xff" * 261,
        ]:
            with self.assertRaises(ValueError):
                S.decode(data)
        self.assertEqual(
            list(S.frames(BytesIO(frame(raw, b"\0" + raw)), True)), [(A.SEED_ID, raw)]
        )

    def test_legacy_and_parts(self):
        raw = A.SEED.read_bytes()
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            first = folder / "programs.xz"
            first.write_bytes(lzma.compress(frame(raw)))
            self.assertEqual(S.bodies(folder, {"included": 1}), {A.SEED_ID: raw})
            summary = {"body_parts": 2, "included": 2}
            second = folder / "programs-001.xz"
            second.write_bytes(lzma.compress(frame(raw + b"\n")))
            self.assertEqual(len(S.bodies(folder, summary)), 2)
            second.write_bytes(first.read_bytes())
            with self.assertRaises(ValueError):
                S.bodies(folder, summary)
            for summary in [
                dict(included=1, body_parts=0),
                dict(included=1, body_format="v42"),
            ]:
                with self.assertRaises(ValueError):
                    S.body_files(summary)

    @unittest.skipUnless(
        os.access(S.BINARY, os.X_OK), "Build sutro16 --bin snapshot first"
    )
    def test_equivalent_decoders(self):
        p = core.load(A.SEED)
        tiers = [core.cost(p.assignment[i]) for i in range(len(p.assignment))]
        value = len(tiers)
        p.ops.append(core.Op(value, "copy", (p.outputs[0],)))
        p.outputs = (value, *p.outputs[1:])
        tiers.append(29)
        raw = core.emit(p, core.color_tiers(p, tiers)).encode()
        literal = raw + b"\n"
        inp = frame(raw) + frame(literal)
        packed = subprocess.run(
            [S.BINARY, "--encode"], input=inp, capture_output=True, check=True
        ).stdout
        self.assertEqual(packed.split(b"\n", 1)[1][0], 1)
        self.assertEqual(
            [body for _, body in S.frames(BytesIO(packed), True)], [raw, literal]
        )
        self.assertEqual(
            subprocess.run(
                [S.BINARY, "--decode"], input=packed, capture_output=True, check=True
            ).stdout,
            inp,
        )
        # A corruption can still leave a syntactically valid body.
        altered = packed[:-1] + b"!"
        with self.assertRaises(ValueError):
            list(S.frames(BytesIO(altered), True))
        self.assertNotEqual(
            subprocess.run(
                [S.BINARY, "--decode"], input=altered, capture_output=True
            ).returncode,
            0,
        )
        with tempfile.TemporaryDirectory() as d:
            filename = Path(d) / "programs.xz"
            summary = dict(included=2, body_format=S.SYMBOLIC)
            filename.write_bytes(lzma.compress(packed))
            self.assertEqual(
                S.bodies(filename.parent, summary),
                S.bodies(filename.parent, summary, native=False),
            )

    def test_parent_order(self):
        keys = list("abcdefg")
        programs = [
            dict(sha=k, parent=v)
            for k, v in zip(keys, [None, "a", "a", "b", "b", "d", None])
        ]
        self.assertEqual(S.nearby(programs, set(keys)), list("acbedfg"))


if __name__ == "__main__":
    unittest.main()
