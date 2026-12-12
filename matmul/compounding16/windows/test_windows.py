"""Small end-to-end checks for the native window search and parent comparison."""

import os
import random
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from matmul.compounding16 import archive
from matmul.submissions.search_64431 import core

from . import replay, search


class WindowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        search.WORK.mkdir(exist_ok=True, parents=True)
        cls.work = tempfile.TemporaryDirectory(dir=search.WORK)
        cls.exe = Path(cls.work.name) / "search"
        cls.reverse = Path(cls.work.name) / "reverse"
        for binary in (cls.exe, cls.reverse):
            subprocess.run(
                [
                    "g++",
                    "-std=c++20",
                    "-O2",
                    "-DSUTRO_WIDE",
                    "-DSUTRO_CHECK_INCREMENTAL",
                    Path(__file__).with_name(binary.name + ".cpp"),
                    "-o",
                    binary,
                ],
                check=True,
            )
        cls.body = archive.SEED.read_text()
        cls.program = core.parse_ir(cls.body)

    @classmethod
    def tearDownClass(cls):
        cls.work.cleanup()

    def test_packing(self):
        patches = [
            search.Patch(x, y, z, 0, ())
            for x, y, z in [(1, 4, 3), (4, 7, 4), (1, 7, 6), (7, 8, 0)]
        ]
        self.assertEqual(
            [q.saved for q in search.select(patches, random.Random(1))], [3, 4]
        )
        self.assertEqual(
            [q.saved for q in search.select(patches, random.Random(1), 1)], [3, 4, 0]
        )

    def test_first_sweep(self):
        args = {
            "budget": 6000,
            "seed": 721,
            "extra": 0,
            "scratch": 3,
            "jitter": 0,
            "policy": "0,0,0,0",
        }
        windows = [(j, j + 12) for j in range(512, len(self.program.assignment) - 11)]
        rng = random.Random(721)
        rng.shuffle(windows)
        with patch.dict(os.environ, {"SUTRO_WINDOW_ORIGINAL_BOUND": "1"}):
            patches, stats = search.search(self.body, windows, args, 1, self.exe)
        self.assertEqual(stats[0]["tested"], 10490)
        self.assertEqual(stats[0]["winners"], 199)
        chosen = search.select(patches, rng)
        self.assertEqual(len(chosen), 41)
        result = core.verify_ir(search.assemble(self.program, chosen))
        self.assertEqual(result["score"], 61995)
        self.assertEqual(
            result["sha256"],
            "af27abbae1f81604091a1b817df3aa0238a1993b64a11a861f7f8fa04bbda632",
        )

    def test_strict_filter(self):
        args = {
            "budget": 6000,
            "seed": 721,
            "extra": -1,
            "scratch": 3,
            "jitter": 0,
            "policy": "0,0,0,0",
        }
        windows = [(540, 552), (609, 621), (1497, 1509)]
        patches, stats = search.search(self.body, windows, args, 1, self.exe)
        self.assertEqual(stats[0]["winners"], 3)
        chosen = search.select(patches, random.Random(1))
        self.assertEqual(
            core.verify_ir(search.assemble(self.program, chosen))["score"], 62033
        )

    def test_wide_modes(self):
        # Reconstruct each neighborhood in isolation so any capacity error
        # can be attributed to the matching, bridge or forest transition.
        menus = [
            (47, "0,1,55,1,18,0,0,0,0,1,0,0,0,0,6"),
            (22, "0,1,55,1,16,0,0,0,0,5"),
            (20, "0,1,55,1,16,0,0,0,3"),
            (63, "0,1,55,1,0,0,0,0,0,1,11,3"),
            (18, "0,1,55,1,12,0,0,0,0,0,0,0,1"),
            (20, "0,1,55,1,14,0,0,0,0,1,0,0,0,8,7"),
        ]
        for width, policy in menus:
            with self.subTest(width=width, policy=policy):
                cfg = {
                    "budget": 14000,
                    "seed": 768,
                    "extra": 0,
                    "scratch": 3,
                    "jitter": 1,
                    "policy": policy,
                }
                windows = [(i, i + width) for i in range(512, 1112, 11)]
                patches, _ = search.search(self.body, windows, cfg, 1, self.exe)
                self.assertTrue(patches)
                best = max(patches, key=lambda q: q.saved)
                text = search.assemble(self.program, [best])
                actual = core.verify_ir(text)
                self.assertLessEqual(actual["score"], 62036 - best.saved)
                if width in (47, 63):
                    self.assertEqual(len(best.ops), width)
                    self.assertEqual(actual["read_costs"]["mul"], 18650)
                    self.assertEqual(actual["read_costs"]["copy"], 20224)
                if width == 20 and policy.endswith(",8,7"):
                    changed = [
                        q
                        for q in patches
                        if any(
                            v < len(self.program.assignment)
                            and k != core.cost(self.program.assignment[v])
                            for v, _, _, _, k in q.ops
                        )
                    ]
                    self.assertTrue(changed)
                    q = changed[0]
                    self.assertEqual(
                        core.verify_ir(search.assemble(self.program, [q]))["score"],
                        62036 - q.saved,
                    )

    def test_paired_record(self):
        self.assertEqual(len(replay.verify()), 6)

    def test_paid_slots_and_joint_capacity(self):
        cfg = {
            "seed": 1218,
            "budget": 15000,
            "scratch": 3,
            "jitter": 1,
            "extra": 0,
            "policy": "0,1,55,1,15,0,0,0,0,0,0,0,0,8,6,8,1,2,2",
        }
        starts = [604, 624, 656, 680]
        patches, _ = search.search(
            self.body, [(i, i + 20) for i in starts], cfg, 1, self.exe
        )
        self.assertEqual([q.lo for q in patches], starts)
        # A reassigned input and a later-read input copy exercise both
        # sides of the read bill for the exterior.
        self.assertTrue(any(v < 512 for v, _ in patches[2].incoming))
        self.assertTrue(
            any(
                typ == 0
                and v < len(self.program.assignment)
                and k != core.cost(self.program.assignment[v])
                for v, typ, a, b, k in patches[3].ops
            )
        )
        for q in patches:
            res = core.verify_ir(search.assemble(self.program, [q]))
            self.assertEqual(res["score"], 62036 - q.saved)
        # The first two instruction ranges are disjoint, yet their
        # exterior tier reservations conflict. Keep the positive gain.
        with self.assertRaisesRegex(ValueError, "Tier "):
            search.assemble(self.program, patches[:2])
        text, accepted = search.assemble_compatible(self.program, patches[:2])
        self.assertEqual([q.lo for q in accepted], [604])
        self.assertEqual(core.verify_ir(text)["score"], 62035)

    def test_reverse_synthesis(self):
        for mode in (1, 2, 6):
            with self.subTest(mode=mode):
                cfg = {
                    "budget": 30000,
                    "seed": 768,
                    "extra": 0,
                    "scratch": 3,
                    "jitter": 0,
                    "policy": f"0,1,55,1,14,0,0,0,0,{mode}",
                }
                windows = [(i, i + 19) for i in range(512, 1320, 9)]
                patches, _ = search.search(self.body, windows, cfg, 1, self.reverse)
                self.assertTrue(patches)
                chosen = search.select(patches, random.Random(1), 15)
                text, accepted = search.assemble_compatible(self.program, chosen)
                self.assertEqual(chosen, accepted)
                result = core.verify_ir(text)
                self.assertLessEqual(
                    result["score"], 62036 - sum(q.saved for q in chosen)
                )
                if mode == 1:
                    self.assertEqual(result["read_costs"]["mul"], 18650)
                    self.assertEqual(result["read_costs"]["copy"], 20224)
                if mode != 6:
                    self.assertTrue(all(len(q.ops) == 19 for q in chosen))
