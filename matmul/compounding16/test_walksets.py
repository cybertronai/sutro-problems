"""Consistency checks for the offline UI datasets. No archive required."""
import copy
import json
import unittest

from . import studies, cover_study, demand_study, paired_study, twist_study, walksets as w

class TestWalks(unittest.TestCase):
    def test_permutation_cycles(self):
        zeros = [0] * 256
        self.assertEqual(twist_study.analyze(zeros), [0] * 120)
        edges = [0 if i % 17 == 0 else 7 for i in range(256)]
        # Two arcs have negative cost. No transposition has negative cost.
        edges[1], edges[18], edges[32] = -3, -2, 5
        self.assertTrue(all(v > 0 for v in twist_study.analyze(edges)))
        edges[32] -= 1
        with self.assertRaisesRegex(ValueError, "Negative cycle"):
            twist_study.analyze(edges)
        for bad in (zeros[:-1], [1] + zeros[1:], [False] + zeros[1:]):
            with self.assertRaises(ValueError):
                twist_study.analyze(bad)

    def test_permutation_receipts(self):
        rows = json.loads((twist_study.ROOT / "checks.json").read_bytes())
        for data in rows:
            self.assertEqual(len(twist_study.validate(data)["pairs"]), 256)
            for column in ("capacity", "unit", "score", "tied_pairs"):
                bad = copy.deepcopy(data)
                bad["reverse"][column] += 1
                with self.assertRaises(ValueError):
                    twist_study.validate(bad)
            bad = copy.deepcopy(data)
            bad["initial"]["pairs"].pop()
            with self.assertRaises(ValueError):
                twist_study.validate(bad)

    def test_paired_results(self):
        data = paired_study.read()
        key,score=data["forward"]["sha"],data["forward"]["score"]
        check=paired_study.validate(data,key,score)
        self.assertEqual((check["singles"],check["checked"],check["tested"]),(122880,13824000,15091200))
        self.assertEqual(check["proposed"],37)
        for tag in ("prices","charge","checks"):
            self.assertTrue(twist_study.download(check[tag]))
        self.assertIsNone(twist_study.download("0"*64))
        for section,k,value in [
            ("forward","inputs",5), ("reverse","arc_sha256","x"),
            ("checked","pairs",[6912000,6911999]), ("demand","roots",511),
            ("demand","clipped",1), ("demand","charge","x"), ("initial","tested",[]),
            ("final","proposals",[[-1,0,[]]]), ("initial","exact",False)
        ]:
            bad = copy.deepcopy(data)
            bad[section][k] = value
            with self.assertRaises(ValueError):
                paired_study.validate(bad,key,score)

    def test_all_read_dates(self):
        for radius, slack, count in [(3, 669600, 2), (16, 0, 0)]:
            data = demand_study.read(radius)
            key, score = data["base"]["sha"], data["base"]["score"]
            check = demand_study.validate(data, radius, key, score)
            self.assertEqual((score, check["slack"], check["inputs"]), (61572, slack, count))
            for tag in ("prices", "charge", "checks"):
                self.assertTrue(twist_study.download(check[tag]))
            for section, field, value in [
                ("base", "tight", False), ("base", "conditional", True),
                ("base", "charge", 1), ("singles", "unit", 1),
                ("reverse", "roots", 511), ("reverse", "clipped", 1),
                ("reverse", "change", -1), ("reverse", "charge", "x"),
                ("forward", "unit", 1), ("forward", "prices", "x"),
                ("forward", "direction", "demand"), ("forward", "limit", 1),
                ("forward", "states", 0), ("forward", "radius", 2),
            ]:
                bad = copy.deepcopy(data)
                bad[section][field] = value
                with self.assertRaises(ValueError):
                    demand_study.validate(bad, radius, key, score)
        data = demand_study.read(3)
        for tag in ("forward", "reverse"):
            bad = copy.deepcopy(data)
            bad[tag]["violations"][0]["edits"][0][1] = -1
            with self.assertRaises(ValueError):
                demand_study.validate(bad, 3, key, score)
        for tag in ("forward", "reverse"):
            data[tag]["violations"][0]["delta"] -= 1036800
            data[tag]["change"] -= 1036800
        with self.assertRaisesRegex(ValueError, "integer gap"):
            demand_study.validate(data, 3, key, score)

    def test_incomplete_registration(self):
        rows=copy.deepcopy(w.batches()[0])
        seeds=[json.loads(line) for line in (w.LAB/"regions-seeds.jsonl").read_bytes().splitlines()]
        self.assertEqual(len(w.matched(rows,seeds,False)),192)
        with self.assertRaises(ValueError):
            w.matched(rows[1:],seeds,False)
        with self.assertRaises(ValueError):
            w.matched(rows,list(reversed(seeds)),False)
        rows[1]["arms"][1]["region"]=[3328,4096]
        with self.assertRaises(ValueError):
            w.matched(rows,seeds,False)

    def test_mismatch_budget(self):
        rows=copy.deepcopy(w.batches()[0])
        seeds=[json.loads(line) for line in (w.LAB/"regions-seeds.jsonl").read_bytes().splitlines()]
        rows[8]["arms"][0]["windows"]=38*115+1
        with self.assertRaises(ValueError):
            w.matched(rows,seeds,False)

    def test_factors(self):
        rows=copy.deepcopy(w.factors())
        seeds=[json.loads(line) for line in (w.LAB/"factors-seeds.jsonl").read_bytes().splitlines()]
        self.assertEqual(len(w.validate_factors(rows,seeds)),288)
        self.assertEqual(len(w.compact_factors(rows)[0]["arms"]),8)
        with self.assertRaises(ValueError):
            w.validate_factors(rows[:-1],seeds)
        rows[1]["arms"][3]["mask"] ^= 1<<42
        with self.assertRaises(ValueError):
            w.validate_factors(rows,seeds)
        rows[1]["arms"][3]["mask"] ^= 1<<42
        rows[12]["arms"][0]["score"]+=1
        with self.assertRaises(ValueError):
            w.validate_factors(rows,seeds)

    def test_rescans(self):
        rows=copy.deepcopy(w.rechecks())
        seeds=[json.loads(line) for line in (w.LAB/"rescan-seeds.jsonl").read_bytes().splitlines()]
        self.assertEqual(len(w.validate_rechecks(rows,seeds)),300)
        self.assertEqual(len(w.compact_rechecks(rows)),300)
        self.assertEqual([sum(r["cost"]>r["arms"][k]["score"] for r in rows) for k in range(6)], [8,9,10,9,9,9])
        hit=next(a["stats"]["hit"] for row in rows for a in row["arms"] if a["stats"].get("hit"))
        hit["width"]=7
        with self.assertRaises(ValueError):
            w.validate_rechecks(rows,seeds)
        hit["width"]=12
        self.assertEqual(len(w.validate_rechecks(rows,seeds)),300)
        rows[1]["arms"][2]["stats"]["probes"]=967
        with self.assertRaises(ValueError):
            w.validate_rechecks(rows,seeds)

    def test_instant_repairs(self):
        def read():
            return json.loads((w.LAB/"after-edit.json").read_bytes())
        self.assertEqual(len(w.validate_edits(read())["trials"]),3)
        bad=read()
        bad["trials"][0]["recheck"]["hit"]["phase"]="after"
        with self.assertRaises(ValueError):
            w.validate_edits(bad)
        bad=read()
        bad["trials"][2]["after"][2][2][1]+=1
        with self.assertRaises(ValueError):
            w.validate_edits(bad)
        bad=read()
        bad["trials"][1]["before"].pop()
        with self.assertRaises(ValueError):
            w.validate_edits(bad)

    def test_rechecking_changes(self):
        rows=copy.deepcopy(w.turns())
        seeds=[json.loads(line) for line in (w.LAB/"turns-seeds.jsonl").read_bytes().splitlines()]
        self.assertEqual(len(w.validate_turns(rows,seeds)),252)
        self.assertEqual(len(w.compact_turns(rows)[0]["arms"]),5)
        with self.assertRaises(ValueError):
            w.validate_turns(rows[:-1],seeds)
        rows[0]["arms"][2]["stats"]["phases"][1]+=1
        with self.assertRaises(ValueError):
            w.validate_turns(rows,seeds)
        rows[0]["arms"][2]["stats"]["phases"][1]-=1
        hit=next(r["arms"][4]["stats"]["hit"] for r in rows if r["arms"][4]["stats"].get("hit"))
        hit["phase"]="before"
        with self.assertRaises(ValueError):
            w.validate_turns(rows,seeds)
        hit["phase"]="edited"
        hit["start"]=2440
        with self.assertRaises(ValueError):
            w.validate_turns(rows,seeds)

    def test_more_rechecks(self):
        rows=copy.deepcopy(w.turns(True))
        if not rows:
            self.skipTest("The trial has not finished")
        seeds=[json.loads(line) for line in (w.LAB/"ends-seeds.jsonl").read_bytes().splitlines()]
        self.assertEqual(len(w.validate_turns(rows,seeds,True)),640)
        with self.assertRaises(ValueError):
            w.validate_turns(rows[1:],seeds,True)
        rows[0]["arms"][4]["arm"]="turns_random"
        with self.assertRaises(ValueError):
            w.validate_turns(rows,seeds,True)
        rows[0]["arms"][4]["arm"]="turns_edge_random"
        edge=[a["stats"]["hit"] for row in rows for a in row["arms"][3:] if a["stats"].get("hit")]
        self.assertTrue(edge)
        edge[0]["start"]=1703
        with self.assertRaises(ValueError):
            w.validate_turns(rows,seeds,True)

    def test_order_limits(self):
        path=w.LAB/"displacement.jsonl"
        if not path.is_file():
            self.skipTest("The order grid has not finished")
        def read():
            return [json.loads(line) for line in path.read_bytes().splitlines()]
        self.assertEqual(len(studies.validate_orders(read())),4)
        for mutation in (
            lambda x:x.pop(),
            lambda x:x[0].update(parent="0"*64),
            lambda x:x[2]["histogram"].append(0),
            lambda x:x[10].update(terms=True),
            lambda x:x[40].update(radius=31),
            lambda x:x[65]["counts"].update(score=0),
            lambda x:x[12].update(child="not a hash"),
            lambda x:x[17].update(seconds=float("nan")),
        ):
            rows=read()
            mutation(rows)
            with self.assertRaises(ValueError):
                studies.validate_orders(rows)

    def test_price_variants(self):
        rows=copy.deepcopy(w.factors(True))
        if not rows:
            self.skipTest("The price comparison has not finished")
        seeds=[json.loads(line) for line in (w.LAB/"ramps-seeds.jsonl").read_bytes().splitlines()]
        self.assertEqual(len(w.validate_factors(rows,seeds,True)),392)
        self.assertEqual(len(w.compact_factors(rows)[0]["arms"]),3)
        rows[7]["arms"][2]["mask"] ^= 1<<61
        with self.assertRaises(ValueError):
            w.validate_factors(rows,seeds,True)
        rows[7]["arms"][2]["mask"] ^= 1<<61
        rows[9]["arms"][2]["passes"]=20
        with self.assertRaises(ValueError):
            w.validate_factors(rows,seeds,True)

    def test_timings(self):
        def read():
            return json.loads((w.LAB/"native.json").read_bytes())
        self.assertEqual(studies.native_timings(read())["trials"],48)
        for mutation in (
            lambda x:x["runs"].pop(),
            lambda x:x["checks"].update(optimized="f"*64),
            lambda x:x["runs"][42].update(seed=1),
            lambda x:x["runs"][42].update(order=[0,0,1]),
            lambda x:x["runs"][24].update(child="a"*64),
            lambda x:x["runs"][35].update(checked=[0,0,0]),
            lambda x:x["runs"][47].update(checked=[float("inf")]*3),
        ):
            row=read()
            mutation(row)
            with self.assertRaises(ValueError):
                studies.native_timings(row)

    def test_parent_study(self):
        from . import parent_study as sample

        tables = sample.read(sample.version())
        self.assertEqual([x["score"] for x, _ in tables], list(sample.SCORES))
        self.assertEqual(sum(r["evaluations"] for r, _ in tables), 2792)
        for group, rows in tables:
            members = sample.validate(group)
            self.assertEqual(len(members) * 4, group["evaluations"])
            self.assertTrue(any(len(s) == 4 for s in members.values()))
            if rows:
                self.assertEqual(sample.outcomes(group, rows), group["results"])
                broken = copy.deepcopy(rows)
                broken[0]["panels"] = []
                with self.assertRaises(ValueError):
                    sample.outcomes(group, broken)
        good = tables[0][0]
        self.assertEqual([p["windows"] for p in good["panels"]], [69638,76529,23949,109868])
        for name in ("windows", "orders", "tiers"):
            table = copy.deepcopy(good)
            table["panels"][1][name] = 0
            with self.assertRaises(ValueError):
                sample.validate(table)
        table = copy.deepcopy(good)
        table["panels"][3]["parents"][1] = table["panels"][3]["parents"][2]
        with self.assertRaises(ValueError):
            sample.validate(table)

    def test_donor_boundaries(self):
        from . import parent_study as sample
        anchor=sample.read(sample.version())[0][0]
        self.assertEqual([(x["programs"],x["different_prefix"]) for x in anchor["scans"][:2]],[(13946,0),(34734,55030)])
        exact = anchor["scans"][1]
        relaxed = copy.deepcopy(anchor["scans"][2])
        self.assertEqual(relaxed["tier"],2)
        self.assertEqual(relaxed["chain"]["updates"],3913540)
        relaxed["chain"]["decreases"][0] += 1
        with self.assertRaises(ValueError):
            sample.pooled(relaxed, 2, exact)
        axes=anchor["scans"][-4:]
        self.assertEqual([r["symmetry"] for r in axes], ["none", "k", "j", "i"])
        self.assertEqual((axes[-1]["programs"], axes[-1]["chain"]["updates"]), (60779, 3188))
        from . import archive as a
        original={x["band"]: x for x in anchor["scans"][:2]}
        for column, value in (("through", 1), ("shared_hits", 1), ("cheaper", 1), ("symmetry", "x")):
            runs=json.loads((a.HERE / "rust/symmetry.json").read_bytes())
            runs[-1][column]=value
            with self.assertRaises(ValueError):
                sample.equivalent(runs, original)
        wrong=dict(anchor,digest="0"*64)
        with self.assertRaises(ValueError):
            sample.scans(wrong)

    def test_secondary_bound(self):
        from . import parent_study as sample
        from .treeproof import _reduce
        # The second supplier trades the initial expensive lifetime
        # for one extra copy. A skipped copy pays no secondary charge.
        events=[(1,True),(2,False),(3,False),(4,False)]
        fees=[[0]*5,[0,200,200,200,200],[0]*5,[0]*5]
        self.assertEqual(_reduce(events,fees,80,480,3),403)
        self.assertEqual(_reduce(events,fees,80,480,60),440)
        reports=sample.read(sample.version())[0][0]["compact"]
        record=next(x for x in reports if x["sha"].startswith("c10b8388"))
        self.assertEqual(record["minimum_copies_at_score"],2505)
        body=sample.download(record["proof"])
        self.assertEqual(json.loads(body)["ir_sha256"],record["sha"])
        self.assertIsNone(sample.download("0"*64))

    def test_coverage(self):
        for scope in cover_study.SCOPES.values():
            path=cover_study.HERE/scope.filename
            if not path.is_file():
                continue
            def read():
                return json.loads(path.read_bytes())
            with self.subTest(scope=scope.filename):
                self.assertEqual(cover_study.validate(read())["selected"],scope.length)
                row=read()
                row["cases"][0][1]=-1
                with self.assertRaises(ValueError):
                    cover_study.validate(row)
                row=read()
                row["tables"][0]["cost"][1]=None
                with self.assertRaises(ValueError):
                    cover_study.validate(row)
                row=read()
                row["moves_per_input"]=4
                with self.assertRaises(ValueError):
                    cover_study.validate(row)
                row=read()
                row["selected"]=64
                with self.assertRaises(ValueError):
                    cover_study.validate(row)

    def test_isolated_costs(self):
        rows=copy.deepcopy(w.repairs())
        self.assertEqual(len(rows),6)
        rows[3]["summary"]["outcomes"][0]["before"][1]+=1
        with self.assertRaises(ValueError):
            w.validate_repairs(rows)

    def test_omissions(self):
        rows=copy.deepcopy(w.repairs())
        rows[0]["matched"][1]["score"]-=1
        with self.assertRaises(ValueError):
            w.validate_repairs(rows)

    def test_steps(self):
        fresh=lambda:json.loads((w.LAB/"layers.json").read_bytes())
        study=w.validate_layers(fresh())
        self.assertEqual(sum(r[1] for *_,widths in study["rows"] for r in widths),12411)
        self.assertEqual(study["count"],82)
        bad=fresh()
        bad["deep"][1]["phase"]="after"
        with self.assertRaises(ValueError):
            w.validate_layers(bad)
        bad=fresh()
        bad["rows"][22]["widths"][7]["hits"][0]["gain"]+=1
        with self.assertRaises(ValueError):
            w.validate_layers(bad)
        bad=fresh()
        bad["rows"][22]["widths"][7]["hits"][0]["start"]=3921
        with self.assertRaises(ValueError):
            w.validate_layers(bad)

if __name__=="__main__":
    unittest.main()
