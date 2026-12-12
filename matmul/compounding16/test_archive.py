"""Offline checks for attribution, independent scoring, HTTP and recovery."""
from __future__ import annotations

import gzip
import io
import json
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from hashlib import sha256
from pathlib import Path
import sqlite3
import tempfile
import threading
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request,urlopen

from . import archive as A, server
from .freeze import freeze
from .restore import restore
from .verify import verify


class ArchiveCase(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base=Path(tmp.name)
        mock=patch.object(A,'WORK',self.base/'live')
        mock.start()
        self.addCleanup(mock.stop)
        server.CACHE.clear()
        self.addCleanup(server.CACHE.clear)
        A.initialize()
        self.seed=A.fetch(A.SEED_ID)

    def test_seed_and_duplicate(self):
        self.assertEqual(sha256(self.seed).hexdigest(),A.SEED_ID)
        A.initialize()
        r=A.submit(self.seed,A.SEED_ID[:9],"test","Replay an exact duplicate.")
        self.assertEqual((r['score'],r['status']),(62036,'duplicate'))
        d=server.state()
        self.assertEqual(d['seed']['sha'],d['best']['sha'])
        self.assertEqual(d['stats'][0]['duplicates'],1)
        self.assertEqual(len(server.node(A.SEED_ID)['path']),1)
        with A.connect(True) as db:
            self.assertEqual(db.execute('SELECT COUNT(*) FROM programs').fetchone()[0],1)
            with self.assertRaises(sqlite3.OperationalError):db.execute('DELETE FROM attempts')
        with self.assertRaises(ValueError):A.submit(self.seed,None,'test','No parent')
        with self.assertRaises(ValueError):A.submit(self.seed,A.SEED_ID,'../bad','Invalid lane')
        with self.assertRaises(ValueError):A.fetch('a'*64)

    def test_live_counters_are_transient(self):
        import time
        now=time.time()
        jobs=A.WORK/"inflight"
        jobs.mkdir()
        record=dict(sha=A.SEED_ID,score=62036,kind="tree",phase="pricing",started=now-20,
                    moves=490,sites=15,round=3,cuts=451,states=10495)
        import os
        (jobs/f"allocation-{os.getpid()}.json").write_text(json.dumps({**record,"estimate":0}))
        (jobs/"allocation-2.json").write_text("...")
        for i,k in enumerate(("sha","moves","score","kind","started"),3):
            (jobs/f"allocation-{i}.json").write_text(json.dumps({**record,k:-1}))
        with A.connect(True) as db:
            self.assertEqual(server.in_progress(db,now),[record])
            self.assertEqual(server.in_progress(db,now+180),[])
            with patch.object(server,"_live_solver",return_value=True):
                last=(jobs/f"allocation-{os.getpid()}.json").stat().st_mtime
                self.assertEqual(server.in_progress(db,now+180),[{**record,"last_update":last}])
        self.assertEqual(server.state()["inflight"],[record])
        for kind in ("permutations","relays","sum_relay","product_relay","pair_relay","input_relay","fork_relay","many_relay"):
            item = {**record,"kind":kind}
            (jobs/f"allocation-{os.getpid()}.json").write_text(json.dumps({**item,"estimate":0}))
            with A.connect(True) as db:
                self.assertEqual(server.in_progress(db,now),[item])

    def test_tree_check_progress(self):
        import time
        now = time.time()
        jobs=A.WORK/"inflight"
        jobs.mkdir()
        record=dict(sha=A.SEED_ID,kind="reverse",started=now-20,done=11)
        path=jobs/"checks-7001.json"
        path.write_text(json.dumps({**record, "pid":7001, "score":1}))
        for i,k in enumerate(("sha","kind","started","done"),2):
            (jobs/f"checks-{i}.json").write_text(json.dumps({**record,k:-1}))
        (jobs/"checks-fake.json").write_text(json.dumps(record))
        (jobs/"checks-88.json").write_text(json.dumps({**record,"done":513}))
        (jobs/"checks-89.json").write_text(json.dumps({**record,"done":True}))
        (jobs/"checks-90.json").write_text(json.dumps({**record,"sha":"0"*64}))
        (jobs/"checks-91.json").write_text(json.dumps({**record,"kind":"forward"}))
        (jobs/"checks-92.json").write_text("...")
        exe = A.HERE/"packing/target/release/backcheck"
        with A.connect(True) as db, patch.object(Path, "readlink", return_value=exe):
            self.assertEqual(server.live_verifications(db,now),[{**record,"score":62036}])
            self.assertEqual(server.live_verifications(db,now+180000),[])
            path.unlink()
            self.assertEqual(server.live_verifications(db,now),[])

    def test_variable_check_progress(self):
        import time
        now=time.time()
        jobs=A.WORK/"inflight"
        jobs.mkdir()
        record=dict(sha=A.SEED_ID,kind="calendar",started=now-20,done=701,total=1102)
        (jobs/"checks-7001.json").write_text(json.dumps({**record, "score":1}))
        for i,v in enumerate((True, 700, 50_000_001, 12.5, None),2):
            (jobs/f"checks-{i}.json").write_text(json.dumps({**record, "total":v}))
        exe=A.HERE/"packing/target/release/calendar"
        with A.connect(True) as db, patch.object(Path, "readlink", return_value=exe):
            self.assertEqual(server.live_verifications(db,now),[{**record,"score":62036}])

        job=dict(record,kind="rotations",done=25,total=60)
        (jobs/"checks-7001.json").write_text(json.dumps(job))
        exe=A.HERE/"packing/target/release/neighborhoods"
        with A.connect(True) as db, patch.object(Path, "readlink", return_value=exe):
            self.assertEqual(server.live_verifications(db,now),[{**job,"score":62036}])
        with A.connect(True) as db, patch.object(Path,"readlink",return_value=exe.with_name("calendar")):
            self.assertEqual(server.live_verifications(db,now),[])

    def test_adjacent_receipts_cover_every_pair(self):
        rows=server.studies.adjacent_overview(server.studies.swap_study()["parent"])
        self.assertEqual([r["tag"] for r in rows[:2]],["cross","within"])
        self.assertEqual(sum(r["neighbors"] for r in rows[:2]),7935)
        self.assertEqual(sum(r["closed"] for r in rows[:2]),5152)
        self.assertEqual({r["tag"] for r in rows},
                         {"cross","within","cross4","within4","cross16","within16"})
        self.assertEqual(sum(r["neighbors"] for r in rows),sum(7936-d for d in range(1,17)))
        self.assertEqual(sum(r["closed"] for r in rows),47661)
        self.assertEqual(sum(r["revised"] for r in rows),2918)
        self.assertEqual(sum(r["eligible"] for r in rows),5829)
        for group in rows:
            self.assertEqual(group["legal"],group["closed"])
            self.assertGreater(group["floor"],(group["score"]-1)*group["unit"])
        report,_,raw=server.studies.adjacent_data("within")
        doc=json.loads(raw)
        for change in (dict(eligible=0),dict(open=[[1,2]]),dict(radius=0),
                       dict(floor=report["floor"]-1),dict(bounds=report["bounds"][:-1])):
            with self.assertRaises(ValueError):
                server.studies.validate_adjacent(dict(report,**change),doc,True)
        doc["witnesses"][0]["best"]+=1
        with self.assertRaises(ValueError):
            server.studies.validate_adjacent(report,doc,True)

    def test_inspection_table_matches_the_receipts(self):
        study=server.studies.window_study
        compact,table,raw,prices=study.load(3)
        row,doc=json.loads(raw),json.loads(prices)
        self.assertEqual((compact["unique"],compact["revised"]),(16084,3388))
        view=json.loads(table)
        self.assertEqual(len(view["matrix"]),7934)
        self.assertEqual(view["valid"]+view["unchanged"]+view["impossible"],7934*6)
        self.assertTrue(all(choices[0]==0 for choices in view["matrix"]))
        for change in (dict(eligible=0),dict(legal=0),dict(open=[1]),dict(floor=row["floor"]-1),
                       dict(bounds=row["bounds"][:-1])):
            with self.assertRaises(ValueError):
                study.validate_report(3,dict(row,**change),doc)
        doc["witnesses"][0]["best"]+=1
        with self.assertRaises(ValueError):
            study.validate_report(3,row,doc)
        with self.assertRaises(ValueError):
            study.load(17)
        self.assertIsNone(study.progress(compact))
        self.assertEqual(study.overview({"sha":"bad","score":61565}),[])

    def test_rotation_groups(self):
        plan=server.studies.rotation_plan("triples4")
        self.assertEqual(len(plan["groups"]),1966)
        self.assertEqual(sum(r[1] for r in plan["groups"]),17449)
        self.assertEqual(server.studies.rotation_plan("outer8")["cheaper"],25446)
        i=0
        start,n,_=plan["groups"][i]
        row=dict(trial=i,sha=plan["sha"],offset=start,exchanges=n,rotation=True,
                 width=4,radius=2,screen=True,estimate=1.0,rounds=10)
        lines=[row]+[dict(row,first=k+1,active=1,estimate=None,screen_estimate=0.25)
                     for k in range(n)]
        path=self.base/"rotation.jsonl"
        def report(rows):
            path.write_text("".join(json.dumps(r)+"\n" for r in rows)+"{")
            return server.studies.rotation_progress("triples4",((path,len(rows),path.stat().st_size),))
        self.assertEqual(report(lines[:-1])["resolved"],0)
        data=report(lines)
        self.assertEqual((data["resolved"],data["checked"],data["cases"]),(n,1,n))
        with self.assertRaises(ValueError):
            report(lines+[lines[-1]])
        with self.assertRaises(ValueError):
            report([dict(row,offset=37)])

    def test_swap_groups(self):
        report=server.studies.local_swaps()
        groups=report["groups"]
        self.assertEqual(len(groups),489)
        self.assertEqual(sum(r[1] for r in groups),3431)
        self.assertEqual(sum(r[3]==1 for r in groups),487)
        self.assertEqual(sum(r[3]==2 for r in groups),2)
        sample=(A.HERE/"packing/nearby.jsonl").read_text().splitlines()[0]
        path=self.base/"groups.jsonl"
        path.write_text(sample+"\n"+sample[0:30])
        data=server.studies.group_report(path,0)
        self.assertEqual(sum(len(r)>3 for r in data["groups"]),1)
        for i,invalid in enumerate((sample, json.dumps({**json.loads(sample),"sha":"a"*64})),1):
            path.write_text(sample+"\n"+invalid+"\n")
            with self.assertRaises(ValueError):
                server.studies.group_report(path,i)

    def test_bad_output_does_not_create_a_node(self):
        rows=self.seed.splitlines()
        outputs=rows[-1].split(b',')
        outputs[1]=outputs[0]
        rows[-1]=b','.join(outputs)
        result=A.submit(b'\n'.join(rows)+b'\n',A.SEED_ID,'corruption','Alter an output.')
        self.assertEqual(result['status'],'rejected')
        self.assertIsNone(result['sha'])
        self.assertEqual(server.history('state=rejected')['total'],1)
        self.assertEqual(server.state()['best']['score'],62036)

    def test_append_only_dashboard(self):
        cursor=server.Progress()
        self.assertEqual(server.state(cursor)['asof'],0)
        A.submit(self.seed+b'\n',A.SEED_ID,'rust_fake','One new program.')
        d=server.state(cursor)
        self.assertEqual(d['speed']['new_minute'],1)
        A.submit(self.seed,A.SEED_ID,'rust_fake','Duplicate.')
        A.submit(b'',A.SEED_ID,'rust_fake','Bad.')
        updated=server.state(cursor)
        again=server.state(cursor)
        cold=server.state()
        self.assertEqual(d['stats'][0]['total'],1)
        self.assertEqual(updated['speed']['new_minute'],1)
        self.assertEqual(updated['speed']['last_minute'],2)
        self.assertEqual(updated['speed']['minutes'][-1],[2,1])
        self.assertEqual(cursor.speed(updated['now']+620)['last_minute'],0)
        self.assertEqual(updated['ties']['total'],2)
        self.assertEqual(updated['ties']['by_count'],[(2565,2)])
        for field in ('points','stats','speed','asof','step','ties'):
            self.assertEqual(updated[field],cold[field])
            self.assertEqual(updated[field],again[field])

    def test_tied_cost_ranges_reset(self):
        cursor=server.Progress()
        with sqlite3.connect(':memory:') as db:
            db.execute("create table programs(seq integer primary key,sha,operations,costs,score integer)")
            def put(key,count,cost,score):
                db.execute("insert into programs(sha,operations,costs,score) values(?,?,?,?)",
                    (key,json.dumps(dict(copy=count)),json.dumps(dict(copy=cost,add=score-cost,mul=0,output=0)),score))
            put("a",10,8,90)
            first=cursor.ties(db,90)
            put("b",6,9,90)
            put("c",8,5,90)
            before=cursor.ties(db,90)
            self.assertEqual(first["total"],1)
            self.assertEqual(first["ranges"]["copies"][0]["sha"],"a")
            self.assertEqual(before["ranges"]["copies"][0]["sha"],"b")
            self.assertEqual(before["ranges"]["copy"][0]["sha"],"c")
            self.assertEqual(before["ranges"]["add"][0]["sha"],"b")
            self.assertEqual(before["by_count"],[(6,1),(8,1),(10,1)])
            self.assertEqual(before,cursor.ties(db,90))
            put("d",7,8,89)
            self.assertEqual(cursor.ties(db,89)["by_count"],[(7,1)])
            self.assertEqual(before["total"],3)

    def test_large_plot_sampling(self):
        cur=server.Progress()
        for j in range(14000):
            cur.push((4*j+2,100+j,'rust_sim',999 if j==27 else 50,
                      'record' if j==651 else 'accepted','a',60))
        pts=cur.points()
        ids=[p[0] for p in pts]
        self.assertEqual(ids,sorted(set(ids)))
        self.assertIn(28,ids)
        self.assertIn(652,ids)
        self.assertEqual(ids[-101:],list(range(13900,14001)))
        self.assertLessEqual(len(ids),2503)
        self.assertEqual(cur.lanes['rust_sim']['better'],13999)

    def test_concurrent_submission_and_pagination(self):
        # A harmless whitespace change shares exactly one archive node.
        body=self.seed+b'\n'
        def attempt(i):return A.submit(body,A.SEED_ID,"test",f"Candidate number {i}")
        with ThreadPoolExecutor(4) as pool:
            outcomes=list(pool.map(attempt,range(6)))
        self.assertEqual(sum(r['status']=='accepted' for r in outcomes),1)
        self.assertEqual(len(set(x['sha'] for x in outcomes)),1)
        for i in range(26):
            A.submit(b'',A.SEED_ID,'invalid',f'Empty candidate {i}')
        edge=server.state()['asof']
        A.submit(b'',A.SEED_ID,'invalid','After the checkpoint.')
        for page,count in [(1,30),(2,2)]:
            obj=server.history(f'page={page}&asof={edge}')
            self.assertEqual(len(obj['rows']),count)
            self.assertEqual(obj['total'],32)
            self.assertTrue(all(r['seq']<=edge for r in obj['rows']))
        self.assertEqual(server.history("lane=test&state=equal")['total'],1)
        self.assertEqual(server.history("q=62%2C036")['total'],6)
        for pattern in ['page=0','asof=-1','page=-2','page=99&page=2','state=foo','lane=..','q='+'x'*81]:
            with self.assertRaises(ValueError):server.history(pattern)

    def test_verify_restore_and_integrity(self):
        A.submit(self.seed+b'\n',A.SEED_ID,'test','Test a valid branch.')
        A.brief("test","active","A branch in progress.",A.SEED_ID)
        folder=self.base/'export'
        out=self.base/'copy'
        with redirect_stdout(io.StringIO()):
            data=freeze(folder,True)
            verify(folder,True)
            stats=restore(out,folder)
        self.assertEqual(stats['restored_programs'],data['total_programs'])
        with self.assertRaises(FileExistsError):restore(out,folder)
        with patch.object(A,'WORK',out):
            self.assertEqual(A.fetch(A.SEED_ID),self.seed)
            self.assertEqual(server.state()['lanes'][0]['status'],'paused')
            self.assertEqual(server.state()['proofs'][0]['lower'],62036)
        (folder/'leader.ir').write_bytes(b'changed')
        with self.assertRaises((ValueError,AssertionError)):verify(folder)

    def test_http(self):
        http=server.ThreadingHTTPServer(('127.0.0.1',0),server.Handler)
        t=threading.Thread(target=http.serve_forever,args=(.01,),daemon=True)
        t.start()
        self.addCleanup(http.server_close)
        self.addCleanup(t.join,3)
        self.addCleanup(http.shutdown)
        def request(path,method='GET'):
            return urlopen(Request(f'http://127.0.0.1:{http.server_port}'+path,method=method,headers={'Accept-Encoding':'gzip'}),timeout=4)
        with request('/api/state') as r:
            self.assertIn("frame-ancestors 'none'",r.headers['Content-Security-Policy'])
            self.assertEqual(r.headers['Content-Encoding'],'gzip')
            self.assertEqual(json.loads(gzip.decompress(r.read()))['best']['sha'],A.SEED_ID)
        with request('/ir/best.ir') as r:self.assertEqual(self.seed,r.read())
        with request('/ir/'+A.SEED_ID+'.ir','HEAD') as r:
            self.assertEqual(r.read(),b'')
            self.assertEqual(int(r.headers['Content-Length']),len(self.seed))
        for path,method,status in [('/api/node/00','GET',404),('/ir/bad.ir','GET',404),('/../archive.sqlite3','GET',404),
                                  ('/api/state','POST',501),('/api/history?state=%3B','GET',400),('/api/history?page=0','GET',400)]:
            with self.assertRaises(HTTPError) as err:request(path,method)
            self.assertEqual(err.exception.code,status)
            err.exception.close()


if __name__=="__main__":unittest.main()
