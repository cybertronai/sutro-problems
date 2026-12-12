"""Exercise multi-file ordering, cross-chunk references and old exports."""
import gzip
import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

from . import receipts


class IndexedHistory(unittest.TestCase):
    def setUp(self):
        d=tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root=Path(d.name)
        self.path=self.root/"ledger.json.gz"
        self.data=dict(programs=[dict(sha=x,parent=y,note="a → b") for x,y in zip("abcd",(None,"a","a","b"))],
            attempts=[dict(parent=y,child=x) for y,x in [(None,"a"),("a","b"),("b","d"),("b",None),("c","d")]],
            briefs=[dict(parent="d")],sections=[],study_programs=list("abcd"))
        self.info={}

    def test_roundtrip(self):
        original=deepcopy(self.data)
        receipts.dump(self.root,self.data,self.info,2)
        self.assertEqual(self.info["ledger_parts"],3)
        self.assertEqual(original,self.data)
        self.assertEqual(receipts.read(self.path),original)
        self.assertEqual(receipts.read(self.path,self.info),original)
        self.assertEqual(len(receipts.files(self.info)),3)

    def test_legacy(self):
        self.path.write_bytes(gzip.compress(json.dumps(self.data).encode()))
        self.assertEqual(receipts.read(self.path,{}),self.data)
        with self.assertRaises(ValueError):receipts.read(self.path,dict(ledger_format=receipts.FORMAT))

    def test_bad_index(self):
        for j in [-1,False,"2",4,1.5]:
            receipts.dump(self.root,self.data,self.info,2)
            payload=json.loads(gzip.decompress(self.path.read_bytes()))
            payload["attempts"][0]["child"]=j
            self.path.write_bytes(gzip.compress(json.dumps(payload).encode()))
            with self.assertRaises(ValueError):receipts.read(self.path)

    def test_wrong_position(self):
        receipts.dump(self.root,self.data,self.info,2)
        with self.assertRaises(ValueError):receipts.read(self.path,dict(self.info,ledger_parts=1))
        second=self.root/receipts.files(self.info)[1]
        second.write_bytes(self.path.read_bytes())
        with self.assertRaises(ValueError):receipts.read(self.path)
        with self.assertRaises(ValueError):receipts.names(0)


if __name__=="__main__":
    unittest.main()
