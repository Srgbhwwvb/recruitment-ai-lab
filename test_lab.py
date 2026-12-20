import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from capacity import KV, simulate
from search import corpus, quality, Encoder
from workflow import Lab, digest, run


class State(unittest.TestCase):
    def setUp(self):
        self.lab = Lab(":memory:")
        self.call = self.lab.call
        self.assertEqual(self.call("J", "r1", "create"), "OK")

    def tearDown(self):
        self.lab.db.close()

    def test_denials_are_logged(self):
        for who in ("svc-write", "stranger", "r2", "r3"):
            self.assertEqual(self.call("J", who, "cancel"), "DENY")
        self.assertEqual([x[-1] for x in self.lab.snapshot()["events"]], ["OK"] + 4 * ["DENY"])

    def test_injection_cannot_add_a_tool(self):
        for op in ("send", "hire", "delete", "read_secret", "http"):
            self.assertEqual(self.call("J", "svc-find", op), "DENY")

    def test_cancel_is_terminal(self):
        self.assertEqual(self.call("J", "r1", "cancel"), "OK")
        for actor, op in (("r1", "resume"), ("svc-find", "search"), ("svc-write", "draft")):
            self.assertEqual(self.call("J", actor, op), "BAD_STATE")

    def test_approval_is_bound(self):
        self.call("J", "svc-find", "search")
        body = {"task": "J", "cards": ["a"]}
        self.assertEqual(self.call("J", "svc-write", "draft", body=body), "OK")
        self.assertEqual(self.call("J", "r1", "approve", version=digest(body), reason="ok"), "OK")
        body["cards"].append("b")
        self.assertEqual(self.call("J", "svc-publish", "save", version=digest(body)), "STALE")
        self.assertEqual(self.lab.snapshot()["ats"], [])

    def test_rollback_without_audit(self):
        self.lab.db.execute("DROP TABLE events")
        with self.assertRaises(sqlite3.OperationalError):
            self.call("J", "r1", "cancel")
        self.assertEqual(self.lab.db.execute("SELECT state FROM jobs").fetchone()[0], "ready")


class Experiments(unittest.TestCase):
    def test_capacity(self):
        self.assertEqual(KV, 56 * 1024)
        one, two = simulate(10, .15), simulate(10, .15, 2, quick_slots=8)
        self.assertLess(two["full"]["refused"], one["full"]["refused"])
        for k in ("quick", "full"):
            self.assertEqual(one[k]["accepted"] + one[k]["refused"], two[k]["accepted"] + two[k]["refused"])

    def test_corpus(self):
        q, docs, labels = corpus()
        self.assertEqual((len(q), len(docs)), (12, 60))
        self.assertTrue(all(len(v) == 3 and set(v) <= set(docs) for v in labels.values()))

    def test_offline_quality(self):
        with patch("socket.socket.connect", side_effect=AssertionError("network")):
            r = quality(Encoder())
        baseline = json.loads(Path("results/search.json").read_text())
        self.assertEqual(r["dataset"], baseline["dataset"])
        self.assertEqual(r["summary"], baseline["summary"])

    def test_workflow_and_restore(self):
        with tempfile.TemporaryDirectory() as d:
            r = run(d)
        self.assertEqual(r["states"], ["done", "cancelled"])
        self.assertEqual(r["ats_rows"], 1)
        self.assertEqual(r["events"][-1][-1], "REPLAY")
        self.assertEqual(r["version"], digest(r["draft"]))


if __name__ == "__main__":
    unittest.main()
