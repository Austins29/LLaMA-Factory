import csv
import gzip
import json
from pathlib import Path
import unittest
from collections import Counter
from recovery_audit import stops, label_rows, RESULT
from diagnostics import log_summary
from replay_train import F,L,R,D
from variants import remove


class Policies(unittest.TestCase):
    def test_requires_both_at_same_step(self):
        rs=[dict(in_range=d,goal_visible=v,expert_action=a,history=[F]*i)
            for i,(d,v,a) in enumerate([(0,1,F),(1,0,F),(0,1,F),(1,1,R),(1,1,D)])]
        self.assertEqual(stops(rs),dict(A=4,B=1,C=3))
        for p in "ABC":
            subset=label_rows(rs,p)
            self.assertEqual(subset[-1]["expert_action"],D)
            self.assertEqual(subset[-1]["history"],rs[stops(rs)[p]]["history"])
            self.assertEqual(sum(r["expert_action"]==D for r in subset),1)
        self.assertEqual(rs[1]["expert_action"],F)

    def test_cannot_hide_premature_stop(self):
        rs=[dict(before=dict(distance=2,visible=False),action=D,blocked=False)]
        for p in "ABC":
            self.assertEqual(log_summary({"a":rs},p)["premature"],1)

    def test_no_credit_after_last_action(self):
        rs=[dict(before=dict(distance=1.6,visible=True),after=dict(distance=1.35),action=F,blocked=False)]
        self.assertEqual(log_summary({"a":rs},"B")["success"],0)

    def test_exact_removal(self):
        traces={"a":[1]*10,"b":[1]*3,"c":[1]*7}
        eps={k:{"scene":"s"} for k in traces}
        self.assertEqual(remove(eps,traces,10,{"a"},5),{"b","c"})
        with self.assertRaises(ValueError):
            remove(eps,traces,6,{"a"},5)


def table(name):
    with (RESULT/name).open() as f:
        return list(csv.DictReader(f))


@unittest.skipUnless((RESULT/"verified.json").exists(),"requires completed data export")
class Snapshot(unittest.TestCase):
    def test_audit_and_relabel(self):
        ep={r["episode"]:r for r in table("episodes.csv")}
        self.assertEqual(len(ep),627)
        self.assertEqual(sum(int(r["A"])+1 for r in ep.values()),10984)
        self.assertEqual(len({r["scene"] for r in ep.values()}),78)
        for p in "ABC":
            count=Counter()
            with gzip.open(RESULT/(p+".jsonl.gz")) as f:
                for line in f:
                    x=json.loads(line)
                    k=x["episode_id"]
                    self.assertEqual(x["step_id"],count[k])
                    count[k]+=1
                    self.assertEqual(x["expert_action"]==D,x["step_id"]==int(ep[k][p]))
            self.assertEqual(count,{k:1+int(r[p]) for k,r in ep.items()})

    def test_windows(self):
        wins=table("windows.csv")
        self.assertEqual(len(wins),len(table("interventions.csv")))
        self.assertEqual([r["kept"] for r in wins if r["segment"]=="aug_204_2"],["0"])
        self.assertFalse(any("aug_204_2/" in r["file"] for r in table("new_images.csv")))
        for row in wins:
            self.assertLessEqual(int(row["kept"]),int(row["full"]))
        names={r["name"]:r for r in table("variants.csv")}
        for g,name in (("collision","M1"),("deviation","M2")):
            wanted=sum(int(x["kept"]) for x in wins if x["kind"]==g)
            self.assertGreater(wanted,0)
            self.assertEqual(int(names[name][g]),wanted)
            self.assertEqual(int(names["M3"][g]),wanted)

    def test_budget_and_controls(self):
        names={r["name"]:r for r in table("variants.csv")}
        for r in names.values():
            self.assertTrue(5000<=int(r["total"])<=15000)
            self.assertEqual(int(r["total"])-int(r["train"]),4016)
            self.assertEqual(int(r["layouts"]),78)
            self.assertEqual(int(r["goals"]),26)
        for p in ("M4","M5"):
            self.assertEqual(names["A_match_"+p]["train"],names[p]["train"])
        for p in ("M0","M1","M2","M3"):
            self.assertEqual(int(names[p]["train"]),10984)
        self.assertEqual(int(names["M0"]["four_forward_F"]),2626)
        self.assertEqual(int(names["M0"]["four_forward"]),3576)
        qa=json.loads((RESULT/"verified.json").read_text())
        self.assertEqual(qa["unchanged_png"],15000)
        self.assertTrue(qa["M0_matches_existing"] and qa["eval_unchanged"])


if __name__=="__main__":
    unittest.main()
