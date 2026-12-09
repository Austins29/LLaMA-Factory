"""Check the published split and the numeric claims the report depends on."""
import csv
from collections import Counter
import json
from pathlib import Path
import unittest

BASE=Path(__file__).resolve().parent


def read(name):
    with (BASE/name).open() as f:
        return list(csv.DictReader(f))


class TestBalance(unittest.TestCase):
    def test_whole_episodes(self):
        rows=read("selection.csv")
        self.assertEqual(len(rows),927)
        self.assertEqual(len({x["episode_id"] for x in rows}),927)
        chosen={r["episode_id"] for r in rows if r["keep"]=="1"}
        self.assertEqual(len(chosen),859)
        self.assertEqual(chosen,{json.loads(r)["episode_id"] for r in (BASE/"candidate.jsonl").read_text().splitlines()})
        train=[r for r in rows if r["split"]=="train"]
        self.assertTrue(all(r["keep"]=="1" for r in rows if r["split"]!="train"))
        scenes=Counter(r["scene"] for r in train)
        goals=Counter(r["goal"] for r in train)
        dropped=[r for r in train if r["keep"]=="0"]
        self.assertEqual(len({r["scene"] for r in dropped}),68)
        self.assertEqual(len(dropped),68)
        self.assertTrue(all(scenes[r["scene"]]>=9 and goals[r["goal"]]>=10 for r in dropped))

    def test_nested(self):
        rows=read("selection.csv")
        previous=set()
        for name,count in (("train_50",5492),("train_75",8241),("train_100",10984)):
            group=[x for x in rows if x[name]=="1"]
            ids={r["episode_id"] for r in group}
            self.assertTrue(previous<ids)
            self.assertEqual(sum(int(r["steps"]) for r in group),count)
            self.assertEqual({r["split"] for r in group},{"train"})
            self.assertTrue(all(r["keep"]=="1" for r in group))
            self.assertEqual(len({r["scene"] for r in group}),78)
            self.assertEqual(len({r["goal"] for r in group}),26)
            previous=ids

    def test_snapshot(self):
        data=read("coverage.csv")
        sets={(r["version"],r["split"]):r for r in data}
        for tag,n in (("original",16384),("clean",16186),("candidate",15000)):
            self.assertEqual(sum(int(r["steps"]) for r in data if r["version"]==tag),n)
        for r in data:
            self.assertEqual(int(r["steps"]),sum(int(r[a]) for a in "FLRD"))
            self.assertEqual(r["n"],r["D"])
        for tag in ("clean","candidate"):
            self.assertEqual(sets[tag,"train"]["first_entry_done"],"6")
            self.assertEqual(sets[tag,"train"]["after_stationary_forward"],"0")
        self.assertEqual(sets["candidate","train"]["steps_if_stop_at_entry"],"7679")
        for dim in ("scene","room","template","moves","goal"):
            rows=[r for r in read("closed_groups.csv") if r["group"]==dim]
            self.assertEqual([sum(int(r[x]) for r in rows) for x in ("n","reach","success","blocked")],[72,31,15,1821])

    def test_input(self):
        for check in json.loads((BASE/"input_check.json").read_text()).values():
            self.assertEqual(check["grids"],[[1,28,28],[1,20,20]])
        samples=json.loads((BASE/"verified.json").read_text())
        self.assertEqual(samples["dimensions"],[320,320])
        self.assertEqual(samples["image_checks"],15000)


if __name__=="__main__":
    unittest.main()
