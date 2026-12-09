import json
import random
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
for pkg in ("navgen","task3_train","task4_eval"):
    sys.path.insert(0,str(ROOT/pkg))
sys.path.insert(0,str(ROOT/"task5_experiments/evaluation"))
import replanning as gen
import nav_graph as graph
from trace_steps import Trace
from index_predictions import index
from task5_experiments.baseline_analysis.summarize import keyed, order


class Grid:
    """The direct edge to the north always fails. An alternate route exists east."""
    def __init__(self):
        self.controller = SimpleNamespace()
        self.nodes, self.adj = graph.build_graph([dict(x=x,z=z,y=0) for x in (0,0.25) for z in (0,0.25)])
        self.teleports = 0

    def graph(self):
        return self.nodes,self.adj

    def event(self,ok):
        self.controller.last_event = SimpleNamespace(metadata=dict(lastActionSuccess=ok,
           errorMessage="" if ok else "wall",objects=[dict(objectId="chair",visible=True)],
           agent=dict(position=dict(x=self.x,y=0,z=self.z),rotation=dict(y=self.yaw),cameraHorizon=0)))
        return self.controller.last_event

    def teleport(self,p):
        self.teleports += 1
        self.x,self.z,self.yaw = p["x"],p["z"],p["yaw"]
        return self.event(True)

    def step(self,a):
        if a == "MoveAhead":
            if (self.x,self.z,self.yaw) == (0,0,0):
                return self.event(False)
            dx,dz = {0:(0,1),90:(1,0),180:(0,-1),270:(-1,0)}[self.yaw]
            self.x += 0.25*dx
            self.z += 0.25*dz
        else:
            self.yaw = (self.yaw + (90 if a=="RotateRight" else -90))%360
        return self.event(True)

    def capture(self,event):
        return event.metadata["lastActionSuccess"],gen.pose_of(event)


class TestBaseline(unittest.TestCase):
    def replay(self, **kwargs):
        self.env, self.failures = Grid(), []
        return gen.replay(self.env,[(0,0),(0,.25)],dict(x=0,y=0,z=0,yaw=0),
                 dict(objectId="chair",position=dict(x=0,z=.5)),random.Random(42),
                 failures=self.failures,**kwargs)

    def test_replan(self):
        actions, frames, repairs, aligned = self.replay()
        self.assertEqual(len(self.failures),1)
        self.assertEqual(self.env.teleports,1)  # initialization only
        self.assertEqual(actions[0],"RotateRight")
        self.assertEqual(actions.count("MoveAhead"),3)
        self.assertEqual(len(frames),len(actions)+1)
        self.assertFalse(frames[0][0])
        self.assertTrue(aligned)
        self.assertEqual(repairs,0)
        self.assertIn((0,.25),self.env.adj[0,0])

    def test_limit(self):
        self.assertIsNone(self.replay(max_replans=0))
        self.assertEqual(len(self.failures),1)
        self.assertEqual(self.env.teleports,1)

    def test_legacy(self):
        self.assertEqual(self.replay(mode="teleport")[2],1)
        self.assertEqual(self.env.teleports,2)

    def test_disconnected(self):
        a,b,c = (0,0),(0,.25),(0,.5)
        g = {a:[b],b:[a],c:[]}
        self.assertEqual(gen.replan(g,g,a,c,dict(x=0,z=.6)),[a,b])
        self.assertIsNone(gen.replan(g,g,a,c,dict(x=0,z=3)))

    def test_before_after(self):
        img = Image.new("RGB",(4,4))
        sim = SimpleNamespace(event=SimpleNamespace(metadata={"objects":[{"objectId":"x","visible":True,"position":{"x":1,"z":0}}],
                      "errorMessage":"blocked"}),goal_dist=lambda:1)
        with tempfile.TemporaryDirectory() as tmp:
            log = Trace(tmp,dict(episode_id="ep",goal_object_id="x",labels=["RotateRight","Done"]),img)
            state = log.state(sim,{})
            log.add(state,sim,{},img,img,"MoveAhead","MoveAhead",False)
            log.add(state,sim,{},img,img,"Done","Done",None)
            log.finish()
            x,y = map(json.loads,(Path(tmp)/"ep/steps.jsonl").read_text().splitlines())
            self.assertTrue(x["blocked"])
            self.assertEqual(x["after"]["goal_position"],dict(x=1,z=0))
            self.assertEqual(x["rgb_mae"],0)
            self.assertEqual(x["frame_after"],y["frame_after"])
            self.assertIsNone(y["executed_ok"])
            self.assertFalse(y["blocked"])

    def test_order_and_duplicates(self):
        self.assertEqual(order(0,3),"reach_first")
        self.assertEqual(order(2,None),"no_block")
        self.assertEqual(order(5,0),"block_first")
        with self.assertRaises(ValueError):
            keyed([dict(episode_id="x")]*2)

    def test_prediction_alignment(self):
        src = ROOT/"task3_train/saves/final/predict_val/generated_predictions.jsonl"
        self.assertEqual(len(index(ROOT/"data","val",src)),1658)
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp)/"bad.jsonl"
            bad.write_text(src.read_text().splitlines()[0]+"\n")
            with self.assertRaises(ValueError):
                index(ROOT/"data","val",bad)
            item = json.loads(bad.read_text())
            item["prompt"] += "!"
            bad.write_text(json.dumps(item))
            with self.assertRaisesRegex(ValueError,"Unexpected prompt"):
                index(ROOT/"data","val",bad)

    def test_repair_exclusions(self):
        base = ROOT / "task5_experiments/baseline_analysis/results"
        def ids(name):
            return {json.loads(line)["episode_id"] for line in (base/name).read_text().splitlines()}
        import csv
        with (base/"repairs.csv").open() as f:
            repaired = {row["episode_id"] for row in csv.DictReader(f)}
        self.assertEqual(len(repaired), 10)
        self.assertEqual(ids("full.jsonl") - repaired, ids("no_teleport.jsonl"))


if __name__ == "__main__":
    unittest.main()
