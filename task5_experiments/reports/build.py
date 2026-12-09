"""Generate the offline report from the published Task 5 tables and step logs."""
from collections import defaultdict
import csv
import gzip
from html import escape
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "dataset_improvement/results"
BASE = HERE.parent / "dataset_analysis"


def read(path):
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def table(headers, rows):
    head = "".join(f"<th>{escape(h)}</th>" for h in headers)
    body = "".join("<tr>"+"".join(f"<td>{escape(str(v))}</td>" for v in r)+"</tr>" for r in rows)
    return f'<div class="scroll"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def main():
    steps = defaultdict(list)
    actions = {"MoveAhead":"F","RotateRight":"R","RotateLeft":"L","Done":"D"}
    with gzip.open(DATA/"decisions.jsonl.gz") as f:
        for line in f:
            r = json.loads(line)
            steps[r["episode_id"]].append(r)
    episodes = sorted(read(DATA/"episodes.csv"), key=lambda e: (-int(e["visible_wait"]), e["episode"]))
    series = []
    for e in episodes:
        rs = steps[e["episode"]]
        series.append([e["episode"], e["goal"], *[int(e[k]) for k in "ABC"],
                       [round(r["goal_distance"],3) for r in rs], [int(r["goal_visible"]) for r in rs],
                       "".join(actions[r["expert_action"]] for r in rs)])
    assert len(series)==627 and sum(len(s[-1]) for s in series)==10984
    rooms = [r for r in read(BASE/"closed_groups.csv") if r["group"]=="room"]
    screen = (HERE/"template.html.in").read_text(encoding="utf-8")
    parts = {
        "ROOMS":table(["Room","Episodes","Reached","Successful","Blocked episodes","Blocked attempts"],
                      [[r[k] for k in ["value","n","reach","success","blocked_episodes","blocked"]] for r in rooms]),
        "COUNTS":table(["Training room","Episodes","Original A","Distance B","Visible C","B stops outside visibility"],
                      [[r[k] for k in ["value","episodes","A","B","C","B_invisible"]]
                       for r in read(DATA/"groups.csv") if r["group"]=="room"]),
        "LABELS":table(["Rule","Train rows","Done labels","Invisible stops","Mean stop distance","Steps saved (median)"],
                      [[r["policy"],r["train"],r["D"],r["stop_invisible"],f'{float(r["avg_stop_distance"]):.3f} m',r["median_saved"]]
                       for r in read(DATA/"labels.csv")]),
        "RUNS":table(["Experiment","Clean rows","Recovery","Correction","Training","All splits","Done share"],
                     [[r["name"],r["clean"],r["collision"],r["deviation"],r["train"],r["total"],
                       f'{int(r["D"])/int(r["train"]):.1%}'] for r in read(DATA/"variants.csv")]),
        "SERIES":json.dumps(series,separators=(",",":")),
    }
    for key, content in parts.items():
        screen = screen.replace("@@"+key+"@@",content)
    assert "@@" not in screen
    (HERE/"experiments.html").write_text(screen,encoding="utf-8")


if __name__=="__main__":
    main()
