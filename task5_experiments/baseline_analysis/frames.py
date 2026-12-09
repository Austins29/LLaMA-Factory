"""Separate start-image compression from cross-render differences, without running a VLM."""
from pathlib import Path
from io import BytesIO
import argparse
import csv
from PIL import Image, ImageChops, ImageStat
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"navgen"))
from constants import JPEG_QUALITY


def mae(a, b):
    return sum(ImageStat.Stat(ImageChops.difference(a,b)).mean)/3


def encode(raw):
    buf = BytesIO()
    raw.save(buf,format="JPEG",quality=JPEG_QUALITY,optimize=True)
    return buf.getvalue()


def compare(split, folder):
    with (ROOT/f"task5_experiments/baseline_analysis/results/final_{split}_indexed.csv").open() as f:
        starts = [x for x in csv.DictReader(f) if x["step"]=="0"]
    rows = []
    for r in starts:
        k = r["episode_id"]
        raw = Image.open(folder/k/"000.png").convert("RGB")
        jpg = (ROOT/"data"/r["image"]).read_bytes()
        archive = Image.open(BytesIO(jpg)).convert("RGB")
        encoded = encode(raw)
        local = Image.open(BytesIO(encoded)).convert("RGB")
        rows.append(dict(split=split,episode_id=k,archive_raw_mae=mae(archive,raw),
                local_codec_mae=mae(local,raw),archive_recoded_mae=mae(archive,local),
                byte_identical=jpg==encoded))
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--heldout",type=Path,required=True)
    p.add_argument("--val",type=Path,required=True)
    a = p.parse_args()
    rows = compare("heldout",a.heldout)+compare("val",a.val)
    with (ROOT/"task5_experiments/baseline_analysis/results/start_frames.csv").open("w",newline="") as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
