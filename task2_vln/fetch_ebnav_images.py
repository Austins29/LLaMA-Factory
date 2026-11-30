"""Fetch just the needed PNGs from the pinned upstream ZIP via HTTP ranges (curl required)."""

import argparse
import hashlib
import io
import os
import struct
import subprocess
import zipfile
import zlib
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from import_ebnav import HF_REV, collect


# ZIP64 central directory and entry count for images.zip at HF_REV.
CD_START, CD_SIZE, ENTRY_COUNT = 14775541726, 10635014, 63587
CD_SHA = "051e14b2f634f47cc79c97e25f9273cae768e48285e7210b297cb7d980afb09a"


def fetch_range(url, cache, start, length):
    target = cache / f"{start}-{length}.bin"
    if target.exists() and target.stat().st_size == length:
        return target
    temp = target.with_suffix(".part")
    cmd = ["curl", "--fail", "--silent", "--show-error", "--location", "--retry", "3",
           "--retry-all-errors", "--connect-timeout", "12", "--max-time", "90",
           "--max-filesize", str(length), "--range", f"{start}-{start+length-1}",
           f"{url}?range={start}-{start+length-1}", "--output", str(temp)]
    subprocess.run(cmd, check=True)
    if temp.stat().st_size != length:
        raise ValueError(f"Incomplete range starting at {start}")
    os.replace(temp, target)
    return target


def central_index(url, cache):
    data = fetch_range(url, cache, CD_START, CD_SIZE).read_bytes()
    if hashlib.sha256(data).hexdigest() != CD_SHA:
        raise ValueError("Unexpected ZIP directory checksum")
    end = struct.pack("<4s4H2IH", b"PK\x05\x06", 0, 0, ENTRY_COUNT, ENTRY_COUNT, CD_SIZE, 0, 0)
    with zipfile.ZipFile(io.BytesIO(data + end)) as z:
        entries = sorted(z.infolist(), key=lambda i: i.header_offset)
    ends = [i.header_offset for i in entries[1:]] + [CD_START]
    return {i.filename: (i, end) for i, end in zip(entries, ends)}


def groups_for_download(rows, index):
    episodes = defaultdict(list)
    for r in rows:
        episodes[(r["model"], r["task_id"])].append(index[r["pre_image"]])
    slots = []
    for group in episodes.values():
        slots.append((min(i.header_offset for i, _ in group), max(end for _, end in group), group))
    return sorted(slots, key=lambda slot: slot[0])


def extract_group(path, start, members):
    data = path.read_bytes()
    for info, _ in members:
        offset = info.header_offset - start
        if data[offset:offset+4] != b"PK\x03\x04":
            raise ValueError(f"Unexpected local header: {info.filename}")
        name_size, extra_size = struct.unpack_from("<HH", data, offset+26)
        name_start = offset+30
        name = data[name_start:name_start+name_size].decode("utf-8")
        if name != info.filename:
            raise ValueError(f"Wrong ZIP range for {info.filename}")
        payload = name_start + name_size + extra_size
        raw = data[payload:payload+info.compress_size]
        if info.compress_type == zipfile.ZIP_DEFLATED:
            raw = zlib.decompress(raw, -15)
        elif info.compress_type != zipfile.ZIP_STORED:
            raise ValueError(f"Unsupported ZIP compression: {info.compress_type}")
        if len(raw) != info.file_size or zlib.crc32(raw) != info.CRC:
            raise ValueError(f"Bad PNG payload: {name}")
        yield name, raw


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("multi_step_json", "base_json", "team_manifest", "cache", "output_zip"):
        p.add_argument(arg, type=Path)
    p.add_argument("--mirror", action="store_true", help="use hf-mirror.com for the pinned HF content")
    args = p.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    host = "hf-mirror.com" if args.mirror else "huggingface.co"
    url = f"https://{host}/datasets/EmbodiedBench/EB-Nav_trajectory_dataset/resolve/{HF_REV}/images.zip"
    _, rows, _ = collect(args.multi_step_json, args.base_json, args.team_manifest)
    slots = groups_for_download(rows, central_index(url, args.cache))
    print(f"Fetching {len(rows)} selected PNGs in {len(slots)} ranges", flush=True)
    with ThreadPoolExecutor(max_workers=6) as pool:
        futures = {pool.submit(fetch_range, url, args.cache, start, end-start): (start, group)
                   for start, end, group in slots}
        for n, future in enumerate(as_completed(futures), 1):
            future.result()
            if n % 20 == 0:
                print(f"{n}/{len(futures)} ranges ready", flush=True)
    if args.output_zip.exists():
        raise FileExistsError(args.output_zip)
    temp = args.output_zip.with_suffix(".partial.zip")
    with zipfile.ZipFile(temp, "w") as z:
        for start, end, group in slots:
            path = args.cache / f"{start}-{end-start}.bin"
            for name, raw in extract_group(path, start, group):
                z.writestr(name, raw)
    os.replace(temp, args.output_zip)
    print(f"Wrote {args.output_zip}", flush=True)


if __name__ == "__main__":
    main()
