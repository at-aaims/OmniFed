#!/usr/bin/env python3
"""Summarize NCCL/RCCL watchdog state across the per-rank logs of one TorchTitan client.

Each rank's stderr (from the OmniFed launcher:
$CHECKPOINT_ROOT/debug/job-<JOB>-step-<STEP>-rank-<R>.err) contains lines like

  [rank22]:[E...] [PG ID 6 PG GUID 147(mesh_fsdp) Rank 0] failure detected by watchdog at
  work sequence id: 120 PG status: last enqueued work: 135, last started work: 120
  (_ALLGATHER_BASE), last completed work: 119

"enqueued" means the host has issued the op; "started" means the GPU reached it.
Ranks of the same process-group instance (same PG GUID) should agree. The rank
whose GPU stopped earliest (lowest "started") inside a group is where to look next.

Usage:
  python nccl_status_summary.py $CHECKPOINT_ROOT/debug/job-<JOB>-step-<STEP>-rank-*.err
"""
from __future__ import annotations

import re
import sys
from collections import defaultdict
from pathlib import Path

PG_RE = re.compile(
    r"\[rank(?P<grank>\d+)\]:.*?\[PG ID (?P<pgid>\d+) PG GUID (?P<guid>\d+)\((?P<pgname>[^)]*)\) "
    r"Rank (?P<lrank>\d+)\] failure detected by watchdog at work sequence id: (?P<seq>-?\d+) "
    r"PG status: last enqueued work: (?P<enq>-?\d+), last started work: (?P<start>-?\d+)"
    r"(?: \((?P<startop>[^)]*)\))?, last completed work: (?P<done>-?\d+)"
)
TIMEOUT_RE = re.compile(
    r"\[rank(?P<grank>\d+)\]:.*?Watchdog caught collective operation timeout: "
    r"WorkNCCL\(SeqNum=(?P<seq>\d+), OpType=(?P<op>\w+), NumelIn=(?P<nin>\d+), NumelOut=(?P<nout>\d+)"
)
DUMP_SRC_RE = re.compile(
    r"\[rank(?P<grank>\d+)\]:.*?dump signal due to a collective timeout from "
    r"(?:rank (?P<src>\d+)|(?P<self>this local rank))"
)
STORE_RE = re.compile(r"store->get\('(?P<key>[^']*)'\) got error: wait timeout after (?P<ms>\d+)ms")
STEP_RE = re.compile(r"\[TRAIN STEP\] time_utc=(?P<t>\S+) event=(?P<ev>\w+) .*? rank=(?P<grank>\d+)")
THREAD_RE = re.compile(r"^Thread 0x[0-9a-f]+ \(most recent call first\):")
FRAME_RE = re.compile(r'^\s*File "(?P<file>[^"]*)", line (?P<line>\d+) in ?(?P<fn>\S*)')
RANK_FROM_NAME = re.compile(r"rank-(\d+)\.err$")


def main_thread_frames(lines: list[str], n: int = 4) -> list[str]:
    """Innermost frames of the faulthandler block that contains the worker's main()."""
    blocks: list[list[str]] = []
    cur: list[str] | None = None
    for line in lines:
        if THREAD_RE.match(line):
            cur = []
            blocks.append(cur)
            continue
        if cur is not None:
            m = FRAME_RE.match(line)
            if m:
                cur.append(f"{Path(m['file']).name}:{m['line']} {m['fn']}")
            elif line.strip() and not line.startswith(" "):
                cur = None
    for block in reversed(blocks):
        if any("torchtitan_worker.py" in f for f in block):
            return block[:n]
    return []


def main(paths: list[str]) -> None:
    pg_rows = []
    timeouts = []
    dump_src = defaultdict(set)
    store_timeouts = []
    step_start = {}
    main_frames = {}

    for p in sorted(paths, key=lambda s: int(RANK_FROM_NAME.search(s).group(1)) if RANK_FROM_NAME.search(s) else 0):
        text = Path(p).read_text(errors="replace")
        lines = text.splitlines()
        m = RANK_FROM_NAME.search(p)
        file_rank = int(m.group(1)) if m else None
        for line in lines:
            if (m := PG_RE.search(line)):
                pg_rows.append({k: m[k] for k in m.groupdict()})
            if (m := TIMEOUT_RE.search(line)):
                timeouts.append(m.groupdict())
            if (m := DUMP_SRC_RE.search(line)):
                dump_src[m["src"] or f"{m['grank']} (self)"].add(int(m["grank"]))
            if (m := STORE_RE.search(line)):
                store_timeouts.append((file_rank, m["key"], m["ms"]))
            if (m := STEP_RE.search(line)) and m["ev"] == "start":
                step_start.setdefault(int(m["grank"]), m["t"])
        if file_rank is not None:
            main_frames[file_rank] = main_thread_frames(lines)

    print("== First-step start time per rank ==")
    for r in sorted(step_start):
        print(f"  rank {r:3d}  {step_start[r]}")

    print("\n== Timeout origin (rank whose watchdog fired -> ranks that received its dump signal) ==")
    for src, seen in sorted(dump_src.items(), key=lambda kv: str(kv[0])):
        print(f"  from rank {src}: seen by {sorted(seen)}")

    if store_timeouts:
        print("\n== TCPStore timeouts (rank waited for a peer to create a communicator) ==")
        for r, key, ms in store_timeouts:
            print(f"  rank {r}: key={key} after {int(ms) // 1000}s")

    print("\n== Per process-group instance (GUID): GPU progress per member ==")
    by_guid = defaultdict(list)
    for row in pg_rows:
        by_guid[(row["pgname"], int(row["guid"]))].append(row)
    for (name, guid), rows in sorted(by_guid.items()):
        rows = sorted({(int(r["grank"]), int(r["lrank"])): r for r in rows}.values(),
                      key=lambda r: int(r["grank"]))
        min_start = min(int(r["start"]) for r in rows)
        print(f"  {name} GUID {guid}:")
        for r in rows:
            spread = min_start != max(int(x["start"]) for x in rows)
            flag = "  <-- GPU stopped earliest in this group" if spread and int(r["start"]) == min_start else ""
            print(f"    rank {int(r['grank']):3d} (pg rank {r['lrank']}): enqueued={r['enq']:>4} "
                  f"started={r['start']:>4} ({r['startop'] or '-'}) completed={r['done']:>4}{flag}")

    print("\n== Main-thread innermost frames at abort ==")
    for r in sorted(main_frames):
        if main_frames[r]:
            print(f"  rank {r:3d}: " + " <- ".join(main_frames[r]))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    main(sys.argv[1:])
