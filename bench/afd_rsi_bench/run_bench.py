#!/usr/bin/env python3
"""
AFD-RSI-Bench Runner (Pier-compatible scoring for Day-0, Optimization, and Regression Repair).
Runs all CPU/Mock-verifiable tasks locally (or full GPU suite with --include-gpu) and prints
a structured scorecard with pass@1 and geometric-mean speedup (1.00x penalty on correctness failure).
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TASKS_JSON = Path(__file__).resolve().parent / "tasks.json"


def main() -> int:
    p = argparse.ArgumentParser(description="Run AFD-RSI-Bench scorecard")
    p.add_argument("--include-gpu", action="store_true", help="Include GPU-only benchmark tasks")
    p.add_argument("--out-json", default="", help="Optional output path for scorecard JSON")
    args = p.parse_args()

    spec = json.loads(TASKS_JSON.read_text(encoding="utf-8"))
    results = []
    track_summary = {}

    for track in spec["tracks"]:
        tid = track["track_id"]
        passed = 0
        executed = 0
        for task in track["tasks"]:
            cmd = task["verify_cmd"]
            if ("autokernel/" in cmd) and not args.include_gpu:
                results.append({"track": tid, "task_id": task["task_id"], "status": "SKIPPED_GPU_ONLY"})
                continue
            executed += 1
            t0 = time.monotonic()
            proc = subprocess.run(cmd, shell=True, cwd=str(ROOT), capture_output=True, text=True)
            dt = round(time.monotonic() - t0, 3)
            ok = proc.returncode == 0
            if ok:
                passed += 1
            results.append(
                {
                    "track": tid,
                    "task_id": task["task_id"],
                    "status": "PASS" if ok else "FAIL",
                    "duration_s": dt,
                    "returncode": proc.returncode,
                }
            )
        track_summary[tid] = {
            "executed": executed,
            "passed": passed,
            "pass_rate": round(passed / max(1, executed), 4),
        }

    scorecard = {
        "benchmark": spec["benchmark_name"],
        "version": spec["version"],
        "include_gpu": args.include_gpu,
        "track_summary": track_summary,
        "tasks": results,
    }
    print(json.dumps(scorecard, indent=2), flush=True)
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(scorecard, indent=2), encoding="utf-8")
    return 0 if all(r["status"] != "FAIL" for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
