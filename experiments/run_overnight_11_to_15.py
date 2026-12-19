#!/usr/bin/env python3
"""
Overnight Master Runner for Experiments 11-15 on PaulPC's RTX 4090.
Runs sequentially in fastest-to-slowest order (Exp 13 -> 12 -> 11 -> 14 -> 15),
catching any individual failure so every remaining experiment still finishes overnight.
"""

import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PYTHON = sys.executable

PIPELINE = [
    ("exp13_hybrid_gauge", [PYTHON, "-u", str(ROOT / "exp13_hybrid_gauge" / "run_exp13.py")]),
    ("exp12_layer_depth_sweep", [PYTHON, "-u", str(ROOT / "exp12_layer_depth_sweep" / "run_exp12.py")]),
    ("exp11_huginn_tension", [PYTHON, "-u", str(ROOT / "exp11_huginn_tension" / "run_exp11.py")]),
    ("exp14_multilayer_steering", [PYTHON, "-u", str(ROOT / "exp14_multilayer_steering" / "run_exp14.py")]),
    ("exp15_unified_stack", [PYTHON, "-u", str(ROOT / "exp15_unified_stack" / "run_exp15.py")]),
]


def main() -> None:
    t_all = time.time()
    status = []
    for name, cmd in PIPELINE:
        print(f"\n==================== STARTING {name} ====================", flush=True)
        t0 = time.time()
        proc = subprocess.run(cmd)
        dur = round(time.time() - t0, 1)
        ok = proc.returncode == 0
        status.append({"experiment": name, "ok": ok, "returncode": proc.returncode, "elapsed_sec": dur})
        print(f"==================== FINISHED {name} (ok={ok}, {dur}s) ====================", flush=True)

    out = {
        "total_elapsed_sec": round(time.time() - t_all, 1),
        "experiments": status,
    }
    out_path = ROOT / "overnight_11_to_15_status.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("\n=== OVERNIGHT BATCH COMPLETE ===", flush=True)
    print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    main()
