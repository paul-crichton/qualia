#!/usr/bin/env python3
"""
Wave 3 Master Runner (Experiments 26-35) on PaulPC's RTX 4090.
Executes Suite A (Exp 26-29) -> Suite B (Exp 30-31) -> Suite C (Exp 32-35) sequentially.
"""

import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PYTHON = sys.executable

SUITES = [
    ("wave3_suiteA_exp26_to_29", [PYTHON, "-u", str(ROOT / "wave3_unitary_theory" / "run_exp26_to_29.py")]),
    ("wave3_suiteB_exp30_to_31", [PYTHON, "-u", str(ROOT / "wave3_huginn_study" / "run_exp30_to_31.py")]),
    ("wave3_suiteC_exp32_to_35", [PYTHON, "-u", str(ROOT / "wave3_qwen_metacog" / "run_exp32_to_35.py")]),
]


def main() -> None:
    t_all = time.time()
    status = []
    for name, cmd in SUITES:
        print(f"\n==================== STARTING {name} ====================", flush=True)
        t0 = time.time()
        proc = subprocess.run(cmd)
        dur = round(time.time() - t0, 1)
        ok = proc.returncode == 0
        status.append({"suite": name, "ok": ok, "returncode": proc.returncode, "elapsed_sec": dur})
        print(f"==================== FINISHED {name} (ok={ok}, {dur}s) ====================", flush=True)

    out = {"total_elapsed_sec": round(time.time() - t_all, 1), "suites": status}
    (ROOT / "wave3_26_to_35_status.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("\n=== WAVE 3 (EXP 26-35) COMPLETE ===", flush=True)
    print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    main()
