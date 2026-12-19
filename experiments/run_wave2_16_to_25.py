#!/usr/bin/env python3
"""
Wave 2 Master Runner (Experiments 16-25) on PaulPC's RTX 4090.
Executes Suite A (Exp 16-19) -> Suite B (Exp 20-21) -> Suite C (Exp 22-25) sequentially.
"""

import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PYTHON = sys.executable

SUITES = [
    ("wave2_suiteA_exp16_to_19", [PYTHON, "-u", str(ROOT / "wave2_unitary_theory" / "run_exp16_to_19.py")]),
    ("wave2_suiteB_exp20_to_21", [PYTHON, "-u", str(ROOT / "wave2_huginn_study" / "run_exp20_to_21.py")]),
    ("wave2_suiteC_exp22_to_25", [PYTHON, "-u", str(ROOT / "wave2_qwen_metacog" / "run_exp22_to_25.py")]),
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
    (ROOT / "wave2_16_to_25_status.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("\n=== WAVE 2 (EXP 16-25) COMPLETE ===", flush=True)
    print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    main()
