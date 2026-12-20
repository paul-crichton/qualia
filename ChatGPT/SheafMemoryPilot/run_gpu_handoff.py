#!/usr/bin/env python3
"""
RTX 4090 Handoff Orchestrator for ChatGPT/SheafMemoryPilot.
Preserves check.py, memory.py, pilot.py, cpu-result.json, and dry-run.jsonl untouched!
Runs each model in an isolated subprocess (one model per process) and saves all sanitized
raw logs, environment telemetry, and summary tables into `results/`.
"""

import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
import transformers
import numpy as np
import accelerate
from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
RES.mkdir(parents=True, exist_ok=True)
PY = sys.executable


def run_cmd(cmd: List[str], env: Dict[str, str], out_file: Path = None) -> Tuple[int, str, str]:
    proc = subprocess.run(cmd, cwd=str(ROOT), env=env, capture_output=True, text=True)
    if out_file is not None:
        out_file.write_text(proc.stdout, encoding="utf-8")
    return proc.returncode, proc.stdout, proc.stderr


def sanitize_pilot_jsonl(raw_text: str, model_label: str, revision: str) -> List[Dict[str, Any]]:
    rows = []
    for line in raw_text.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        r = json.loads(line)
        r["model"] = model_label
        r["revision"] = revision
        if "peak_allocated" in r:
            r["peak_allocated_mib"] = round(r["peak_allocated"] / (1024 ** 2), 1)
        if "peak_reserved" in r:
            r["peak_reserved_mib"] = round(r["peak_reserved"] / (1024 ** 2), 1)
        rows.append(r)
    return rows


def find_local_snapshot(model_id: str, cache_root: Path) -> Path:
    repo_dir = "models--" + model_id.replace("/", "--")
    for base in [cache_root / "hub" / repo_dir / "snapshots", cache_root / repo_dir / "snapshots"]:
        if base.exists():
            snaps = [p for p in base.iterdir() if p.is_dir() and (p / "config.json").exists()]
            if snaps:
                return snaps[0]
    raise FileNotFoundError(f"No local snapshot with config.json found for {model_id}")


def main() -> None:
    t0 = time.time()
    cache_root = Path(os.environ.get("HF_HOME", r"E:\Qualia\hf_cache"))
    env = os.environ.copy()
    env["HF_HOME"] = str(cache_root)
    env["PYTHONIOENCODING"] = "utf-8"

    # 1. Environment telemetry (sanitized, no private hostnames/paths)
    try:
        import bitsandbytes as bnb
        bnb_ver = bnb.__version__
    except Exception:
        bnb_ver = "unavailable"
    nvsmi = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,driver_version,memory.total,memory.free", "--format=csv,noheader"],
        capture_output=True, text=True,
    ).stdout.strip()
    env_info = {
        "os": f"{platform.system()} {platform.release()}",
        "python": platform.python_version(),
        "gpu_nvidia_smi": nvsmi,
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none",
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "transformers": transformers.__version__,
        "numpy": np.__version__,
        "accelerate": accelerate.__version__,
        "bitsandbytes": bnb_ver,
    }
    print("=== ENV ===", json.dumps(env_info, indent=2), flush=True)
    (RES / "env_info.json").write_text(json.dumps(env_info, indent=2), encoding="utf-8")

    # 2. CPU check & Dry run (exact HANDOFF.md Step 2)
    print("\n=== STEP 2: check.py & pilot.py dry run ===", flush=True)
    rc_chk, out_chk, err_chk = run_cmd([PY, "check.py"], env, RES / "cpu_check_4090.json")
    assert rc_chk == 0, f"check.py failed: {err_chk}"
    print("  check.py OK:", out_chk.strip().replace("\n", " "), flush=True)

    rc_dry, out_dry, err_dry = run_cmd([PY, "pilot.py"], env, RES / "dry_run_4090.jsonl")
    assert rc_dry == 0, f"dry run failed: {err_dry}"
    dry_rows = [json.loads(x) for x in out_dry.splitlines() if x.strip()]
    assert len(dry_rows) == 36 and all(r.get("dry_run") for r in dry_rows), f"Dry run check failed: {len(dry_rows)}"
    print(f"  pilot.py dry run OK: {len(dry_rows)} rows, all dry_run=True", flush=True)

    # 3. Verbatim pilot.py runs (one isolated process per model!)
    verbatim_summary = {}
    for model_id, slug, run_full in [
        ("Qwen/Qwen2.5-7B-Instruct", "verbatim_qwen25_7b_bf16", True),
        ("unsloth/Qwen3-32B-bnb-4bit", "verbatim_qwen3_32b_4bit", True),
        ("unsloth/gemma-3-27b-it-bnb-4bit", "verbatim_gemma3_27b_4bit", False),
    ]:
        print(f"\n=== VERBATIM pilot.py: {model_id} ===", flush=True)
        try:
            snap_path = find_local_snapshot(model_id, cache_root)
            snap = str(snap_path)
            rev = snap_path.name
        except Exception as exc:
            msg = f"Snapshot not found locally: {exc}"
            print("  SKIP:", msg, flush=True)
            verbatim_summary[slug] = {"model": model_id, "status": "not_found", "error": msg}
            continue

        # Smoke test: --trials 1 --lengths 128
        t_sm = time.perf_counter()
        rc_s, out_s, err_s = run_cmd([PY, "-u", "pilot.py", "--model-dir", snap, "--trials", "1", "--lengths", "128"], env)
        if rc_s != 0:
            err_tail = "\n".join(err_s.splitlines()[-8:])
            print(f"  SMOKE FAILED (rc={rc_s}): {err_tail}", flush=True)
            fail_obj = {"model": model_id, "revision": rev, "status": "load_or_run_error", "rc": rc_s, "stderr_tail": err_tail}
            (RES / f"{slug}_smoke_error.json").write_text(json.dumps(fail_obj, indent=2), encoding="utf-8")
            verbatim_summary[slug] = fail_obj
            continue

        s_rows = sanitize_pilot_jsonl(out_s, model_id, rev)
        (RES / f"{slug}_smoke.jsonl").write_text("\n".join(json.dumps(r) for r in s_rows) + "\n", encoding="utf-8")
        print(f"  Smoke OK ({len(s_rows)} rows, {time.perf_counter()-t_sm:.1f}s)", flush=True)

        if run_full:
            t_p = time.perf_counter()
            rc_p, out_p, err_p = run_cmd(
                [PY, "-u", "pilot.py", "--model-dir", snap, "--trials", "2", "--lengths", "128", "1024", "8192"], env
            )
            p_rows = sanitize_pilot_jsonl(out_p, model_id, rev)
            (RES / f"{slug}_pilot.jsonl").write_text("\n".join(json.dumps(r) for r in p_rows) + "\n", encoding="utf-8")
            verbatim_summary[slug] = {
                "model": model_id, "revision": rev, "rc": rc_p,
                "n_rows": len(p_rows), "elapsed_sec": round(time.perf_counter() - t_p, 1),
            }
            print(f"  Full pilot done ({len(p_rows)} rows, {verbatim_summary[slug]['elapsed_sec']}s, rc={rc_p})", flush=True)

    # 4. Matched 4-bit NF4 Cross-Size Comparison (7B-4bit vs 27B-4bit vs 32B-4bit no-think!)
    matched_summary = {}
    for model_id, slug, extra_flags in [
        ("Qwen/Qwen2.5-7B-Instruct", "matched4bit_qwen25_7b", ["--force-4bit"]),
        ("unsloth/gemma-3-27b-it-bnb-4bit", "matched4bit_gemma3_27b", []),
        ("unsloth/Qwen3-32B-bnb-4bit", "matched4bit_qwen3_32b_nothink", ["--no-think"]),
    ]:
        print(f"\n=== MATCHED 4-BIT PILOT: {model_id} ({slug}) ===", flush=True)
        out_p = RES / f"{slug}_pilot.jsonl"
        t_m = time.perf_counter()
        snap_path = find_local_snapshot(model_id, cache_root)
        cmd = [
            PY, "-u", "run_single_matched_4bit.py",
            "--model-id", model_id,
            "--model-dir", str(snap_path),
            "--trials", "2",
            "--lengths", "128", "1024", "8192",
            "--out-jsonl", str(out_p),
        ] + extra_flags
        rc_m, out_m, err_m = run_cmd(cmd, env)
        el = round(time.perf_counter() - t_m, 1)
        n_rows = len([x for x in out_p.read_text(encoding="utf-8").splitlines() if x.strip()]) if out_p.exists() else 0
        matched_summary[slug] = {"model": model_id, "rc": rc_m, "n_rows": n_rows, "elapsed_sec": el}
        if rc_m != 0:
            matched_summary[slug]["stderr_tail"] = "\n".join(err_m.splitlines()[-6:])
        print(f"  Done ({n_rows} rows, {el}s, rc={rc_m})", flush=True)

    summary = {
        "env": env_info,
        "verbatim_runs": verbatim_summary,
        "matched_4bit_runs": matched_summary,
        "total_elapsed_sec": round(time.time() - t0, 1),
    }
    (RES / "handoff_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n=== SHEAF MEMORY PILOT GPU HANDOFF COMPLETE ({summary['total_elapsed_sec']}s) ===", flush=True)


if __name__ == "__main__":
    main()
