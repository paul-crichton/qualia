#!/usr/bin/env python3
"""Run pilot_v2.py across all 3 installed 4-bit models (isolated process per model) on RTX 4090."""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results_v2"
RES.mkdir(parents=True, exist_ok=True)
PY = sys.executable


def find_local_snapshot(model_id: str, cache_root: Path) -> Path:
    repo_dir = "models--" + model_id.replace("/", "--")
    for base in [cache_root / "hub" / repo_dir / "snapshots", cache_root / repo_dir / "snapshots"]:
        if base.exists():
            snaps = [p for p in base.iterdir() if p.is_dir() and (p / "config.json").exists()]
            if snaps:
                return snaps[0]
    raise FileNotFoundError(model_id)


def main():
    t0 = time.time()
    cache_root = Path(os.environ.get("HF_HOME", r"E:\Qualia\hf_cache"))
    env = os.environ.copy()
    env["HF_HOME"] = str(cache_root)
    env["PYTHONIOENCODING"] = "utf-8"

    summary = {}
    for model_id, slug, extra in [
        ("Qwen/Qwen2.5-7B-Instruct", "v2_qwen25_7b_4bit", ["--force-4bit"]),
        ("unsloth/gemma-3-27b-it-bnb-4bit", "v2_gemma3_27b_4bit", []),
        ("unsloth/Qwen3-32B-bnb-4bit", "v2_qwen3_32b_4bit_nothink", ["--no-think"]),
    ]:
        print(f"\n=== PILOT V2 (SDPA + 1-Shot Schema): {model_id} ===", flush=True)
        snap = find_local_snapshot(model_id, cache_root)
        out_p = RES / f"{slug}.jsonl"
        t_m = time.perf_counter()
        cmd = [
            PY, "-u", "pilot_v2.py",
            "--model-id", model_id,
            "--model-dir", str(snap),
            "--trials", "3",
            "--lengths", "128", "1024", "8192",
            "--out-jsonl", str(out_p),
        ] + extra
        p = subprocess.run(cmd, cwd=str(ROOT), env=env, capture_output=True, encoding="utf-8", errors="replace")
        el = round(time.perf_counter() - t_m, 1)
        rows = [json.loads(x) for x in out_p.read_text(encoding="utf-8").splitlines() if x.strip()] if out_p.exists() else []
        ok = [r for r in rows if r.get("status") == "ok"]
        sc = sum(1 for r in ok if r.get("strict_correct"))
        pc = sum(1 for r in ok if r.get("parsed_correct"))
        oom = sum(1 for r in rows if r.get("status") == "oom")
        ob = sum(1 for r in rows if r.get("status") == "over_budget")
        summary[slug] = {
            "model": model_id, "revision": snap.name, "rc": p.returncode,
            "rows": len(rows), "ok": len(ok), "strict_correct": sc, "parsed_correct": pc,
            "oom": oom, "over_budget": ob, "elapsed_sec": el,
        }
        print(f"  Done ({len(rows)} rows | ok={len(ok)} strict={sc} parsed={pc} oom={oom} ob={ob} | {el}s)", flush=True)
        if p.returncode != 0:
            print("  STDERR:", "\n".join((p.stderr or "").splitlines()[-6:]), flush=True)

    (RES / "v2_summary.json").write_text(json.dumps({"summary": summary, "elapsed_sec": round(time.time() - t0, 1)}, indent=2), encoding="utf-8")
    print(f"\n=== PILOT V2 SUITE COMPLETE ({round(time.time() - t0, 1)}s) ===", flush=True)


if __name__ == "__main__":
    main()
