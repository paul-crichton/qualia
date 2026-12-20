#!/usr/bin/env python3
"""
Finish remaining SheafMemoryPilot GPU handoff steps:
  1. Record verbatim pilot.py load failure for Gemma-3-27B (AutoModelForCausalLM incompatibility)
  2. Run matched 4-bit NF4 cross-size comparison (7B-4bit vs 27B-4bit vs 32B-4bit no-think)
     with strict 24 GB VRAM cap (no WDDM host-RAM spill, per README no-CPU-offload rule).
"""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
RES.mkdir(parents=True, exist_ok=True)
PY = sys.executable


def find_local_snapshot(model_id: str, cache_root: Path) -> Path:
    repo_dir = "models--" + model_id.replace("/", "--")
    for base in [cache_root / "hub" / repo_dir / "snapshots", cache_root / repo_dir / "snapshots"]:
        if base.exists():
            snaps = [p for p in base.iterdir() if p.is_dir() and (p / "config.json").exists()]
            if snaps:
                return snaps[0]
    raise FileNotFoundError(f"No local snapshot for {model_id}")


def run_cmd(cmd, env):
    p = subprocess.run(cmd, cwd=str(ROOT), env=env, capture_output=True, encoding="utf-8", errors="replace")
    return p.returncode, p.stdout or "", p.stderr or ""


def main():
    t0 = time.time()
    cache_root = Path(os.environ.get("HF_HOME", r"E:\Qualia\hf_cache"))
    env = os.environ.copy()
    env["HF_HOME"] = str(cache_root)
    env["PYTHONIOENCODING"] = "utf-8"

    # 1. Verbatim pilot.py load-failure record for Gemma-3-27B
    gemma_snap = find_local_snapshot("unsloth/gemma-3-27b-it-bnb-4bit", cache_root)
    rc_g, _, err_g = run_cmd([PY, "-u", "pilot.py", "--model-dir", str(gemma_snap), "--trials", "1", "--lengths", "128"], env)
    err_lines = [ln for ln in err_g.splitlines() if ln.strip()][-10:]
    # Sanitize any local path from stderr
    sanitized = [ln.replace(str(gemma_snap), "<LOCAL_GEMMA3_27B_DIR>").replace(str(cache_root), "<HF_CACHE>") for ln in err_lines]
    fail_obj = {
        "model": "unsloth/gemma-3-27b-it-bnb-4bit",
        "revision": gemma_snap.name,
        "status": "load_error" if rc_g != 0 else "ok",
        "rc": rc_g,
        "stderr_tail": "\n".join(sanitized),
    }
    (RES / "verbatim_gemma3_27b_4bit_smoke_error.json").write_text(json.dumps(fail_obj, indent=2), encoding="utf-8")
    print(f"Gemma-3 verbatim smoke check: rc={rc_g}", flush=True)

    # 2. Matched 4-bit NF4 Cross-Size Comparison (strict 24 GB VRAM cap, no WDDM spill)
    matched = {}
    for model_id, slug, extra_flags in [
        ("Qwen/Qwen2.5-7B-Instruct", "matched4bit_qwen25_7b", ["--force-4bit"]),
        ("unsloth/gemma-3-27b-it-bnb-4bit", "matched4bit_gemma3_27b", []),
        ("unsloth/Qwen3-32B-bnb-4bit", "matched4bit_qwen3_32b_nothink", ["--no-think"]),
    ]:
        print(f"\n=== MATCHED 4-BIT (24GB strict): {model_id} ===", flush=True)
        out_p = RES / f"{slug}_pilot.jsonl"
        snap = find_local_snapshot(model_id, cache_root)
        t_m = time.perf_counter()
        cmd = [
            PY, "-u", "run_single_matched_4bit.py",
            "--model-id", model_id,
            "--model-dir", str(snap),
            "--trials", "2",
            "--lengths", "128", "1024", "8192",
            "--out-jsonl", str(out_p),
        ] + extra_flags
        rc_m, _, err_m = run_cmd(cmd, env)
        el = round(time.perf_counter() - t_m, 1)
        rows = [json.loads(x) for x in out_p.read_text(encoding="utf-8").splitlines() if x.strip()] if out_p.exists() else []
        n_ok = sum(1 for r in rows if r.get("status") == "ok")
        n_corr = sum(1 for r in rows if r.get("correct"))
        n_oom = sum(1 for r in rows if r.get("status") == "oom")
        n_ob = sum(1 for r in rows if r.get("status") == "over_budget")
        matched[slug] = {
            "model": model_id,
            "revision": snap.name,
            "rc": rc_m,
            "n_rows": len(rows),
            "ok": n_ok,
            "correct": n_corr,
            "oom": n_oom,
            "over_budget": n_ob,
            "elapsed_sec": el,
        }
        print(f"  Done ({len(rows)} rows | ok={n_ok} corr={n_corr} oom={n_oom} over_budget={n_ob} | {el}s)", flush=True)

    (RES / "matched_4bit_summary.json").write_text(json.dumps({"matched": matched, "elapsed_sec": round(time.time() - t0, 1)}, indent=2), encoding="utf-8")
    print(f"\n=== MATCHED 4-BIT SUITE COMPLETE ({round(time.time() - t0, 1)}s) ===", flush=True)


if __name__ == "__main__":
    main()
