"""Run records: never overwrite, always say what code and protocol produced a number."""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import platform
import subprocess
from pathlib import Path
from typing import Any, Dict, Optional


def protocol_hash(path: str | os.PathLike) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def _git(args, cwd) -> Optional[str]:
    try:
        return subprocess.check_output(["git", *args], cwd=cwd, stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return None


class RunRecorder:
    """Writes one directory per run: meta.json, items.jsonl (one line per item), summary.json.

    Directory names are timestamped and creation fails if the directory exists, so results
    are never overwritten (Wave 13 lost results to in-place rewrites).
    """

    def __init__(self, root: str | os.PathLike, experiment: str, protocol: str | os.PathLike, config: Dict[str, Any]):
        root = Path(root)
        stamp = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
        self.dir = root / experiment / stamp
        self.dir.mkdir(parents=True, exist_ok=False)
        repo = Path(__file__).resolve().parents[2]
        self.meta = {
            "experiment": experiment,
            "started": _dt.datetime.now().isoformat(timespec="seconds"),
            "protocol_path": str(protocol),
            "protocol_sha256_16": protocol_hash(protocol),
            "git_commit": _git(["rev-parse", "HEAD"], repo),
            "git_dirty": bool(_git(["status", "--porcelain", "--untracked-files=no"], repo)),
            "host": platform.node(),
            "python": platform.python_version(),
            "config": config,
        }
        self._write_json("meta.json", self.meta)
        self._items = open(self.dir / "items.jsonl", "x", encoding="utf-8")

    def _write_json(self, name: str, obj: Any) -> None:
        with open(self.dir / name, "x", encoding="utf-8") as f:
            json.dump(obj, f, indent=2, default=_jsonable)

    def item(self, **fields: Any) -> None:
        self._items.write(json.dumps(fields, default=_jsonable) + "\n")
        self._items.flush()

    def finish(self, summary: Dict[str, Any]) -> Path:
        self._items.close()
        summary = {**summary, "finished": _dt.datetime.now().isoformat(timespec="seconds")}
        self._write_json("summary.json", summary)
        return self.dir


def _jsonable(o: Any):
    try:
        import numpy as np

        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (np.floating, np.integer, np.bool_)):
            return o.item()
    except ImportError:
        pass
    return str(o)
