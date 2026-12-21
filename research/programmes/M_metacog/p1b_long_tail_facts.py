#!/usr/bin/env python3
"""Protocol P1b: P1's privilege-in-compute pipeline on long-tail factual items that the transcript cannot recompute.

    python p1b_long_tail_facts.py [--smoke] [--resume DIR]

Protocol: research/protocols/P1b_long_tail_facts.md. Reuses p1_privilege_compute unchanged; only the item set,
the correctness function and the run name differ.
"""
import json
import sys
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import p1_privilege_compute as P1  # noqa: E402
import p1b_items as I  # noqa: E402

DATA = json.load(open(HERE / "data" / "p1b_items.json", encoding="utf-8"))
P1.T = types.SimpleNamespace(build=lambda n=None: [dict(x) for x in DATA["items"]], correct=I.correct, TRAIN=[], TEST=list(I.FAMILIES))
P1.FACT = set(I.FAMILIES)
P1.PROTOCOL = P1.RESEARCH / "protocols" / "P1b_long_tail_facts.md"
_RR = P1.RunRecorder
P1.RunRecorder = lambda root, exp, protocol, config: _RR(root, exp.replace("P1_privilege", "P1b_longtail"), protocol,
                                                         {**config, "items_unidata": DATA["unidata_version"]})

if __name__ == "__main__":
    P1.main()
