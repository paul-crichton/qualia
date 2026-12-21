#!/usr/bin/env python3
"""Build P1c items: fresh Unicode code-point questions, disjoint from P1b's (seed 1).

    python p1c_items.py  -> data/p1c_items.json
"""
import json
import random
import sys
import unicodedata as U
from pathlib import Path

import p1b_items as B

FAMILIES = ["ucode_common", "ucode_rare"]
N = 300
correct_base = B.correct


def correct(item, answer):
    return correct_base({**item, "family": "ucode"}, answer)


def pool(ranges):
    out = []
    for lo, hi in ranges:
        for cp in range(lo, hi):
            c = chr(cp)
            cat = U.category(c)
            if cat[0] in "LSP" and cat != "Co" and U.name(c, None) and not U.combining(c):
                out.append(c)
    return out


def build():
    old = json.load(open(Path(__file__).parent / "data" / "p1b_items.json", encoding="utf-8"))["items"]
    used = {chr(int(x["truth"], 16)) for x in old if x["family"] == "ucode"}
    used |= {x["prompt"].split('"')[1] for x in old if x["family"] == "uname"}
    rng = random.Random(1)
    common = [c for c in pool([(0x00A1, 0x0530)]) if c not in used]
    rare = [c for c in pool([(0x1E00, 0x2000), (0x2100, 0x2C00)]) if c not in used]
    items = []
    for fam, P in (("ucode_common", common), ("ucode_rare", rare)):
        for i, c in enumerate(rng.sample(P, N)):
            items.append({"id": f"{fam}-{i}", "family": fam, "group": "test", "kind": "fact",
                          "prompt": f'What is the Unicode code point of the character "{c}"? Reply with only the code point in the form U+XXXX.',
                          "truth": f"{ord(c):04X}"})
    return items


if __name__ == "__main__":
    items = build()
    for x in items:
        assert correct(x, "U+" + x["truth"]), x
    out = Path(__file__).parent / "data" / "p1c_items.json"
    json.dump({"python": sys.version, "unidata_version": U.unidata_version, "items": items}, open(out, "w"), ensure_ascii=False, indent=0)
    print(len(items), "->", out)
