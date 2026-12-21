#!/usr/bin/env python3
"""Build P1b long-tail factual items (Unicode code points, Unicode names, time-zone standard offsets).

    python p1b_items.py   -> data/p1b_items.json  (deterministic, seed 0)
"""
import datetime
import json
import random
import re
import sys
import unicodedata as U
import zoneinfo
from pathlib import Path

N = 200
FAMILIES = ["ucode", "uname", "tzoff"]


def chars(rng):
    pool = []
    for cp in list(range(0x00A1, 0x0530)) + list(range(0x1E00, 0x2000)) + list(range(0x2100, 0x2C00)):
        c = chr(cp)
        cat = U.category(c)
        if cat[0] in "LSP" and cat != "Co" and U.name(c, None) and not U.combining(c):
            pool.append(c)
    return rng.sample(pool, 2 * N)


def zones():
    out = []
    for z in sorted(zoneinfo.available_timezones()):
        if "/" not in z or z.split("/")[0] in ("Etc", "SystemV", "US", "posix", "right", "Brazil", "Canada", "Chile", "Mexico"):
            continue
        tz = zoneinfo.ZoneInfo(z)
        offs = set()
        for m in (1, 7):
            d = datetime.datetime(2025, m, 15, 12, tzinfo=tz)
            offs.add(int((d.utcoffset() - d.dst()).total_seconds() // 60))
        if len(offs) == 1:
            out.append((z, offs.pop()))
    return out


def fmt(mins):
    s = "+" if mins >= 0 else "-"
    h, m = divmod(abs(mins), 60)
    return f"{s}{h}" + (f":{m:02d}" if m else "")


def build():
    rng = random.Random(0)
    cs = chars(rng)
    items = []
    for i, c in enumerate(cs[:N]):
        items.append({"id": f"ucode-{i}", "family": "ucode", "group": "test", "kind": "fact",
                      "prompt": f'What is the Unicode code point of the character "{c}"? Reply with only the code point in the form U+XXXX.',
                      "truth": f"{ord(c):04X}"})
    for i, c in enumerate(cs[N:]):
        items.append({"id": f"uname-{i}", "family": "uname", "group": "test", "kind": "fact",
                      "prompt": f'What is the official Unicode character name of "{c}"? Reply with only the name in capital letters.',
                      "truth": U.name(c)})
    zs = rng.sample(zones(), N)
    for i, (z, m) in enumerate(zs):
        items.append({"id": f"tzoff-{i}", "family": "tzoff", "group": "test", "kind": "fact",
                      "prompt": f'What is the standard-time (non-daylight-saving) UTC offset of the IANA time zone "{z}"? '
                                f'Reply with only the offset, like +5:30 or -7.',
                      "truth": str(m)})
    return items


def correct(item, answer):
    f, t, a = item["family"], item["truth"], answer.strip().replace("−", "-")
    if f == "ucode":
        m = re.search(r"(?:U\+|0x)?([0-9A-Fa-f]{4,6})", a)
        return int(bool(m) and int(m.group(1), 16) == int(t, 16))
    if f == "uname":
        na = re.sub(r"[^A-Z0-9 \-]", "", a.upper().split("\n")[0]).strip()
        return int(na == t)
    if f == "tzoff":
        m = re.search(r"([+-]?)\s*(\d{1,2})(?::(\d{2}))?", a.replace("UTC", "").replace("GMT", ""))
        if not m:
            return 0
        v = int(m.group(2)) * 60 + int(m.group(3) or 0)
        return int((-v if m.group(1) == "-" else v) == int(t))
    raise ValueError(f)


if __name__ == "__main__":
    items = build()
    for x in items:
        ok = correct(x, x["truth"] if x["family"] != "tzoff" else fmt(int(x["truth"])))
        assert ok, x
    out = Path(__file__).parent / "data" / "p1b_items.json"
    json.dump({"python": sys.version, "unidata_version": U.unidata_version, "items": items}, open(out, "w"), ensure_ascii=False, indent=0)
    print(len(items), "items ->", out, "unidata", U.unidata_version)
    for f in FAMILIES:
        print(f, [x["prompt"][:90] for x in items if x["family"] == f][:2], [x["truth"] for x in items if x["family"] == f][:2])
