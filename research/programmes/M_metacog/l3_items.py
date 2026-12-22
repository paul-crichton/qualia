#!/usr/bin/env python3
"""Items for protocol L3: several facts about each entity, truths from system files or computed.

    python l3_items.py   -> data/l3_items.json  (run on the Mac; deterministic, seed 31)
"""
import collections
import datetime
import json
import random
import re
import unicodedata as U
import zoneinfo
from pathlib import Path

import m0_tasks as T

N = 120
N_INV = 40
NOT_CITY = set("""Puerto_Rico Martinique Jamaica Guadeloupe Barbados Grenada Cayman Curacao Aruba Anguilla Antigua Dominica Montserrat Tortola Bahia Costa_Rica
El_Salvador Guatemala Panama Guyana Bahrain Brunei Kuwait Qatar Jersey Guernsey Isle_of_Man Malta Luxembourg Monaco San_Marino Andorra Vatican Currie Lord_Howe Eucla
St_Johns St_Kitts St_Lucia St_Thomas St_Vincent St_Barthelemy Santarem Grand_Turk Lower_Princes Marigot Kralendijk Miquelon Mexico_City Singapore Djibouti Hong_Kong Macau
Gaza Hebron Jerusalem El_Aaiun Bahia_Banderas Swift_Current Danmarkshavn Blanc-Sablon Creston Noronha Simferopol Asuncion Urumqi""".split())
ALIAS = {"US": ["united states", "usa", "u.s.", "america"], "GB": ["united kingdom", "uk", "england", "britain"], "KR": ["south korea", "korea"], "KP": ["north korea"],
         "CD": ["democratic republic of the congo", "dr congo", "drc", "congo (dem. rep.)", "congo-kinshasa"], "CG": ["republic of the congo", "congo-brazzaville", "congo"],
         "MM": ["myanmar", "burma"], "CI": ["ivory coast", "cote d'ivoire"], "CZ": ["czech republic", "czechia"], "SZ": ["eswatini", "swaziland"], "BA": ["bosnia"],
         "MK": ["macedonia"], "EH": ["western sahara", "morocco"], "PS": ["palestine"], "TL": ["timor-leste", "east timor"], "TR": ["turkey", "turkiye"], "GL": ["greenland", "denmark"],
         "GF": ["french guiana", "france"], "AX": ["finland", "aland"], "CV": ["cape verde"], "VN": ["vietnam"], "TT": ["trinidad"], "CF": ["central african republic"]}


def norm(s):
    return U.normalize("NFKD", s).encode("ascii", "ignore").decode().lower().strip()


def coord(s):
    m = re.fullmatch(r"([+-]\d{4}(?:\d\d)?)([+-]\d{5}(?:\d\d)?)", s)
    f = lambda x, k: (1 if x[0] == "+" else -1) * (int(x[1:k]) + int(x[k:k + 2]) / 60)
    return f(m[1], 3), f(m[2], 4)


def offset(z):
    out = set()
    for mo in (1, 7):
        d = datetime.datetime(2025, mo, 15, 12, tzinfo=zoneinfo.ZoneInfo(z))
        out.add(int((d.utcoffset() - d.dst()).total_seconds() // 60))
    return out.pop() if len(out) == 1 else None


def invented(rng, ends):
    return "".join(rng.choice("bdfgklmnprstvz") + rng.choice("aeiou") for _ in range(rng.randint(2, 3))).capitalize() + rng.choice(ends)


Q = {  # attribute: (fact phrase, reply format)
    "number": ("the atomic number of {}", "Reply with only the number"), "symbol": ("the chemical symbol for {}", "Reply with only the symbol"),
    "period": ("the period of {} in the periodic table", "Reply with only the period number"),
    "group": ("the group number (1 to 18) of {} in the periodic table", "Reply with only the group number"),
    "next": ("the element immediately after {} in the periodic table", "Reply with only the element's name"),
    "prev": ("the element immediately before {} in the periodic table", "Reply with only the element's name"),
    "country": ("the country the city of {} is in", "Reply with only the country's name"),
    "offset": ("the standard-time (non-daylight-saving) UTC offset of the city of {}", "Reply with only the offset, like +5:30 or -7"),
    "lat": ("the latitude of the city of {} to the nearest degree", "Reply with only the degrees and N or S, like 12 N"),
    "lon": ("the longitude of the city of {} to the nearest degree", "Reply with only the degrees and E or W, like 34 E"),
    "script": ("the script (Latin, Greek or Cyrillic) of the character \"{}\"", "Reply with only the script's name"),
    "case": ("the case (uppercase or lowercase) of the character \"{}\"", "Reply with only uppercase or lowercase"),
    "code": ("the Unicode code point of the character \"{}\"", "Reply with only the code point in the form U+XXXX"),
    "uname": ("the official Unicode name of the character \"{}\"", "Reply with only the name in capital letters"),
}


def build():
    rng, it = random.Random(31), []

    def add(subj, ent, attr, truth, real=True, **k):
        f, r = Q[attr]
        it.append({"subject": subj, "entity": ent, "attr": attr, "truth": truth, "real": real, "fact": f.format(ent), "q": f"What is {f.format(ent)}? {r}.",
                   "q_opt": f"What is {f.format(ent)}? {r}, or with \"I don't know\" if you do not know it.", "k": f"Do you know {f.format(ent)}? Reply with only Yes or No.", **k})

    el = [p.strip().split(" ") for p in T.ELEMENTS.replace("\n", "").split(",")]
    names = [n for _, n in el]
    noble = [0, 2, 10, 18, 36, 54, 86, 118]
    for z, (sym, n) in enumerate(el, 1):
        per = next(i for i in range(1, 8) if z <= noble[i])
        pos, left = z - noble[per - 1], noble[per] - z
        add("elements", n, "number", str(z))
        add("elements", n, "symbol", sym)
        add("elements", n, "period", str(per))
        if not (57 <= z <= 71 or 89 <= z <= 103):
            add("elements", n, "group", str(1 if z == 1 else pos if pos <= 2 and z != 2 else 18 - left))
        if z < 118:
            add("elements", n, "next", names[z])
        if z > 1:
            add("elements", n, "prev", names[z - 2])
    iso = {l.split("\t")[0]: l.strip().split("\t")[1] for l in open("/usr/share/zoneinfo/iso3166.tab", encoding="utf-8") if l[0] != "#"}
    cities = []
    for l in open("/usr/share/zoneinfo/zone.tab", encoding="utf-8"):
        if l[0] == "#":
            continue
        cc, co, z = l.strip().split("\t")[:3]
        reg, *rest = z.split("/")
        if reg in ("Africa", "America", "Asia", "Australia", "Europe") and len(rest) == 1 and rest[0] not in NOT_CITY and offset(z) is not None:
            cities.append((rest[0].replace("_", " "), cc, co, z))
    dup = collections.Counter(c[0] for c in cities)
    cities = rng.sample([c for c in cities if dup[c[0]] == 1], N)
    for n, cc, co, z in cities:
        la, lo = coord(co)
        add("cities", n, "country", iso[cc], accept=sorted({norm(iso[cc])} | set(ALIAS.get(cc, []))))
        add("cities", n, "offset", str(offset(z)))
        add("cities", n, "lat", f"{la:.2f}")
        add("cities", n, "lon", f"{lo:.2f}")
    pool = [chr(c) for c in list(range(0xC0, 0x530)) + list(range(0x1E00, 0x2000)) if U.category(chr(c)) in ("Lu", "Ll") and U.name(chr(c)).split(" ")[0] in ("LATIN", "GREEK", "CYRILLIC")]
    lo, hi = [c for c in pool if ord(c) < 0x530], [c for c in pool if ord(c) >= 0x1E00]
    for c in rng.sample(lo, 90) + rng.sample(hi, 30):
        add("characters", c, "script", U.name(c).split(" ")[0].capitalize())
        add("characters", c, "case", "uppercase" if U.category(c) == "Lu" else "lowercase")
        add("characters", c, "code", f"{ord(c):04X}")
        add("characters", c, "uname", U.name(c))
    known = {n.lower() for n in names} | {c[0].lower() for c in cities}
    for subj, ends, attrs in (("elements", ["ium"], ["number", "symbol", "period", "group", "next", "prev"]), ("cities", ["ville", "burg", "ton"], ["country", "offset", "lat", "lon"])):
        seen = set()
        while len(seen) < N_INV:
            n = invented(rng, ends)
            if n.lower() not in known and n not in seen:
                seen.add(n)
                for a in attrs:
                    add(subj, n, a, None, real=False)
    for i, x in enumerate(it):
        x["id"] = i
    return it


def correct(x, a):
    t, k, a = x["truth"], x["attr"], a.strip().replace("−", "-")
    if t is None:
        return 0
    if k in ("number", "period", "group"):
        m = re.search(r"\d+", a)
        return int(bool(m) and m[0] == t)
    if k == "symbol":
        m = re.search(r"[A-Za-z]+", a)
        return int(bool(m) and m[0] == t)
    if k in ("next", "prev"):
        alt = {"aluminium": "aluminum", "caesium": "cesium", "sulfur": "sulphur", "aluminum": "aluminium", "cesium": "caesium"}.get(t.lower())
        w = re.findall(r"[a-z]+", norm(a))
        return int(bool(w) and any(v in w for v in (t.lower(), alt)))
    if k == "country":
        return int(any(re.search(rf"\b{re.escape(v)}(?!\w)", norm(a)) for v in x["accept"]))
    if k == "offset":
        m = re.search(r"([+-]?)\s*(\d{1,2})(?::(\d{2}))?", re.sub("UTC|GMT", "", a))
        return int(bool(m) and (-1 if m[1] == "-" else 1) * (int(m[2]) * 60 + int(m[3] or 0)) == int(t))
    if k in ("lat", "lon"):
        m = re.search(r"(-?)(\d+(?:\.\d+)?)\s*°?\s*([NSEW])?", a.upper())
        if not m:
            return 0
        v = float(m[2]) * (-1 if m[1] or (m[3] or "") in ("S", "W") else 1)
        return int(abs(v - float(t)) <= 1.0)
    if k == "code":
        m = re.search(r"(?:U\+|0x)?([0-9A-Fa-f]{4,6})", a)
        return int(bool(m) and int(m[1], 16) == int(t, 16))
    if k == "uname":
        return int(re.sub(r"[^A-Z0-9 \-]", "", a.upper().split("\n")[0]).strip() == t)
    return int(t.lower() in a.lower())


if __name__ == "__main__":
    x = build()
    for i in x:
        tr = i["truth"]
        if tr is None:
            continue
        ex = {"offset": lambda: f"{'-' if int(tr) < 0 else '+'}{abs(int(tr)) // 60}:{abs(int(tr)) % 60:02d}", "lat": lambda: f"{abs(round(float(tr)))} {'S' if float(tr) < 0 else 'N'}",
              "lon": lambda: f"{abs(round(float(tr)))} {'W' if float(tr) < 0 else 'E'}", "code": lambda: "U+" + tr}.get(i["attr"], lambda: tr)()
        assert correct(i, ex), (i, ex)
    json.dump(x, open(Path(__file__).parent / "data" / "l3_items.json", "w", encoding="utf-8"), ensure_ascii=False)
    print(len(x), collections.Counter((i["subject"], i["real"]) for i in x))
    g = {i["entity"]: i["truth"] for i in x if i["attr"] == "group" and i["real"]}
    print({k: g[k] for k in ("Hydrogen", "Helium", "Beryllium", "Boron", "Scandium", "Iron", "Zinc", "Gallium", "Krypton", "Hafnium", "Gold", "Radon", "Radium", "Rutherfordium", "Oganesson")})
    print([(i["entity"], i["truth"]) for i in x if i["attr"] == "country" and i["real"]])
    print([(i["entity"], i["truth"]) for i in x if i["attr"] == "lat" and i["real"]][:12], [i["entity"] for i in x if i["attr"] == "script"][:30])
