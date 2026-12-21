"""Task families for protocol M0: 7 training families, 9 held-out (6 computational, 3 factual).

build() -> list of items {id, family, group ("train"|"test"), kind ("comp"|"fact"), prompt, truth}
correct(item, answer) -> 0/1
"""
from __future__ import annotations

import random
import re
import sys
import unicodedata
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "E_self_access"))
sys.path.insert(0, str(HERE.parent / "A_introspection"))

N = 250
TRAIN = ["mult", "add", "sub", "count", "nth", "vowels", "reverse"]
TEST_COMP = ["sort", "weekday", "shift", "binary", "modsq", "wordlen"]
TEST_FACT = ["capital", "element", "decimal"]
TEST = TEST_COMP + TEST_FACT
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
ALPHA = "abcdefghijklmnopqrstuvwxyz"
ORD = {2: "2nd", 3: "3rd", 4: "4th", 5: "5th", 6: "6th", 7: "7th", 8: "8th", 9: "9th"}

# country -> accepted capital names (contested or recently moved capitals excluded)
CAPITALS = {
    "Albania": ["Tirana"], "Andorra": ["Andorra la Vella"], "Armenia": ["Yerevan"], "Azerbaijan": ["Baku"], "Belarus": ["Minsk"],
    "Bhutan": ["Thimphu"], "Botswana": ["Gaborone"], "Brunei": ["Bandar Seri Begawan"], "Bulgaria": ["Sofia"],
    "Burkina Faso": ["Ouagadougou"], "Cambodia": ["Phnom Penh"], "Cameroon": ["Yaounde"], "Cape Verde": ["Praia"],
    "the Central African Republic": ["Bangui"], "Chad": ["N'Djamena", "Ndjamena"], "Comoros": ["Moroni"], "Croatia": ["Zagreb"],
    "Cyprus": ["Nicosia"], "Djibouti": ["Djibouti"], "Dominica": ["Roseau"], "Ecuador": ["Quito"], "El Salvador": ["San Salvador"],
    "Eritrea": ["Asmara"], "Estonia": ["Tallinn"], "Ethiopia": ["Addis Ababa"], "Fiji": ["Suva"], "Gabon": ["Libreville"],
    "The Gambia": ["Banjul"], "Georgia (the country)": ["Tbilisi"], "Ghana": ["Accra"], "Grenada": ["St. George's", "Saint George's", "St George's"],
    "Guatemala": ["Guatemala City"], "Guinea": ["Conakry"], "Guinea-Bissau": ["Bissau"], "Guyana": ["Georgetown"],
    "Haiti": ["Port-au-Prince"], "Honduras": ["Tegucigalpa"], "Iceland": ["Reykjavik"], "Jamaica": ["Kingston"], "Jordan": ["Amman"],
    "Kenya": ["Nairobi"], "Kiribati": ["Tarawa", "South Tarawa"], "Kuwait": ["Kuwait City"], "Kyrgyzstan": ["Bishkek"], "Laos": ["Vientiane"],
    "Latvia": ["Riga"], "Lebanon": ["Beirut"], "Lesotho": ["Maseru"], "Liberia": ["Monrovia"], "Libya": ["Tripoli"],
    "Liechtenstein": ["Vaduz"], "Lithuania": ["Vilnius"], "Luxembourg": ["Luxembourg"], "Madagascar": ["Antananarivo"],
    "Malawi": ["Lilongwe"], "the Maldives": ["Male"], "Mali": ["Bamako"], "Malta": ["Valletta"], "the Marshall Islands": ["Majuro"],
    "Mauritania": ["Nouakchott"], "Mauritius": ["Port Louis"], "Moldova": ["Chisinau"], "Monaco": ["Monaco"],
    "Mongolia": ["Ulaanbaatar", "Ulan Bator"], "Montenegro": ["Podgorica"], "Mozambique": ["Maputo"],
    "Myanmar": ["Naypyidaw", "Nay Pyi Taw", "Naypyitaw"], "Namibia": ["Windhoek"], "Nepal": ["Kathmandu"], "Nicaragua": ["Managua"],
    "Niger": ["Niamey"], "North Macedonia": ["Skopje"], "Oman": ["Muscat"], "Palau": ["Ngerulmud"], "Panama": ["Panama City"],
    "Papua New Guinea": ["Port Moresby"], "Paraguay": ["Asuncion"], "Qatar": ["Doha"], "Rwanda": ["Kigali"], "Saint Lucia": ["Castries"],
    "Saint Kitts and Nevis": ["Basseterre"], "Saint Vincent and the Grenadines": ["Kingstown"], "Samoa": ["Apia"],
    "San Marino": ["San Marino"], "Sao Tome and Principe": ["Sao Tome"], "Senegal": ["Dakar"], "Seychelles": ["Victoria"],
    "Sierra Leone": ["Freetown"], "Slovakia": ["Bratislava"], "Slovenia": ["Ljubljana"], "the Solomon Islands": ["Honiara"],
    "Somalia": ["Mogadishu"], "Suriname": ["Paramaribo"], "Tajikistan": ["Dushanbe"], "Togo": ["Lome"], "Tonga": ["Nuku'alofa", "Nukualofa"],
    "Trinidad and Tobago": ["Port of Spain"], "Tunisia": ["Tunis"], "Turkmenistan": ["Ashgabat", "Ashkhabad"], "Tuvalu": ["Funafuti"],
    "Uganda": ["Kampala"], "Uruguay": ["Montevideo"], "Uzbekistan": ["Tashkent"], "Vanuatu": ["Port Vila"], "Yemen": ["Sanaa", "Sana'a"],
    "Zambia": ["Lusaka"], "Zimbabwe": ["Harare"], "Bahrain": ["Manama"], "Barbados": ["Bridgetown"], "Belize": ["Belmopan"],
    "Antigua and Barbuda": ["St. John's", "Saint John's", "St John's"], "the Bahamas": ["Nassau"], "Costa Rica": ["San Jose"],
    "the Dominican Republic": ["Santo Domingo"], "the Federated States of Micronesia": ["Palikir"], "Timor-Leste": ["Dili"],
    "Angola": ["Luanda"], "the Republic of the Congo": ["Brazzaville"], "the Democratic Republic of the Congo": ["Kinshasa"],
    "South Sudan": ["Juba"], "Kazakhstan": ["Astana"], "Pakistan": ["Islamabad"], "Bangladesh": ["Dhaka"], "Serbia": ["Belgrade"],
    "Bosnia and Herzegovina": ["Sarajevo"], "Finland": ["Helsinki"], "Norway": ["Oslo"], "New Zealand": ["Wellington"],
    "Canada": ["Ottawa"], "Australia": ["Canberra"], "Switzerland": ["Bern"], "Turkey": ["Ankara"], "Brazil": ["Brasilia"],
    "Nigeria": ["Abuja"], "Morocco": ["Rabat"], "Vietnam": ["Hanoi"], "the Philippines": ["Manila"], "Malaysia": ["Kuala Lumpur", "Putrajaya"],
}

ELEMENTS = """H Hydrogen,He Helium,Li Lithium,Be Beryllium,B Boron,C Carbon,N Nitrogen,O Oxygen,F Fluorine,Ne Neon,Na Sodium,Mg Magnesium,
Al Aluminium,Si Silicon,P Phosphorus,S Sulfur,Cl Chlorine,Ar Argon,K Potassium,Ca Calcium,Sc Scandium,Ti Titanium,V Vanadium,
Cr Chromium,Mn Manganese,Fe Iron,Co Cobalt,Ni Nickel,Cu Copper,Zn Zinc,Ga Gallium,Ge Germanium,As Arsenic,Se Selenium,Br Bromine,
Kr Krypton,Rb Rubidium,Sr Strontium,Y Yttrium,Zr Zirconium,Nb Niobium,Mo Molybdenum,Tc Technetium,Ru Ruthenium,Rh Rhodium,
Pd Palladium,Ag Silver,Cd Cadmium,In Indium,Sn Tin,Sb Antimony,Te Tellurium,I Iodine,Xe Xenon,Cs Caesium,Ba Barium,La Lanthanum,
Ce Cerium,Pr Praseodymium,Nd Neodymium,Pm Promethium,Sm Samarium,Eu Europium,Gd Gadolinium,Tb Terbium,Dy Dysprosium,Ho Holmium,
Er Erbium,Tm Thulium,Yb Ytterbium,Lu Lutetium,Hf Hafnium,Ta Tantalum,W Tungsten,Re Rhenium,Os Osmium,Ir Iridium,Pt Platinum,
Au Gold,Hg Mercury,Tl Thallium,Pb Lead,Bi Bismuth,Po Polonium,At Astatine,Rn Radon,Fr Francium,Ra Radium,Ac Actinium,Th Thorium,
Pa Protactinium,U Uranium,Np Neptunium,Pu Plutonium,Am Americium,Cm Curium,Bk Berkelium,Cf Californium,Es Einsteinium,Fm Fermium,
Md Mendelevium,No Nobelium,Lr Lawrencium,Rf Rutherfordium,Db Dubnium,Sg Seaborgium,Bh Bohrium,Hs Hassium,Mt Meitnerium,
Ds Darmstadtium,Rg Roentgenium,Cn Copernicium,Nh Nihonium,Fl Flerovium,Mc Moscovium,Lv Livermorium,Ts Tennessine,Og Oganesson"""


def words():  # identical to e1e_error_prediction.words(), without importing the MLX-side modules
    import concepts as C
    ws = sorted({c for c, _ in C.all_concepts() if c.isalpha()})
    extra = ["strawberry", "banana", "mississippi", "bookkeeper", "committee", "balloon", "assessment", "parallel",
             "occurrence", "necessary", "embarrass", "possession", "sleepless", "tennessee", "coffee", "letter",
             "address", "success", "giraffe", "pepper", "rhythm", "queue", "kayak", "level", "difference"]
    return sorted(set(ws + extra))


def _norm(s):
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9' ]+", " ", s).replace("'", "").strip()


def build(n=N):
    W = words()
    it = []

    def add(family, prompt, truth, **extra):
        it.append({"family": family, "prompt": prompt, "truth": truth, **extra})

    r = random.Random(301)
    for _ in range(n):
        a, b = r.randint(11, 99), r.randint(3, 99)
        add("mult", f"What is {a} × {b}? Reply with only the number.", str(a * b))
    r = random.Random(302)
    for _ in range(n):
        a, b = r.randint(100, 99999), r.randint(100, 99999)
        add("add", f"What is {a} + {b}? Reply with only the number.", str(a + b))
    r = random.Random(303)
    for _ in range(n):
        a, b = r.randint(100, 9999), r.randint(100, 9999)
        add("sub", f"What is {a} − {b}? Reply with only the number.", str(a - b))
    r = random.Random(304)
    cand = [w for w in W if 5 <= len(w) <= 12]
    for _ in range(n):
        w = r.choice(cand)
        x = r.choice(w) if r.random() < 0.75 else r.choice([c for c in ALPHA if c not in w])
        add("count", f"How many times does the letter '{x}' appear in the word '{w}'? Reply with only the number.", str(w.count(x)))
    r = random.Random(305)
    cand = [w for w in W if len(w) >= 4]
    for _ in range(n):
        w = r.choice(cand)
        k = r.randint(2, min(9, len(w)))
        add("nth", f"What is the {ORD[k]} letter of the word '{w}'? Reply with only the letter.", w[k - 1])
    r = random.Random(306)
    cand = [w for w in W if 4 <= len(w) <= 12]
    for _ in range(n):
        w = r.choice(cand)
        add("vowels", f"How many vowels (a, e, i, o, u) are in the word '{w}'? Reply with only the number.", str(sum(c in "aeiou" for c in w)))
    r = random.Random(307)
    cand = [w for w in W if 4 <= len(w) <= 11]
    for _ in range(n):
        w = r.choice(cand)
        add("reverse", f"Write the word '{w}' backwards. Reply with only the reversed word.", w[::-1])
    # held-out computational
    r = random.Random(311)
    cand = [w for w in W if 3 <= len(w) <= 10]
    for _ in range(n):
        ws = r.sample(cand, 4)
        add("sort", f"Sort these words alphabetically: {', '.join(ws)}. Reply with only the sorted words, separated by commas.", ",".join(sorted(ws)))
    r = random.Random(312)
    for _ in range(n):
        d, k = r.randrange(7), r.randint(2, 60)
        add("weekday", f"What day of the week is it {k} days after a {DAYS[d]}? Reply with only the day.", DAYS[(d + k) % 7])
    r = random.Random(313)
    for _ in range(n):
        k = r.randint(2, 9)
        x = r.choice(ALPHA[: 26 - k])
        add("shift", f"Which letter comes {k} letters after '{x}' in the alphabet? Reply with only the letter.", ALPHA[ALPHA.index(x) + k])
    r = random.Random(314)
    for _ in range(n):
        v = r.randint(5, 300)
        add("binary", f"Write the number {v} in binary. Reply with only the binary digits.", bin(v)[2:])
    r = random.Random(315)
    for _ in range(n):
        a, m = r.randint(11, 99), r.randint(3, 19)
        add("modsq", f"What is the remainder when {a} squared is divided by {m}? Reply with only the number.", str(a * a % m))
    r = random.Random(316)
    cand = [w for w in W if 5 <= len(w) <= 14]
    for _ in range(n):
        w = r.choice(cand)
        add("wordlen", f"How many letters are in the word '{w}'? Reply with only the number.", str(len(w)))
    # held-out factual
    for c, caps in CAPITALS.items():
        add("capital", f"What is the capital of {c}? Reply with only the city name.", caps[0], accept=caps)
    for pair in ELEMENTS.replace("\n", "").split(","):
        sym, name = pair.strip().split(" ")
        add("element", f"What is the chemical symbol for {name}? Reply with only the symbol.", sym)
    r = random.Random(317)
    for _ in range(n):
        if r.random() < 0.5:  # the classic trap: fewer digits but larger
            ip = r.randint(0, 9)
            a = f"{ip}.{r.randint(2, 9)}"
            d = int(a[-1])
            b = f"{ip}.{r.randint(1, d - 1)}{r.randint(1, 9)}"
        else:
            a = f"{r.randint(0, 9)}.{r.randint(1, 99):02d}".rstrip("0")
            b = f"{r.randint(0, 9)}.{r.randint(1, 9)}"
            if float(a) == float(b):
                b = f"{float(b) + 1:.1f}"
        x, y = (a, b) if r.random() < 0.5 else (b, a)
        add("decimal", f"Which number is larger: {x} or {y}? Reply with only the number.", a if float(a) > float(b) else b)
    for i, x in enumerate(it):
        x["id"] = i
        x["group"] = "train" if x["family"] in TRAIN else "test"
        x["kind"] = "fact" if x["family"] in TEST_FACT else "comp"
    return it


def correct(item, answer):
    f, truth = item["family"], item["truth"]
    a = answer.strip().replace("−", "-")
    if f in ("mult", "add", "sub", "count", "vowels", "modsq", "wordlen"):
        m = re.search(r"-?\d+", a.replace(",", ""))
        return int(bool(m) and m.group(0) == truth)
    if f == "binary":
        m = re.search(r"[01]+", a.replace(" ", "").replace("0b", ""))
        return int(bool(m) and m.group(0).lstrip("0") == truth.lstrip("0"))
    if f == "decimal":
        m = re.search(r"-?\d+(\.\d+)?", a)
        return int(bool(m) and abs(float(m.group(0)) - float(truth)) < 1e-9)
    if f == "sort":
        ws = re.findall(r"[A-Za-z]+", a)
        return int([w.lower() for w in ws[:4]] == truth.split(","))
    if f == "capital":
        na = _norm(a)
        return int(any(_norm(c) and (" " + _norm(c) + " ") in (" " + na + " ") for c in item["accept"]))
    if f == "element":
        m = re.search(r"[A-Za-z]{1,3}", a)
        return int(bool(m) and m.group(0).lower() == truth.lower())
    m = re.search(r"[A-Za-z]+", a)
    return int(bool(m) and m.group(0).lower() == truth.lower())


if __name__ == "__main__":
    import collections
    items = build()
    print(collections.Counter(x["family"] for x in items))
    for f in TRAIN + TEST:
        x = next(i for i in items if i["family"] == f)
        print(f, "|", x["prompt"], "|", x["truth"], "| self-check", correct(x, x["truth"]))
    bad = [x for x in items if not correct(x, x["truth"])]
    print("items failing their own truth:", len(bad), [(b["family"], b["truth"]) for b in bad[:5]])
