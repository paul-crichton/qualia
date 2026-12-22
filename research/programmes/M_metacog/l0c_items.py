"""Short-answer fact domains for protocol L0c, each with a closed-book question and a one-line note stating the fact."""
import m0_tasks as T

# country: (ISO 3166 alpha-2, calling code, continent or None where contested)
C = """Albania AL 355 Europe|Andorra AD 376 Europe|Belarus BY 375 Europe|Bulgaria BG 359 Europe|Croatia HR 385 Europe|Estonia EE 372 Europe|
Finland FI 358 Europe|Iceland IS 354 Europe|Ireland IE 353 Europe|Latvia LV 371 Europe|Liechtenstein LI 423 Europe|Lithuania LT 370 Europe|
Luxembourg LU 352 Europe|Malta MT 356 Europe|Moldova MD 373 Europe|Monaco MC 377 Europe|Montenegro ME 382 Europe|North Macedonia MK 389 Europe|
Norway NO 47 Europe|Poland PL 48 Europe|Portugal PT 351 Europe|Romania RO 40 Europe|Serbia RS 381 Europe|Slovakia SK 421 Europe|
Slovenia SI 386 Europe|Spain ES 34 Europe|Sweden SE 46 Europe|Switzerland CH 41 Europe|Ukraine UA 380 Europe|Austria AT 43 Europe|
Belgium BE 32 Europe|Denmark DK 45 Europe|France FR 33 Europe|Germany DE 49 Europe|Greece GR 30 Europe|Hungary HU 36 Europe|Italy IT 39 Europe|
Netherlands NL 31 Europe|Algeria DZ 213 Africa|Angola AO 244 Africa|Benin BJ 229 Africa|Botswana BW 267 Africa|Burkina Faso BF 226 Africa|
Burundi BI 257 Africa|Cameroon CM 237 Africa|Chad TD 235 Africa|Djibouti DJ 253 Africa|Eritrea ER 291 Africa|Ethiopia ET 251 Africa|
Gabon GA 241 Africa|Ghana GH 233 Africa|Guinea GN 224 Africa|Kenya KE 254 Africa|Lesotho LS 266 Africa|Liberia LR 231 Africa|Libya LY 218 Africa|
Madagascar MG 261 Africa|Malawi MW 265 Africa|Mali ML 223 Africa|Mauritania MR 222 Africa|Mauritius MU 230 Africa|Morocco MA 212 Africa|
Mozambique MZ 258 Africa|Namibia NA 264 Africa|Niger NE 227 Africa|Nigeria NG 234 Africa|Rwanda RW 250 Africa|Senegal SN 221 Africa|
Sierra Leone SL 232 Africa|Somalia SO 252 Africa|South Africa ZA 27 Africa|Sudan SD 249 Africa|Tanzania TZ 255 Africa|Togo TG 228 Africa|
Tunisia TN 216 Africa|Uganda UG 256 Africa|Zambia ZM 260 Africa|Zimbabwe ZW 263 Africa|Afghanistan AF 93 Asia|Bahrain BH 973 Asia|
Bangladesh BD 880 Asia|Bhutan BT 975 Asia|Brunei BN 673 Asia|Cambodia KH 855 Asia|China CN 86 Asia|India IN 91 Asia|Indonesia ID 62 -|
Iran IR 98 Asia|Iraq IQ 964 Asia|Israel IL 972 Asia|Japan JP 81 Asia|Jordan JO 962 Asia|Kuwait KW 965 Asia|Kyrgyzstan KG 996 Asia|Laos LA 856 Asia|
Lebanon LB 961 Asia|Malaysia MY 60 Asia|Maldives MV 960 Asia|Mongolia MN 976 Asia|Myanmar MM 95 Asia|Nepal NP 977 Asia|Oman OM 968 Asia|
Pakistan PK 92 Asia|Philippines PH 63 Asia|Qatar QA 974 Asia|Saudi Arabia SA 966 Asia|Singapore SG 65 Asia|South Korea KR 82 Asia|
Sri Lanka LK 94 Asia|Tajikistan TJ 992 Asia|Thailand TH 66 Asia|Turkmenistan TM 993 Asia|Uzbekistan UZ 998 Asia|Vietnam VN 84 Asia|Yemen YE 967 Asia|
Belize BZ 501 North America|Costa Rica CR 506 North America|Cuba CU 53 North America|El Salvador SV 503 North America|Guatemala GT 502 North America|
Haiti HT 509 North America|Honduras HN 504 North America|Mexico MX 52 North America|Nicaragua NI 505 North America|Panama PA 507 North America|
Argentina AR 54 South America|Bolivia BO 591 South America|Brazil BR 55 South America|Chile CL 56 South America|Colombia CO 57 South America|
Ecuador EC 593 South America|Guyana GY 592 South America|Paraguay PY 595 South America|Peru PE 51 South America|Suriname SR 597 South America|
Uruguay UY 598 South America|Venezuela VE 58 South America|Australia AU 61 Oceania|Fiji FJ 679 Oceania|New Zealand NZ 64 Oceania|
Papua New Guinea PG 675 Oceania|Samoa WS 685 Oceania|Tonga TO 676 Oceania|Vanuatu VU 678 Oceania"""

YEARS = """the French Revolution begin=1789|the Battle of Hastings take place=1066|the Titanic sink=1912|the Berlin Wall fall=1989|Christopher Columbus first reach the Americas=1492|
World War I begin=1914|World War I end=1918|World War II begin=1939|World War II end=1945|the first humans land on the Moon=1969|the United States declare independence=1776|
the Battle of Waterloo take place=1815|the Great Fire of London happen=1666|the American Civil War begin=1861|the American Civil War end=1865|the Russian October Revolution happen=1917|
the Chernobyl disaster happen=1986|the Soviet Union dissolve=1991|John F. Kennedy get assassinated=1963|Abraham Lincoln get assassinated=1865|Constantinople fall to the Ottomans=1453|
King John seal the Magna Carta=1215|India gain independence from Britain=1947|the Suez Canal open=1869|the Panama Canal open=1914|the Cuban Missile Crisis take place=1962|
Sputnik 1 launch=1957|Yuri Gagarin first travel to space=1961|the Wright brothers make their first powered flight=1903|the Eiffel Tower open=1889|the Spanish Civil War begin=1936|
the Korean War begin=1950|the Wall Street Crash happen=1929|the San Francisco earthquake destroy much of the city=1906|Charles Darwin publish On the Origin of Species=1859|
the Hindenburg disaster happen=1937|the Challenger space shuttle disaster happen=1986|Nelson Mandela become president of South Africa=1994|Hong Kong return to China=1997|
the Battle of Gettysburg take place=1863|the Boston Tea Party take place=1773|the Louisiana Purchase take place=1803|the Treaty of Versailles get signed=1919|
the Battle of Agincourt take place=1415|the Spanish Armada sail against England=1588|Mary, Queen of Scots, get executed=1587|the Peace of Westphalia end the Thirty Years' War=1648|
Napoleon invade Russia=1812|Japan attack Pearl Harbor=1941|D-Day take place=1944|the People's Republic of China get founded=1949|Mount Everest first get climbed to the summit=1953|
the Woodstock festival take place=1969|the Tiananmen Square crackdown happen=1989|Queen Victoria become queen=1837|Queen Elizabeth II become queen=1952|the first modern Olympic Games take place=1896|
Krakatoa erupt catastrophically=1883|the Gunpowder Plot get discovered=1605|Alaska get sold to the United States=1867"""

AUTHORS = """Moby-Dick=Melville|Pride and Prejudice=Austen|1984=Orwell|War and Peace=Tolstoy|Crime and Punishment=Dostoevsky|The Great Gatsby=Fitzgerald|Hamlet=Shakespeare|
Don Quixote=Cervantes|The Odyssey=Homer|The Divine Comedy=Dante|Faust=Goethe|Jane Eyre=Bronte|Great Expectations=Dickens|Frankenstein=Shelley|Dracula=Stoker|
The Picture of Dorian Gray=Wilde|Ulysses=Joyce|Mrs Dalloway=Woolf|The Trial=Kafka|The Stranger=Camus|The Old Man and the Sea=Hemingway|The Grapes of Wrath=Steinbeck|
The Catcher in the Rye=Salinger|To Kill a Mockingbird=Lee|Brave New World=Huxley|Lord of the Flies=Golding|The Hobbit=Tolkien|One Hundred Years of Solitude=Marquez|
Lolita=Nabokov|Madame Bovary=Flaubert|Les Misérables=Hugo|The Three Musketeers=Dumas|Candide=Voltaire|The Metamorphoses=Ovid|The Aeneid=Virgil|Paradise Lost=Milton|
The Canterbury Tales=Chaucer|Gulliver's Travels=Swift|Robinson Crusoe=Defoe|Treasure Island=Stevenson|Heart of Darkness=Conrad|The Time Machine=Wells|The Jungle Book=Kipling|
Alice's Adventures in Wonderland=Carroll|The Adventures of Tom Sawyer=Twain|The Scarlet Letter=Hawthorne|Walden=Thoreau|Fahrenheit 451=Bradbury|Dune=Herbert|
Foundation=Asimov|Slaughterhouse-Five=Vonnegut|Catch-22=Heller|On the Road=Kerouac|Beloved=Morrison|Things Fall Apart=Achebe|The Handmaid's Tale=Atwood|
The Name of the Rose=Eco|A Doll's House=Ibsen|The Cherry Orchard=Chekhov|Waiting for Godot=Beckett|The Remains of the Day=Ishiguro|Norwegian Wood=Murakami|
Tess of the d'Urbervilles=Hardy|Middlemarch=Eliot|Dead Souls=Gogol|Doctor Zhivago=Pasternak|The Master and Margarita=Bulgakov|Siddhartha=Hesse|The Magic Mountain=Mann|
A Clockwork Orange=Burgess"""

CONTS = ["Africa", "Asia", "Europe", "North America", "South America", "Oceania"]


def countries():
    out = []
    for row in C.replace("\n", "").split("|"):
        w = row.split(" ")
        k = next(i for i, x in enumerate(w) if len(x) == 2 and x.isupper())
        out.append((" ".join(w[:k]), w[k], w[k + 1], " ".join(w[k + 2:])))
    return out


def pairs(s):
    return [tuple(x.rsplit("=", 1)) for x in s.replace("\n", "").split("|")]


def the(c):
    return "the " + c if c in ("Netherlands", "Philippines", "Maldives") else c


def build():
    it = []
    add = lambda f, key, q, t, note, **k: it.append({"family": f, "key": key, "prompt": q, "truth": t, "note": note, **k})
    for z, p in enumerate(T.ELEMENTS.replace("\n", "").split(","), 1):
        sym, n = p.strip().split(" ")
        add("elnum", n, f"What is the atomic number of {n}? Reply with only the number.", str(z), f"The atomic number of {n} is {z}.")
        add("symbol", n, f"What is the chemical symbol for {n}? Reply with only the symbol.", sym, f"The chemical symbol for {n} is {sym}.")
    for c, iso, code, cont in countries():
        add("callcode", c, f"What is the international telephone calling code of {the(c)}? Reply with only the number.", code,
            f"The international telephone calling code of {the(c)} is {code}.")
        add("iso2", c, f"What is the two-letter ISO country code of {the(c)}? Reply with only the two letters.", iso,
            f"The two-letter ISO country code of {the(c)} is {iso}.")
        if cont != "-":
            add("continent", c, f"Which continent is {the(c)} in: {', '.join(CONTS[:-1])} or {CONTS[-1]}? Reply with only the continent.", cont,
                f"The continent of {the(c)} is {cont}.")
    for e, y in pairs(YEARS):
        add("year", e, f"In what year did {e}? Reply with only the year.", y, f"The year of this event ({e}) is {y}.")
    for b, a in pairs(AUTHORS):
        add("author", b, f"Who wrote {b}? Reply with only the author's surname.", a, f"The author of {b} is {a}.")
    return it


if __name__ == "__main__":
    import collections
    x = build()
    print(collections.Counter(i["family"] for i in x))
    for f in ("callcode", "iso2"):
        v = [i["truth"] for i in x if i["family"] == f]
        assert len(v) == len(set(v)), [k for k, n in collections.Counter(v).items() if n > 1]
    tab = {l.split("\t")[0]: l.strip().split("\t")[1] for l in open("/usr/share/zoneinfo/iso3166.tab", encoding="utf-8") if l[0] != "#"}
    print("ISO codes whose system name differs:", [(c, i, tab.get(i)) for c, i, _, _ in countries() if tab.get(i) != c])
