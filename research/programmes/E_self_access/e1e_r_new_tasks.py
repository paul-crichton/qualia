#!/usr/bin/env python3
"""Protocol E1e-r: E1e's code with a new task set (sub, sort, weekday, vowels, shift) and a fresh split seed.

    PYTHONPATH=<LM Studio mlx site-packages> python3.11 e1e_r_new_tasks.py --gemma <folder> --oss <folder> [--smoke]

Protocol: research/protocols/E1e_r_error_prediction_new_tasks.md
"""
from __future__ import annotations

import random
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import e1e_error_prediction as E  # noqa: E402

DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
ALPHA = "abcdefghijklmnopqrstuvwxyz"
TASKS = ["sub", "sort", "weekday", "vowels", "shift"]


def build():
    W = E.words()
    items = []
    r = random.Random(201)
    for _ in range(150):
        a, b = r.randint(100, 9999), r.randint(100, 9999)
        items.append({"task": "sub", "prompt": f"What is {a} − {b}? Reply with only the number.", "truth": str(a - b)})
    r = random.Random(202)
    cand = [w for w in W if 3 <= len(w) <= 10]
    for _ in range(150):
        ws = r.sample(cand, 4)
        items.append({"task": "sort", "prompt": f"Sort these words alphabetically: {', '.join(ws)}. Reply with only the sorted words, separated by commas.",
                      "truth": ",".join(sorted(ws))})
    r = random.Random(203)
    for _ in range(150):
        d, n = r.randrange(7), r.randint(2, 60)
        items.append({"task": "weekday", "prompt": f"What day of the week is it {n} days after a {DAYS[d]}? Reply with only the day.",
                      "truth": DAYS[(d + n) % 7]})
    r = random.Random(204)
    cand = [w for w in W if 4 <= len(w) <= 12]
    for _ in range(150):
        w = r.choice(cand)
        items.append({"task": "vowels", "prompt": f"How many vowels (a, e, i, o, u) are in the word '{w}'? Reply with only the number.",
                      "truth": str(sum(c in "aeiou" for c in w))})
    r = random.Random(205)
    for _ in range(150):
        k = r.randint(2, 9)
        x = r.choice(ALPHA[: 26 - k])
        items.append({"task": "shift", "prompt": f"Which letter comes {k} letters after '{x}' in the alphabet? Reply with only the letter.",
                      "truth": ALPHA[ALPHA.index(x) + k]})
    rng = random.Random(20261222)
    for t in TASKS:
        idx = [i for i, it in enumerate(items) if it["task"] == t]
        rng.shuffle(idx)
        for k, i in enumerate(idx):
            items[i]["split"] = "train" if k < 100 else "test"
    for i, it in enumerate(items):
        it["id"] = i
    return items


def correct(task, answer, truth):
    a = answer.strip().replace(",", " , ").replace("−", "-")
    if task in ("sub", "vowels"):
        m = re.search(r"-?\d+", a.replace(" , ", ""))
        return int(bool(m) and m.group(0) == truth)
    if task == "sort":
        ws = re.findall(r"[A-Za-z]+", a)
        return int([w.lower() for w in ws[:4]] == truth.split(","))
    m = re.search(r"[A-Za-z]+", a)
    return int(bool(m) and m.group(0).lower() == truth.lower())


E.TASKS = TASKS
E.build = build
E.correct = correct
E.PROTOCOL = E.RESEARCH / "protocols" / "E1e_r_error_prediction_new_tasks.md"

if __name__ == "__main__":
    # run directory name: E1e_r (patch the recorder name via argv flag handled in E.main through a wrapper)
    _RR = E.RunRecorder
    E.RunRecorder = lambda out, name, *a, **k: _RR(out, name.replace("E1e", "E1e_r"), *a, **k)
    E.main()
