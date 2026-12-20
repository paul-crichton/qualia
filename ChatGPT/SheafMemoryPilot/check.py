"""Independent reference uses signed-axis substitutions rather than matrix products."""
import json, random, tempfile, time
from pathlib import Path
from memory import Memory, label, OPS

def turn(frame, op):
    cycle = {"X":"+Y+Z-Y-Z", "Y":"+Z+X-Z-X", "Z":"+X+Y-X-Y"}
    if op == "WAIT":
        return frame
    ring = cycle[op[0]]
    def move(v):
        if v not in ring:
            return v
        i = (ring.index(v) + (2 if op[1] == "+" else -2)) % 8
        return ring[i:i+2]
    return tuple(map(move, frame))

def check():
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp)/"events.db"
        mem = Memory(path)
        rng = random.Random(6701)
        ref = [("+X","+Y")] * len(mem.bank)
        seen = set()
        start = time.perf_counter()
        for seq in range(1,100001):
            slot = 0 if seq <= 8192 else rng.randrange(len(ref))
            op = rng.choice(OPS)
            mem.add(seq, slot, op, op)
            ref[slot] = turn(ref[slot], op)
            seen.add(ref[slot])
            assert label(mem.bank[slot]) == " ".join(ref[slot])
        mem.db.commit()
        seconds = time.perf_counter() - start
        assert len(seen)==24 and len(mem.tail)==32
        assert mem.recall(0, 8000, 1)==[(8000,0,mem.db.execute(
            "SELECT body FROM events WHERE seq=8000").fetchone()[0])]
        for args in [(100000,0,"WAIT"), (100001,-1,"WAIT"),(100001,0,"unknown")]:
            try:
                mem.add(*args, "invalid")
            except ValueError:
                continue
            raise AssertionError("Invalid event accepted")
        for mode in ("local","state","recall","hybrid"):
            prompt = mem.prompt(0, str.encode, 400, mode)
            assert len(prompt.encode()) <= 400
            assert ("columns" in prompt) == (mode in ("state","hybrid"))
        mem.close()
        replay = Memory(path)
        assert replay.seq==100000 and (mem.bank == replay.bank).all()
        replay.close()
        print(json.dumps(dict(events=mem.seq, first_single_frame_run=8192,
            mismatches=0, states_seen=len(seen), registers=len(ref),
            register_bytes=mem.bank.nbytes, recent_rows=len(mem.tail),
            sqlite_bytes=path.stat().st_size, replay_equal=True,
            cpu_check_seconds=round(seconds,3)),indent=2))

if __name__ == "__main__":
    check()
