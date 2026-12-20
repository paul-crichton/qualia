"""CPU reference. Rows are world axes, columns are local axes. World turns act on the left."""
from collections import deque
import sqlite3
import numpy as np

OPS = ("X+", "X-", "Y+", "Y-", "Z+", "Z-", "WAIT")
AXES = ("+X", "+Y", "+Z", "-X", "-Y", "-Z")
BASE = np.eye(3, dtype=np.float32)
M = {"WAIT": BASE}
for axis, name in enumerate("XYZ"):
    rotation = BASE.copy()
    i, j = (axis + 1) % 3, (axis + 2) % 3
    rotation[[i, j]] = [-BASE[j], BASE[i]]
    M[name + "+"] = rotation
    M[name + "-"] = rotation.T

def label(matrix):
    """Report local +X and +Y in world coordinates. They determine the whole frame."""
    def axis(v):
        k = int(np.argmax(abs(v)))
        return AXES[k + 3 * int(v[k] < 0)]
    return " ".join(axis(v) for v in matrix.T[:2])

class Memory:
    def __init__(self, path, slots=10000, recent=32):
        if slots < 1 or recent < 1:
            raise ValueError("Positive slots and history required")
        self.bank = np.repeat(BASE[None], slots, axis=0)
        self.tail = deque(maxlen=recent)
        self.db = sqlite3.connect(path, timeout=3)
        self.db.executescript("""
          CREATE TABLE IF NOT EXISTS events(
            seq INTEGER PRIMARY KEY, slot INTEGER, op TEXT, body TEXT);
          CREATE INDEX IF NOT EXISTS by_slot ON events(slot, seq);
        """)
        self.seq = 0
        for row in self.db.execute("SELECT * FROM events ORDER BY seq"):
            self._apply(*row)

    def _apply(self, seq, slot, op, body):
        self.bank[slot] = M[op] @ self.bank[slot]
        self.tail.append((seq, slot, body))
        self.seq = seq

    def add(self, seq, slot, op, body):
        if seq != self.seq + 1 or not 0 <= slot < len(self.bank) or op not in M:
            raise ValueError("Out-of-order event, invalid slot or unsupported operation")
        if not isinstance(body, str) or len(body) > 512:
            raise ValueError("Expected a short event")
        self.db.execute("INSERT INTO events VALUES (?,?,?,?)", (seq, slot, op, body))
        self._apply(seq, slot, op, body)
        if seq % 512 == 0:
            self.db.commit()

    def recall(self, slot, before, count=3):
        if not 1 <= count <= 32:
            raise ValueError("Bounded recall only")
        return list(self.db.execute(
            "SELECT seq,slot,body FROM events WHERE slot=? AND seq<=? ORDER BY seq DESC LIMIT ?",
            (slot, min(before, self.seq), count)))

    def prompt(self, slot, encode, budget=8192, mode="hybrid", before=None):
        """Budget applies to the prompt body. Reserve chat wrapper and output separately."""
        if mode not in ("local", "recall", "state", "hybrid") or not 0 <= slot < len(self.bank):
            raise ValueError("Invalid mode or slot")
        end = self.seq if before is None else before
        if not 0 <= end <= self.seq:
            raise ValueError("Invalid cutoff")
        if end != self.seq and mode in ("state","hybrid"):
            raise ValueError("Current state cannot answer historical queries")
        header = "All frames start aligned. X+/Y+/Z+ mean right-handed world quarter turns. Minus reverses. WAIT preserves orientation."
        if mode in ("state", "hybrid"):
            header += f"\nFrame {slot} at event {end}, local X,Y,Z columns in world axes: {self.bank[slot].astype(int).tolist()}"
        question = f"\nAt event {end}, where do frame {slot}'s local +X and +Y point? Reply with two signed axes only."
        rows = {k:(i,t) for k,i,t in self.tail if k <= end}
        priority = []
        if mode in ("hybrid", "recall"):
            for k,i,t in self.recall(slot, min(rows, default=end+1)-1):
                rows[k] = (i,t)
                priority.append(k)
        selected = {}
        def render():
            return header + "".join(selected[k] for k in sorted(selected)) + question
        if len(encode(render())) > budget:
            raise ValueError("State and question exceed prompt budget")
        for k in dict.fromkeys(priority + sorted(rows, reverse=True)):
            i,t = rows[k]
            selected[k] = f"\n{k} frame {i}: {t}"
            if len(encode(render())) > budget:
                del selected[k]
        return render()

    def close(self):
        self.db.commit()
        self.db.close()
