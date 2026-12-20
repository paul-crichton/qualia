#!/usr/bin/env python3
"""
Wave 19 — Shared Data Generators & Hybrid Sheaf Memory Engines for:
  - Exp. 77: Non-Chronological Narrative & Character-Belief Sheaf (Flashbacks,
             Theory-of-Mind False Beliefs, and Automatic Sheaf Plot-Hole Detection)
  - Exp. 78: Hybrid Reversible + Irreversible Python Code Memory (Swaps + Overwrites
             + List Aliasing `L2 = L1; L2.append(v)` + try/except Exceptions)
"""

from dataclasses import dataclass
from typing import Any, Dict, List, Tuple
import numpy as np

# ============================================================================
# EXP 77: Character-Belief & World-State Sheaf (Non-Chronological Flashbacks!)
# ============================================================================

CHARS = ["Alice", "Bob", "Clara", "David"]
OBJS = ["key", "letter", "ring"]
LOCS = ["study", "vault", "garden", "cellar"]


class CharacterBeliefSheaf:
    """
    Cellular Sheaf over a social-epistemic graph:
      - Nodes: World + 4 Characters (Alice, Bob, Clara, David)
      - Stalk at each node: map object -> location (chronologically sorted by story day!)
      - Restriction map on edge (Char, World): checks whether Char's belief stalk agrees
        with World (non-zero coboundary = dramatic irony / false belief!).
      - Supports non-chronological flashback insertion: events are indexed by story `day`
        and replayed in chronological order so flashbacks automatically propagate!
    """

    def __init__(self):
        self.events: List[Tuple[int, str, str, str, str]] = []  # (day, kind, actor, obj, arg)

    def add_event(self, day: int, kind: str, actor: str, obj: str, arg: str) -> None:
        self.events.append((day, kind, actor, obj, arg))

    def resolve(self) -> Tuple[Dict[str, str], Dict[str, Dict[str, str]]]:
        """Replay all events in chronological story-time order (resolving flashbacks!)."""
        world = {o: LOCS[0] for o in OBJS}  # all objects start in study on Day 0
        beliefs = {c: {o: LOCS[0] for o in OBJS} for c in CHARS}
        for day, kind, actor, obj, arg in sorted(self.events, key=lambda x: x[0]):
            if kind == "SECRET_MOVE":
                # actor secretly moves obj to loc=arg; ONLY actor & world know!
                world[obj] = arg
                beliefs[actor][obj] = arg
            elif kind == "PUBLIC_MOVE":
                # actor moves obj to loc=arg in front of everyone
                world[obj] = arg
                for c in CHARS:
                    beliefs[c][obj] = arg
            elif kind == "TELL":
                # actor tells listener=arg where actor believes obj is
                beliefs[arg][obj] = beliefs[actor][obj]
        return world, beliefs

    def coboundary_plot_hole(self, actor: str, obj: str, claimed_loc: str) -> Tuple[bool, float]:
        """
        Sheaf consistency check: if `actor` acts as if `obj` is in `claimed_loc`,
        does `actor`'s belief stalk agree? Non-zero coboundary => continuity plot hole!
        """
        _, beliefs = self.resolve()
        bel = beliefs[actor][obj]
        is_hole = (bel != claimed_loc)
        return is_hole, (1.0 if is_hole else 0.0)


def generate_mystery_story(n_scenes: int, seed: int) -> Dict[str, Any]:
    """
    Generate a multi-scene story with:
      - Secret moves (creating false beliefs / non-zero sheaf coboundary)
      - Public moves & Tells (synchronizing belief stalks)
      - 25% Flashbacks (narrated out of chronological order!)
      - 3 test questions:
          Q1 (World State w/ Flashbacks): Where is `obj` actually located now?
          Q2 (Theory-of-Mind Belief): Where does `char` BELIEVE `obj` is?
          Q3 (Plot-Hole Detection): Is a final claim about `char` going to `loc` a plot hole?
    """
    rng = np.random.default_rng(seed)
    sheaf = CharacterBeliefSheaf()
    chron_lines: List[Tuple[int, str, Tuple[int, str, str, str, str]]] = []

    for day in range(1, n_scenes + 1):
        r = rng.random()
        actor = CHARS[int(rng.integers(0, len(CHARS)))]
        obj = OBJS[int(rng.integers(0, len(OBJS)))]
        if r < 0.50:
            loc = LOCS[int(rng.integers(0, len(LOCS)))]
            ev = (day, "SECRET_MOVE", actor, obj, loc)
            line = f"Day {day}: Alone and unseen, {actor} secretly hid the {obj} in the {loc}."
        elif r < 0.75:
            loc = LOCS[int(rng.integers(0, len(LOCS)))]
            ev = (day, "PUBLIC_MOVE", actor, obj, loc)
            line = f"Day {day}: In front of everyone, {actor} moved the {obj} to the {loc}."
        else:
            other = CHARS[(CHARS.index(actor) + int(rng.integers(1, len(CHARS)))) % len(CHARS)]
            ev = (day, "TELL", actor, obj, other)
            line = f"Day {day}: {actor} privately told {other} where the {obj} is."
        sheaf.add_event(*ev)
        chron_lines.append((day, line, ev))

    # Shuffle ~25% of scenes to create out-of-order FLASHBACK narration!
    narrated = list(chron_lines)
    n_flash = max(2, n_scenes // 4)
    flash_idxs = rng.choice(n_scenes, size=n_flash, replace=False)
    for idx in flash_idxs:
        target_pos = int(rng.integers(0, n_scenes))
        item = narrated.pop(int(idx))
        day, line, ev = item
        narrated.insert(target_pos, (day, f"[FLASHBACK] {line}", ev))

    world, beliefs = sheaf.resolve()
    # Pick a (char, obj) pair that preferably has a false belief (dramatic irony!) so Q1 != Q2!
    disagree = [(c, o) for c in CHARS for o in OBJS if beliefs[c][o] != world[o]]
    if disagree:
        q_char, q_obj = disagree[int(rng.integers(0, len(disagree)))]
    else:
        q_char, q_obj = CHARS[0], OBJS[0]

    true_world_loc = world[q_obj]
    true_bel_loc = beliefs[q_char][q_obj]

    # Plot-hole test: 50% consistent (actor goes to their believed loc), 50% plot hole (actor goes to world loc they don't know, or wrong loc)
    is_plot_hole = bool(seed % 2 == 1)
    if is_plot_hole:
        # Pick a location that != true_bel_loc (prefer true_world_loc if different = classic dramatic-irony plot hole!)
        claimed_loc = true_world_loc if true_world_loc != true_bel_loc else LOCS[(LOCS.index(true_bel_loc) + 1) % len(LOCS)]
    else:
        claimed_loc = true_bel_loc

    hole_check, _ = sheaf.coboundary_plot_hole(q_char, q_obj, claimed_loc)
    assert hole_check == is_plot_hole

    return {
        "n_scenes": n_scenes,
        "seed": seed,
        "story_lines": [x[1] for x in narrated],
        "events_narrated_order": [x[2] for x in narrated],
        "q_char": q_char,
        "q_obj": q_obj,
        "true_world_loc": true_world_loc,
        "true_belief_loc": true_bel_loc,
        "claimed_loc": claimed_loc,
        "is_plot_hole": is_plot_hole,
        "world_all": world,
        "beliefs_all": beliefs,
    }


# ============================================================================
# EXP 78: Hybrid Reversible + Irreversible Python Code Execution
#         (Swaps + Overwrites + List Aliasing + try/except Exceptions!)
# ============================================================================

ALIAS_OPS = [
    "SWAP_AB",       # 0: a, b = b, a (reversible!)
    "SWAP_BC",       # 1: b, c = c, b (reversible!)
    "ALIAS_B_TO_A",  # 2: b = a (irreversible aliasing! b & a now share the same list object)
    "ALIAS_C_TO_B",  # 3: c = b (irreversible aliasing!)
    "REBIND_B_NEW",  # 4: b = [0] (breaks alias! b gets a fresh list)
    "APPEND_A_1",    # 5: a.append(1) (mutates a AND any alias of a!)
    "APPEND_B_1",    # 6: b.append(1) (mutates b AND any alias of b!)
    "TRY_FAIL_A",    # 7: try: a.append(1); raise ValueError except ValueError: a.pop() (rolled-back scope!)
    "NOOP_LOG",      # 8: # log checkpoint (no-op)
]

ALIAS_CODE = {
    0: "a, b = b, a",
    1: "b, c = c, b",
    2: "b = a",
    3: "c = b",
    4: "b = [0]",
    5: "a.append(1)",
    6: "b.append(1)",
    7: "try:\n    a.append(1)\n    raise ValueError\nexcept ValueError:\n    a.pop()",
    8: "# checkpoint: state ok",
}


class HybridAliasScopeMemory:
    """
    Hybrid Reversible + Irreversible Sheaf/Alias Memory:
      - Tracks exact object-identity graph (variable -> heap_id) + mutable list lengths mod 4
      - Encodes the full hybrid state as a compact 16-D fixed-size feature vector:
          * 3x3 alias equivalence matrix (which of a, b, c share a heap object)
          * 3x1 normalized lengths (len(a) % 4, len(b) % 4, len(c) % 4)
          * 4D one-hot of len(a) % 4
      - Works in O(1) memory per step for arbitrary trace lengths N!
    """

    def __init__(self):
        self.reset()

    def reset(self):
        # 3 distinct heap lists initially: a=[0], b=[0], c=[0] (all len 1)
        self.heap: Dict[int, int] = {0: 1, 1: 1, 2: 1}  # heap_id -> length
        self.next_id = 3
        self.env: Dict[str, int] = {"a": 0, "b": 1, "c": 2}

    def step(self, op_id: int) -> None:
        if op_id == 0:  # a, b = b, a
            self.env["a"], self.env["b"] = self.env["b"], self.env["a"]
        elif op_id == 1:  # b, c = c, b
            self.env["b"], self.env["c"] = self.env["c"], self.env["b"]
        elif op_id == 2:  # b = a
            self.env["b"] = self.env["a"]
        elif op_id == 3:  # c = b
            self.env["c"] = self.env["b"]
        elif op_id == 4:  # b = [0]
            hid = self.next_id
            self.next_id += 1
            self.heap[hid] = 1
            self.env["b"] = hid
        elif op_id == 5:  # a.append(1)
            self.heap[self.env["a"]] += 1
        elif op_id == 6:  # b.append(1)
            self.heap[self.env["b"]] += 1
        elif op_id == 7:  # try: a.append(1); raise ValueError except: a.pop() -> exact rollback!
            pass
        elif op_id == 8:  # NOOP
            pass

    def state_vector(self) -> np.ndarray:
        """Compact 16-D state vector for gated residual injection into an LLM."""
        names = ["a", "b", "c"]
        # 3x3 alias adjacency (9 dims)
        adj = [1.0 if self.env[u] == self.env[v] else 0.0 for u in names for v in names]
        # 3 lengths mod 4 normalized (3 dims)
        lens_mod4 = [self.heap[self.env[u]] % 4 for u in names]
        lens_norm = [v / 3.0 for v in lens_mod4]
        # 4-D one-hot of target len(a) % 4
        oh = [1.0 if lens_mod4[0] == k else 0.0 for k in range(4)]
        return np.array(adj + lens_norm + oh, dtype=np.float32)

    def target_len_a_mod4(self) -> int:
        return self.heap[self.env["a"]] % 4

    def alias_summary(self) -> str:
        la = self.heap[self.env["a"]]
        lb = self.heap[self.env["b"]]
        lc = self.heap[self.env["c"]]
        return f"len(a)={la} (mod 4 = {la%4}), len(b)={lb}, len(c)={lc}, a_is_b={self.env['a']==self.env['b']}"


def make_aliasing_program_batch(n_samples: int, seq_len: int, seed: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Generate `n_samples` Python programs of length `seq_len` mixing swaps, aliasing,
    rebindings, mutations, exception rollbacks, and NOOPs.
    Returns:
      ops:   [B, T] int64 op IDs in 0..8
      vecs:  [B, 16] float32 final HybridAliasScopeMemory state vectors
      y:     [B] int64 ground-truth `len(a) % 4` in {0, 1, 2, 3}
    """
    rng = np.random.default_rng(seed)
    probs = [0.14, 0.10, 0.12, 0.08, 0.10, 0.15, 0.15, 0.08, 0.08]
    ops = rng.choice(len(ALIAS_OPS), size=(n_samples, seq_len), p=probs).astype(np.int64)
    vecs = np.zeros((n_samples, 16), dtype=np.float32)
    y = np.zeros(n_samples, dtype=np.int64)
    mem = HybridAliasScopeMemory()
    for i in range(n_samples):
        mem.reset()
        for t in range(seq_len):
            mem.step(int(ops[i, t]))
        vecs[i] = mem.state_vector()
        y[i] = mem.target_len_a_mod4()
    return ops, vecs, y
