import random, re, collections
CHARS = ["Alice", "Bob", "Clara"]; OBJS = ["key", "ledger"]; LOCS = ["study", "garden", "vault", "kitchen"]
def replay(events):
    world = {o: "study" for o in OBJS}; belief = {c: {o: "study" for o in OBJS} for c in CHARS}
    for ev in sorted(events, key=lambda e: e["day"]):
        op,a,o=ev["op"],ev["actor"],ev["obj"]
        if op=="public_move":
            world[o]=ev["loc"]
            for c in CHARS: belief[c][o]=ev["loc"]
        elif op=="secret_move": world[o]=ev["loc"]; belief[a][o]=ev["loc"]
        elif op=="tell": belief[ev["listener"]][o]=belief[a][o]
    return world,belief
def gen(rng,n):
    events=[]
    for d in range(1,n+1):
        op=rng.choices(["public_move","secret_move","tell"],weights=[0.25,0.45,0.30])[0]; a=rng.choice(CHARS); o=rng.choice(OBJS)
        if op in("public_move","secret_move"): loc=rng.choice(LOCS); events.append(dict(day=d,op=op,actor=a,obj=o,loc=loc,listener=""))
        else: lst=rng.choice([c for c in CHARS if c!=a]); events.append(dict(day=d,op=op,actor=a,obj=o,loc="",listener=lst))
    narrated=list(events); idxs=rng.sample(range(n),max(1,n//4)); sh=[narrated[i] for i in idxs]; rng.shuffle(sh)
    for i,ev in zip(idxs,sh): narrated[i]=ev
    world,belief=replay(events); q_obj=rng.choice(OBJS)
    fb=[c for c in CHARS if belief[c][q_obj]!=world[q_obj]]
    q_char=rng.choice(fb) if (fb and rng.random()<0.7) else rng.choice(CHARS)
    tw,tb=world[q_obj],belief[q_char][q_obj]
    isc=rng.random()<0.5
    if isc:
        cand=[l for l in LOCS if l!=tb]; al=tw if tw!=tb else rng.choice(cand)
    else: al=tb
    return dict(events=events,narrated=narrated,q_obj=q_obj,q_char=q_char,tw=tw,tb=tb,isc=isc,al=al)
rng=random.Random(7702)
for mode in ["canonical","paraphrase"]:
    S=[gen(rng,24) for _ in range(16)]
    nc=sum(s["isc"] for s in S); aligned=sum(s["tw"]==s["tb"] for s in S)
    # trivial heuristics: world = last chronological move of obj (needs Day sort) ; 'contradiction iff action_loc==world loc'
    def last_move(s, chron=True):
        evs=[e for e in (sorted(s["narrated"],key=lambda e:e["day"]) if chron else s["narrated"]) if e["obj"]==s["q_obj"] and e["op"]!="tell"]
        return evs[-1]["loc"] if evs else "study"
    h_world=sum(last_move(s)==s["tw"] for s in S); h_world_narr=sum(last_move(s,False)==s["tw"] for s in S)
    h_cont=sum(((s["al"]==s["tw"]) and (s["tw"]!=s["tb"]))==s["isc"] for s in S)
    h_bel_world=sum(s["tw"]==s["tb"] for s in S)
    print(f"{mode}: contradictions={nc}/16 (always-NO scores {16-nc}/16={ (16-nc)/16:.3f}); belief==world in {aligned}/16; "
          f"heuristic world=last move by Day {h_world}/16, by narration order {h_world_narr}/16; belief:=world gives {h_bel_world}/16")
