import random, collections, numpy as np
CH=["Alice","Bob","Clara"]; LOCS=["study","garden","vault","kitchen"]; OBJS=["key","ledger"]
def rep2(evs):
    world="study"; b1={c:"study" for c in CH}; b2={x:{y:"study" for y in CH} for x in CH}
    for e in sorted(evs,key=lambda e:e["day"]):
        op,a,loc=e["op"],e["actor"],e["loc"]
        if op=="public_move":
            world=loc
            for x in CH:
                b1[x]=loc
                for y in CH: b2[x][y]=loc
        elif op=="secret_move": world=loc; b1[a]=loc; b2[a][a]=loc
        elif op=="peek_move":
            w=e.get("witness") or e.get("listener"); world=loc; b1[a]=loc; b2[a][a]=loc
            if w in CH and w!=a: b1[w]=loc; b2[w][w]=loc; b2[w][a]=loc
    return world,b1,b2
def last_public(evs):
    l="study"
    for e in sorted(evs,key=lambda e:e["day"]):
        if e["op"]=="public_move": l=e["loc"]
    return l
def last_seen_by_x_of_y(evs,x,y):
    # location of last event where x observed y's action or a public move: = b2 exactly but ignoring nothing
    return rep2(evs)[2][x][y]
# ---- Exp 91
rng=random.Random(9101); gold=[]; hp=[]; hstudy=[]; hworld=[]; hb1y=[]
for s in range(16):
    evs=[]
    for d in range(1,13):
        op=rng.choices(["public_move","secret_move","peek_move"],weights=[0.25,0.35,0.40])[0]
        a=rng.choice(CH); loc=rng.choice(LOCS); w=rng.choice([c for c in CH if c!=a]) if op=="peek_move" else ""
        evs.append({"day":d,"op":op,"actor":a,"witness":w,"loc":loc})
    world,b1,b2=rep2(evs)
    c=[(x,y) for x in CH for y in CH if x!=y and b2[x][y]!=b1[y]]
    qx,qy=rng.choice(c) if c else ("Alice","Bob")
    g=b2[qx][qy]; gold.append(g)
    hp.append(last_public(evs)==g); hstudy.append(g=="study"); hworld.append(world==g); hb1y.append(b1[qy]==g)
print("Exp91 n=16 gold dist",collections.Counter(gold))
print(f"  last-public-move heuristic={np.mean(hp):.3f} always-study={np.mean(hstudy):.3f} world={np.mean(hworld):.3f} b1[qy] (1st-order)={np.mean(hb1y):.3f}")
# ---- Exp 98
def render_train(rng,ev):
    d,op,a,o,loc,lst=ev["day"],ev["op"],ev["actor"],ev["obj"],ev["loc"],ev["listener"]; st=rng.randint(0,3); return st
def render_unseen(rng,ev):
    noir=rng.random()<0.5; return ("noir" if noir else "lit")+"_"+ev["op"]
rng=random.Random(9801)
for i in range(180):
    d=rng.randint(1,24); op=["public_move","secret_move","tell","peek_move"][i%4]
    a=rng.choice(CH); o=rng.choice(OBJS); loc=rng.choice(LOCS) if op!="tell" else ""
    lst=rng.choice([c for c in CH if c!=a]) if op in("tell","peek_move") else ""
    render_train(rng,{"day":d,"op":op,"actor":a,"obj":o,"loc":loc,"listener":lst})
def rep1(evs):
    world={o:"study" for o in OBJS}; bel={c:{o:"study" for o in OBJS} for c in CH}
    for e in sorted(evs,key=lambda e:e["day"]):
        op,a,o=e["op"],e["actor"],e["obj"]
        if op=="public_move": world[o]=e["loc"]; [bel[c].__setitem__(o,e["loc"]) for c in CH]
        elif op=="secret_move": world[o]=e["loc"]; bel[a][o]=e["loc"]
        elif op=="tell": bel[e["listener"]][o]=bel[a][o]
    return world,bel
S1=[]; tmpl=set()
for _ in range(12):
    evs=[]
    for d in range(1,17):
        op=rng.choices(["public_move","secret_move","tell"],weights=[0.25,0.45,0.30])[0]
        a,o=rng.choice(CH),rng.choice(OBJS); loc=rng.choice(LOCS) if op!="tell" else ""
        lst=rng.choice([c for c in CH if c!=a]) if op=="tell" else ""
        evs.append({"day":d,"op":op,"actor":a,"obj":o,"loc":loc,"listener":lst})
    narr=list(evs); idx=rng.sample(range(len(narr)),4); sh=[narr[i] for i in idx]; rng.shuffle(sh)
    for i,e in zip(idx,sh): narr[i]=e
    lines=[render_unseen(rng,e) for e in narr]; tmpl|=set(lines)
    w,b=rep1(evs); qo=rng.choice(OBJS); fb=[c for c in CH if b[c][qo]!=w[qo]]; qc=rng.choice(fb) if fb else rng.choice(CH)
    ic=rng.random()<0.5
    act=(w[qo] if w[qo]!=b[qc][qo] else rng.choice([l for l in LOCS if l!=b[qc][qo]])) if ic else b[qc][qo]
    # baselines: last mentioned loc for qo in narrative order
    lm="study"
    for e in narr:
        if e["obj"]==qo and e["loc"]: lm=e["loc"]
    lastpub="study"
    for e in evs:
        if e["obj"]==qo and e["op"]=="public_move": lastpub=e["loc"]
    S1.append(dict(w=w[qo],b=b[qc][qo],ic=ic,lm=lm,lastpub=lastpub,fb=bool(fb)))
print("Exp98 1st-order n=12: true_world==study:",sum(s["w"]=="study" for s in S1),"/12; is_cont True:",sum(s["ic"] for s in S1),"/12; q_char has false belief:",sum(s["fb"] for s in S1))
print("  belief==study:",sum(s["b"]=="study" for s in S1),"/12 (zero-shot belief 41.7%=5/12)")
print("  last-mentioned-loc world baseline:",np.mean([s["lm"]==s["w"] for s in S1]),"; last-public-move belief baseline:",np.mean([s["lastpub"]==s["b"] for s in S1]))
S2=[]
for _ in range(12):
    evs=[]
    for d in range(1,13):
        op=rng.choices(["public_move","secret_move","peek_move"],weights=[0.25,0.35,0.40])[0]
        a,loc=rng.choice(CH),rng.choice(LOCS); wc=rng.choice([c for c in CH if c!=a]) if op=="peek_move" else ""
        evs.append({"day":d,"op":op,"actor":a,"obj":"key","loc":loc,"listener":wc})
    lines=[render_unseen(rng,e) for e in evs]; tmpl|=set(lines)
    _,b1,b2=rep2(evs); c=[(x,y) for x in CH for y in CH if x!=y and b2[x][y]!=b1[y]]
    qx,qy=rng.choice(c) if c else ("Alice","Bob"); S2.append((b2[qx][qy],last_public(evs)))
print("Exp98 2nd-order n=12 gold==study:",sum(g=="study" for g,_ in S2),"/12; last-public heuristic acc:",np.mean([g==l for g,l in S2]))
print("distinct unseen templates used:",len(tmpl),sorted(tmpl))
