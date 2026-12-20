import numpy as np, collections
PROBS=[0.13,0.09,0.12,0.08,0.11,0.14,0.14,0.09,0.10]
class Sim:
    def __init__(s,gc=True): s.env={"a":0,"b":1,"c":2}; s.heap={0:1,1:1,2:1}; s.nid=3; s.gc=gc
    def step(s,op):
        e,h=s.env,s.heap
        if op==0: e["a"],e["b"]=e["b"],e["a"]
        elif op==1: e["b"],e["c"]=e["c"],e["b"]
        elif op==2: e["b"]=e["a"]
        elif op==3: e["c"]=e["b"]
        elif op==4: h[s.nid]=1; e["b"]=s.nid; s.nid+=1
        elif op in (5,8): h[e["a"]]+=1
        elif op==6: h[e["b"]]+=1
        if s.gc:
            live=set(e.values())
            for o in list(h):
                if o not in live: del h[o]
    def L(s,v): return s.heap[s.env[v]]%4
    def al(s,x,y): return s.env[x]==s.env[y]
def truth(s,name,q="a"):
    env,heap=dict(s.env),dict(s.heap); nid=10**6
    if name in("alias_mutate_b","alias_mut_b","mut_b"): heap[env["b"]]+=1
    elif name in("rebind_then_mutate_b","rebind_b"): heap[nid]=2; env["b"]=nid
    elif name in("mutate_c_alias","mut_c"): heap[env["c"]]+=1
    elif name=="mut_a": heap[env["a"]]+=1
    elif name=="rebind_c": heap[nid]=2; env["c"]=nid
    elif name=="swap_ab": env["a"],env["b"]=env["b"],env["a"]
    elif name=="swap_ac": env["a"],env["c"]=env["c"],env["a"]
    elif name=="alias_cb": env["c"]=env["b"]; heap[env["c"]]+=1
    elif name in("swap_ab_then_mutate_b","swap_ab_then_mut_b"): env["a"],env["b"]=env["b"],env["a"]; heap[env["b"]]+=1
    elif name in("swap_ac_then_mutate_c","swap_ac_then_mut_c"): env["a"],env["c"]=env["c"],env["a"]; heap[env["c"]]+=1
    elif name in("alias_c_to_a_then_double_mut","alias_ca_double_mut"): env["c"]=env["a"]; heap[env["c"]]+=1; heap[env["b"]]+=1
    elif name=="swap_bc_then_mut_c": env["b"],env["c"]=env["c"],env["b"]; heap[env["c"]]+=1
    return heap[env[q]]%4, env["a"]==env["b"]
def gen(n,plen,sufs,seed,gc=True,qcycle=False):
    rng=np.random.default_rng(seed); out=[]
    for i in range(n):
        ops=rng.choice(9,size=plen,p=PROBS).tolist(); s=Sim(gc)
        for o in ops: s.step(o)
        name=sufs[i%len(sufs)]; q=["a","b","c"][i%3] if qcycle else "a"
        lab,alab=truth(s,name,q)
        out.append(dict(s=s,name=name,q=q,lab=lab,alab=alab,snap=(tuple(s.al(x,y) for x in "abc" for y in "abc"),tuple(s.L(v) for v in "abc"))))
    return out
def report(tag,items):
    labs=[it["lab"] for it in items]; cnt=collections.Counter(labs)
    maj=max(cnt.values())/len(labs)
    copy=np.mean([it["lab"]==it["s"].L(it["q"]) for it in items])
    # swapped: perfect reader given neighbour's state
    sw=np.mean([items[i]["lab"]==truth(items[(i+1)%len(items)]["s"],items[i]["name"],items[i]["q"])[0] for i in range(len(items))])
    allal=np.mean([it["s"].al("a","b") and it["s"].al("b","c") for it in items])
    print(f"{tag}: n={len(items)} labels={dict(sorted(cnt.items()))} majority={maj:.3f} copy_card_len={copy:.3f} perfect_reader_swapped={sw:.3f} frac_all_aliased={allal:.3f}")
    return items
SEEN=["alias_mutate_b","rebind_then_mutate_b","mutate_c_alias"]
U90=["swap_ab_then_mutate_b","swap_ac_then_mutate_c"]
U97=U90+["alias_c_to_a_then_double_mut"]
print("== Exp 90"); report("train N8",gen(240,8,SEEN,90001)); report("seen N256",gen(60,256,SEEN,90101)); u90=report("unseen N256",gen(60,256,U90,90201))
print("== Exp 97"); tr97=report("train N8",gen(180,8,SEEN,97001)); report("seen N256",gen(60,256,SEEN,97101)); u97=report("unseen N256",gen(60,256,U97,97201))
# heuristic for unseen: apply seen-suffix rule to the LAST mutation line, ignoring swap/assign lines
def seenrule(it):
    s=it["s"]; n=it["name"]
    if n.startswith("swap_ab"): return (s.L("a")+s.al("a","b"))%4
    if n.startswith("swap_ac"): return (s.L("a")+s.al("a","c"))%4
    if n.startswith("alias_c"): return (s.L("a")+s.al("a","b"))%4
for name in U97:
    sub=[it for it in u97 if it["name"]==name]
    print(f"  Exp97 unseen {name}: n={len(sub)} seen-rule-heuristic acc={np.mean([seenrule(it)==it['lab'] for it in sub]):.3f} copy={np.mean([it['s'].L('a')==it['lab'] for it in sub]):.3f} labels={collections.Counter(it['lab'] for it in sub)}")
print("  Exp97 unseen overall seen-rule heuristic:", np.mean([seenrule(it)==it['lab'] for it in u97]))
# (aliasing 'a=b' in unseen tests)
print("== Exp 100 (no GC)")
tr=report("train N8",gen(150,8,["alias_mut_b","rebind_b","mut_c"],10001,gc=False)); te=report("test N64",gen(48,64,["alias_mut_b","rebind_b","mut_c"],10002,gc=False))
keys={ (it["snap"],it["name"]):it["lab"] for it in tr}
cov=[(it["snap"],it["name"]) in keys for it in te]
acc=[keys.get((it["snap"],it["name"]))==it["lab"] for it in te]
print(f"  Exp100 exact (snap,suffix) lookup from N=8 train: coverage={np.mean(cov):.3f} acc={np.mean(acc):.3f}; distinct train keys={len(keys)}")
print("== Exp 102")
TP=["mut_a","mut_b","mut_c","rebind_b","rebind_c","swap_ab","swap_ac","alias_cb"]
UC=["swap_ab_then_mut_b","swap_ac_then_mut_c","alias_ca_double_mut","swap_bc_then_mut_c"]
report("train N8",gen(160,8,TP,10201,qcycle=True))
for tag,seed,pl in (("unseen N256",10202,256),("unseen N1024",10203,1024)):
    it=report(tag,gen(48,pl,UC,seed,qcycle=True))
    a24=[x["alab"] for x in it[:24]]
    print(f"   alias YES rate (first 24)={np.mean(a24):.3f} -> majority alias baseline={max(np.mean(a24),1-np.mean(a24)):.3f}; alias unchanged from card={np.mean([x['alab']==x['s'].al('a','b') for x in it[:24]]):.3f}")
