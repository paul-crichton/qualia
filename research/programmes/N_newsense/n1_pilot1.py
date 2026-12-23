#!/usr/bin/env python3
"""N1 Pilot 1: can E2B learn to match new senses at all? One LINKED seed, TAUGHT links only (A->B, B->C). Untaught links and naming on B or C are never
computed here. Settings are chosen on dev items at trained headings; final numbers come from fresh items.   python n1_pilot1.py [--smoke]"""
import json, random, sys, time
import numpy as np, torch
import n1_senses as N
if not N.quiet(): print("ALLDONE not started: the card is in use"); sys.exit()
import l0_lesion_feasibility as L0
from p1_privilege_compute import HF, RunRecorder, log
SMOKE="--smoke" in sys.argv; LINKS=["AB","BC"]; FAMS=["capital","add","sort","decimal","openbook","logic"]
CONF=[dict(name="all layers, lr 3e-4",layers=35,lr=3e-4),dict(name="all layers, lr 1e-4",layers=35,lr=1e-4),dict(name="first 15 layers, lr 3e-4",layers=15,lr=3e-4),dict(name="all layers, lr 1e-3",layers=35,lr=1e-3)]   # changed 2026-12-23: 1e-3 failed on the Mac
rec=RunRecorder(N.RESEARCH/"runs","N1_pilot1"+("_smoke" if SMOKE else ""),N.RESEARCH/"protocols"/"N1_compass_sense.md",dict(conf=CONF,links=LINKS)); t0=time.time()
lm=HF("E2B"); S=N.Senses(lm,seed=100); log("signal size (typical token norm) %.1f, %d text layers"%(S.norm,len(S.layers)))
rng=np.random.default_rng(5); it=L0.build(); cap=6 if SMOKE else 40
tr=[x for f in FAMS for x in [y for y in it if y["family"]==f and y["half"]=="select"][:cap]]; te=[x for f in FAMS for x in [y for y in it if y["family"]==f and y["half"]=="test"][:cap]]
keep=N.ordinary(lm,tr); base=np.mean([L0.correct(x,a[2]) for x,a in zip(te,N.ordinary(lm,te))]); log("ordinary questions: %d to keep, %d to test, original accuracy %.2f"%(len(keep),len(te),base))
dev=N.match_items(np.random.default_rng(1),LINKS,96,False); n=32 if SMOKE else 400
fresh={"trained headings":N.match_items(np.random.default_rng(2),LINKS,n,False),"held-out headings":N.match_items(np.random.default_rng(3),LINKS,n,True)}
log("before training: taught links %.2f"%S.acc(dev)); out={"base_ordinary":float(base),"before":S.acc(dev),"conf":{}}; best=None
for c in CONF[:1] if SMOKE else CONF:
    torch.cuda.reset_peak_memory_stats(); P=S.add_lora(range(min(c["layers"],len(S.layers))),mlp=c.get("mlp",False)); log("== %s (%d adapters)"%(c["name"],len(S.lora)))
    cv=N.train_links(S,LINKS,P,np.random.default_rng(7),20 if SMOKE else 900,c["lr"],keep,dev,every=10 if SMOKE else 100,log=log); log("   peak %.1f GB"%(torch.cuda.max_memory_allocated()/1e9)); o=np.mean([L0.correct(x,a[2]) for x,a in zip(te,N.ordinary(lm,te))])
    out["conf"][c["name"]]=dict(curve=cv,ordinary=float(o),dev=cv[-1][1]); log("   ordinary questions %.2f (was %.2f)"%(o,base)); score=cv[-1][1] if o>=.9*base else -1
    if best is None or score>best[0]: best=(score,c["name"],{k:(a.detach().cpu().clone(),b.detach().cpu().clone()) for k,(a,b) in S.lora.items()},c)
_,name,W,c=best; S.add_lora(range(min(c["layers"],len(S.layers))),mlp=c.get("mlp",False))
with torch.no_grad():
    for k,(a,b) in S.lora.items(): a.copy_(W[k][0]); b.copy_(W[k][1])
log("chosen: "+name); out["chosen"]=name
for k,X in fresh.items():
    y=np.array([x["ans"] for x in X]); a=S.answer(X); s=S.answer(X,shuffle=np.random.default_rng(4)); L=np.array([x["link"] for x in X])
    out[k]=dict(acc=float((a==y).mean()),by_link={l:float((a==y)[L==l].mean()) for l in LINKS},shuffled=float((s==y).mean()),positions=(np.bincount(a,minlength=4)/len(a)).round(2).tolist()); log("%s: %s"%(k,out[k]))
    for x,v,w in zip(X,a,s): rec.item(set=k,**x,said=int(v),said_shuffled=int(w))
torch.save(dict(lora=W,g={k:v.cpu() for k,v in S.g.items()},conf=c),rec.dir/"adapter.pt"); rec.finish(out); log("done in %.0f s"%(time.time()-t0)); print("ALLDONE")
