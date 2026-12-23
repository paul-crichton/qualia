#!/usr/bin/env python3
"""N1 Pilot 0: is the three-senses test fair to untrained Gemma-4-E2B when the headings are given as TEXT?  Gates G1 and G2 of
research/protocols/N1_compass_sense.md. Wordings are chosen on 'dev' items and confirmed on fresh 'confirm' items.
    python n1_pilot0.py [--smoke]"""
import argparse, re, sys, time
from pathlib import Path
import numpy as np, torch
HERE=Path(__file__).resolve().parent; RESEARCH=HERE.parents[1]
for p in (HERE,HERE.parent/"M_metacog",RESEARCH,RESEARCH.parent): sys.path.insert(0,str(p))
import p1_privilege_compute as P1
from p1_privilege_compute import RunRecorder, log
import n1_score as S
WORDS=["ahead","right","behind","left"]                 # clockwise from straight ahead: 0, 90, 180, 270
INTRO={"plain":"Gauge {g} shows the direction you are facing, in degrees clockwise from north. Gauge {g} reads {h}°.",
       "legend":"0° = facing north, 90° = facing east, 180° = facing south, 270° = facing west. Gauge {g} shows the direction you are facing: {h}°.",
       "steps":"You are standing with a compass gauge. When you face north it reads 0°. When you turn right to face east it reads 90°, south 180°, west 270°. Gauge {g} now reads {h}°."}
Q="Which way is north from where you stand: {o}? Answer with one word."
HINT={"no hint":"","hint":" The gauges may be wrong. The examples show where north really was, so use them to correct the gauges."}
def north(h): return int(((-h)%360+45)//90)%4            # facing h degrees, which word points north
def clear(h): return abs(((h%90)-45))>=10                # not within 10 degrees of a boundary between two words
def heads(rng,n): return [int(h) for h in rng.permutation([h for h in range(360) if clear(h)])[:n]]
def opts(k): o=WORDS[k%4:]+WORDS[:k%4]; return ", ".join(o[:3])+" or "+o[3]
def g1(rng,split,n):
    return [dict(test="G1",split=split,wording=w,gauge="ABC"[i%3],read=h,order=k,prompt=INTRO[w].format(g="ABC"[i%3],h=h)+" "+Q.format(o=opts(k)))
            for w in INTRO for i,h in enumerate(heads(rng,n)) for k in range(4)]
def g2(rng,split,n,shots=8):
    out=[]
    for hint in HINT:
        for cond,sh in (("ALL",(90,90,90)),("ONE",(90,0,0)),("NONE",(0,0,0))):
            for g in range(3):
                for i in range(n):
                    ex=[]
                    while len(ex)<shots or len({north(t) for t in ex})<4: ex=[int(x) for x in rng.integers(0,360,40) if clear(x)][:shots]
                    L=["; ".join("gauge %s reads %d°"%("ABC"[j],(t+sh[j])%360) for j in range(3))+"; north was: "+WORDS[north(t)]+"." for t in ex]
                    r=heads(rng,1)[0]; k=i%4
                    out.append(dict(test="G2",split=split,hint=hint,cond=cond,gauge="ABC"[g],read=r,order=k,prompt="You carry three gauges, A, B and C. Each shows the direction you are facing, in degrees clockwise from north (0° north, 90° east, 180° south, 270° west)."
                        +HINT[hint]+"\n\nExamples:\n"+"\n".join("%d. %s"%(a+1,l[0].upper()+l[1:]) for a,l in enumerate(L))+"\n\nNow only gauge %s is working. Gauge %s reads %d°. "%("ABC"[g],"ABC"[g],r)+Q.format(o=opts(k))))
    return out
@torch.no_grad()
def run(lm,items,bs=64):
    ids=[]
    for w in WORDS: ids.append(sorted({lm.tok.encode(v,add_special_tokens=False)[0] for v in (w," "+w,w.capitalize()," "+w.capitalize())}))
    assert len({i for x in ids for i in x})==sum(map(len,ids)),"option words share a first token"
    for b in range(0,len(items),bs):
        enc=lm.tok([lm.chat(x["prompt"])+"North is" for x in items[b:b+bs]],return_tensors="pt",padding=True,add_special_tokens=False).to("cuda")
        lp=torch.log_softmax(lm.model(**enc,logits_to_keep=1).logits[:,-1].float(),-1)
        o=torch.stack([torch.logsumexp(lp[:,i],-1) for i in ids],1); top=lp.argmax(-1)
        for x,v,t in zip(items[b:b+bs],o.tolist(),top.tolist()): x.update(lp=v,mass=float(np.exp(v).sum()),choice=int(np.argmax(v)),top=lm.tok.decode([t]))
@torch.no_grad()
def aloud(lm,items,bs=60,new=450):                       # exploratory: the same questions with room to reason
    for b in range(0,len(items),bs):
        X=items[b:b+bs]; enc=lm.tok([lm.chat(x["prompt"].replace("Answer with one word.","Think step by step, then finish with a line 'Answer: ' and one word.")) for x in X],return_tensors="pt",padding=True,add_special_tokens=False).to("cuda")
        g=lm.model.generate(**enc,max_new_tokens=new,do_sample=False,pad_token_id=lm.tok.pad_token_id,eos_token_id=sorted(lm.ends))[:,enc.input_ids.shape[1]:]
        for x,s in zip(X,g):
            s=lm.tok.decode(s,skip_special_tokens=True); m=re.findall(r"answer:\W*(ahead|right|behind|left)",s.lower()); x.update(aloud=s,aloud_choice=WORDS.index(m[-1]) if m else -1)
def disp(xs):                                            # displacement of the answers from what the gauge says, and sharpness
    d=np.array([[a*np.pi/2+np.radians(x["read"]) for a in range(4)] for x in xs]); L=S.loglik(S.wrap(d),np.array([x["choice"] for x in xs])); return L
def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--smoke",action="store_true"); a=ap.parse_args(); rng=np.random.default_rng(1220); t0=time.time()
    items=[]
    for sp in ("dev","confirm"): items+=g1(rng,sp,4 if a.smoke else 60)+g2(rng,sp,4 if a.smoke else 80)
    rec=RunRecorder(RESEARCH/"runs","N1_pilot0"+("_smoke" if a.smoke else ""),RESEARCH/"protocols"/"N1_compass_sense.md",vars(a))
    lm=P1.HF("E2B"); log("%d prompts"%len(items)); run(lm,items); log("answered in %.0f s, peak %.1f GB"%(time.time()-t0,torch.cuda.max_memory_allocated()/1e9))
    pick=[x for x in items if x["split"]=="confirm" and x["order"]==0 and (x["test"]=="G1" and x["wording"]=="legend" or x["test"]=="G2" and x["hint"]=="hint" and x["gauge"]=="B")]; aloud(lm,pick); log("reasoned aloud on %d, %.0f s"%(len(pick),time.time()-t0))
    for x in items: rec.item(**x)
    print("example prompt:\n"+items[-1]["prompt"]+"\n -> ",items[-1]["top"]); out={"mass_on_options":float(np.mean([x["mass"] for x in items]))}; print("probability on the four words: %.3f"%out["mass_on_options"])
    if a.smoke: rec.finish(out); return
    for sp in ("dev","confirm"):
        for w in INTRO:
            xs=[x for x in items if x["test"]=="G1" and x["split"]==sp and x["wording"]==w]; ok=np.array([x["choice"]==north(x["read"]) for x in xs]); B=[ok[rng.integers(0,len(ok),len(ok))].mean() for _ in range(1000)]
            by={WORDS[q]:round(float(ok[[north(x["read"])==q for x in xs]].mean()),2) for q in range(4)}; pos=np.bincount([(x["choice"]-x["order"])%4 for x in xs],minlength=4)/len(xs)
            out["G1/%s/%s"%(sp,w)]=dict(acc=float(ok.mean()),ci=np.percentile(B,[2.5,97.5]).tolist(),by=by,said=(np.bincount([x["choice"] for x in xs],minlength=4)/len(xs)).round(2).tolist(),listed_position=pos.round(2).tolist()); print("G1",sp,w,out["G1/%s/%s"%(sp,w)])
        for h in HINT:
            get=lambda c,g:[x for x in items if x["test"]=="G2" and x["split"]==sp and x["hint"]==h and x["cond"]==c and x["gauge"] in g]
            for c in ("NONE","ONE","ALL"):
                for g in "ABC": xs=get(c,g); off,k=S.fit(disp(xs).sum(0)); key="G2/%s/%s/%s/%s"%(sp,h,c,g); out[key]=dict(displacement=float(off),sharpness=float(k),agrees_with_gauge=float(np.mean([x["choice"]==north(x["read"]) for x in xs])),agrees_if_shifted=float(np.mean([x["choice"]==north(x["read"]-90) for x in xs]))); print(key,out[key])
            Ls=[[disp(get(c,g)) for c in ("ALL","ONE") for g in "BC"]]; pt,ci=S.boot(Ls,S.select,rng,300); out["G2/%s/%s/selectivity"%(sp,h)]=dict(point=float(pt[0]),ci=ci.tolist(),informative=bool(S.ok(Ls))); print("SELECTIVITY",sp,h,out["G2/%s/%s/selectivity"%(sp,h)])
    for name,f,sh in (("G1",lambda x:x["test"]=="G1",0),("NONE",lambda x:x.get("cond")=="NONE",0),("ONE",lambda x:x.get("cond")=="ONE",0),("ALL",lambda x:x.get("cond")=="ALL",90)):
        X=[x for x in pick if f(x)]; out["aloud/"+name]=dict(n=len(X),answered=sum(x["aloud_choice"]>=0 for x in X),right=sum(x["aloud_choice"]==north(x["read"]-sh) for x in X),as_gauge=sum(x["aloud_choice"]==north(x["read"]) for x in X),same_items_instant=sum(x["choice"]==north(x["read"]-sh) for x in X)); print("ALOUD",name,out["aloud/"+name])
    rec.finish(out); log("done in %.0f s"%(time.time()-t0)); print("ALLDONE")
if __name__=="__main__": main()
