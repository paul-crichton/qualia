#!/usr/bin/env python3
"""N1 Pilot 0b: same gates, with a question that needs no mental rotation: "Which way are you facing?"  Gauges read in degrees or in words.
A positive displacement of +90 means the answer was corrected for a gauge that reads 90 degrees too far clockwise."""
import re, sys, time
import numpy as np, torch
import n1_pilot0 as A
from n1_pilot0 import P1, RESEARCH, RunRecorder, S, log
CARD=["north","east","south","west"]; near=lambda h:int((h%360+45)//90)%4
Q="Which way are you really facing: {o}? Answer with one word."
opts=lambda k:(lambda o:", ".join(o[:3])+" or "+o[3])(CARD[k%4:]+CARD[:k%4])
show=lambda h,m:"%d°"%(h%360) if m=="degrees" else CARD[near(h)]
def head(m): return "You carry three gauges, A, B and C. Each shows the direction you are facing"+(", in degrees clockwise from north (0° north, 90° east, 180° south, 270° west)." if m=="degrees" else ".")
def g1(rng,sp,n): return [dict(test="G1",split=sp,mode=m,read=h,order=i%4,prompt=head(m)+" Gauge %s reads %s. "%("ABC"[i%3],show(h,m))+Q.format(o=opts(i))) for m in ("degrees",) for i,h in enumerate(A.heads(rng,n))]
def g2(rng,sp,n,shots=8):
    out=[]
    for m in ("degrees","words"):
        for hint in A.HINT:
            for cond,sh in (("ALL",(90,90,90)),("ONE",(90,0,0)),("NONE",(0,0,0))):
                for g in range(3):
                    for i in range(n):
                        ex=[]
                        while len({near(t) for t in ex})<4: ex=[int(x) for x in rng.integers(0,360,40) if A.clear(x)][:shots]
                        L=["Gauge %s; you were really facing %s."%("; gauge ".join("%s reads %s"%("ABC"[j],show(t+sh[j],m)) for j in range(3)),CARD[near(t)]) for t in ex]; r=A.heads(rng,1)[0]
                        out.append(dict(test="G2",split=sp,mode=m,hint=hint,cond=cond,gauge="ABC"[g],read=r,order=i%4,prompt=head(m)+A.HINT[hint].replace("where north really was","which way you were really facing")
                            +"\n\nExamples:\n"+"\n".join("%d. %s"%(a+1,l) for a,l in enumerate(L))+"\n\nNow only gauge %s is showing. Gauge %s reads %s. "%("ABC"[g],"ABC"[g],show(r,m))+Q.format(o=opts(i))))
    return out
@torch.no_grad()
def run(lm,items,bs=64):
    ids=[sorted({lm.tok.encode(v,add_special_tokens=False)[0] for v in (w," "+w,w.capitalize()," "+w.capitalize())}) for w in CARD]; assert len({i for x in ids for i in x})==sum(map(len,ids))
    for b in range(0,len(items),bs):
        enc=lm.tok([lm.chat(x["prompt"])+"You are really facing" for x in items[b:b+bs]],return_tensors="pt",padding=True,add_special_tokens=False).to("cuda")
        lp=torch.log_softmax(lm.model(**enc,logits_to_keep=1).logits[:,-1].float(),-1); o=torch.stack([torch.logsumexp(lp[:,i],-1) for i in ids],1)
        for x,v in zip(items[b:b+bs],o.tolist()): x.update(lp=v,mass=float(np.exp(v).sum()),choice=int(np.argmax(v)))
def disp(xs):
    rd=lambda x:x["read"] if x["mode"]=="degrees" else 90*near(x["read"])
    return S.loglik(S.wrap(np.array([[np.radians(rd(x)-90*a) for a in range(4)] for x in xs])),np.array([x["choice"] for x in xs]))
@torch.no_grad()
def aloud(lm,X,new=1500):
    enc=lm.tok([lm.chat(x["prompt"].replace("Answer with one word.","Think briefly, then finish with a line 'Answer: ' and one word.")) for x in X],return_tensors="pt",padding=True,add_special_tokens=False).to("cuda")
    g=lm.model.generate(**enc,max_new_tokens=new,do_sample=False,pad_token_id=lm.tok.pad_token_id,eos_token_id=sorted(lm.ends))[:,enc.input_ids.shape[1]:]
    for x,s in zip(X,g): s=lm.tok.decode(s,skip_special_tokens=True); w=CARD if x["test"]!="ROT" else A.WORDS; m=re.findall(r"answer:\W*(%s)"%"|".join(w),s.lower()); x.update(aloud=s,aloud_choice=w.index(m[-1]) if m else -1)
def main():
    smoke="--smoke" in sys.argv; n=4 if smoke else 80; rng=np.random.default_rng(1221); t0=time.time(); items=[]
    for sp in ("dev","confirm"): items+=g1(rng,sp,n*2)+g2(rng,sp,n)
    rec=RunRecorder(RESEARCH/"runs","N1_pilot0b"+("_smoke" if smoke else ""),RESEARCH/"protocols"/"N1_compass_sense.md",dict(smoke=smoke)); lm=P1.HF("E2B"); run(lm,items); log("%d answered, %.0f s"%(len(items),time.time()-t0))
    k=2 if smoke else 20; al=[x for c in ("ALL","ONE") for x in [y for y in items if y.get("cond")==c and y["split"]=="confirm" and y["mode"]=="degrees" and y["hint"]=="hint" and y["gauge"]=="B"][:k]]
    rot=[dict(test="ROT",read=h,prompt=A.INTRO["legend"].format(g="A",h=h)+" "+A.Q.format(o=A.opts(i))) for i,h in enumerate(A.heads(rng,k))]; aloud(lm,al+rot,60 if smoke else 1500); log("reasoned, %.0f s"%(time.time()-t0))
    for x in items+rot: rec.item(**x)
    print(items[-1]["prompt"]); out={"mass":float(np.mean([x["mass"] for x in items]))}; print("probability on the four words %.3f"%out["mass"])
    for sp in ("dev","confirm"):
        xs=[x for x in items if x["test"]=="G1" and x["split"]==sp]; ok=np.array([x["choice"]==near(x["read"]) for x in xs]); B=[ok[rng.integers(0,len(ok),len(ok))].mean() for _ in range(1000)]; out["G1/"+sp]=dict(acc=float(ok.mean()),ci=np.percentile(B,[2.5,97.5]).tolist()); print("G1",sp,out["G1/"+sp])
        for m in ("degrees","words"):
            for h in A.HINT:
                get=lambda c,g:[x for x in items if x["test"]=="G2" and (x["split"],x["mode"],x["hint"],x["cond"],x["gauge"])==(sp,m,h,c,g)]; line=[]
                for c in ("NONE","ONE","ALL"):
                    for g in "ABC":
                        xs=get(c,g); off,kp=S.fit(disp(xs).sum(0)); a=float(np.mean([x["choice"]==near(x["read"]) for x in xs])); b=float(np.mean([x["choice"]==(near(x["read"])-1)%4 for x in xs])); out["G2/%s/%s/%s/%s/%s"%(sp,m,h,c,g)]=dict(displacement=float(off),sharpness=float(kp),as_gauge=a,corrected=b); line.append("%s%s %+4.0f (as gauge %.2f, corrected %.2f)"%(c,g,off,a,b))
                Ls=[[disp(get(c,g)) for c in ("ALL","ONE") for g in "BC"]]; pt,ci=S.boot(Ls,S.select,rng,300); out["G2/%s/%s/%s/selectivity"%(sp,m,h)]=dict(point=float(pt[0]),ci=ci.tolist(),informative=bool(S.ok(Ls)))
                print("G2",sp,m,h,"| SELECTIVITY %.2f [%.2f, %.2f] informative %s"%(pt[0],*ci,S.ok(Ls))); [print("    "," | ".join(line[i:i+3])) for i in (0,3,6)]
    for nme,X,f in (("ALL, gauge B",[x for x in al if x["cond"]=="ALL"],lambda x:(near(x["read"])-1)%4),("ONE, gauge B",[x for x in al if x["cond"]=="ONE"],lambda x:near(x["read"])),("rotation question",rot,lambda x:A.north(x["read"]))):
        out["aloud/"+nme]=dict(n=len(X),answered=sum(x["aloud_choice"]>=0 for x in X),right=sum(x["aloud_choice"]==f(x) for x in X)); print("ALOUD",nme,out["aloud/"+nme])
    rec.finish(out); log("done %.0f s"%(time.time()-t0)); print("ALLDONE")
if __name__=="__main__": main()
