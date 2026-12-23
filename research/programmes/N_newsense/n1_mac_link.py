"""N1 on the Mac: can 4-bit E2B learn ONE taught link (A->B) between new senses? Feasibility only; taught link only, nothing untaught is computed.
PYTHONPATH=<LM Studio mlx site-packages> python3.11 n1_mac_link.py --steps 300 --lr 3e-4 [--bs 16] [--name x]"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, mlx.core as mx, mlx.nn as nn, mlx.optimizers as optim
from mlx.utils import tree_flatten
from mlx_lm.tuner.utils import linear_to_lora_layers
H=Path(__file__).resolve().parent
for p in (H,H.parent/"E_self_access",H.parent/"M_metacog",H.parents[1],H.parents[2]): sys.path.insert(0,str(p))
import n1_items as I, m0_tasks as T
from e1c_cross_model import LM
q=argparse.ArgumentParser(); q.add_argument("--steps",type=int,default=300); q.add_argument("--lr",type=float,default=3e-4); q.add_argument("--bs",type=int,default=16); q.add_argument("--every",type=int,default=50); q.add_argument("--name",default="probe"); q.add_argument("--links",default="AB",help="taught links, comma-separated"); q.add_argument("--minutes",type=float,default=60); q.add_argument("--ord",type=int,default=30); q.add_argument("--keep",type=int,default=0,help="ordinary questions per step, answered as the original model did"); a=q.parse_args()
LK=a.links.split(","); mx.set_cache_limit(int(1e9)); log=lambda *x:print(time.strftime("%H:%M:%S"),*x,flush=True)
lm=LM("G",str(Path.home()/"Downloads")); G=lm.model.language_model; M=G.model; emb=M.embed_tokens; DIG=[lm.enc(str(i))[0] for i in (1,2,3,4)]
tn=np.array(mx.linalg.norm(emb(mx.array([lm.enc("The library is open until nine and the train leaves from the second platform")])).astype(mx.float32),axis=-1)); norm=float(np.median(tn))
r=np.random.default_rng(9100); D=emb(mx.array([[5]])).shape[-1]; g={s:np.linalg.qr(r.normal(size=(D,2)))[0]*norm for s in "ABC"}
def sig(s,deg): t=np.radians(deg); return np.stack([np.cos(t),np.sin(t)],-1)@g[s].T
P={l:I.encode("<bos><|turn>user\n"+I.match_prompt(l)+"<turn|>\n<|turn>model\n",lm.enc) for l in LK}; assert len({len(v) for v in P.values()})==1
def batch(items,shuffle=None):
    ids=np.array([P[x["link"]] for x in items]); add=np.zeros((*ids.shape,D),np.float32)
    for i,x in enumerate(items):
        w=np.flatnonzero(np.isin(ids[i],list(I.PID.values()))); assert len(w)==5; t=x["target"] if shuffle is None else int(shuffle.integers(360))
        add[i,w[0]]=sig(x["link"][0],t); add[i,w[1:]]=sig(x["link"][1],np.array(x["opts"]))
    return mx.array(ids),mx.array(add),mx.array([x["ans"] for x in items])
def scores(_,ids,add): e=emb(ids); h=M(ids,input_embeddings=e+add.astype(e.dtype))[:,-1]; return emb.as_linear(h).astype(mx.float32)     # before the soft cap, which keeps the order
def answer(items,shuffle=None):
    out=[]
    for b in range(0,len(items),32): ids,add,_=batch(items[b:b+32],shuffle); out+=np.array(scores(None,ids,add)[:,mx.array(DIG)]).argmax(-1).tolist()
    return np.array(out)
Y=lambda X:np.array([x["ans"] for x in X])
dev=I.match_items(np.random.default_rng(1),LK,96,False); allq=T.build(); it=[x for x in allq if x["kind"]=="comp"]; it=[it[i] for i in np.random.default_rng(0).choice(len(it),a.ord,replace=False)]
ordin=lambda:float(np.mean([bool(T.correct(x,lm.greedy(x["prompt"]))) for x in it])) if a.ord else None
fams=lambda:{k:float(np.mean([bool(T.correct(x,lm.greedy(x["prompt"]))) for x in it if x["group"]==k])) for k in ("train","test")}
KP=[]
if a.keep:                                             # families in T.TRAIN only; the test questions above are left out
    used={x["prompt"] for x in it}; pool=[x for x in allq if x["group"]=="train" and x["prompt"] not in used]
    for i in np.random.default_rng(5).choice(len(pool),120,replace=False): u=lm.chat_ids(pool[i]["prompt"]); KP.append((u,lm.enc(lm.greedy(pool[i]["prompt"]))+lm.enc("<turn|>")))
def keep_loss(k):
    B=[KP[i] for i in k]; n=max(len(u)+len(v) for u,v in B); ids=np.zeros((len(B),n),int); R,C,Yt=[],[],[]
    for i,(u,v) in enumerate(B): ids[i,:len(u)+len(v)]=u+v; R+=[i]*len(v); C+=range(len(u)-1,len(u)+len(v)-1); Yt+=v
    z=emb.as_linear(M(mx.array(ids))[mx.array(R),mx.array(C)]).astype(mx.float32); z=mx.tanh(z/30)*30; return nn.losses.cross_entropy(z,mx.array(Yt),reduction="mean")
base=ordin(); basef=fams(); log("prompt %d tokens, signal size %.2f, ordinary %s, link before training %.2f"%(len(P[LK[0]]),norm,base,(answer(dev)==Y(dev)).mean()))
lm.model.freeze(); mx.random.seed(0); linear_to_lora_layers(lm.model,35,{"rank":8,"scale":2.0,"dropout":0.0,"keys":["self_attn.q_proj","self_attn.k_proj","self_attn.v_proj","self_attn.o_proj"]}); log("trainable numbers %d"%sum(v.size for _,v in tree_flatten(lm.model.trainable_parameters())))
opt=optim.AdamW(learning_rate=a.lr,weight_decay=0.); rng=np.random.default_rng(7)
def loss(model,ids,add,y,k=None):
    l=nn.losses.cross_entropy(scores(model,ids,add),mx.array(DIG)[y],reduction="mean"); return (l,mx.array(0.)) if k is None else (l+.5*(kl:=keep_loss(k)),kl)
vg=nn.value_and_grad(lm.model,loss); lm.model.train(); curve=[]; t0=time.time()
for st in range(1,a.steps+1):
    opt.learning_rate=a.lr*min(1,st/30); (l,kl),gr=vg(lm.model,*batch(I.match_items(rng,LK,a.bs,False)),rng.integers(len(KP),size=a.keep).tolist() if a.keep else None); gr,_=optim.clip_grad_norm(gr,1.); opt.update(lm.model,gr); mx.eval(lm.model.trainable_parameters(),opt.state,l)
    if st in (1,5) or st%a.every==0:
        hit=answer(dev)==Y(dev); by=[float(hit[[x["link"]==q for x in dev]].mean()) for q in LK]; c=min(by); curve.append((st,by,c,float(l),float(kl))); log("step %4d  "%st+" ".join("%s %.2f"%z for z in zip(LK,by))+"  loss %.2f  keep %.2f  %.2f s/step  peak %.1f GB"%(float(l),float(kl),(time.time()-t0)/st,mx.get_peak_memory()/1e9))
        if len(curve)>1 and min(curve[-1][2],curve[-2][2])>=.97 or time.time()-t0>60*a.minutes: break
lm.model.eval(); out=dict(args=vars(a),ordinary_before=base,ordinary_after=ordin(),families_before=basef,families_after=fams(),curve=curve)
for k,h,s in (("trained headings",False,2),("held-out headings",True,3)):
    X=I.match_items(np.random.default_rng(s),LK,192,h); c=answer(X); sh=answer(X,np.random.default_rng(4)); out[k]=dict(acc=float((c==Y(X)).mean()),by_link={q:float((c==Y(X))[[x["link"]==q for x in X]].mean()) for q in LK},shuffled=float((sh==Y(X)).mean()),positions=(np.bincount(c,minlength=4)/len(c)).round(2).tolist()); log(k,out[k])
log("ordinary questions %s -> %s; by family group %s -> %s"%(base,out["ordinary_after"],basef,out["families_after"])); p=H.parents[1]/"runs"/"N1_mac_link"; p.mkdir(parents=True,exist_ok=True); json.dump(out,open(p/(a.name+".json"),"w"),indent=1); mx.save_safetensors(str(p/(a.name+"_lora.safetensors")),dict(tree_flatten(lm.model.trainable_parameters()))); print("ALLDONE")
