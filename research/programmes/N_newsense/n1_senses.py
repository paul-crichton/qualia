"""New senses for Gemma-4-E2B: signals added at placeholder tokens, LoRA by hooks, the matching task, and training. Shared by all N1 stages."""
import subprocess, sys, time
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
HERE=Path(__file__).resolve().parent; RESEARCH=HERE.parents[1]
for p in (HERE,HERE.parent/"M_metacog",RESEARCH,RESEARCH.parent): sys.path.insert(0,str(p))
from n1_items import PH, PID, WORDS, match_items, match_prompt, name_prompt, encode
def quiet(sec=20,util=12,mem=2600):
    """True only if the card stays idle for `sec` seconds: never start on top of someone else's work"""
    for _ in range(sec//2):
        m,u=[int(v) for v in subprocess.run(["nvidia-smi","--query-gpu=memory.used,utilization.gpu","--format=csv,noheader,nounits"],capture_output=True,text=True).stdout.split(",")]
        if u>util or m>mem: print("BUSY: %d MiB, %d%%"%(m,u)); return False
        time.sleep(2)
    return True
class Senses:
    def __init__(self,lm,seed):
        self.lm=lm; self.m=lm.model; self.seed=seed; tok=lm.tok; self.pid={s:tok.convert_tokens_to_ids(t) for s,t in PH.items()}; assert self.pid=={s:PID[t] for s,t in PH.items()}
        self.dig=[tok.encode(str(i),add_special_tokens=False) for i in (1,2,3,4)]; assert all(len(d)==1 for d in self.dig); self.dig=[d[0] for d in self.dig]; self.wid=[tok.encode(w,add_special_tokens=False)[0] for w in WORDS]; assert len(set(self.wid))==4
        emb=self.m.get_input_embeddings(); self.sig=None; ids=tok("The library is open until nine and the train leaves from the second platform",return_tensors="pt").input_ids.cuda()
        with torch.no_grad(): self.norm=float(emb(ids)[0,1:].float().norm(dim=-1).median()); D=emb(ids).shape[-1]
        r=np.random.default_rng(9000+seed); self.g={s:torch.tensor(np.linalg.qr(r.normal(size=(D,2)))[0]*self.norm,dtype=torch.float32,device="cuda") for s in PH}
        def hook(_m,args,out):
            if self.sig is None: return out
            mask=torch.zeros_like(args[0],dtype=torch.bool)
            for i in self.pid.values(): mask|=args[0]==i
            assert int(mask.sum())==len(self.sig),"placeholders and signals differ"; out=out.clone(); out[mask]=out[mask]+self.sig.to(out.dtype); return out
        emb.register_forward_hook(hook); self.lora=None; self.handles=[]
        from g0_gemma_cuts import text_layers
        self.layers=text_layers(self.m)
        for p in self.m.parameters(): p.requires_grad_(False)
    def signals(self,sense,deg): a=torch.tensor(np.radians(deg),dtype=torch.float32,device="cuda"); return torch.stack([a.cos(),a.sin()],-1)@self.g[sense].T
    def add_lora(self,layers,rank=8,alpha=16,mlp=False,seed=0):
        for h in self.handles: h.remove()
        self.handles=[]; self.lora={}; gen=torch.Generator(device="cuda").manual_seed(seed); names=("q_proj","k_proj","v_proj","o_proj")+(("up_proj","down_proj") if mlp else ())
        for i in layers:
            for n,mod in self.layers[i].named_modules():
                if n.split(".")[-1] in names and isinstance(getattr(mod,"weight",None),torch.Tensor):
                    A=torch.nn.Parameter(torch.randn(rank,mod.weight.shape[1],device="cuda",generator=gen)/rank**.5*.1); B=torch.nn.Parameter(torch.zeros(mod.weight.shape[0],rank,device="cuda")); self.lora["%d.%s"%(i,n)]=(A,B)
                    self.handles.append(mod.register_forward_hook(lambda m,a,o,A=A,B=B:o+((a[0].float()@A.T)@B.T*(alpha/rank)).to(o.dtype)))
        return [p for ab in self.lora.values() for p in ab]
    def match_batch(self,items,shuffle=None):
        """token ids and signals for a list of matching items; shuffle: a generator that replaces every source signal by a random heading"""
        L=[encode(self.lm.chat(match_prompt(x["link"])),lambda t:self.lm.tok(t,add_special_tokens=False).input_ids) for x in items]; assert len({len(l) for l in L})==1; sig=[]
        for x in items:
            t=x["src"] if shuffle is None else int(shuffle.integers(360)); sig.append(self.signals(x["link"][0],np.array([t]))); sig.append(self.signals(x["link"][1],np.array(x["shown"])))
        return torch.tensor(L,device="cuda"),torch.cat(sig),torch.tensor([x["ans"] for x in items],device="cuda")
    def name_batch(self,items):
        enc=lambda t:self.lm.tok(t,add_special_tokens=False).input_ids; P={s:encode(self.lm.chat(name_prompt(s)),enc) for s in {x["sense"] for x in items}}; assert len({len(p) for p in P.values()})==1
        return torch.tensor([P[x["sense"]] for x in items],device="cuda"),torch.cat([self.signals(x["sense"],np.array([x["src"]])) for x in items]),torch.tensor([x["ans"] for x in items],device="cuda")
    def logits(self,ids,sig): self.sig=sig; out=self.m(input_ids=ids,use_cache=False,logits_to_keep=1).logits[:,-1].float(); self.sig=None; return out
    @torch.no_grad()
    def answer(self,items,bs=96,shuffle=None):
        out=[]
        for b in range(0,len(items),bs): q=items[b:b+bs]; nm="sense" in q[0]; ids,sig,_=self.name_batch(q) if nm else self.match_batch(q,shuffle); out+=self.logits(ids,sig)[:,self.wid if nm else self.dig].argmax(-1).tolist()
        return np.array(out)
    def acc(self,items,**k): return float((self.answer(items,**k)==np.array([x["ans"] for x in items])).mean())
def ordinary(lm,items,bs=32):
    """the model's own original answers to ordinary questions, as token ids for the 'stay yourself' loss"""
    out=[]
    for x,(a,_,_) in zip(items,lm.generate([x["prompt"] for x in items],bs=bs,max_new=12)): p=lm.tok(lm.chat(x["prompt"]),add_special_tokens=False).input_ids; out.append((p,lm.tok(a,add_special_tokens=False).input_ids+[106],a))
    return out
def keep_loss(S,batch):
    n=max(len(p)+len(a) for p,a,_ in batch); pad=S.lm.tok.pad_token_id; ids=torch.tensor([p+a+[pad]*(n-len(p)-len(a)) for p,a,_ in batch],device="cuda"); lab=torch.full_like(ids,-100)
    for i,(p,a,_) in enumerate(batch): lab[i,len(p):len(p)+len(a)]=ids[i,len(p):len(p)+len(a)]
    k=max(len(a) for _,a,_ in batch); lo=S.m(input_ids=ids,attention_mask=(ids!=pad).long(),use_cache=False).logits
    m=lab[:,1:]!=-100; return F.cross_entropy(lo[:,:-1][m].float(),lab[:,1:][m])
def train_links(S,links,params,rng,steps,lr,keep,dev,bs=48,kbs=12,every=100,log=print,stop=.97):
    opt=torch.optim.AdamW(params,lr=lr,weight_decay=0.); curve=[]; t0=time.time()
    for st in range(1,steps+1):
        for gr in opt.param_groups: gr["lr"]=lr*min(1,st/50)
        ids,sig,y=S.match_batch(match_items(rng,links,bs,False)); l1=F.cross_entropy(S.logits(ids,sig),torch.tensor(S.dig,device="cuda")[y]); l1.backward()
        l2=keep_loss(S,[keep[i] for i in rng.integers(len(keep),size=kbs)]); (.5*l2).backward(); torch.nn.utils.clip_grad_norm_([p for p in params if p.grad is not None],1.); opt.step(); opt.zero_grad(set_to_none=True)
        if st%every==0 or st==1:
            a=S.acc(dev); curve.append((st,a,float(l1),float(l2))); log("   step %4d  taught links %.2f  loss %.2f  keep-loss %.2f  %.0f s"%(st,a,l1,l2,time.time()-t0))
            if a>=stop and len(curve)>1 and curve[-2][1]>=stop: break
    return curve
class E2B:
    """what n1_run.py needs from a learner: new, step, answer, save, load, ordinary, dump"""
    def __init__(self,layers,lr,bs=48,kbs=12,cap=40):
        import l0_lesion_feasibility as L0; from p1_privilege_compute import HF
        self.L0=L0; self.lm=HF("E2B"); self.c=(layers,lr,bs,kbs); self.S=None; it=L0.build(); F6=["capital","add","sort","decimal","openbook","logic"]; self.T=[x for f in F6 for x in [y for y in it if y["family"]==f and y["half"]=="test"][:cap]]
        self.keep=ordinary(self.lm,[x for f in F6 for x in [y for y in it if y["family"]==f and y["half"]=="select"][:cap]]); self.base=self.ordinary()
    def ordinary(self): return float(np.mean([self.L0.correct(x,a[2]) for x,a in zip(self.T,ordinary(self.lm,self.T))]))
    def new(self,seed):
        if self.S is None: self.S=Senses(self.lm,seed)
        r=np.random.default_rng(9000+seed); D=self.S.g["A"].shape[0]; self.S.g={s:torch.tensor(np.linalg.qr(r.normal(size=(D,2)))[0]*self.S.norm,dtype=torch.float32,device="cuda") for s in PH}
        self.P=self.S.add_lora(range(self.c[0]),seed=seed); self.fresh(); self.rng=np.random.default_rng(500+seed)
    def fresh(self): self.opt=torch.optim.AdamW(self.P,lr=self.c[1],weight_decay=0.); self.n=0
    def step(self,match,name):
        self.n+=1; loss=0.
        for g in self.opt.param_groups: g["lr"]=self.c[1]*min(1,self.n/50)
        for X,f,ids in ((match,self.S.match_batch,self.S.dig),(name,self.S.name_batch,self.S.wid)):
            if X: i,sig,y=f(X); l=F.cross_entropy(self.S.logits(i,sig),torch.tensor(ids,device="cuda")[y]); l.backward(); loss+=float(l)
        (.5*keep_loss(self.S,[self.keep[i] for i in self.rng.integers(len(self.keep),size=self.c[3])])).backward()
        torch.nn.utils.clip_grad_norm_([p for p in self.P if p.grad is not None],1.); self.opt.step(); self.opt.zero_grad(set_to_none=True); return loss
    def answer(self,items,shuffle=None): return self.S.answer(items,shuffle=shuffle)
    def save(self): return [p.detach().cpu().clone() for p in self.P]
    @torch.no_grad()
    def load(self,w): [p.copy_(v) for p,v in zip(self.P,w)]; self.fresh()
    def dump(self,w,path): torch.save(dict(lora=w,names=list(self.S.lora),g={k:v.cpu() for k,v in self.S.g.items()}),str(path)+".pt")
