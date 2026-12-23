"""E2B on the Mac (4-bit, MLX) as a learner for n1m_run.py: new, step, answer, save, load, ordinary, dump. The recipe is the one from results/N1_mac_link.md."""
import math, sys
from pathlib import Path
import numpy as np, mlx.core as mx, mlx.nn as nn, mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_unflatten
from mlx_lm.tuner.utils import linear_to_lora_layers
H=Path(__file__).resolve().parent
for p in (H,H.parent/"E_self_access",H.parent/"M_metacog",H.parents[1],H.parents[2]): sys.path.insert(0,str(p))
import n1_items as I, m0_tasks as T
from e1c_cross_model import LM
class MacE2B:
    def __init__(s,lr=1e-4,keep=6,n_ord=60,pool=120):
        mx.set_cache_limit(int(1e9)); s.lr=lr; s.k=keep; s.lm=lm=LM("G",str(Path.home()/"Downloads")); s.M=lm.model.language_model.model; s.emb=s.M.embed_tokens; one=lambda w:(lambda e:e[0] if len(e)==1 else 1/0)(lm.enc(w))
        s.DIG=mx.array([one(str(i)) for i in (1,2,3,4)]); s.WID=mx.array([one(w) for w in I.WORDS]); e=s.emb(mx.array([lm.enc("The library is open until nine and the train leaves from the second platform")])).astype(mx.float32); s.norm=float(np.median(np.array(mx.linalg.norm(e,axis=-1)))); s.D=e.shape[-1]
        q=T.build(); c=[x for x in q if x["kind"]=="comp"]; s.it=[c[i] for i in np.random.default_rng(0).choice(len(c),n_ord,replace=False)]; used={x["prompt"] for x in s.it}; tr=[x for x in q if x["group"]=="train" and x["prompt"] not in used]
        s.KP=[(lm.chat_ids(tr[i]["prompt"]),lm.enc(lm.greedy(tr[i]["prompt"]))+lm.enc("<turn|>")) for i in np.random.default_rng(5).choice(len(tr),pool,replace=False)]; s.base=s.ordinary()
        lm.model.freeze(); linear_to_lora_layers(lm.model,35,{"rank":8,"scale":2.0,"dropout":0.0,"keys":["self_attn.%s_proj"%x for x in "qkvo"]}); s.lora=[m for _,m in lm.model.named_modules() if hasattr(m,"lora_a")]; s.P={}
        def loss(model,mb,nb,k):
            l=mx.array(0.)
            for b,ids in ((mb,s.DIG),(nb,s.WID)):
                if b: l=l+nn.losses.cross_entropy(s._z(b[0],b[1]),ids[b[2]],reduction="mean")
            return l+.5*s._keep(k),l
        s.vg=nn.value_and_grad(lm.model,loss)
    def ordinary(s): return float(np.mean([bool(T.correct(x,s.lm.greedy(x["prompt"]))) for x in s.it]))
    def new(s,seed):
        r=np.random.default_rng(9200+seed); s.g={q:np.linalg.qr(r.normal(size=(s.D,2)))[0]*s.norm for q in I.PH}; mx.random.seed(seed); s.rng=np.random.default_rng(500+seed)
        for m in s.lora: u=1/math.sqrt(m.lora_a.shape[0]); m.lora_a=mx.random.uniform(-u,u,m.lora_a.shape); m.lora_b=mx.zeros_like(m.lora_b)
        s.fresh()
    def fresh(s): s.opt=optim.AdamW(learning_rate=s.lr,weight_decay=0.); s.n=0
    def _ids(s,p):
        if p not in s.P: s.P[p]=I.encode("<bos><|turn>user\n"+p+"<turn|>\n<|turn>model\n",s.lm.enc)
        return s.P[p]
    def _batch(s,X,shuffle=None):
        nm="sense" in X[0]; ids=np.array([s._ids(I.name_prompt(x["sense"]) if nm else I.match_prompt(x["link"])) for x in X]); add=np.zeros((*ids.shape,s.D),np.float32); u=lambda q,d:(lambda t:np.stack([np.cos(t),np.sin(t)],-1)@s.g[q].T)(np.radians(np.asarray(d,float)))
        for i,x in enumerate(X):
            w=np.flatnonzero(np.isin(ids[i],list(I.PID.values()))); a,o=(x["sense"],None) if nm else x["link"]; src=x["src"] if shuffle is None else int(shuffle.integers(360)); assert len(w)==(1 if nm else 5) and ids[i,w[0]]==I.PID[I.PH[a]]
            add[i,w[0]]=u(a,src)
            if o: assert all(ids[i,w[1:]]==I.PID[I.PH[o]]); add[i,w[1:]]=u(o,x["shown"])
        return mx.array(ids),mx.array(add),mx.array([x["ans"] for x in X])
    def _z(s,ids,add): e=s.emb(ids); return s.emb.as_linear(s.M(ids,input_embeddings=e+add.astype(e.dtype))[:,-1]).astype(mx.float32)
    def _keep(s,k):
        B=[s.KP[i] for i in k]; n=max(len(u)+len(v) for u,v in B); ids=np.zeros((len(B),n),int); R,C,Y=[],[],[]
        for i,(u,v) in enumerate(B): ids[i,:len(u)+len(v)]=u+v; R+=[i]*len(v); C+=range(len(u)-1,len(u)+len(v)-1); Y+=v
        z=s.emb.as_linear(s.M(mx.array(ids))[mx.array(R),mx.array(C)]).astype(mx.float32); return nn.losses.cross_entropy(mx.tanh(z/30)*30,mx.array(Y),reduction="mean")
    def step(s,match,name):
        s.n+=1; s.lm.model.train(); s.opt.learning_rate=s.lr*min(1,s.n/30); (_,l),g=s.vg(s.lm.model,s._batch(match) if match else None,s._batch(name) if name else None,s.rng.integers(len(s.KP),size=s.k).tolist())
        g,_=optim.clip_grad_norm(g,1.); s.opt.update(s.lm.model,g); mx.eval(s.lm.model.trainable_parameters(),s.opt.state,l); return float(l)
    def answer(s,X,shuffle=None):
        s.lm.model.eval(); out=[]
        for b in range(0,len(X),32): q=X[b:b+32]; ids,add,_=s._batch(q,shuffle); out+=np.array(s._z(ids,add)[:,s.WID if "sense" in q[0] else s.DIG]).argmax(-1).tolist()
        return np.array(out)
    def save(s): return [(k,mx.array(v)) for k,v in tree_flatten(s.lm.model.trainable_parameters())]
    def load(s,w): s.lm.model.load_weights(list(w),strict=False); mx.eval(s.lm.model.parameters()); s.fresh()
    def dump(s,w,path): mx.save_safetensors(str(path)+".safetensors",dict(w)); np.savez(str(path)+"_senses.npz",**s.g)
    def read(s,path): return list(mx.load(str(path)+".safetensors").items())
