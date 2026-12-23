import sys, json, numpy as np
sys.path.insert(0,"research/programmes/N_newsense"); import n1t_toy as T
def train(mlp,k,seed=0,steps=6000):
    r=np.random.default_rng([seed,k,int(mlp),5]); n=T.Net(k,mlp,.05,r)
    for _ in range(steps): n.step(n.grad(*[x for i,x in enumerate(T.batch(r,128,np.arange(3),T.LEFT)) if i!=2])[1])
    return n
def code(n,s,a):  # independent forward pass, one angle at a time, no shared helpers
    x=[np.cos(a),np.sin(a)]
    if n.mlp: x=[np.tanh(sum(n.p["A"][s,h,j]*x[j] for j in range(2))+n.p["b"][s,h]) for h in range(64)]
    return [sum(n.p["W"][s,d,h]*x[h] for h in range(len(x))) for d in range(n.k)]
from concurrent.futures import ProcessPoolExecutor
if __name__=="__main__":
    with ProcessPoolExecutor(2) as ex: N=list(ex.map(train,[True,False],[2,2]))
    r=np.random.default_rng(99)
    for name,n in zip(("mlp k=2","linear k=2"),N):
        for (s,d),off in zip(T.PAIR,(0,0,120)):
            ok=0; near=[]
            for _ in range(300):
                t=r.uniform(0,360); goal=(t+off)%360; o=[goal]
                while len(o)<4:
                    c=r.uniform(0,360)
                    if min(abs((c-y+180)%360-180) for y in o)>=30: o.append(c)
                e=code(n,s,np.radians(t)); z=[sum(a*b for a,b in zip(e,code(n,d,np.radians(c)))) for c in o]; ok+=int(np.argmax(z))==0
            print(name,"ABC"[s]+"->"+"ABC"[d],"independent accuracy %.2f"%(ok/300))
        a=np.radians(np.arange(0,360,30)); C=np.array([[code(n,s,x) for x in a] for s in range(3)]); print("  code size",C.shape[-1],"| A's code: direction (deg)",np.degrees(np.arctan2(C[0,:,1],C[0,:,0])).round().astype(int).tolist(),"length",np.hypot(C[0,:,0],C[0,:,1]).round(1).tolist())
