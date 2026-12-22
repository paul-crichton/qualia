# Six senses. Teach a 60-degree shift in sense i, read how much every sense j moves -> transfer matrix T.
# Q1: can T count hidden points of view?  Q2: does carrying a direction round a loop of senses (A->B->C->A) expose senses that agree in pairs-by-pair hand-offs but not as a whole?
import numpy as np
rng=np.random.default_rng(1); wrap=lambda a:(a+np.pi)%(2*np.pi)-np.pi; g=np.pi/3; S=6
def T(groups,strength,noise,trials):
    G=np.array(groups); M=np.where(G[:,None]==G[None],strength,0.); np.fill_diagonal(M,1)
    return M+rng.normal(0,noise/g/np.sqrt(trials),(S,S))
def count(M):
    A=((M+M.T)/2)>.25; seen=set(); c=0
    for i in range(S):
        if i in seen: continue
        c+=1; st=[i]
        while st:
            u=st.pop()
            if u in seen: continue
            seen.add(u); st+=[v for v in range(S) if A[u,v]]
    return c
for name,gr in (("one",[0]*6),("two",[0,0,0,1,1,1]),("three",[0,0,1,1,2,2]),("six",list(range(6)))):
    for s in (.8,.4): print("true points of view: %-5s carry-over %.1f -> right count in %3.0f%% of 500 runs"%(name,s,100*np.mean([count(T(gr,s,.6,40))==len(set(gr)) for _ in range(500)])))
print("\nloop test: average leftover angle after A->B->C->A, degrees (noise 20 deg/trial, 60 trials per link)")
def loop(kind):
    if kind=="one shared frame": f=rng.uniform(-np.pi,np.pi,3); L=[f[1]-f[0],f[2]-f[1],f[0]-f[2]]
    if kind=="separate hand-offs, each 15 deg off": f=rng.uniform(-np.pi,np.pi,3); L=[f[1]-f[0]+np.radians(15),f[2]-f[1]+np.radians(15),f[0]-f[2]+np.radians(15)]
    if kind=="unrelated senses": L=rng.uniform(-np.pi,np.pi,3)
    return np.degrees(abs(wrap(sum(l+rng.normal(0,np.radians(20)/np.sqrt(60)) for l in L))))
for k in ("one shared frame","separate hand-offs, each 15 deg off","unrelated senses"): x=[loop(k) for _ in range(2000)]; print("%-38s median %.0f  (middle 90%%: %.0f to %.0f)"%(k,np.median(x),*np.percentile(x,[5,95])))
