"""Toy: the same circuit runs two different 'minds' whose rule AND state are encrypted. Can someone who sees every internal value tell which is running?
Scheme: textbook symmetric 'DGHV' over the integers (c = m + 2r + p*q). XOR = +, AND = *. Toy key sizes: an illustration, NOT real security."""
import random, numpy as np
R=random.Random(0); N=6; STEPS=3; P=R.getrandbits(1400)|1|(1<<1399)
enc=lambda m:m+2*R.getrandbits(8)+P*R.getrandbits(1500); dec=lambda c:((c%P))%2
def step(s,rule,one):
    out=[]
    for i in range(N):
        a,b,c=s[i-1],s[i],s[(i+1)%N]; A=(one+a,a); B=(one+b,b); C=(one+c,c)
        out.append(sum(rule[4*x+2*y+z]*A[x]*B[y]*C[z] for x in (0,1) for y in (0,1) for z in (0,1)))
    return out
def plain(rn,s):
    t=[list(s)]
    for _ in range(STEPS): s=[(rn>>(4*s[i-1]+2*s[i]+s[(i+1)%N]))&1 for i in range(N)]; t.append(s)
    return t
def cipher(rn,s):
    rule=[enc((rn>>k)&1) for k in range(8)]; s=[enc(x) for x in s]; one=enc(1); t=[s]
    for _ in range(STEPS): s=step(s,rule,one); t.append(s)
    return t
def feats(t): # everything cheap an outside observer might look at: low bits and leading bits of each internal value
    return [(v>>j)&1 for row in t for v in row for j in (0,1,2)]+[(v>>max(v.bit_length()-9,0))&255 for row in t for v in row]
X={"plain":[],"encrypted":[]}; y=[]; good=0; T=700
for i in range(T):
    lab=i%2; rn=(204,110)[lab]; s=[R.getrandbits(1) for _ in range(N)]; p=plain(rn,s); c=cipher(rn,s)
    good+=[[dec(v) for v in row] for row in c]==p; y.append(lab); X["plain"].append(feats(p)); X["encrypted"].append(feats(c))
y=np.array(y); print("encrypted run decrypts to exactly the right behaviour: %d/%d"%(good,T))
for k,v in X.items():
    v=np.array(v,float); v=(v-v.mean(0))/(v.std(0)+1e-9); tr=np.arange(T)<500; res=[]
    D=((v[~tr][:,None]-v[tr][None])**2).sum(-1); nn=np.argsort(D,1)[:,:9]; res.append(((y[tr][nn].mean(1)>.5)==y[~tr]).mean())
    w=np.linalg.solve(v[tr].T@v[tr]+30*np.eye(v.shape[1]),v[tr].T@(2*y[tr]-1.)); res.append(((v[~tr]@w>0)==y[~tr]).mean())
    print("%-10s which rule is running? nearest-neighbour %.2f, linear %.2f (chance 0.50, +-0.07)"%(k,*res))
