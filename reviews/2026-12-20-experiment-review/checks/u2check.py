import numpy as np
def U2(a,t,p,l):
    c,s=np.cos(t/2),np.sin(t/2)
    return np.exp(1j*a)*np.array([[np.exp(1j*p)*c, np.exp(1j*l)*s],[-np.exp(-1j*l)*s, np.exp(-1j*p)*c]])
F=U2(0,0.35,0.2,-0.1); B=U2(np.pi,-0.35,-0.2,0.1)
H=B@F@F@F
print("H=\n",np.round(H,4)); ph=np.angle(np.linalg.eigvals(H)); print("eigphases",ph)
print("is B = -F^dag ?", np.allclose(B,-F.conj().T), " C=2-ReTr(H)=",2-np.trace(H).real)
# exact lambda0 of 4-cycle with unit weights and holonomy H
def lam0(Us,w):
    n=4;d=2;L=np.zeros((8,8),complex)
    for i in range(4):
        u,v=i,(i+1)%4;U=Us[i]
        L[u*2:u*2+2,u*2:u*2+2]+=w[i]*np.eye(2);L[v*2:v*2+2,v*2:v*2+2]+=w[i]*np.eye(2)
        L[v*2:v*2+2,u*2:u*2+2]-=w[i]*U;L[u*2:u*2+2,v*2:v*2+2]-=w[i]*U.conj().T
    return np.linalg.eigvalsh(L)[0]
print("lambda0 unit weights:",lam0([F,F,F,B],[1]*4), " for true H=-I would be", 2*(1-np.cos(np.pi/4)))
