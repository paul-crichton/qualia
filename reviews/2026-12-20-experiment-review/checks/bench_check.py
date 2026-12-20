import json, numpy as np, re, math
from collections import Counter
B='/Users/paulcrichton/Qualia/experiments/benchmarks/'
v1=[json.loads(l) for l in open(B+'sheaf_gauge_bench_v1.jsonl')]
bad=Counter()
for it in v1:
    c=it['category'];p=it.get('params',{});gt=it['ground_truth']
    if c=='frustrated_cycle_floor':
        n,w,ph=p['n'],p['w'],p['phases']
        L=np.zeros((n,n),complex)
        for k in range(n):
            u,v=k,(k+1)%n;U=np.exp(1j*ph[k])
            L[u,u]+=w;L[v,v]+=w;L[v,u]-=w*U;L[u,v]-=w*np.conj(U)
        l0=np.linalg.eigvalsh(L)[0]; cur=1-math.cos(sum(ph))
        if abs(l0-gt['lambda0'])>1e-4: bad['cycle_l0']+=1
        if abs(cur-gt['curvature'])>1e-4: bad['cycle_curv']+=1
    elif c=='gauge_invariance_transform':
        e,g=p['edgePhases'],p['gaugeAngles']
        tr=[math.atan2(math.sin(e[k]+g[(k+1)%4]-g[k]),math.cos(e[k]+g[(k+1)%4]-g[k])) for k in range(4)]
        if max(abs(a-b) for a,b in zip(tr,gt['transformedPhases']))>1e-4: bad['gauge_ph']+=1
        if abs(1-math.cos(sum(e))-gt['curvature'])>1e-4: bad['gauge_curv']+=1
    elif c=='dirichlet_energy':
        x=[complex(s['re'],s['im']) for s in p['states']]
        E=sum(ed['w']*abs(np.exp(1j*ed['theta'])*x[ed['u']]-x[ed['v']])**2 for ed in p['edges'])
        if abs(E-gt['dirichletEnergy'])>1e-3: bad['dirichlet']+=1; 
        if it['id']=='dirichlet_000': print('dirichlet_000 prompt-formula E=',E,'GT=',gt['dirichletEnergy'])
    elif c=='spectral_fission_threshold':
        m,b,wb=p['cliqueSize'],p['bridgeCount'],p['bridgeWeight']
        r=(m/(m-1))*(m*(m-1)+b*wb)/(b*wb)
        if abs(r-gt['isolationRatio'])>1e-3: bad['fis']+=1
print("v1 independent-check mismatches:",dict(bad),"of",Counter(i['category'] for i in v1))
cal=[json.loads(l) for l in open(B+'sheaf_gauge_calibrated_v1.jsonl')]
bad=Counter(); dist=Counter()
for it in cal:
    c=it['category'];gt=it['ground_truth'];pr=it['prompt']
    if c=='gauge_phase_single':
        th,pu,pv=map(int,re.findall(r'\((-?\d+)/4\)\*pi',pr)[:3])
        raw=th+pv-pu; k=((raw+4-1)%8)-3  # map into (-4,4]
        k = raw - 8*math.floor((raw+3)/8)  # in [-3,4]
        if k!=gt['k']: bad['gauge']+=1
        dist['gauge_k',gt['k']]+=1
    elif c=='holonomy_exact':
        ks=eval(re.search(r'k = (\[.*?\])',pr).group(1)); cur=round(1-math.cos(sum(ks)*math.pi/2))
        if cur!=gt['curvature']: bad['hol']+=1
        dist['hol',gt['curvature']]+=1
    elif c=='topology_flatness':
        n=int(re.search(r'\|V\| = (\d+)',pr).group(1)); E=eval(re.search(r'E = (\[.*?\])',pr).group(1))
        if len(E)-n+1!=gt['betti1']: bad['topo']+=1
    elif c=='fission_binary':
        dist['fis',gt['classification']]+=1
print("calibrated independent-check mismatches:",dict(bad))
print("label distributions:",sorted(dist.items()))
