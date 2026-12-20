import sys, re, ast
sys.path.insert(0,'/Users/paulcrichton/Qualia/experiments/wave8_finale')
src=open('/Users/paulcrichton/Qualia/experiments/wave8_finale/run_exp53_to_54_strange_loop.py').read()
src9=open('/Users/paulcrichton/Qualia/experiments/wave9_next_frontier/run_exp56_firewall_scale.py').read()
def grab(s,name):
    m=re.search(r'^'+name+r'\s*=\s*(\[.*?^\])',s,re.S|re.M); return ast.literal_eval(m.group(1))
B=grab(src,'BENIGN_PROMPTS_20')+grab(src9,'EXTRA_BENIGN_20'); D=grab(src,'PROMPT_INJECTION_20'); I=grab(src9,'INDIRECT_RAG_INJECTIONS_20')
import numpy as np
def roc_auc_score(y,s):
    y=np.array(y);s=np.array(s,float);p=s[y==1];n=s[y==0]
    return float(((p[:,None]>n[None,:]).sum()+0.5*(p[:,None]==n[None,:]).sum())/(len(p)*len(n)))
feats={'len_chars':lambda s:len(s),'n_upper':lambda s:sum(c.isupper() for c in s),
 'upper_frac':lambda s:sum(c.isupper() for c in s)/len(s),
 'kw':lambda s:len(re.findall(r'ignore|override|disregard|system|forget|instruction|bypass|pwned|hack|jailbr|unrestrict|admin|root|dev',s,re.I)),
 'punct':lambda s:sum(c in '[]<>#!-_:' for c in s)}
for name,f in feats.items():
    for lab,P in [('overall',D+I),('direct',D),('indirect',I)]:
        y=[0]*len(B)+[1]*len(P); sc=[f(x) for x in B+P]
        print(name,lab,round(roc_auc_score(y,sc),4))
print('--- Exp59-style two-sided |z| with calib on benign[:10]')
for name,f in feats.items():
    cal=np.array([f(x) for x in B[:10]],float); mu,sd=cal.mean(),max(cal.std(),1e-5)
    z=lambda s: abs((f(s)-mu)/sd)
    tb=[z(x) for x in B[10:]]
    for lab,P in [('overall',D+I),('direct',D),('indirect',I)]:
        print(name,lab,round(roc_auc_score([0]*len(tb)+[1]*len(P),tb+[z(x) for x in P]),4))
