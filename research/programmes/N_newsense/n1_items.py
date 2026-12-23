"""The matching task and placeholder encoding for N1. No torch or mlx, so both machines share it."""
import re
PH={"A":"<unused0>","B":"<unused1>","C":"<unused2>"}
PID={"<unused0>":6,"<unused1>":7,"<unused2>":8}
HELD=lambda h:(40<=h%360<=69)|(220<=h%360<=249)
def match_items(rng,links,n,held,gap=30):
    """held: None = any heading, False = none of the held-out headings anywhere, True = the target is a held-out heading"""
    out=[]
    while len(out)<n:
        t=int(rng.integers(360))
        if held is not None and HELD(t)!=held: continue
        o=[t]
        while len(o)<4:
            c=int(rng.integers(360))
            if min(abs((c-x+180)%360-180) for x in o)>=gap and not (held is False and HELD(c)): o.append(c)
        k=int(rng.integers(4)); o=o[1:1+k]+[t]+o[1+k:]; out.append(dict(link=links[len(out)%len(links)],target=t,opts=o,ans=k))
    return out
def match_prompt(link):
    s,d=link; return "Here is an %s signal: %s. Here are four %s signals: (1) %s (2) %s (3) %s (4) %s. Which of the four goes with the %s signal? Reply with only the number."%(s,PH[s],d,PH[d],PH[d],PH[d],PH[d],s)
def encode(text,enc):
    """token ids with each placeholder as ONE token. The tokenizer does not treat <unusedN> as special and splits it into pieces, so it is inserted by id."""
    return [t for p in re.split(r"(<unused[012]>)",text) if p for t in ([PID[p]] if p in PID else enc(p))]
