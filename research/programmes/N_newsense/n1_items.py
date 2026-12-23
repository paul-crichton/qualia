"""The matching task and placeholder encoding for N1. No torch or mlx, so both machines share it."""
import re
import numpy as np
PH={s:"<unused%d>"%i for i,s in enumerate("ABCDEF")}   # D, E, F are used by the SEPARATE copy only
PID={"<unused%d>"%i:6+i for i in range(6)}
WORDS=["north","east","south","west"]
an=lambda s:("an " if s in "AEF" else "a ")+s
HELD=lambda h:(40<=h%360<=69)|(220<=h%360<=249)
def match_items(rng,links,n,held,gap=30,left={},shift={}):
    """held: None = any heading, False = none of the held-out headings anywhere, True = the right option's or the source's heading is held out.
    left: degrees added to the right answer on a link (the impossible triangle). shift: degrees added to a sense's SIGNAL (who moved?); headings and answers stay true"""
    out=[]
    while len(out)<n:
        t=int(rng.integers(360))
        link=links[len(out)%len(links)]; g=(t+left.get(link,0))%360
        if held is not None and (HELD(t) or HELD(g))!=held: continue
        o=[g]
        while len(o)<4:
            c=int(rng.integers(360))
            if min(abs((c-x+180)%360-180) for x in o)>=gap and not (held is False and HELD(c)): o.append(c)
        k=int(rng.integers(4)); o=o[1:1+k]+[g]+o[1+k:]; out.append(dict(link=link,target=t,goal=g,opts=o,ans=k,src=(t+shift.get(link[0],0))%360,shown=[(x+shift.get(link[1],0))%360 for x in o]))
    return out
def match_prompt(link):
    s,d=link; return "Here is %s signal: %s. Here are four %s signals: (1) %s (2) %s (3) %s (4) %s. Which of the four goes with the %s signal? Reply with only the number."%(an(s),PH[s],d,PH[d],PH[d],PH[d],PH[d],s)
def encode(text,enc):
    """token ids with each placeholder as ONE token. The tokenizer does not treat <unusedN> as special and splits it into pieces, so it is inserted by id."""
    return [t for p in re.split(r"(<unused[0-5]>)",text) if p for t in ([PID[p]] if p in PID else enc(p))]
def name_items(rng,senses,n,held,shift={}):
    """one signal alone, answered with a direction word; headings within 10 degrees of a boundary between two words are left out"""
    out=[]
    while len(out)<n:
        t=int(rng.integers(360))
        if abs(t%90-45)<10 or (held is not None and HELD(t)!=held): continue
        s=senses[len(out)%len(senses)]; out.append(dict(sense=s,heading=t,ans=round(t/90)%4,src=(t+shift.get(s,0))%360))
    return out
def name_prompt(s): return "Here is %s signal: %s. Which way are you facing: north, east, south or west? Reply with only one word."%(an(s),PH[s])
