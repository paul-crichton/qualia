import re, ast
src=open('/Users/paulcrichton/Qualia/experiments/wave13_matrixexp_llm3d/run_exp67_68.py').read()
tr=ast.literal_eval(re.search(r'TRAIN_ENGLISH_SENTENCES: Dict\[int, List\[str\]\] = (\{.*?^\})',src,re.S|re.M).group(1))
un=ast.literal_eval(re.search(r'UNSEEN_PARAPHRASES: Dict\[int, str\] = (\{.*?^\})',src,re.S|re.M).group(1))
def parse(s):
    s=s.lower()
    ccw='counter-clockwise' in s
    if 'pitch' in s or 'nose' in s:
        return 0 if ('up' in s) else 1
    if 'roll' in s or 'bank' in s or 'wing' in s:
        return 3 if 'left' in s else 2
    if 'yaw' in s or 'heading' in s or 'spin' in s or 'vertical axis' in s:
        return 5 if (ccw or 'left' in s) else 4
    return 6
ok=sum(parse(s)==c for c,ss in tr.items() for s in ss); n=sum(len(v) for v in tr.values())
print('seen',ok,'/',n); print('unseen',sum(parse(s)==c for c,s in un.items()),'/',len(un))
