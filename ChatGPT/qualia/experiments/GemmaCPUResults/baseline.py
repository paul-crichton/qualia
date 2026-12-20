from pilot import cases
import re
for arm in ['full','exact','wrong']:
    data=[r for r in cases() if r['arm']==arm]
    for n in [4,16,64,None]:
        group=[r for r in data if not n or n==r['n']]
        print(arm,n or 'all',len(group),'echo hits',sum(int(re.search(r'Start at (\d)',r['prompt'])[1])==r['goal'] for r in group))
