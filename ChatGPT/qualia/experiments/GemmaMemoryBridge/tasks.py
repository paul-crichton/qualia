import random
letters='ABCDE'
rng=random.Random(6720)
maps=rng.sample(sorted(set(__import__('itertools').permutations(letters))),5)
def table(j):
    return 'Key: '+', '.join(f'{k}={v}' for k,v in enumerate(maps[j]))+'. '
def read(j,x):
    return table(j)+f'Final position: {x}. Return its letter from the key. Answer with one letter only.'
def trials(n):
    r=random.Random(119+n)
    for j in range(5):
        for y in range(5):
            # balance targets within each key. Vary initial position independently across keys
            s=(2*y+j)%5
            while True:
                a=''.join(r.choices('LR',k=n))
                if (s+2*a.count('R')-n)%5==y:break
            yield j,s,a,y
def direct(j,s,a):
    return table(j)+f'Start at {s}. On a circle 0 1 2 3 4, R adds one and L subtracts one, wrapping around. Moves: {" ".join(a)}. Return the final position’s letter from the key. Answer with one letter only.'
