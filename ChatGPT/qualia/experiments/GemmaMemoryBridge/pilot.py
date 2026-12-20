import random,json,time,sys,hashlib,shutil
from pathlib import Path
def cases():
    rng=random.Random(67)
    for n in (4,16,64):
        for repeat in (False,True):
            for i in range(8):
                ops=[rng.choice('LR') for _ in range(1 if repeat else n)]
                if repeat:ops*=n
                start=rng.randrange(5)
                def advance(x,seq):return (x+sum(1 if s=='R' else -1 for s in seq))%5
                mid=advance(start,ops[:-2])
                goal=advance(start,ops)
                for arm,pos,seq in [('full',start,ops),('exact',mid,ops[-2:]),('wrong',(mid+1)%5,ops[-2:])]:
                    prompt=f'Positions form a circle 0 1 2 3 4. R adds one, L subtracts one, wrapping around. Start at {pos}. Moves: {" ".join(seq)}. Reply with only the final digit.'
                    yield dict(n=n,repeat=repeat,i=i,arm=arm,prompt=prompt,goal=goal,shown_goal=advance(pos,seq))
def local_model():
    from huggingface_hub import snapshot_download
    folder=Path.home()/'.cache'/'qualia'/'gemma-4-e2b-it-4bit'
    folder.mkdir(exist_ok=True,parents=True)
    dest=folder/'model.safetensors'
    source=dest if dest.exists() else Path.home()/'Downloads'/'model.safetensors'
    with source.open('rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest()!='038e39a37a7667373d2c3991375446b10c96ae1d717a68674870343db376b76e':raise ValueError('Unexpected weights')
    if source!=dest:shutil.copyfile(source,dest)
    snapshot_download('mlx-community/gemma-4-e2b-it-4bit',revision='238767527555cb75a05732a84dff5d6ba0dd6809',local_dir=folder,allow_patterns=['*.json','*.jinja'])
    return str(folder)
if __name__=='__main__':
    data=list(cases())
    assert len(data)==144 and all((r['arm']=='wrong')==(r['goal']!=r['shown_goal']) for r in data)
    if '--check' in sys.argv:
        print('144 cases OK')
        sys.exit()
    import mlx.core as mx
    small='--small' in sys.argv
    if small:
        from mlx_lm import load,generate
        model,tok=load('mlx-community/Qwen3-0.6B-4bit')
        def ask(p):
            s=tok.apply_chat_template([{'role':'user','content':p}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
            return generate(model,tok,prompt=s,max_tokens=8,verbose=False)
    else:
        from mlx_vlm import load,generate
        from mlx_vlm.prompt_utils import apply_chat_template
        model,tok=load(local_model())
        def ask(p):
            s=apply_chat_template(tok,model.config,p,num_images=0)
            return generate(model,tok,prompt=s,max_tokens=8,temperature=0.0,verbose=False).text
    name='qwen' if small else 'gemma'
    random.Random(42).shuffle(data)
    print('Warmup',ask('Reply with only the digit 2.'))
    totals={}
    with open(f'{name}-{time.time_ns()}.jsonl','x') as log:
        for r in data:
            t=time.perf_counter()
            answer=ask(r['prompt']).strip()
            r.update(answer=answer,seconds=time.perf_counter()-t,peak_bytes=mx.get_peak_memory(),correct=answer==str(r['goal']),follows_prompt=answer==str(r['shown_goal']))
            print(json.dumps(r),file=log,flush=True)
            k=(r['n'],r['repeat'],r['arm'])
            totals[k]=totals.get(k,0)+int(r['correct'])
    for k in sorted(totals):print(k,totals[k],'/8')
