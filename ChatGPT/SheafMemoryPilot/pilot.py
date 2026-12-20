"""Generate paired prompts without labels or run an explicitly requested local model."""
import argparse, json, random, time, tempfile
from pathlib import Path
from check import turn
from memory import Memory, OPS

def cases(seed, n, run, encode):
    rng = random.Random(seed)
    with tempfile.TemporaryDirectory() as temp:
        mem = Memory(Path(temp)/"stream.db", slots=4, recent=128)
        ref = [("+X","+Y")] * 4
        lines = []
        for k in range(1,n+1):
            slot,op = rng.randrange(4), rng.choice(OPS)
            mem.add(k, slot, op, op)
            ref[slot] = turn(ref[slot], op)
            lines.append(f"\n{k} frame {slot}: {op}")
        target = rng.randrange(4)
        truth = " ".join(ref[target])
        for mode in ("local","recall","state","hybrid","long","symbolic"):
            if mode == "long":
                base = mem.prompt(target,encode,8192,"local").splitlines()
                prompt = base[0] + "".join(lines) + "\n" + base[-1]
            else:
                prompt = mem.prompt(target,encode,8192,"state" if mode=="symbolic" else mode)
                if mode=="symbolic":
                    # Produce the same matrix from the independent symbolic state.
                    import numpy as np
                    def vec(v):
                        return np.eye(3,dtype=int)["XYZ".index(v[1])] * (1 if v[0]=="+" else -1)
                    x,y = map(vec,ref[target])
                    arr = np.stack([x,y,np.cross(x,y)],axis=1).tolist()
                    prefix, rest = prompt.split("axes: ",1)
                    symbolic = prefix + "axes: " + str(arr) + "\n" + rest.split("\n",1)[1]
                    assert symbolic == prompt
                    prompt = symbolic
            yield dict(seed=seed,n=n,trial=run,mode=mode,target=target),prompt,truth
        mem.close()

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--model-dir",type=Path,help="Local 4-bit checkpoint. Omit to dry run.")
    parser.add_argument("--trials",type=int,default=2)
    parser.add_argument("--lengths",nargs="+",type=int,default=[128,1024,8192])
    args=parser.parse_args()
    encode=str.encode
    if args.model_dir:
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM
        if not torch.cuda.is_available():
            raise RuntimeError("GPU required for inference mode")
        tok=AutoTokenizer.from_pretrained(args.model_dir,local_files_only=True)
        model=AutoModelForCausalLM.from_pretrained(args.model_dir,local_files_only=True,
            device_map={"":"cuda:0"},torch_dtype="auto").eval()
        encode=lambda s:tok.encode(s,add_special_tokens=False)
    for n in args.lengths:
        for trial in range(args.trials):
            for row,prompt,truth in cases(680000+trial,n,trial,encode):
                if not args.model_dir:
                    row.update(dry_run=True,prompt_bytes=len(encode(prompt)))
                else:
                    text=tok.apply_chat_template([dict(role="user",content=prompt)],
                        tokenize=False,add_generation_prompt=True)
                    ids=tok(text,return_tensors="pt",add_special_tokens=False).input_ids
                    size=ids.shape[1]
                    row.update(tokens=size,model=args.model_dir.name)
                    cap=min(32768 if row["mode"]=="long" else 8192,model.config.max_position_embeddings)
                    if size+12>cap:
                        row.update(status="over_budget")
                    else:
                        try:
                            torch.cuda.synchronize()
                            torch.cuda.reset_peak_memory_stats()
                            t=time.perf_counter()
                            with torch.inference_mode():
                                out=model.generate(ids.cuda(),attention_mask=torch.ones_like(ids,device="cuda"),
                                    max_new_tokens=12,do_sample=False,use_cache=True)
                            torch.cuda.synchronize()
                            elapsed=time.perf_counter()-t
                            answer=tok.decode(out[0,size:],skip_special_tokens=True).strip()
                            row.update(status="ok",answer=answer,truth=truth,correct=answer==truth,
                                seconds=elapsed,peak_allocated=torch.cuda.max_memory_allocated(),
                                peak_reserved=torch.cuda.max_memory_reserved())
                            del out
                        except torch.cuda.OutOfMemoryError:
                            row.update(status="oom")
                            torch.cuda.empty_cache()
                print(json.dumps(row),flush=True)
if __name__=="__main__":
    main()
