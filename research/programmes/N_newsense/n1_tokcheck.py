"""Do placeholders survive tokenization on the PC? CPU only, tokenizer only."""
from transformers import AutoTokenizer
import n1_items as I
t=AutoTokenizer.from_pretrained("google/gemma-4-E2B-it"); p=I.match_prompt("AB"); e=lambda s:t(s,add_special_tokens=False).input_ids
print("plain:",sum(i in I.PID.values() for i in e(p)),"placeholders of 5;  fixed:",sum(i in I.PID.values() for i in I.encode(p,e)),"of 5"); print("ids",{k:t.convert_tokens_to_ids(k) for k in I.PID}); print("one token per digit",[len(t.encode(str(i),add_special_tokens=False)) for i in (1,2,3,4)])
c=t.apply_chat_template([{"role":"user","content":p}],tokenize=False,add_generation_prompt=True); print("in chat template:",sum(i in I.PID.values() for i in I.encode(c,e)),"length",len(I.encode(c,e))); print(repr(c[:60]),repr(c[-40:]))
