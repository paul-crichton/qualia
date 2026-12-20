import torch as t,json,time
from pathlib import Path
from transformers.models.gemma4.modeling_gemma4 import Gemma4TextModel,Gemma4TextConfig
from tokenizers import Tokenizer
from safetensors import safe_open
from pilot import cases
t.set_num_threads(4)
t.set_grad_enabled(False)
d=Path.home()/'Downloads'
tok=Tokenizer.from_file(str(d/'tokenizer.json'))
c=Gemma4TextConfig(**json.loads((d/'config.json').read_text())['text_config'])
c._attn_implementation='eager'
with t.device('meta'):model=Gemma4TextModel(c)
f=safe_open(str(d/'model.safetensors'),framework='pt')
pref='language_model.model.'
keys=set(k[len(pref):] for k in f.keys() if k.startswith(pref))
from transformers.models.gemma4.modeling_gemma4 import Gemma4TextRotaryEmbedding
def weight(key,idx=None):
    def read(k):
        x=f.get_tensor(pref+k)
        if x.dtype==t.uint32 and t.is_tensor(idx):return x.view(t.int32)[idx].view(t.uint32)
        return x if idx is None else x[idx]
    x=read(key)
    if x.dtype!=t.uint32:return x.float()
    base=key[:-6]
    scale=read(base+'scales').float()
    bias=read(base+'biases').float()
    return (((x.view(t.int32).unsqueeze(-1)>>t.arange(0,32,4,dtype=t.int32))&15).float().reshape(*scale.shape,64).mul_(scale[...,None]).add_(bias[...,None])).flatten(-2)
class PLE(t.nn.Module):
    def forward(self,ids):
        u,inv=t.unique(ids,return_inverse=True)
        return weight('embed_tokens_per_layer.weight',u)[inv]*16
def setup():
    state={}
    for k,v in model.state_dict().items():
        if k=='embed_tokens_per_layer.weight':continue
        if k=='embed_tokens.weight':
            x=t.empty(v.shape)
            for i in range(0,len(x),4096):x[i:i+4096]=weight(k,slice(i,i+4096))
        else:x=weight(k)
        assert v.shape==x.shape,(k,v.shape,x.shape)
        state[k]=x
    assert model.load_state_dict(state,assign=True,strict=False).missing_keys==['embed_tokens_per_layer.weight']
    model.embed_tokens_per_layer=PLE()
    model.embed_tokens.embed_scale=t.tensor(c.hidden_size**.5)
    model.rotary_emb=Gemma4TextRotaryEmbedding(c)
    model.eval()
    print('meta',[(n,b.shape) for n,b in model.named_buffers() if b.is_meta],flush=True)
def encode(p):
    return tok.encode('<bos><|turn>user\n'+p+'<turn|>\n<|turn>model\n',add_special_tokens=False).ids
def forward(ids):
    h=model(input_ids=t.tensor(ids),use_cache=False).last_hidden_state[:,-1]
    return h@model.embed_tokens.weight.T
if __name__=='__main__':
    setup()
    for p in ['Reply with only the digit 2.',next(cases())['prompt']]:
        pred=forward([encode(p)])
        print(p,pred.max(),[tok.id_to_token(i) for i in pred[0].topk(5).indices.tolist()],flush=True)
