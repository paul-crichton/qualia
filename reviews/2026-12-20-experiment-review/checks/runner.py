import sys, json, time, importlib.util
sys.path.insert(0, '/private/tmp/claude-501/s/982243999472/scratchpad')
import stub_exp3  # noqa
import torch, torch.nn as nn, torch.nn.functional as F, numpy as np
torch.set_num_threads(1)
E = '/Users/paulcrichton/Qualia/experiments'
def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(spec); sys.modules[name]=m; spec.loader.exec_module(m); return m
e6 = load('run_exp6', E+'/exp6_unitary_recurrence/run_exp6.py')
e7 = load('run_exp7', E+'/exp7_abelian_vs_nonabelian/run_exp7.py')
e13 = load('run_exp13', E+'/exp13_hybrid_gauge/run_exp13.py')

class GRUModel(nn.Module):
    def __init__(self, d_model=16, vocab=8):
        super().__init__(); self.embed = nn.Embedding(vocab, d_model); self.gru = nn.GRU(d_model, d_model, batch_first=True); self.head = nn.Linear(d_model, vocab)
    def forward(self, x, return_traj=False):
        out, h = self.gru(self.embed(x)); logits = self.head(h[-1])
        return (logits, out) if return_traj else logits

exp, task, arch, seed = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
d = int(sys.argv[5]) if len(sys.argv) > 5 else 16
torch.manual_seed(seed)
vocab = 64 if task == 'product_z8_d4' else 8
def build():
    if arch == 'contractive': return (e6.ContractiveRecurrentModel if exp=='6' else e7.ContractiveMLP)(d_model=d, vocab=vocab)
    if arch == 'cayley6': return e6.UnitaryCayleyRecurrentModel(d_model=d, vocab=vocab)
    if arch == 'abelian': return e7.BlockAbelianCayley(d_model=d, vocab=vocab)
    if arch == 'nonabelian': return e7.NonAbelianCayley(d_model=d, vocab=vocab, allow_reflection=True)
    if arch == 'hybrid': return e13.HybridSheafGaugeBlock(d_ab=d//2, d_na=d//2, vocab=vocab)
    if arch == 'gru': return GRUModel(d_model=d, vocab=vocab)
m = build()
t0 = time.time()
if exp == '6':
    res = e6.train_and_eval(m, arch, device='cpu', epochs=120, lr=5e-3)
    res = {k: res[k] for k in res if k.startswith('acc') or k in ('params','mean_non_unitarity','mean_orbit_decay')}
elif exp == '7':
    res = e7.run_trial(task, arch, m, 'cpu')
    res = {k: res[k] for k in res if k.startswith('acc') or k in ('params','mean_non_unitarity','mean_orbit_decay')}
else:
    res = e13.eval_arch(task, arch, m, vocab, 'cpu')
    res = {k: res[k] for k in res if k.startswith('acc') or k=='params'}
extra = {}
if hasattr(m, 'refl_gate'):
    g = torch.sigmoid(m.refl_gate).detach().numpy(); extra['refl_gate_sigmoid'] = [round(float(v),3) for v in g]
if hasattr(m, 'get_unitary_mats'):
    U = m.get_unitary_mats().detach(); sv = torch.linalg.svdvals(U); extra['U_sv_min'] = round(float(sv.min()),4); extra['U_sv_max'] = round(float(sv.max()),4)
if hasattr(m, 'get_na_mats'):
    sv = torch.linalg.svdvals(m.get_na_mats().detach()); extra['U_sv_min'] = round(float(sv.min()),4); extra['U_sv_max']=round(float(sv.max()),4)
print('RESULT', json.dumps(dict(exp=exp, task=task, arch=arch, seed=seed, d=d, sec=round(time.time()-t0,1), **res, **extra)), flush=True)
