import ast, json, random, sys, collections
src = open('/Users/paulcrichton/Qualia/experiments/exp5_calibration_lora/run_exp5.py').read()
tree = ast.parse(src)
ns = {'json': json, 'random': random, 'List': list, 'Tuple': tuple, 'Dict': dict, 'Any': object}
SCHEMA = {"gauge_phase_single": 'A', "holonomy_exact": 'B', "topology_flatness": 'C', "fission_binary": 'D'}
ns['SCHEMA_HINTS'] = SCHEMA
for node in tree.body:
    if isinstance(node, ast.FunctionDef) and node.name in ('build_eval_prompt', 'generate_training_examples'):
        exec(compile(ast.Module([node], []), 'x', 'exec'), ns)
train = ns['generate_training_examples'](45, 99999)
bench = [json.loads(l) for l in open('/Users/paulcrichton/Qualia/experiments/benchmarks/sheaf_gauge_calibrated_v1.jsonl')]
byc = collections.defaultdict(list)
for r in bench: byc[r['category']].append(r)
evals = [r for c in sorted(byc) for r in byc[c][:15]]
trainp = set(p for p, t in train)
over = collections.Counter(); 
for r in evals:
    if ns['build_eval_prompt'](r) in trainp: over[r['category']] += 1
print('exact prompt overlap train vs 60 eval:', dict(over), sum(over.values()))
# overlap with all 120
over2 = sum(ns['build_eval_prompt'](r) in trainp for r in bench)
print('exact overlap with all 120:', over2)
# within-eval duplicates and label balance
for c in sorted(byc):
    labs = [json.dumps(r['ground_truth'], sort_keys=True) for r in byc[c][:15]]
    print(c, collections.Counter(labs).most_common(4))
# confidence values in training targets
confs = collections.Counter(json.loads(t.split('\n')[-1])['confidence'] for p, t in train)
print('train confidence targets:', confs)
# Before/after Brier/ECE implied by constant conf
for acc, conf in [(0.55, 0.9623), (0.8333, 0.9525)]:
    print('const-conf ECE', abs(conf-acc))
print('Brier if const 0.95 & acc .8333:', .8333*.05**2 + .1667*.95**2)
