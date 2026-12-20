# Build a stub 'run_exp3' module with only numpy holonomy analysis (no transformers import)
import ast, sys, types, numpy as np
from typing import Any, Dict, List, Tuple
src = open('/Users/paulcrichton/Qualia/experiments/exp3_huginn_holonomy/run_exp3.py').read()
tree = ast.parse(src)
mod = types.ModuleType('run_exp3')
mod.__dict__.update(dict(np=np, Any=Any, Dict=Dict, List=List, Tuple=Tuple))
import math; mod.math = math
keep = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in ('polar_decompose_u2','fit_complex_transport','sheaf_cycle_invariants','analyze_trajectory_holonomy')]
exec(compile(ast.Module(keep, []), 'run_exp3_stub', 'exec'), mod.__dict__)
sys.modules['run_exp3'] = mod
