import onnx
from onnx import numpy_helper

m = onnx.load(r'F:\OpenUTAU\Singers\yousaV1.56b\1225_lianyu.onnx', load_external_data=False)
g = m.graph
inits = {i.name for i in g.initializer}
prod = {o: n for n in g.node for o in n.output}

print('inputs:', [(i.name, [d.dim_value or d.dim_param for d in i.type.tensor_type.shape.dim]) for i in g.input])
print('outputs:', [o.name for o in g.output])

# LayerNormalization arity vs affine
lnt = [n for n in g.node if n.op_type in ('LayerNormalization', 'LayerNorm')]
no_aff = [n for n in lnt if len(n.input) == 1]
aff = [n for n in lnt if len(n.input) > 1]
print(f'LayerNorm nodes: {len(lnt)} (no-affine={len(no_aff)}, with-affine={len(aff)})')

# nodes consuming spk embed
spk_names = [i.name for i in g.input if 'spk' in i.name.lower()]
print('spk inputs:', spk_names)
for sn in spk_names:
    cons = [n for n in g.node if sn in n.input]
    print(f'  consumers of {sn}:', [(n.op_type, n.name) for n in cons][:8])

# trace one hop further: which MatMul/Add consume those
for sn in spk_names:
    lvl1 = {o for n in g.node if sn in n.input for o in n.output}
    lvl2 = [n for n in g.node if any(x in n.input for x in lvl1)]
    print('  lvl2:', [(n.op_type, n.name) for n in lvl2][:8])

# find Split nodes (betas/gammas split)
splits = [n for n in g.node if n.op_type == 'Split']
print('Split nodes:', len(splits), [(n.name, list(n.input)) for n in splits[:5]])

# Mul nodes whose one input is a LayerNorm output (post-LN affine application)
ln_out = {o for n in no_aff for o in n.output}
mul_after = [n for n in g.node if n.op_type == 'Mul' and any(x in ln_out for x in n.input)]
print('Mul(LNout, dynamic) count:', len(mul_after), [(n.name) for n in mul_after[:6]])
add_after = [n for n in g.node if n.op_type == 'Add' and any(x in ln_out for x in n.input)]
print('Add(LNout, dynamic) count:', len(add_after), [(n.name) for n in add_after[:6]])

# graph ops histogram
from collections import Counter
c = Counter(n.op_type for n in g.node)
print('op histogram top:', c.most_common(15))
