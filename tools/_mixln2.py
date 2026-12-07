import onnx, numpy as np
from onnx import numpy_helper

m = onnx.load(r'F:\OpenUTAU\Singers\yousaV1.56b\1225_lianyu.onnx', load_external_data=False)
g = m.graph
inits = {i.name: numpy_helper.to_array(i) for i in g.initializer}
prod = {o: n for n in g.node for o in n.output}

# 1) affine initializer shapes for the mix-ln layers
for n in g.node:
    if 'layer_norm' in n.name and n.op_type == 'MatMul':
        print('MatMul', n.name, 'inputs', list(n.input))
        for i in n.input:
            if i in inits:
                print('   init', i, inits[i].shape)
    if 'layer_norm' in n.name and n.op_type == 'Add':
        print('Add', n.name, 'inputs', list(n.input)[:2])

# 2) chain from spk_embed (print node consuming its outputs recursively a few levels)
seed = 'spk_embed'
seen = set()
level = {seed}
for d in range(6):
    nxt = []
    for name in sorted(level):
        for n in g.node:
            if name in n.input:
                tag = [(i, inits[i].shape if i in inits else '') for i in n.input if i in inits]
                print('  ' * d, n.op_type, n.name, '| in:', list(n.input)[:3], '| init:', tag)
                for o in n.output:
                    if o not in seen:
                        seen.add(o); nxt.append(o)
    level = set(nxt)
    if not level:
        break

# 3) how gamma/beta are combined after split: trace layer0 layer_norm1
for n in g.node:
    if n.name.startswith('/fs2/encoder/layers.0/op/layer_norm1'):
        print('LN1 node', n.op_type, n.name, 'inputs', list(n.input), 'outputs', list(n.output))
