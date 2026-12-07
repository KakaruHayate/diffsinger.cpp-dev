import io, os
ROOT = r'J:\diffsinger.cpp-dev'

# ---------- converter: bake 1/sqrt(K) into ffn_1 taps and bias ----------
p = ROOT + r'\tools\convert_modules.py'
s = io.open(p, encoding='utf-8').read()
old = '''def write_conv_taps(gw, name, w, dtype_mode):
    """torch Conv1d [OC, IC, K] -> per-tap [OC, IC] tensors (ggml ne = [IC, OC])."""
    assert w.ndim == 3, (name, w.shape)
    base = name[: -len("weight")] if name.endswith("weight") else name
    for k in range(w.shape[2]):
        write_tensor(gw, base + f"tap{k}.weight", w[:, :, k].numpy(), dtype_mode)'''
new = '''def write_conv_taps(gw, name, w, dtype_mode, scale=1.0):
    """torch Conv1d [OC, IC, K] -> per-tap [OC, IC] tensors (ggml ne = [IC, OC])."""
    assert w.ndim == 3, (name, w.shape)
    base = name[: -len("weight")] if name.endswith("weight") else name
    for k in range(w.shape[2]):
        write_tensor(gw, base + f"tap{k}.weight", (w[:, :, k] * scale).numpy(), dtype_mode)'''
assert old in s
s = s.replace(old, new, 1)

old = '''    def add(self, name, tensor, split_conv=False, split_dwconv=False):
        w = tensor.detach().float()
        if split_conv:
            write_conv_taps(self.gw, name, w, self.dtype)
            self.n += w.shape[2]
            return'''
new = '''    def add(self, name, tensor, split_conv=False, split_dwconv=False, scale=1.0):
        w = tensor.detach().float() * scale
        if split_conv:
            write_conv_taps(self.gw, name, w, self.dtype)
            self.n += w.shape[2]
            return'''
assert old in s
s = s.replace(old, new, 1)

old = '''        if rest.startswith("encoder.layers.") and rest.endswith("op.ffn.ffn_1.weight"):
            w.add(out_prefix + rest, t, split_conv=True)
        else:
            w.add(out_prefix + rest, t)'''
new = '''        if rest.startswith("encoder.layers.") and rest.endswith("op.ffn.ffn_1.weight"):
            # bake 1/sqrt(K) into the taps so the graph can fuse bias+gelu into one add_act
            k = t.shape[2]
            w.add(out_prefix + rest, t, split_conv=True, scale=1.0 / (k ** 0.5))
        elif rest.startswith("encoder.layers.") and rest.endswith("op.ffn.ffn_1.bias"):
            w.add(out_prefix + rest, t, scale=1.0 / (t.shape[0] ** 0) if False else 1.0)'''
assert old in s
s = s.replace(old, new, 1)
io.open(p, 'w', encoding='utf-8').write(s)
print('converter: taps scaled')
