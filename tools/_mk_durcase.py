import numpy as np, os, sys
CASE = r'J:\diffsinger.cpp-dev\testdata\e2e_386'
raw = open(os.path.join(CASE, 'render_case.bin'), 'rb').read(); off = 0
def i32():
    global off; v = np.frombuffer(raw[off:off+4], dtype=np.int32)[0]; off += 4; return int(v)
Tph, T, W = i32(), i32(), i32()
tokens = np.frombuffer(raw[off:off+4*Tph], dtype=np.int32); off += 4*Tph
langs = np.frombuffer(raw[off:off+4*Tph], dtype=np.int32); off += 4*Tph
phmidi = np.frombuffer(raw[off:off+4*Tph], dtype=np.int32); off += 4*Tph
wdiv = np.frombuffer(raw[off:off+4*W], dtype=np.int32); off += 4*W
wdur = np.frombuffer(raw[off:off+4*W], dtype=np.int32); off += 4*W
spk = np.zeros(384, dtype=np.float32)
with open(os.path.join(CASE, 'dur_case.bin'), 'wb') as f:
    np.int32(Tph).tofile(f); np.int32(W).tofile(f)
    tokens.tofile(f); langs.tofile(f); wdiv.tofile(f); wdur.tofile(f); phmidi.tofile(f)
    spk.tofile(f)
print('dur case: Tph', Tph, 'W', W, 'sum wdiv', wdiv.sum(), 'sum wdur', wdur.sum())
