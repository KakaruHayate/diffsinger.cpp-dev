import numpy as np, torch, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_lynxnet2_case import RefLynxNet2, load_sd
from ds_paths import artifacts_dir, checkpoints_dir, weights_root, REPO_ROOT

CASE = sys.argv[1] if len(sys.argv) > 1 else os.path.join(REPO_ROOT, "testdata", "pitch0")
raw = open(os.path.join(CASE, 'in.bin'), 'rb').read()
off = 0
def i32():
    global off
    v = np.frombuffer(raw[off:off+4], dtype=np.int32)[0]; off += 4; return int(v)
def f32():
    global off
    v = np.frombuffer(raw[off:off+4], dtype=np.float32)[0]; off += 4; return float(v)
Tph, T, N = i32(), i32(), i32()
tokens = [i32() for _ in range(Tph)]; langs = [i32() for _ in range(Tph)]; phd = [i32() for _ in range(Tph)]
nmidi = [f32() for _ in range(N)]; nrest = [i32() for _ in range(N)]; ndur = [i32() for _ in range(N)]
pitch = np.array([f32() for _ in range(T)], np.float32)
expr = np.array([f32() for _ in range(T)], np.float32)
retake = np.array([i32() for _ in range(T)], np.int32)
off += T * 384 * 4                      # spk
noise = np.frombuffer(raw[off:off + T * 64 * 4], dtype=np.float32).reshape(T, 64).T.copy()
off += T * 64 * 4

cond = np.fromfile(os.path.join(CASE, 'ref_pitch_cond.bin'), dtype=np.float32).reshape(T, 384).T
base = np.fromfile(os.path.join(CASE, 'ref_base_pitch.bin'), dtype=np.float32)
ref = np.fromfile(os.path.join(CASE, 'ref_pitch_pred.bin'), dtype=np.float32)
# engine output if present
eng_path = os.path.join(CASE, 'eng_pitch_pred.bin')

sd = load_sd('variance')
net = RefLynxNet2(sd, 'pitch_predictor.velocity_fn', 64, 1, 512, 6, 31, 384, 'softsign').eval()
R, steps = 64, 20
ref_delta = pitch - base
x = torch.from_numpy(noise).clone()
mask = torch.from_numpy(retake.astype(np.float32))[None, None, :]   # 1 = regenerate
ref_norm = torch.from_numpy(ref_delta / 8.0)
dt = 1.0 / steps
with torch.no_grad():
    for i in range(steps):
        t = i * dt
        if i == 0: print("dbg shapes", tuple(x.shape), tuple(cond.shape), t)
        v = net(x[None, None, :, :], torch.from_numpy(cond)[None], torch.tensor([t * 1000.0]))[0, :, 0, :]
        x = x + v * dt
        t_next = min(t + dt, 1.0)
        path = ref_norm[None, :] * t_next + torch.from_numpy(noise) * (1.0 - t_next)
        x = x * mask + path * (1.0 - mask)
y = (x * 8.0).mean(dim=0)
y = torch.where(torch.from_numpy(retake) > 0, y, torch.from_numpy(ref_delta))
y = y.clamp(-12.0, 12.0) + torch.from_numpy(base)
pred = y.numpy()
print('torch ref vs ONNX pitch_pred: max', np.abs(pred - ref).max(), 'mean', np.abs(pred - ref).mean())
if os.path.exists(eng_path):
    e = np.fromfile(eng_path, dtype=np.float32)
    print('engine vs ONNX: max', np.abs(e - ref).max())
    print('engine vs torch: max', np.abs(e - pred).max())



